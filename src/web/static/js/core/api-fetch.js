/**
 * Classic script (not a module), loaded before everything else: patches
 * fetch() once so that every same-origin /api/ call carries the per-session
 * API token (issue #210) and no call site can forget it.
 *
 * The token changes with every server process. When the server refuses it, the
 * new one is read from the page itself and the call is sent again, so a tab
 * left open across a restart keeps working with its files and its form intact.
 */
(function () {
    if (!window.__API_TOKEN__) return;

    const origin = window.location.origin;
    const originalFetch = window.fetch.bind(window);
    let pendingRefresh = null;

    async function readTokenFromPage() {
        const response = await originalFetch(`${origin}/`, { cache: 'no-store' });
        if (!response.ok) return null;
        const match = /window\.__API_TOKEN__\s*=\s*("[^"]*")/.exec(await response.text());
        return match ? JSON.parse(match[1]) : null;
    }

    /**
     * Replace a token the server refused.
     * @param {string} refusedToken
     * @returns {Promise<boolean>} true when another token is now in use, false
     *   when the server still serves the refused one
     * @throws when the server cannot be reached
     */
    window.refreshApiToken = async function (refusedToken) {
        if (window.__API_TOKEN__ !== refusedToken) return true;
        if (!pendingRefresh) {
            pendingRefresh = readTokenFromPage().finally(() => { pendingRefresh = null; });
        }
        const token = await pendingRefresh;
        if (window.__API_TOKEN__ !== refusedToken) return true;
        if (!token || token === refusedToken) return false;
        window.__API_TOKEN__ = token;
        window.dispatchEvent(new CustomEvent('serverSessionChanged'));
        return true;
    };

    function isApiCall(input) {
        const url = typeof input === 'string' ? input : (input && input.url) || '';
        try {
            const parsed = new URL(url, origin);
            return parsed.origin === origin && parsed.pathname.startsWith('/api/');
        } catch {
            return false;
        }
    }

    /** The token gate answered, so the route did not run: safe to send again. */
    async function isTokenRefusal(response) {
        if (response.status !== 401) return false;
        try {
            return (await response.clone().json()).code === 'missing_or_invalid_token';
        } catch {
            return false;
        }
    }

    window.fetch = async function (input, init) {
        if (!isApiCall(input)) return originalFetch(input, init);

        const headers = new Headers((init && init.headers) || {});
        if (headers.has('X-API-Token')) return originalFetch(input, init);

        const send = (token) => {
            headers.set('X-API-Token', token);
            return originalFetch(input, { ...init, headers });
        };
        const token = window.__API_TOKEN__;
        const response = await send(token);
        if (!await isTokenRefusal(response)) return response;

        const renewed = await window.refreshApiToken(token).catch(() => false);
        return renewed ? send(window.__API_TOKEN__) : response;
    };
})();
