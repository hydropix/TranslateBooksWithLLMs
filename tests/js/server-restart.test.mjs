import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { beforeEach, test } from 'node:test';

import { module } from './browser-stub.mjs';

// The server: one valid token, a page that carries it, a gate on /api/.
let serverToken = 'old';
let calls;
let pageReads;
let online = true;
const template = readFileSync(
    new URL('../../src/web/templates/translation_interface.html', import.meta.url), 'utf8');
const json = (status, body) => new Response(JSON.stringify(body),
    { status, headers: { 'Content-Type': 'application/json' } });

window.__API_TOKEN__ = 'old';
window.fetch = async (url, init) => {
    if (!online) throw new TypeError('Failed to fetch');
    if (url === 'http://localhost:5000/') {
        pageReads += 1;
        return new Response(template.replace("{{ api_token|default('')|tojson }}", JSON.stringify(serverToken)));
    }
    calls.push({ url, token: init.headers.get('X-API-Token'), body: init.body });
    if (url.endsWith('/api/health')) return json(200, { session_id: 222 });
    if (init.headers.get('X-API-Token') !== serverToken) {
        return json(401, { error: 'Unauthorized', code: 'missing_or_invalid_token' });
    }
    if (url.endsWith('/api/provider')) return json(401, { error: 'bad provider key' });
    return json(200, { file_path: '/uploads/a.txt' });
};
await module('core/api-fetch.js');
globalThis.fetch = window.fetch;

const { ApiClient } = await module('core/api-client.js');
const { WebSocketManager } = await module('core/websocket-manager.js');
const { LifecycleManager } = await module('utils/lifecycle-manager.js');
const { MessageLogger } = await module('ui/message-logger.js');
MessageLogger.addLog = () => {};

beforeEach(() => {
    calls = [];
    pageReads = 0;
    online = true;
    serverToken = 'old';
    window.__API_TOKEN__ = 'old';
});

test('a file dropped after a restart is uploaded with the new token', async () => {
    serverToken = 'new';
    const [a, b] = await Promise.all([
        ApiClient.uploadFile(new File(['x'], 'a.txt')), ApiClient.uploadFile(new File(['y'], 'b.txt'))]);
    assert.equal(a.file_path, '/uploads/a.txt');
    assert.equal(b.file_path, '/uploads/a.txt');
    assert.equal(window.__API_TOKEN__, 'new');
    assert.equal(pageReads, 1);
});

test('no second attempt when the token is not the problem', async () => {
    const response = await window.fetch('/api/provider', { method: 'POST' });
    assert.equal(response.status, 401);
    assert.equal(calls.length, 1);
    assert.equal(pageReads, 0);
});

test('the new session is recorded, so the next reload keeps the running job', async () => {
    window.location.reload = () => assert.fail('no reload');
    localStorage.setItem('tbl_server_session_id_v1', '111');
    await LifecycleManager.followNewServerSession();
    assert.equal(localStorage.getItem('tbl_server_session_id_v1'), '222');
});

test('an idle tab reconnects its socket with the new token', async () => {
    const handlers = {};
    let options;
    const connections = [];
    const socket = {
        active: true,
        on: (name, handler) => { handlers[name] = handler; },
        connect: () => options.auth(data => connections.push(data.token)),
    };
    globalThis.io = opts => { options = opts; return socket; };
    WebSocketManager.connect();
    socket.connect();
    serverToken = 'new';

    // Server down: socket.io retries by itself.
    handlers.connect_error();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(pageReads, 0);

    // Server back, handshake refused.
    socket.active = false;
    handlers.connect_error();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.deepEqual(connections, ['old', 'new']);

    // Refused with the current token: no endless loop.
    handlers.connect_error();
    await new Promise(resolve => setTimeout(resolve, 5));
    assert.equal(connections.length, 2);
});
