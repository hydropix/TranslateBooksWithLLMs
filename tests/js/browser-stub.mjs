/**
 * Just enough browser for the frontend modules to run under Node: elements
 * looked up by id, created on first use, with no layout and no HTML parsing.
 * i18n stays uninitialized, so `t(key)` returns the key.
 */

class FakeElement {
    constructor(id = '') {
        this.id = id;
        this.value = '';
        this.textContent = '';
        this.innerHTML = '';
        this.className = '';
        this.style = {};
        this.dataset = {};
        this.children = [];
        const names = new Set(['hidden']);
        this.classList = {
            add: (...n) => n.forEach(x => names.add(x)),
            remove: (...n) => n.forEach(x => names.delete(x)),
            contains: n => names.has(n),
            toggle: (n, on = !names.has(n)) => (on ? names.add(n) : names.delete(n), on),
        };
    }
    get childElementCount() { return this.children.length; }
    get firstElementChild() { return this.children[0] || null; }
    appendChild(child) { this.children.push(child); return child; }
    insertAdjacentHTML() {}
    remove() {}
    setAttribute(name, value) { this[name] = value; }
    getAttribute(name) { return this[name] ?? null; }
    hasAttribute(name) { return this[name] !== undefined; }
    removeAttribute(name) { delete this[name]; }
    addEventListener() {}
    querySelector() { return null; }
    querySelectorAll() { return []; }
}

const elements = new Map();
const fakeStorage = () => {
    const store = new Map();
    return {
        getItem: key => store.get(key) ?? null,
        setItem: (key, value) => store.set(key, String(value)),
        removeItem: key => store.delete(key),
    };
};

globalThis.document = {
    body: new FakeElement('body'),
    documentElement: new FakeElement('html'),
    getElementById(id) {
        if (!elements.has(id)) elements.set(id, new FakeElement(id));
        return elements.get(id);
    },
    createElement: tag => new FakeElement(tag),
    createTextNode: text => ({ textContent: text }),
    querySelector: () => null,
    querySelectorAll: () => [],
    addEventListener() {},
};
globalThis.localStorage = fakeStorage();
globalThis.sessionStorage = fakeStorage();
globalThis.window = Object.assign(new EventTarget(), {
    location: { origin: 'http://localhost:5000', hostname: 'localhost', search: '' },
    localStorage: globalThis.localStorage,
});
globalThis.requestAnimationFrame = callback => callback();
globalThis.CSS = { escape: text => text };

export const byId = id => document.getElementById(id);
export const module = path => import(new URL(`../../src/web/static/js/${path}`, import.meta.url));
export const resetDom = () => elements.clear();
