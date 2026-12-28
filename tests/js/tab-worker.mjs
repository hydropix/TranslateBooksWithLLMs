/**
 * One browser tab in its own thread, for two-tabs.test.mjs: its own memory, and
 * a localStorage shared with the other tabs through a buffer. The parent is the
 * server and drives the tab with {op, ...} messages.
 */
import { parentPort, workerData } from 'node:worker_threads';

import { byId, module } from './browser-stub.mjs';

// Layout: [lock, text length], then the UTF-16 text of the stored JSON.
const header = new Int32Array(workerData.storage, 0, 2);
const text = new Uint16Array(workerData.storage, 8);
function locked(action) {
    while (Atomics.compareExchange(header, 0, 0, 1) !== 0) Atomics.wait(header, 0, 1, 10);
    try {
        return action();
    } finally {
        Atomics.store(header, 0, 0);
        Atomics.notify(header, 0);
    }
}
const parse = () => JSON.parse(Array.from(text.subarray(0, header[1]), c => String.fromCharCode(c)).join(''));
const read = () => locked(parse);
const write = change => locked(() => {
    const data = parse();
    change(data);
    const json = JSON.stringify(data);
    for (let i = 0; i < json.length; i++) text[i] = json.charCodeAt(i);
    header[1] = json.length;
});
globalThis.localStorage = window.localStorage = {
    getItem: key => read()[key] ?? null,
    setItem: (key, value) => write(data => { data[key] = String(value); }),
    removeItem: key => write(data => { delete data[key]; }),
};

const { StateManager } = await module('core/state-manager.js');
const { ApiClient } = await module('core/api-client.js');
const { FileUpload } = await module('files/file-upload.js');
const { BatchController } = await module('translation/batch-controller.js');
const { TranslationTracker } = await module('translation/translation-tracker.js');
const { MessageLogger } = await module('ui/message-logger.js');
const { PreflightModal } = await module('ui/preflight-modal.js');

const pending = new Map();
let calls = 0;
const ask = (method, ...args) => new Promise((resolve, reject) => {
    pending.set(++calls, { resolve, reject });
    parentPort.postMessage({ call: calls, method, args });
});
for (const method of ['startTranslation', 'getActiveTranslations', 'getTranslationStatus', 'healthCheck']) {
    ApiClient[method] = (...args) => ask(method, ...args);
}

window.addEventListener('processNextFile', () => BatchController.processNextFileInQueue());
// The list rendering needs a real DOM; saving the queue does not.
FileUpload.updateFileDisplay = () => {};
MessageLogger.showMessage = () => {};
MessageLogger.addLog = () => {};
PreflightModal.confirm = async () => true;
TranslationTracker.renderCompletionCard = () => {};
byId('llmProvider').value = 'gemini';
byId('model').value = 'some-model';
byId('targetLang').value = 'French';
byId('geminiApiKey').value = 'YOUR_API_KEY_HERE';

const OPS = {
    async load() {
        StateManager.setState('files.toProcess', []);
        FileUpload.restoreFileQueueSync();
        await TranslationTracker.initialize();
    },
    start: () => BatchController.startBatchTranslation(),
    event: ({ data }) => TranslationTracker.handleTranslationUpdate(data),
    adopt: () => TranslationTracker.restoreActiveTranslation(),
    state: () => ({
        job: StateManager.getState('translation.currentJob')?.translationId ?? null,
        active: StateManager.getState('translation.isBatchActive'),
        queue: StateManager.getState('files.toProcess').map(f => f.name),
    }),
};

parentPort.on('message', async message => {
    if (message.reply) {
        const { resolve, reject } = pending.get(message.reply);
        pending.delete(message.reply);
        if (message.error) reject(Object.assign(new Error('refused'), message.error));
        else resolve(message.value);
        return;
    }
    parentPort.postMessage({ done: message.id, value: await OPS[message.op](message) });
});
parentPort.postMessage({ ready: true });
