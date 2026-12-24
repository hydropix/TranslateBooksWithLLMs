import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { byId, module, resetDom } from './browser-stub.mjs';

const { StateManager } = await module('core/state-manager.js');
const { ApiClient } = await module('core/api-client.js');
const { FileUpload } = await module('files/file-upload.js');
const { BatchController } = await module('translation/batch-controller.js');
const { TranslationTracker } = await module('translation/translation-tracker.js');
const { MessageLogger } = await module('ui/message-logger.js');
const { PreflightModal } = await module('ui/preflight-modal.js');

const files = () => StateManager.getState('files.toProcess');
const queued = name => ({
    name, filePath: `/uploads/${name}`, fileType: 'txt', status: 'Queued', size: 1,
    sourceLanguage: 'English', targetLanguage: 'French', operation: 'translate',
});
let messages;
let started;

beforeEach(() => {
    resetDom();
    StateManager.setState('files.toProcess', []);
    StateManager.setState('translation.currentJob', null);
    StateManager.setState('translation.isBatchActive', false);
    messages = [];
    started = [];
    MessageLogger.showMessage = (text, type) => messages.push({ text, type });
    TranslationTracker.isInitialized = () => true;
    PreflightModal.confirm = async () => true;
    // The list rendering needs a real DOM; the state is what is tested here.
    FileUpload.notifyFileListChanged = () => {};
    ApiClient.startTranslation = async config => {
        started.push(config.input_filename);
        return { translation_id: `job-${started.length}` };
    };
    byId('llmProvider').value = 'gemini';
    byId('model').value = 'some-model';
    byId('sourceLang').value = 'English';
    byId('targetLang').value = 'French';
    byId('geminiApiKey').value = 'YOUR_API_KEY_HERE';
});

function deferredUploads() {
    const pending = new Map();
    ApiClient.uploadFile = file => new Promise(resolve => {
        pending.set(file.name, () => resolve({ file_path: `/uploads/${file.name}`, file_type: 'txt' }));
    });
    return pending;
}

test('two drops in quick succession keep every file', async () => {
    const pending = deferredUploads();
    const drops = [FileUpload.handleFiles([{ name: 'a.txt', size: 1 }]),
                   FileUpload.handleFiles([{ name: 'b.txt', size: 1 }])];
    pending.get('b.txt')();
    pending.get('a.txt')();
    await Promise.all(drops);
    assert.deepEqual(files().map(f => f.name).sort(), ['a.txt', 'b.txt']);
});

test('a file removed during an upload does not come back', async () => {
    StateManager.setState('files.toProcess', [queued('old.txt')]);
    const pending = deferredUploads();
    const drop = FileUpload.handleFiles([{ name: 'new.txt', size: 1 }]);
    StateManager.setState('files.toProcess', []);
    pending.get('new.txt')();
    await drop;
    assert.deepEqual(files().map(f => f.name), ['new.txt']);
});

test('the same file dropped twice at once is listed once', async () => {
    const uploads = [];
    ApiClient.uploadFile = file => new Promise(resolve => uploads.push(
        () => resolve({ file_path: `/uploads/${file.name}`, file_type: 'txt' })));
    const drops = [1, 2].map(() => FileUpload.handleFiles([{ name: 'a.txt', size: 1 }]));
    uploads.forEach(finish => finish());
    await Promise.all(drops);
    assert.equal(files().length, 1);
});

test('a missing API key leaves the files queued, and Start works once it is set', async () => {
    StateManager.setState('files.toProcess', [queued('a.txt'), queued('b.txt')]);
    byId('geminiApiKey').value = '';
    await BatchController.startBatchTranslation();
    assert.deepEqual(files().map(f => f.status), ['Queued', 'Queued']);
    assert.equal(messages.at(-1).type, 'error');
    assert.equal(StateManager.getState('translation.isBatchActive'), false);

    byId('geminiApiKey').value = 'YOUR_API_KEY_HERE';
    await BatchController.startBatchTranslation();
    await new Promise(setImmediate);
    assert.deepEqual(started, ['a.txt']);
    assert.ok(!messages.some(m => m.type === 'success'));
});

test('a key cleared during the batch stops it without losing the queue', async () => {
    StateManager.setState('files.toProcess', [queued('b.txt')]);
    StateManager.setState('translation.isBatchActive', true);
    byId('geminiApiKey').value = '';
    await BatchController.processNextFileInQueue();
    assert.deepEqual(files().map(f => f.status), ['Queued']);
    assert.equal(StateManager.getState('translation.isBatchActive'), false);
    assert.equal(messages.at(-1).type, 'error');
});

test('files that failed to start are sent again by the next Start', async () => {
    StateManager.setState('files.toProcess', [
        { ...queued('a.txt'), status: 'Error: Missing API key' },
        { ...queued('b.txt'), status: 'Initiation Error' }]);
    await BatchController.startBatchTranslation();
    await new Promise(setImmediate);
    assert.deepEqual(started, ['a.txt']);
    assert.deepEqual(files().map(f => [f.name, f.status]), [['b.txt', 'Queued']]);
});

test('Start never announces a success when no file can be started', async () => {
    StateManager.setState('files.toProcess', [{ ...queued('a.txt'), status: 'Path Error' }]);
    await BatchController.startBatchTranslation();
    assert.deepEqual(started, []);
    assert.deepEqual(messages.map(m => m.type), ['error']);
});
