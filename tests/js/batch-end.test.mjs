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

const queued = name => ({
    name, filePath: `/uploads/${name}`, fileType: 'txt', status: 'Queued', size: 1,
    sourceLanguage: 'English', targetLanguage: 'French', operation: 'translate',
});
const settle = () => new Promise(resolve => setTimeout(resolve, 5));
// t() returns the key in these tests.
const SUCCESS = 'translation:batch_completed';
const FAILED = 'translation:translation_error_msg';
const PARTIAL = 'translation:translation_partial_msg';
let started;
let refused;
let shown;

window.addEventListener('processNextFile', () => BatchController.processNextFileInQueue());
FileUpload.notifyFileListChanged = () => {};
MessageLogger.showMessage = (text, type) => { shown = { text, type }; };
MessageLogger.addLog = () => {};
PreflightModal.confirm = async () => true;
TranslationTracker.renderCompletionCard = () => {};
TranslationTracker.isInitialized = () => true;
ApiClient.getActiveTranslations = async () => ({ translations: [] });
ApiClient.startTranslation = async config => {
    if (refused.includes(config.input_filename)) throw new Error('refused');
    started += 1;
    return { translation_id: `job-${started}` };
};

/** Run one job per status and return the last message on screen. */
async function runBatch(...statuses) {
    StateManager.setState('files.toProcess', statuses.map((_, i) => queued(`${i}.txt`)));
    await BatchController.startBatchTranslation();
    await settle();
    for (const status of statuses.filter(s => s !== 'refused')) {
        const { translationId } = StateManager.getState('translation.currentJob');
        TranslationTracker.handleTranslationUpdate({ translation_id: translationId, status, error: 'x' });
        await settle();
    }
    assert.equal(StateManager.getState('translation.isBatchActive'), false);
    return shown;
}

beforeEach(() => {
    resetDom();
    started = 0;
    refused = [];
    shown = null;
    TranslationTracker.setQueueJob(null);
    StateManager.setState('translation.currentJob', null);
    StateManager.setState('translation.isBatchActive', false);
    byId('llmProvider').value = 'gemini';
    byId('model').value = 'some-model';
    byId('targetLang').value = 'French';
    byId('geminiApiKey').value = 'YOUR_API_KEY_HERE';
});

test('a batch without a failure announces its success', async () => {
    assert.deepEqual(await runBatch('completed', 'completed'), { text: SUCCESS, type: 'success' });
    assert.equal(byId('currentFileProgressTitle').textContent, 'translation:batch_completed_title');
});

test('the error of the only file stays on screen', async () => {
    assert.deepEqual(await runBatch('error'), { text: FAILED, type: 'error' });
    assert.equal(byId('currentFileProgressTitle').textContent,
        'translation:batch_completed_with_issues_title');
});

test('an error is still on screen after the next file succeeded', async () => {
    assert.deepEqual(await runBatch('error', 'completed'), { text: FAILED, type: 'error' });
});

test('an incomplete file is not announced as a success', async () => {
    assert.deepEqual(await runBatch('completed', 'partial'), { text: PARTIAL, type: 'info' });
});

test('several failures are all listed, one per line', async () => {
    const { text, type } = await runBatch('error', 'completed', 'partial');
    assert.deepEqual(text.split('\n'), ['translation:batch_completed_with_issues', FAILED, PARTIAL]);
    assert.equal(type, 'error');
});

test('a file that could not start is still reported at the end', async () => {
    refused = ['0.txt'];
    assert.deepEqual(await runBatch('refused', 'completed'),
        { text: 'translation:init_error_msg', type: 'error' });
});

test('the next batch starts afresh', async () => {
    await runBatch('error');
    assert.deepEqual(await runBatch('completed'), { text: SUCCESS, type: 'success' });
});

test('a failure is remembered after a page reload', async () => {
    const { BatchIssues } = await module('translation/batch-issues.js');
    BatchIssues.add('job-9', 'failed', 'error');
    // The same module with an empty memory.
    const { BatchIssues: reloaded } = await module('translation/batch-issues.js?reload');
    assert.deepEqual(reloaded.list(), [{ id: 'job-9', message: 'failed', type: 'error' }]);
    BatchIssues.resolve('job-9');
    assert.deepEqual(BatchIssues.list(), []);
});
