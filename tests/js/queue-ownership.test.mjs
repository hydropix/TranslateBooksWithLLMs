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
let started;
let active;

// Wired by index.js in the application.
window.addEventListener('processNextFile', () => BatchController.processNextFileInQueue());
FileUpload.notifyFileListChanged = () => {};
MessageLogger.showMessage = () => {};
MessageLogger.addLog = () => {};
PreflightModal.confirm = async () => true;
TranslationTracker.renderCompletionCard = () => {};
TranslationTracker.isInitialized = () => true;
ApiClient.getActiveTranslations = async () => ({ translations: active });
ApiClient.startTranslation = async config => {
    started.push(config.input_filename);
    return { translation_id: `own-${started.length}` };
};

/** What a reload leaves: the saved storage, with an empty memory. */
async function reload(files) {
    StateManager.setState('translation.currentJob', null);
    StateManager.setState('translation.isBatchActive', false);
    StateManager.setState('files.toProcess', files);
    TranslationTracker._queueJobId = null;
    TranslationTracker._restoreQueueJob();
    await TranslationTracker.restoreActiveTranslation();
}

async function finish(id, status, extra = {}) {
    active = [];
    TranslationTracker.handleTranslationUpdate({ translation_id: id, status, ...extra });
    await settle();
}

const running = id => ({ translation_id: id, status: 'running', input_filename: 'x.txt', file_type: 'txt' });

beforeEach(() => {
    resetDom();
    started = [];
    active = [];
    TranslationTracker.setQueueJob(null);
    StateManager.setState('translation.currentJob', null);
    StateManager.setState('translation.isBatchActive', false);
    byId('llmProvider').value = 'gemini';
    byId('model').value = 'some-model';
    byId('targetLang').value = 'French';
    byId('geminiApiKey').value = 'YOUR_API_KEY_HERE';
});

for (const status of ['completed', 'partial', 'error']) {
    test(`a job of another browser ending as ${status} does not launch the waiting files`, async () => {
        active = [running('foreign')];
        await reload([queued('mine.txt')]);
        assert.equal(StateManager.getState('translation.currentJob').translationId, 'foreign');

        await finish('foreign', status);

        assert.deepEqual(started, []);
        assert.equal(StateManager.getState('translation.isBatchActive'), false);
        assert.equal(StateManager.getState('files.toProcess')[0].status, 'Queued');
    });
}

async function launchTwoFiles() {
    StateManager.setState('files.toProcess', [queued('a.txt'), queued('b.txt')]);
    await BatchController.startBatchTranslation();
    await settle();
    assert.deepEqual(started, ['a.txt']);
}

test('a launched queue goes on by itself', async () => {
    await launchTwoFiles();
    await finish('own-1', 'completed');
    assert.deepEqual(started, ['a.txt', 'b.txt']);
});

test('a launched queue goes on after a reload', async () => {
    await launchTwoFiles();
    active = [running('own-1')];
    await reload([queued('b.txt')]);
    await finish('own-1', 'completed');
    assert.deepEqual(started, ['a.txt', 'b.txt']);
});

test('a queue paused by the provider goes on once its job is resumed', async () => {
    await launchTwoFiles();
    await finish('own-1', 'rate_limited', { error_code: 'provider_access' });
    assert.deepEqual(started, ['a.txt']);
    active = [running('own-1')];
    await reload([queued('b.txt')]);
    await finish('own-1', 'completed');
    assert.deepEqual(started, ['a.txt', 'b.txt']);
});

test('a queue the user stopped waits for Start', async () => {
    await launchTwoFiles();
    await finish('own-1', 'interrupted');
    active = [running('own-1')];
    await reload([queued('b.txt')]);
    await finish('own-1', 'completed');
    assert.deepEqual(started, ['a.txt']);
});

test('an interruption hides the progress panel although files are waiting', async () => {
    await launchTwoFiles();
    assert.equal(byId('progressSection').classList.contains('hidden'), false);
    await finish('own-1', 'interrupted');
    assert.equal(byId('progressSection').classList.contains('hidden'), true);
    await BatchController.startBatchTranslation();
    await settle();
    assert.equal(byId('progressSection').classList.contains('hidden'), false);
});

test('leaving the queue keeps the mark of a tab that went on with it', async () => {
    TranslationTracker.setQueueJob('first');
    localStorage.setItem('tbl_queue_job_v1', 'second');
    TranslationTracker.setQueueJob(null);
    assert.equal(localStorage.getItem('tbl_queue_job_v1'), 'second');
    localStorage.removeItem('tbl_queue_job_v1');
});

// After a restart the server lists no active job and answers 'paused' for the
// one it restored from its checkpoint.
const { LifecycleManager } = await module('utils/lifecycle-manager.js');
LifecycleManager.setDesyncHandlers({
    onTerminalStatus() { assert.fail('not a terminal status'); },
    onJobMissing() { assert.fail('the job exists'); },
    onJobPaused: id => TranslationTracker.releasePausedJob(id),
});
const NOTICES = {
    'the socket reconnection': () => TranslationTracker.resyncCurrentJob(),
    'the periodic check': () => LifecycleManager.checkStateConsistency(),
    'a page reload': () => TranslationTracker.reconcileStateWithServer(),
};

function assertFree() {
    assert.equal(StateManager.getState('translation.currentJob'), null);
    assert.equal(StateManager.getState('translation.isBatchActive'), false);
}

for (const [name, notice] of Object.entries(NOTICES)) {
    test(`a server restart frees the page and its queue (${name})`, async () => {
        await launchTwoFiles();
        ApiClient.getTranslationStatus = async () => ({ status: 'paused', stats: {} });

        await notice();
        assertFree();
        assert.deepEqual(started, ['a.txt'], 'nothing starts without a click');

        await BatchController.startBatchTranslation();
        await settle();
        assert.deepEqual(started, ['a.txt', 'b.txt'], 'Start works again');
    });

    test(`a server restart frees a tab that follows the job of another (${name})`, async () => {
        active = [running('foreign')];
        await reload([queued('mine.txt')]);
        active = [];
        ApiClient.getTranslationStatus = async () => ({ status: 'paused', stats: {} });

        await notice();
        assertFree();
        assert.deepEqual(started, []);
        assert.equal(StateManager.getState('files.toProcess')[0].status, 'Queued');
    });
}

test('the queue goes on when its job is resumed after a server restart', async () => {
    await launchTwoFiles();
    ApiClient.getTranslationStatus = async () => ({ status: 'paused', stats: {} });
    await TranslationTracker.resyncCurrentJob();
    active = [running('own-1')];
    await TranslationTracker.restoreActiveTranslation();
    await finish('own-1', 'completed');
    assert.deepEqual(started, ['a.txt', 'b.txt']);
});

test('a job that waits or runs is left alone', async () => {
    await launchTwoFiles();
    for (const status of ['queued', 'running']) {
        ApiClient.getTranslationStatus = async () => ({ status, stats: {} });
        for (const notice of Object.values(NOTICES)) await notice();
        assert.equal(StateManager.getState('translation.currentJob').translationId, 'own-1');
    }
});
