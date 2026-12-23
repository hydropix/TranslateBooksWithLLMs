import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { module } from './browser-stub.mjs';

const { StateManager } = await module('core/state-manager.js');
const { ApiClient } = await module('core/api-client.js');
const { TranslationTracker } = await module('translation/translation-tracker.js');
const { LifecycleManager } = await module('utils/lifecycle-manager.js');
const { MessageLogger } = await module('ui/message-logger.js');

const realGetStatus = ApiClient.getTranslationStatus;
const STATUS = {
    status: 'partial',
    result_preview: 'preview',
    stats: { failed_chunks: 2 },
    error: null,
    error_code: null,
    output_filepath: 'C:\\out\\book (French).txt',
    config: {
        output_filename: 'book (French).txt', file_type: 'txt', model: 'some-model',
        llm_provider: 'ollama', llm_api_endpoint: 'http://localhost:11434/api/generate',
    },
};
const EXPECTED = {
    translation_id: 'job-1',
    status: 'partial',
    result: 'preview',
    stats: { failed_chunks: 2 },
    output_filename: 'book (French).txt',
    output_dir: 'C:\\out',
    file_type: 'txt',
    model: 'some-model',
    llm_provider: 'ollama',
    llm_api_endpoint: 'http://localhost:11434/api/generate',
};

let reloads;
let health;
window.location.reload = () => { reloads += 1; };
ApiClient.healthCheck = async () => health();
MessageLogger.addLog = () => {};
console.warn = () => {};
console.error = () => {};

const unauthorized = async () => { throw Object.assign(new Error('Unauthorized'), { status: 401 }); };

beforeEach(() => {
    reloads = 0;
    StateManager.setState('translation.currentJob',
        { translationId: 'job-1', fileRef: { name: 'book.txt', fileType: 'txt' } });
    StateManager.setState('translation.isBatchActive', true);
});

test('the status is asked without the log lines', async () => {
    const urls = [];
    globalThis.fetch = async url => {
        urls.push(url);
        return { ok: true, headers: { get: () => 'application/json' }, json: async () => ({}) };
    };

    await realGetStatus.call(ApiClient, 'job-1');

    assert.deepEqual(urls, ['http://localhost:5000/api/translation/job-1?logs=0']);
});

test('a 401 reloads the page only when the server is another one', async () => {
    ApiClient.getTranslationStatus = unauthorized;
    health = () => ({ session_id: 111 });
    await LifecycleManager.getServerSessionCheck();
    // Another tab of the restarted server overwrites the shared storage.
    localStorage.setItem('tbl_server_session_id_v1', '222');

    await LifecycleManager.checkStateConsistency();
    assert.equal(reloads, 0, 'same server');

    health = () => { throw new Error('offline'); };
    await LifecycleManager.checkStateConsistency();
    assert.equal(reloads, 0, 'server unreachable');

    health = () => ({ session_id: 222 });
    await LifecycleManager.checkStateConsistency();
    assert.equal(reloads, 1, 'restarted server');
});

test('a resync after a lost connection replays a complete payload', async () => {
    ApiClient.getActiveTranslations = async () => ({ translations: [] });
    ApiClient.getTranslationStatus = async () => STATUS;
    const seen = [];
    TranslationTracker.handleTranslationUpdate = data => seen.push(data);

    await TranslationTracker.resyncCurrentJob();

    assert.deepEqual(seen, [EXPECTED]);
});

test('the periodic check hands over the same payload, error code included', async () => {
    ApiClient.getTranslationStatus = async () => ({ ...STATUS, status: 'rate_limited', error_code: 'provider_access' });
    const seen = [];
    LifecycleManager.setDesyncHandlers({ onTerminalStatus: data => seen.push(data), onJobMissing() {} });

    await LifecycleManager.checkStateConsistency();

    assert.deepEqual(seen, [{ ...EXPECTED, status: 'rate_limited', error_code: 'provider_access' }]);
});
