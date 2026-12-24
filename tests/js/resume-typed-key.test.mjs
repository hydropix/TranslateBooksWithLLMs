import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { byId, module, resetDom } from './browser-stub.mjs';

const { StateManager } = await module('core/state-manager.js');
const { ApiClient } = await module('core/api-client.js');
const { ResumeManager } = await module('translation/resume-manager.js');
const { MessageLogger } = await module('ui/message-logger.js');

const KEY = 'YOUR_API_KEY_HERE';
const OPENAI_URL = 'https://api.openai.com/v1/chat/completions';
let sent;
let printed;
let config;

globalThis.confirm = () => true;
console.error = () => {};

beforeEach(() => {
    resetDom();
    StateManager.setState('translation.hasActive', false);
    sent = [];
    printed = [];
    config = { llm_provider: 'gemini' };
    MessageLogger.addLog = text => printed.push(text);
    MessageLogger.showMessage = text => printed.push(text);
    ApiClient.getResumableJobs = async () => ({ resumable_jobs: [{ translation_id: 'job-1', config }] });
    // Refused on purpose: only the request matters here.
    ApiClient.resumeJob = async (id, body) => { sent.push(body); throw new Error('stop'); };
});

test('the typed key goes with the resume request, and nowhere else', async () => {
    byId('geminiApiKey').value = ` ${KEY} `;
    await ResumeManager.resumeJob('job-1');
    assert.deepEqual(sent, [{ api_key: KEY }]);
    assert.ok(printed.length > 0 && printed.every(text => !text.includes(KEY)));
});

test('an empty field leaves the key of .env in charge', async () => {
    byId('geminiApiKey').dataset.envConfigured = 'true';
    await ResumeManager.resumeJob('job-1');
    assert.deepEqual(sent, [null]);
});

test('the key typed for another provider is not sent', async () => {
    byId('mistralApiKey').value = KEY;
    await ResumeManager.resumeJob('job-1');
    assert.deepEqual(sent, [null]);
});

test('an openai key only follows the endpoint it was typed for', async () => {
    byId('openaiApiKey').value = KEY;
    byId('openaiEndpoint').value = OPENAI_URL;
    config = { llm_provider: 'openai', llm_api_endpoint: 'http://192.168.1.5:1234/v1/chat/completions' };
    await ResumeManager.resumeJob('job-1');
    config = { llm_provider: 'openai', llm_api_endpoint: `${OPENAI_URL}/` };
    await ResumeManager.resumeJob('job-1');
    assert.deepEqual(sent, [null, { api_key: KEY }]);
});

test('a changed model uses the key of its own provider, the panel key first', async () => {
    byId('geminiApiKey').value = 'unused';
    byId('mistralApiKey').value = KEY;
    await ResumeManager.resumeJob('job-1', { llm_provider: 'mistral', model: 'm' });
    await ResumeManager.resumeJob('job-1', { llm_provider: 'mistral', model: 'm', api_key: 'panel' });
    assert.deepEqual(sent, [
        { llm_provider: 'mistral', model: 'm', api_key: KEY },
        { llm_provider: 'mistral', model: 'm', api_key: 'panel' },
    ]);
});
