import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { byId, module, resetDom } from './browser-stub.mjs';

const { MessageLogger } = await module('ui/message-logger.js');
const { StateManager } = await module('core/state-manager.js');
const { TranslationTracker } = await module('translation/translation-tracker.js');

const FILE = 'Movie Subtitles [1].srt';
const shown = () => byId('logContainer').children.map(entry => entry.innerHTML);

beforeEach(() => {
    resetDom();
    MessageLogger.resetProgressTracking();
    StateManager.setState('translation.currentJob',
        { translationId: 'job', fileRef: { name: FILE, fileType: 'srt' } });
});

const receive = (log, level = 'INFO') =>
    TranslationTracker.handleTranslationUpdate({ translation_id: 'job', log, log_entry: { level } });

test('an error is shown whatever the title of the book', () => {
    receive("⚠️ [Gemini] HTTP 401 for model 'x' (attempt 1/2): bad key");
    receive('Subtitle block could not be read', 'ERROR');
    assert.equal(shown().length, 2);
    assert.match(shown()[0], /HTTP 401/);
});

test('a word of the title does not hide an ordinary message', () => {
    receive('Translation interrupted at unit 3/10');
    assert.equal(shown().length, 1);
    MessageLogger.addLog(`Translation submitted for ${FILE}...`, { fileName: FILE });
    assert.equal(shown().length, 2);
});

test('technical messages stay hidden', () => {
    receive('LLM Request');
    receive('Subtitle 3 refined successfully');
    assert.deepEqual(shown(), []);
});

test('multi-line summaries are shown whole', () => {
    receive('=== Placeholder Issues ===\nall good');
    assert.equal(shown().length, 1);
    assert.match(shown()[0], /all good/);
});

test('a refused key is announced as such, not as a rate limit', () => {
    const messages = [];
    const original = MessageLogger.showMessage;
    MessageLogger.showMessage = (text, type) => messages.push([text, type]);
    try {
        TranslationTracker.handleTranslationUpdate({
            translation_id: 'job', status: 'rate_limited', error_code: 'provider_access' });
    } finally {
        MessageLogger.showMessage = original;
    }
    assert.deepEqual(messages[0], ['translation:translation_access_refused_msg', 'error']);
    assert.equal(StateManager.getState('translation.currentJob'), null);
    assert.ok(shown().some(line => line.includes('batch_paused_access_log')));
});
