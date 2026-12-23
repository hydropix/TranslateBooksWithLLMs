import assert from 'node:assert/strict';
import { test } from 'node:test';

import { module } from './browser-stub.mjs';

const { buildSourceEncodingNotice } = await module('files/source-encoding.js');
const { buildTerminalPayload } = await module('translation/job-status.js');

const text = notice => notice.children[1].textContent;

test('an old text file gets a notice, a UTF-8 file none', () => {
    assert.equal(buildSourceEncodingNotice(null), null);
    assert.equal(buildSourceEncodingNotice(undefined), null);
    assert.equal(text(buildSourceEncodingNotice({ codec: 'cp1251', name: 'Windows-1251', unreadable: 0 })),
        'translation:source_encoding_guessed');
});

test('unreadable characters are told, alone for a damaged UTF-8 file', () => {
    assert.equal(text(buildSourceEncodingNotice({ codec: 'cp1251', name: 'Windows-1251', unreadable: 2 })),
        'translation:source_encoding_guessed translation:source_encoding_unreadable');
    assert.equal(text(buildSourceEncodingNotice({ codec: 'utf-8', name: 'UTF-8', unreadable: 2 })),
        'translation:source_encoding_unreadable');
});

test('the completion card gets the encoding after a lost connection too', () => {
    const encoding = { codec: 'cp1251', name: 'Windows-1251', unreadable: 0 };
    const payload = buildTerminalPayload('job-1', { status: 'completed', config: { source_encoding: encoding } });
    assert.deepEqual(payload.source_encoding, encoding);
});
