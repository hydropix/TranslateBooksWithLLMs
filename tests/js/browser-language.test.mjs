import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { byId, module } from './browser-stub.mjs';

const { browserTargetLanguage } = await module('utils/browser-language.js');
const { SettingsManager } = await module('core/settings-manager.js');

const template = readFileSync(
    new URL('../../src/web/templates/translation_interface.html', import.meta.url), 'utf8');
const select = template.slice(template.indexOf('id="targetLang"'));
const offered = [...select.slice(0, select.indexOf('</select>')).matchAll(/<option value="([^"]+)"/g)]
    .map(match => match[1]);

const speak = (...languages) =>
    Object.defineProperty(globalThis, 'navigator', { value: { languages }, configurable: true });

function openPage(saved) {
    localStorage.removeItem('tbl_user_preferences_v1');
    if (saved) SettingsManager.saveLocalPreferences({ lastTargetLanguage: saved });
    byId('targetLang').options = offered.map(value => ({ value }));
    byId('targetLang').value = 'Chinese';
    SettingsManager.loadLocalPreferences();
    return byId('targetLang').value;
}

test('the browser language is the first target language', () => {
    speak('fr-FR', 'en');
    assert.equal(openPage(), 'French');
    speak('de');
    assert.equal(openPage(), 'German');
});

test('a saved choice wins', () => {
    speak('fr-FR');
    assert.equal(openPage('Japanese'), 'Japanese');
});

test('regional variants, unlisted languages', () => {
    assert.equal(browserTargetLanguage(['pt-BR']), 'Portuguese (Brazil)');
    assert.equal(browserTargetLanguage(['pt-PT']), 'Portuguese (Portugal)');
    assert.equal(browserTargetLanguage(['zh-Hant-TW']), 'Chinese');
    assert.equal(browserTargetLanguage(['is', 'da']), 'Danish');
    assert.equal(browserTargetLanguage(['is']), 'English');
});

test('every name exists in the target list', () => {
    const tags = 'en zh es fr de ja ko pt pt-BR ru ar it nl pl sv no nb nn da fi el hu cs sk ro bg hr sr uk ca '
        + 'hi bn ur pa ta te mr gu vi th id ms tl fil my fa tr he sw am';
    for (const tag of tags.split(' ')) {
        const name = browserTargetLanguage([tag]);
        assert.ok(offered.includes(name), `${tag} -> ${name}`);
        assert.ok(tag === 'en' || name !== 'English', tag);
    }
});
