/**
 * Notice shown for a text file that is not in UTF-8: the server guessed its
 * encoding, so some accents may be wrong. Used by the file list and by the
 * completion card, which both render again when the UI language changes.
 */

import { t } from '../i18n/i18n.js';

/**
 * @param {{codec: string, name: string, unreadable: number}|null|undefined} source
 *        `source_encoding` of the upload response or of the finished job
 * @returns {HTMLElement|null} Null for a UTF-8 or UTF-16 file
 */
export function buildSourceEncodingNotice(source) {
    if (!source || !source.name) return null;

    const sentences = source.codec === 'utf-8'
        ? []
        : [t('translation:source_encoding_guessed', { encoding: source.name })];
    if (source.unreadable > 0) {
        sentences.push(t('translation:source_encoding_unreadable', { total: source.unreadable }));
    }

    const notice = document.createElement('div');
    notice.className = 'source-encoding-notice';
    const icon = document.createElement('span');
    icon.className = 'material-symbols-outlined';
    icon.setAttribute('aria-hidden', 'true');
    icon.textContent = 'warning';
    const text = document.createElement('span');
    text.textContent = sentences.join(' ');
    notice.appendChild(icon);
    notice.appendChild(text);
    return notice;
}
