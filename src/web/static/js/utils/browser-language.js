/**
 * Browser language -> target language name, as listed in #targetLang.
 */

const LANGUAGE_NAMES = {
    en: 'English', zh: 'Chinese', es: 'Spanish', fr: 'French', de: 'German',
    ja: 'Japanese', ko: 'Korean', pt: 'Portuguese (Portugal)', ru: 'Russian', ar: 'Arabic',
    it: 'Italian', nl: 'Dutch', pl: 'Polish', sv: 'Swedish',
    no: 'Norwegian', nb: 'Norwegian', nn: 'Norwegian', da: 'Danish', fi: 'Finnish',
    el: 'Greek', hu: 'Hungarian', cs: 'Czech', sk: 'Slovak', ro: 'Romanian',
    bg: 'Bulgarian', hr: 'Croatian', sr: 'Serbian', uk: 'Ukrainian', ca: 'Catalan',
    hi: 'Hindi', bn: 'Bengali', ur: 'Urdu', pa: 'Punjabi', ta: 'Tamil', te: 'Telugu',
    mr: 'Marathi', gu: 'Gujarati', vi: 'Vietnamese', th: 'Thai',
    id: 'Indonesian', ms: 'Malay', tl: 'Tagalog', fil: 'Tagalog', my: 'Burmese',
    fa: 'Persian', tr: 'Turkish', he: 'Hebrew', sw: 'Swahili', am: 'Amharic',
};

/**
 * @param {readonly string[]} [tags] - BCP 47 tags, preferred language first
 * @returns {string} First language of the browser the list offers, else English
 */
export function browserTargetLanguage(tags = navigator.languages || [navigator.language]) {
    for (const tag of tags) {
        const normalized = String(tag || '').toLowerCase();
        if (normalized === 'pt-br') return 'Portuguese (Brazil)';
        const name = LANGUAGE_NAMES[normalized.split('-')[0]];
        if (name) return name;
    }
    return 'English';
}
