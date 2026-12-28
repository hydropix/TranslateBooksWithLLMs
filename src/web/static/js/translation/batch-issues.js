/**
 * Files of the running batch that failed or came out incomplete.
 *
 * The end of the batch reads it back, so that the success banner never replaces
 * the reason of a failure. Kept in sessionStorage: it belongs to this tab and
 * survives a page reload in the middle of a batch.
 */

const STORAGE_KEY = 'tbl_batch_issues_v1';

// Used alone when sessionStorage is not available.
let issues = null;

function load() {
    if (issues) return issues;
    try {
        const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY));
        issues = Array.isArray(saved) ? saved : [];
    } catch {
        issues = [];
    }
    return issues;
}

function save(next) {
    issues = next;
    try {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
        // The copy in memory is enough until the next reload.
    }
}

export const BatchIssues = {
    /**
     * @param {string} id - Job id, or file name when no job was created
     * @param {string} message - Message shown to the user for this file
     * @param {string} type - Its message type ('error', 'info')
     */
    add(id, message, type) {
        save([...load().filter(issue => issue.id !== id), { id, message, type }]);
    },

    /** Forget a file that succeeded after all (job resumed by hand). */
    resolve(id) {
        if (load().some(issue => issue.id === id)) {
            save(load().filter(issue => issue.id !== id));
        }
    },

    list: () => load(),

    clear() {
        save([]);
    },
};
