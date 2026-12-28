/** Two tabs of one browser on one queue, each file translated once. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, test } from 'node:test';
import { Worker } from 'node:worker_threads';

const queued = name => ({
    name, filePath: `/uploads/${name}`, fileType: 'txt', status: 'Queued', size: 1,
    sourceLanguage: 'English', targetLanguage: 'French', operation: 'translate',
});
const settle = () => new Promise(resolve => setTimeout(resolve, 150));

let storage;
let jobs;
let tabs;
let session;

/** Same contract as POST /api/translate (test_queue_entry_submitted_once.py). */
const SERVER = {
    startTranslation(config) {
        const existing = config.skip_if_submitted && jobs.find(j => j.path === config.file_path);
        if (existing) return { translation_id: existing.id, already_submitted: true };
        const job = { id: `job-${jobs.length + 1}`, name: config.input_filename,
                      path: config.file_path, status: 'running' };
        jobs.push(job);
        return { translation_id: job.id };
    },
    getActiveTranslations: () => ({
        translations: jobs.filter(j => j.status === 'running').map(j => ({
            translation_id: j.id, status: j.status, input_filename: j.name, file_type: 'txt' })),
    }),
    getTranslationStatus(id) {
        const job = jobs.find(j => j.id === id);
        if (!job) throw { status: 404 };
        return { status: job.status, stats: {} };
    },
    healthCheck: () => ({ session_id: session }),
};

async function openTab() {
    const worker = new Worker(new URL('./tab-worker.mjs', import.meta.url), { workerData: { storage } });
    const waiting = new Map();
    let ids = 0;
    await new Promise((resolve, reject) => {
        worker.on('error', reject);
        worker.on('message', message => {
            if (message.ready) resolve();
            else if (message.done) waiting.get(message.done)(message.value);
            else {
                let answer;
                try { answer = { value: SERVER[message.method](...message.args) }; } catch (error) { answer = { error }; }
                worker.postMessage({ reply: message.call, ...answer });
            }
        });
    });
    const run = (op, extra = {}) => new Promise(resolve => {
        waiting.set(++ids, resolve);
        worker.postMessage({ id: ids, op, ...extra });
    });
    const tab = { run, close: () => { tabs = tabs.filter(t => t !== tab); return worker.terminate(); } };
    tabs.push(tab);
    await run('load');
    return tab;
}

async function finish(id, status = 'completed') {
    jobs.find(j => j.id === id).status = status;
    await Promise.all(tabs.map(tab => tab.run('event', { data: { translation_id: id, status } })));
    await settle();
}

const sent = () => jobs.map(j => j.name);

beforeEach(() => {
    storage = new SharedArrayBuffer(1 << 17);
    const saved = JSON.stringify({
        tbl_file_queue: JSON.stringify(['a.txt', 'b.txt', 'c.txt'].map(queued)) });
    new Int32Array(storage, 0, 2)[1] = saved.length;
    new Uint16Array(storage, 8).set(Array.from(saved, c => c.charCodeAt(0)));
    jobs = [];
    tabs = [];
    session = 'one';
});
afterEach(() => Promise.all(tabs.map(tab => tab.close())));

/** A launches the queue, B is reloaded during the first file. */
async function twoTabsOnFirstFile() {
    const a = await openTab();
    await a.run('start');
    await settle();
    const b = await openTab();
    assert.equal((await b.run('state')).job, 'job-1');
    return [a, b];
}

test('a tab reloaded during the queue does not send the next files again', async () => {
    const [a, b] = await twoTabsOnFirstFile();
    await finish('job-1');
    assert.deepEqual(sent(), ['a.txt', 'b.txt']);
    for (const tab of [a, b]) assert.equal((await tab.run('state')).job, 'job-2');
    await finish('job-2');
    await finish('job-3');
    assert.deepEqual(sent(), ['a.txt', 'b.txt', 'c.txt']);
    for (const tab of [a, b]) assert.deepEqual(await tab.run('state'), { job: null, active: false, queue: [] });
});

test('two reloaded tabs send the next file once after a server restart and a resume', async () => {
    let [a, b] = await twoTabsOnFirstFile();
    session = 'two';
    jobs[0].status = 'paused';
    await a.close();
    await b.close();
    a = await openTab();
    b = await openTab();
    await settle();
    assert.deepEqual(sent(), ['a.txt'], 'nothing starts without a click');

    jobs[0].status = 'running';
    await a.run('adopt');
    await b.run('adopt');
    await finish('job-1');
    assert.deepEqual(sent(), ['a.txt', 'b.txt']);
});

test('the queue goes on when the tab that launched it is closed', async () => {
    const [a] = await twoTabsOnFirstFile();
    await a.close();
    await finish('job-1');
    await finish('job-2');
    assert.deepEqual(sent(), ['a.txt', 'b.txt', 'c.txt']);
});

test('an interruption stops the queue in both tabs until Start', async () => {
    const [a, b] = await twoTabsOnFirstFile();
    await finish('job-1', 'interrupted');
    assert.deepEqual(sent(), ['a.txt']);
    for (const tab of [a, b]) assert.equal((await tab.run('state')).active, false);
    await b.run('start');
    await settle();
    assert.deepEqual(sent(), ['a.txt', 'b.txt']);
});

test('Start in a tab with an old list does not pay again for finished files', async () => {
    const b = await openTab();
    const a = await openTab();
    await a.run('start');
    await settle();
    await finish('job-1');
    await finish('job-2');
    await b.run('start');
    await settle();
    assert.deepEqual(sent(), ['a.txt', 'b.txt', 'c.txt']);
    assert.equal((await b.run('state')).job, 'job-3');
});
