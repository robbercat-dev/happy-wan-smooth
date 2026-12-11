// Main-thread clients for flow-worker.js. The pool runs 1-3 workers so the 500+ pair flow pass
// can use several cores (the reference uses --jobs 3 for rendering, not flow, but the flow pass
// is the slowest part in the browser).
import { OPENCV_URL } from './constants.js';

// Only there so a crashed or stuck worker becomes an error instead of an endless wait.
const INIT_TIMEOUT_MS = 5 * 60_000; // OpenCV.js download (~10 MB) + compile
const JOB_TIMEOUT_MS = 2 * 60_000; // one frame pair

class FlowWorker {
  constructor(name) {
    const url = new URL('./flow-worker.js', import.meta.url);
    url.searchParams.set('opencv', OPENCV_URL);
    this.worker = new Worker(url, { name });
    this.nextId = 1;
    this.pending = new Map();
    this.worker.onmessage = (ev) => this.#onMessage(ev.data);
    this.worker.onerror = (ev) => this.#fail(new Error(`flow worker error: ${ev.message || 'unknown'}`));
    this.worker.onmessageerror = () => this.#fail(new Error('flow worker sent an unreadable message'));
    this.ready = null;
    /** true once the worker crashed, timed out, failed to start or was terminated */
    this.broken = false;
  }

  init() {
    if (!this.ready) {
      this.ready = this.#request({ type: 'init' }, [], INIT_TIMEOUT_MS).catch((err) => {
        this.broken = true; // e.g. OpenCV failed to load once: the pool is rebuilt on the next run
        throw err;
      });
    }
    return this.ready;
  }

  /** Gray frames are copied before transfer: callers pass subarrays of one big buffer. */
  stats(aGray, bGray, w, h) {
    const a = aGray.slice().buffer;
    const b = bGray.slice().buffer;
    return this.init().then(() => this.#request({ type: 'stats', a, b, w, h }, [a, b], JOB_TIMEOUT_MS));
  }

  project(startGray, periodGray, offsetGrays, w, h) {
    const bufs = [startGray, periodGray, ...offsetGrays].map((g) => g.slice().buffer);
    return this.init().then(() => this.#request({ type: 'project', bufs, w, h }, bufs, JOB_TIMEOUT_MS));
  }

  fixMask(aGray, bGray, w, h) {
    const a = aGray.slice().buffer;
    const b = bGray.slice().buffer;
    return this.init().then(() => this.#request({ type: 'fixmask', a, b, w, h }, [a, b], JOB_TIMEOUT_MS));
  }

  terminate() {
    this.#fail(new Error('flow worker terminated'));
  }

  #fail(err) {
    this.broken = true;
    this.worker.terminate();
    this.#failAll(err);
  }

  #request(msg, transfer = [], timeoutMs = 0) {
    if (this.broken) return Promise.reject(new Error('The motion analysis engine is not running; please try again.'));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      let timer = 0;
      const settle = (fn) => (value) => {
        clearTimeout(timer);
        fn(value);
      };
      this.pending.set(id, { resolve: settle(resolve), reject: settle(reject) });
      if (timeoutMs) {
        timer = setTimeout(() => this.#fail(new Error(
          `The motion analysis engine stopped responding (no answer in ${Math.round(timeoutMs / 60_000)} min). Please try again.`)), timeoutMs);
      }
      try {
        this.worker.postMessage({ ...msg, id }, transfer);
      } catch (err) {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(err);
      }
    });
  }

  #onMessage(data) {
    const entry = this.pending.get(data.id);
    if (!entry) return;
    this.pending.delete(data.id);
    if (data.type === 'error') entry.reject(new Error(data.error));
    else entry.resolve(data);
  }

  #failAll(err) {
    for (const { reject } of this.pending.values()) reject(err);
    this.pending.clear();
  }
}

export class FlowPool {
  /** @param {number} size number of workers (1 is enough for small clips / weak machines) */
  constructor(size = 1) {
    this.workers = Array.from({ length: Math.max(1, size) }, (_, i) => new FlowWorker(`flow-${i}`));
    this.cursor = 0;
  }

  init() {
    return Promise.all(this.workers.map((w) => w.init()));
  }

  /** Any worker crashed / failed to start: the caller should build a new pool. */
  get broken() {
    return this.workers.some((w) => w.broken);
  }

  async stats(aGray, bGray, w, h) {
    const w0 = this.workers[this.cursor++ % this.workers.length];
    return (await w0.stats(aGray, bGray, w, h)).stats;
  }

  async project(startGray, periodGray, offsetGrays, w, h) {
    const w0 = this.workers[this.cursor++ % this.workers.length];
    const r = await w0.project(startGray, periodGray, offsetGrays, w, h);
    return { valid: r.valid, est: r.est };
  }

  /** Unreliable-pixel masks for one RIFE pair, both presets: {strong:{area, mask}, light:{area, mask}}. */
  async fixMask(aGray, bGray, w, h) {
    const w0 = this.workers[this.cursor++ % this.workers.length];
    const r = await w0.fixMask(aGray, bGray, w, h);
    const unpack = (e) => ({ area: e.area, mask: e.mask ? new Uint8Array(e.mask) : null });
    return { strong: unpack(r.strong), light: unpack(r.light) };
  }

  /**
   * Run `job(item, k)` for every item with one job in flight per worker, so all workers are busy.
   * `job` must pick its worker through this pool (stats / project / fixMask). Stops early when
   * `isCancelled()` turns true; returns false then.
   */
  async forEach(items, job, isCancelled = () => false) {
    let next = 0;
    let stop = false;
    const lane = async () => {
      while (!stop && next < items.length) {
        if (isCancelled()) { stop = true; return; }
        const k = next++;
        await job(items[k], k);
      }
    };
    await Promise.all(this.workers.map(() => lane()));
    return !stop && !isCancelled();
  }

  terminate() {
    for (const w of this.workers) w.terminate();
  }
}

/** Choose a pool size: flow is the bottleneck, so use up to 3 workers on capable machines. */
/** Phone or tablet (iPadOS reports a Mac, so touch + Mac counts too). */
export function isPhone() {
  const ua = navigator.userAgent || '';
  return Boolean(navigator.userAgentData?.mobile || /iPhone|iPad|iPod|Android/i.test(ua) ||
    (navigator.maxTouchPoints > 1 && /Macintosh/.test(ua)));
}

export function defaultFlowPoolSize() {
  // Each worker holds its own OpenCV heap (~100 MB): phones and low-memory machines get one.
  if (isPhone() || (navigator.deviceMemory && navigator.deviceMemory <= 4)) return 1;
  const cores = navigator.hardwareConcurrency || 4;
  return cores >= 8 ? 3 : cores >= 4 ? 2 : 1;
}
