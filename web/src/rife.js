// Main-thread client for rife-worker.js.
import { RIFE_MODEL_URL } from './constants.js';

// Generous limits: they only exist so a crashed or stuck worker turns into an error instead of a
// run that waits forever. Init covers the 21 MB model download on a slow line plus shader compiles.
const INIT_TIMEOUT_MS = 10 * 60_000;
const FRAME_TIMEOUT_MS = 3 * 60_000;

export class RifeClient {
  /** @param {'gpu'|'cpu'} prefer where the user wants the AI to run ('gpu' falls back to the CPU) */
  constructor(prefer = 'gpu') {
    this.prefer = prefer;
    this.worker = new Worker(new URL('./rife-worker.js', import.meta.url), { type: 'module', name: 'rife' });
    this.nextId = 1;
    this.pending = new Map();
    this.worker.onmessage = (ev) => this.#onMessage(ev.data);
    this.worker.onerror = (ev) => this.#fail(new Error(`RIFE worker error: ${ev.message || 'unknown'}`));
    this.worker.onmessageerror = () => this.#fail(new Error('RIFE worker sent an unreadable message'));
    this.ready = null;
    this.backend = null;
    /** true once the worker crashed, timed out, failed to start or was terminated: make a new client */
    this.broken = false;
  }

  /** @returns {Promise<{backend:'webgpu'|'wasm', warmMs:number}>} */
  init() {
    if (!this.ready) {
      const modelUrl = new URL(RIFE_MODEL_URL, document.baseURI).href;
      this.ready = this.#request({ type: 'init', modelUrl, prefer: this.prefer }, [], INIT_TIMEOUT_MS).then(
        (r) => {
          this.backend = r.backend;
          return r;
        },
        (err) => {
          // Don't keep a failed start (e.g. the model download failed once): the next run gets a fresh worker.
          this.broken = true;
          throw err;
        },
      );
    }
    return this.ready;
  }

  /**
   * @param {Uint8ClampedArray} aRgba pixels of the earlier real frame
   * @param {Uint8ClampedArray} bRgba pixels of the later real frame
   * @param {number} t timestep in (0,1)
   * @returns {Promise<Uint8ClampedArray>} the in-between frame
   */
  interpolate(aRgba, bRgba, w, h, t) {
    // The caller may still need its pixel buffers, so send copies (they are transferred).
    const a = new Uint8ClampedArray(aRgba).buffer;
    const b = new Uint8ClampedArray(bRgba).buffer;
    return this.init()
      .then(() => this.#request({ type: 'frame', a, b, w, h, t }, [a, b], FRAME_TIMEOUT_MS))
      .then((r) => {
        this.backend = r.backend || this.backend;
        return new Uint8ClampedArray(r.rgba);
      });
  }

  terminate() {
    this.#fail(new Error('RIFE worker terminated'));
  }

  #fail(err) {
    this.broken = true;
    this.worker.terminate();
    this.#failAll(err);
  }

  #request(msg, transfer = [], timeoutMs = 0) {
    if (this.broken) return Promise.reject(new Error('The AI engine is not running; please try again.'));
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
          `The AI engine stopped responding (no answer in ${Math.round(timeoutMs / 60_000)} min). Please try again.`)), timeoutMs);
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
