// Main-thread client for rife-worker.js.
import { RIFE_MODEL_URL } from './constants.js';

export class RifeClient {
  /** @param {'gpu'|'cpu'} prefer where the user wants the AI to run ('gpu' falls back to the CPU) */
  constructor(prefer = 'gpu') {
    this.prefer = prefer;
    this.worker = new Worker(new URL('./rife-worker.js', import.meta.url), { type: 'module', name: 'rife' });
    this.nextId = 1;
    this.pending = new Map();
    this.worker.onmessage = (ev) => this.#onMessage(ev.data);
    this.worker.onerror = (ev) => this.#failAll(new Error(`RIFE worker error: ${ev.message || 'unknown'}`));
    this.ready = null;
    this.backend = null;
  }

  /** @returns {Promise<{backend:'webgpu'|'wasm', warmMs:number}>} */
  init() {
    if (!this.ready) {
      const modelUrl = new URL(RIFE_MODEL_URL, document.baseURI).href;
      this.ready = this.#request({ type: 'init', modelUrl, prefer: this.prefer }).then((r) => {
        this.backend = r.backend;
        return r;
      });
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
      .then(() => this.#request({ type: 'frame', a, b, w, h, t }, [a, b]))
      .then((r) => {
        this.backend = r.backend || this.backend;
        return new Uint8ClampedArray(r.rgba);
      });
  }

  terminate() {
    this.worker.terminate();
    this.#failAll(new Error('RIFE worker terminated'));
  }

  #request(msg, transfer = []) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        this.worker.postMessage({ ...msg, id }, transfer);
      } catch (err) {
        this.pending.delete(id);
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
