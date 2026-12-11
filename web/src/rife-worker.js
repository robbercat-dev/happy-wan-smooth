/* RIFE interpolation worker (module worker: onnxruntime-web is an ES module).
 *
 * Runs models/rife49.onnx (RIFE 4.9) with the WebGPU execution provider and falls back to wasm
 * (with a visible warning in the UI) when WebGPU is unavailable or an op is unsupported.
 *
 * Messages:
 *   {type:'init', modelUrl, prefer}                    -> {type:'ready', backend, warmMs}
 *       prefer: 'gpu' (WebGPU when there is an adapter, else wasm) | 'cpu' (always wasm)
 *   {type:'frame', a, b, w, h, t}                      -> {type:'frame', rgba, ms}
 *   a/b are transferred RGBA ArrayBuffers (w*h*4); rgba is the reply in the same layout.
 */
import { ORT_URL, ORT_WASM_BASE } from './constants.js';

let ort = null;
let session = null;
let backend = 'wasm'; // resolved in init(): 'webgpu' only if an adapter really exists
let warmMs = 0;
let modelBuffer = null;

/** Prefer WebGPU, but only when the browser exposes a real adapter. */
async function pickBackend() {
  if (!('gpu' in navigator)) return 'wasm';
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return 'wasm';
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : null);
    console.info('RIFE: WebGPU adapter', info ? JSON.stringify(info) : 'available');
    return 'webgpu';
  } catch (err) {
    console.warn('RIFE: no WebGPU adapter, using wasm', err);
    return 'wasm';
  }
}

async function init(modelUrl, prefer = 'gpu') {
  const started = Date.now();
  ort = await import(ORT_URL);
  ort.env.wasm.wasmPaths = ORT_WASM_BASE;
  // Wasm threads need SharedArrayBuffer, i.e. cross-origin isolation (tools/serve.py sets the
  // COOP/COEP headers). Without it, one thread still works; say so instead of failing.
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1))
    : 1;
  ort.env.logLevel = 'error';
  // No Referer: Hugging Face rejects some hosts (e.g. *.workers.dev previews) by referrer, and it doesn't need to
  // know which page the visitor is on.
  const res = await fetch(modelUrl, { cache: 'force-cache', referrerPolicy: 'no-referrer' });
  if (!res.ok) throw new Error(`Could not download the AI model (HTTP ${res.status}).`);
  modelBuffer = new Uint8Array(await res.arrayBuffer());
  backend = prefer === 'cpu' ? 'wasm' : await pickBackend();
  session = await createSession();
  // Warm-up: compiles the WebGPU shaders (seconds on the first run) and proves the backend works.
  try {
    await runTensors(zeros(96 * 160), zeros(96 * 160), 160, 96, 0.5);
  } catch (err) {
    if (backend === 'webgpu') {
      console.warn('WebGPU inference failed during warm-up, falling back to wasm:', err);
      backend = 'wasm';
      session = await createSession();
      await runTensors(zeros(96 * 160), zeros(96 * 160), 160, 96, 0.5);
    } else {
      throw err;
    }
  }
  warmMs = Date.now() - started;
  return { backend, warmMs };
}

function zeros(n) {
  return new Float32Array(3 * n);
}

async function createSession() {
  if (backend === 'webgpu') {
    try {
      const session = await ort.InferenceSession.create(modelBuffer, {
        graphOptimizationLevel: 'all',
        executionProviders: ['webgpu'],
      });
      return session;
    } catch (err) {
      console.warn('WebGPU session could not be created, falling back to wasm:', err);
      backend = 'wasm';
    }
  }
  // No memory arena / pattern planning: they keep the peak allocation reserved for the session's life.
  // Without them the CPU path needs far less memory (phones kill tabs that grow too big), at almost no speed cost.
  return ort.InferenceSession.create(modelBuffer, {
    graphOptimizationLevel: 'all',
    executionProviders: ['wasm'],
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
}

/**
 * RGBA (sRGB bytes) -> planar RGB float32 in 0..1, exactly what the model wants ([1,3,H,W]).
 */
function rgbaToPlanar(rgba, w, h) {
  const n = w * h;
  const out = new Float32Array(3 * n);
  const scale = 1 / 255;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    out[i] = rgba[p] * scale;
    out[n + i] = rgba[p + 1] * scale;
    out[2 * n + i] = rgba[p + 2] * scale;
  }
  return out;
}

/** Planar float output -> RGBA bytes, clamped (RIFE can overshoot slightly). */
function planarToRgba(data, w, h) {
  const n = w * h;
  const out = new Uint8ClampedArray(n * 4);
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    out[p] = data[i] * 255;
    out[p + 1] = data[n + i] * 255;
    out[p + 2] = data[2 * n + i] * 255;
    out[p + 3] = 255;
  }
  return out;
}

async function runTensors(aPlanar, bPlanar, w, h, t) {
  const feeds = {
    img0: new ort.Tensor('float32', aPlanar, [1, 3, h, w]),
    img1: new ort.Tensor('float32', bPlanar, [1, 3, h, w]),
    timestep: new ort.Tensor('float32', Float32Array.of(t), [1]),
  };
  const results = await session.run(feeds);
  const key = session.outputNames && session.outputNames[0] ? session.outputNames[0] : 'output';
  return results[key].data;
}

/** Pad to a multiple of 32 (only used if the model rejects the raw size). */
const pad32 = (x) => Math.ceil(x / 32) * 32;

function padPlanar(src, w, h, pw, ph) {
  if (pw === w && ph === h) return src;
  const n = w * h;
  const out = new Float32Array(3 * pw * ph);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < ph; y++) {
      const sy = Math.min(h - 1, y);
      for (let x = 0; x < pw; x++) {
        const sx = Math.min(w - 1, x);
        out[c * pw * ph + y * pw + x] = src[c * n + sy * w + sx];
      }
    }
  }
  return out;
}

function cropPlanar(src, w, h, pw, ph) {
  const n = w * h;
  const out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    for (let y = 0; y < h; y++) {
      out.set(src.subarray(c * pw * ph + y * pw, c * pw * ph + y * pw + w), c * n + y * w);
    }
  }
  return out;
}

async function interpolate(aRgba, bRgba, w, h, t) {
  const A = rgbaToPlanar(aRgba, w, h);
  const B = rgbaToPlanar(bRgba, w, h);
  if (w % 32 === 0 && h % 32 === 0) {
    return planarToRgba(await runTensors(A, B, w, h, t), w, h);
  }
  // RIFE's encoder/decoder stack needs sizes divisible by 32; most Wan clips (720x1280) do not
  // pass that test, so try the raw size first (the exported model is dynamic) and only pad on error.
  try {
    return planarToRgba(await runTensors(A, B, w, h, t), w, h);
  } catch (err) {
    const pw = pad32(w);
    const ph = pad32(h);
    console.warn(`RIFE failed at ${w}x${h}, retrying padded to ${pw}x${ph}`, err);
    const out = await runTensors(padPlanar(A, w, h, pw, ph), padPlanar(B, w, h, pw, ph), pw, ph, t);
    return planarToRgba(cropPlanar(out, w, h, pw, ph), w, h);
  }
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  const started = Date.now();
  try {
    switch (msg.type) {
      case 'init': {
        const info = await init(msg.modelUrl, msg.prefer);
        self.postMessage({ id: msg.id, type: 'ready', ...info });
        break;
      }
      case 'frame': {
        const rgba = await interpolate(
          new Uint8ClampedArray(msg.a), new Uint8ClampedArray(msg.b), msg.w, msg.h, msg.t,
        );
        self.postMessage(
          { id: msg.id, type: 'frame', rgba: rgba.buffer, ms: Date.now() - started, backend },
          [rgba.buffer],
        );
        break;
      }
      default:
        throw new Error('unknown message type ' + msg.type);
    }
  } catch (err) {
    self.postMessage({ id: msg && msg.id, type: 'error', error: String((err && err.stack) || err) });
  }
};
