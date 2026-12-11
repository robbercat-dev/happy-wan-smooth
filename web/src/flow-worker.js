/* Optical-flow worker.
 *
 * classic worker (opencv.js is a UMD script -> importScripts). The pinned URL is passed in the
 * worker's query string from src/flow.js, so src/constants.js stays the single source of truth.
 *
 * The reference uses OpenCV DIS; opencv.js does not ship DIS, so this runs
 * cv.calcOpticalFlowFarneback with src/constants.js FARTH. Every statistic is computed in
 * src/analysis/flow-stats.js (pure, unit-tested in Node).
 *
 * Messages (each carries a numeric `id`; answers echo it):
 *   {type:'init'}                                            -> {type:'ready', version}
 *   {type:'stats',   a, b, w, h}                             -> {type:'stats', stats}
 *   {type:'project', bufs:[periodStart, periodP, ...offsets], w, h}
 *                                                            -> {type:'project', valid, est}
 *   {type:'fixmask', a, b, w, h}                             -> {type:'fixmask', strong, light}
 *       each preset: {area, mask: ArrayBuffer (w*h bytes, 0..255) | null}; see analysis/local-fix.js
 * Gray frames arrive as transferred ArrayBuffers of w*h bytes, row major.
 */
const OPENCV_URL = new URL(self.location.href).searchParams.get('opencv');
if (!OPENCV_URL) throw new Error('flow-worker.js needs ?opencv=<url>');
importScripts(OPENCV_URL);

let api = null; // {pairStatsFromFlow, flowProjection, periodUsable, FARTH}
let cv = null;
let W = 0;
let H = 0;
let mats = null;

/** Load our ES modules (dynamic import works in classic workers) and wait for the wasm runtime. */
async function init() {
  const [constants, flowStats, timing, localFix] = await Promise.all([
    import('./constants.js'),
    import('./analysis/flow-stats.js'),
    import('./analysis/timing.js'),
    import('./analysis/local-fix.js'),
  ]);
  api = {
    FARTH: constants.FARTH,
    pairStatsFromFlow: flowStats.pairStatsFromFlow,
    flowProjection: flowStats.flowProjection,
    periodUsable: timing.periodUsable,
    fixMask: localFix.fixMask,
    quantizeMask: localFix.quantizeMask,
  };
  await waitForOpenCV();
  return { version: 'opencv.js/wasm' };
}

function waitForOpenCV() {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const check = () => {
      const c = self.cv;
      if (c && typeof c.calcOpticalFlowFarneback === 'function' && c.Mat) {
        cv = c;
        resolve();
        return true;
      }
      if (Date.now() - started > 120000) {
        reject(new Error('opencv.js did not initialise within 120 s'));
        return true;
      }
      return false;
    };
    if (check()) return;
    self.cv.onRuntimeInitialized = () => check();
    const timer = setInterval(() => {
      if (check()) clearInterval(timer);
    }, 100);
  });
}

/** Mats are allocated once per frame size and reused for every pair. */
function setup(w, h) {
  if (mats && W === w && H === h) return;
  if (mats) for (const mat of Object.values(mats)) mat.delete();
  W = w;
  H = h;
  mats = {
    a: new cv.Mat(h, w, cv.CV_8UC1),
    b: new cv.Mat(h, w, cv.CV_8UC1),
    f: new cv.Mat(h, w, cv.CV_32FC2),
    r: new cv.Mat(h, w, cv.CV_32FC2),
  };
}

/** Farneback from a to b. The result is a live view of the wasm heap: read it before the next call. */
function flow(aBuf, bBuf, w, h) {
  setup(w, h);
  const { FARTH } = api;
  mats.a.data.set(new Uint8Array(aBuf));
  mats.b.data.set(new Uint8Array(bBuf));
  cv.calcOpticalFlowFarneback(
    mats.a, mats.b, mats.f,
    FARTH.pyrScale, FARTH.levels, FARTH.winsize, FARTH.iterations,
    FARTH.polyN, FARTH.polySigma, FARTH.flags,
  );
  return mats.f.data32F;
}

function flowPair(aBuf, bBuf, w, h) {
  flow(aBuf, bBuf, w, h); // m.a <- a, m.b <- b, forward into m.f
  const f = mats.f.data32F;
  // Reverse direction without touching m.a / m.b contents: swap only the roles.
  cv.calcOpticalFlowFarneback(
    mats.b, mats.a, mats.r,
    api.FARTH.pyrScale, api.FARTH.levels, api.FARTH.winsize, api.FARTH.iterations,
    api.FARTH.polyN, api.FARTH.polySigma, api.FARTH.flags,
  );
  return { f, r: mats.r.data32F };
}

let initPromise = null;

self.onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (!api) initPromise = initPromise || init();
    if (!api) await initPromise;
    switch (msg.type) {
      case 'init':
        self.postMessage({ id: msg.id, type: 'ready', version: 'opencv.js/wasm' });
        break;
      case 'stats': {
        const { f, r } = flowPair(msg.a, msg.b, msg.w, msg.h);
        const stats = api.pairStatsFromFlow(f, r, msg.w, msg.h);
        self.postMessage({ id: msg.id, type: 'stats', stats });
        break;
      }
      case 'project': {
        const { w, h, bufs } = msg;
        const pf = flow(bufs[0], bufs[1], w, h).slice();
        const ofields = [];
        for (let k = 2; k < bufs.length; k++) ofields.push(flow(bufs[0], bufs[k], w, h).slice());
        const proj = api.flowProjection(pf, ofields, w, h);
        const valid = api.periodUsable(proj.medianPx, w);
        self.postMessage({ id: msg.id, type: 'project', valid, est: valid ? proj.est : [] });
        break;
      }
      case 'fixmask': {
        // Local fix: one flow pair, masks for both presets (the user may switch after analysis).
        const { f, r } = flowPair(msg.a, msg.b, msg.w, msg.h);
        const out = { id: msg.id, type: 'fixmask' };
        const transfer = [];
        for (const preset of ['strong', 'light']) {
          const { mask, area } = api.fixMask(f, r, msg.w, msg.h, preset);
          const q = mask ? api.quantizeMask(mask).buffer : null;
          if (q) transfer.push(q);
          out[preset] = { area, mask: q };
        }
        self.postMessage(out, transfer);
        break;
      }
      default:
        throw new Error('unknown message type ' + msg.type);
    }
  } catch (err) {
    self.postMessage({ id: msg && msg.id, type: 'error', error: String((err && err.stack) || err) });
  }
};
