// The run orchestration: analyze (decode + flow + cadence) and smooth (plan + RIFE + encode +
// output check). All heavy stages report fractions of their own stage; the overall bar lives in
// progress.js.
import { analysisSize, analyzeClip, applyTiming } from './analysis/analyze.js';
import { outputCheck } from './analysis/check.js';
import { makePlan } from './analysis/plan.js';
import { DUP_THR, FIX_AREA_MAX, MAX_ANALYSIS_BYTES } from './constants.js';
import { decodeAnalysisPass, openClip, pairDiffs } from './decode.js';
import { FlowPool, defaultFlowPoolSize } from './flow.js';
import { renderClip } from './render.js';
import { RifeClient } from './rife.js';

let flowPool = null;
let rife = null;

/** The flow worker pool; a pool with a crashed or never-started worker is replaced. */
export function getFlowPool() {
  if (flowPool?.broken) {
    flowPool.terminate();
    flowPool = null;
  }
  if (!flowPool) flowPool = new FlowPool(defaultFlowPoolSize());
  return flowPool;
}

/** The RIFE worker for the chosen engine; switching engines, or a broken worker, starts a fresh one. */
export function getRife(prefer = 'gpu') {
  if (rife && (rife.prefer !== prefer || rife.broken)) {
    rife.terminate();
    rife = null;
  }
  if (!rife) rife = new RifeClient(prefer);
  return rife;
}

/*
 * Memory: only one engine is loaded at a time, and each is unloaded as soon as its stage is done.
 * A worker's memory (OpenCV's heap, onnxruntime's wasm memory) never shrinks while it lives, so
 * stopping it is the only way to give that memory back; phones kill tabs that grow too big.
 * Restarting costs a few seconds per video (the model and OpenCV come from the browser cache).
 */
export function releaseFlowPool() {
  flowPool?.terminate();
  flowPool = null;
}

export function releaseRife() {
  rife?.terminate();
  rife = null;
}

/** Stops every worker (pending requests reject at once); they are recreated on next use. Also used by Cancel. */
export function disposeWorkers() {
  flowPool?.terminate();
  rife?.terminate();
  flowPool = null;
  rife = null;
}

/** m:ss */
function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

/** Refuse clips whose analysis would not fit in a browser tab's memory (see MAX_ANALYSIS_BYTES). */
export function checkLength(info) {
  const { aw, ah } = analysisSize(info.w, info.h);
  const frameBytes = aw * ah;
  if (!info.frames || info.frames * frameBytes <= MAX_ANALYSIS_BYTES) return;
  const fps = info.fps || 24;
  const err = new Error(
    `This video is too long for the browser version (${clock(info.frames / fps)}). Cut it into parts of ` +
      `${clock(MAX_ANALYSIS_BYTES / frameBytes / fps)} or less, or use the Python version, which has no length limit.`,
  );
  err.code = 'too-long';
  throw err;
}

/** Decode at 360 px + per-pair diff/correlation. `report(fraction, done, total)`. */
async function decodeForAnalysis(clip, report, isCancelled) {
  const pass = await decodeAnalysisPass({
    videoTrack: clip.videoTrack,
    info: clip.info,
    onProgress: (done, total) => report(Math.min(1, done / Math.max(total, 1)), done, total),
    isCancelled,
  });
  const pairs = pairDiffs(pass);
  return { ...pass, ...pairs };
}

/**
 * Analyze one file. Keeps only what smoothing needs: the demuxer tracks, the analysis result and
 * the clip info. The 360-px gray frames (the biggest allocation) are released on return.
 * @returns {Promise<{clip, A, info, fix}>}
 */
export async function analyzeFile(file, opts = {}) {
  try {
    return await analyzeFileInner(file, opts);
  } finally {
    releaseFlowPool(); // smoothing doesn't need it until the final check
  }
}

async function analyzeFileInner(file, { progress, isCancelled = () => false, clip: preOpened } = {}) {
  progress?.setStage('analysis', 'decoding');
  // The page probes the file first for its card, so reuse that open clip when it hands one over.
  const clip = preOpened || (await openClip(file));
  checkLength(clip.info);
  const pass = await decodeForAnalysis(
    clip,
    (f, done, total) => progress?.update(0.4 * f, { framesDone: done, framesTotal: total, detail: 'decoding' }),
    isCancelled,
  );
  if (isCancelled()) return null;
  const { n, aw, ah, gray, frameBytes, diff, corr } = pass;
  const frame = (i) => gray.subarray(i * frameBytes, (i + 1) * frameBytes);

  // Only non-duplicate pairs need optical flow (the reference skips exact repeats too).
  // One job in flight per flow worker, so every worker is busy.
  const stats = new Array(n - 1).fill(null);
  const todo = [];
  for (let i = 0; i < n - 1; i++) if (diff[i] >= DUP_THR) todo.push(i);
  const pool = getFlowPool();
  progress?.update(0.4, { detail: 'optical flow' });
  let done = 0;
  const flowOk = await pool.forEach(todo, async (i) => {
    stats[i] = await pool.stats(frame(i), frame(i + 1), aw, ah);
    if (++done % 4 === 0) {
      progress?.update(0.4 + 0.4 * (done / Math.max(1, todo.length)), { framesDone: done, framesTotal: todo.length });
    }
  }, isCancelled);
  if (!flowOk) return null;
  const A0 = analyzeClip({ n, width: pass.displayW, height: pass.displayH, diff, corr, stats });

  // Where does each real frame actually sit in time? (optical-flow projection, median over clip)
  const measurements = new Array(A0.timingRequests.length);
  if (A0.timingRequests.length) {
    progress?.update(0.8, { detail: 'measuring frame timing' });
    const offsets = A0.kept.slice(1);
    const P = A0.P;
    const timingOk = await pool.forEach(A0.timingRequests, async (b, k) => {
      measurements[k] = await pool.project(frame(b), frame(b + P), offsets.map((o) => frame(b + o)), aw, ah);
    }, isCancelled);
    if (!timingOk) return null;
  }
  const A = applyTiming(A0, measurements);
  const info = { ...clip.info, w: pass.displayW, h: pass.displayH, frames: n };

  // Local fix: for every pair of real frames that RIFE will bridge, where would it smear a fast
  // subject? Masks for both presets are made now, while the small gray frames still exist.
  const fix = { w: aw, h: ah, pairs: new Map() };
  if (A.pattern) {
    const keys = new Set();
    for (const p of makePlan(A, A.n, info.fps, info.fps).plan) if (p.kind === 'rife') keys.add(`${p.a}-${p.b}`);
    const pairs = [...keys];
    progress?.update(0.86, { detail: 'finding fast-moving subjects' });
    let k = 0;
    const fixOk = await pool.forEach(pairs, async (key) => {
      const [a, b] = key.split('-').map(Number);
      fix.pairs.set(key, await pool.fixMask(frame(a), frame(b), aw, ah));
      if (++k % 2 === 0) progress?.update(0.86 + 0.14 * (k / pairs.length));
    }, isCancelled);
    if (!fixOk) return null;
  }
  progress?.update(1);
  return { clip, A, info, fix };
}

/**
 * Apply the local fix to a plan (port of apply_local_fix in python/wan_smooth.py). RIFE entries
 * whose pair has an unreliable area get the pair's soft mask and the nearest real frame; above
 * FIX_AREA_MAX the entry becomes a copy of the nearest real frame. preset: 'strong' | 'light' | 'off'.
 * @returns {{plan:object[], patched:number, held:number, worst:number}}
 */
export function applyLocalFix(plan, fix, preset) {
  const out = [];
  let patched = 0;
  let held = 0;
  let worst = 0;
  for (const p of plan) {
    const e = p.kind === 'rife' && preset !== 'off' && fix ? fix.pairs.get(`${p.a}-${p.b}`)?.[preset] : null;
    if (!e || !e.mask) { out.push(p); continue; }
    const near = p.t < 0.5 ? p.a : p.b;
    worst = Math.max(worst, e.area);
    if (e.area > FIX_AREA_MAX) {
      out.push({ kind: 'copy', frame: near, held: true });
      held++;
    } else {
      out.push({ ...p, mask: e.mask, near });
      patched++;
    }
  }
  return { plan: out, patched, held, worst };
}

/** How many in-betweens each preset would patch / hold (for the plain-language summary). */
export function localFixCounts(analysis) {
  const { A, info, fix } = analysis;
  if (!A.pattern) return null;
  const plan = makePlan(A, A.n, info.fps, info.fps).plan;
  const res = {};
  for (const preset of ['strong', 'light']) {
    const r = applyLocalFix(plan, fix, preset);
    res[preset] = { patched: r.patched, held: r.held, worst: r.worst };
  }
  return res;
}

/** Re-decode the rendered file and measure what is left of the cadence (reference check_output). */
async function checkOutput(blob, P, progress, isCancelled) {
  const clip = await openClip(blob);
  const pass = await decodeForAnalysis(clip, (f, done, total) => progress?.(0.55 * f, done, total), isCancelled);
  if (isCancelled()) return null;
  const { n, aw, ah, gray, frameBytes, diff } = pass;
  const step = new Float64Array(n - 1);
  const pool = getFlowPool();
  for (let i = 0; i < n - 1; i++) {
    if (isCancelled()) return null;
    if (diff[i] < DUP_THR) continue; // no need for flow on a repeated frame
    const s = await pool.stats(
      gray.subarray(i * frameBytes, (i + 1) * frameBytes),
      gray.subarray((i + 1) * frameBytes, (i + 2) * frameBytes),
      aw, ah,
    );
    step[i] = s.mean;
    if (i % 4 === 0) progress?.(0.55 + 0.45 * (i / (n - 1)));
  }
  return { ...outputCheck({ diff, step }, P, aw), frames: n };
}

/**
 * Render + check a clip that was already analyzed (no second decode/flow pass).
 * @param {{clip:object, A:object, info:object}} analysis result of {@link analyzeFile}
 * @returns {Promise<{A, info, blob, check, renderStats, backend, cancelled}>}
 */
export async function smoothClip(analysis, { progress, isCancelled = () => false, fixPreset = 'strong', engine = 'gpu' } = {}) {
  if (!analysis) throw new Error('smoothClip needs the stored analysis (run analyzeFile first)');
  const { A, info, clip, fix } = analysis;
  const plan0 = makePlan(A, A.n, info.fps, info.fps);
  const lf = applyLocalFix(plan0.plan, fix, fixPreset);
  const plan = { ...plan0, plan: lf.plan };
  const localFix = { preset: fixPreset, patched: lf.patched, held: lf.held, worst: lf.worst };

  progress?.setStage('render', 'loading RIFE');
  releaseFlowPool();
  const rifeClient = getRife(engine);
  const rifeInfo = await rifeClient.init();
  if (isCancelled()) return { cancelled: true, A, info, backend: rifeInfo.backend };

  progress?.update(0, { framesTotal: plan.plan.length, detail: 'RIFE interpolation' });
  const started = performance.now();
  const rendered = await renderClip({
    videoTrack: clip.videoTrack,
    audioTrack: clip.audioTrack,
    plan: plan.plan,
    w: info.w,
    h: info.h,
    outFps: info.fps,
    rife: rifeClient,
    fixSize: fix ? { w: fix.w, h: fix.h } : null,
    isCancelled,
    onProgress: (done, total) => {
      const elapsed = performance.now() - started;
      progress?.update(done / total, {
        framesDone: done,
        framesTotal: total,
        detail: done > 4 ? `RIFE ${(elapsed / done).toFixed(0)} ms/frame` : 'RIFE interpolation',
      });
    },
  });
  releaseRife(); // the output check only needs the flow workers
  if (rendered.cancelled) return { cancelled: true, A, info, backend: rifeInfo.backend };
  // Give the stopped RIFE worker a moment to hand its memory back before the check loads OpenCV,
  // so the two never overlap (measured: a short spike of both at once otherwise).
  await new Promise((resolve) => setTimeout(resolve, 500));

  progress?.setStage('finish', 'writing MP4');
  let check;
  try {
    check = await checkOutput(
      rendered.blob, A.P,
      (f, done, total) => progress?.update(f, {
        framesDone: done, framesTotal: total, detail: 'checking the rendered file',
      }),
      isCancelled,
    );
  } finally {
    releaseFlowPool();
  }
  if (!check) return { cancelled: true, A, info, backend: rifeInfo.backend };
  progress?.update(1);
  return {
    A,
    info,
    plan,
    blob: rendered.blob,
    check,
    renderStats: rendered.stats,
    localFix,
    backend: rifeInfo.backend,
    cancelled: false,
  };
}
