// `make_plan` from python/wan_smooth.py: for every output frame, its true time, the two real
// frames around it inside the same segment, and the RIFE timestep (or "copy").
import { COPY_EPS } from '../constants.js';
import { timestamp } from './timing.js';

/** Consecutive input frames with no unbridgeable pair between them share a segment id. */
export function segments(n, breaks) {
  const seg = new Int32Array(n);
  for (let i = 1; i < n; i++) seg[i] = seg[i - 1] + (breaks.has(i - 1) ? 1 : 0);
  return seg;
}

/**
 * @param {object} A analysis result
 * @param {number} n input frame count
 * @param {number} inFps
 * @param {number} outFps
 * @returns {{plan:Array<object>, segOf:Int32Array, segments:number}}
 *   plan entries: {kind:'copy', frame} or {kind:'rife', a, b, t}
 */
export function makePlan(A, n, inFps, outFps) {
  const segOf = segments(n, A.breaks);
  const keys = new Map();
  for (let i = 0; i < n; i++) {
    const ts = timestamp(i, A);
    let list = keys.get(segOf[i]);
    if (!list) keys.set(segOf[i], (list = []));
    const last = list[list.length - 1];
    if (last && Math.abs(last.ts - ts) < 1e-6) continue; // repeated frame: same instant, keep first
    if (last && ts < last.ts) throw new Error(`non-monotonic timestamps at frame ${i}`);
    list.push({ ts, frame: i });
  }
  const nOut = Math.round((n * outFps) / inFps);
  const plan = [];
  for (let k = 0; k < nOut; k++) {
    const tau = (k * inFps) / outFps;
    const slot = Math.min(Math.floor(tau + 1e-9), n - 1);
    const ks = keys.get(segOf[slot]);
    const tss = ks.map((e) => e.ts);
    if (tau <= tss[0]) {
      plan.push({ kind: 'copy', frame: ks[0].frame });
      continue;
    }
    if (tau >= tss[tss.length - 1]) {
      plan.push({ kind: 'copy', frame: ks[ks.length - 1].frame });
      continue;
    }
    const j = searchsortedRight(tss, tau) - 1;
    const { ts: t0, frame: a } = ks[j];
    const { ts: t1, frame: b } = ks[j + 1];
    const t = (tau - t0) / (t1 - t0);
    if (t < COPY_EPS) plan.push({ kind: 'copy', frame: a });
    else if (t > 1 - COPY_EPS) plan.push({ kind: 'copy', frame: b });
    else plan.push({ kind: 'rife', a, b, t: Math.round(t * 1e4) / 1e4 });
  }
  return { plan, segOf, segments: segOf[n - 1] + 1 };
}

/** numpy.searchsorted(..., side='right'): first index with array[idx] > value. */
function searchsortedRight(arr, value) {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] <= value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Frames the plan actually needs from the decoder (sorted ascending, unique). */
export function neededFrames(plan) {
  const set = new Set();
  for (const p of plan) {
    if (p.kind === 'copy') set.add(p.frame);
    else {
      set.add(p.a);
      set.add(p.b);
    }
  }
  return [...set].sort((x, y) => x - y);
}
