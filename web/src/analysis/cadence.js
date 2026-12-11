// `find_cadence` from python/wan_smooth.py: find a period P and phase rho in which one frame step
// carries (almost) no motion, i.e. a repeated or near-repeated frame.
import { CADENCE_MIN, MAG_MAX, MERGE_SHARE } from '../constants.js';
import { median } from './math.js';

/**
 * @param {Float64Array|number[]} step  mean flow (px) from frame i to i+1
 * @param {Set<number>} breaks          step indices that are never interpolated
 * @param {number} w                    analysis width in px
 * @returns {{P:number,rho:number,profile:Float64Array,score:number}|null}
 */
export function findCadence(step, breaks, w) {
  const n1 = step.length;
  let best = null;
  for (let P = 2; P <= 8; P++) {
    const shares = [];
    for (let s = 0; s + P <= n1; s += P) {
      let sum = 0;
      let max = 0;
      let broken = false;
      for (let i = s; i < s + P; i++) {
        if (breaks.has(i)) {
          broken = true;
          break;
        }
        const v = step[i];
        sum += v;
        if (v > max) max = v;
      }
      if (broken || sum < 2 || max > MAG_MAX * w) continue;
      const share = new Float64Array(P);
      for (let i = 0; i < P; i++) share[i] = step[s + i] / sum;
      shares.push(share);
    }
    if (shares.length < 8) continue;
    const prof = columnMedian(shares, P);
    let total = 0;
    for (let i = 0; i < P; i++) total += prof[i];
    for (let i = 0; i < P; i++) prof[i] /= total;
    const rho = argmin(prof);
    // Port deviation: a period that would leave fewer than 2 real frames has nothing to
    // interpolate. The reference crashes on that case (kept[1] IndexError) and Farneback
    // picks P=2 there (on DIS data it happened to lose the median tie).
    if (keptFor(prof, rho, P).length < 2) continue;
    const score = 1 - prof[rho] * P; // 1: one step has no motion at all; 0: perfectly even
    if (best === null || score > best.score + 0.05) best = { P, rho, profile: prof, score };
  }
  if (best === null || best.score < CADENCE_MIN) return null;
  return best;
}

/**
 * The reference's derive step: which per-period offsets are kept (real frames), which offset
 * each displayed frame is sourced from, and the even-spacing alpha map.
 * @returns {{kept:number[],share:number[],src:Record<number,number>,srcoff:Record<number,number>,
 *            alphaEven:Record<number,number>}}
 */
export function cadencePattern(P, rho, profile) {
  const share = {};
  for (let k = 0; k < P; k++) share[k] = profile[(rho + k) % P];
  const kept = keptFor(profile, rho, P);
  const srcoff = {};
  for (let o = 0; o < P; o++) {
    let best = 0;
    for (const k of kept) if (k <= o && k > best) best = k;
    srcoff[o] = best;
  }
  const src = {};
  for (let o = 0; o < P; o++) src[(rho + o) % P] = (rho + srcoff[o]) % P;
  const m = kept.length;
  const alphaEven = {};
  kept.forEach((o, k) => (alphaEven[o] = k / m));
  return { kept, share: Array.from({ length: P }, (_, k) => share[k]), src, srcoff, alphaEven };
}

/** kept = [0] plus every offset whose *previous* step carries at least MERGE_SHARE of the motion. */
function keptFor(profile, rho, P) {
  const kept = [0];
  for (let o = 1; o < P; o++) {
    const sharePrev = profile[(rho + o - 1) % P];
    if (sharePrev >= MERGE_SHARE) kept.push(o);
  }
  return kept;
}

function columnMedian(rows, P) {
  const out = new Float64Array(P);
  const col = new Float64Array(rows.length);
  for (let i = 0; i < P; i++) {
    for (let r = 0; r < rows.length; r++) col[r] = rows[r][i];
    out[i] = median(col);
  }
  return out;
}

function argmin(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] < arr[best]) best = i;
  return best;
}
