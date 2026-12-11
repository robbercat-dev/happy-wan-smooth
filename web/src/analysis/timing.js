// Frame timing: where each real frame actually sits inside the cadence period.
// Ported from the timing part of `analyze()` + `timestamp()` in python/wan_smooth.py.
import { MAG_MAX } from '../constants.js';
import { median } from './math.js';

/**
 * Turn measured optical-flow projections into the per-offset alpha map.
 *
 * `periods` holds one entry per sampled period (oldest first), each
 * `{ valid: boolean, est: number[] }` with `est` aligned to `A.kept.slice(1)`.
 * The reference's guards are kept: at least 8 usable periods, every median strictly
 * between 0 and 1, and strictly increasing with the offset.
 *
 * @returns {{alpha:Record<number,number>, measured:boolean, periodsUsed:number}}
 */
export function alphaFromEstimations(A, periods) {
  const kept = A.kept;
  const even = { ...A.alphaEven };
  if (A.P <= 1 || kept.length < 2) return { alpha: even, measured: false, periodsUsed: 0 };
  const lists = kept.slice(1).map(() => []);
  for (const p of periods) {
    if (!p || !p.valid || !p.est) continue;
    for (let k = 0; k < lists.length; k++) {
      const v = p.est[k];
      if (Number.isFinite(v)) lists[k].push(v);
    }
  }
  const periodsUsed = lists.length ? lists[0].length : 0;
  if (periodsUsed >= 8) {
    const med = lists.map((l) => median(l));
    const inRange = med.every((x) => x > 0 && x < 1);
    const increasing = med.every((x, i) => i === 0 || med[i - 1] < x);
    if (inRange && increasing) {
      const alpha = { 0: 0 };
      kept.slice(1).forEach((o, k) => (alpha[o] = med[k]));
      return { alpha, measured: true, periodsUsed };
    }
  }
  return { alpha: even, measured: false, periodsUsed };
}

/**
 * Content time of a decoded frame, in input-frame units.
 * @param {number} slot input frame index
 * @param {object} A analysis result (P, rho, src, alpha, delta)
 */
export function timestamp(slot, A) {
  const { P, rho } = A;
  if (P === 1) return slot;
  const off = (((slot - rho) % P) + P) % P;
  const base = slot - off;
  const srco = (((A.src[(off + rho) % P] - rho) % P) + P) % P;
  return base + P * A.alpha[srco] + A.delta;
}

/** Anchor shift: on average a displayed frame's content time equals its display time (A/V sync). */
export function anchorDelta(P, srcoff, alpha) {
  let sum = 0;
  for (let o = 0; o < P; o++) sum += o - P * alpha[srcoff[o]];
  return sum / P;
}

/** Which period starts need a flow projection (skips periods touching a break), like the reference. */
export function timingPeriods(n, P, rho, breaks) {
  const out = [];
  if (P <= 1) return out;
  for (let b = rho; b < n - P; b += P) {
    let broken = false;
    for (let i = b; i < b + P; i++) if (breaks.has(i)) { broken = true; break; }
    if (!broken) out.push(b);
  }
  return out;
}

/**
 * Median motion check for a period's forward flow: the reference skips periods whose median
 * motion is under 1.5 px or over MAG_MAX of the width. Kept here so the worker and the
 * analysis module agree on the rule.
 */
export function periodUsable(medianPx, w) {
  return medianPx >= 1.5 && medianPx <= MAG_MAX * w;
}
