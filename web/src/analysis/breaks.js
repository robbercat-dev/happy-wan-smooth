// Break detection, ported from the first half of `analyze()` in python/wan_smooth.py.
// A "break" is a pair of consecutive frames that RIFE must never be asked to bridge:
// a hard cut, flow-inconsistent pair, a huge move, or fast local motion.
import {
  DUP_THR, FB_BAD_MAX, HIST_MIN, LOCAL_BAD_MAX, LOCAL_P95_MAX, MAG_MAX,
} from '../constants.js';

/**
 * @param {object} input
 * @param {number[]|Float64Array} input.diff  mean |gray diff| per consecutive pair
 * @param {number[]|Float64Array} input.corr  HSV histogram correlation per pair (unused for duplicates)
 * @param {Array<{bad:number,mag:number,mean:number,block:number,p95:number}|null>} input.stats
 *        per-pair optical-flow stats; null for duplicates (the reference skips flow there)
 * @returns {{dup:Uint8Array, breaks:Map<number,string[]>, step:Float64Array, reasons:Object}}
 */
export function findBreaks({ diff, corr, stats }, w) {
  const n1 = diff.length;
  const dup = new Uint8Array(n1);
  const step = new Float64Array(n1);
  const breaks = new Map();
  const counts = { dup: 0, cut: 0, inconsistent: 0, motion: 0, local: 0 };
  for (let i = 0; i < n1; i++) {
    if (diff[i] < DUP_THR) {
      dup[i] = 1;
      counts.dup++;
      continue;
    }
    const s = stats[i];
    if (!s) throw new Error(`missing flow stats for pair ${i}`);
    step[i] = s.mean;
    const reasons = [];
    if (corr[i] < HIST_MIN) {
      reasons.push(`cut(hist ${corr[i].toFixed(2)})`);
      counts.cut++;
    }
    if (s.bad > FB_BAD_MAX) {
      reasons.push(`flow-inconsistent ${s.bad.toFixed(2)}`);
      counts.inconsistent++;
    }
    if (s.mag > MAG_MAX) {
      reasons.push(`motion ${Math.round(s.mag * 100)}% of width`);
      counts.motion++;
    }
    if (s.block > LOCAL_BAD_MAX && s.p95 > LOCAL_P95_MAX) {
      reasons.push(
        `fast local motion (block ${Math.round(s.block * 100)}% inconsistent, ` +
          `p95 ${Math.round(s.p95 * 100)}% of width)`,
      );
      counts.local++;
    }
    if (reasons.length) breaks.set(i, reasons);
  }
  return { dup, breaks, step, reasons: counts };
}
