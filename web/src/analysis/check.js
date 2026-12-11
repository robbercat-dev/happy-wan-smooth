// `check_output` / `cadence()` from python/wan_smooth.py: re-measure the rendered file and report
// how many frames still repeat and how evenly the motion is spread over each P-frame window.
import { DUP_THR } from '../constants.js';

/**
 * @param {object} input
 * @param {number[]|Float64Array} input.diff  mean |gray diff| per consecutive output pair
 * @param {number[]|Float64Array} input.step  mean optical-flow magnitude per output pair
 * @param {number} P cadence period found on the input (2..8); <2 means "nothing to check"
 * @param {number} w analysis width
 * @returns {{dups:number, profile:number[], windows:number, even:number}}
 */
export function outputCheck({ diff, step }, P, w) {
  let dups = 0;
  for (let i = 0; i < diff.length; i++) if (diff[i] < DUP_THR) dups++;
  const even = P > 0 ? 1 / P : 1;
  if (P < 2) return { dups, profile: [], windows: 0, even };
  const shares = [];
  for (let s = 0; s + P <= step.length - 1; s += P) {
    let sum = 0;
    let max = 0;
    let diffMax = 0;
    for (let i = s; i < s + P; i++) {
      sum += step[i];
      if (step[i] > max) max = step[i];
      if (diff[i] > diffMax) diffMax = diff[i];
    }
    // steady motion, no cut (reference: win.sum() >= 2 and win.max() <= 0.11*w and diff.max() < 45)
    if (sum >= 2 && max <= 0.11 * w && diffMax < 45) {
      const share = [];
      for (let i = s; i < s + P; i++) share.push(step[i] / sum);
      shares.push(share);
    }
  }
  const profile = new Array(P).fill(NaN);
  if (shares.length) {
    for (let i = 0; i < P; i++) {
      let sum = 0;
      for (const s of shares) sum += s[i];
      profile[i] = sum / shares.length;
    }
  }
  return { dups, profile, windows: shares.length, even };
}
