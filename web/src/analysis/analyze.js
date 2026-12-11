// The whole diagnosis, combined: breaks -> cadence -> pattern -> measured timing.
// Pure (no DOM, no OpenCV); the browser feeds it per-pair measurements from the flow worker.
import { ANALYSIS_W } from '../constants.js';
import { cadencePattern, findCadence } from './cadence.js';
import { findBreaks } from './breaks.js';
import { alphaFromEstimations, anchorDelta, timingPeriods } from './timing.js';

/** Analysis frame size: 360 px wide, even height (the reference rounds to even). */
export function analysisSize(width, height) {
  const aw = ANALYSIS_W;
  const ah = Math.round((aw * height) / width / 2) * 2;
  return { aw, ah };
}

/**
 * @param {object} input
 * @param {number} input.n frame count
 * @param {number} input.width, input.height display size of the clip
 * @param {number[]|Float64Array} input.diff mean |gray diff| per pair
 * @param {number[]|Float64Array} input.corr HSV histogram correlation per pair
 * @param {Array|null} input.stats per-pair flow stats (null on duplicate pairs)
 * @param {boolean} [input.uniform] treat real frames as evenly spaced (reference --uniform)
 * @returns {object} analysis result consumed by timing.report / plan and the UI
 */
export function analyzeClip({ n, width, height, diff, corr, stats, uniform = false }) {
  const { aw, ah } = analysisSize(width, height);
  const found = findBreaks({ diff, corr, stats }, aw);
  const cad = findCadence(found.step, found.breaks, aw);
  const res = {
    n,
    aw,
    ah,
    dupPairs: found.reasons.dup,
    step: found.step,
    dup: found.dup,
    breaks: found.breaks,
    breakStats: found.reasons,
    pattern: null,
    P: 1,
    rho: 0,
    src: { 0: 0 },
    srcoff: { 0: 0 },
    kept: [0],
    alpha: { 0: 0 },
    alphaEven: { 0: 0 },
    delta: 0,
    measured: false,
    timingRequests: [],
    periodsUsed: 0,
  };
  if (!cad) return res;

  const { P, rho, profile, score } = cad;
  const pat = cadencePattern(P, rho, profile);
  const exactAt = countExactRepeatsAtPhase(found.dup, P, rho);
  const periods = Math.floor((n - 1 - rho) / P) + 1;
  res.P = P;
  res.rho = rho;
  res.kept = pat.kept;
  res.src = pat.src;
  res.srcoff = pat.srcoff;
  res.alphaEven = pat.alphaEven;
  res.alpha = { ...pat.alphaEven };
  res.delta = anchorDelta(P, pat.srcoff, res.alpha);
  res.pattern = {
    period: P,
    rho,
    score,
    share: pat.share,
    exactRepeatsAtPhase: exactAt,
    periods,
  };
  // Periods whose forward flow can be projected; the worker still applies its own median check.
  res.timingRequests = uniform ? [] : timingPeriods(n, P, rho, found.breaks);
  return res;
}

/**
 * Apply measured flow projections (one per requested period) to the analysis result.
 * `measurements[i]` corresponds to `result.timingRequests[i]` and is `{valid, est}`.
 * Returns a new result object (the input is not mutated).
 */
export function applyTiming(result, measurements) {
  if (result.P <= 1 || !result.pattern) return result;
  const { alpha, measured, periodsUsed } = alphaFromEstimations(result, measurements);
  const next = { ...result, alpha, measured, periodsUsed };
  next.delta = anchorDelta(result.P, result.srcoff, alpha);
  return next;
}

/** How many periods have an exact duplicate exactly at the repeated phase (for the printout). */
function countExactRepeatsAtPhase(dup, P, rho) {
  let count = 0;
  for (let i = 0; i < dup.length; i++) if (dup[i] && i % P === rho) count++;
  return count;
}
