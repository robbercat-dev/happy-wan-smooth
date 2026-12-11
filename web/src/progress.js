// One overall progress value for the whole run (owner requirement): a weighted sum of the
// three stages, guaranteed non-decreasing, forced to 100 % only when the run has finished.
import { STAGE_WEIGHTS } from './constants.js';

export const STAGES = ['analysis', 'render', 'finish'];

export class ProgressTracker {
  /**
   * @param {object} [opts]
   * @param {Record<string, number>} [opts.weights] stage weights, must sum to 1
   * @param {() => number} [opts.now] clock in ms (injectable for tests)
   */
  constructor({ weights = STAGE_WEIGHTS, now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now()) } = {}) {
    const total = STAGES.reduce((s, k) => s + (weights[k] ?? 0), 0);
    this.weights = {};
    for (const k of STAGES) this.weights[k] = (weights[k] ?? 0) / total;
    this.now = now;
    this.fractions = { analysis: 0, render: 0, finish: 0 };
    this.stage = 'analysis';
    this.detail = '';
    this.framesDone = 0;
    this.framesTotal = 0;
    this.startedAt = null;
    this.endedAt = null;
    this.maxOverall = 0;
    this.etaMs = null;
  }

  start() {
    this.startedAt = this.now();
    return this.snapshot();
  }

  /** Mark which stage subsequent update() calls belong to. */
  setStage(stage, detail = '') {
    if (STAGES.indexOf(stage) < STAGES.indexOf(this.stage)) throw new Error(`stage ${stage} is behind ${this.stage}`);
    this.stage = stage;
    if (detail) this.detail = detail;
    return this.snapshot();
  }

  /** @param {number} fraction 0..1 progress inside the current stage */
  update(fraction, { framesDone, framesTotal, detail } = {}) {
    const f = Math.max(0, Math.min(1, fraction));
    const idx = STAGES.indexOf(this.stage);
    // Stages before the current one count as complete; later ones as untouched.
    for (let i = 0; i < idx; i++) this.fractions[STAGES[i]] = 1;
    this.fractions[this.stage] = Math.max(this.fractions[this.stage], f);
    if (framesDone !== undefined) this.framesDone = framesDone;
    if (framesTotal !== undefined) this.framesTotal = framesTotal;
    if (detail !== undefined) this.detail = detail;
    return this.snapshot();
  }

  finish() {
    this.endedAt = this.now();
    for (const k of STAGES) this.fractions[k] = 1;
    this.stage = 'finish';
    this.detail = 'done';
    const snap = this.snapshot();
    snap.overall = 100;
    this.maxOverall = 100;
    return snap;
  }

  snapshot() {
    let overall = 0;
    for (const k of STAGES) overall += this.weights[k] * this.fractions[k];
    overall *= 100;
    if (this.endedAt === null) overall = Math.min(overall, 99.9); // never show 100 before the end
    this.maxOverall = Math.max(this.maxOverall, overall); // the bar never goes backwards
    const elapsedMs = this.startedAt === null ? 0 : (this.endedAt ?? this.now()) - this.startedAt;
    if (overall > 1 && elapsedMs > 500 && this.endedAt === null) {
      const eta = (elapsedMs * (100 - overall)) / overall;
      this.etaMs = this.etaMs === null ? eta : this.etaMs * 0.8 + eta * 0.2;
    } else if (this.endedAt !== null) {
      this.etaMs = 0;
    }
    return {
      overall: this.maxOverall,
      stage: this.stage,
      stagePercent: Math.round(this.fractions[this.stage] * 100),
      detail: this.detail,
      framesDone: this.framesDone,
      framesTotal: this.framesTotal,
      elapsedMs,
      etaMs: this.etaMs,
    };
  }
}

/** mm:ss for the elapsed/ETA line. */
export function formatDuration(ms) {
  if (ms === null || !Number.isFinite(ms)) return '--:--';
  const total = Math.max(0, Math.round(ms / 1000));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}
