// Timing: measured alpha map, anchor shift, timestamps.
import test from 'node:test';
import assert from 'node:assert/strict';
import { alphaFromEstimations, anchorDelta, periodUsable, timingPeriods, timestamp } from '../src/analysis/timing.js';

const base = {
  P: 4,
  rho: 1,
  kept: [0, 2, 3],
  alphaEven: { 0: 0, 2: 1 / 3, 3: 2 / 3 },
  src: { 1: 1, 2: 1, 3: 3, 0: 0 },
  srcoff: { 0: 0, 1: 0, 2: 2, 3: 3 },
  alpha: { 0: 0, 2: 1 / 3, 3: 2 / 3 },
  delta: 0.5,
};

test('measured alpha is the per-offset median of the projections', () => {
  const ests = Array.from({ length: 20 }, (_, i) => ({ valid: true, est: [0.1 + i * 0.01, 0.4 + i * 0.01] }));
  const { alpha, measured, periodsUsed } = alphaFromEstimations(base, ests);
  assert.equal(measured, true);
  assert.equal(periodsUsed, 20);
  assert.ok(Math.abs(alpha[2] - 0.195) < 1e-12);
  assert.ok(Math.abs(alpha[3] - 0.495) < 1e-12);
  assert.equal(alpha[0], 0);
});

test('alpha is only measured with at least 8 usable periods', () => {
  const seven = Array.from({ length: 7 }, () => ({ valid: true, est: [0.18, 0.52] }));
  assert.equal(alphaFromEstimations(base, seven).measured, false);
  assert.equal(alphaFromEstimations(base, seven).periodsUsed, 7);
  const eight = [...seven, { valid: true, est: [0.18, 0.52] }];
  assert.equal(alphaFromEstimations(base, eight).measured, true);
});

test('invalid periods are skipped and out-of-order alpha keeps the even fallback', () => {
  const mixed = [
    ...Array.from({ length: 9 }, () => ({ valid: true, est: [0.2, 0.5] })),
    { valid: false, est: null },
  ];
  const r = alphaFromEstimations(base, mixed);
  assert.equal(r.periodsUsed, 9);
  assert.ok(Math.abs(r.alpha[2] - 0.2) < 1e-12);
  const swapped = Array.from({ length: 10 }, () => ({ valid: true, est: [0.6, 0.2] }));
  const bad = alphaFromEstimations(base, swapped);
  assert.equal(bad.measured, false);
  assert.equal(bad.alpha[2], 1 / 3); // even fallback, not the measurement
  assert.equal(alphaFromEstimations(base, [{ valid: false }]).measured, false);
  assert.equal(alphaFromEstimations(base, []).periodsUsed, 0);
});

test('anchor shift keeps a displayed frame time-lined up with its content (clip1: +0.80)', () => {
  const P = 4;
  const srcoff = { 0: 0, 1: 0, 2: 2, 3: 3 };
  const alpha = { 0: 0, 2: 0.181, 3: 0.522 };
  const delta = anchorDelta(P, srcoff, alpha);
  // (0-0) + (1-0) + (2-0.724) + (3-2.088) over 4 periods
  assert.ok(Math.abs(delta - (0 + 1 + 1.276 + 0.912) / 4) < 1e-12);
  assert.ok(Math.abs(delta - 0.797) < 1e-3);
});

test('timestamps repeat for the duplicated offset and advance monotonically', () => {
  const A = { ...base, delta: 0.8 };
  const ts = Array.from({ length: 13 }, (_, i) => timestamp(i, A));
  for (let i = 1; i < ts.length; i++) assert.ok(ts[i] >= ts[i - 1], `frame ${i}`);
  assert.equal(ts[1], ts[2]); // frame 2 duplicates frame 1
  assert.equal(ts[5], ts[6]);
  // one period of content motion between offset 2 and the repeated phase 0
  assert.ok(Math.abs(ts[3] - ts[1] - 4 / 3) < 1e-9);
});

test('P=1 has identity timestamps', () => {
  assert.equal(timestamp(7, { P: 1 }), 7);
});

test('timingPeriods skips periods touching a break', () => {
  const periods = timingPeriods(40, 4, 1, new Set([10]));
  assert.ok(!periods.includes(9)); // covers steps 9..12
  assert.ok(periods.includes(13));
  assert.deepEqual(timingPeriods(40, 1, 0, new Set()), []);
});

test('the period motion guard is the reference rule', () => {
  assert.equal(periodUsable(1.4, 360), false);
  assert.equal(periodUsable(79, 360), true);
  assert.equal(periodUsable(80, 360), false); // > MAG_MAX * width
});
