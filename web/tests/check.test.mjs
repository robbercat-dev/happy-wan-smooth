// Output check: repeated frames + motion share per step of the cadence period.
import test from 'node:test';
import assert from 'node:assert/strict';
import { outputCheck } from '../src/analysis/check.js';

const W = 360;

test('perfectly even output has equal shares and no repeated frames', () => {
  const step = [];
  for (let k = 0; k < 40; k++) step.push(4, 4, 4, 4);
  const diff = new Array(step.length).fill(6);
  const r = outputCheck({ diff, step }, 4, W);
  assert.equal(r.dups, 0);
  assert.deepEqual(r.profile, [0.25, 0.25, 0.25, 0.25]);
  assert.ok(r.windows > 8);
});

test('one motion-free step per window is measured at its position', () => {
  const step = [];
  for (let k = 0; k < 40; k++) step.push(0, 3, 4, 5);
  const r = outputCheck({ diff: new Array(step.length).fill(5), step }, 4, W);
  assert.ok(r.profile[0] < 0.01);
  assert.ok(Math.abs(r.profile.slice(1).reduce((a, b) => a + b, 0) - 1) < 1e-9);
});

test('repeated frames are counted with DUP_THR', () => {
  const diff = [0.09, 0.5, 1.49, 1.5, 3.0, 0.033];
  const r = outputCheck({ diff, step: new Array(diff.length).fill(5) }, 2, W);
  assert.equal(r.dups, 4); // < 1.5 strictly: 0.09, 0.5, 1.49, 0.033
});

test('windows with a cut or with whip-pan motion are excluded, like the reference', () => {
  const step = new Array(20).fill(4);
  const diff = new Array(20).fill(5);
  diff[4] = 60; // a cut inside the second window
  step[9] = 0.5 * W; // motion over 11% of the width in the third window
  const r = outputCheck({ diff, step }, 4, W);
  assert.equal(r.windows, 2); // 4 windows laid out, 2 dropped (cut / whip pan)
});

test('P < 2 only counts duplicates', () => {
  const r = outputCheck({ diff: [0.1, 3, 0.2], step: [1, 1, 1] }, 1, W);
  assert.equal(r.dups, 2);
  assert.deepEqual(r.profile, []);
  assert.equal(r.even, 1);
});

test('no usable windows -> NaN profile rather than a fake number', () => {
  const r = outputCheck({ diff: [90, 90, 90, 90, 90], step: [0, 0, 0, 0, 0] }, 4, W);
  assert.equal(r.windows, 0);
  assert.ok(r.profile.every((x) => Number.isNaN(x)));
});
