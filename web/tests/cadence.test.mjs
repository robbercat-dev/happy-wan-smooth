// findCadence + cadencePattern: period/phase detection from per-step motion.
import test from 'node:test';
import assert from 'node:assert/strict';
import { cadencePattern, findCadence } from '../src/analysis/cadence.js';

const W = 360;

/** Repeat a P-frame profile with a dead step at `phase`, plus a little noise. */
function stepsFor(P, phase, profile, periods = 40, noise = 0.02) {
  const step = [];
  for (let k = 0; k < periods; k++) {
    for (let i = 0; i < P; i++) {
      const base = profile[i];
      step.push(base === 0 ? 0 : base * (1 + (((k * 7 + i * 13) % 5) - 2) * noise));
    }
  }
  return step;
}

test('finds period 4 with the repeated frame at phase 1 (clip1 layout)', () => {
  // steps 0,1,2,3 carry 0.19/0.00/0.34/0.47 of the motion -> dead step at index 1
  const step = stepsFor(4, 1, [4.3, 0, 7.6, 10.5]);
  const cad = findCadence(step, new Set(), W);
  assert.ok(cad, 'cadence found');
  assert.equal(cad.P, 4);
  assert.equal(cad.rho, 1);
  assert.ok(cad.score > 0.9);
  const pat = cadencePattern(cad.P, cad.rho, cad.profile);
  assert.deepEqual(pat.kept, [0, 2, 3]);
  assert.equal(pat.share.length, 4);
  assert.equal(pat.share[0], 0); // printed profile starts at the dead step
  assert.ok(pat.share[1] > 0.3 && pat.share[1] < 0.4, `share ${pat.share[1]}`);
});

test('evenly spaced motion -> no cadence', () => {
  const step = stepsFor(4, -1, [5, 5, 5, 5]);
  assert.equal(findCadence(step, new Set(), W), null);
});

test('every-other-frame duplicates are not treated as a degenerate period 2', () => {
  // frame 1 duplicates frame 0, frame 3 duplicates frame 2, ... A P=2 model would keep a
  // single real frame per period (nothing to interpolate), so findCadence moves on to P=4.
  const step = [];
  for (let k = 0; k < 100; k++) step.push(6, 0);
  const cad = findCadence(step, new Set(), W);
  assert.ok(cad);
  assert.equal(cad.P, 4);
  assert.deepEqual(cadencePattern(cad.P, cad.rho, cad.profile).kept, [0, 2]);
});

test('period 3 cadence is detected too', () => {
  const step = stepsFor(3, 0, [0, 6, 9]);
  const cad = findCadence(step, new Set(), W);
  assert.ok(cad);
  assert.equal(cad.P, 3);
  assert.equal(cad.rho, 0);
});

test('windows touching a break are ignored', () => {
  const step = stepsFor(4, 1, [4.3, 0, 0, 0]); // 3 dead steps: only the first window is usable
  const breaks = new Set();
  for (let i = 3; i < step.length; i += 4) breaks.add(i);
  const cad = findCadence(step, breaks, W);
  assert.equal(cad, null, 'fewer than 8 clean windows -> no cadence');
});

test('cadencePattern maps every displayed offset onto its kept source', () => {
  const step = stepsFor(4, 2, [1, 1, 0, 1], 40, 0);
  const cad = findCadence(step, new Set(), W);
  const pat = cadencePattern(cad.P, cad.rho, cad.profile);
  assert.deepEqual(pat.kept, [0, 2, 3]);
  assert.deepEqual(pat.share, [0, 1 / 3, 1 / 3, 1 / 3]);
  // offset 1 is the duplicate: it is sourced from offset 0; 2 and 3 are real
  assert.deepEqual(pat.srcoff, { 0: 0, 1: 0, 2: 2, 3: 3 });
  assert.equal(pat.src[(cad.rho + 1) % 4], (cad.rho + 0) % 4);
  assert.deepEqual(pat.alphaEven, { 0: 0, 2: 1 / 3, 3: 2 / 3 });
});
