// makePlan: output frame times, frame pairs inside the same segment, RIFE timesteps.
import test from 'node:test';
import assert from 'node:assert/strict';
import { makePlan, neededFrames, segments } from '../src/analysis/plan.js';

// clip1-like analysis result (period 4, pha se 1, real frames at 0 / 0.183 / 0.513)
const A = {
  P: 4,
  rho: 1,
  kept: [0, 2, 3],
  src: { 1: 1, 2: 1, 3: 3, 0: 0 },
  srcoff: { 0: 0, 1: 0, 2: 2, 3: 3 },
  alpha: { 0: 0, 2: 0.183, 3: 0.513 },
  delta: 0.8,
  breaks: new Map(),
};

test('same fps keeps the frame count and covers the whole clip', () => {
  const { plan, segOf, segments: nSeg } = makePlan(A, 529, 24, 24);
  assert.equal(plan.length, 529);
  assert.equal(segOf.length, 529);
  assert.equal(nSeg, 1);
  // Without breaks every output frame lands between two real content times (the uneven timing
  // means only the exact endpoints are copies); with clip1's breaks the real plan has 129 copies.
  const rife = plan.filter((p) => p.kind === 'rife').length;
  assert.ok(rife > 500, `rife=${rife}`);
  assert.ok(plan.every((p) => p.kind === 'rife' || p.kind === 'copy'));
});

test('timesteps are inside (COPY_EPS, 1-COPY_EPS) and frame pairs never cross a break', () => {
  const broken = { ...A, breaks: new Map([[100, ['cut(hist 0.10)']]]) };
  const { plan } = makePlan(broken, 200, 24, 24);
  for (const p of plan) {
    if (p.kind === 'copy') continue;
    assert.ok(p.t > 0.04 && p.t < 0.96, `t=${p.t}`);
    assert.ok(p.a < p.b, 'a before b');
    assert.ok(!broken.breaks.has(p.a), 'never bridge the cut from a');
    assert.ok(!(p.a <= 100 && p.b >= 101), 'pair stays on one side of the cut');
  }
});

test('a break splits the plan into segments', () => {
  const broken = { ...A, breaks: new Map([[10, ['x']], [20, ['y']]]) };
  const { segOf, segments: nSeg } = makePlan(broken, 33, 24, 24);
  assert.equal(nSeg, 3);
  assert.equal(segOf[10], 0);
  assert.equal(segOf[11], 1);
  assert.equal(segOf[21], 2);
});

test('duplicate frames collapse to one key per segment (no zero-length RIFE steps)', () => {
  const { plan } = makePlan(A, 40, 24, 24);
  // frames 1 and 2 share a timestamp; no output frame may interpolate between them
  for (const p of plan) if (p.kind === 'rife') assert.ok(!(p.a === 1 && p.b === 2));
});

test('resampling to another fps changes the output count, not the structure', () => {
  const { plan } = makePlan(A, 48, 24, 30);
  assert.equal(plan.length, 60);
});

test('an unrelated clip with no cadence is a plain copy of every frame', () => {
  const plain = { P: 1, rho: 0, kept: [0], src: { 0: 0 }, srcoff: { 0: 0 }, alpha: { 0: 0 }, delta: 0, breaks: new Map() };
  const { plan } = makePlan(plain, 12, 24, 24);
  assert.deepEqual(plan, Array.from({ length: 12 }, (_, i) => ({ kind: 'copy', frame: i })));
});

test('segments() assigns ids from breaks', () => {
  assert.deepEqual([...segments(6, new Set([2]))], [0, 0, 0, 1, 1, 1]);
});

test('neededFrames lists every decoded frame the plan touches, sorted', () => {
  const { plan } = makePlan(A, 40, 24, 24);
  const needed = neededFrames(plan);
  assert.ok(needed.length > 0);
  assert.deepEqual(needed, [...needed].sort((a, b) => a - b));
  for (const p of plan) {
    if (p.kind === 'copy') assert.ok(needed.includes(p.frame));
    else assert.ok(needed.includes(p.a) && needed.includes(p.b));
  }
});
