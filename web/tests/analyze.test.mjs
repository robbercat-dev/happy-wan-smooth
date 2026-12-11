// analyzeClip glue: analysis size rounding, the no-pattern path, and the uniform fallback.
import test from 'node:test';
import assert from 'node:assert/strict';
import { analysisSize, analyzeClip, applyTiming } from '../src/analysis/analyze.js';

const cleanStats = { bad: 0.01, mag: 0.01, mean: 5, block: 0.05, p95: 0.01 };

test('analysis size is 360 wide with an even height', () => {
  assert.deepEqual(analysisSize(720, 1280), { aw: 360, ah: 640 });
  const hd = analysisSize(1920, 1080);
  assert.equal(hd.aw, 360);
  assert.equal(hd.ah % 2, 0);
  assert.ok(Math.abs(hd.ah - 202) <= 2);
});

test('a clip with evenly spaced motion has no pattern and copies every frame', () => {
  const n = 40;
  const diff = new Array(n - 1).fill(6);
  const corr = new Array(n - 1).fill(0.99);
  const stats = Array.from({ length: n - 1 }, (_, i) => ({ ...cleanStats, mean: 5 + (i % 3) * 0.1 }));
  const A = analyzeClip({ n, width: 720, height: 1280, diff, corr, stats });
  assert.equal(A.pattern, null);
  assert.equal(A.P, 1);
  assert.equal(A.breaks.size, 0);
  assert.deepEqual(A.alpha, { 0: 0 });
  assert.deepEqual(A.timingRequests, []);
});

test('uniform mode keeps even alpha and asks for no flow projections', () => {
  const n = 40;
  const diff = new Array(n - 1).fill(6);
  const corr = new Array(n - 1).fill(0.99);
  // 3 moving steps + 1 dead step per 4
  const stats = Array.from({ length: n - 1 }, (_, i) => ({ ...cleanStats, mean: i % 4 === 1 ? 0.001 : 6 }));
  const A = analyzeClip({ n, width: 720, height: 1280, diff, corr, stats, uniform: true });
  assert.equal(A.P, 4);
  assert.equal(A.measured, false);
  assert.deepEqual(A.alpha, A.alphaEven);
  assert.deepEqual(A.timingRequests, []);
  assert.ok(Math.abs(A.delta - 0.5) < 1e-9); // even spacing: +1/3 per kept offset
});

test('applyTiming keeps the result object immutable', () => {
  const n = 40;
  const diff = new Array(n - 1).fill(6);
  const corr = new Array(n - 1).fill(0.99);
  const stats = Array.from({ length: n - 1 }, (_, i) => ({ ...cleanStats, mean: i % 4 === 1 ? 0.001 : 6 }));
  const A = analyzeClip({ n, width: 720, height: 1280, diff, corr, stats });
  const before = JSON.stringify(A);
  const A2 = applyTiming(A, A.timingRequests.map(() => ({ valid: true, est: [0.2, 0.5] })));
  assert.equal(JSON.stringify(A), before);
  assert.notEqual(A2, A);
  assert.equal(A2.measured, true);
});
