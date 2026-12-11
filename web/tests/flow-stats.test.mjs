// Per-pair flow statistics (forward/backward consistency, motion percentiles, worst block) and
// the timing projection, on synthetic interleaved flow fields.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fieldStats, flowProjection, magnitudes, pairStatsFromFlow } from '../src/analysis/flow-stats.js';

/** Interleaved (x,y) flow field; `fn(x,y)` can vary per pixel. */
function field(w, h, fn) {
  const a = new Float32Array(w * h * 2);
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      const [fx, fy] = fn(x, y);
      a[i * 2] = fx;
      a[i * 2 + 1] = fy;
    }
  }
  return a;
}

const constant = (fx, fy = 0) => () => [fx, fy];

test('perfectly consistent constant flow: no inconsistent pixels, exact motion', () => {
  const w = 40;
  const h = 64;
  const s = pairStatsFromFlow(field(w, h, constant(4)), field(w, h, constant(-4)), w, h);
  assert.equal(s.bad, 0);
  assert.equal(s.block, 0);
  assert.equal(s.mag, 4 / w); // median motion / width
  assert.ok(Math.abs(s.mean - 4) < 1e-9);
  assert.ok(Math.abs(s.p95 - 4 / w) < 1e-9);
});

test('zero flow (duplicate frame): everything is zero', () => {
  const s = pairStatsFromFlow(field(20, 30, constant(0)), field(20, 30, constant(0)), 20, 30);
  assert.deepEqual(s, { bad: 0, mag: 0, mean: 0, block: 0, p95: 0 });
});

test('mismatched backward flow counts as inconsistent, worst block dominates', () => {
  const w = 40;
  const h = 64;
  const f = field(w, h, constant(3));
  // backward flow is wrong where the forward flow points into x in [3,12]
  const r = field(w, h, (x) => [x >= 3 && x <= 12 ? 100 : -3, 0]);
  const s = pairStatsFromFlow(f, r, w, h);
  // pixels x in 0..9 sample into the bad region; 10 of the 37 "inside" columns -> 640/2368
  assert.ok(Math.abs(s.bad - 640 / 2368) < 0.01, `bad=${s.bad}`);
  assert.equal(s.block, 1); // portrait grid 4x8 -> blocks 10x8 px, that region fills block (0,0)
  assert.equal(s.mag, 3 / w);
});

test('the 1-px consistency floor still tolerates tiny motion noise', () => {
  // 0.5 px forward flow, backward flow off by 1.5 px: fb = 1.5 > max(1, 0.05) -> inconsistent
  const w = 40;
  const h = 64;
  const inconsistent = pairStatsFromFlow(field(w, h, constant(0.5)), field(w, h, constant(-2)), w, h);
  assert.equal(inconsistent.bad, 1);
  // a 0.2 px error on a 2 px flow stays under the 1 px floor
  const ok = pairStatsFromFlow(field(w, h, constant(2)), field(w, h, constant(-2.2)), w, h);
  assert.equal(ok.bad, 0);
});

test('landscape frames use an 8x4 block grid', () => {
  const w = 80;
  const h = 40; // h < w -> landscape
  const f = field(w, h, constant(2));
  const r = field(w, h, (x, y) => [x < 22 && y < 11 ? 60 : -2, 0]);
  const s = pairStatsFromFlow(f, r, w, h);
  assert.equal(s.block, 1);
});

test('magnitudes + fieldStats', () => {
  const w = 4;
  const h = 3;
  const f = field(w, h, (x) => [3, 4]);
  const out = new Float32Array(w * h);
  magnitudes(f, out);
  assert.ok([...out].every((v) => Math.abs(v - 5) < 1e-6));
  const s = fieldStats(f, w);
  assert.ok(Math.abs(s.median - 5) < 1e-6);
  assert.ok(Math.abs(s.p95 - 5) < 1e-6);
  assert.ok(Math.abs(s.mean - 5) < 1e-6);
});

test('flow projection: an offset at half a period projects to 0.5', () => {
  const w = 8;
  const h = 8;
  // forward period flow 4 px for the left half, 2 px for the right half; median = 3
  const pf = field(w, h, (x) => [x < w / 2 ? 4 : 2, 0]);
  // the offset moved exactly half of the period flow everywhere the mask selects
  const half = field(w, h, (x) => [x < w / 2 ? 2 : 1, 0]);
  const r = flowProjection(pf, [half], w, h);
  assert.ok(Math.abs(r.medianPx - 3) < 1e-6);
  assert.ok(Math.abs(r.est[0] - 0.5) < 1e-9, `est=${r.est[0]}`);
});

test('flow projection is monotonic in the offset and NaN without selected pixels', () => {
  const w = 8;
  const h = 8;
  const pf = field(w, h, (x) => [x < w / 2 ? 4 : 2, 0]);
  const q1 = field(w, h, (x) => [x < w / 2 ? 1 : 0.5, 0]);
  const q3 = field(w, h, (x) => [x < w / 2 ? 3 : 1.5, 0]);
  const r = flowProjection(pf, [q1, q3], w, h);
  assert.ok(r.est[0] < r.est[1]);
  const flat = flowProjection(field(w, h, constant(5)), [field(w, h, constant(2))], w, h);
  assert.ok(Number.isNaN(flat.est[0])); // no pixel above the median -> den = 0
});
