// Break detection: cuts, flow-inconsistent pairs, huge moves, fast local motion.
import test from 'node:test';
import assert from 'node:assert/strict';
import { findBreaks } from '../src/analysis/breaks.js';
import { LOCAL_BAD_MAX, LOCAL_P95_MAX } from '../src/constants.js';

const W = 360;
const clean = { bad: 0.02, mag: 0.01, mean: 2, block: 0.05, p95: 0.01 };

function input(overrides = {}, n = 6) {
  const diff = new Array(n - 1).fill(5);
  const corr = new Array(n - 1).fill(0.99);
  const stats = Array.from({ length: n - 1 }, () => ({ ...clean }));
  for (const [i, patch] of Object.entries(overrides)) {
    if (patch.diff !== undefined) diff[i] = patch.diff;
    if (patch.corr !== undefined) corr[i] = patch.corr;
    if (patch.stats) Object.assign(stats[i], patch.stats);
  }
  return { diff, corr, stats };
}

test('clean pairs produce no breaks and copy the step motion', () => {
  const r = findBreaks(input(), W);
  assert.equal(r.breaks.size, 0);
  assert.deepEqual([...r.step], [2, 2, 2, 2, 2]);
});

test('duplicate pairs are counted and skip flow entirely', () => {
  const r = findBreaks(
    input({ 2: { diff: 0.3, stats: { bad: 9, mag: 9, mean: 9, block: 9, p95: 9 } } }),
    W,
  );
  assert.equal(r.dup[2], 1);
  assert.deepEqual(r.reasons.dup, 1);
  assert.equal(r.breaks.size, 0);
  assert.equal(r.step[2], 0);
});

test('hard cut, inconsistent flow, big move and fast local motion get the reference reasons', () => {
  const r = findBreaks(
    input({
      0: { corr: 0.41 },
      1: { stats: { bad: 0.98 } },
      2: { stats: { mag: 0.29 } },
      3: { stats: { block: 0.87, p95: 0.27 } },
    }),
    W,
  );
  assert.deepEqual(r.breaks.get(0), ['cut(hist 0.41)']);
  assert.deepEqual(r.breaks.get(1), ['flow-inconsistent 0.98']);
  assert.deepEqual(r.breaks.get(2), ['motion 29% of width']);
  assert.deepEqual(r.breaks.get(3), ['fast local motion (block 87% inconsistent, p95 27% of width)']);
});

test('fast local motion needs BOTH the worst block and the p95 motion', () => {
  const onlyBlock = findBreaks(input({ 0: { stats: { block: 0.95, p95: LOCAL_P95_MAX / 2 } } }), W);
  assert.equal(onlyBlock.breaks.size, 0);
  const onlyP95 = findBreaks(input({ 0: { stats: { block: LOCAL_BAD_MAX / 2, p95: 0.3 } } }), W);
  assert.equal(onlyP95.breaks.size, 0);
  // thresholds are strict "greater than", like the reference
  const atLimit = findBreaks(
    input({ 0: { stats: { block: LOCAL_BAD_MAX, p95: LOCAL_P95_MAX } } }),
    W,
  );
  assert.equal(atLimit.breaks.size, 0);
  const justOver = findBreaks(
    input({ 0: { stats: { block: LOCAL_BAD_MAX + 0.01, p95: LOCAL_P95_MAX + 0.001 } } }),
    W,
  );
  assert.equal(justOver.breaks.size, 1);
});

test('a pair can have several reasons, in reference order', () => {
  const r = findBreaks(
    input({ 0: { corr: 0.15, stats: { bad: 0.98, mag: 0.3, block: 1, p95: 0.19 } } }),
    W,
  );
  assert.deepEqual(r.breaks.get(0), [
    'cut(hist 0.15)',
    'flow-inconsistent 0.98',
    'motion 30% of width',
    'fast local motion (block 100% inconsistent, p95 19% of width)',
  ]);
});

test('missing flow stats for a non-duplicate pair is a programming error', () => {
  const bad = input();
  bad.stats[1] = null;
  assert.throws(() => findBreaks(bad, W), /missing flow stats for pair 1/);
});
