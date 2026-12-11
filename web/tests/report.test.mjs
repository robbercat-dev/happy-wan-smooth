import { test } from 'node:test';
import assert from 'node:assert/strict';
import { noPatternVerdict } from '../src/analysis/report.js';

const A = (over) => ({ n: 600, dupPairs: 0, breaks: new Map(), breakStats: { cut: 0 }, ...over });

test('an edited video is not called "already smooth"', () => {
  const v = noPatternVerdict(A({ breakStats: { cut: 12 }, dupPairs: 40 }), { fps: 25 });
  assert.equal(v.kind, 'edited');
  assert.equal(v.chip, 'edited video');
  assert.match(v.lead, /12 cuts/);
  assert.match(v.sub, /export at 24 fps/);
});

test('the 25 fps hint only appears for 25 fps files', () => {
  assert.doesNotMatch(noPatternVerdict(A({ breakStats: { cut: 5 } }), { fps: 24 }).sub, /fps/);
  assert.match(noPatternVerdict(A({ breakStats: { cut: 5 } }), { fps: 30 }).sub, /24 fps for Happy Wan/);
});

test('repeats without a steady pattern, too-short clips, and really even clips', () => {
  assert.equal(noPatternVerdict(A({ dupPairs: 30 }), { fps: 24 }).kind, 'irregular');
  assert.equal(noPatternVerdict(A({ n: 30 }), { fps: 24 }).kind, 'short');
  const even = noPatternVerdict(A({ dupPairs: 2 }), { fps: 24 });
  assert.equal(even.kind, 'even');
  assert.equal(even.chip, 'already smooth');
});

test('cuts are counted from the break reasons when breakStats is missing', () => {
  const breaks = new Map([[10, ['cut(hist 0.20)']], [50, ['cut(hist 0.10)']], [90, ['cut(hist 0.30)', 'motion 40% of width']], [95, ['motion 50% of width']]]);
  assert.equal(noPatternVerdict({ n: 600, dupPairs: 0, breaks }, { fps: 24 }).kind, 'edited');
});
