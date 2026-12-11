// Numeric helpers: percentile/median semantics must match numpy, histogram + gray conversion
// must match OpenCV's 8-bit paths (the reference compares against those numbers).
import test from 'node:test';
import assert from 'node:assert/strict';
import { blockMax, grayFromRgba, histCorrelation, hsvHistogram, meanAbsDiff, median, percentile } from '../src/analysis/math.js';

test('percentile matches np.percentile linear interpolation', () => {
  const a = [5, 1, 4, 2, 3]; // unsorted on purpose
  assert.equal(percentile(a, 0.5), 3);
  assert.equal(percentile(a, 0), 1);
  assert.equal(percentile(a, 1), 5);
  assert.ok(Math.abs(percentile(a, 0.95) - 4.8) < 1e-12); // np: 4.8
  assert.equal(percentile([7], 0.95), 7);
  const b = Array.from({ length: 10 }, (_, i) => i + 1);
  assert.ok(Math.abs(percentile(b, 0.95) - 9.55) < 1e-12);
});

test('median matches np.median (even counts average the middle)', () => {
  assert.equal(median([3, 1, 4, 1, 5]), 3);
  assert.equal(median([4, 1, 3, 2]), 2.5);
  assert.equal(median([2]), 2);
  assert.equal(median([9, 1]), 5);
  const big = Float64Array.from({ length: 1000 }, (_, i) => (i * 37) % 1000);
  const sorted = [...big].sort((x, y) => x - y);
  assert.equal(median(big), (sorted[499] + sorted[500]) / 2);
});

test('meanAbsDiff is the reference np.abs(a-b).mean()', () => {
  assert.equal(meanAbsDiff([0, 10, 20], [10, 20, 30]), 10);
  assert.equal(meanAbsDiff([0.09, 0.03], [0, 0]), 0.06);
});

test('gray conversion uses OpenCV BGR2GRAY weights', () => {
  const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 255]);
  const gray = grayFromRgba(rgba, 4, 1);
  // OpenCV 8-bit: 0.299R + 0.587G + 0.114B
  assert.deepEqual([...gray], [76, 150, 29, 18]);
});

test('HSV histogram is 16x8x8, L2-normalised, with OpenCV hue scaling', () => {
  // solid red: H=0, S=255, V=255 -> bin (0, 7, 7), one count, norm 1
  const red = new Uint8ClampedArray([255, 0, 0, 255]);
  const h = hsvHistogram(red, 1, 1);
  assert.equal(h.length, 1024);
  assert.equal(h[(0 * 8 + 7) * 8 + 7], 1);
  // solid green: H=120 (OpenCV 8-bit 60) -> bin 5
  const green = hsvHistogram(new Uint8ClampedArray([0, 255, 0, 255]), 1, 1);
  assert.equal(green[(5 * 8 + 7) * 8 + 7], 1);
});

test('histogram correlation matches cv2.compareHist(HISTCMP_CORREL)', () => {
  const a = new Float64Array([1, 2, 3, 4]);
  const b = new Float64Array([1, 2, 3, 5]);
  const expected = pearson([1, 2, 3, 4], [1, 2, 3, 5]);
  assert.ok(Math.abs(histCorrelation(a, b) - expected) < 1e-12);
  assert.ok(Math.abs(histCorrelation(a, a) - 1) < 1e-12);
  const one = new Float64Array(1024);
  const two = new Float64Array(1024);
  one[0] = 1;
  two[1023] = 1;
  assert.ok(Math.abs(histCorrelation(one, two) + 1 / 1023) < 1e-9);
});

test('blockMax reproduces cv2 area-resize max of a binary mask', () => {
  const w = 8;
  const h = 8;
  const mask = new Uint8Array(w * h);
  // top-left 2x2 block = 4x2 px inside block (0,0) of a 4x4 grid
  for (let y = 0; y < 2; y++) for (let x = 0; x < 4; x++) mask[y * w + x] = 1;
  assert.equal(blockMax(mask, w, h, 4, 4), 1); // block (0,0) fully set: 4x2 grid cell is 2x2 -> all set
  mask.fill(0);
  mask[0] = 1;
  assert.equal(blockMax(mask, w, h, 4, 4), 0.25); // 1 of 4 px in that block
  assert.equal(blockMax(mask, w, h, 8, 8), 1);
});

function pearson(a, b) {
  const ma = a.reduce((x, y) => x + y, 0) / a.length;
  const mb = b.reduce((x, y) => x + y, 0) / b.length;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < a.length; i++) {
    num += (a[i] - ma) * (b[i] - mb);
    da += (a[i] - ma) ** 2;
    db += (b[i] - mb) ** 2;
  }
  return num / Math.sqrt(da * db);
}
