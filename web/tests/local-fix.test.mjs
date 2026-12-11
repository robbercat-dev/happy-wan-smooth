// Local fix maths: unreliable-pixel mask, morphology, blob filter, feather and the full-size blend.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  badMask, compositePatch, dilateRect, dropSmallBlobs, fixMask, gaussianBlur, open3, reflect101,
} from '../src/analysis/local-fix.js';
import { FIX_AREA_MIN } from '../src/constants.js';

/** Move a 16x16 square 8 px to the right inside a 64x64 frame: f points right in the source, r left
 *  in the destination (so the forward/backward pair is consistent inside the square). */
function movingSquare(w = 64, h = 64) {
  const f = new Float32Array(w * h * 2);
  const r = new Float32Array(w * h * 2);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 2;
      if (x >= 16 && x < 32 && y >= 16 && y < 32) f[i] = 8;
      if (x >= 24 && x < 40 && y >= 16 && y < 32) r[i] = -8;
    }
  }
  return { f, r };
}

const constantField = (w, h, fx, fy = 0) => {
  const f = new Float32Array(w * h * 2);
  for (let i = 0; i < w * h; i++) { f[i * 2] = fx; f[i * 2 + 1] = fy; }
  return f;
};

test('a fast local subject becomes an unreliable area of about its own size', () => {
  const w = 64;
  const h = 64;
  const { f, r } = movingSquare(w, h);
  const { bad, area } = badMask(f, r, w, h, 'strong');
  assert.ok(area > 0.05 && area < 0.08, `area=${area}`); // 16x16 = 6.25 % of the frame
  assert.equal(bad[24 * w + 24], 1); // inside the moving square
  assert.equal(bad[2 * w + 2], 0); // calm background
});

test('uniform camera motion is not "fast local motion"', () => {
  const w = 48;
  const h = 48;
  const f = constantField(w, h, 5, 2);
  const r = constantField(w, h, -5, -2);
  const { area } = badMask(f, r, w, h, 'strong');
  assert.equal(area, 0);
  assert.equal(fixMask(f, r, w, h, 'strong').mask, null);
});

test('a single speckle is removed by the 3x3 open', () => {
  const w = 48;
  const h = 48;
  const { f, r } = movingSquare(w, h);
  // keep only one bad pixel: wipe the square's flow, put a spike in one pixel
  f.fill(0);
  r.fill(0);
  f[(20 * w + 20) * 2] = 12;
  const { area } = badMask(f, r, w, h, 'strong');
  assert.equal(area, 0);
});

test('blobs below the preset minimum are dropped, bigger ones kept', () => {
  const w = 100;
  const h = 100; // 10000 px; blobMin 0.004 = 40 px
  const make = (side) => {
    const f = new Float32Array(w * h * 2);
    for (let y = 10; y < 10 + side; y++) {
      for (let x = 10; x < 10 + side; x++) f[(y * w + x) * 2] = 20;
    }
    return f;
  };
  const small = badMask(make(5), new Float32Array(w * h * 2), w, h, 'strong');
  assert.equal(small.area, 0); // 25 px = 0.25 % < 0.4 %
  const big = badMask(make(8), new Float32Array(w * h * 2), w, h, 'strong');
  assert.ok(big.area > 0.004, `area=${big.area}`); // 64 px = 0.64 %
});

test('the mask is soft: 1 over the subject, 0 far away, feathered in between', () => {
  const w = 64;
  const h = 64;
  const { f, r } = movingSquare(w, h);
  const { mask, area } = fixMask(f, r, w, h, 'strong');
  assert.ok(area > FIX_AREA_MIN);
  assert.ok(mask instanceof Float32Array);
  assert.equal(mask[24 * w + 24], 1);
  assert.ok(mask[0] < 0.1, `corner=${mask[0]}`); // the 24 px blur tail may reach it
  // dilation (15 px) + blur (sigma 6) grows the patch well beyond the 16 px square
  const row = 24;
  let covered = 0;
  for (let x = 0; x < w; x++) if (mask[row * w + x] > 0.5) covered++;
  assert.ok(covered > 16 + 10, `covered=${covered}`);
  // and the outer frame stays clean
  assert.ok(mask[2 * w + 2] < 0.1);
});

test('fixMask returns no mask for an area below FIX_AREA_MIN', () => {
  // a 3x3 blob at 200x200 = 0.02 % < 0.2 %, with the blob filter off so it survives
  const w = 200;
  const h = 200;
  const noBlob = { relMin: 0.02, relFast: 0.06, blobMin: 0 };
  const f = new Float32Array(w * h * 2);
  for (let y = 50; y < 53; y++) for (let x = 50; x < 53; x++) f[(y * w + x) * 2] = 40;
  const { area } = badMask(f, new Float32Array(w * h * 2), w, h, noBlob);
  assert.ok(area > 0 && area < FIX_AREA_MIN, `area=${area}`);
  assert.equal(fixMask(f, new Float32Array(w * h * 2), w, h, noBlob).mask, null);
});

test('compositePatch blends nearest and RIFE by the upscaled mask', () => {
  const mw = 2;
  const mh = 2;
  const w = 4;
  const h = 4;
  const rife = new Uint8ClampedArray(w * h * 4).fill(10);
  const near = new Uint8ClampedArray(w * h * 4).fill(200);
  for (let i = 3; i < rife.length; i += 4) rife[i] = 255;
  for (let i = 3; i < near.length; i += 4) near[i] = 255;

  const none = compositePatch(rife, near, new Float32Array(4), mw, mh, w, h);
  assert.equal(none[0], 10); // mask 0 -> pure RIFE
  const all = compositePatch(rife, near, new Float32Array(4).fill(1), mw, mh, w, h);
  assert.equal(all[0], 200); // mask 1 -> pure nearest frame
  const half = compositePatch(rife, near, new Float32Array(4).fill(0.5), mw, mh, w, h);
  assert.equal(half[0], 105); // 0.5 * (10 + 200)
  // a single masked corner only affects the corresponding output corner
  const corner = new Float32Array([1, 0, 0, 0]);
  const blend = compositePatch(rife, near, corner, mw, mh, w, h);
  assert.equal(blend[0], 200); // top-left pixel sits exactly on mask[0]
  const last = (h - 1) * w * 4 + (w - 1) * 4;
  assert.equal(blend[last], 10); // bottom-right pixel sits exactly on mask[3] = 0
  assert.equal(blend[3], 255); // alpha preserved
});

test('morphology and blur helpers behave like their OpenCV counterparts', () => {
  const mask = new Uint8Array(25);
  mask[12] = 1; // single centre pixel of a 5x5
  open3(mask, 5, 5);
  assert.equal(mask.reduce((a, b) => a + b, 0), 0); // erased by the open

  const dil = new Uint8Array(25);
  dil[12] = 1;
  dilateRect(dil, 5, 5, 3); // radius 1
  assert.equal(dil.reduce((a, b) => a + b, 0), 9);

  const blob = new Uint8Array(100);
  for (let y = 2; y < 5; y++) for (let x = 2; x < 6; x++) blob[y * 10 + x] = 1; // 12 px
  dropSmallBlobs(blob, 10, 10, 0.2); // needs >= 20 px
  assert.equal(blob.reduce((a, b) => a + b, 0), 0);

  // a constant field survives a normalised Gaussian untouched
  const flat = new Float32Array(64).fill(0.25);
  gaussianBlur(flat, 8, 8, 2);
  for (const v of flat) assert.ok(Math.abs(v - 0.25) < 1e-6);

  // reflect-101: ... c b | a b c | b a ...
  assert.equal(reflect101(-1, 3), 1);
  assert.equal(reflect101(-2, 3), 2);
  assert.equal(reflect101(3, 3), 1);
  assert.equal(reflect101(4, 3), 0);
  assert.equal(reflect101(1, 1), 0);
});
