// The LOCAL FIX step of python/wan_smooth.py, ported to plain JS.
//
// Inside an in-between that RIFE would smear because one subject moves fast, show the nearest real
// frame in a soft patch around that subject and keep RIFE everywhere else. The unsafe pixels are the
// ones that move relative to the camera (flow minus the frame's median flow) and are either
// forward/backward inconsistent or simply very fast; a 3x3 open and a small-blob filter remove
// speckle, then the patch is dilated and feathered.
//
//   bad  = ((fb > max(1, 0.1*mag)) & (rel > rel_min*w)) | (rel > rel_fast*w)
//   open3, drop blobs < blob_min*w*h, area = mean(bad)
//   area <= FIX_AREA_MIN  -> no patch
//   area >  FIX_AREA_MAX  -> the caller copies the nearest real frame instead of using RIFE
//   mask = clip(gaussian(dilate(bad, FIX_GROW)) * 1.5, 0, 1)   at analysis size
//
// Everything here is pure (no OpenCV, no DOM) so the maths is unit-tested in Node; the flow fields
// come from flow-worker.js (Farneback).
import { FIX_AREA_MIN, FIX_GROW, FIX_PRESETS, FIX_SOFT } from '../constants.js';
import { median } from './math.js';

let scratch = null;

/** Reused buffers (this module runs on one pair at a time in a worker). */
function getScratch(n) {
  if (!scratch || scratch.n !== n) {
    scratch = {
      n,
      fx: new Float64Array(n),
      fy: new Float64Array(n),
      seen: new Uint8Array(n),
      stack: new Int32Array(n),
      members: new Int32Array(n),
      tmp: new Uint8Array(n),
      mask: new Uint8Array(n),
      float: new Float32Array(n),
    };
  }
  return scratch;
}

/** Bilinear sample of an interleaved (x,y) flow field with border replication (cv2.remap). */
export function sampleFlow(field, x, y, w, h, out) {
  const cx = x < 0 ? 0 : x > w - 1 ? w - 1 : x;
  const cy = y < 0 ? 0 : y > h - 1 ? h - 1 : y;
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = x0 + 1 < w ? x0 + 1 : w - 1;
  const y1 = y0 + 1 < h ? y0 + 1 : h - 1;
  const ax = cx - x0;
  const ay = cy - y0;
  const i00 = (y0 * w + x0) * 2;
  const i10 = (y0 * w + x1) * 2;
  const i01 = (y1 * w + x0) * 2;
  const i11 = (y1 * w + x1) * 2;
  const w00 = (1 - ax) * (1 - ay);
  const w10 = ax * (1 - ay);
  const w01 = (1 - ax) * ay;
  const w11 = ax * ay;
  out[0] = field[i00] * w00 + field[i10] * w10 + field[i01] * w01 + field[i11] * w11;
  out[1] = field[i00 + 1] * w00 + field[i10 + 1] * w10 + field[i01 + 1] * w01 + field[i11 + 1] * w11;
}

/**
 * Unreliable-pixel mask at analysis size.
 * @param {Float32Array} f forward flow a->b, interleaved
 * @param {Float32Array} r backward flow b->a, interleaved
 * @returns {{bad: Uint8Array, area: number}} area = fraction of the frame after filtering
 */
export function badMask(f, r, w, h, presetName = 'strong') {
  // a name from FIX_PRESETS, or an explicit {relMin, relFast, blobMin} object (used by tests)
  const preset = typeof presetName === 'string'
    ? FIX_PRESETS[presetName] || FIX_PRESETS.strong
    : presetName;
  const n = w * h;
  const s = getScratch(n);
  const bad = s.mask;
  bad.fill(0);
  const fxCopy = s.fx;
  const fyCopy = s.fy;
  for (let i = 0; i < n; i++) {
    fxCopy[i] = f[i * 2];
    fyCopy[i] = f[i * 2 + 1];
  }
  const medX = median(fxCopy);
  const medY = median(fyCopy);
  const sampled = new Float32Array(2);
  const relGate = preset.relMin * w;
  const fastGate = preset.relFast * w;
  let count = 0;
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      const fx = f[i * 2];
      const fy = f[i * 2 + 1];
      const mag = Math.sqrt(fx * fx + fy * fy);
      const relX = fx - medX;
      const relY = fy - medY;
      const rel = Math.sqrt(relX * relX + relY * relY);
      if (rel <= relGate && rel <= fastGate) continue;
      sampleFlow(r, x + fx, y + fy, w, h, sampled);
      const fb = Math.sqrt((fx + sampled[0]) ** 2 + (fy + sampled[1]) ** 2);
      if ((fb > Math.max(1, 0.1 * mag) && rel > relGate) || rel > fastGate) {
        bad[i] = 1;
        count++;
      }
    }
  }
  let area = count / n;
  if (area === 0) return { bad, area: 0 };
  open3(bad, w, h);
  if (preset.blobMin > 0) dropSmallBlobs(bad, w, h, preset.blobMin);
  area = 0;
  for (let i = 0; i < n; i++) if (bad[i]) area++;
  area /= n;
  return { bad, area };
}

/** 3x3 morphological open (erode then dilate), same border handling as OpenCV's default. */
export function open3(mask, w, h) {
  const tmp = getScratch(mask.length).tmp;
  // horizontal pass: erode (outside = 1), then vertical; then dilate (outside = 0) the same way.
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const l = x > 0 ? mask[row + x - 1] : 1;
      const c = mask[row + x];
      const r = x + 1 < w ? mask[row + x + 1] : 1;
      tmp[row + x] = l & c & r;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    const up = y > 0 ? row - w : -1;
    const dn = y + 1 < h ? row + w : -1;
    for (let x = 0; x < w; x++) {
      const a = up >= 0 ? tmp[up + x] : 1;
      const b = tmp[row + x];
      const c = dn >= 0 ? tmp[dn + x] : 1;
      mask[row + x] = a & b & c;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const l = x > 0 ? mask[row + x - 1] : 0;
      const c = mask[row + x];
      const r = x + 1 < w ? mask[row + x + 1] : 0;
      tmp[row + x] = l | c | r;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    const up = y > 0 ? row - w : -1;
    const dn = y + 1 < h ? row + w : -1;
    for (let x = 0; x < w; x++) {
      const a = up >= 0 ? tmp[up + x] : 0;
      const b = tmp[row + x];
      const c = dn >= 0 ? tmp[dn + x] : 0;
      mask[row + x] = a | b | c;
    }
  }
}

/** Drop 8-connected components smaller than `minFraction` of the frame (cv2 CC stats + keep[lab]). */
export function dropSmallBlobs(mask, w, h, minFraction) {
  const n = w * h;
  const minArea = minFraction * n;
  if (minArea <= 0) return;
  const sc = getScratch(n);
  const seen = sc.seen;
  seen.fill(0);
  const stack = sc.stack;
  const members = sc.members;
  for (let start = 0; start < n; start++) {
    if (!mask[start] || seen[start]) continue;
    let top = 0;
    let count = 0;
    stack[top++] = start;
    seen[start] = 1;
    while (top > 0) {
      const p = stack[--top];
      members[count++] = p;
      const y = (p / w) | 0;
      const x = p - y * w;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const q = yy * w + xx;
          if (mask[q] && !seen[q]) {
            seen[q] = 1;
            stack[top++] = q;
          }
        }
      }
    }
    if (count < minArea) for (let k = 0; k < count; k++) mask[members[k]] = 0;
  }
}

/**
 * Dilate with a `size x size` rectangle (anchored at its centre), separable max filter.
 * Outside the frame counts as 0, like OpenCV's morphology border.
 */
export function dilateRect(src, w, h, size) {
  const radius = (size - 1) >> 1;
  const tmp = getScratch(src.length).tmp;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let v = 0;
      const lo = Math.max(0, x - radius);
      const hi = Math.min(w - 1, x + radius);
      for (let xx = lo; xx <= hi; xx++) if (src[row + xx]) { v = 1; break; }
      tmp[row + x] = v;
    }
  }
  for (let y = 0; y < h; y++) {
    const lo = Math.max(0, y - radius);
    const hi = Math.min(h - 1, y + radius);
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let yy = lo; yy <= hi; yy++) if (tmp[yy * w + x]) { v = 1; break; }
      src[y * w + x] = v;
    }
  }
  return src;
}

/** OpenCV's borderInterpolate() for BORDER_REFLECT_101. */
export function reflect101(p, len) {
  if (len === 1) return 0;
  while (p < 0 || p >= len) {
    if (p < 0) p = -p - 1 + 1;
    else p = len - 1 - (p - len) - 1;
  }
  return p;
}

/**
 * Separable Gaussian blur of a float32 mask, sigma `sigma`, border reflect-101. The kernel size
 * follows OpenCV's rule for ksize=(0,0) on float images: odd(round(sigma*4*2+1)).
 */
export function gaussianBlur(src, w, h, sigma) {
  const ksize = (Math.round(sigma * 4 * 2 + 1) | 1);
  const radius = (ksize - 1) >> 1;
  const kernel = new Float32Array(ksize);
  let sum = 0;
  for (let i = 0; i < ksize; i++) {
    const d = i - radius;
    const v = Math.exp(-(d * d) / (2 * sigma * sigma));
    kernel[i] = v;
    sum += v;
  }
  for (let i = 0; i < ksize; i++) kernel[i] /= sum;
  const tmp = getScratch(w * h).float;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = 0; k < ksize; k++) acc += src[row + reflect101(x + k - radius, w)] * kernel[k];
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = 0; k < ksize; k++) acc += tmp[reflect101(y + k - radius, h) * w + x] * kernel[k];
      src[y * w + x] = acc;
    }
  }
  return src;
}

/**
 * Full fix mask: bad pixels -> open/blobs -> area gate -> dilate + feather.
 * @returns {{mask: Float32Array|null, area: number}} mask in 0..1 at analysis size,
 *          null when the area is too small to be worth a patch.
 */
export function fixMask(f, r, w, h, presetName = 'strong') {
  const { bad, area } = badMask(f, r, w, h, presetName);
  if (area <= FIX_AREA_MIN) return { mask: null, area };
  dilateRect(bad, w, h, FIX_GROW);
  const mask = new Float32Array(w * h);
  for (let i = 0; i < mask.length; i++) mask[i] = bad[i] ? 1 : 0;
  gaussianBlur(mask, w, h, FIX_SOFT);
  for (let i = 0; i < mask.length; i++) mask[i] = Math.min(1, Math.max(0, mask[i] * 1.5));
  return { mask, area };
}

/**
 * Composite the patch at full size: nearest-real-frame where the mask is high, RIFE where it is low.
 * The analysis-size mask is upscaled with OpenCV's INTER_LINEAR mapping.
 * @returns {Uint8ClampedArray} RGBA of the output frame
 */
export function compositePatch(rifeRgba, nearestRgba, mask, mw, mh, w, h) {
  // Masks are stored as bytes (0..255) between analysis and render to keep memory small.
  const k = mask instanceof Uint8Array ? 1 / 255 : 1;
  const out = new Uint8ClampedArray(w * h * 4);
  const x0 = new Int32Array(w);
  const x1 = new Int32Array(w);
  const wx = new Float32Array(w);
  const y0 = new Int32Array(h);
  const y1 = new Int32Array(h);
  const wy = new Float32Array(h);
  const scaleX = mw / w;
  const scaleY = mh / h;
  for (let x = 0; x < w; x++) {
    const sx = Math.min(mw - 1, Math.max(0, (x + 0.5) * scaleX - 0.5));
    const i = Math.floor(sx);
    x0[x] = i;
    x1[x] = i + 1 < mw ? i + 1 : mw - 1;
    wx[x] = sx - i;
  }
  for (let y = 0; y < h; y++) {
    const sy = Math.min(mh - 1, Math.max(0, (y + 0.5) * scaleY - 0.5));
    const i = Math.floor(sy);
    y0[y] = i;
    y1[y] = i + 1 < mh ? i + 1 : mh - 1;
    wy[y] = sy - i;
  }
  for (let y = 0; y < h; y++) {
    const r0 = y0[y] * mw;
    const r1 = y1[y] * mw;
    const fy = wy[y];
    for (let x = 0; x < w; x++) {
      const ax = wx[x];
      const m11 = mask[r0 + x0[x]];
      const m21 = mask[r0 + x1[x]];
      const m12 = mask[r1 + x0[x]];
      const m22 = mask[r1 + x1[x]];
      const mTop = m11 + (m21 - m11) * ax;
      const mBot = m12 + (m22 - m12) * ax;
      const m = (mTop + (mBot - mTop) * fy) * k;
      const p = (y * w + x) * 4;
      out[p] = nearestRgba[p] * m + rifeRgba[p] * (1 - m);
      out[p + 1] = nearestRgba[p + 1] * m + rifeRgba[p + 1] * (1 - m);
      out[p + 2] = nearestRgba[p + 2] * m + rifeRgba[p + 2] * (1 - m);
      out[p + 3] = 255;
    }
  }
  return out;
}

/** Float mask (0..1) -> bytes (0..255) for storage and transfer. */
export function quantizeMask(mask) {
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) out[i] = Math.round(mask[i] * 255);
  return out;
}
