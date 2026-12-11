// Per-pair flow statistics, ported from Flow.pair_stats in python/wan_smooth.py.
//
// The reference works on two dense OpenCV fields:
//   f, r = flow(a,b), flow(b,a)
//   rb   = remap(r, gx + f.x, gy + f.y)          # backward flow sampled where the forward flow points
//   fb   = hypot(f.x + rb.x, f.y + rb.y)
//   mag  = hypot(f.x, f.y)
//   inside  = gx + f.x in [0,w) and gy + f.y in [0,h)
//   badpx   = (fb > max(1, 0.1*mag)) and inside     # same tolerance as the reference; kept after
//                                                   # the Farneback/tolerance sweep
//   bad     = sum(badpx) / max(sum(inside), 1)
//   block   = max over 32 blocks of the area-mean of badpx
//   return (bad, median(mag)/w, mean(mag), block, percentile(mag, 95)/w)
//
// The remap is done here in plain JS (bilinear, border replicate) instead of cv2.remap: fewer
// OpenCV bindings to trust in opencv.js, and it is exactly testable in Node.
import { blockMax, median, percentile } from './math.js';

let scratch = null; // reused per worker: this module is single-threaded

function getScratch(n) {
  if (!scratch || scratch.n !== n) {
    scratch = {
      n,
      mag: new Float64Array(n),
      mask: new Uint8Array(n),
      tmp: new Float32Array(2),
    };
  }
  return scratch;
}

/**
 * Sample an interleaved (x,y) flow field at a fractional position, bilinear + border replicate,
 * like cv2.remap(INTER_LINEAR, BORDER_REPLICATE).
 * @param {Float32Array} field interleaved [x0,y0,x1,y1,...]
 */
function sampleField(field, x, y, w, h, out) {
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
 * @param {Float32Array} f  forward flow, interleaved
 * @param {Float32Array} r  backward flow, interleaved
 * @returns {{bad:number,mag:number,mean:number,block:number,p95:number}}
 */
export function pairStatsFromFlow(f, r, w, h) {
  const n = w * h;
  const s = getScratch(n);
  const { mag, mask } = s;
  const sampled = s.tmp;
  let insideCount = 0;
  let badCount = 0;
  let magSum = 0;
  for (let y = 0, i = 0; y < h; y++) {
    for (let x = 0; x < w; x++, i++) {
      const ax = f[i * 2];
      const ay = f[i * 2 + 1];
      const m = Math.sqrt(ax * ax + ay * ay);
      mag[i] = m;
      magSum += m;
      const tx = x + ax;
      const ty = y + ay;
      if (!(tx >= 0 && tx < w && ty >= 0 && ty < h)) {
        mask[i] = 0;
        continue;
      }
      insideCount++;
      sampleField(r, tx, ty, w, h, sampled);
      const fb = Math.sqrt((ax + sampled[0]) ** 2 + (ay + sampled[1]) ** 2);
      if (fb > Math.max(1.0, 0.1 * m)) {
        mask[i] = 1;
        badCount++;
      } else {
        mask[i] = 0;
      }
    }
  }
  const cols = h > w ? 4 : 8;
  const rows = h > w ? 8 : 4;
  return {
    bad: badCount / Math.max(insideCount, 1),
    mag: median(mag) / w,
    mean: magSum / n,
    block: blockMax(mask, w, h, cols, rows),
    p95: percentile(mag, 0.95) / w,
  };
}

/** Magnitudes of an interleaved flow field into `out` (Float32Array or Float64Array). */
export function magnitudes(f, out) {
  for (let i = 0, n = out.length; i < n; i++) {
    const x = f[i * 2];
    const y = f[i * 2 + 1];
    out[i] = Math.sqrt(x * x + y * y);
  }
  return out;
}

/** Median / p95 / mean magnitude of a flow field (px). */
export function fieldStats(f, w) {
  const n = f.length / 2;
  const s = getScratch(n);
  magnitudes(f, s.mag);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += s.mag[i];
  return { median: median(s.mag), p95: percentile(s.mag, 0.95), mean: sum / n };
}

/**
 * Optical-flow projection used to measure where a real frame sits in time (reference timing loop):
 * project the frame-to-frame flow of each offset onto the forward flow of the whole period,
 * restricted to the faster half of the pixels (mag > median).
 *
 * @param {Float32Array} pf  interleaved flow from the period's first frame to its +P frame
 * @param {Float32Array[]} ofields  interleaved flows from the first frame to each kept offset
 * @returns {{medianPx:number, est:number[]}}  est aligned with `ofields` (NaN if degenerate)
 */
export function flowProjection(pf, ofields, w, h) {
  const n = w * h;
  const s = getScratch(n);
  const mag = s.mag;
  magnitudes(pf, mag);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += mag[i];
  // median() reorders its input, so measure the median on a copy: the per-pixel mag array has to
  // stay in pixel order for the mask below.
  const threshold = median(Float64Array.from(mag));
  const medianPx = threshold;
  let den = 0;
  const sel = s.mask;
  for (let i = 0; i < n; i++) {
    if (mag[i] > threshold) {
      sel[i] = 1;
      den += pf[i * 2] ** 2 + pf[i * 2 + 1] ** 2;
    } else {
      sel[i] = 0;
    }
  }
  const est = ofields.map((of) => {
    if (!(den > 0)) return NaN;
    let num = 0;
    for (let i = 0; i < n; i++) {
      if (sel[i]) num += of[i * 2] * pf[i * 2] + of[i * 2 + 1] * pf[i * 2 + 1];
    }
    return num / den;
  });
  return { medianPx, meanPx: sum / n, est };
}
