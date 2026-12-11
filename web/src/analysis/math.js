// Small numeric helpers shared by the analysis modules. No DOM, no OpenCV: everything here
// works on plain typed arrays so it runs identically in Node (unit tests) and in a worker.

/** numpy-style percentile of an unsorted array (linear interpolation, like np.percentile). */
export function percentile(values, q) {
  const n = values.length;
  if (n === 0) return NaN;
  if (n === 1) return values[0];
  const h = (n - 1) * q;
  const lo = Math.floor(h);
  const hi = Math.min(lo + 1, n - 1);
  const vLo = selectKth(values, lo);
  if (lo === hi) return vLo;
  const vHi = selectKth(values, hi);
  return vLo + (h - lo) * (vHi - vLo);
}

/** Median of an unsorted array (np.median semantics: mean of the two middle values). */
export function median(values) {
  const n = values.length;
  if (n === 0) return NaN;
  if (n % 2 === 1) return selectKth(values, (n - 1) / 2);
  const a = selectKth(values, n / 2 - 1);
  const b = selectKth(values, n / 2);
  return (a + b) / 2;
}

/** k-th smallest value (0-based) via quickselect; `values` is only permuted, never sorted. */
export function selectKth(values, k) {
  let lo = 0;
  let hi = values.length - 1;
  while (true) {
    if (lo === hi) return values[lo];
    const pivot = values[(lo + hi) >> 1];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (values[i] < pivot) i++;
      while (values[j] > pivot) j--;
      if (i <= j) {
        const t = values[i];
        values[i] = values[j];
        values[j] = t;
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return values[k];
  }
}

/** Mean absolute difference of two equal-length gray buffers (reference `np.abs(a-b).mean()`). */
export function meanAbsDiff(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += Math.abs(a[i] - b[i]);
  return sum / a.length;
}

/** Pearson correlation of two histograms (cv2.compareHist HISTCMP_CORREL). */
export function histCorrelation(a, b) {
  let ma = 0;
  let mb = 0;
  for (let i = 0; i < a.length; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma /= a.length;
  mb /= b.length;
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] - ma;
    const y = b[i] - mb;
    num += x * y;
    da += x * x;
    db += y * y;
  }
  const den = Math.sqrt(da * db);
  return den > 0 ? num / den : 0;
}

/**
 * RGBA (Uint8ClampedArray, 4 bytes/px) -> gray Uint8Array, OpenCV's BGR2GRAY weights.
 * Sums in integer fixed point exactly like OpenCV's 8-bit path (shifted by 15 bits).
 */
export function grayFromRgba(rgba, w, h, out = new Uint8Array(w * h)) {
  const n = w * h;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    // OpenCV: (R*0.299 + G*0.587 + B*0.114) rounded, 14-bit fixed point weights.
    const y = (rgba[p] * 4899 + rgba[p + 1] * 9617 + rgba[p + 2] * 1868 + 8192) >> 14;
    out[i] = y > 255 ? 255 : y;
  }
  return out;
}

/**
 * OpenCV HSV histogram: 16 x 8 x 8 bins over H in 0..180, S,V in 0..256, L2-normalized.
 * Matches `cv2.calcHist([hsv],[0,1,2],None,[16,8,8],[0,180,0,256,0,256])` + `normalize`.
 */
export function hsvHistogram(rgba, w, h) {
  const bins = new Float64Array(16 * 8 * 8);
  const n = w * h;
  for (let i = 0, p = 0; i < n; i++, p += 4) {
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    const d = max - min;
    let hue;
    if (d === 0) hue = 0;
    else if (max === r) hue = ((g - b) * 60) / d;
    else if (max === g) hue = ((b - r) * 60) / d + 120;
    else hue = ((r - g) * 60) / d + 240;
    if (hue < 0) hue += 360;
    if (hue >= 360) hue -= 360;
    const h8 = hue / 2; // OpenCV 8-bit hue range is 0..180
    const sat = max === 0 ? 0 : (255 * d) / max;
    const hb = Math.min(15, Math.floor((h8 * 16) / 180));
    const sb = Math.min(7, Math.floor(sat / 32));
    const vb = Math.min(7, Math.floor(max / 32));
    bins[(hb * 8 + sb) * 8 + vb] += 1;
  }
  let norm = 0;
  for (let i = 0; i < bins.length; i++) norm += bins[i] * bins[i];
  norm = Math.sqrt(norm);
  if (norm > 0) for (let i = 0; i < bins.length; i++) bins[i] /= norm;
  return bins;
}

/** Max over `cols x rows` blocks of the mean of an 0/1 mask, like cv2.resize(mask,(cols,rows),AREA).max(). */
export function blockMax(mask, w, h, cols, rows) {
  const sums = new Float64Array(cols * rows);
  const counts = new Float64Array(cols * rows);
  for (let y = 0; y < h; y++) {
    const by = Math.min(rows - 1, Math.floor((y * rows) / h));
    for (let x = 0; x < w; x++) {
      const bx = Math.min(cols - 1, Math.floor((x * cols) / w));
      sums[by * cols + bx] += mask[y * w + x];
      counts[by * cols + bx] += 1;
    }
  }
  let worst = 0;
  for (let i = 0; i < sums.length; i++) {
    const m = counts[i] > 0 ? sums[i] / counts[i] : 0;
    if (m > worst) worst = m;
  }
  return worst;
}
