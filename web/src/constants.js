// All analysis constants, copied 1:1 from python/wan_smooth.py (same names, same values).
// Anything the browser needs that the reference does not have lives in its own block below.

/** Analysis width in px: every frame is scaled to this width for the whole diagnosis. */
export const ANALYSIS_W = 360;
/**
 * Memory budget for the analysis pass, which keeps every frame as 360-px gray (aw * ah bytes each).
 * Above it a phone or small laptop tab can run out of memory, so longer clips are refused with a hint
 * (cut the clip, or use the Python version). 600 MB is about 1:50 of 9:16 720p video at 24 fps.
 */
export const MAX_ANALYSIS_BYTES = 600 * 1024 * 1024;

/** Mean |diff| (0..255 gray) below which two frames count as identical.
 *  Repeats measure <0.6 from encoder noise, real new frames >2.9. */
export const DUP_THR = 1.5;

/** Fraction of flow-inconsistent pixels above which a pair is unbridgeable. */
export const FB_BAD_MAX = 0.6;

/** Median motion per step (fraction of frame width) above which a pair is unbridgeable. */
export const MAG_MAX = 0.22;

/** HSV histogram correlation below which a pair is a hard cut. */
export const HIST_MIN = 0.7;

/** Fast local motion = the worst block (1/32 of the frame) has more than this fraction
 *  inconsistent ...
 *
 *  Re-tuned for Farneback (the reference's 0.40 was calibrated on DIS). Measured on
 *  test clip A against the Python tool's --analyze-only printout:
 *  at 0.40 the browser found 92 breaks vs the reference's 42, almost all of them "fast local
 *  motion" with block 43-70% / p95 5-8% (Farneback's forward/backward field is noisier there).
 *  Sweeping block x p95 on the real per-pair stats, 0.73 keeps every answer-key break in the big
 *  2.9-4.9 s and 17.9-18.0 s stretches plus all three cuts, and lands at 45 breaks total
 *  (12 false positives, 9 missed small local-motion pairs). Lowering it to 0.72 also works but
 *  gives 46 breaks; below 0.72 the count climbs quickly. */
export const LOCAL_BAD_MAX = 0.73;

/** ... AND the 95th-percentile motion per step exceeds this fraction of the width.
 *  Re-tuned with LOCAL_BAD_MAX: 0.05 loses answer-key break 88 (a required big one), 0.045 keeps
 *  all of them with the same break count. See the LOCAL_BAD_MAX comment for the measurement. */
export const LOCAL_P95_MAX = 0.045;

/** Timestep this close to 0/1 -> copy the real frame instead of running RIFE. */
export const COPY_EPS = 0.04;

/** A period counts as broken cadence if its weakest step carries less than half an even share. */
export const CADENCE_MIN = 0.5;

/** Frames whose step carries <10% of the period's motion are repeats (merged). */
export const MERGE_SHARE = 0.1;

// ---------------------------------------------------------------- browser-only settings

/** Optical flow: OpenCV DIS is not in opencv.js, so Farneback with "medium"-grade settings.
 *  Re-checked against the DIS answer key (Python tool). */
export const FARTH = Object.freeze({
  pyrScale: 0.5,
  levels: 4,
  winsize: 23,
  iterations: 5,
  polyN: 7,
  polySigma: 1.5,
  flags: 0,
});

/** H.264 encode targets (bits/s). 10 Mbps at 720x1280, 16 Mbps at 1080x1920; scale by pixels. */
export const ENCODE_BITRATE_720P = 10_000_000;
export const ENCODE_BITRATE_1080P = 16_000_000;

/**
 * Local fix (port of python/wan_smooth.py fix_mask/apply_local_fix): inside an in-between that RIFE
 * would smear because one subject moves fast, show the nearest real frame in a soft patch around
 * that subject and keep RIFE everywhere else.
 *
 * The reference thresholds are (rel_min, rel_fast, blob_min) fractions of the analysis width/frame.
 * Its flow is DIS; ours is Farneback, whose forward field underestimates fast motion (~2x), so the
 * strong preset was calibrated against DIS on a test clip where two kittens jump off a bench (15.5-19 s):
 * with DIS + the reference numbers the masks fire on 57 in-betweens (worst area 8.5 %); with
 * Farneback + (0.010, 0.040, 0.004) they fire on 45 (42 of them inside 15-19 s), worst area 7.0 %,
 * nothing before 15 s, and the masked pixels are 1.4x brighter than the frame (the white kittens).
 * Lowering rel_min without the blob filter starts patching the talking part, so the small-blob
 * filter is part of the calibration. The light preset needs no change (12 patches, same as DIS).
 */
export const FIX_PRESETS = Object.freeze({
  strong: Object.freeze({ relMin: 0.01, relFast: 0.04, blobMin: 0.004 }),
  light: Object.freeze({ relMin: 0.04, relFast: 0.08, blobMin: 0.005 }),
});

/** Patch only when unreliable pixels cover more than this fraction of the frame. */
export const FIX_AREA_MIN = 0.002;
/** Above this the whole in-between is replaced by the nearest real frame (no RIFE at all). */
export const FIX_AREA_MAX = 0.35;
/** The patch grows by this kernel size (px at ANALYSIS_W) around the unreliable pixels. */
export const FIX_GROW = 15;
/** Gaussian feather sigma in px at ANALYSIS_W (OpenCV picks ksize 49 for float32). */
export const FIX_SOFT = 6.0;

/** Overall progress stage weights: analysis 20 %, RIFE render 70 %, encode+mux+check 10 %. */
export const STAGE_WEIGHTS = Object.freeze({ analysis: 0.2, render: 0.7, finish: 0.1 });

/** Pinned dependency URLs (exact versions, so a CDN update can never change the result). */
export const MEDIABUNNY_URL = 'https://cdn.jsdelivr.net/npm/mediabunny@1.66.7/dist/bundles/mediabunny.min.mjs';
// onnxruntime-web is pinned to 1.22.0 on purpose (2026-12-11). 1.31.1's WebGPU EP gives wrong RIFE
// output: on a real 720x1280 pair (clip3-park frames 201/203, t=0.5) every in-between frame came out
// shifted ~0.5 px diagonally vs the CPU result (mean |diff| 2.96/255, max 128), which shows as a
// shaking picture after smoothing. 1.22.0 WebGPU matches the CPU/wasm result (max diff 1/255) at the
// same speed (~320 ms/frame). Re-check WebGPU against wasm on a real pair before bumping this.
export const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.bundle.min.mjs';
export const ORT_WASM_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
export const OPENCV_URL = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js';
// RIFE 4.9 (MIT, hzwer/Practical-RIFE) as ONNX, loaded from Hugging Face at a pinned revision so the file
// can never change under us (sha256 76e4cef9ab42fa7dd4e8f6e4aba47462051e3faa969e4bca6479784fbab0ac6f, 21.5 MB).
// Hugging Face sends CORS headers, so this works on a cross-origin-isolated page. To self-host, download it
// to web/models/rife49.onnx and set this to 'models/rife49.onnx'.
export const RIFE_MODEL_URL = 'https://huggingface.co/yuvraj108c/rife-onnx/resolve/64de7265b6a06637c2f2c6a92ecd1972326499fe/rife49_ensemble_True_scale_1_sim.onnx';
