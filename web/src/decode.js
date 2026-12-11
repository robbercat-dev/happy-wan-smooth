// Demux + decode through Mediabunny's WebCodecs pipeline.
// Two passes only: one streaming pass for the diagnosis (360 px copies, never full frames),
// then one streaming pass for rendering that keeps a two-frame window alive.
import {
  ALL_FORMATS, BlobSource, EncodedPacketSink, Input, VideoSampleSink,
} from 'mediabunny';
import { analysisSize } from './analysis/analyze.js';
import { grayFromRgba, histCorrelation, hsvHistogram, meanAbsDiff } from './analysis/math.js';

/**
 * Nominal frame rate. `computePacketStats().averagePacketRate` divides by the container duration
 * (which includes the audio tail), so it reports 23.52 for a 24 fps clip. The reference uses the
 * container's r_frame_rate; the equivalent here is 1 / median video packet duration.
 */
async function nominalFps(videoTrack, fallback) {
  const sink = new EncodedPacketSink(videoTrack);
  const durations = [];
  let seen = 0;
  for await (const packet of sink.packets()) {
    if (packet.duration > 0) durations.push(packet.duration);
    if (++seen >= 120) break;
  }
  if (durations.length < 3) return fallback;
  durations.sort((a, b) => a - b);
  const median = durations[durations.length >> 1];
  if (!(median > 0)) return fallback;
  let fps = 1 / median;
  const rounded = Math.round(fps);
  if (Math.abs(fps - rounded) < 0.02) fps = rounded; // 23.9999995 -> 24
  return fps;
}

/** Probe the file: dimensions, fps, duration, audio presence (like ffprobe in the reference). */
export async function openClip(file) {
  const input = new Input({ source: new BlobSource(file), formats: ALL_FORMATS });
  if (!(await input.canRead())) throw new Error('Unsupported file: not an MP4/MOV/WebM this browser can demux');
  const videoTrack = await input.getPrimaryVideoTrack();
  if (!videoTrack) throw new Error('No video track found');
  const audioTrack = await input.getPrimaryAudioTrack();
  const [codedW, codedH, rotation, packetStats, duration] = await Promise.all([
    videoTrack.getCodedWidth(),
    videoTrack.getCodedHeight(),
    videoTrack.getRotation(),
    videoTrack.computePacketStats(),
    input.computeDuration(),
  ]);
  const fps = await nominalFps(videoTrack, packetStats.averagePacketRate);
  const swap = rotation === 90 || rotation === 270;
  const info = {
    name: file.name || 'render.mp4',
    w: swap ? codedH : codedW,
    h: swap ? codedW : codedH,
    fps,
    frames: packetStats.packetCount, // confirmed by counting decoded frames
    duration,
    audio: Boolean(audioTrack),
    codec: await videoTrack.getCodec(),
    size: file.size,
    bitrate: packetStats.averageBitrate,
  };
  return { input, videoTrack, audioTrack, info };
}

/**
 * The analysis pass: every frame is scaled to ANALYSIS_W and reduced to gray + an HSV histogram.
 * Returns the big gray buffer (n * aw * ah bytes), the histograms, and the decoded frame count.
 * Nothing full-resolution is kept.
 */
export async function decodeAnalysisPass({ videoTrack, info, onProgress, isCancelled }) {
  const { aw, ah } = analysisSize(info.w, info.h);
  const canvas = new OffscreenCanvas(aw, ah);
  const ctx = canvas.getContext('2d', { willReadFrequently: true, alpha: false });
  const sink = new VideoSampleSink(videoTrack);
  const frameBytes = aw * ah;
  let gray = new Uint8Array(frameBytes * Math.max(64, info.frames || 0));
  const hists = [];
  let n = 0;
  let displayW = info.w;
  let displayH = info.h;
  for await (const sample of sink.samples()) {
    if (isCancelled()) {
      sample.close();
      break;
    }
    if (n === 0) {
      displayW = sample.displayWidth;
      displayH = sample.displayHeight;
    }
    if ((n + 1) * frameBytes > gray.length) {
      const bigger = new Uint8Array(gray.length * 2);
      bigger.set(gray);
      gray = bigger;
    }
    sample.draw(ctx, 0, 0, aw, ah);
    sample.close();
    const { data } = ctx.getImageData(0, 0, aw, ah);
    grayFromRgba(data, aw, ah, gray.subarray(n * frameBytes, (n + 1) * frameBytes));
    hists.push(hsvHistogram(data, aw, ah));
    n++;
    onProgress?.(n, info.frames || n);
  }
  if (n === 0) throw new Error('No frames could be decoded');
  // Trim the over-allocation and shrink to the real size.
  const used = gray.subarray(0, n * frameBytes);
  return { n, aw, ah, gray: used, hists, displayW, displayH, frameBytes };
}

/** Per-pair mean |diff| and HSV correlation; the reference computes both before any flow. */
export function pairDiffs({ gray, hists, n, aw, ah }) {
  const frameBytes = aw * ah;
  const diff = new Float64Array(n - 1);
  const corr = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    diff[i] = meanAbsDiff(
      gray.subarray(i * frameBytes, (i + 1) * frameBytes),
      gray.subarray((i + 1) * frameBytes, (i + 2) * frameBytes),
    );
    corr[i] = histCorrelation(hists[i], hists[i + 1]);
  }
  return { diff, corr };
}

/**
 * Random-order frame reader for rendering: yields decoded samples in presentation order together
 * with their index. The caller keeps at most the frames it still needs.
 */
export async function* iterateSamples(videoTrack) {
  const sink = new VideoSampleSink(videoTrack);
  let i = 0;
  for await (const sample of sink.samples()) {
    yield { index: i++, sample };
  }
}

/** Draw a decoded sample into a full-size canvas and return its RGBA pixels. */
export function sampleToRgba(sample, ctx, w, h) {
  sample.draw(ctx, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}
