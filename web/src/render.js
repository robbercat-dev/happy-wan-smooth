// Streaming render: walk the plan in order, keep only the real frames still needed, run RIFE for
// the in-betweens, and feed the encoder. Never holds more than a couple of full-res frames.
import { iterateSamples, sampleToRgba } from './decode.js';
import { addVideoFrame, cancelMuxer, copyAudioPackets, createMuxer, finishMuxer } from './encode.js';
import { neededFrames } from './analysis/plan.js';
import { compositePatch } from './analysis/local-fix.js';

const maxNeeded = (p) => (p.kind === 'copy' ? p.frame : p.b);
const minNeeded = (p) => (p.kind === 'copy' ? p.frame : p.a);

/**
 * @returns {Promise<{blob:Blob, cancelled:boolean, stats:object}>}
 */
export async function renderClip({
  videoTrack, audioTrack, plan, w, h, outFps, rife, fixSize = null, onProgress, isCancelled = () => false,
}) {
  const frameDur = 1 / outFps;
  const keyEvery = Math.max(1, Math.round(outFps * 2));
  const { output, videoSource, audioSource, audioConfig } = await createMuxer({ audioTrack, w, h, outFps });
  const canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext('2d', { alpha: false, willReadFrequently: true });
  const held = new Map(); // frame index -> ImageData
  const needed = new Set(neededFrames(plan));
  let rifeFrames = 0;
  let copies = 0;
  let patched = 0;
  let j = 0;
  try {
    // Audio first: it is tiny, and the muxer then only has to interleave video afterwards.
    await copyAudioPackets(audioTrack, audioSource, audioConfig, null, isCancelled);

    for await (const { index, sample } of iterateSamples(videoTrack)) {
      if (isCancelled()) {
        sample.close();
        break;
      }
      if (needed.has(index)) held.set(index, sampleToRgba(sample, ctx, w, h));
      sample.close();
      while (j < plan.length && maxNeeded(plan[j]) <= index) {
        const p = plan[j];
        let imageData;
        if (p.kind === 'rife') {
          const a = held.get(p.a);
          const b = held.get(p.b);
          if (!a || !b) throw new Error(`missing decoded frame for plan entry ${j} (${p.a}->${p.b})`);
          let rgba = await rife.interpolate(a.data, b.data, w, h, p.t);
          if (p.mask && fixSize) {
            // local fix: the nearest real frame inside the soft patch, RIFE everywhere else
            rgba = compositePatch(rgba, held.get(p.near).data, p.mask, fixSize.w, fixSize.h, w, h);
            patched++;
          }
          imageData = new ImageData(rgba, w, h);
          rifeFrames++;
        } else {
          imageData = held.get(p.frame);
          if (!imageData) throw new Error(`missing decoded frame ${p.frame} for copy entry ${j}`);
          copies++;
        }
        if (isCancelled()) break;
        ctx.putImageData(imageData, 0, 0);
        await addVideoFrame(videoSource, canvas, j * frameDur, frameDur, j % keyEvery === 0);
        j++;
        if (onProgress) onProgress(j, plan.length, { rifeFrames, copies });
      }
      if (j < plan.length) {
        const keepFrom = minNeeded(plan[j]);
        for (const key of held.keys()) if (key < keepFrom) held.delete(key);
      }
      if (isCancelled()) break;
    }
    if (isCancelled()) {
      await cancelMuxer(output);
      return { blob: null, cancelled: true, stats: { rifeFrames, copies, patched } };
    }
    if (j < plan.length) throw new Error(`render stopped early: ${j}/${plan.length} frames`);
    videoSource.close();
    if (audioSource) audioSource.close();
    const blob = await finishMuxer(output);
    return { blob, cancelled: false, stats: { rifeFrames, copies, patched } };
  } catch (err) {
    await cancelMuxer(output);
    throw err;
  }
}
