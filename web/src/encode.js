// Output: MP4 muxing through Mediabunny. Video is H.264 (WebCodecs VideoEncoder inside
// VideoSampleSource); audio packets are copied from the source bit-for-bit (no decode/encode),
// which is what keeps lip sync exactly as the reference's `-c:a copy` does.
import {
  BufferTarget, EncodedAudioPacketSource, EncodedPacketSink, Mp4OutputFormat, Output,
  VideoSample, VideoSampleSource,
} from 'mediabunny';
import { ENCODE_BITRATE_1080P, ENCODE_BITRATE_720P } from './constants.js';

const PX_720 = 720 * 1280;
const PX_1080 = 1080 * 1920;

/** Bitrate scaled by pixel count between the spec's 720x1280 (10 Mbps) and 1080x1920 (16 Mbps). */
export function bitrateFor(w, h) {
  const px = w * h;
  const t = Math.max(0, Math.min(1, (px - PX_720) / (PX_1080 - PX_720)));
  const bps = ENCODE_BITRATE_720P + (ENCODE_BITRATE_1080P - ENCODE_BITRATE_720P) * t;
  return Math.round(Math.max(4_000_000, Math.min(ENCODE_BITRATE_1080P * 1.25, bps)));
}

/**
 * Start an MP4 output with one H.264 video track and, if the input has audio, one packet-copy
 * audio track.
 * @returns {Promise<{output:Output, videoSource:VideoSampleSource, audioSource:EncodedAudioPacketSource|null,
 *                    audioConfig:AudioDecoderConfig|null}>}
 */
export async function createMuxer({ audioTrack, w, h, outFps }) {
  const output = new Output({ format: new Mp4OutputFormat(), target: new BufferTarget() });
  const videoSource = new VideoSampleSource({
    codec: 'avc',
    bitrate: bitrateFor(w, h),
    keyFrameInterval: 2,
    latencyMode: 'quality',
  });
  output.addVideoTrack(videoSource, { frameRate: outFps });

  let audioSource = null;
  let audioConfig = null;
  if (audioTrack) {
    const codec = await audioTrack.getCodec();
    audioConfig = await audioTrack.getDecoderConfig();
    audioSource = new EncodedAudioPacketSource(codec || 'aac');
    output.addAudioTrack(audioSource);
  }
  await output.start();
  return { output, videoSource, audioSource, audioConfig };
}

/** Encode one rendered frame (a canvas holding exactly the output picture). */
export async function addVideoFrame(videoSource, canvas, timestampSec, durationSec, keyFrame) {
  const frame = new VideoFrame(canvas, {
    timestamp: Math.round(timestampSec * 1e6),
    duration: Math.round(durationSec * 1e6),
  });
  const sample = new VideoSample(frame);
  try {
    await videoSource.add(sample, { keyFrame });
  } finally {
    sample.close();
  }
}

/** Copy every audio packet of the source into the output, unchanged. */
export async function copyAudioPackets(audioTrack, audioSource, audioConfig, onProgress, isCancelled) {
  if (!audioSource || !audioTrack) return 0;
  const sink = new EncodedPacketSink(audioTrack);
  let n = 0;
  let first = true;
  for await (const packet of sink.packets()) {
    if (isCancelled && isCancelled()) break;
    const meta = first && audioConfig ? { decoderConfig: audioConfig } : undefined;
    await audioSource.add(packet, meta);
    first = false;
    n++;
    onProgress?.(n);
  }
  return n;
}

/** Finalize and hand back a Blob. */
export async function finishMuxer(output) {
  await output.finalize();
  if (!output.target.buffer) throw new Error('muxer produced no data');
  return new Blob([output.target.buffer], { type: 'video/mp4' });
}

export async function cancelMuxer(output) {
  try {
    if (output.state === 'started') await output.cancel();
  } catch {
    /* already finalized or cancelled */
  }
}
