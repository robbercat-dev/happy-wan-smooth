// Page controller. Step 1 holds a queue of videos (thumbnail, name, status, remove); every video is
// analysed by itself as soon as it is added, one at a time. Steps 2-6 show the video selected in the
// queue: its analysis, the smoothing run, before/after and its download. "Smooth all" runs the
// queue in order; "Download all" bundles every result into one ZIP. Nothing leaves the device.
import { formatCheck, formatDiagnosis, fmtG } from './analysis/report.js';
import { makePlan } from './analysis/plan.js';
import { ProgressTracker, formatDuration } from './progress.js';
import { analyzeFile, disposeWorkers, getRife, localFixCounts, smoothClip } from './pipeline.js';
import { openClip } from './decode.js';
import { makeZip } from './zip.js';
import { isPhone } from './flow.js';

const $ = (id) => document.getElementById(id);
const els = {
  file: $('file'),
  drop: $('drop'),
  queueWrap: $('queue-wrap'),
  queue: $('queue'),
  queueCount: $('queue-count'),
  clear: $('clear'),
  skipped: $('skipped'),
  filecard: $('filecard'),
  fName: $('f-name'),
  fSize: $('f-size'),
  fSizePx: $('f-size-px'),
  fFps: $('f-fps'),
  fLen: $('f-len'),
  fAudio: $('f-audio'),
  analyzeSummary: $('analyze-summary'),
  analyzeDetail: $('analyze-detail'),
  diagnosis: $('diagnosis'),
  fixNote: $('fix-note'),
  smooth: $('smooth'),
  smoothAll: $('smooth-all'),
  cancel: $('cancel'),
  speed: $('speed-note'),
  pct: $('pct'),
  bar: $('bar'),
  barFill: $('bar-fill'),
  stageName: $('stage-name'),
  stageDetail: $('stage-detail'),
  stageFill: $('stage-fill'),
  frames: $('frames'),
  elapsed: $('elapsed'),
  eta: $('eta'),
  before: $('before'),
  after: $('after'),
  play: $('play'),
  seek: $('seek'),
  check: $('check'),
  checkRaw: $('check-raw'),
  download: $('download'),
  downloadMeta: $('download-meta'),
  downloadAll: $('download-all'),
  again: $('again'),
  error: $('error'),
};

const steps = Object.fromEntries(
  ['choose', 'analyze', 'smooth', 'progress', 'compare', 'download'].map((k) => [k, $(`step-${k}`)]),
);

/**
 * One queued video.
 * status: new (waiting for analysis) · analyzing · ready (stutter found) · clean (no stutter) ·
 *         queued (waiting to be smoothed) · smoothing · done · failed
 */
const items = [];
let nextId = 1;
let selectedId = null;
let follow = true; // the selection follows the running video until the user picks one
let job = null; // {item, kind: 'analyze'|'smooth', cancelled}
let batch = null; // {ids: [...]} for "Video 2 of 3"
let canSmooth = true;
let hasGpu = null; // null until detectSpeed() has asked the browser
let progressView = null;

const selected = () => items.find((i) => i.id === selectedId) || null;
const fixPreset = () => document.querySelector('input[name="fix"]:checked')?.value || 'strong';
const engine = () => document.querySelector('input[name="engine"]:checked')?.value || 'gpu';

// ---------------------------------------------------------------- step states
function setStep(name, stateName, label = '') {
  const el = steps[name];
  if (!el) return;
  el.dataset.state = stateName;
  const badge = el.querySelector('[data-role="state"]');
  if (badge) badge.textContent = label;
}

function resetProgress() {
  els.pct.textContent = '0%';
  els.barFill.style.width = '0%';
  els.bar.setAttribute('aria-valuenow', '0');
  els.stageFill.style.width = '0%';
  els.stageName.textContent = 'waiting';
  els.stageDetail.textContent = '';
  els.frames.textContent = 'frames –';
  els.elapsed.textContent = 'elapsed 0:00';
  els.eta.textContent = 'time left --:--';
}

// Phones run out of memory during smoothing (the tab reloads): say so up front.
if (isPhone()) $('phone-note').hidden = false;

// ---------------------------------------------------------------- speed note (plain words)
/** kind: the backend actually used ('webgpu' | 'wasm'), or null to describe the current choice. */
function setSpeedNote(kind = null) {
  if (!canSmooth) {
    els.speed.textContent =
      'This browser cannot encode H.264 video, so smoothing will not work here. Try Chrome or Edge on a computer.';
    return;
  }
  const used = kind || (engine() === 'cpu' || hasGpu === false ? 'wasm' : hasGpu ? 'webgpu' : null);
  if (used === 'webgpu') {
    els.speed.textContent = 'Speed: fast. Your graphics chip (WebGPU) makes the AI in-betweens.';
  } else if (used === 'wasm' && engine() === 'cpu') {
    els.speed.textContent = 'Speed: slow. The CPU makes the AI in-betweens, as you chose. Expect it to take several times longer.';
  } else if (used === 'wasm') {
    els.speed.textContent =
      'Speed: slow. There is no WebGPU in this browser, so the CPU makes the AI in-betweens. ' +
      'Chrome or Edge on a computer is fastest.';
  } else {
    els.speed.textContent = 'Speed: checking your browser…';
  }
}

async function detectSpeed() {
  try {
    const support = await VideoEncoder.isConfigSupported({
      codec: 'avc1.640028', width: 720, height: 1280, bitrate: 10_000_000, framerate: 24,
    });
    if (!support.supported) throw new Error('no H.264 encoder');
  } catch {
    canSmooth = false;
    setSpeedNote();
    updateControls();
    return;
  }
  let adapter = null;
  try {
    adapter = navigator.gpu ? await navigator.gpu.requestAdapter() : null;
  } catch {
    adapter = null;
  }
  hasGpu = Boolean(adapter);
  if (!hasGpu) {
    // no usable graphics chip: the CPU is the only choice
    const gpu = document.querySelector('input[name="engine"][value="gpu"]');
    gpu.disabled = true;
    gpu.nextElementSibling.title = 'This browser has no WebGPU';
    document.querySelector('input[name="engine"][value="cpu"]').checked = true;
  }
  setSpeedNote();
}
for (const r of document.querySelectorAll('input[name="engine"]')) r.addEventListener('change', () => setSpeedNote());
detectSpeed();

// ---------------------------------------------------------------- adding files
const VIDEO_EXT = /\.(mp4|m4v|mov|qt|webm|mkv)$/i;
const isVideo = (f) => (f.type && f.type.startsWith('video/')) || VIDEO_EXT.test(f.name);

function addFiles(list) {
  const files = [...list];
  const videos = files.filter(isVideo);
  const skipped = files.length - videos.length;
  els.skipped.classList.toggle('hidden', !skipped);
  els.skipped.textContent = skipped ? `Skipped ${skipped} file${skipped === 1 ? '' : 's'} that ${skipped === 1 ? 'is not a video' : 'are not videos'}.` : '';
  if (!videos.length) return;
  const added = videos.map((file) => {
    const item = {
      id: nextId++, file, status: 'new', pct: 0, info: null, analysis: null, fixCounts: null,
      result: null, thumb: null, beforeUrl: URL.createObjectURL(file), afterUrl: null, error: null,
    };
    items.push(item);
    makeThumb(item);
    return item;
  });
  if (!selected()) selectedId = added[0].id;
  renderQueue();
  renderSelected();
  pump();
}

// The input sits outside the label (a nested input re-opens the picker when the label's click
// bubbles back), and label[for] works everywhere, including iOS Safari.
els.file.addEventListener('change', () => {
  const files = els.file.files ? [...els.file.files] : [];
  els.file.value = ''; // allow picking the same files again
  addFiles(files);
});
for (const ev of ['dragenter', 'dragover']) {
  els.drop.addEventListener(ev, (e) => {
    e.preventDefault();
    els.drop.classList.add('drag');
  });
}
for (const ev of ['dragleave', 'drop']) {
  els.drop.addEventListener(ev, (e) => {
    e.preventDefault();
    els.drop.classList.remove('drag');
  });
}
els.drop.addEventListener('drop', (e) => {
  e.preventDefault();
  e.stopPropagation(); // no navigation, and no label activation from the drop
  addFiles(e.dataTransfer?.files || []);
});

/** First-frame thumbnail through a throwaway <video> (blob URLs are same-origin). */
function makeThumb(item) {
  const v = document.createElement('video');
  v.muted = true;
  v.playsInline = true;
  v.preload = 'auto';
  const stop = () => {
    v.removeAttribute('src');
    v.load();
  };
  v.addEventListener('loadedmetadata', () => {
    v.currentTime = Math.min(0.4, (v.duration || 1) / 4);
  }, { once: true });
  v.addEventListener('seeked', () => {
    try {
      const s = 128 / Math.max(v.videoWidth, v.videoHeight);
      const c = document.createElement('canvas');
      c.width = Math.max(1, Math.round(v.videoWidth * s));
      c.height = Math.max(1, Math.round(v.videoHeight * s));
      c.getContext('2d').drawImage(v, 0, 0, c.width, c.height);
      c.toBlob((b) => {
        if (!b || !items.includes(item)) return;
        item.thumb = URL.createObjectURL(b);
        const img = els.queue.querySelector(`[data-id="${item.id}"] .qthumb`);
        if (img) img.src = item.thumb;
      }, 'image/jpeg', 0.82);
    } catch {
      /* keep the placeholder */
    }
    stop();
  }, { once: true });
  v.addEventListener('error', stop, { once: true });
  v.src = item.beforeUrl;
}

// ---------------------------------------------------------------- queue rendering
const TRANSPARENT = 'data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw==';

function statusOf(item) {
  switch (item.status) {
    case 'new': return ['waiting', ''];
    case 'analyzing': return [`analyzing ${item.pct}%`, 'busy'];
    case 'ready': return ['stutter found', 'ready'];
    case 'clean': return ['already smooth', ''];
    case 'queued': return ['in line', 'busy'];
    case 'smoothing': return [`smoothing ${item.pct}%`, 'busy'];
    case 'done': return ['✓ smoothed', 'done'];
    case 'failed': return ['failed', 'failed'];
    default: return [item.status, ''];
  }
}

function metaOf(item) {
  const mb = `${(item.file.size / 1048576).toFixed(1)} MB`;
  const i = item.info;
  return i ? `${mb} · ${i.w}×${i.h} · ${i.duration.toFixed(1)} s` : mb;
}

function renderQueue() {
  els.queueWrap.classList.toggle('hidden', !items.length);
  els.queueCount.textContent = `${items.length} video${items.length === 1 ? '' : 's'}`;
  els.queue.replaceChildren(...items.map((item) => {
    const li = document.createElement('li');
    li.className = 'qi';
    li.dataset.id = String(item.id);
    li.tabIndex = 0;
    li.setAttribute('aria-current', String(item.id === selectedId));
    li.innerHTML =
      '<img class="qthumb" alt=""><div class="qmain"><div class="qname"></div><div class="qmeta"></div></div>' +
      '<span class="qstatus"></span><button class="qx" type="button">✕</button><div class="qbar"></div>';
    li.querySelector('.qthumb').src = item.thumb || TRANSPARENT;
    li.querySelector('.qname').textContent = item.file.name;
    li.querySelector('.qname').title = item.file.name;
    li.querySelector('.qx').setAttribute('aria-label', `Remove ${item.file.name}`);
    li.querySelector('.qx').title = 'Remove from the list';
    fillItemStatus(li, item);
    return li;
  }));
  const n = items.length;
  setStep('choose', n ? 'done' : 'active', n ? `${n} video${n === 1 ? '' : 's'}` : '');
  updateControls();
}

function fillItemStatus(li, item) {
  const [text, kind] = statusOf(item);
  const chip = li.querySelector('.qstatus');
  chip.textContent = text;
  chip.dataset.k = kind;
  li.querySelector('.qmeta').textContent = item.status !== 'failed' ? metaOf(item)
    : item.error?.code === 'too-long' ? 'too long for the browser version' : 'could not read this video';
  const busy = item.status === 'analyzing' || item.status === 'smoothing';
  li.querySelector('.qbar').style.width = busy ? `${item.pct}%` : '0%';
}

function renderItem(item) {
  const li = els.queue.querySelector(`[data-id="${item.id}"]`);
  if (li) fillItemStatus(li, item);
}

els.queue.addEventListener('click', (e) => {
  const li = e.target.closest('.qi');
  if (!li) return;
  const id = Number(li.dataset.id);
  if (e.target.closest('.qx')) {
    removeItem(id);
    return;
  }
  select(id, true);
});
els.queue.addEventListener('keydown', (e) => {
  const li = e.target.closest('.qi');
  if (!li || e.target.closest('.qx')) return;
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    select(Number(li.dataset.id), true);
  } else if (e.key === 'Delete' || e.key === 'Backspace') {
    e.preventDefault();
    removeItem(Number(li.dataset.id));
  }
});

function select(id, byUser = false) {
  if (byUser) follow = false;
  if (id === selectedId) return;
  selectedId = id;
  for (const li of els.queue.children) li.setAttribute('aria-current', String(Number(li.dataset.id) === id));
  renderSelected();
}

function removeItem(id) {
  const k = items.findIndex((i) => i.id === id);
  if (k < 0) return;
  const item = items[k];
  if (job?.item === item) stopJob();
  items.splice(k, 1);
  if (batch) batch.ids = batch.ids.filter((x) => x !== id);
  if (selectedId === id) selectedId = (items[k] || items[k - 1] || null)?.id ?? null;
  renderQueue();
  renderSelected(); // switches the players away before the URLs go
  for (const url of [item.beforeUrl, item.afterUrl, item.thumb]) if (url) URL.revokeObjectURL(url);
}

/** Cancel the running job now: stopping the workers makes whatever it awaits (even the model download) fail at once. */
function stopJob() {
  if (!job || job.cancelled) return;
  job.cancelled = true;
  disposeWorkers(); // recreated on next use
}

function clearAll() {
  stopJob();
  batch = null;
  for (const item of items.splice(0)) {
    for (const url of [item.beforeUrl, item.afterUrl, item.thumb]) if (url) URL.revokeObjectURL(url);
  }
  selectedId = null;
  follow = true;
  els.skipped.classList.add('hidden');
  els.error.classList.add('hidden');
  renderQueue();
  renderSelected();
  steps.choose.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}
els.clear.addEventListener('click', clearAll);
els.again.addEventListener('click', clearAll);

// ---------------------------------------------------------------- the job runner (one at a time)
function pump() {
  if (job) return;
  const next = items.find((i) => i.status === 'new') || items.find((i) => i.status === 'queued');
  if (!next) {
    batch = null;
    renderSelected(); // idle: step 4 shows the selected video's finished run (or waits)
    return;
  }
  const run = next.status === 'new' ? runAnalysis(next) : runSmooth(next);
  run.finally(() => {
    job = null;
    updateControls();
    pump();
  });
}

async function runAnalysis(item) {
  const my = { item, kind: 'analyze', cancelled: false };
  job = my;
  item.status = 'analyzing';
  item.pct = 0;
  renderItem(item);
  if (item === selected()) renderSelected();
  try {
    // Probe once (metadata for the card), then hand the open clip to the analysis pass.
    const clip = await openClip(item.file);
    if (my.cancelled) return;
    item.info = clip.info;
    renderItem(item);
    if (item === selected()) fillFileCard(item);
    const analysis = await analyzeFile(item.file, {
      clip,
      isCancelled: () => my.cancelled,
      progress: {
        setStage() {},
        update(f) {
          const pct = Math.min(99, Math.round(f * 100));
          if (pct === item.pct) return;
          item.pct = pct;
          renderItem(item);
          if (item === selected()) els.analyzeDetail.textContent = `Analyzing… ${pct}%`;
        },
      },
    });
    if (my.cancelled || !analysis) return;
    item.analysis = analysis;
    item.info = analysis.info;
    item.fixCounts = localFixCounts(analysis);
    item.status = analysis.A.pattern ? 'ready' : 'clean';
  } catch (err) {
    if (my.cancelled) return;
    console.error(err);
    item.status = 'failed';
    item.error = err;
  } finally {
    if (items.includes(item)) {
      renderItem(item);
      if (item === selected()) renderSelected();
    }
  }
}

async function runSmooth(item) {
  const my = { item, kind: 'smooth', cancelled: false };
  job = my;
  const prev = item.result ? 'done' : item.analysis.A.pattern ? 'ready' : 'clean';
  item.status = 'smoothing';
  item.pct = 0;
  if (follow && selectedId !== item.id) select(item.id);
  renderItem(item);
  els.error.classList.add('hidden');
  setStep('progress', 'active', 'running');
  resetProgress();
  updateControls();
  if (item === selected()) renderSelected();
  let ok = false;
  try {
    // Init RIFE first: its backend decides how 100 % is split between rendering and the output
    // check (a GPU render is short, the check is not).
    const eng = engine(); // read once: switching mid-run applies to the next video
    const rifeInfo = await getRife(eng).init();
    if (my.cancelled) return;
    setSpeedNote(rifeInfo.backend);
    const weights = rifeInfo.backend === 'webgpu'
      ? { analysis: 0, render: 0.62, finish: 0.38 }
      : { analysis: 0, render: 0.85, finish: 0.15 };
    const label = batch && batch.ids.length > 1 && batch.ids.includes(item.id)
      ? `Video ${batch.ids.indexOf(item.id) + 1} of ${batch.ids.length} · `
      : '';
    progressView = makeProgressView(weights, 'render', label, (pct) => {
      if (pct === item.pct) return;
      item.pct = pct;
      renderItem(item);
    });
    const preset = fixPreset();
    const res = await smoothClip(item.analysis, {
      progress: progressView,
      fixPreset: preset,
      engine: eng,
      isCancelled: () => my.cancelled,
    });
    if (my.cancelled || !res || res.cancelled) return;
    item.took = progressView.finish().elapsedMs;
    if (item.afterUrl) URL.revokeObjectURL(item.afterUrl);
    item.result = res;
    item.afterUrl = URL.createObjectURL(res.blob);
    item.status = 'done';
    ok = true;
  } catch (err) {
    if (my.cancelled) return;
    showError(err);
  } finally {
    progressView = null;
    if (!ok && item.status !== 'done') item.status = prev; // cancelled or failed: back to where it was
    if (items.includes(item)) {
      renderItem(item);
      if (item === selected()) {
        renderSelected();
        if (ok && !items.some((i) => i.status === 'queued')) {
          steps.compare.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      }
    }
    if (!ok && !items.some((i) => i.status === 'queued')) {
      setStep('progress', 'waiting');
      els.stageDetail.textContent = '';
    }
  }
}

// ---------------------------------------------------------------- step 3 · buttons
const smoothable = (i) => i.analysis && ['ready', 'clean', 'done'].includes(i.status);

function updateControls() {
  const item = selected();
  const running = job?.kind === 'smooth';
  els.smooth.disabled = !canSmooth || !item || !smoothable(item);
  els.smooth.textContent = item?.status === 'done' ? 'Smooth again' : running ? 'Smooth next' : 'Smooth video';
  const pending = items.filter((i) => i.status === 'ready');
  els.smoothAll.hidden = pending.length < 2;
  els.smoothAll.disabled = !canSmooth;
  els.smoothAll.textContent = `Smooth all ${pending.length}`;
  els.cancel.hidden = !running && !items.some((i) => i.status === 'queued');
  const done = items.filter((i) => i.status === 'done');
  els.downloadAll.hidden = done.length < 2;
  els.downloadAll.textContent = `Download all ${done.length} as ZIP`;
}

els.smooth.addEventListener('click', () => {
  const item = selected();
  if (!item || !smoothable(item) || !canSmooth) return;
  follow = true;
  item.status = 'queued';
  if (batch) batch.ids.push(item.id);
  renderItem(item);
  renderSelected();
  pump();
});

els.smoothAll.addEventListener('click', () => {
  const todo = items.filter((i) => i.status === 'ready');
  if (!todo.length || !canSmooth) return;
  follow = true;
  batch = { ids: todo.map((i) => i.id) };
  for (const i of todo) {
    i.status = 'queued';
    renderItem(i);
  }
  renderSelected();
  pump();
});

els.cancel.addEventListener('click', () => {
  for (const i of items) {
    if (i.status === 'queued') {
      i.status = i.result ? 'done' : i.analysis?.A.pattern ? 'ready' : 'clean';
      renderItem(i);
    }
  }
  batch = null;
  if (job?.kind === 'smooth') {
    els.stageDetail.textContent = 'Cancelling…';
    stopJob();
  }
  updateControls();
});

for (const r of document.querySelectorAll('input[name="fix"]')) r.addEventListener('change', () => renderFixNote(selected()));

function renderFixNote(item) {
  const c = item?.fixCounts;
  const preset = fixPreset();
  if (!c) {
    els.fixNote.textContent =
      'Where one subject moves too fast for the AI (a cat jumping off a bench), the real frame is shown there ' +
      'instead of a see-through double image. Strong catches the most; None uses AI frames everywhere.';
    return;
  }
  if (!c.strong.patched && !c.strong.held) {
    els.fixNote.textContent = 'No fast-moving subjects found in this video, so this setting makes no difference here.';
    return;
  }
  const say = (r) => `${r.patched} AI frame${r.patched === 1 ? '' : 's'} get${r.patched === 1 ? 's' : ''} a real-frame patch` +
    (r.held ? `, ${r.held} keep${r.held === 1 ? 's' : ''} the real frame` : '');
  if (preset === 'off') {
    els.fixNote.textContent = 'None: AI frames everywhere, for the smoothest motion, but fast subjects may look see-through. ' +
      `(Strong would patch ${c.strong.patched} AI frames here, Light ${c.light.patched}.)`;
  } else {
    const other = preset === 'strong' ? `Light: ${c.light.patched}` : `Strong: ${c.strong.patched}`;
    els.fixNote.textContent = `In this video: ${say(c[preset])} where something moves fast. (${other}.)`;
  }
}

// ---------------------------------------------------------------- steps 2-6 for the selected video
function fillFileCard(item) {
  const i = item.info;
  els.filecard.classList.remove('hidden');
  els.fName.textContent = item.file.name;
  els.fSize.textContent = `${(item.file.size / 1048576).toFixed(1)} MB`;
  els.fSizePx.textContent = i ? `${i.w} × ${i.h}` : '…';
  els.fFps.textContent = i ? `${fmtG(i.fps)} fps` : '…';
  els.fLen.textContent = i ? `${i.frames} frames · ${i.duration.toFixed(2)} s` : '…';
  els.fAudio.textContent = i ? (i.audio ? 'yes (kept as it is)' : 'no') : '…';
}

function setVideoSrc(video, url) {
  if (url) {
    if (video.src !== url) {
      video.src = url;
      video.load();
    }
  } else if (video.hasAttribute('src')) {
    video.removeAttribute('src');
    video.load();
  }
}

function renderSelected() {
  const item = selected();
  updateControls();
  renderFixNote(item);
  if (!item) {
    els.filecard.classList.add('hidden');
    for (const s of ['analyze', 'smooth', 'compare', 'download']) setStep(s, 'waiting');
    if (!job) setStep('progress', 'waiting');
    setVideoSrc(els.before, null);
    setVideoSrc(els.after, null);
    resetProgress();
    return;
  }
  fillFileCard(item);

  // step 2
  els.diagnosis.textContent = '';
  if (item.status === 'new') {
    setStep('analyze', 'active', 'in line');
    els.analyzeSummary.textContent = 'Waiting for its turn…';
    els.analyzeDetail.textContent = 'Videos are analysed one at a time.';
  } else if (item.status === 'analyzing') {
    setStep('analyze', 'active', 'analyzing');
    els.analyzeSummary.textContent = 'Analyzing…';
    els.analyzeDetail.textContent = `Analyzing… ${item.pct}%`;
  } else if (item.status === 'failed') {
    setStep('analyze', 'active', 'failed');
    els.analyzeSummary.textContent = item.error?.code === 'too-long' ? 'This video is too long.' : 'This video could not be read.';
    els.analyzeDetail.textContent = String(item.error?.message || item.error || '');
  } else if (item.analysis) {
    setStep('analyze', 'done', 'done');
    showAnalysis(item.analysis);
  }

  // step 3
  if (!item.analysis) setStep('smooth', 'waiting');
  else if (item.status === 'done') setStep('smooth', 'done', 'done');
  else if (item.status === 'queued') setStep('smooth', 'active', 'in line');
  else if (item.status === 'smoothing') setStep('smooth', 'active', 'running');
  else setStep('smooth', 'active', canSmooth ? 'ready' : 'unavailable');

  // step 4 belongs to the running job; when idle it shows the selected video's last run
  if (!job || job.kind !== 'smooth') {
    if (item.status === 'done') {
      setStep('progress', 'done', 'done');
      showFinishedProgress(item);
    } else {
      setStep('progress', 'waiting');
    }
  }

  // steps 5/6
  setVideoSrc(els.before, item.beforeUrl);
  if (item.result) {
    setVideoSrc(els.after, item.afterUrl);
    setStep('compare', 'done', 'ready');
    setStep('download', 'done', 'ready');
    showResult(item);
  } else {
    setVideoSrc(els.after, null);
    els.play.textContent = '▶ Play';
    setStep('compare', 'waiting');
    setStep('download', 'waiting');
  }
}

function showAnalysis({ A, info }) {
  const plan = A.pattern ? makePlan(A, A.n, info.fps, info.fps) : null;
  els.diagnosis.textContent = formatDiagnosis({
    name: info.name,
    info: { ...info, frames: A.n },
    analysis: A,
    plan: plan ? { ...plan, outFps: info.fps } : null,
  }).join('\n');
  const { lead, sub } = plainSummary(A, info);
  els.analyzeSummary.textContent = lead;
  els.analyzeDetail.textContent = sub;
}

function plainSummary(A, info) {
  if (!A.pattern) {
    return {
      lead: 'No broken cadence found: the frames are already evenly spaced.',
      sub: 'Smoothing would only re-encode this clip. The timing would not change.',
    };
  }
  const P = A.pattern.period;
  const m = A.kept.length;
  const real = (info.fps * m) / P;
  const lead =
    `Wan-family stutter found: only ${fmtG(real)} of ${fmtG(info.fps)} frames per second are real, ` +
    'and they are unevenly spaced.';
  const cuts = [...A.breaks.values()].filter((reasons) => reasons.some((r) => r.startsWith('cut('))).length;
  const fast = A.breaks.size - cuts;
  const bits = [];
  if (fast) {
    const plural = fast !== 1;
    bits.push(`${fast} very fast moment${plural ? 's' : ''} will be kept as ${plural ? 'they are' : 'it is'} (no AI frames there)`);
  }
  if (cuts) bits.push(`${cuts} cut${cuts === 1 ? '' : 's'} will be switched cleanly (no blending across ${cuts === 1 ? 'it' : 'them'})`);
  const timing = A.kept.map((o) => A.alpha[o].toFixed(2)).join(' / ');
  const sub =
    (bits.length ? bits.join('. ') + '. ' : '') +
    `The ${m} real frames sit at ${timing} of each ${P}-frame chunk ` +
    `(${A.measured ? 'measured' : 'assumed even'}). Smoothing spreads them evenly and fills the gaps with AI in-betweens.`;
  return { lead, sub };
}

// ---------------------------------------------------------------- step 4 · progress view
const STAGE_LABELS = {
  analysis: 'Analyzing the clip',
  render: 'Smoothing: AI in-betweens + encoding',
  finish: 'Finishing: writing the MP4 and checking it',
};

function makeProgressView(weights, startStage, prefix = '', onPct = null) {
  const tracker = new ProgressTracker({ weights });
  tracker.start();
  tracker.setStage(startStage);
  const render = (snap) => {
    const shown = Math.floor(snap.overall * 10) / 10;
    els.pct.textContent = `${shown.toFixed(shown < 10 ? 1 : 0)}%`;
    els.barFill.style.width = `${shown}%`;
    els.bar.setAttribute('aria-valuenow', String(Math.round(shown)));
    els.stageName.textContent = `${prefix}${STAGE_LABELS[snap.stage] || snap.stage} · ${snap.stagePercent}%`;
    els.stageFill.style.width = `${snap.stagePercent}%`;
    els.stageDetail.textContent = snap.detail || '';
    els.frames.textContent = snap.framesTotal ? `frames ${snap.framesDone} / ${snap.framesTotal}` : 'frames –';
    els.elapsed.textContent = `elapsed ${formatDuration(snap.elapsedMs)}`;
    els.eta.textContent = `time left ${formatDuration(snap.etaMs)}`;
    onPct?.(Math.min(99, Math.floor(snap.overall)));
  };
  render(tracker.snapshot());
  return {
    setStage(stage, detail) {
      render(tracker.setStage(stage, detail));
    },
    update(fraction, opts) {
      render(tracker.update(fraction, opts));
    },
    finish() {
      const snap = tracker.finish();
      render(snap);
      els.pct.textContent = '100%';
      els.barFill.style.width = '100%';
      els.stageName.textContent = `${prefix}done`;
      els.stageDetail.textContent = '';
      els.stageFill.style.width = '100%';
      els.eta.textContent = `time left 0:00 · took ${formatDuration(snap.elapsedMs)}`;
      return snap;
    },
  };
}

function showFinishedProgress(item) {
  els.pct.textContent = '100%';
  els.barFill.style.width = '100%';
  els.bar.setAttribute('aria-valuenow', '100');
  els.stageFill.style.width = '100%';
  els.stageName.textContent = 'done';
  els.stageDetail.textContent = '';
  const n = item.result?.renderStats ? item.result.renderStats.rifeFrames + item.result.renderStats.copies : 0;
  els.frames.textContent = n ? `frames ${n} / ${n}` : 'frames –';
  els.elapsed.textContent = '';
  els.eta.textContent = item.took ? `took ${formatDuration(item.took)}` : '';
}

// ---------------------------------------------------------------- steps 5/6 · result
function showResult(item) {
  const res = item.result;
  const base = item.file.name.replace(/\.[^.]+$/, '');
  els.download.href = item.afterUrl;
  els.download.download = `${base}-smooth.mp4`;
  els.download.setAttribute('aria-disabled', 'false');
  const st = res.renderStats;
  const lf = res.localFix;
  els.downloadMeta.textContent =
    `${(res.blob.size / 1048576).toFixed(1)} MB · ${res.info.w}×${res.info.h} · ${fmtG(res.info.fps)} fps · ` +
    `${st.rifeFrames} AI frames${st.patched ? ` (${st.patched} patched)` : ''}, ${st.copies} real`;
  let text = res.check ? plainCheck(res.check) : '';
  if (lf && lf.preset !== 'off' && (lf.patched || lf.held)) {
    text += `. Ghost protection (${lf.preset}): ${lf.patched} AI frame${lf.patched === 1 ? '' : 's'} patched` +
      (lf.held ? `, ${lf.held} kept real` : '');
  }
  els.check.textContent = text;
  els.checkRaw.textContent = res.check ? formatCheck(res.check, res.A.P) : '';
}

/** 'Smooth: even motion, 8 held frames left' */
function plainCheck(check) {
  const held = check.dups;
  if (!check.windows) {
    // too short, too still, or every window crosses a cut: nothing to measure, so no verdict
    return `Result: smoothed, but the motion check could not measure this clip (too short or too still), ` +
      `${held} still frame${held === 1 ? '' : 's'} left`;
  }
  const n = check.profile.length;
  let word = 'even motion';
  if (n) {
    const dev = Math.max(...check.profile.map((v) => Math.abs(v - 1 / n)));
    word = dev <= 0.08 ? 'even motion' : dev <= 0.15 ? 'motion almost even' : 'motion still uneven';
  }
  return `Result: ${word}, ${held} still frame${held === 1 ? '' : 's'} left`;
}

els.downloadAll.addEventListener('click', async () => {
  const done = items.filter((i) => i.status === 'done' && i.result);
  if (!done.length) return;
  const label = els.downloadAll.textContent;
  els.downloadAll.disabled = true;
  els.downloadAll.textContent = 'Packing…';
  try {
    const zip = await makeZip(done.map((i) => ({ name: `${i.file.name.replace(/\.[^.]+$/, '')}-smooth.mp4`, blob: i.result.blob })));
    const url = URL.createObjectURL(zip);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'happy-wan-smooth.zip';
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
  } catch (err) {
    showError(err);
  } finally {
    els.downloadAll.disabled = false;
    els.downloadAll.textContent = label;
  }
});

// ---------------------------------------------------------------- shared player
// One toggle for everything: the Play button and a click/tap on EITHER video play or pause both,
// from the same position, so before and after can be compared side by side.
function togglePlay() {
  if (!els.after.getAttribute('src')) return;
  if (els.after.paused) {
    els.before.currentTime = els.after.currentTime;
    els.after.play().catch(() => {});
    els.before.play().catch(() => {});
    els.play.textContent = '❚❚ Pause';
  } else {
    els.after.pause();
    els.before.pause();
    els.play.textContent = '▶ Play';
  }
}
els.play.addEventListener('click', togglePlay);
for (const v of [els.before, els.after]) {
  v.style.cursor = 'pointer';
  v.title = 'Click to play / pause both';
  v.addEventListener('click', togglePlay);
}
// If one video is started or stopped some other way (media keys, picture-in-picture), mirror it.
for (const [a, b] of [[els.before, els.after], [els.after, els.before]]) {
  a.addEventListener('play', () => {
    if (b.paused && b.getAttribute('src')) {
      b.currentTime = a.currentTime;
      b.play().catch(() => {});
    }
    els.play.textContent = '❚❚ Pause';
  });
  a.addEventListener('pause', () => {
    if (!b.paused && !a.ended) b.pause();
    if (els.after.paused && els.before.paused) els.play.textContent = '▶ Play';
  });
}
els.after.addEventListener('timeupdate', () => {
  const d = els.after.duration;
  if (Number.isFinite(d) && d > 0) els.seek.value = String(Math.round((els.after.currentTime / d) * 1000));
  if (Math.abs(els.before.currentTime - els.after.currentTime) > 0.2) els.before.currentTime = els.after.currentTime;
});
els.after.addEventListener('ended', () => {
  els.before.pause();
  els.play.textContent = '▶ Play';
});
els.after.addEventListener('emptied', () => {
  els.seek.value = '0';
  els.play.textContent = '▶ Play';
});
els.seek.addEventListener('input', () => {
  const d = els.after.duration;
  if (!Number.isFinite(d) || d <= 0) return;
  const t = (Number(els.seek.value) / 1000) * d;
  els.after.currentTime = t;
  els.before.currentTime = t;
});

// ---------------------------------------------------------------- support card
$('copy-sol').addEventListener('click', async () => {
  const btn = $('copy-sol');
  const text = $('sol-wallet').textContent.trim();
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = 'Copied ✓';
  } catch {
    // no clipboard permission: select the address so the user can copy it by hand
    getSelection().selectAllChildren($('sol-wallet'));
    btn.textContent = 'Selected';
  }
  setTimeout(() => { btn.textContent = 'Copy'; }, 2000);
});

// ---------------------------------------------------------------- errors / lifecycle
function showError(err) {
  console.error(err);
  els.error.classList.remove('hidden');
  els.error.textContent = `Something went wrong: ${err?.message || err}${err?.stack ? '\n\n' + err.stack : ''}`;
  els.error.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

renderQueue();
renderSelected();

// Signals to the smoke test (and anyone automating the page) that the UI is wired up.
document.documentElement.dataset.appReady = '1';

window.addEventListener('beforeunload', () => {
  disposeWorkers();
  for (const item of items) for (const url of [item.beforeUrl, item.afterUrl, item.thumb]) if (url) URL.revokeObjectURL(url);
});
