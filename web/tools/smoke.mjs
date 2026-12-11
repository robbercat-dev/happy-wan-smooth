#!/usr/bin/env node
/**
 * Headless smoke test through the Chrome DevTools Protocol (no npm dependencies).
 *
 *   node tools/smoke.mjs [url]
 *
 * Loads the page, reports console errors/exceptions, then drives the real UI: it injects the
 * testdata clip into the file input (analysis starts by itself), waits for the plain-language
 * result and the technical printout, and prints both. With --smooth it also presses "Smooth video"
 * and waits for the result (slow on WASM). --rifetest only exercises the RIFE worker.
 *
 * Chrome is started with a throwaway profile under the system temp directory. Requires Chrome
 * at the default macOS path or CHROME=/path/to/chrome. Pass CHROME_FLAGS="--enable-gpu
 * --use-angle=metal" on macOS to get a WebGPU adapter in headless mode.
 */
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, renameSync, rmSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { tmpdir } from 'node:os';

const URL_ = process.argv[2] && !process.argv[2].startsWith('--') ? process.argv[2] : 'http://localhost:8765/';
const SMOOTH = process.argv.includes('--smooth');
const CLIP = process.argv.includes('--clip') ? process.argv[process.argv.indexOf('--clip') + 1] : 'testdata/raw-short-4s.mp4';
const SAVE = process.argv.includes('--save') ? process.argv[process.argv.indexOf('--save') + 1] : null;
const RIFETEST = process.argv.includes('--rifetest');
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const PORT = 9333;

const profile = mkdtempSync(join(tmpdir(), 'wan-smooth-smoke-'));
const chrome = spawn(CHROME, [
  '--headless=new',
  `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${profile}`,
  '--no-first-run',
  '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required',
  ...(process.env.CHROME_FLAGS ? process.env.CHROME_FLAGS.split(' ').filter(Boolean) : []),
  'about:blank',
], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function getJson(path) {
  for (let i = 0; i < 50; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${PORT}${path}`);
      if (res.ok) return await res.json();
    } catch {
      /* not up yet */
    }
    await sleep(200);
  }
  throw new Error('Chrome DevTools endpoint did not come up');
}

class CDP {
  constructor(url) {
    this.ws = new WebSocket(url);
    this.id = 1;
    this.pending = new Map();
    this.events = [];
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          msg.error ? p.reject(new Error(JSON.stringify(msg.error))) : p.resolve(msg.result);
        }
      } else {
        this.events.push(msg);
      }
    });
  }

  open() {
    return new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
  }

  send(method, params = {}, sessionId) {
    const id = this.id++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params, sessionId }));
    });
  }
}

const problems = [];
const warnings = [];
let cdp;
try {
  await getJson('/json/version');
  const version = await getJson('/json/version');
  cdp = new CDP(version.webSocketDebuggerUrl);
  await cdp.open();

  const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
  const send = (method, params) => cdp.send(method, params, sessionId);

  cdp.ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(msg.params.type)) {
      const text = msg.params.args.map((a) => a.value ?? a.description ?? a.type).join(' ');
      // onnxruntime logs informational warnings (e.g. "some nodes assigned to CPU") via console.warn;
      // they are expected, so only console.error counts as a problem.
      (msg.params.type === 'error' ? problems : warnings).push(`console.${msg.params.type}: ${text}`);
    }
    if (msg.method === 'Runtime.exceptionThrown') {
      const d = msg.params.exceptionDetails;
      problems.push(`exception: ${d.text} ${d.exception?.description ?? ''}`);
    }
    if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') {
      const text = msg.params.entry.text || '';
      // onnxruntime reports node-placement warnings through the wasm stderr, which Chrome surfaces
      // as error-level log entries; they are informational.
      (text.includes('onnxruntime') ? warnings : problems).push(`log: ${text}`);
    }
  });
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Page.enable');
  await send('Page.navigate', { url: URL_ });
  let appReady = false;
  for (let i = 0; i < 240; i++) {
    appReady = await send('Runtime.evaluate', {
      expression: "document.documentElement.dataset.appReady === '1'",
      returnByValue: true,
    }).then((r) => r.result.value).catch(() => false);
    if (appReady) break;
    await sleep(250);
  }
  if (!appReady) problems.push('the page never signalled appReady (a module failed to load?)');

  const evaluate = async (expression, awaitPromise = true) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.text + ' ' + (r.exceptionDetails.exception?.description ?? ''));
    return r.result.value;
  };

  const title = await evaluate('document.title');
  console.log('page   :', title);
  const info = await evaluate(`(async () => {
    const clip = await (await import('/src/decode.js')).openClip(
      await (await fetch('/${CLIP}')).blob()
    );
    return clip.info;
  })()`);
  console.log('probe  :', JSON.stringify(info));

  if (RIFETEST) {
    // Model sanity: identical inputs must come back unchanged (channel order is right), and with a
    // horizontal shift the timestep must interpolate monotonically towards img1.
    const res = await evaluate(`(async () => {
      const { RifeClient } = await import('/src/rife.js');
      const r = new RifeClient();
      const t0 = performance.now();
      const info = await r.init();
      const mk = (w, h, fn) => {
        const d = new Uint8ClampedArray(w * h * 4);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const p = (y * w + x) * 4, rgb = fn(x, y);
          d[p] = rgb[0]; d[p + 1] = rgb[1]; d[p + 2] = rgb[2]; d[p + 3] = 255;
        }
        return d;
      };
      const dist = (p, q) => { let s = 0; for (let i = 0; i < p.length; i += 4) s += Math.abs(p[i] - q[i]) + Math.abs(p[i+1] - q[i+1]) + Math.abs(p[i+2] - q[i+2]); return s / (p.length / 4) / 3; };
      const W = 160, H = 128;
      const pattern = (x, y) => { const v = ((x * 7) ^ (y * 5)) & 255; return [v, 255 - v, (x * 3) & 255]; };
      const a = mk(W, H, pattern);
      const same = await r.interpolate(a, a, W, H, 0.5);
      const identityMax = (() => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(same[i] - a[i])); return m; })();
      const identityMean = +dist(same, a).toFixed(3);
      // Where does a WebGPU/wasm difference live? Fraction of channels off by >8, signed mean
      // per channel, and how much of the error sits in the outer 8-pixel frame.
      let errFrac = 0, signed = [0, 0, 0], edgeErr = 0, total = 0, chan = 0;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        const p = (y * W + x) * 4;
        const edge = x < 8 || y < 8 || x >= W - 8 || y >= H - 8;
        for (let c = 0; c < 3; c++) {
          const d = same[p + c] - a[p + c];
          signed[c] += d;
          chan++;
          if (Math.abs(d) > 8) { errFrac++; if (edge) edgeErr++; }
          if (edge) total++;
        }
      }
      const errStats = {
        errFrac: +(errFrac / chan).toFixed(3),
        edgeErrShare: errFrac ? +(edgeErr / errFrac).toFixed(2) : 0,
        edgePixelShare: +(total / chan).toFixed(2),
        signedMean: signed.map((v) => +(v / (W * H)).toFixed(1)),
      };
      const b = mk(W, H, (x, y) => pattern((x - 6 + W) % W, y));
      const o25 = await r.interpolate(a, b, W, H, 0.25);
      const o50 = await r.interpolate(a, b, W, H, 0.5);
      const o75 = await r.interpolate(a, b, W, H, 0.75);
      const seg = { d25a: +dist(o25, a).toFixed(2), d75a: +dist(o75, a).toFixed(2), d25b: +dist(o25, b).toFixed(2), d75b: +dist(o75, b).toFixed(2), d50a: +dist(o50, a).toFixed(2), d50b: +dist(o50, b).toFixed(2) };
      const W2 = 1280, H2 = 720;
      const big = mk(W2, H2, (x, y) => [x % 256, y % 256, 90]);
      const t1 = performance.now();
      const bigOut = await r.interpolate(big, big, W2, H2, 0.5);
      const bigFrameMs = Math.round(performance.now() - t1);
      let bigMax = 0;
      for (let i = 0; i < big.length; i++) bigMax = Math.max(bigMax, Math.abs(bigOut[i] - big[i]));
      return { backend: info.backend, warmMs: Math.round(info.warmMs), initMs: Math.round(performance.now() - t0),
               identityMax, identityMean, ...errStats, ...seg, bigFrameMs, bigIdentityMax: bigMax };
    })()`);
    console.log('rife   :', JSON.stringify(res));
    const monotonic = res.d25a < res.d50a && res.d50a < res.d75a
      && res.d75b < res.d50b && res.d50b < res.d25b;
    if (res.identityMax > 24 || res.identityMean > 1 || res.bigIdentityMax > 24 || !monotonic) {
      problems.push('RIFE model sanity check failed: ' + JSON.stringify(res));
    }
    throw new Error('rifetest done'); // stop before the video part
  }

  const t0 = Date.now();
  // Feed the real file into the page's <input type=file>. Analysis starts by itself now.
  const b64 = readFileSync(CLIP).toString('base64');
  await evaluate(`(async () => {
    const bin = Uint8Array.from(atob(${JSON.stringify(b64)}), c => c.charCodeAt(0));
    const file = new File([bin], ${JSON.stringify(CLIP.split('/').pop())}, { type: 'video/mp4' });
    const input = document.getElementById('file');
    const dt = new DataTransfer();
    dt.items.add(file);
    Object.defineProperty(input, 'files', { value: dt.files, configurable: true });
    input.dispatchEvent(new Event('change'));
  })()`);
  // the analysis must start on its own; fail fast if the page did not react
  let started = false;
  for (let i = 0; i < 20; i++) {
    await sleep(500);
    started = await evaluate("document.getElementById('step-analyze').dataset.state === 'active'");
    if (started) break;
  }
  if (!started) {
    const err = await evaluate("document.getElementById('error').textContent");
    problems.push('the analysis did not start after choosing a file' + (err ? ': ' + err : ''));
    console.log('STUCK  : analysis did not start; error box =', JSON.stringify(err));
  }

  const deadline = Date.now() + 40 * 60 * 1000;
  let diag = '';
  let lastReport = 0;
  while (Date.now() < deadline) {
    await sleep(2000);
    if (Date.now() - lastReport > 15000) {
      lastReport = Date.now();
      const detail = await evaluate("document.getElementById('analyze-detail').textContent");
      const stepState = await evaluate("document.getElementById('step-analyze').dataset.state");
      console.log(`analyzing: ${stepState}  ${detail}`);
    }
    diag = await evaluate("document.getElementById('diagnosis').textContent");
    const ready = await evaluate("!document.getElementById('smooth').disabled");
    const err = await evaluate("document.getElementById('error').textContent");
    if (err) {
      problems.push('ui error: ' + err);
      break;
    }
    if (diag && ready) break;
  }
  console.log(`--- analysis (${((Date.now() - t0) / 1000).toFixed(1)} s) ---`);
  const plain = await evaluate("document.getElementById('analyze-summary').textContent");
  const plainSub = await evaluate("document.getElementById('analyze-detail').textContent");
  console.log('plain  :', plain);
  console.log('        ', plainSub);
  console.log('technical:');
  console.log(diag || '(empty)');

  if (SMOOTH) {
    await evaluate("document.getElementById('smooth').click()");
    let check = '';
    let lastReport2 = 0;
    while (Date.now() < deadline) {
      await sleep(3000);
      if (Date.now() - lastReport2 > 15000) {
        lastReport2 = Date.now();
        const stage = await evaluate("document.getElementById('stage-name').textContent");
        const detail = await evaluate("document.getElementById('stage-detail').textContent");
        const pctNow = await evaluate("document.getElementById('pct').textContent");
        const eta = await evaluate("document.getElementById('eta').textContent");
        console.log(`progress: ${pctNow}  ${stage}  ${detail}  ${eta}`);
      }
      check = await evaluate("document.getElementById('check').textContent");
      const err = await evaluate("document.getElementById('error').textContent");
      if (err) {
        problems.push('ui error: ' + err);
        break;
      }
      if (check) break;
    }
    console.log(`--- output check (total: ${((Date.now() - t0) / 1000).toFixed(1)} s) ---`);
    console.log(check || '(empty)');
    const pct = await evaluate("document.getElementById('pct').textContent");
    const href = await evaluate("document.getElementById('download').getAttribute('href') || ''");
    const size = await evaluate(`(async () => {
      const u = document.getElementById('after').src;
      return u ? (await (await fetch(u)).blob()).size : 0;
    })()`);
    console.log('progress:', pct, 'blob bytes:', size, href.startsWith('blob:'));
    if (SAVE) {
      // Save through Chrome's download machinery: the blob is ~5 MB and a single CDP message
      // that big kills the websocket.
      const dir = resolve(SAVE, '..');
      const name = await evaluate("document.getElementById('download').download");
      await cdp.send('Browser.setDownloadBehavior', {
        behavior: 'allow', downloadPath: dir, eventsEnabled: true,
      });
      await evaluate("document.getElementById('download').click()");
      let produced = null;
      for (let i = 0; i < 120 && !produced; i++) {
        await sleep(500);
        for (const f of [join(dir, name), join(dir, name.replace(/\.mp4$/, ' (1).mp4'))]) {
          if (existsSync(f)) produced = f;
        }
      }
      if (!produced) throw new Error('download did not produce ' + name);
      if (resolve(produced) !== resolve(SAVE)) renameSync(produced, SAVE);
      console.log('saved  :', SAVE, statSync(SAVE).size, 'bytes');
    }
  }
} catch (err) {
  if (err && err.message !== 'rifetest done') throw err;
} finally {
  try {
    cdp?.ws.close();
  } catch {}
  chrome.kill('SIGTERM');
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
  if (warnings.length) {
    console.log('--- warnings ---');
    for (const w of warnings) console.log('~', w);
  }
  if (problems.length) {
    console.log('--- problems ---');
    for (const p of problems) console.log('!', p);
    process.exitCode = 1;
  } else {
    console.log('no console errors');
  }
}
