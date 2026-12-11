// End-to-end analysis on real flow measurements from test clip A (a 22 s Happy Wan clip).
// tests/fixtures/clip1-stats.json was produced by a calibration script (Farneback, the exact
// parameters the browser uses) and holds what the flow worker measures per pair, plus the
// reference-matching expectations in its `expect` block.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { analyzeClip, applyTiming } from '../src/analysis/analyze.js';
import { makePlan } from '../src/analysis/plan.js';
import { formatDiagnosis, formatCheck } from '../src/analysis/report.js';
import { outputCheck } from '../src/analysis/check.js';

const fixture = JSON.parse(readFileSync(new URL('./fixtures/clip1-stats.json', import.meta.url), 'utf8'));

function analyze() {
  const A0 = analyzeClip({
    n: fixture.n,
    width: fixture.w * 2, // the real clip is 720 px wide; analysis width is 360
    height: fixture.h * 2,
    diff: fixture.diff,
    corr: fixture.corr,
    stats: fixture.stats,
  });
  return applyTiming(A0, fixture.expect.measurements);
}

test('clip1: period 4, phase 1, three real frames per period', () => {
  const A = analyze();
  assert.ok(A.pattern, 'a cadence pattern was found');
  assert.equal(A.P, 4);
  assert.equal(A.rho, 1);
  assert.deepEqual(A.kept, [0, 2, 3]);
  assert.equal(A.kept.length, 3); // 18 unique fps shown at 24
  // answer key: motion share 0.00, 0.19, 0.34, 0.47
  const expect = [0, 0.19, 0.34, 0.47];
  A.pattern.share.forEach((v, i) => assert.ok(Math.abs(v - expect[i]) < 0.05, `share[${i}]=${v}`));
  assert.equal(A.pattern.exactRepeatsAtPhase, 131);
  assert.ok(A.pattern.periods >= 130);
});

test('clip1: measured timing ~0.000 / 0.183 / 0.513 and anchor +0.80', () => {
  const A = analyze();
  assert.equal(A.measured, true);
  assert.ok(Math.abs(A.alpha[0] - 0.0) < 1e-9);
  assert.ok(Math.abs(A.alpha[2] - 0.183) < 0.05, `alpha[2]=${A.alpha[2]}`);
  assert.ok(Math.abs(A.alpha[3] - 0.513) < 0.05, `alpha[3]=${A.alpha[3]}`);
  assert.ok(Math.abs(A.delta - 0.8) < 0.05, `delta=${A.delta}`);
  assert.ok(A.periodsUsed > 50);
});

test('clip1: the three hard cuts are found with a hist reason', () => {
  const A = analyze();
  for (const i of [208, 262, 479]) {
    assert.ok(A.breaks.has(i), `cut at pair ${i}|${i + 1} missing`);
    assert.ok(A.breaks.get(i).some((r) => r.startsWith('cut(hist')), `pair ${i} not reported as a cut`);
  }
  // t = 8.708 s / 10.958 s / 20.000 s at 24 fps
  assert.ok(Math.abs((208 + 1) / 24 - 8.708) < 0.001);
  assert.ok(Math.abs((262 + 1) / 24 - 10.958) < 0.001);
  assert.ok(Math.abs((479 + 1) / 24 - 20.0) < 0.001);
  assert.deepEqual(fixture.expect.breaks.filter((i) => [208, 262, 479].includes(i)).sort((a, b) => a - b), [208, 262, 479]);
});

test('clip1: the plan matches the reference port (same pairs, same timesteps)', () => {
  const A = analyze();
  const { plan } = makePlan(A, fixture.n, fixture.fps, fixture.fps);
  const expected = fixture.expect.plan;
  assert.equal(plan.length, expected.length);
  for (let i = 0; i < expected.length; i++) {
    const [kind, ...rest] = expected[i];
    assert.equal(plan[i].kind, kind, `frame ${i}`);
    if (kind === 'copy') assert.equal(plan[i].frame, rest[0], `frame ${i} copy source`);
    else {
      assert.equal(plan[i].a, rest[0], `frame ${i} a`);
      assert.equal(plan[i].b, rest[1], `frame ${i} b`);
      assert.ok(Math.abs(plan[i].t - rest[2]) < 1e-9, `frame ${i} t`);
    }
  }
});

test('clip1: diagnosis text mirrors the reference printout', () => {
  const A = analyze();
  const { plan, segments: nSeg } = makePlan(A, fixture.n, fixture.fps, fixture.fps);
  const lines = formatDiagnosis({
    name: 'raw-clip1.mp4',
    info: { w: 720, h: 1280, fps: 24, frames: fixture.n, duration: fixture.n / 24, audio: true },
    analysis: A,
    plan: { plan, segments: nSeg, outFps: 24 },
  });
  assert.match(lines[0], /^input {2}: raw-clip1\.mp4$/);
  assert.match(lines[1], /^ {9}720x1280 24 fps, 529 frames, 22\.042 s, audio=yes$/);
  assert.match(lines[2], /^pattern: period 4 frames starting at index%4=1; 1 of every 4 frames repeat/);
  assert.match(lines[2], /-> 3 real per 4 = 18 unique fps shown at 24 fps$/);
  assert.match(lines[3], /^ {9}motion share per step of the period: 0\.00, 0\.\d\d, 0\.\d\d, 0\.\d\d \(even = 0\.25\)$/);
  assert.match(lines[4], /^timing : real frames sit at 0\.000, 0\.18\d, 0\.52\d of each 4-frame period \(measured by optical flow/);
  assert.match(lines[4], /anchor shift \+0\.80 frames$/);
  assert.match(lines[5], /^breaks : 45 pairs never interpolated:$/);
  assert.match(lines.find((l) => l.includes('|209  t=8.708s')), /cut\(hist 0\.42\)/);
});

test('the output check reports 0 duplicates and an even profile for a cleaned-up sequence', () => {
  // synthesize an output whose motion is spread evenly: 4 steps of 4 px each, no repeats
  const step = Array.from({ length: 400 }, (_, i) => 4 + (i % 4) * 0.01);
  const diff = Array.from({ length: 400 }, (_, i) => 5 + (i % 3));
  const check = outputCheck({ diff, step }, 4, 360);
  assert.equal(check.dups, 0);
  for (const v of check.profile) assert.ok(Math.abs(v - 0.25) < 0.01);
  assert.match(formatCheck(check, 4), /^check {2}: output has 0 repeated frames; share of motion per step/);
});
