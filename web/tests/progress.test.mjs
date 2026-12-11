// Overall progress: one bar for the whole run, weighted stages, never decreasing, 100 % only at the end.
import test from 'node:test';
import assert from 'node:assert/strict';
import { ProgressTracker, formatDuration } from '../src/progress.js';

test('stage weights give the overall fractions the spec asks for', () => {
  const t = new ProgressTracker();
  t.start();
  assert.equal(t.snapshot().overall, 0);
  t.setStage('analysis');
  t.update(1);
  assert.ok(Math.abs(t.snapshot().overall - 20) < 1e-9);
  t.setStage('render');
  t.update(0.5);
  assert.ok(Math.abs(t.snapshot().overall - 55) < 1e-9);
  t.setStage('finish');
  t.update(0);
  assert.ok(Math.abs(t.snapshot().overall - 90) < 1e-9);
  const done = t.finish();
  assert.equal(done.overall, 100);
});

test('the bar never goes backwards', () => {
  const t = new ProgressTracker();
  t.start();
  const values = [];
  t.setStage('render');
  for (let i = 0; i <= 100; i++) values.push(t.update(i / 100).overall);
  for (let i = 100; i >= 0; i--) values.push(t.update(i / 100).overall);
  for (let i = 1; i < values.length; i++) assert.ok(values[i] >= values[i - 1]);
  assert.ok(Math.abs(values[0] - 20) < 1e-9); // analysis counted as complete
});

test('a smoothing-only run uses render/finish weights and still spans 0-100', () => {
  // Smooth reuses the analysis, so the bar covers only rendering + the output check.
  const t = new ProgressTracker({ weights: { analysis: 0, render: 0.62, finish: 0.38 }, now: () => 0 });
  t.start();
  t.setStage('render');
  assert.equal(t.snapshot().overall, 0);
  assert.equal(t.snapshot().stagePercent, 0);
  t.update(0.5);
  assert.ok(Math.abs(t.snapshot().overall - 31) < 1e-9);
  t.setStage('finish');
  assert.equal(t.snapshot().stagePercent, 0); // every stage starts its own % at 0
  t.update(1);
  assert.ok(Math.abs(t.snapshot().overall - 99.9) < 1e-9); // clamped until finish()
  assert.equal(t.finish().overall, 100);
});

test('100 % is impossible before finish(), even when every stage reports 1', () => {
  const t = new ProgressTracker({ now: () => 0 });
  t.start();
  t.update(1);
  t.setStage('render');
  t.update(1);
  t.setStage('finish');
  t.update(1);
  assert.ok(t.snapshot().overall < 100);
  assert.equal(t.finish().overall, 100);
});

test('frames, elapsed and ETA are exposed for the UI', () => {
  let clock = 0;
  const t = new ProgressTracker({ now: () => clock });
  t.start();
  clock = 1000;
  t.setStage('analysis');
  t.update(0.25, { framesDone: 100, framesTotal: 529 });
  const s = t.snapshot();
  assert.equal(s.framesDone, 100);
  assert.equal(s.framesTotal, 529);
  assert.equal(s.elapsedMs, 1000);
  assert.equal(s.stage, 'analysis');
  assert.equal(s.stagePercent, 25);
  assert.ok(s.etaMs > 0);
  clock = 10000;
  t.setStage('render');
  t.update(0.5, { framesDone: 300, framesTotal: 529, detail: 'RIFE' });
  const s2 = t.snapshot();
  assert.equal(s2.detail, 'RIFE');
  assert.ok(s2.etaMs > 0);
  assert.equal(s2.framesDone, 300);
});

test('going back to an earlier stage is a programming error', () => {
  const t = new ProgressTracker();
  t.setStage('render');
  assert.throws(() => t.setStage('analysis'), /behind/);
});

test('formatDuration prints m:ss', () => {
  assert.equal(formatDuration(0), '0:00');
  assert.equal(formatDuration(65_000), '1:05');
  assert.equal(formatDuration(null), '--:--');
});
