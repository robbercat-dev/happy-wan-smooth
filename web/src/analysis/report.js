// Text output identical in shape to the reference's `--analyze-only` printout, so the page's
// diagnosis panel can be compared line by line with the Python tool's --analyze-only printout.
// Pure string building: unit-tested in Node.

/** Python's `:g` for the values we print (24, 23.976, 18, ...). */
export function fmtG(x) {
  if (!Number.isFinite(x)) return String(x);
  return String(Number(x.toPrecision(6)));
}

/**
 * Plain-language verdict when no stutter pattern was found. "No pattern" is not always "already smooth":
 * an edited video (many cuts, shots with different patterns, maybe exported at 25 fps) has no single
 * pattern to fix, and a very short clip has too few frames to read one.
 * @returns {{kind:'short'|'edited'|'irregular'|'even', chip:string, lead:string, sub:string}}
 */
export function noPatternVerdict(A, info = {}) {
  const cuts = A.breakStats?.cut ?? [...(A.breaks?.values() || [])].filter((r) => r.some((x) => x.startsWith('cut('))).length;
  const repeats = A.dupPairs || 0;
  const pairs = Math.max(1, (A.n || 0) - 1);
  const fps = Math.round(info.fps || 0);
  const fpsHint = fps === 25
    ? ' This file is 25 fps: exporting 24 fps clips at 25 fps repeats one frame every second, so export at 24 fps.'
    : fps && fps !== 24 ? ' Export the edit at the original clips\' frame rate (24 fps for Happy Wan).' : '';
  if ((A.n || 0) < 48) {
    return {
      kind: 'short',
      chip: 'too short to read',
      lead: 'This clip is too short to read the stutter pattern (it needs about 2 seconds).',
      sub: 'Try the original, untrimmed clip.',
    };
  }
  if (cuts >= 3) {
    return {
      kind: 'edited',
      chip: 'edited video',
      lead: `This looks like an edited video (${cuts} cuts), so no single stutter pattern runs through it. ` +
        'Smoothing it here would only re-encode it.',
      sub: 'This tool fixes raw Happy Wan clips: smooth each original clip first, then edit.' + fpsHint,
    };
  }
  if (repeats / pairs >= 0.02) {
    return {
      kind: 'irregular',
      chip: 'no steady pattern',
      lead: `Repeated frames found (${repeats}), but not in a steady pattern, so they can't be re-timed safely.`,
      sub: 'If this is an edit, smooth the original clips first, then edit.' + fpsHint,
    };
  }
  return {
    kind: 'even',
    chip: 'already smooth',
    lead: 'No stutter pattern found: the frames look evenly spaced.',
    sub: 'Smoothing would only re-encode this clip. The timing would not change.',
  };
}

const f3 = (x) => x.toFixed(3);
const f2 = (x) => x.toFixed(2);

/**
 * @param {object} o
 * @param {string} o.name file name (the reference prints the path)
 * @param {{w:number,h:number,fps:number,frames:number,duration:number,audio:boolean}} o.info
 * @param {object} o.analysis result of analyzeClip/applyTiming
 * @param {{plan:Array, segments:number, outFps:number}|null} [o.plan]
 * @returns {string[]} lines
 */
export function formatDiagnosis({ name, info, analysis: A, plan }) {
  const lines = [];
  lines.push(`input  : ${name}`);
  lines.push(
    `         ${info.w}x${info.h} ${fmtG(info.fps)} fps, ${info.frames} frames, ` +
      `${f3(info.frames / info.fps)} s, audio=${info.audio ? 'yes' : 'no'}`,
  );
  if (A.pattern) {
    const { period: P, rho, periods, exactRepeatsAtPhase } = A.pattern;
    const m = A.kept.length;
    const rep = P - m;
    lines.push(
      `pattern: period ${P} frames starting at index%${P}=${rho}; ${rep} of every ${P} frames repeat the ` +
        `previous one (exact copies in ${exactRepeatsAtPhase}/${periods} periods, near-copies in the rest) ` +
        `-> ${m} real per ${P} = ${fmtG((info.fps * m) / P)} unique fps shown at ${fmtG(info.fps)} fps`,
    );
    lines.push(
      `         motion share per step of the period: ` +
        `${A.pattern.share.map(f2).join(', ')} (even = ${f2(1 / P)})`,
    );
    const how = A.measured ? 'measured by optical flow' : 'assumed even';
    const got = A.kept.map((o) => f3(A.alpha[o])).join(', ');
    const even = A.kept.map((_, k) => f3(k / m)).join(', ');
    lines.push(
      `timing : real frames sit at ${got} of each ${P}-frame period (${how}; even would be ${even}), ` +
        `anchor shift ${A.delta >= 0 ? '+' : ''}${f2(A.delta)} frames`,
    );
  } else {
    lines.push(
      `pattern: no broken cadence found (${A.dupPairs} exact repeated frames, no period with a ` +
        `motion-free step)`,
    );
  }
  lines.push(`breaks : ${A.breaks.size} pairs never interpolated:`);
  for (const [i, why] of [...A.breaks.entries()].sort((a, b) => a[0] - b[0])) {
    lines.push(`         ${i}|${i + 1}  t=${f3((i + 1) / info.fps)}s  ${why.join(', ')}`);
  }
  if (plan) {
    const nRife = plan.plan.filter((p) => p.kind === 'rife').length;
    lines.push(
      `plan   : ${plan.plan.length} output frames at ${fmtG(plan.outFps)} fps: ${nRife} RIFE ` +
        `in-betweens, ${plan.plan.length - nRife} real frames, ${plan.segments} segments`,
    );
  }
  return lines;
}

/** The reference's `check_output` line, for the result panel. */
export function formatCheck(check, P) {
  const profile = check.profile.length
    ? check.profile.map((x) => (Number.isFinite(x) ? f2(x) : 'nan')).join(', ')
    : 'n/a';
  const even = P > 0 ? 1 / P : 1;
  return (
    `check  : output has ${check.dups} repeated frames; share of motion per step in each ${P}-frame ` +
    `window = ${profile} (even = ${f2(even)})`
  );
}
