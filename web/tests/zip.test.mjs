import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { crc32, makeZip, safeName, uniqueNames } from '../src/zip.js';

test('crc32 matches the standard check value', () => {
  assert.equal(crc32(new TextEncoder().encode('123456789')), 0xcbf43926);
  assert.equal(crc32(new Uint8Array(0)), 0);
});

test('safeName keeps entries inside the extraction folder', () => {
  assert.equal(safeName('clip-smooth.mp4'), 'clip-smooth.mp4');
  assert.equal(safeName('貓 cat (1)-smooth.mp4'), '貓 cat (1)-smooth.mp4');
  assert.equal(safeName('..\\..\\evil-smooth.mp4'), '_._evil-smooth.mp4');
  assert.equal(safeName('../../evil-smooth.mp4'), '_._evil-smooth.mp4');
  assert.equal(safeName('a:b*c?.mp4'), 'a_b_c_.mp4');
  assert.equal(safeName('.hidden.mp4'), 'hidden.mp4');
  assert.equal(safeName('...'), 'video.mp4');
  for (const bad of ['..\\x', '../x', 'a/b', 'C:\\x']) assert.ok(!/[\\/]|\.\./.test(safeName(bad)), bad);
});

test('uniqueNames numbers repeats before the extension', () => {
  assert.deepEqual(uniqueNames(['a.mp4', 'b.mp4', 'a.mp4', 'a.mp4', 'x']), ['a.mp4', 'b.mp4', 'a (2).mp4', 'a (3).mp4', 'x']);
});

test('makeZip writes an archive that unzip accepts, with the original bytes', async () => {
  const one = new Uint8Array(70000).map((_, i) => (i * 7) & 255);
  const zip = await makeZip([
    { name: 'clip-smooth.mp4', blob: new Blob([one]) },
    { name: 'clip-smooth.mp4', blob: new Blob(['hello']) },
    { name: 'kitten 🐱.mp4', blob: new Blob([]) },
  ], new Date(2026, 11, 11, 10, 30, 0));
  const dir = mkdtempSync(join(tmpdir(), 'zip-test-'));
  try {
    const path = join(dir, 'all.zip');
    writeFileSync(path, new Uint8Array(await zip.arrayBuffer()));
    const list = execFileSync('unzip', ['-l', path], { encoding: 'utf8' });
    assert.match(list, /clip-smooth\.mp4/);
    assert.match(list, /clip-smooth \(2\)\.mp4/);
    // macOS unzip 6.0 ignores the UTF-8 flag when printing; Python's zipfile honours it
    const names = execFileSync('python3', ['-c', 'import sys,zipfile; print("|".join(zipfile.ZipFile(sys.argv[1]).namelist()))', path], { encoding: 'utf8' }).trim();
    assert.equal(names, 'clip-smooth.mp4|clip-smooth (2).mp4|kitten 🐱.mp4');
    execFileSync('unzip', ['-tq', path]); // throws on a CRC or structure error
    const back = execFileSync('unzip', ['-p', path, 'clip-smooth.mp4']);
    assert.equal(back.length, one.length);
    assert.ok(back.equals(Buffer.from(one)));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
