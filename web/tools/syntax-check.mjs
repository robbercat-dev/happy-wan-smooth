#!/usr/bin/env node
// Parse every browser module as an ES module without executing it. `node --check` treats plain
// .js files as CommonJS (where a duplicate top-level `function` is legal), so it misses errors like
// "Identifier 'x' has already been declared" that break a module in the browser.
//
//   node tools/syntax-check.mjs      (re-runs itself with --experimental-vm-modules when needed)
import { spawnSync } from 'node:child_process';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

if (typeof vm.SourceTextModule !== 'function') {
  const r = spawnSync(process.execPath, ['--experimental-vm-modules', '--no-warnings', fileURLToPath(import.meta.url), ...process.argv.slice(2)], { stdio: 'inherit' });
  process.exit(r.status ?? 1);
}

const root = new URL('..', import.meta.url).pathname;

function* walk(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) yield* walk(path);
    else if (name.endsWith('.js') || name.endsWith('.mjs')) yield path;
  }
}

let failed = 0;
let checked = 0;
for (const dir of ['src', 'tools']) {
  for (const path of walk(join(root, dir))) {
    const source = readFileSync(path, 'utf8');
    checked++;
    try {
      // SourceTextModule parses only (it is not evaluated).
      new vm.SourceTextModule(source, { identifier: path });
    } catch (err) {
      failed++;
      console.error(`${relative(root, path)}: ${err.message}`);
    }
  }
}
console.log(`${checked} modules parsed, ${failed} failed`);
process.exitCode = failed ? 1 : 0;
