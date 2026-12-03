/** Metadata comes from the working repository, never from an artifact's claimed ref. */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { globSync, readdirSync, realpathSync } from 'node:fs';
import { join, sep } from 'node:path';
import { systemPaths } from './environment.mjs';

export const cut = 'test/formal-archive-set.test.mjs';
export const sha = bytes => createHash('sha256').update(bytes).digest('hex');
export function requireThat(ok, message) { if (!ok) throw new Error(message); }
export function git(root, args, input) {
  return execFileSync('git', ['--no-optional-locks', '-C', root, ...args], {
    env: { ...systemPaths(), GIT_NO_LAZY_FETCH: '1', GIT_TERMINAL_PROMPT: '0' }, input, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024,
  });
}
export function checkout(root) {
  return { commit: git(root, ['rev-parse', '--verify', 'HEAD^{commit}']).trim(), tree: git(root, ['rev-parse', 'HEAD^{tree}']).trim() };
}
export function partition(paths) { return { A: paths.filter(p => p < cut), B: paths.filter(p => p >= cut) }; }
export function inventory(root) {
  const snapshot = checkout(root);
  requireThat(realpathSync.native(git(root, ['rev-parse', '--show-toplevel']).trim()) === realpathSync.native(root), '--repo must be a Git worktree root');
  requireThat(!git(root, ['status', '--porcelain=v1', '-z', '--untracked-files=all']), 'source worktree is dirty');
  requireThat(!git(root, ['ls-files', '-v', '-z']).split('\0').some(row => /^[a-zS] /.test(row)), 'hidden index changes / sparse checkout unsupported');
  const formalCommand = JSON.parse(git(root, ['show', 'HEAD:package.json'])).scripts.test;
  const grammar = /^node --test --test-concurrency=1 ((?:test\/\*\.test\.[a-z0-9]+)(?: test\/\*\.test\.[a-z0-9]+)*)$/;
  const match = grammar.exec(formalCommand); requireThat(match, 'unsupported npm test command; review enumeration before proceeding');
  const globs = match[1].split(' '); requireThat(new Set(globs).size === globs.length, 'overlapping npm test globs');
  const suffixes = globs.map(g => g.slice('test/*'.length));
  const selected = name => !name.startsWith('.') && suffixes.some(s => name.endsWith(s));
  const entries = Object.create(null);
  for (const row of git(root, ['ls-tree', '-z', 'HEAD:test']).split('\0').filter(Boolean)) {
    const tab = row.indexOf('\t'), name = row.slice(tab + 1); if (!selected(name)) continue;
    const [mode, type, oid] = row.slice(0, tab).split(' ');
    requireThat(/^(100644|100755)$/.test(mode) && type === 'blob' && /^[A-Za-z0-9_.-]+$/.test(name), 'unsupported matched name or mode: ' + name);
    entries['test/' + name] = oid;
  }
  const files = Object.keys(entries).sort();
  requireThat(files.length && new Set(files.map(f => f.toLowerCase())).size === files.length, 'empty or case-colliding inventory');
  for (const suffix of suffixes) requireThat(files.some(p => p.endsWith(suffix)), 'unmatched formal glob: ' + suffix);
  const disk = readdirSync(join(root, 'test'), { withFileTypes: true }).filter(d => selected(d.name));
  requireThat(disk.every(d => d.isFile()) && JSON.stringify(disk.map(d => 'test/' + d.name).sort()) === JSON.stringify(files), 'worktree and tracked test entries differ');
  // Native Node expansion can differ from a shell (for example suffix case on Windows).
  const native = globs.flatMap(pattern => globSync(pattern, { cwd: root }).map(p => p.split(sep).join('/'))).sort();
  requireThat(JSON.stringify(native) === JSON.stringify(files), 'native glob and tracked test entries differ');
  const blobs = git(root, ['hash-object', '--stdin-paths'], files.join('\n') + '\n').trimEnd().split(/\r?\n/);
  requireThat(blobs.length === files.length && files.every((f, i) => entries[f] === blobs[i]), 'worktree test bytes differ from the checked-out Git tree');
  const version = git(root, ['show', 'HEAD:.node-version']).trim(); requireThat(process.versions.node === version, 'expected checkout Node ' + version);
  return { ...snapshot, node: process.version, platform: process.platform, arch: process.arch, formalCommand, globs, cut,
    files, blobs: files.map(f => entries[f]), shards: partition(files) };
}
