/** G-1 preview on Core (READ-ONLY): runs the lab's boundary scanner over a Core checkout and reports every
 * boundary site it finds, all of which are untagged today (classifying and tagging them is S0-2). The counts are the
 * scale of the scan, not a number of defects. Nothing in Core is written.
 * Python workers are not scanned (the scanner reads JavaScript/TypeScript only).
 * Usage: node scripts/core-g1-preview.ts <read-only Core checkout> [--out=<file>] */
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { scanTree } from '../src/boundary-scan.ts';
import { createJsonlStore } from '../src/jsonl-store.ts';

// @boundary in DEV_BYPASS core-preview.cli-args
const argv = process.argv.slice(2);
const core = argv.find(a => !a.startsWith('--'));
if (core === undefined) throw new Error('usage: node scripts/core-g1-preview.ts <read-only Core checkout> [--out=<file>]');
const out = argv.find(a => a.startsWith('--out='))?.slice(6) ?? join(import.meta.dirname, '..', 'out', 'core-g1-preview.jsonl');
// @boundary in DEV_BYPASS core-preview.read-core-head
const head = execFileSync('git', ['-C', core, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
const files: string[] = [];
const walk = (dir: string) => {
  // @boundary in DEV_BYPASS core-preview.read-core-tree
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    // @boundary in DEV_BYPASS core-preview.read-core-tree
    if (statSync(path).isDirectory()) { if (name !== 'node_modules' && !name.startsWith('.')) walk(path); }
    else if (/\.(?:ts|mts|cts|js|mjs|cjs)$/u.test(name)) files.push(path);
  }
};
for (const top of ['src', 'scripts', 'workers', 'integrations', 'runtime', 'web']) {
  // @boundary in DEV_BYPASS core-preview.read-core-tree
  try { if (statSync(join(core, top)).isDirectory()) walk(join(core, top)); } catch { /* absent in this checkout */ }
}
const sources = files.map(path => ({ file: relative(core, path).replaceAll('\\', '/'),
  // @boundary in DEV_BYPASS core-preview.read-core-tree
  source: readFileSync(path, 'utf8') }));
// Nothing in Core is registered yet: no ports, no constructors. Every file is held to confinement, and every site counts.
const scanned = scanTree(sources, { ports: [], portConstructors: [] });
const sites = scanned.flatMap(r => r.sites);
const count = (values: readonly string[]) => {
  const out: Record<string, number> = {};
  for (const v of values) out[v] = (out[v] ?? 0) + 1;
  return Object.fromEntries(Object.entries(out).sort((a, b) => b[1] - a[1]));
};
const byFile = count(sites.map(s => s.file));
// "module:<name>" kinds are references to modules outside the I/O list (node:util, node:perf_hooks, node:test ...):
// capabilities until classified, reported apart so they do not inflate the I/O count.
const io = sites.filter(s => !s.kind.startsWith('module:')), unclassified = sites.filter(s => s.kind.startsWith('module:'));
const confined = scanned.filter(r => r.confinement.length > 0);
// What the counts are: the scale of the scan, not a defect count. Most sites are ordinary I/O in scripts, storage and
// dev tools that nobody has classified yet.
const meaning = 'scan scale, not a defect count: sites the lexical scanner found, none registered yet. Classify them first '
  + '(world interaction, own storage, own model, dev tools), then converge along the actual birth chain; moving every file is '
  + 'not a precondition for the voice loop.';
const report = { core, head, meaning, scanner: 'round-2 (every match counts; capability confinement)', files_scanned: files.length,
  sites: sites.length, sites_io: io.length, sites_unclassified_modules: unclassified.length, tagged: sites.filter(s => s.tag !== null).length,
  by_kind: count(sites.map(s => s.kind)), by_top: count(sites.map(s => s.file.split('/')[0]!)), io_by_top: count(io.map(s => s.file.split('/')[0]!)),
  files_with_sites: Object.keys(byFile).length, files_with_io_sites: new Set(io.map(s => s.file)).size,
  files_failing_confinement: confined.length,
  confinement_by_reason: count(confined.flatMap(r => r.confinement.map(c => c.replace(/ at .*$/u, '')))),
  problems: scanned.flatMap(r => r.problems),
  top_files: Object.entries(byFile).slice(0, 25),
  sites_list: sites.map(s => ({ at: s.file + ':' + s.line, kind: s.kind, text: s.text })) };
// @boundary out DEV_BYPASS core-preview.report
createJsonlStore<unknown>(out).append(report);
// @boundary out DEV_BYPASS core-preview.console
console.log(JSON.stringify({ head, meaning, files_scanned: report.files_scanned, sites: report.sites, sites_io: report.sites_io,
  sites_unclassified_modules: report.sites_unclassified_modules, tagged: report.tagged, files_with_io_sites: report.files_with_io_sites,
  files_failing_confinement: report.files_failing_confinement, io_by_top: report.io_by_top, by_kind: report.by_kind }));
