/** Acceptance runner (DEV_BYPASS harness), following the project's test-root rule: an independent directory under
 * the local test root with INDEX.json written first, TEMP/TMP/TMPDIR bound for every child process, stdout/stderr
 * per step and RESULT.json. Steps: typecheck, unit tests (incl. G-1/G-2), end-to-end demo, Core G-1 preview.
 * Usage: node scripts/run-checks.ts --root=<local test root> --runs=<voice-local runs directory> --core=<read-only Core checkout>
 * The actual local paths stay out of the repository (project rule: they go only into the excluded hand-over). */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const LAB = join(import.meta.dirname, '..');
// @boundary in DEV_BYPASS run-checks.cli-args
const argv = process.argv.slice(2);
const option = (name: string) => argv.find(a => a.startsWith('--' + name + '='))?.slice(name.length + 3);
const root = option('root'), RUNS = option('runs'), CORE = option('core');
if (root === undefined || RUNS === undefined || CORE === undefined)
  throw new Error('usage: node scripts/run-checks.ts --root=<local test root> --runs=<voice-local runs directory> --core=<read-only Core checkout>');
const sha = (path: string) =>
  // @boundary in DEV_BYPASS run-checks.hash-inputs
  createHash('sha256').update(readFileSync(path)).digest('hex');
const git = (...args: string[]) =>
  // @boundary in DEV_BYPASS run-checks.git
  spawnSync('git', ['-C', LAB, ...args], { encoding: 'utf8' }).stdout.trim();
const tracked = git('ls-files').split('\n').filter(Boolean); // @boundary in DEV_BYPASS run-checks.git
const source = Object.fromEntries(tracked.map(f => [f, sha(join(LAB, f))])); // @boundary in DEV_BYPASS run-checks.hash-inputs
const treeHash = createHash('sha256').update(JSON.stringify(source)).digest('hex').slice(0, 12);
const stamp = new Date().toISOString().replace(/[-:]/gu, '').replace('T', '-').slice(0, 15);
const dir = join(root, 'core-edge-ingress-lab-' + stamp + '-' + treeHash), tmp = join(dir, 'tmp');
// @boundary out DEV_BYPASS run-checks.test-root
mkdirSync(tmp, { recursive: true });
// @boundary in DEV_BYPASS run-checks.hash-inputs
const fixtureRuns = readdirSync(RUNS).filter(n => /^x22[yz]-final-shell-\d{8}-\d$/u.test(n)).sort();
const inputs = Object.fromEntries(fixtureRuns.flatMap(n => ['app/events.jsonl', 'shell_script.json', 'app/operator_interventions.jsonl']
  .map(f => [n + '/' + f, sha(join(RUNS, n, f))]))); // @boundary in DEV_BYPASS run-checks.hash-inputs
// @boundary in DEV_BYPASS run-checks.hash-inputs
for (const f of ['x22b-asr-20261105/testset/testset.json', 'x22m-shell-clips-20261107/clips.json']) inputs[f] = sha(join(RUNS, f));
// @boundary in DEV_BYPASS run-checks.git
const index = { head: git('rev-parse', 'HEAD'), dirty: git('status', '--porcelain') !== '', source, inputs,
  startedAt: new Date().toISOString(), scope: 'core-edge-ingress-lab: typecheck, unit tests incl. G-1/G-2, end-to-end demo on the x22y/x22z shell runs, read-only Core G-1 preview',
  temp: tmp, dependencies: { typescript: '5.9.3', '@types/node': '24.19.2' },
  // @boundary in DEV_BYPASS run-checks.hash-inputs
  typescriptTscSha256: sha(join(LAB, 'node_modules', 'typescript', 'lib', 'tsc.js')), node: process.version };
// @boundary out DEV_BYPASS run-checks.test-root
writeFileSync(join(dir, 'INDEX.json'), JSON.stringify(index, null, 2) + '\n');
// @boundary in DEV_BYPASS run-checks.child-env
const env = { ...process.env, TEMP: tmp, TMP: tmp, TMPDIR: tmp };
// @boundary in DEV_BYPASS run-checks.hash-inputs
const tests = readdirSync(join(LAB, 'test')).filter(f => f.endsWith('.test.ts')).sort().map(f => 'test/' + f);
const steps: [string, string[]][] = [
  ['typecheck', ['node_modules/typescript/bin/tsc', '--noEmit', '-p', 'tsconfig.json']],
  ['test', ['--test', '--test-concurrency=1', ...tests]],
  ['demo', ['demo/run-demo.ts', '--runs=' + RUNS, '--out=' + join(dir, 'demo-out')]],
  ['core-g1-preview', ['scripts/core-g1-preview.ts', CORE, '--out=' + join(dir, 'core-g1-preview.jsonl')]],
];
const results = steps.map(([name, args]) => {
  const started = Date.now();
  // @boundary out DEV_BYPASS run-checks.child-process
  const r = spawnSync(process.execPath, args, { cwd: LAB, env, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
  // @boundary out DEV_BYPASS run-checks.test-root
  writeFileSync(join(dir, name + '.stdout'), r.stdout ?? '');
  // @boundary out DEV_BYPASS run-checks.test-root
  writeFileSync(join(dir, name + '.stderr'), r.stderr ?? '');
  return { step: name, exitCode: r.status, seconds: Math.round((Date.now() - started) / 100) / 10 };
});
// @boundary in DEV_BYPASS run-checks.read-step-output
const testSummary = /(?:#|ℹ) pass (\d+)[\s\S]*(?:#|ℹ) fail (\d+)/u.exec(readFileSync(join(dir, 'test.stdout'), 'utf8'));
// @boundary in DEV_BYPASS run-checks.read-step-output
const demoSummary = readFileSync(join(dir, 'demo-out', 'summary.jsonl'), 'utf8').split('\n').filter(Boolean)
  .map(l => JSON.parse(l) as { run: string; pass: boolean; cycles: number; checks: Record<string, unknown> });
const result = { finishedAt: new Date().toISOString(), steps: results,
  tests: testSummary ? { pass: Number(testSummary[1]), fail: Number(testSummary[2]) } : null,
  demo: demoSummary.map(d => ({ run: d.run, pass: d.pass, cycles: d.cycles })),
  // @boundary in DEV_BYPASS run-checks.hash-inputs
  artifacts: { 'demo-out/summary.jsonl': sha(join(dir, 'demo-out', 'summary.jsonl')), 'core-g1-preview.jsonl': sha(join(dir, 'core-g1-preview.jsonl')) },
  ok: results.every(r => r.exitCode === 0) };
// @boundary out DEV_BYPASS run-checks.test-root
writeFileSync(join(dir, 'RESULT.json'), JSON.stringify(result, null, 2) + '\n');
// @boundary out DEV_BYPASS run-checks.console
console.log(JSON.stringify({ dir, ok: result.ok, steps: results, tests: result.tests, demo: result.demo }));
// @boundary out DEV_BYPASS run-checks.exit-code
process.exitCode = result.ok ? 0 : 1;
