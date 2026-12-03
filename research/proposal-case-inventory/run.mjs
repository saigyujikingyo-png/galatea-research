import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { checkout, git, sha } from '../../scripts/core-shards/git.mjs';
import { frozenEnvironment, producerEnvironment } from '../../scripts/core-shards/environment.mjs';
import { decode } from '../../scripts/core-shards/verdict.mjs';
import { readDeclaration, bindingRecords, compareInventory } from './inventory.mjs';

assert.equal(process.version, 'v24.16.0', 'review this demonstration before changing Node versions');
assert.equal(process.argv.length, 3, 'usage: node research/proposal-case-inventory/run.mjs <new absolute output directory>');
assert.ok(isAbsolute(process.argv[2]), 'output must be absolute');
const root = realpathSync.native(fileURLToPath(new URL('../../', import.meta.url)));
assert.equal(git(root, ['status', '--porcelain=v1', '--untracked-files=all']), '', 'commit the candidate before running');
const requested = resolve(process.argv[2]);
const output = join(realpathSync.native(dirname(requested)), basename(requested));
const rel = relative(root, output);
assert.ok(rel === '..' || rel.startsWith('..' + sep) || isAbsolute(rel), 'output must be outside source');
assert.ok(!/(?:^|[\\/])OneDrive[^\\/]*(?:[\\/]|$)/i.test(output), 'output must be outside OneDrive');
const scope = readDeclaration(root);
const context = { root, ...checkout(root), node: process.version, platform: process.platform, arch: process.arch,
  environment: frozenEnvironment() };
const files = ['research/proposal-case-inventory/expected.json', 'research/proposal-case-inventory/cases.test.mjs',
  'research/proposal-case-inventory/inventory.mjs', 'research/proposal-case-inventory/inventory.test.mjs',
  'research/proposal-case-inventory/run.mjs', 'scripts/core-shards/reporter.mjs', 'scripts/core-shards/verdict.mjs',
  'scripts/core-shards/environment.mjs', 'scripts/core-shards/git.mjs', 'src/wire.ts', 'src/validation.ts', 'src/contracts.ts',
  'schemas/proposal-response.v1.schema.json', 'docs/M1-ADAPTERS.md', 'package.json'];
const hashes = () => Object.fromEntries(files.map(file => [file, sha(readFileSync(join(root, file)))]));
const before = hashes();
const nodeHash = sha(readFileSync(process.execPath));
const binding = { purpose: 'proposal-v1-kind-basis', declaration: before[files[0]], stage: 'finite-demonstration' };
const unitEntry = 'research/proposal-case-inventory/inventory.test.mjs';
const reporter = pathToFileURL(join(root, 'scripts/core-shards/reporter.mjs')).href;
const command = (entry, format) => ['--test', '--test-concurrency=1', '--test-timeout=5000', '--test-reporter=' + format, entry];
const commands = { comparator: command(unitEntry, 'tap'), demonstration: command(scope.entry, reporter) };
const write = (name, value) => writeFileSync(join(output, name), value, { flag: 'wx' });
const writeJson = (name, value) => write(name, JSON.stringify(value, null, 2) + '\n');
mkdirSync(output); // Existing output is a refusal, never a resume or overwrite.
mkdirSync(join(output, 'tmp'));
writeJson('before-execution.json', { context, binding, nodeExecutable: process.execPath, nodeHash, sources: before,
  declaration: scope, commands, childTimeoutMs: 15000, maxBufferBytes: 4 * 1024 * 1024 });

function execute(label, args) {
  const result = spawnSync(process.execPath, args, { cwd: root,
    env: producerEnvironment(context.environment, join(output, 'tmp'), binding),
    windowsHide: true, timeout: 15000, maxBuffer: 4 * 1024 * 1024 });
  const stdout = result.stdout ?? Buffer.alloc(0), stderr = result.stderr ?? Buffer.alloc(0);
  write(label + '.stdout', stdout); write(label + '.stderr', stderr);
  const receipt = { status: result.status, signal: result.signal, error: result.error?.message ?? null,
    stdoutSha256: sha(stdout), stderrSha256: sha(stderr), args };
  writeJson(label + '.exit.json', receipt);
  return { receipt, raw: stdout.toString('utf8') };
}
const unit = execute('comparator', commands.comparator);
let demonstration = null, assessment = null;
if (unit.receipt.status === 0 && unit.receipt.signal === null && unit.receipt.error === null) {
  demonstration = execute('demonstration', commands.demonstration);
  try {
    const observed = decode(demonstration.raw, context, binding);
    assessment = compareInventory(observed, bindingRecords(demonstration.raw), scope, demonstration.receipt);
  } catch (error) {
    assessment = { status: 'DECODE_REJECTED', reason: error.message };
  }
}
let sourceUnchanged = false;
try {
  assert.deepEqual(hashes(), before);
  assert.deepEqual(checkout(root), { commit: context.commit, tree: context.tree });
  assert.equal(sha(readFileSync(process.execPath)), nodeHash);
  sourceUnchanged = true;
} catch { /* Keep all original receipts; changed inputs cannot pass. */ }
const status = !sourceUnchanged ? 'SOURCE_CHANGED'
  : !demonstration ? 'COMPARATOR_TESTS_FAILED'
  : assessment.status === 'MATCHES_REVIEWED_FINITE_SCOPE' ? 'FINITE_DEMONSTRATION_PASSED' : 'FINITE_DEMONSTRATION_REJECTED';
writeJson('results.json', { status, sourceUnchanged, context, comparator: unit.receipt,
  demonstration: demonstration?.receipt ?? null, assessment,
  claims: { projectInventoryCompleteness: 'UNVERIFIED', formalCoverage: 'UNVERIFIED',
    testBodyEquivalence: 'UNVERIFIED', existingStrictVerdict: 'UNCHANGED', productionIntegration: 'NOT_IMPLEMENTED' } });
console.log(JSON.stringify({ status, output, beforeSha256: sha(readFileSync(join(output, 'before-execution.json'))),
  resultsSha256: sha(readFileSync(join(output, 'results.json'))) }));
if (status !== 'FINITE_DEMONSTRATION_PASSED') process.exitCode = 1;
