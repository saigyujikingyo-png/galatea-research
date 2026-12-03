/** Bounded synthetic research probe. No repository test discovery or production verdict. */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const fixtureRoot = join(here, 'fixtures');
const sourceFiles = ['probe.mjs', 'reporter.mjs', 'expected.json',
  'fixtures/matrix.mjs', 'fixtures/extra.mjs', 'fixtures/runtime-skip.mjs',
  'fixtures/filter-side-effect.mjs', 'fixtures/static-trap.mjs',
  'fixtures/empty-skip-reason.mjs', 'fixtures/late-entry-failure.mjs'];
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const sourceHashes = () => Object.fromEntries(sourceFiles.map(f => [f, hash(readFileSync(join(here, f)))]));
const write = (p, bytes) => writeFileSync(p, bytes, { flag: 'wx' });
const json = data => JSON.stringify(data, null, 2) + '\n';
const identity = row => JSON.stringify([row.entry, row.ids]);
const active = flag => flag === true || typeof flag === 'string';
const token = /^[a-z][a-z0-9-]*$/;

function validate(expected) {
  assert.ok(expected.entries.length > 0 && new Set(expected.entries).size === expected.entries.length);
  const ids = new Set();
  for (const row of expected.cases) {
    assert.ok(expected.entries.includes(row.entry));
    assert.ok(row.ids.length > 0 && row.ids.every(id => token.test(id)));
    assert.ok(['pass', 'skip'].includes(row.status));
    assert.equal(row.status === 'skip', typeof row.reason === 'string');
    assert.ok(!ids.has(identity(row)), 'duplicate expected identity');
    ids.add(identity(row));
  }
  for (const row of expected.cases) {
    for (let length = 1; length < row.ids.length; length++) {
      assert.ok(ids.has(identity({ ...row, ids: row.ids.slice(0, length) })), 'missing expected ancestor');
    }
  }
  for (const entry of expected.entries) assert.ok(expected.cases.some(row => row.entry === entry));
}

// Only direct declarations in these fixed synthetic entries, serial file execution,
// no suites, helpers, retries, TODO, cancellation, or custom source mappings.
// testId correlates runtime events; it is never used as the expected case identity.
function decode(events, launched) {
  const stacks = new Map(), seen = new Set(), rows = [], summaries = [];
  const entryFor = file => {
    assert.ok(typeof file === 'string' && isAbsolute(file));
    const entry = relative(fixtureRoot, file);
    assert.ok(launched.includes(entry) && resolve(fixtureRoot, entry) === resolve(file), 'unsupported declaration source');
    return entry;
  };
  for (const { type, data: d } of events) {
    if (type === 'test:summary') {
      summaries.push(d);
      continue;
    }
    if (!['test:start', 'test:pass', 'test:fail'].includes(type)) continue;
    const entry = entryFor(d.file);
    const stack = stacks.get(entry) ?? [];
    stacks.set(entry, stack);
    assert.ok(Number.isInteger(d.testId) && d.testId > 0, 'missing runtime instance ID');
    if (type === 'test:start') {
      assert.equal(d.nesting, stack.length, 'unsupported event topology');
      const runtimeId = JSON.stringify([entry, d.testId]);
      assert.ok(!seen.has(runtimeId), 'reused runtime instance ID');
      seen.add(runtimeId);
      stack.push(d);
    } else {
      assert.equal(d.nesting, stack.length - 1);
      const start = stack.at(-1);
      for (const field of ['testId', 'name', 'file', 'line', 'column']) assert.equal(d[field], start[field]);
      assert.notEqual(d.details?.type, 'suite');
      assert.ok(!active(d.todo), 'TODO outside this probe');
      const ids = stack.map(node => /^\[case:([a-z][a-z0-9-]*)\] /.exec(node.name)?.[1] ?? null);
      rows.push({ entry, ids, name: d.name, testId: d.testId, line: d.line, column: d.column,
        status: active(d.skip) ? 'skip' : type === 'test:pass' ? 'pass' : 'fail',
        reason: active(d.skip) ? d.skip : null, terminal: type });
      stack.pop();
    }
  }
  for (const stack of stacks.values()) assert.equal(stack.length, 0);
  const files = summaries.filter(s => s.file !== undefined);
  assert.deepEqual(files.map(s => entryFor(s.file)).sort(), [...launched].sort());
  const totals = summaries.filter(s => s.file === undefined);
  assert.equal(totals.length, 1);
  const total = totals[0];
  for (const summary of summaries) {
    assert.equal(summary.counts.suites, 0);
    assert.equal(summary.counts.cancelled, 0);
    assert.equal(summary.counts.todo, 0);
    const subset = summary.file === undefined ? rows : rows.filter(r => r.entry === entryFor(summary.file));
    assert.equal(summary.counts.tests, subset.length);
    for (const [status, count] of [['pass', 'passed'], ['fail', 'failed'], ['skip', 'skipped']]) {
      assert.equal(summary.counts[count], subset.filter(r => r.status === status).length);
    }
  }
  return { entries: files.map(s => entryFor(s.file)), rows, counts: total.counts, success: total.success };
}

function compare(expected, observed) {
  const issues = [], expectedById = new Map(expected.cases.map(row => [identity(row), row]));
  const actualById = new Map();
  for (const entry of expected.entries) if (!observed.entries.includes(entry)) issues.push({ kind: 'MISSING_ENTRY', entry });
  for (const entry of observed.entries) if (!expected.entries.includes(entry)) issues.push({ kind: 'UNEXPECTED_ENTRY', entry });
  for (const row of observed.rows) {
    if (row.ids.includes(null)) {
      issues.push({ kind: 'UNBOUND_CASE', entry: row.entry, name: row.name, testId: row.testId });
      continue;
    }
    const key = identity(row), group = actualById.get(key) ?? [];
    group.push(row);
    actualById.set(key, group);
  }
  for (const [key, row] of expectedById) {
    const actual = actualById.get(key) ?? [];
    if (!actual.length) issues.push({ kind: 'MISSING_CASE', entry: row.entry, ids: row.ids });
    for (const a of actual) {
      if (a.status !== row.status || a.reason !== (row.reason ?? null) || a.terminal !== 'test:pass') {
        issues.push({ kind: 'DISPOSITION_MISMATCH', entry: row.entry, ids: row.ids });
      }
    }
  }
  for (const [key, group] of actualById) {
    if (group.length !== 1) issues.push({ kind: 'DUPLICATE_CASE', entry: group[0].entry, ids: group[0].ids, count: group.length });
    if (!expectedById.has(key)) issues.push({ kind: 'UNEXPECTED_CASE', entry: group[0].entry, ids: group[0].ids });
  }
  return { status: issues.length ? 'DECLARED_INVENTORY_MISMATCH' : 'MATCHES_DECLARED_INVENTORY', issues };
}

assert.equal(process.version, 'v24.16.0', 'this research is pinned to Node v24.16.0');
assert.equal(process.argv.length, 3, 'usage: node research/independent-case-inventory/probe.mjs ABSOLUTE-NEW-OUTPUT-DIRECTORY');
assert.ok(isAbsolute(process.argv[2]));
const out = join(realpathSync(dirname(process.argv[2])), basename(process.argv[2]));
assert.ok(!/(?:^|[\\/])onedrive[^\\/]*(?:[\\/]|$)/i.test(out), 'runtime output must be outside OneDrive');
const toOutput = relative(resolve(here, '../..'), out);
assert.ok(isAbsolute(toOutput) || toOutput === '..' || toOutput.startsWith('..\\') || toOutput.startsWith('../'), 'output must be outside the source tree');
mkdirSync(out); // no replacement, merging, or resume
const contracts = JSON.parse(readFileSync(join(here, 'expected.json'), 'utf8'));
const commonOmission = { entries: contracts.base.entries,
  cases: contracts.base.cases.filter(row => row.ids.at(-1) !== 'blue') };
const scenarios = [
  ['complete', contracts.base, ['matrix.mjs', 'extra.mjs'], []],
  ['omit-and-repeat', contracts.base, ['matrix.mjs', 'extra.mjs'], ['DUPLICATE_CASE', 'MISSING_CASE']],
  ['same-name-no-id', contracts.base, ['matrix.mjs', 'extra.mjs'], ['MISSING_CASE', 'UNBOUND_CASE']],
  ['skip-parent', contracts.base, ['matrix.mjs', 'extra.mjs'], ['DISPOSITION_MISMATCH', 'MISSING_CASE']],
  ['omit-entry', contracts.base, ['matrix.mjs'], ['MISSING_CASE', 'MISSING_ENTRY']],
  ['move-child', contracts.base, ['matrix.mjs', 'extra.mjs'], ['MISSING_CASE', 'UNEXPECTED_CASE']],
  ['unexpected-skip', contracts.base, ['matrix.mjs', 'extra.mjs'], ['DISPOSITION_MISMATCH']],
  ['skip-reason', contracts.base, ['matrix.mjs', 'extra.mjs'], ['DISPOSITION_MISMATCH']],
  ['body-substitution', contracts.base, ['matrix.mjs', 'extra.mjs'], []],
  ['common-omission', commonOmission, ['matrix.mjs', 'extra.mjs'], []],
  ['runtime-skip', contracts.runtimeSkip, ['runtime-skip.mjs'], []],
  ['static-trap', contracts.staticTrap, ['static-trap.mjs'], []],
  ['empty-skip-reason', contracts.emptySkip, ['empty-skip-reason.mjs'], []],
  ['late-entry-failure', contracts.lateFailure, ['late-entry-failure.mjs'], []],
  ['filtered-top-level', null, ['filter-side-effect.mjs'], []],
];
for (const [, expected] of scenarios) if (expected) validate(expected);
const frozen = { node: process.version, executableSha256: hash(readFileSync(process.execPath)),
  platform: process.platform, arch: process.arch, sources: sourceHashes(), scenarios };
write(join(out, 'before-execution.json'), json(frozen));
const minimalEnvironment = Object.fromEntries(Object.entries(process.env).filter(([key]) => /^(SystemRoot|WINDIR|PATH|TEMP|TMP)$/i.test(key)));
const results = [];
for (const [name, expected, launched, wantedKinds] of scenarios) {
  const marker = join(out, name + '.marker');
  const args = ['--test', '--test-concurrency=1', '--test-timeout=5000',
    '--test-reporter=' + pathToFileURL(join(here, 'reporter.mjs')).href];
  if (name === 'filtered-top-level') args.push('--test-name-pattern=^no-case-can-match$');
  args.push(...launched.map(file => join(fixtureRoot, file)));
  const child = spawnSync(process.execPath, args, { cwd: fixtureRoot, windowsHide: true, encoding: 'utf8',
    timeout: 15000, maxBuffer: 1024 * 1024, env: { ...minimalEnvironment, TZ: 'UTC', NO_COLOR: '1',
      INVENTORY_PROBE_VARIANT: name, INVENTORY_PROBE_MARKER: marker, INVENTORY_PROBE_KEYS: '["red","blue"]' } });
  write(join(out, name + '.ndjson'), child.stdout ?? '');
  write(join(out, name + '.stderr'), child.stderr ?? '');
  write(join(out, name + '.exit.json'), json({ code: child.status, signal: child.signal,
    error: child.error?.message ?? null, command: [process.execPath, ...args],
    stdoutSha256: hash(child.stdout ?? ''), stderrSha256: hash(child.stderr ?? '') }));
  assert.ifError(child.error);
  assert.equal(child.signal, null);
  assert.equal(child.stderr, '');
  const events = child.stdout.trimEnd().split('\n').map(line => JSON.parse(line));
  if (name === 'late-entry-failure') {
    // All declared case terminals can pass while the enclosing entry still fails.
    assert.equal(child.status, 1);
    const reported = events.filter(e => e.type === 'test:pass' && e.data.name === '[case:reported] case reports success');
    assert.equal(reported.length, expected.cases.length);
    const summaries = events.filter(e => e.type === 'test:summary');
    assert.equal(summaries.filter(e => e.data.file === undefined).length, 1);
    assert.equal(summaries.at(-1).data.success, false);
    results.push({ name, status: 'EXECUTION_REJECTED', nativeExit: child.status, declaredCasePasses: reported.length });
    continue;
  }
  assert.equal(child.status, 0, `${name}: unexpected Node failure`);
  if (!expected) {
    assert.equal(readFileSync(marker, 'utf8'), 'TOP_LEVEL_EXECUTED\n');
    assert.equal(events.filter(e => ['test:pass', 'test:fail'].includes(e.type) && e.data.name.startsWith('[case:filtered]')).length, 0);
    results.push({ name, status: 'SIDE_EFFECT_WITH_ZERO_MATCHED_CASES', nativeExit: child.status });
    continue;
  }
  const observed = decode(events, launched), result = compare(expected, observed);
  assert.equal(observed.success, true);
  assert.deepEqual([...new Set(result.issues.map(i => i.kind))].sort(), wantedKinds.sort(), name);
  if (name === 'omit-and-repeat') {
    assert.equal(observed.rows.length, contracts.base.cases.length);
    const pair = observed.rows.filter(row => row.ids[0] === 'matrix' && row.ids.length === 2);
    assert.equal(new Set(pair.map(row => row.testId)).size, 2);
    assert.equal(new Set(pair.map(row => JSON.stringify([row.name, row.line, row.column]))).size, 1);
  }
  if (name === 'same-name-no-id') {
    const pair = observed.rows.filter(row => row.ids.includes(null));
    assert.equal(pair.length, 2);
    assert.equal(new Set(pair.map(row => row.testId)).size, 2);
    assert.equal(new Set(pair.map(row => JSON.stringify([row.name, row.line, row.column]))).size, 1);
  }
  if (name === 'body-substitution') {
    const messages = events.filter(e => e.type === 'test:diagnostic').map(e => e.data.message);
    assert.equal(messages.filter(m => m === 'synthetic input=red').length, 2);
    assert.ok(!messages.includes('synthetic input=blue'));
  }
  if (name === 'runtime-skip') assert.ok(events.some(e => e.type === 'test:diagnostic' && e.data.message === 'AFTER_RUNTIME_SKIP'));
  if (name === 'static-trap') {
    assert.equal((readFileSync(join(fixtureRoot, 'static-trap.mjs'), 'utf8').match(/\btest\(/g) ?? []).length, 3);
    assert.equal(observed.rows.length, 2);
  }
  results.push({ name, ...result, nativeExit: child.status, counts: observed.counts, cases: observed.rows });
}
assert.deepEqual(sourceHashes(), frozen.sources, 'research inputs changed during execution');
const report = { status: 'SYNTHETIC_PROBES_PASSED', scenarioCount: results.length,
  claims: { projectInventoryCompleteness: 'UNVERIFIED', testBodyEquivalence: 'UNVERIFIED',
    existingStrictVerdict: 'UNCHANGED', productionIntegration: 'NOT_IMPLEMENTED' }, results };
write(join(out, 'results.json'), json(report));
console.log(json({ status: report.status, scenarioCount: report.scenarioCount, output: out,
  frozenSha256: hash(readFileSync(join(out, 'before-execution.json'))),
  resultsSha256: hash(readFileSync(join(out, 'results.json'))),
  results: results.map(({ name, status, issues }) => ({ name, status, issues })) }).trimEnd());
