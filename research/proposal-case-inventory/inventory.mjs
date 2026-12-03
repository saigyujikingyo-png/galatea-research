import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { isDeepStrictEqual as equal } from 'node:util';
import { sha } from '../../scripts/core-shards/git.mjs';

const directory = 'research/proposal-case-inventory';
const sourcePaths = ['schemas/proposal-response.v1.schema.json', 'docs/M1-ADAPTERS.md'];
const key = (entry, names) => JSON.stringify([entry, names]);

// This checks only the reviewed, pinned v1 projection, not arbitrary JSON Schema.
export function validateDeclaration(scope, schema) {
  assert.equal(scope.version, 1);
  assert.equal(scope.scope, 'proposal-v1-kind-basis');
  assert.equal(scope.sourceCommit, '62c15cc5a59c266d6cccca82f1759db186e3baf0');
  assert.deepEqual(scope.sources.map(source => source.path), sourcePaths);
  assert.equal(scope.entry, directory + '/cases.test.mjs');
  assert.equal(scope.target, 'src/wire.ts#proposalResponse');
  assert.deepEqual(scope.ancestorNames, ['proposal-v1/kind-basis']);
  assert.equal(scope.terminal, 'pass');
  assert.equal(scope.skipAllowed, false);
  assert.equal(scope.todoAllowed, false);
  assert.deepEqual(scope.fixed, { version: 1, statement: 'synthetic contract case', validFrom: 0, validTo: 1 });
  const properties = schema.properties.proposal.properties;
  const domain = properties.kind.enum.flatMap(kind => properties.basis.enum.map(basis => kind + '/' + basis));
  assert.equal(domain.length, 15);
  assert.equal(new Set(domain).size, 15);
  assert.deepEqual(scope.cases.map(row => row.id).sort(), domain.sort(), 'incomplete or repeated contract key');
  for (const row of scope.cases) {
    assert.deepEqual(Object.keys(row).sort(), ['basis', 'decision', 'id', 'kind']);
    assert.equal(row.id, row.kind + '/' + row.basis, 'id does not describe its parameters');
    // The two implications in the frozen schema's allOf, reviewed before running.
    const accepts = (row.kind === 'belief') === (row.basis === 'inference');
    assert.equal(row.decision, accepts ? 'accept' : 'reject', 'decision differs from the reviewed contract');
  }
}

export function readDeclaration(root) {
  const scope = JSON.parse(readFileSync(join(root, directory, 'expected.json'), 'utf8'));
  assert.deepEqual(scope.sources.map(source => source.path), sourcePaths);
  for (const source of scope.sources) {
    assert.equal(sha(readFileSync(join(root, source.path))), source.sha256, 'contract source changed: ' + source.path);
  }
  const schema = JSON.parse(readFileSync(join(root, sourcePaths[0]), 'utf8'));
  validateDeclaration(scope, schema);
  return scope;
}

// Diagnostics are self-reports. Their literal binding is separately reviewed in cases.test.mjs.
export function bindingRecords(raw) {
  return raw.trimEnd().split('\n').map(line => JSON.parse(line))
    .filter(event => event.type === 'test:diagnostic' && event.data.message.startsWith('proposal-binding '))
    .map(event => JSON.parse(event.data.message.slice('proposal-binding '.length)));
}

export function compareInventory(observed, bindings, scope, execution) {
  const issues = [];
  const add = (code, detail) => issues.push({ code, ...detail });
  if (execution.status !== 0 || execution.signal != null || execution.error != null) add('EXECUTION_REJECTED', {});
  if (!equal(observed.entries, [scope.entry])) add('ENTRY_MISMATCH', { observed: observed.entries });
  const expectedPaths = [scope.ancestorNames, ...scope.cases.map(row => [...scope.ancestorNames, row.id])];
  const expected = new Set(expectedPaths.map(names => key(scope.entry, names)));
  const actual = new Map();
  for (const row of observed.cases) {
    const identity = key(row.entry, row.path.map(site => site[0]));
    actual.set(identity, (actual.get(identity) ?? 0) + 1);
    if (!expected.has(identity)) add('UNEXPECTED_CASE', { identity });
    if (row.path.some(site => site[1] !== scope.entry)) add('DECLARATION_SITE_MISMATCH', { identity });
    if (row.status !== 'pass' || row.terminal !== 'test:pass' || row.reason !== null || row.failureType !== null) {
      add('DISPOSITION_MISMATCH', { identity });
    }
  }
  for (const identity of expected) {
    if (actual.get(identity) !== 1) add('CASE_MULTIPLICITY', { identity, observed: actual.get(identity) ?? 0 });
  }
  const byId = new Map(scope.cases.map(row => [row.id, row]));
  const bindingCounts = new Map();
  for (const binding of bindings) {
    bindingCounts.set(binding.id, (bindingCounts.get(binding.id) ?? 0) + 1);
    const row = byId.get(binding.id);
    if (!row) { add('UNEXPECTED_BINDING', { id: binding.id }); continue; }
    let input;
    try { input = JSON.parse(binding.raw); } catch { add('BINDING_MISMATCH', { id: row.id }); continue; }
    const expectedInput = { version: scope.fixed.version, proposal: { kind: row.kind, statement: scope.fixed.statement,
      basis: row.basis, validFrom: scope.fixed.validFrom, validTo: scope.fixed.validTo } };
    if (!equal(input, expectedInput) || binding.decision !== row.decision) add('BINDING_MISMATCH', { id: row.id });
  }
  for (const row of scope.cases) {
    if (bindingCounts.get(row.id) !== 1) add('BINDING_MULTIPLICITY', { id: row.id, observed: bindingCounts.get(row.id) ?? 0 });
  }
  return { status: issues.length ? 'DECLARED_SCOPE_REJECTED' : 'MATCHES_REVIEWED_FINITE_SCOPE', scope: scope.scope,
    expectedCases: scope.cases.length, observedTerminals: observed.cases.length, issues,
    claims: { projectInventoryCompleteness: 'UNVERIFIED', formalCoverage: 'UNVERIFIED',
      testBodyEquivalence: 'UNVERIFIED', existingStrictVerdict: 'UNCHANGED' } };
}
