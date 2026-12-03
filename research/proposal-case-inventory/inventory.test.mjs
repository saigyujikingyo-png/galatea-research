import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { readDeclaration, validateDeclaration, compareInventory } from './inventory.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const scope = readDeclaration(root);
const schema = JSON.parse(readFileSync(new URL('../../schemas/proposal-response.v1.schema.json', import.meta.url), 'utf8'));
const success = { status: 0, signal: null, error: null };
// Deliberately fabricated decoded records test the comparison, not production execution or completeness.
function fixture() {
  const names = [scope.ancestorNames, ...scope.cases.map(row => [...scope.ancestorNames, row.id])];
  return { observed: { entries: [scope.entry], cases: names.map(path => ({ entry: scope.entry,
    path: path.map(name => [name, scope.entry, 1, 1]), status: 'pass', terminal: 'test:pass', reason: null, failureType: null })) },
  bindings: scope.cases.map(row => ({ id: row.id, decision: row.decision, raw: JSON.stringify({ version: 1,
    proposal: { kind: row.kind, statement: 'synthetic contract case', basis: row.basis, validFrom: 0, validTo: 1 } }) })) };
}
const check = data => compareInventory(data.observed, data.bindings, scope, data.execution ?? success);
const rejects = (data, code) => {
  const result = check(data);
  assert.equal(result.status, 'DECLARED_SCOPE_REJECTED');
  assert.ok(result.issues.some(issue => issue.code === code), code);
};

test('exact finite declaration matches without upgrading broader claims', () => {
  const result = check(fixture());
  assert.equal(result.status, 'MATCHES_REVIEWED_FINITE_SCOPE');
  assert.equal(result.observedTerminals, 16);
  assert.equal(result.claims.projectInventoryCompleteness, 'UNVERIFIED');
  assert.equal(result.claims.testBodyEquivalence, 'UNVERIFIED');
  assert.equal(result.claims.existingStrictVerdict, 'UNCHANGED');
});
test('one omitted and another repeated is rejected even with the same total', () => {
  const data = fixture(); data.observed.cases[2] = structuredClone(data.observed.cases[1]);
  const result = check(data);
  assert.equal(result.status, 'DECLARED_SCOPE_REJECTED');
  assert.deepEqual(result.issues.filter(issue => issue.code === 'CASE_MULTIPLICITY').map(issue => issue.observed).sort(), [0, 2]);
});
test('same display names do not acquire parameter identity', () => {
  const data = fixture(); data.observed.cases[1].path[1][0] = 'same title';
  rejects(data, 'UNEXPECTED_CASE'); rejects(data, 'CASE_MULTIPLICITY');
});
test('moving a child to top level does not match its declared ancestry', () => {
  const data = fixture(); data.observed.cases[1].path.shift();
  rejects(data, 'UNEXPECTED_CASE'); rejects(data, 'CASE_MULTIPLICITY');
});
test('skip with empty reason, todo, and failure each violate pass-only disposition', () => {
  for (const status of ['skip', 'todo', 'fail']) {
    const data = fixture(); data.observed.cases[1].status = status;
    data.observed.cases[1].reason = status === 'fail' ? null : '';
    rejects(data, 'DISPOSITION_MISMATCH');
  }
});
test('an omitted whole entry and an unexpected entry are rejected', () => {
  const data = fixture(); data.observed.entries = []; data.observed.cases = []; data.bindings = [];
  rejects(data, 'ENTRY_MISMATCH'); rejects(data, 'CASE_MULTIPLICITY');
  const extra = fixture(); extra.observed.entries.push('unexpected.mjs'); rejects(extra, 'ENTRY_MISMATCH');
});
test('right id with different reported input or decision is rejected', () => {
  const data = fixture(); const input = JSON.parse(data.bindings[1].raw);
  input.proposal.basis = 'self_report'; data.bindings[1].raw = JSON.stringify(input);
  rejects(data, 'BINDING_MISMATCH');
  const decision = fixture(); decision.bindings[0].decision = 'reject'; rejects(decision, 'BINDING_MISMATCH');
});
test('one missing and one duplicate binding is rejected', () => {
  const data = fixture(); data.bindings[1] = structuredClone(data.bindings[0]); rejects(data, 'BINDING_MULTIPLICITY');
});
test('scope omission, repeated id, wrong parameter meaning or wrong decision fails preflight', () => {
  for (const edit of [s => s.cases.pop(), s => { s.cases[1] = structuredClone(s.cases[0]); },
    s => { s.cases[0].basis = 'observation'; }, s => { s.cases[0].decision = 'reject'; }]) {
    const modified = structuredClone(scope); edit(modified); assert.throws(() => validateDeclaration(modified, schema));
  }
});
test('nonzero exit, signal or spawn failure cannot be hidden by passing cases', () => {
  for (const execution of [{ ...success, status: 1 }, { ...success, signal: 'SIGTERM' }, { ...success, error: 'timeout' }]) {
    const data = fixture(); data.execution = execution; rejects(data, 'EXECUTION_REJECTED');
  }
});
