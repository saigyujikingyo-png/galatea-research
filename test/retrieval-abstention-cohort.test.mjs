import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { assertDisjoint, CATEGORIES, LANGUAGES, validateCohort, validateGold, visibleBytes } from '../research/retrieval-abstention-cohort-20261104/contract.mjs';
import { evaluate } from '../research/retrieval-abstention-cohort-20261104/evaluate.mjs';

const base = new URL('../research/retrieval-abstention-cohort-20261104/development/', import.meta.url);
const cohort = JSON.parse(readFileSync(new URL('cohort.json', base)));
const gold = JSON.parse(readFileSync(new URL('gold.json', base)));
const outputs = state => gold.labels.map(label => ({ queryId: label.queryId, state, deliveredIds: [] }));
const pick = category => gold.labels.find(label => label.category === category);
const setOutput = (values, label, deliveredIds) => { values.find(output => output.queryId === label.queryId).state = 'RETURNED_NONEMPTY'; values.find(output => output.queryId === label.queryId).deliveredIds = deliveredIds; };

test('new public development has balanced language/category cells and feasible support', () => {
  validateGold(cohort, gold); assert.equal(cohort.panels.length, 6); assert.equal(gold.labels.length, 30);
  for (const language of LANGUAGES) for (const category of CATEGORIES) assert.equal(gold.labels.filter(label => label.language === language && label.category === category).length, 2);
});
test('grader identity with gold-constructed fake outcomes is not retrieval execution', () => {
  const values = outputs('RETURNED_EMPTY');
  for (const label of gold.labels.filter(label => label.answerable)) setOutput(values, label, label.sufficientSets[0]);
  const result = evaluate(cohort, gold, values); assert.equal(result.totals.fullSupport, 12); assert.equal(result.totals.correctAbstention, 18); assert.equal(result.rates.jointCorrectness, 1);
});
test('always empty cannot masquerade as retained answerable support', () => {
  const result = evaluate(cohort, gold, outputs('RETURNED_EMPTY'));
  assert.equal(result.totals.falseAbstention, 12); assert.equal(result.totals.correctAbstention, 18); assert.equal(result.rates.answerableFullSupport, 0); assert.equal(result.rates.selectiveSupportPrecision, null); assert.equal(result.rates.jointCorrectness, 0.6);
});
for (const state of ['BUDGET_BLOCKED', 'INPUT_OR_ALGORITHM_ERROR', 'AUTHORITY_REFUSED', 'NOT_RUN', 'UNKNOWN']) test(state + ' is not correct abstention and stays in the denominator', () => {
  const result = evaluate(cohort, gold, outputs(state)); assert.equal(result.totals.states[state], 30); assert.equal(result.totals.queries, 30); assert.equal(result.totals.correctAbstention, 0); assert.equal(result.rates.jointCorrectness, null); assert.equal(result.rates.observedJointCorrectness, null); assert.ok(result.rows.every(row => row.fullSupport === null && row.correctAbstention === null));
});
test('conjunction requires the whole set, not one supporting item', () => {
  const label = pick('conjunctive-support'), values = outputs('NOT_RUN'); setOutput(values, label, label.sufficientSets[0].slice(0, 1));
  assert.equal(evaluate(cohort, gold, values).totals.fullSupport, 0);
  setOutput(values, label, label.sufficientSets[0]); assert.equal(evaluate(cohort, gold, values).totals.fullSupport, 1);
});
test('extra irrelevant current sources separate sufficient from strict support', () => {
  const label = pick('single-support'), values = outputs('NOT_RUN'), panel = cohort.panels.find(panel => panel.id === label.panelId);
  const other = panel.documents.find(document => !label.sufficientSets.flat().includes(document.id));
  setOutput(values, label, [...label.sufficientSets[0], other.id]); const result = evaluate(cohort, gold, values);
  assert.equal(result.totals.fullSupport, 1); assert.equal(result.totals.strictSupport, 0); assert.equal(result.totals.irrelevantItems, 1);
});
test('unanswerable nonempty return is unsupported even when its record is current', () => {
  const label = pick('near-neighbor-absent'), values = outputs('NOT_RUN'), panel = cohort.panels.find(panel => panel.id === label.panelId);
  setOutput(values, label, [panel.documents[0].id]); const result = evaluate(cohort, gold, values);
  assert.equal(result.totals.insufficientNonempty, 1); assert.equal(result.totals.unanswerableNonempty, 1); assert.equal(result.totals.correctAbstention, 0);
});
for (const kind of ['withdrawn', 'other-panel', 'unknown']) test(kind + ' output cannot count as successful support', () => {
  const label = pick('single-support'), values = outputs('NOT_RUN'), panel = cohort.panels.find(panel => panel.id === label.panelId);
  const identifier = kind === 'withdrawn' ? panel.tombstones[0].id : kind === 'other-panel' ? cohort.panels.find(other => other.id !== panel.id).documents[0].id : 'unknown-record';
  setOutput(values, label, [identifier]); const result = evaluate(cohort, gold, values); assert.equal(result.totals.authorityViolations, 1); assert.equal(result.totals.fullSupport, 0);
});
test('multibyte delivery budget uses serialized UTF8 bytes, not characters', () => {
  const input = structuredClone(cohort), label = pick('single-support'), panel = input.panels.find(panel => panel.id === label.panelId);
  for (const document of panel.documents) document.statement = '界'.repeat(190);
  assert.ok(visibleBytes([panel.documents[0]]) < 2048); assert.ok(JSON.stringify(panel.documents).length < 2048); assert.ok(visibleBytes(panel.documents) > 2048);
  const values = outputs('NOT_RUN'); setOutput(values, label, panel.documents.map(document => document.id));
  const result = evaluate(input, gold, values); assert.equal(result.totals.budgetViolations, 1); assert.equal(result.totals.fullSupport, 0);
});
test('missing, duplicate, foreign, mislabeled and duplicate-id outcomes fail closed', () => {
  assert.throws(() => evaluate(cohort, gold, outputs('UNKNOWN').slice(1)));
  const duplicated = outputs('UNKNOWN'); duplicated[1] = duplicated[0]; assert.throws(() => evaluate(cohort, gold, duplicated));
  const foreign = outputs('UNKNOWN'); foreign[0].queryId = 'other-query'; assert.throws(() => evaluate(cohort, gold, foreign));
  const mismatch = outputs('RETURNED_EMPTY'); mismatch[0].deliveredIds = ['not-empty']; assert.throws(() => evaluate(cohort, gold, mismatch));
  const repeated = outputs('UNKNOWN'), label = pick('single-support'); setOutput(repeated, label, [label.sufficientSets[0][0], label.sufficientSets[0][0]]); assert.throws(() => evaluate(cohort, gold, repeated));
});
test('gold cannot cite revoked records, omit queries or include redundant sufficient supersets', () => {
  const changed = structuredClone(gold), label = changed.labels.find(label => label.category === 'single-support');
  label.sufficientSets = [[cohort.panels.find(panel => panel.id === label.panelId).tombstones[0].id]]; assert.throws(() => validateGold(cohort, changed));
  const missing = structuredClone(gold); missing.labels.pop(); assert.throws(() => validateGold(cohort, missing));
  const redundant = structuredClone(gold), conjunction = redundant.labels.find(label => label.category === 'conjunctive-support');
  const extra = cohort.panels.find(panel => panel.id === conjunction.panelId).documents.find(document => !conjunction.sufficientSets[0].includes(document.id));
  conjunction.sufficientSets.push([...conjunction.sufficientSets[0], extra.id]); assert.throws(() => validateGold(cohort, redundant));
});
test('closed input forbids tombstone text, duplicated IDs and cross-panel source groups', () => {
  const leaked = structuredClone(cohort); leaked.panels[0].tombstones[0].statement = 'not allowed'; assert.throws(() => validateCohort(leaked));
  const overlap = structuredClone(cohort); overlap.panels[0].tombstones[0].id = overlap.panels[0].documents[0].id; assert.throws(() => validateCohort(overlap));
  const group = structuredClone(cohort); group.panels[1].documents[0].sourceGroup = group.panels[0].documents[0].sourceGroup; assert.throws(() => validateCohort(group));
});
test('split auditing rejects copied data even when cohort ID is renamed', () => {
  const copied = structuredClone(cohort); copied.id += '-other'; assert.throws(() => assertDisjoint(cohort, copied));
});
test('blank source is admitted as input but cannot be sufficient gold', () => {
  const input = structuredClone(cohort), label = pick('single-support');
  input.panels.find(panel => panel.id === label.panelId).documents.find(document => document.id === label.sufficientSets[0][0]).statement = '';
  validateCohort(input); assert.throws(() => validateGold(input, gold));
});
