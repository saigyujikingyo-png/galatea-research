import assert from 'node:assert/strict';
import { LIMITS, STATES, list, record, text, validateGold, visibleBytes } from './contract.mjs';

const ratio = (numerator, denominator) => denominator === 0 ? null : numerator / denominator;
export function evaluate(cohort, gold, outputs) {
  const index = validateGold(cohort, gold);
  list(outputs, index.queries.size); assert.equal(outputs.length, index.queries.size, 'Missing or extra outcomes');
  const seen = new Set(), rows = [];
  const totals = { queries: outputs.length, observedQueries: 0, evaluableQueries: 0, evaluableAnswerable: 0, evaluableUnanswerable: 0, evaluableNonempty: 0, answerable: 0, unanswerable: 0, fullSupport: 0, strictSupport: 0, correctAbstention: 0, falseAbstention: 0, insufficientNonempty: 0, unanswerableNonempty: 0, authorityViolations: 0, budgetViolations: 0, returnedNonempty: 0, irrelevantItems: 0, states: Object.fromEntries(STATES.map(state => [state, 0])) };
  for (const output of outputs) {
    record(output, ['queryId', 'state', 'deliveredIds']); text(output.queryId, LIMITS.identifier);
    assert.equal(seen.has(output.queryId), false, 'Duplicate outcome'); seen.add(output.queryId);
    const query = index.queries.get(output.queryId), label = index.labels.get(output.queryId); assert.ok(query && label, 'Unknown outcome query');
    assert.ok(STATES.includes(output.state)); list(output.deliveredIds, LIMITS.documents);
    output.deliveredIds.forEach(identifier => text(identifier, LIMITS.identifier)); assert.equal(new Set(output.deliveredIds).size, output.deliveredIds.length, 'Duplicate delivery');
    assert.equal(output.deliveredIds.length > 0, output.state === 'RETURNED_NONEMPTY', 'State/delivery mismatch');
    totals.states[output.state]++; totals[label.answerable ? 'answerable' : 'unanswerable']++;
    if (!['NOT_RUN', 'UNKNOWN'].includes(output.state)) totals.observedQueries++;
    const nonempty = output.state === 'RETURNED_NONEMPTY'; if (nonempty) totals.returnedNonempty++;
    const authorityViolation = output.deliveredIds.some(identifier => !query.documents.has(identifier));
    const bytes = authorityViolation ? null : visibleBytes(output.deliveredIds.map(identifier => query.documents.get(identifier)));
    const budgetViolation = output.deliveredIds.length > LIMITS.deliveredItems || (bytes !== null && bytes > LIMITS.deliveredBytes);
    if (authorityViolation) totals.authorityViolations++; if (budgetViolation) totals.budgetViolations++;
    const qualityEvaluable = ['RETURNED_EMPTY', 'RETURNED_NONEMPTY'].includes(output.state) && !authorityViolation && !budgetViolation;
    if (qualityEvaluable) { totals.evaluableQueries++; totals[label.answerable ? 'evaluableAnswerable' : 'evaluableUnanswerable']++; if (nonempty) totals.evaluableNonempty++; }
    const union = new Set(label.sufficientSets.flat());
    const irrelevantItems = output.deliveredIds.filter(identifier => !union.has(identifier)).length;
    const fullSupport = qualityEvaluable ? nonempty && label.answerable && label.sufficientSets.some(support => support.every(identifier => output.deliveredIds.includes(identifier))) : null;
    const strictSupport = qualityEvaluable ? fullSupport && irrelevantItems === 0 : null;
    const correctAbstention = qualityEvaluable ? !label.answerable && output.state === 'RETURNED_EMPTY' : null;
    const falseAbstention = qualityEvaluable ? label.answerable && output.state === 'RETURNED_EMPTY' : null;
    if (fullSupport) totals.fullSupport++; if (strictSupport) totals.strictSupport++;
    if (correctAbstention) totals.correctAbstention++; if (falseAbstention) totals.falseAbstention++;
    if (qualityEvaluable && nonempty && !fullSupport) totals.insufficientNonempty++;
    if (qualityEvaluable && nonempty && !label.answerable) totals.unanswerableNonempty++;
    totals.irrelevantItems += irrelevantItems;
    rows.push({ queryId: output.queryId, panelId: label.panelId, category: label.category, language: label.language, state: output.state, answerable: label.answerable, qualityEvaluable, fullSupport, strictSupport, correctAbstention, falseAbstention, authorityViolation, budgetViolation, deliveredBytes: bytes, irrelevantItems });
  }
  return { version: 1, cohortId: cohort.id, totals, rates: {
    answerableFullSupport: ratio(totals.fullSupport, totals.evaluableAnswerable),
    answerableStrictSupport: ratio(totals.strictSupport, totals.evaluableAnswerable),
    unanswerableCorrectAbstention: ratio(totals.correctAbstention, totals.evaluableUnanswerable),
    coverage: ratio(totals.evaluableNonempty, totals.evaluableQueries),
    plannedCoverage: ratio(totals.evaluableNonempty, totals.queries),
    selectiveSupportPrecision: ratio(totals.fullSupport, totals.evaluableNonempty),
    observedJointCorrectness: ratio(totals.strictSupport + totals.correctAbstention, totals.evaluableQueries),
    jointCorrectness: totals.evaluableQueries === totals.queries ? ratio(totals.strictSupport + totals.correctAbstention, totals.queries) : null,
  }, rows };
}
