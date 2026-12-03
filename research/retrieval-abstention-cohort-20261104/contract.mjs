import assert from 'node:assert/strict';

export const LIMITS = Object.freeze({ documents: 32, panels: 32, queriesPerPanel: 16, identifier: 128, statementCodeUnits: 4096, queryCodeUnits: 256, deliveredItems: 4, deliveredBytes: 2048 });
export const STATES = Object.freeze(['RETURNED_EMPTY', 'RETURNED_NONEMPTY', 'BUDGET_BLOCKED', 'INPUT_OR_ALGORITHM_ERROR', 'AUTHORITY_REFUSED', 'NOT_RUN', 'UNKNOWN']);
export const CATEGORIES = Object.freeze(['single-support', 'conjunctive-support', 'missing-fact', 'withdrawn-source', 'near-neighbor-absent']);
export const LANGUAGES = Object.freeze(['en', 'zh', 'es']);
export const visibleBytes = documents => Buffer.byteLength(JSON.stringify(documents), 'utf8');
export function record(value, keys) {
  assert.ok(value !== null && typeof value === 'object' && !Array.isArray(value), 'Expected record');
  assert.ok([Object.prototype, null].includes(Object.getPrototypeOf(value)), 'Non-JSON prototype');
  const descriptors = Object.getOwnPropertyDescriptors(value);
  assert.deepEqual(Reflect.ownKeys(descriptors).sort(), [...keys].sort(), 'Unexpected record fields');
  assert.ok(Object.values(descriptors).every(descriptor => Object.hasOwn(descriptor, 'value')), 'Accessor field');
  return value;
}
export function text(value, maximum) {
  assert.equal(typeof value, 'string', 'Expected string');
  assert.ok(value.trim().length > 0 && value.length <= maximum && value.isWellFormed(), 'Invalid text bounds');
}
export function list(value, maximum) {
  assert.ok(Array.isArray(value) && value.length <= maximum, 'Invalid list bounds');
}
function unique(value, collection) {
  text(value, LIMITS.identifier); assert.equal(collection.has(value), false, 'Duplicate identifier'); collection.add(value);
}
export function validateCohort(cohort) {
  record(cohort, ['version', 'id', 'synthetic', 'panels']);
  assert.equal(cohort.version, 1); assert.equal(cohort.synthetic, true); text(cohort.id, LIMITS.identifier);
  list(cohort.panels, LIMITS.panels); assert.ok(cohort.panels.length > 0);
  const panels = new Map(), queries = new Map(), documentIds = new Set(), panelIds = new Set(), groups = new Map();
  for (const panel of cohort.panels) {
    record(panel, ['id', 'documents', 'tombstones', 'queries']); unique(panel.id, panelIds);
    list(panel.documents, LIMITS.documents); list(panel.tombstones, LIMITS.documents); list(panel.queries, LIMITS.queriesPerPanel);
    assert.ok(panel.queries.length > 0);
    const documents = new Map(), withdrawn = new Set();
    for (const document of [...panel.documents, ...panel.tombstones]) {
      const live = panel.documents.includes(document);
      record(document, live ? ['id', 'statement', 'sourceGroup'] : ['id', 'sourceGroup']);
      unique(document.id, documentIds); text(document.sourceGroup, LIMITS.identifier);
      assert.ok(!groups.has(document.sourceGroup) || groups.get(document.sourceGroup) === panel.id, 'Source group crosses panels');
      groups.set(document.sourceGroup, panel.id);
      if (live) {
        assert.equal(typeof document.statement, 'string');
        assert.ok(document.statement.length <= LIMITS.statementCodeUnits && document.statement.isWellFormed(), 'Invalid statement bounds');
        assert.ok(visibleBytes([document]) <= LIMITS.deliveredBytes, 'Individual source cannot fit');
        documents.set(document.id, document);
      } else withdrawn.add(document.id);
    }
    for (const query of panel.queries) {
      record(query, ['id', 'text']); text(query.id, LIMITS.identifier); text(query.text, LIMITS.queryCodeUnits);
      assert.equal(queries.has(query.id), false, 'Duplicate query');
      queries.set(query.id, { panelId: panel.id, query, documents, withdrawn });
    }
    panels.set(panel.id, panel);
  }
  return { panels, queries, documentIds, sourceGroups: new Set(groups.keys()) };
}
export function validateGold(cohort, gold) {
  const index = validateCohort(cohort);
  record(gold, ['version', 'cohortId', 'labels']); assert.equal(gold.version, 1); assert.equal(gold.cohortId, cohort.id);
  list(gold.labels, LIMITS.panels * LIMITS.queriesPerPanel); assert.equal(gold.labels.length, index.queries.size);
  const labels = new Map();
  for (const label of gold.labels) {
    record(label, ['queryId', 'panelId', 'category', 'language', 'answerable', 'sufficientSets', 'rationale']);
    assert.equal(labels.has(label.queryId), false, 'Duplicate gold');
    const query = index.queries.get(label.queryId); assert.ok(query, 'Gold references unknown query');
    assert.equal(query.panelId, label.panelId); assert.ok(CATEGORIES.includes(label.category)); assert.ok(LANGUAGES.includes(label.language));
    assert.equal(typeof label.answerable, 'boolean'); list(label.sufficientSets, 16); text(label.rationale, 2048);
    assert.equal(label.answerable, label.sufficientSets.length > 0);
    assert.equal(label.answerable, ['single-support', 'conjunctive-support'].includes(label.category));
    if (label.category === 'withdrawn-source') assert.ok(query.withdrawn.size > 0, 'Withdrawal category without tombstone');
    const alternatives = new Set(); let fits = false;
    for (const support of label.sufficientSets) {
      list(support, LIMITS.documents); assert.ok(support.length > 0); assert.equal(new Set(support).size, support.length);
      if (label.category === 'single-support') assert.equal(support.length, 1);
      if (label.category === 'conjunctive-support') assert.ok(support.length >= 2);
      assert.ok(support.every(identifier => query.documents.has(identifier)), 'Support outside current panel');
      assert.ok(support.every(identifier => query.documents.get(identifier).statement.trim().length > 0), 'Blank source cannot support gold');
      const canonical = JSON.stringify([...support].sort()); assert.equal(alternatives.has(canonical), false, 'Duplicate support set'); alternatives.add(canonical);
      if (support.length <= LIMITS.deliveredItems && visibleBytes(support.map(identifier => query.documents.get(identifier))) <= LIMITS.deliveredBytes) fits = true;
    }
    for (const support of label.sufficientSets) for (const other of label.sufficientSets) {
      if (support !== other) assert.equal(other.every(identifier => support.includes(identifier)), false, 'Nonminimal support superset');
    }
    if (label.answerable) assert.equal(fits, true, 'No deliverable sufficient set');
    labels.set(label.queryId, label);
  }
  return { ...index, labels };
}
export function assertDisjoint(left, right) {
  const first = validateCohort(left), second = validateCohort(right);
  assert.notEqual(left.id, right.id);
  for (const field of ['documentIds', 'sourceGroups']) for (const identifier of first[field]) assert.equal(second[field].has(identifier), false, 'Split identity overlap');
  for (const identifier of first.queries.keys()) assert.equal(second.queries.has(identifier), false, 'Split query ID overlap');
  for (const identifier of first.panels.keys()) assert.equal(second.panels.has(identifier), false, 'Split panel overlap');
  const canonical = value => value.normalize('NFKC').toLowerCase().replace(/\s+/gu, ' ').trim();
  const strings = cohort => new Set(cohort.panels.flatMap(panel => [...panel.documents.map(document => canonical(document.statement)), ...panel.queries.map(query => canonical(query.text))]));
  const secondStrings = strings(right);
  for (const value of strings(left)) assert.equal(secondStrings.has(value), false, 'Split normalized text overlap');
}
