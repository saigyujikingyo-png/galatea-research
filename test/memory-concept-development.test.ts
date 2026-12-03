import test from 'node:test';
import assert from 'node:assert/strict';
import { bindConceptDevelopment, compareLogicalFacts, developmentSha256, DEVELOPMENT_SELECTION,
  generateConceptDevelopment, renderDevelopmentClause } from '../scripts/memory-concept-development.ts';
import type { ConceptDevelopmentPlan, LogicalFact } from '../scripts/memory-concept-development.ts';
import { decodeConceptRoster, decodeConceptTargets } from '../scripts/memory-concept-eval.ts';
import type { ConceptCaptureOutcome } from '../scripts/memory-concept-eval.ts';
import type { FactSpan } from '../src/memory-fact-concepts.ts';

// Pure source/span projection fixtures. No capture, tokenizer, encoding, derive, or fitter is invoked.
const AS_OF = 2524608000000;
const generated = generateConceptDevelopment({ asOf: AS_OF });
const plan = generated.plan;
function metadata(split: 'fit' | 'calibration', alternativeSpans = false) {
  const roster = plan.rosters[split];
  return { indexSha256: developmentSha256('pure-metadata-fixture/' + split), mode: 'SYNTHETIC_TEST_ONLY' as const,
    cohort: split, asOf: AS_OF, sourceCommit: '0'.repeat(40), roster,
    outcomes: roster.rows.map(({ memory }) => ({ memoryId: memory.memoryId, status: 'COMPLETE' as ConceptCaptureOutcome['status'], reason: null, batch: 0 })),
    rows: roster.rows.map(({ memory }) => {
      const anchors = plan.anchors.filter(a => a.memoryId === memory.memoryId);
      const selected = (s: readonly { span: FactSpan }[]) => s[alternativeSpans ? s.length - 1 : 0]!.span;
      return { memoryId: memory.memoryId, revision: memory.revision,
        facts: anchors.filter(a => a.kind === 'fact').map((a, i) => ({ id: 'actual-f-' + i, span: selected(a.spans) })),
        mentions: anchors.filter(a => a.kind === 'mention').map((a, i) => ({ id: 'actual-m-' + i, span: selected(a.spans), context: selected(a.contexts) })) };
    }) };
}
const atom = (rest: Partial<LogicalFact> = {}): LogicalFact => ({ subject: 'independent-probe', predicate: 'capacity',
  value: { kind: 'quantity', numerator: '1', denominator: '1', unit: 'L' }, polarity: 'positive', modality: 'asserted', time: null, quantification: 'one', functional: true, ...rest });
const anchorsById = new Map(plan.anchors.map(a => [a.id, a]));
const labelView = (targets: ReturnType<typeof bindConceptDevelopment>['targets']) => ({
  fit: targets.entityPairs.fit.map(p => [p.targetId, p.sameEntity]), calibration: targets.entityPairs.calibration.map(p => [p.targetId, p.sameEntity]),
  queries: targets.conceptCalibration.map(q => [q.targetId, q.expectedConcept, q.candidates.map(c => c.concept)]),
});

test('finite package has exact rosters, opaque interleaved batches and fixed source budgets', () => {
  assert.equal(plan.declaration.length, 36);
  assert.deepEqual(DEVELOPMENT_SELECTION.seeds, { fit: 0xC0611001, calibration: 0xC0611002 });
  assert.deepEqual(generateConceptDevelopment({ asOf: AS_OF }), generated);
  for (const split of ['fit', 'calibration'] as const) {
    const rows = plan.rosters[split].rows;
    assert.equal(rows.length, split === 'fit' ? 288 : 144);
    assert.deepEqual(decodeConceptRoster(rows, split), plan.rosters[split]);
    for (let i = 0; i < rows.length; i += 4) assert.equal(new Set(rows.slice(i, i + 4).map(r => r.family)).size, 4);
    for (const { memory } of rows) {
      assert.equal(memory.revision, 1); assert.equal(memory.revoked, false); assert.equal(memory.validTo, null);
      assert.ok(memory.observedAt < AS_OF && memory.validFrom! < AS_OF);
      assert.ok(memory.originalText.length <= 256 && Buffer.byteLength(memory.originalText) <= 768);
      assert.match(memory.memoryId, /^dm[12]-\d{6}$/u);
      assert.match(memory.rootEventRefs[0]!.id, /^publication-[a-f0-9]{24}$/u);
      const declared = plan.memories.find(m => m.memoryId === memory.memoryId)!;
      assert.equal(declared.sourceUtf8Sha256, developmentSha256(memory.originalText));
      assert.ok(declared.expectedFacts.length + declared.supplementaryFacts.length <= 4);
      assert.ok(plan.anchors.filter(a => a.memoryId === memory.memoryId && a.kind === 'mention').length + declared.supplementaryMentions.length <= 4);
    }
  }
  assert.equal(plan.selection.actualNativeTokens, 'NOT_MEASURED'); assert.equal(plan.selection.additionalModelCalls, 0);
  assert.equal(plan.selection.ceilings.fit.rawCalls, 72); assert.equal(plan.selection.ceilings.calibration.rawCalls, 36);
  assert.throws(() => generateConceptDevelopment({ asOf: NaN }), /AS_OF/u);
});

test('literal rational probes distinguish equivalent units, nearby values, time, modality and UNKNOWN', () => {
  const litre = atom(), millilitres = atom({ value: { kind: 'quantity', numerator: '1000', denominator: '1', unit: 'mL' } });
  assert.equal(compareLogicalFacts(litre, millilitres), 'EQUIVALENT');
  assert.equal(compareLogicalFacts(litre, atom({ value: { kind: 'quantity', numerator: '1001', denominator: '1', unit: 'mL' } })), 'CONFLICT');
  assert.equal(compareLogicalFacts(atom({ functional: false }), atom({ functional: false, value: { kind: 'symbol', value: 'second-nonexclusive-value' } })), 'DISTINCT_NON_CONFLICT');
  assert.equal(compareLogicalFacts(litre, atom({ polarity: 'negative' })), 'CONFLICT');
  assert.equal(compareLogicalFacts(litre, atom({ modality: 'uncertain' })), 'DISTINCT_NON_CONFLICT');
  assert.equal(compareLogicalFacts(litre, atom({ time: '2050-01-01T00:00:00Z' })), 'DISTINCT_NON_CONFLICT');
  assert.equal(compareLogicalFacts(litre, atom({ predicate: 'photographed' })), 'DISTINCT_NON_CONFLICT');
  assert.equal(compareLogicalFacts(litre, atom({ subject: null })), 'UNKNOWN');
  const mass = atom({ value: { kind: 'quantity', numerator: '17', denominator: '10', unit: 'kg' } });
  assert.equal(compareLogicalFacts(mass, atom({ value: { kind: 'quantity', numerator: '1700', denominator: '1', unit: 'g' } })), 'EQUIVALENT');
  const light = atom({ value: { kind: 'quantity', numerator: '2', denominator: '1', unit: 'klx' } });
  assert.equal(compareLogicalFacts(light, atom({ value: { kind: 'quantity', numerator: '2000', denominator: '1', unit: 'lx' } })), 'EQUIVALENT');
});

test('36 authored worlds have isolated content pools and counterfactual dimensions', () => {
  const groups = new Map<string, number>();
  for (const card of plan.declaration) {
    const key = card.split + ':' + card.phenomenon; groups.set(key, (groups.get(key) ?? 0) + 1);
    assert.equal(card.a.length, 3); assert.equal(card.b.length, 3); assert.equal(card.ap.length, 3);
    if (card.p && card.prime) {
      const changes = Object.keys(card.p).filter(k => JSON.stringify(card.p![k as keyof LogicalFact]) !== JSON.stringify(card.prime![k as keyof LogicalFact]));
      assert.deepEqual(changes, [card.changedDimension]);
      if (card.changedDimension === 'time' || card.changedDimension === 'predicate' || card.changedDimension === 'modality') assert.equal(compareLogicalFacts(card.p, card.prime), 'DISTINCT_NON_CONFLICT');
      if (card.abFacts) { assert.equal(compareLogicalFacts(card.p, card.abFacts[0]), 'EQUIVALENT'); assert.equal(compareLogicalFacts(card.q!, card.abFacts[1]), 'EQUIVALENT'); }
    }
  }
  for (const [key, count] of groups) assert.equal(count, key.startsWith('fit:') ? 3 : /:(aliases|quantities|modality|time)$/u.test(key) ? 2 : 1);
  assert.equal(groups.size, 16);
  const content = (split: string) => plan.declaration.filter(c => c.split === split).flatMap(c => [
    ...c.entities.flatMap(e => [...e.names, ...e.aliases, e.id]),
    ...[c.p, c.q, c.prime, ...(c.abFacts ?? [])].flatMap(f => f ? [f.predicate, JSON.stringify(f.value), ...(f.time ? [f.time] : [])] : []),
  ]);
  const fit = new Set(content('fit')); assert.deepEqual(content('calibration').filter(v => fit.has(v)), []);
  assert.match(plan.declaration.find(c => c.id === 'camera-work')!.a[1], /repaired the bronze camera/u);
  assert.match(plan.declaration.find(c => c.id === 'sculpture-record')!.ap[2], /保険を掛けた/u);
});

test('every family retains 15 primary anchors and all 105 independently labelled entity pairs', () => {
  for (const card of plan.declaration) {
    const anchors = plan.anchors.filter(a => a.family === card.id && a.kind === 'mention');
    assert.equal(anchors.length, 15); assert.equal(anchors.filter(a => a.entity === card.entities[0].id).length, 9);
    assert.equal(anchors.filter(a => a.entity === card.entities[1].id).length, 6);
    const pairs = plan.entityPairs[card.split].filter(p => p.family === card.id);
    assert.equal(pairs.length, 105); assert.equal(pairs.filter(p => p.sameEntity).length, 51);
    assert.equal(pairs.filter(p => !p.sameEntity).length, 54);
    for (const sameLanguage of [true, false]) {
      const selected = pairs.filter(p => (anchorsById.get(p.left)!.language === anchorsById.get(p.right)!.language) === sameLanguage);
      assert.equal(selected.filter(p => p.sameEntity).length, sameLanguage ? 12 : 39);
      assert.equal(selected.filter(p => !p.sameEntity).length, sameLanguage ? 18 : 36);
    }
  }
  assert.equal(plan.entityPairs.fit.filter(p => p.sameEntity).length, 1224); assert.equal(plan.entityPairs.calibration.filter(p => p.sameEntity).length, 612);
  const homonyms = plan.anchors.filter(a => a.family === 'club-badges' && a.kind === 'mention' && a.variant === 'AB' && a.language === 'zh');
  assert.equal(homonyms.length, 2); assert.notDeepEqual(homonyms[0]!.spans[0]!.span, homonyms[1]!.spans[0]!.span);
  const source = plan.rosters.fit.rows.find(r => r.memory.memoryId === homonyms[0]!.memoryId)!.memory.originalText;
  assert.equal(source.slice(...homonyms[0]!.spans[0]!.span), source.slice(...homonyms[1]!.spans[0]!.span));
  assert.equal(plan.entityPairs.fit.find(p => [p.left, p.right].every(id => homonyms.some(a => a.id === id)))!.sameEntity, false);
});

test('143 concept queries retain two fixed Chinese prototypes, 110 positives and 33 nulls', () => {
  assert.equal(plan.conceptCalibration.length, 143);
  assert.equal(plan.conceptCalibration.filter(q => q.expectedConcept !== null).length, 110);
  assert.equal(new Set(plan.conceptCalibration.map(q => q.query)).size, 143);
  for (const family of new Set(plan.conceptCalibration.map(q => q.family))) {
    const queries = plan.conceptCalibration.filter(q => q.family === family);
    assert.equal(queries.length, 13); assert.equal(queries.filter(q => q.expectedConcept === null).length, 3);
    const prototypes = queries[0]!.candidates;
    assert.equal(prototypes.length, 2);
    assert.deepEqual(prototypes.map(c => anchorsById.get(c.anchor)!.variant), ['A', 'B']);
    assert.ok(prototypes.every(c => anchorsById.get(c.anchor)!.language === 'zh'));
    for (const q of queries) { assert.deepEqual(q.candidates, prototypes); assert.ok(q.candidates.every(c => c.anchor !== q.query)); assert.equal(q.expectedConcept === null, anchorsById.get(q.query)!.variant === 'AP'); }
  }
});

test('segmented UTF-16 anchors survive repeated literal names and astral characters', () => {
  const r = renderDevelopmentClause('🚋秋野提到{0}。', '{0}', { qualifier: '围棋社的', name: '秋野' }, 7);
  assert.deepEqual(r.name, [17, 19]);
  assert.equal(r.text.slice(r.name[0] - 7, r.name[1] - 7), '秋野');
  assert.notEqual(r.name[0] - 7, r.text.indexOf('秋野'));
  for (const a of plan.anchors) {
    const source = plan.rosters[a.split].rows.find(row => row.memory.memoryId === a.memoryId)!.memory.originalText;
    for (const slice of [...a.spans, ...a.contexts]) {
      assert.ok(slice.span[0] < slice.span[1]); assert.equal(developmentSha256(source.slice(...slice.span)), slice.sha256);
      assert.equal(Buffer.from(source.slice(...slice.span)).toString(), source.slice(...slice.span));
    }
    if (a.kind === 'fact' && a.variant === 'AB') assert.ok(a.spans.every(s => s.span[1] - s.span[0] < source.length));
  }
});

test('no-assertion worlds stay in the full roster and ambiguous pronouns stay UNKNOWN', () => {
  const none = plan.declaration.filter(c => c.phenomenon === 'no-assertion');
  assert.equal(none.length, 4);
  for (const card of none) {
    const rows = plan.rosters[card.split].rows.filter(r => r.family === card.id);
    assert.equal(rows.length, 12);
    assert.equal(plan.anchors.filter(a => a.family === card.id && a.kind === 'mention').length, 15);
    assert.equal(plan.anchors.filter(a => a.family === card.id && a.kind === 'fact').length, 0);
    assert.equal(plan.conceptCalibration.filter(q => q.family === card.id).length, 0);
    for (const r of rows) assert.deepEqual(plan.memories.find(m => m.memoryId === r.memory.memoryId)!.expectedFacts, []);
  }
  const ambiguous = plan.memories.filter(m => m.supplementaryMentions.length > 0);
  assert.equal(ambiguous.length, 12);
  for (const m of ambiguous) {
    assert.equal(m.expectedFacts.length, 2); assert.equal(m.supplementaryFacts.length, 1);
    assert.equal(m.supplementaryMentions[0]!.truth, 'UNKNOWN');
    assert.equal(compareLogicalFacts(m.supplementaryFacts[0]!, m.expectedFacts[0]!), 'UNKNOWN');
  }
});

test('exact metadata IDs and approved alternative spans bind all original targets', () => {
  const fit = metadata('fit', true), cal = metadata('calibration', true);
  const bound = bindConceptDevelopment(plan, fit, cal);
  assert.deepEqual(bound.coverage, { anchors: { total: 1020, matched: 1020, unmatched: 0 }, entityFit: { total: 2520, matched: 2520, unmatched: 0 },
    entityCalibration: { total: 1260, matched: 1260, unmatched: 0 }, conceptCalibration: { total: 143, matched: 143, unmatched: 0 } });
  assert.deepEqual(decodeConceptTargets(bound.targets), bound.targets);
  const refs = bound.targets.entityPairs.fit.flatMap(p => [p.left, p.right]);
  for (const ref of refs.slice(0, 30)) {
    const row = fit.rows.find(r => r.memoryId === ref.memoryId)!, actual = row.mentions.find(m => m.id === ref.itemId)!;
    const text = fit.roster.rows.find(r => r.memory.memoryId === ref.memoryId)!.memory.originalText;
    assert.deepEqual(ref.span, actual.span); assert.equal(ref.passageSha256, developmentSha256(text.slice(...actual.context)));
  }
  for (const query of bound.targets.conceptCalibration) {
    const actual = cal.rows.find(r => r.memoryId === query.query.memoryId)!.facts.find(f => f.id === query.query.itemId)!;
    const text = cal.roster.rows.find(r => r.memory.memoryId === query.query.memoryId)!.memory.originalText;
    assert.equal(query.query.passageSha256, developmentSha256(text.slice(...actual.span)));
  }
});

test('multiple exact matches and noninjective item IDs remain unmatched without tie repair', () => {
  const fit = metadata('fit'), cal = metadata('calibration');
  const anchor = plan.anchors.find(a => a.split === 'fit' && a.family === 'staff-register' && a.variant === 'A' && a.language === 'zh' && a.kind === 'mention')!;
  const row = fit.rows.find(r => r.memoryId === anchor.memoryId)!;
  row.mentions.push({ ...row.mentions[0]!, id: 'another-exact-match' });
  const ambiguous = bindConceptDevelopment(plan, fit, cal);
  assert.equal(ambiguous.coverage.anchors.unmatched, 1); assert.equal(ambiguous.coverage.entityFit.unmatched, 14);
  const ambiguousRefs = ambiguous.targets.entityPairs.fit.flatMap(p => [p.left, p.right]).filter(r => r.memoryId === anchor.memoryId);
  assert.ok(ambiguousRefs.every(r => r.itemId.startsWith('__unmatched_')));
  const colliding = metadata('fit');
  const ab = plan.anchors.find(a => a.split === 'fit' && a.family === 'club-badges' && a.variant === 'AB' && a.language === 'zh' && a.kind === 'mention')!;
  const two = colliding.rows.find(r => r.memoryId === ab.memoryId)!; two.mentions[1]!.id = two.mentions[0]!.id;
  const collision = bindConceptDevelopment(plan, colliding, cal);
  assert.equal(collision.coverage.anchors.unmatched, 2); assert.equal(collision.coverage.entityFit.unmatched, 27);
  assert.deepEqual(labelView(collision.targets), labelView(ambiguous.targets));
});

test('all unavailable captures preserve complete denominators and legal distinct placeholder references', () => {
  const fit = metadata('fit'), cal = metadata('calibration');
  for (const capture of [fit, cal]) {
    capture.rows.forEach(row => { row.facts = []; row.mentions = []; });
    capture.outcomes.forEach(outcome => { outcome.status = 'UNKNOWN'; });
  }
  const bound = bindConceptDevelopment(plan, fit, cal);
  assert.equal(bound.coverage.anchors.unmatched, 1020); assert.equal(bound.coverage.entityFit.unmatched, 2520);
  assert.equal(bound.coverage.entityCalibration.unmatched, 1260); assert.equal(bound.coverage.conceptCalibration.unmatched, 143);
  assert.equal(bound.targets.entityPairs.fit.length, 2520); assert.equal(bound.targets.entityPairs.calibration.length, 1260);
  assert.equal(bound.targets.conceptCalibration.length, 143);
  assert.equal(bound.targets.conceptCalibration.filter(q => q.expectedConcept === null).length, 33);
  const refs = [...bound.targets.entityPairs.fit, ...bound.targets.entityPairs.calibration].flatMap(p => [p.left, p.right]);
  for (const ref of refs) { assert.equal(ref.itemId, '__unmatched_0'); assert.ok(ref.span[1] > ref.span[0]); assert.match(ref.passageSha256, /^[a-f0-9]{64}$/u); }
  assert.deepEqual(decodeConceptTargets(bound.targets), bound.targets);
});

test('one absent fixed prototype makes all 13 family queries unmatched with candidates untouched', () => {
  const fit = metadata('fit'), cal = metadata('calibration');
  const family = 'sample-mass', before = bindConceptDevelopment(plan, fit, cal);
  const prototype = plan.conceptCalibration.find(q => q.family === family)!.candidates[0]!, anchor = anchorsById.get(prototype.anchor)!;
  cal.rows.find(r => r.memoryId === anchor.memoryId)!.facts = [];
  const after = bindConceptDevelopment(plan, fit, cal);
  assert.equal(after.coverage.conceptCalibration.unmatched, 13); assert.equal(after.coverage.conceptCalibration.matched, 130);
  assert.deepEqual(labelView(after.targets), labelView(before.targets));
  const queries = after.targets.conceptCalibration.filter(q => q.family === family);
  assert.ok(queries.every(q => q.candidates.length === 2 && q.candidates[0]!.ref.itemId === '__unmatched_0'));
});

test('five predeclared placeholders guarantee an absent ID under the four-item cap', () => {
  const fit = metadata('fit'), cal = metadata('calibration');
  const anchor = plan.anchors.find(a => a.split === 'fit' && a.variant === 'A' && a.kind === 'mention')!;
  const row = fit.rows.find(r => r.memoryId === anchor.memoryId)!, text = fit.roster.rows.find(r => r.memory.memoryId === row.memoryId)!.memory.originalText;
  row.mentions = [0, 1, 2, 3].map(i => ({ id: '__unmatched_' + i, span: [text.length - 1, text.length] as FactSpan, context: [0, text.length] as FactSpan }));
  const bound = bindConceptDevelopment(plan, fit, cal);
  const refs = bound.targets.entityPairs.fit.flatMap(p => [p.left, p.right]).filter(r => r.memoryId === row.memoryId);
  assert.ok(refs.length > 0 && refs.every(r => r.itemId === '__unmatched_4'));
  assert.equal(bound.coverage.entityFit.unmatched, 14);
});

test('model semantic and vector fields cannot change label selection or exact source matching', () => {
  const clean = bindConceptDevelopment(plan, metadata('fit'), metadata('calibration'));
  const fit = metadata('fit'), cal = metadata('calibration');
  for (const capture of [fit, cal]) for (const row of capture.rows) for (const item of [...row.facts, ...row.mentions]) {
    for (const name of ['canonical', 'identity', 'kind', 'unresolved', 'relation', 'value', 'scores', 'embedding', 'vector']) {
      Object.defineProperty(item, name, { enumerable: true, get() { throw new Error('SEMANTIC_FIELD_READ_' + name); } });
    }
  }
  const poisoned = bindConceptDevelopment(plan, fit, cal);
  assert.deepEqual(poisoned, clean);
});

test('changed source, roster coverage, revision, mode, declaration or unavailable-item injection fail closed', () => {
  const fit = metadata('fit'), cal = metadata('calibration');
  assert.throws(() => bindConceptDevelopment({ ...plan, labelDeclarationSha256: 'a'.repeat(64) }, fit, cal), /PLAN_CHANGED/u);
  assert.throws(() => bindConceptDevelopment(plan, { ...fit, rows: fit.rows.slice(1) }, cal), /METADATA_COVERAGE/u);
  const changed = metadata('fit'); changed.rows[0]!.revision = 2;
  assert.throws(() => bindConceptDevelopment(plan, changed, cal), /METADATA_ROW/u);
  assert.throws(() => bindConceptDevelopment(plan, { ...fit, asOf: AS_OF + 1 }, cal), /METADATA_BINDING/u);
  assert.throws(() => bindConceptDevelopment(plan, { ...fit, mode: 'E5' }, cal), /CAPTURE_MODE_SOURCE/u);
  const unavailable = metadata('fit'); unavailable.outcomes[0]!.status = 'INCOMPLETE';
  assert.throws(() => bindConceptDevelopment(plan, unavailable, cal), /UNAVAILABLE_ITEMS/u);
  const alteredRoster = { ...fit.roster, rows: fit.roster.rows.map((r, i) => i === 0 ? { ...r, memory: { ...r.memory, originalText: r.memory.originalText + 'x' } } : r) };
  assert.throws(() => bindConceptDevelopment(plan, { ...fit, roster: alteredRoster }, cal), /SOURCE_ROSTER/u);
  const changedPlan: ConceptDevelopmentPlan = { ...plan, conceptCalibration: plan.conceptCalibration.slice(1) };
  assert.throws(() => bindConceptDevelopment(changedPlan, fit, cal), /PLAN_CHANGED/u);
});

test('whole A+B fact spans and shifted mention boundaries cannot replace exact primary anchors', () => {
  const fit = metadata('fit'), cal = metadata('calibration');
  const anchor = plan.anchors.find(a => a.family === 'visitor-codes' && a.variant === 'AB' && a.language === 'zh' && a.kind === 'fact')!;
  const row = cal.rows.find(r => r.memoryId === anchor.memoryId)!, text = cal.roster.rows.find(r => r.memory.memoryId === row.memoryId)!.memory.originalText;
  row.facts.forEach(f => { f.span = [0, text.length]; });
  const mention = row.mentions[0]!; mention.span = [mention.span[0] + 1, mention.span[1]];
  const bound = bindConceptDevelopment(plan, fit, cal);
  assert.equal(bound.coverage.anchors.unmatched, 3);
  assert.equal(bound.coverage.conceptCalibration.unmatched, 2); assert.equal(bound.coverage.entityCalibration.unmatched, 14);
  const references = bound.targets.conceptCalibration.filter(q => q.query.memoryId === row.memoryId).map(q => q.query);
  assert.equal(references.length, 2); assert.ok(references.every(r => r.itemId.startsWith('__unmatched_')));
  assert.notDeepEqual(references[0]!.span, references[1]!.span);
});
