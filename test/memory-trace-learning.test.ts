import { syntheticTraceReference } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { MemoryStore } from '../src/store.ts';
import { createMemoryTraceLearning } from '../src/memory-trace-learning.ts';
import type { MemoryTraceLearningPolicy } from '../src/memory-trace-learning.ts';
import { traceProposalFields, traceTextDigest } from '../src/memory-trace.ts';
import type { MemoryTrace, PerceptualMemorySource } from '../src/memory-trace.ts';

const NOW = Date.parse('2026-11-09T12:00:00Z');
const policy: MemoryTraceLearningPolicy = { receivedCutoffMs: NOW - 1000, minimumStableMs: 0,
  allowedSemanticKinds: ['fact'], maximumRows: 32, maximumBytes: 262144 };
function fixture(t: TestContext) {
  let wall = NOW, seq = 0;
  const store = new MemoryStore(':memory:', { schemaVersion: 3, clock: { wall: () => wall, monotonic: () => 0 } });
  t.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic',
    personaId: 'trace-learning', relationshipId: 'test' }), true), run = store.beginRun(scope);
  function publish(statement: string, receivedAtMs: number, kind: MemoryTrace['semanticKind'] = 'fact') {
    const source: PerceptualMemorySource = { version: 1, kind: 'perceptual_memory_source', referenceDigest: syntheticTraceReference,
      record: { kind: 'percept_record_ref', journalId: 'synthetic-journal', bodyId: 'synthetic-body', session: 'session',
        sequence: ++seq, historyIndex: seq - 1, percept: 'heard', readAction: null,
        contentSha256: traceTextDigest('opaque synthetic source ' + seq), contentUnits: 80, receivedAtMs, observedAtMs: null },
      formationSha256: 'a'.repeat(64), extractionRecipeSha256: 'b'.repeat(64),
      topology: [{ id: 0, op: 'assert', targets: [] }], rejected: [], suppressedItemIds: [], approvedItemIds: [0], invalidations: [] };
    const trace: MemoryTrace = { version: 1, kind: 'memory_trace', referenceDigest: syntheticTraceReference, qualification: 'MODEL_CLAIMS_NOT_VERIFIED', statement,
      language: 'en', semanticKind: kind, semantics: { subject: null, relation: 'synthetic', value: null, polarity: 'positive', modality: 'asserted' },
      validFromDay: '2026-11-01', validToDay: null, source: source.record,
      formationSha256: source.formationSha256, extractionRecipeSha256: source.extractionRecipeSha256,
      contributors: [{ itemId: 0, op: 'assert', targets: [], spans: [{ start: 0, end: 5, quoteSha256: 'c'.repeat(64) }] }] };
    const receipt = store.publishApprovedPerceptualMemories(run, { source, items: [{ itemId: 0, proposal: { ...traceProposalFields(trace), trace } }] });
    return { ref: receipt.results[0]!.ref, root: receipt.sourceRef };
  }
  const a = publish('Processed synthetic training statement', NOW - 2000), b = publish('Processed synthetic evaluation statement', NOW - 500);
  const learning = createMemoryTraceLearning(store);
  const input = { run, publishedRefs: [a.ref, b.ref], policy, parentTrainingRoots: [], protectedHoldoutRoots: [] };
  return { store, scope, run, a, b, publish, learning, input, advance: (ms: number) => { wall += ms; } };
}

test('native published traces become processed-only rows using receipt time while original event time stays null', t => {
  const f = fixture(t), result = f.learning.prepare(f.input), m = result.material;
  assert.equal(m.train.length, 1); assert.equal(m.eval.length, 1);
  assert.equal(m.train[0]!.text, 'Processed synthetic training statement');
  assert.equal(m.eval[0]!.acquiredAtMs, NOW - 500); assert.equal(m.timeBasis, 'CORE_RECEIVED_AT_NOT_EVENT_TIME');
  assert.equal(m.permissions, 'NOT_GRANTED'); assert.equal(m.claims, 'MODEL_CLAIMS_NOT_VERIFIED');
  assert(!JSON.stringify(m).includes('quoteSha256')); assert(!JSON.stringify(m).includes('opaque synthetic source'));
  assert(f.store.curationSnapshot(f.scope, f.input.publishedRefs).events.every(e => e.evidence.occurredAt === null));
  f.advance(10); assert.equal(f.learning.revalidate(result.handle), m);
  assert(Object.isFrozen(m.train[0])); assert.throws(() => f.learning.revalidate({ ...result.handle }), /HANDLE/);
});

test('a duplicated statement from distinct native records cannot cross the split cutoff', t => {
  const f = fixture(t), duplicate = f.publish('Processed synthetic training statement', NOW - 500);
  const { material } = f.learning.prepare({ ...f.input, publishedRefs: [f.a.ref, duplicate.ref] });
  assert.equal(material.train.length, 0); assert.equal(material.eval.length, 0);
  assert.equal(material.quarantined.length, 2);
  assert(material.quarantined.every(r => r.codes.includes('CROSS_CUTOFF_GROUP')));
});

test('equal cutoff is eval, while future receipt time and insufficient residence remain quarantined', t => {
  const f = fixture(t), exact = f.publish('Boundary statement', policy.receivedCutoffMs), future = f.publish('Future statement', NOW + 1);
  const result = f.learning.prepare({ ...f.input, publishedRefs: [exact.ref, future.ref] });
  assert.equal(result.material.eval.length, 1); assert.equal(result.material.eval[0]!.memoryRef.id, exact.ref.id);
  assert(result.material.quarantined[0]!.codes.includes('FUTURE_RECEIPT_TIME'));
  const fresh = f.learning.prepare({ ...f.input, policy: { ...policy, minimumStableMs: 1 } });
  assert.equal(fresh.material.quarantined.length, 2); assert(fresh.material.quarantined.every(r => r.codes.includes('STABILITY_WINDOW')));
});

test('parent training and protected holdout roots cannot be reassigned to the opposite split', t => {
  const f = fixture(t), m = f.learning.prepare({ ...f.input, parentTrainingRoots: [f.b.root], protectedHoldoutRoots: [f.a.root] }).material;
  assert.equal(m.train.length + m.eval.length, 0);
  assert(m.quarantined.some(r => r.codes.includes('PROTECTED_HOLDOUT')));
  assert(m.quarantined.some(r => r.codes.includes('PARENT_TRAINING_LEAKAGE')));
});

for (const operation of ['revoke','consent','purge'] as const) test(operation + ' invalidates the original material capability', t => {
  const f = fixture(t), result = f.learning.prepare(f.input);
  if (operation === 'revoke') f.store.revoke(f.scope, f.a.root);
  else if (operation === 'consent') f.store.setLearningConsent(f.scope, false);
  else f.store.purge(f.scope);
  assert.throws(() => f.learning.revalidate(result.handle));
});

test('explicit kind/row/byte policy is enforced and getters cannot run during preparation', t => {
  const f = fixture(t);
  assert.throws(() => f.learning.prepare({ ...f.input, policy: { ...policy, maximumRows: 1 } }), /ROW_BUDGET/);
  assert.throws(() => f.learning.prepare({ ...f.input, policy: { ...policy, maximumBytes: 1 } }), /BYTE_BUDGET/);
  const filtered = f.learning.prepare({ ...f.input, policy: { ...policy, allowedSemanticKinds: ['preference'] } });
  assert.equal(filtered.material.quarantined.length, 2);
  let reads = 0;
  const hostile = { ...f.input, get policy() { reads++; return policy; } };
  assert.throws(() => f.learning.prepare(hostile)); assert.equal(reads, 0);
});

test('replay selection only shrinks train while preserving original holdout, denominator and source revalidation', t => {
  const f = fixture(t), extra = f.publish('Another processed training statement', NOW - 3000);
  const original = f.learning.prepare({ ...f.input, publishedRefs: [...f.input.publishedRefs, extra.ref] });
  const selected = f.learning.selectTrain(original.handle, [extra.ref]);
  assert.equal(selected.material.train.length, 1); assert.deepEqual(selected.material.train[0]!.memoryRef, extra.ref);
  assert.equal(selected.material.selection.eligibleTrainRows, 2); assert.equal(selected.material.selection.selectedTrainRows, 1);
  assert.deepEqual(selected.material.selection.unselectedMemoryRefs, [f.a.ref]);
  assert.deepEqual(selected.material.eval, original.material.eval); assert.equal(selected.material.evalDigest, original.material.evalDigest);
  assert.deepEqual(selected.material.sourceRefs, original.material.sourceRefs); assert.equal(original.material.train.length, 2);
  assert.throws(() => f.learning.selectTrain(selected.handle, [f.b.ref]), /TRAIN_SELECTION/);
  assert.throws(() => f.learning.selectTrain(selected.handle, [f.a.ref]), /TRAIN_SELECTION/);
  f.store.revoke(f.scope, f.a.root); assert.throws(() => f.learning.revalidate(selected.handle));
});
