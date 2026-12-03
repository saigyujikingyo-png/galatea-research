import { syntheticTraceReference } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { MemoryStore } from '../src/store.ts';
import { captureDialogueRecords, captureMemoryTrace, capturePerceptualMemorySource,
  traceDigest, traceTextDigest, traceProposalFields } from '../src/memory-trace.ts';
import type { ApprovedDialogueMemories, DialogueRecordRef } from '../src/memory-trace.ts';
import { createMemoryTraceLearning } from '../src/memory-trace-learning.ts';
import { validateMemoryBatchImage } from '../src/schema-v3.ts';
import { DurableFanout } from '../src/durable-fanout.ts';
const NOW = Date.parse('2026-11-13T12:00:00Z');
const ID = { tenantId: 'synthetic', subjectId: 'subject', personaId: 'dialogue', relationshipId: 'audit' };
function root(t: TestContext) { const r = mkdtempSync(join(tmpdir(), 'dialogue-trace-'));
  writeFileSync(join(r, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true })); t.diagnostic('RETAINED: ' + r); return r; }
function records(offset = 0): readonly DialogueRecordRef[] { return captureDialogueRecords([0, 1].map(i => ({
  kind: 'dialogue_record_ref', journalId: 'journal', bodyId: 'body', session: 'session', sequence: i + 1 + offset,
  historyIndex: i + offset, percept: i === 0 ? 'heard' : 'said', action: i === 0 ? null : 'action-' + offset,
  contentSha256: traceTextDigest('original ' + i), contentUnits: 10, receivedAtMs: NOW - 2000 + i * 1000, observedAtMs: null,
}))); }
function payload(refs = records()): ApprovedDialogueMemories {
  const topology = [{ id: 0, op: 'assert' as const, targets: [] }];
  const trace = captureMemoryTrace({ version: 2, kind: 'memory_trace', referenceDigest: syntheticTraceReference, qualification: 'MODEL_CLAIMS_NOT_VERIFIED',
    statement: 'Synthetic location is a room', language: 'en', semanticKind: 'fact',
    semantics: { subject: { text: 'Synthetic location', kind: 'description' }, relation: 'is',
      value: { kind: 'text', text: 'a room', unit: null }, polarity: 'positive', modality: 'asserted' },
    validFromDay: '2026-11-13', validToDay: null, sources: refs, formationSha256: 'a'.repeat(64), extractionRecipeSha256: 'b'.repeat(64),
    contributors: [{ itemId: 0, op: 'assert', targets: [], spans: [{ turn: 0, start: 0, end: 10, quoteSha256: refs[0]!.contentSha256 },
      { turn: 1, start: 0, end: 10, quoteSha256: refs[1]!.contentSha256 }] }] });
  return { sources: refs.map((record, index) => capturePerceptualMemorySource({ version: 2, kind: 'perceptual_memory_source', referenceDigest: syntheticTraceReference, record,
    dialogue: { index, count: refs.length, recordsSha256: traceDigest(refs) }, formationSha256: 'a'.repeat(64), extractionRecipeSha256: 'b'.repeat(64),
    topology, rejected: [], suppressedItemIds: [], approvedItemIds: [0], invalidations: [] })),
    items: [{ itemId: 0, proposal: { ...traceProposalFields(trace), trace } }] };
}
function memory(t: TestContext) {
  const path = join(root(t), 'memory.sqlite'), store = new MemoryStore(path, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } });
  let closed = false; const close = () => { if (!closed) { closed = true; store.close(); } };
  t.after(close); const scope = store.setLearningConsent(store.ensureScope(ID), true); return { path, store, scope, close, run: store.beginRun(scope) };
}
test('a new dialogue trace requires a model reference at the Store boundary', t => {
  const f = memory(t), data = payload();
  const sources = data.sources.map(({ referenceDigest: _digest, ...source }) => source);
  const items = data.items.map(({ itemId, proposal }) => {
    const { referenceDigest: _digest, ...trace } = proposal.trace;
    return { itemId, proposal: { ...proposal, trace } };
  });
  assert.throws(() => f.store.publishApprovedDialogueMemories(f.run, { sources, items }), /MODEL_REFERENCE_REQUIRED/);
  assert.equal(f.store.readDialogueMemoryReceipt(f.run, records()), null);
  assert.equal(f.store.publishApprovedDialogueMemories(f.run, data).results.length, 1);
});

test('dialogue v2 maps exact turn refs and cold-opens the original multi-parent batch', t => {
  const f = memory(t), data = payload(), receipt = f.store.publishApprovedDialogueMemories(f.run, data);
  assert.equal(receipt.sourceRefs.length, 2); assert.equal(receipt.results.length, 1);
  const record = f.store.read(f.run, receipt.results[0]!.ref)!;
  assert.deepEqual(new Set(record.sourceRefs.map(r => r.id)), new Set(receipt.sourceRefs.map(r => r.id)));
  assert(record.trace?.version === 2); assert.deepEqual(record.trace.sources, records());
  assert.deepEqual(record.trace.contributors[0]!.spans.map(s => s.turn), [0, 1]);
  f.close();
  const cold = new MemoryStore(f.path, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } }); t.after(() => cold.close());
  const run = cold.beginRun(f.scope);
  assert.deepEqual(cold.readDialogueMemoryReceipt(run, records()), receipt);
  assert.throws(() => cold.publishApprovedDialogueMemories(run, data), /PERCEPTUAL_ALREADY_CONSUMED/);
  const changed = records().map(r => ({ ...r })); changed[0]!.contentSha256 = 'f'.repeat(64);
  assert.throws(() => cold.readDialogueMemoryReceipt(run, changed), /IDEMPOTENCY_CONFLICT/);
});
test('any original context source revocation invalidates the memory and cold receipt, with no replay', t => {
  const f = memory(t), receipt = f.store.publishApprovedDialogueMemories(f.run, payload());
  f.store.revoke(f.scope, receipt.sourceRefs[1]!);
  assert.equal(f.store.read(f.scope, receipt.results[0]!.ref), null);
  const run = f.store.beginRun(f.scope), current = f.store.readDialogueMemoryReceipt(run, records())!;
  assert.equal(current.currentStatus, 'revoked'); assert.equal(current.results[0]!.currentStatus, 'revoked');
  assert.throws(() => f.store.publishApprovedDialogueMemories(run, payload()), /PERCEPTUAL_ALREADY_CONSUMED/);
  f.close();
  const cold = new MemoryStore(f.path, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } }); t.after(() => cold.close());
  assert.deepEqual(cold.readDialogueMemoryReceipt(cold.beginRun(f.scope), records()), current);
});
test('overlap, malformed source order and bad evidence.turn do not acquire a new publication slot', t => {
  const f = memory(t); f.store.publishApprovedDialogueMemories(f.run, payload());
  const overlap = [records()[1]!, records(2)[0]!];
  assert.throws(() => f.store.publishApprovedDialogueMemories(f.run, payload(overlap)), /PERCEPTUAL_ALREADY_CONSUMED/);
  assert.throws(() => captureDialogueRecords([...records()].reverse()), /MEMORY_TRACE_INVALID/);
  const broken = JSON.parse(JSON.stringify(payload(records(10)))); broken.items[0]!.proposal.trace.contributors[0]!.spans[0]!.turn = 2;
  assert.throws(() => f.store.publishApprovedDialogueMemories(f.run, broken));
  assert.equal(f.store.readDialogueMemoryReceipt(f.run, records(10)), null);
  const badSource = JSON.parse(JSON.stringify(payload(records(10)))); badSource.sources[1]!.dialogue.index = 0;
  assert.throws(() => f.store.publishApprovedDialogueMemories(f.run, badSource), /FORMATION_APPROVAL_MISMATCH/);
});
test('empty approved dialogue still consumes all original once slots and has an exact cold group receipt', t => {
  const f = memory(t), data = payload();
  const empty = { sources: data.sources.map(s => ({ ...s, approvedItemIds: [] })), items: [] };
  const receipt = f.store.publishApprovedDialogueMemories(f.run, empty); assert.equal(receipt.results.length, 0);
  assert.equal(f.store.readDialogueMemoryReceipt(f.run, [records()[0]!]), null);
  f.close(); const cold = new MemoryStore(f.path, { schemaVersion: 3 }); t.after(() => cold.close());
  const run = cold.beginRun(f.scope); assert.deepEqual(cold.readDialogueMemoryReceipt(run, records()), receipt);
  assert.throws(() => cold.publishApprovedDialogueMemories(run, data), /PERCEPTUAL_ALREADY_CONSUMED/);
});
test('learning uses every acquired source time and quarantines a dialogue crossing the train/eval cutoff', t => {
  const f = memory(t), receipt = f.store.publishApprovedDialogueMemories(f.run, payload()), learning = createMemoryTraceLearning(f.store);
  const common = { run: f.run, publishedRefs: receipt.results.map(r => r.ref), parentTrainingRoots: [], protectedHoldoutRoots: [],
    policy: { receivedCutoffMs: NOW - 1500, minimumStableMs: 0, allowedSemanticKinds: ['fact'] as const, maximumRows: 16, maximumBytes: 262144 } };
  const cross = learning.prepare(common).material;
  assert.deepEqual(cross.quarantined[0]!.codes, ['CROSS_CUTOFF_GROUP']); assert.equal(cross.train.length + cross.eval.length, 0);
  const train = learning.prepare({ ...common, policy: { ...common.policy, receivedCutoffMs: NOW } }).material;
  assert.equal(train.train.length, 1); assert.equal(train.train[0]!.acquiredAtMs, NOW - 1000); assert.equal(train.train[0]!.rootEventRefs.length, 2);
});
test('cold validator rejects a missing multi-parent edge rather than accepting a shortened closure', t => {
  const f = memory(t), receipt = f.store.publishApprovedDialogueMemories(f.run, payload()); f.close();
  const db = new DatabaseSync(f.path), fanout = new DurableFanout(db, () => NOW);
  db.exec('BEGIN IMMEDIATE'); fanout.begin();
  try { db.prepare('DELETE FROM dependencies WHERE child_id=? AND parent_id=?').run(receipt.results[0]!.ref.id, receipt.sourceRefs[1]!.id);
    fanout.finish(true); db.exec('COMMIT'); } finally { fanout.end(); }
  assert.throws(() => validateMemoryBatchImage(db), /MEMORY_BATCH_CORRUPT/); db.close();
  assert.throws(() => new MemoryStore(f.path, { schemaVersion: 3 }), /MEMORY_BATCH_CORRUPT/);
});
test('post-commit persistence failure stays UNKNOWN: cold image keeps once and no caller can publish again', t => {
  let fail = false, saved: Uint8Array | null = null;
  const store = new MemoryStore(':memory:', { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 },
    persist(image) { saved = Uint8Array.from(image); if (fail) throw new Error('SYNTHETIC_POST_COMMIT'); } });
  t.after(() => store.close()); const scope = store.ensureScope(ID), run = store.beginRun(scope);
  fail = true; assert.throws(() => store.publishApprovedDialogueMemories(run, payload()), /SYNTHETIC_POST_COMMIT/);
  assert(saved !== null);
  const cold = new MemoryStore(':memory:', { schemaVersion: 3, image: saved, clock: { wall: () => NOW, monotonic: () => 0 } }); t.after(() => cold.close());
  const fresh = cold.beginRun(scope), receipt = cold.readDialogueMemoryReceipt(fresh, records())!;
  assert.equal(receipt.results.length, 1); assert.throws(() => cold.publishApprovedDialogueMemories(fresh, payload()), /PERCEPTUAL_ALREADY_CONSUMED/);
});
