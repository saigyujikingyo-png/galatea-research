import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { spawnSync } from 'node:child_process';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createPerceptualCycle, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, ReadCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../src/raw-text-http.ts';
import { createMemoryFormation, locateFormationQuote, MEMORY_FORMATION_EXTRACTION_PROMPT, projectFormationPublication } from '../src/memory-formation.ts';
import type { FormationEncoderIdentity, FormationItem, FormationSemanticClaim, MemoryFormationConfig } from '../src/memory-formation.ts';
import { createPerceptualMemoryFormation } from '../src/perceptual-memory-formation.ts';
import type { PerceptualMemoryCandidate } from '../src/perceptual-memory-formation.ts';
import { memoryTraceFactRow, PERCEPTUAL_MEMORY_SOURCE_MARKER } from '../src/memory-trace.ts';
import { MemoryStore } from '../src/store.ts';
import { DurableFanout } from '../src/durable-fanout.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import { memoryFactPassages } from '../src/memory-fact-concepts.ts';
import { inspectMemoryImage } from '../src/memory-image.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { generateKeySet } from '../src/anchored-codec.ts';

// Synthetic native ingress, actual Raw serializer/reader with injected fetch, actual Store/vault.
// Portable retained fixtures: the runner owns TEMP/TMP/TMPDIR and evidence collection.
const WHO = { tenantId: 'synthetic', subjectId: 'subject', personaId: 'perceptual-memory', relationshipId: 'test' };
const BODY = 'synthetic-body', SESSION = 'synthetic-session', CLOCK = 'synthetic-edge-clock';
const DAY = '2026-11-09', NOW = Date.parse(DAY + 'T12:00:00.000Z');
const ENCODER: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const sha = (s: string) => createHash('sha256').update(s, 'utf8').digest('hex');
const unit = Array.from({ length: 384 }, (_, i) => Number(i === 0));
const signal = () => new AbortController().signal;
function directory(t: TestContext, label: string): string {
  const root = mkdtempSync(join(tmpdir(), 'perceptual-memory-'));
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, label, retain: true }) + '\n');
  t.diagnostic('retained synthetic fixture: ' + root); return root;
}
function nativeCycle(t: TestContext, root: string) {
  const path = join(root, 'perception'); mkdirSync(path, { mode: 0o700 });
  const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000), sent: EffectorCommand[] = [];
  const options = { instanceDirectory: path, journalId: 'synthetic-journal', body: { body_id: BODY, label: 'synthetic' },
    clock: wall.sample, monotonic: mono.sample, send: (command: EffectorCommand) => { sent.push(command); return 'handed_over' as const; } };
  const owner = createPerceptualCycle(options); t.after(() => owner.close()); let sequence = 0;
  const next = () => ++sequence, probe = owner.probe();
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: next(),
    nonce: probe.nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  function heard(content: string, extra: Partial<HeardRecord> = {}) {
    const record: HeardRecord = { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: next(),
      artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100,
      clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: sequence, content, confidence: 0.7,
      alternatives: [], lang: 'zh', affect_other: null, events: [], track_id: 'track', speaker_hyp: null,
      addressed: { value: 'to_her', confidence: 0.8 }, retain: 'text', self_output: false, raw_ref: null, ...extra };
    assert.equal(owner.receive(record).outcome, 'ADMITTED'); return record;
  }
  return { owner, options, sent, wall, mono, next, heard };
}
function ram(t: TestContext, root: string) {
  const path = join(root, 'memory.sqlite'), store = new MemoryStore(path, { schemaVersion: 3,
    clock: { wall: () => NOW, monotonic: () => 0 } });
  t.after(() => store.close()); const scope = store.ensureScope(WHO);
  return { store, path, scope, run: store.beginRun(scope) };
}
type ModelItem = Omit<FormationItem, 'evidence'> & { evidence: readonly Readonly<{ turn: number; quote: string }>[] };
function semantic(subject = '甲', value = '房间'): FormationSemanticClaim {
  return { subject: { text: subject, kind: 'named' }, relation: '位置', value: { kind: 'text', text: value, unit: null },
    polarity: 'positive', modality: 'asserted' };
}
function modelItem(id = 0, quote = '甲在房间', statement = '甲的位置是房间', extra: Partial<ModelItem> = {}): ModelItem {
  return { id, op: 'assert', kind: 'fact', statement, validFrom: DAY, validTo: null,
    evidence: [{ turn: 0, quote }], targets: [], semantics: semantic(), ...extra };
}
function scripted(items: readonly unknown[], options: Partial<MemoryFormationConfig> = {}, raw: Partial<RawTextHttpConfig> = {}, conflictPadding = 0) {
  const wires: string[] = [];
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-formation', maxTokens: 4096, ...raw };
  const handle = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    assert.equal(typeof init?.body, 'string'); wires.push(init!.body as string);
    const wire = JSON.parse(wires.at(-1)!) as { messages: { content: string }[] };
    const payload = JSON.parse(wire.messages[1]!.content) as { dialogue: { dialogueId: string }; pageId?: number };
    let content = JSON.stringify(payload.pageId === undefined ? { version: 1, dialogueId: payload.dialogue.dialogueId, items }
      : { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: payload.pageId, relations: [] });
    if (payload.pageId !== undefined) content += ' '.repeat(conflictPadding);
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }] }),
      { headers: { 'content-type': 'application/json' } });
  } });
  const config: MemoryFormationConfig = { rawText: handle.port, rawConfig, encoder: ENCODER,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder: ENCODER, embeddings: [] },
    embedding: { async encode() { return { query: unit, candidates: [] }; } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1', evidenceMode: 'quote-v1', ...options };
  return { config, wires };
}
function controller(owner: PerceptualCycle, store: MemoryStore, run: RunTicket, config: MemoryFormationConfig,
  permissions = { transientRawText: true, publish: true, invalidate: true, recall: true }) {
  return createPerceptualMemoryFormation({ cycle: owner, store, run, formation: config, permissions, bindTraceProducer: bindSyntheticTraceProducer });
}
async function formed(control: ReturnType<typeof controller>, historyIndex = 0, targets: readonly SourceRef[] = []): Promise<PerceptualMemoryCandidate> {
  const result = await control.form({ historyIndex, requestId: 'synthetic-form-' + historyIndex, language: 'zh', date: DAY,
    targetSourceRefs: targets, signal: signal() });
  assert.equal(result.status, 'FORMED_NOT_PUBLISHED'); return result as PerceptualMemoryCandidate;
}
function databaseBodies(path: string): string {
  const db = new DatabaseSync(path, { readOnly: true });
  try { return JSON.stringify(db.prepare('SELECT body,search_text FROM nodes').all()); }
  finally { db.close(); }
}
function coldSnapshotCopy(root: string, name: string, store: MemoryStore): DatabaseSync {
  // A file-backed WAL serialization is not an anonymous RAM image. Normalize only this
  // new owned copy through SQLite; keep the original Store and failed fixtures untouched.
  const path = join(root, name + '.sqlite'); writeFileSync(path, store.snapshot(), { flag: 'wx' });
  const db = new DatabaseSync(path);
  try { assert.equal(db.prepare('PRAGMA journal_mode=DELETE').get()!.journal_mode, 'delete'); return db; }
  catch (error) { db.close(); throw error; }
}
function editColdSnapshot(db: DatabaseSync, edit: () => void): void {
  // Existing fault-injection convention: register and complete the real fanout on this
  // disposable copy, so later refusal must concern the trace rather than missing SQL functions.
  const fanout = new DurableFanout(db, () => NOW);
  db.exec('BEGIN IMMEDIATE');
  try { fanout.begin(); edit(); fanout.finish(true); db.exec('COMMIT'); }
  catch (error) { db.exec('ROLLBACK'); throw error; }
  finally { fanout.end(); }
}
function approve(control: ReturnType<typeof controller>, candidate: PerceptualMemoryCandidate, invalidations: readonly { itemId: number; sourceRef: SourceRef }[] = []) {
  const result = control.approve({ candidateSha256: candidate.candidateSha256,
    itemIds: candidate.memories.filter(m => m.eligibility === 'ELIGIBLE').map(m => m.itemId), invalidations });
  assert(!('status' in result), 'this helper expects an actual publication'); return result;
}

function publicationSnapshot(path: string): string {
  const db = new DatabaseSync(path, { readOnly: true });
  try { return JSON.stringify({ nodes: db.prepare('SELECT * FROM nodes ORDER BY id').all(),
    ingress: db.prepare('SELECT * FROM ingress ORDER BY scope_id,key_hash').all(),
    jobs: db.prepare('SELECT * FROM jobs ORDER BY id').all() }); }
  finally { db.close(); }
}

test('waking trace publication binds its actual producer generation and preserves unbound previews', async t => {
  const root = directory(t, 'waking model reference'), cycle = nativeCycle(t, root), f = ram(t, root);
  cycle.heard('synthetic location');
  const model = scripted([modelItem(0, 'synthetic location', 'Synthetic location is a room')]);
  const config = { cycle: cycle.owner, store: f.store, run: f.run, formation: model.config,
    permissions: { transientRawText: true, publish: true, invalidate: true, recall: true } };
  const before = publicationSnapshot(f.path);
  const preview = createPerceptualMemoryFormation(config);
  const unbound = await formed(preview);
  assert.equal(Object.hasOwn(unbound, 'referenceDigest'), false);
  assert.throws(() => approve(preview, unbound), /MODEL_REFERENCE_REQUIRED/);
  preview.discard({ candidateSha256: unbound.candidateSha256 }); preview.close();
  assert.equal(publicationSnapshot(f.path), before);
  const missing = createPerceptualMemoryFormation({ ...config, bindTraceProducer: () => null });
  const formerCalls = model.wires.length;
  await assert.rejects(() => formed(missing), /MODEL_UNAVAILABLE/);
  assert.equal(model.wires.length, formerCalls); missing.close();

  let generation = 10;
  const ref = sha('same weights across worker restarts');
  const bound = createPerceptualMemoryFormation({ ...config, bindTraceProducer(run) {
    assert.deepEqual({ ...run }, f.run);
    const atBind = generation;
    return { referenceDigest: ref, current: () => atBind === generation };
  } });
  // Give this new actual request its own episode. Discarding a preview never refunds a sent request.
  cycle.heard('synthetic location');
  const first = await formed(bound, 1);
  assert.equal(first.memories[0]!.trace.referenceDigest, ref);
  generation++;
  assert.throws(() => approve(bound, first), /MODEL_CHANGED/);
  assert.equal(publicationSnapshot(f.path), before);
  bound.discard({ candidateSha256: first.candidateSha256 });
  cycle.heard('synthetic location');
  const current = await formed(bound, 2), published = approve(bound, current);
  assert.equal(f.store.read(f.run, published.results[0]!.ref)!.trace!.referenceDigest, ref);
  assert(model.wires.every(wire => !wire.includes(ref)));
  bound.close();
});

test('candidate lifecycle: discard releases the pending slot without publishing or refunding the attempt', async t => {
  const root = directory(t, 'discard then new source'), cycle = nativeCycle(t, root), f = ram(t, root);
  cycle.heard('synthetic location');
  const model = scripted([modelItem(0, 'synthetic location', 'Synthetic location is a room')]);
  const control = controller(cycle.owner, f.store, f.run, model.config), first = await formed(control);
  const before = publicationSnapshot(f.path);
  assert.equal(control.discard({ candidateSha256: first.candidateSha256 }), undefined);
  assert.equal(publicationSnapshot(f.path), before);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run, first.record), null);
  await assert.rejects(() => formed(control), /PERCEPTUAL_FORM_ALREADY_ATTEMPTED/);
  assert.equal(model.wires.length, 1);
  cycle.heard('synthetic location again');
  const next = await formed(control, 1), receipt = approve(control, next);
  assert.equal(model.wires.length, 2); assert.equal(receipt.results.length, 1);
  assert.deepEqual(Object.keys(receipt).sort(), ['currentStatus', 'results', 'sourceRef']);
  assert.equal(f.store.read(f.run, receipt.results[0]!.ref)!.statement, 'Synthetic location is a room');
});

test('candidate lifecycle: empty approval returns NO_CHANGE and leaves memories, events and ingress untouched', async t => {
  const root = directory(t, 'empty approval then new source'), cycle = nativeCycle(t, root), f = ram(t, root);
  cycle.heard('synthetic location');
  const model = scripted([modelItem(0, 'synthetic location', 'Synthetic location is a room')]);
  const control = controller(cycle.owner, f.store, f.run, model.config), first = await formed(control);
  const before = publicationSnapshot(f.path);
  const result = control.approve({ candidateSha256: first.candidateSha256, itemIds: [], invalidations: [] });
  assert.equal(publicationSnapshot(f.path), before);
  assert.deepEqual(result, { status: 'NO_CHANGE', candidateSha256: first.candidateSha256 });
  assert(Object.isFrozen(result)); assert.equal(f.store.readPerceptualMemoryReceipt(f.run, first.record), null);
  assert.throws(() => control.approve({ candidateSha256: first.candidateSha256, itemIds: [0], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
  await assert.rejects(() => formed(control), /PERCEPTUAL_FORM_ALREADY_ATTEMPTED/);
  assert.equal(model.wires.length, 1);
  cycle.heard('synthetic location again');
  assert.equal(approve(control, await formed(control, 1)).results.length, 1);
  assert.equal(model.wires.length, 2);
});

test('candidate lifecycle: invalidations without new memories still publish a receipt and revoke the source', async t => {
  const root = directory(t, 'pure invalidation'), cycle = nativeCycle(t, root), f = ram(t, root);
  cycle.heard('synthetic location');
  const initial = controller(cycle.owner, f.store, f.run, scripted([modelItem(0, 'synthetic location', 'Synthetic location is a room')]).config);
  const old = approve(initial, await formed(initial));
  cycle.heard('withdraw that location');
  const control = controller(cycle.owner, f.store, f.run,
    scripted([modelItem(0, 'withdraw that location', 'Withdraw the synthetic location', { op: 'withdraw' })]).config);
  const candidate = await formed(control, 1, [old.sourceRef]); assert.deepEqual(candidate.memories, []);
  const receipt = approve(control, candidate, [{ itemId: 0, sourceRef: old.sourceRef }]);
  assert.deepEqual(receipt.results, []); assert.equal(receipt.currentStatus, 'active');
  const run = f.store.beginRun(f.store.scope(f.scope.id));
  assert.equal(f.store.read(run, old.results[0]!.ref), null);
  assert.deepEqual(f.store.readPerceptualMemoryReceipt(run, candidate.record), receipt);
  assert.throws(() => control.discard({ candidateSha256: candidate.candidateSha256 }), /FORMATION_APPROVAL_MISMATCH/);
});

for (const release of ['discard', 'empty approval'] as const) test(`candidate lifecycle: ${release} can release an aborted unavailable source without claiming validity`, async t => {
  const root = directory(t, release + ' after abort'), cycle = nativeCycle(t, root), f = ram(t, root);
  cycle.heard('synthetic location');
  const control = controller(cycle.owner, f.store, f.run, scripted([modelItem(0, 'synthetic location')]).config), abort = new AbortController();
  const candidate = await control.form({ historyIndex: 0, requestId: 'synthetic-aborted-candidate', language: 'en', date: DAY,
    targetSourceRefs: [], signal: abort.signal });
  assert(candidate.status === 'FORMED_NOT_PUBLISHED');
  abort.abort(); cycle.owner.close(); const before = publicationSnapshot(f.path);
  if (release === 'discard') control.discard({ candidateSha256: candidate.candidateSha256 });
  else assert.deepEqual(control.approve({ candidateSha256: candidate.candidateSha256, itemIds: [], invalidations: [] }),
    { status: 'NO_CHANGE', candidateSha256: candidate.candidateSha256 });
  assert.equal(publicationSnapshot(f.path), before);
  assert.throws(() => control.discard({ candidateSha256: candidate.candidateSha256 }), /FORMATION_APPROVAL_MISMATCH/);
});

test('candidate lifecycle: discard and no-op keep exact binding, busy, permission and closed refusals', async t => {
  const root = directory(t, 'candidate release refusals'), cycle = nativeCycle(t, root), f = ram(t, root);
  cycle.heard('synthetic location');
  let control: ReturnType<typeof controller>;
  const model = scripted([modelItem(0, 'synthetic location')], { validateBeforeSend() {
    assert.throws(() => control.discard({ candidateSha256: 'f'.repeat(64) }), /PERCEPTUAL_MEMORY_BUSY/);
    assert.throws(() => control.approve({ candidateSha256: 'f'.repeat(64), itemIds: [], invalidations: [] }), /PERCEPTUAL_MEMORY_BUSY/);
    return true;
  } });
  control = controller(cycle.owner, f.store, f.run, model.config);
  assert.throws(() => control.discard({ candidateSha256: 'f'.repeat(64) }), /FORMATION_APPROVAL_MISMATCH/);
  const candidate = await formed(control), before = publicationSnapshot(f.path);
  assert.throws(() => control.discard({ candidateSha256: 'f'.repeat(64) }), /FORMATION_APPROVAL_MISMATCH/);
  assert.throws(() => control.discard({ candidateSha256: candidate.candidateSha256, itemIds: [] } as never));
  assert.throws(() => control.approve({ candidateSha256: 'f'.repeat(64), itemIds: [], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
  assert.throws(() => control.approve({ candidateSha256: candidate.candidateSha256, itemIds: [], invalidations: [], extra: true } as never));
  assert.throws(() => control.approve({ candidateSha256: candidate.candidateSha256, itemIds: [], invalidations: [{ itemId: 0, sourceRef: { id: 'unselected', revision: 1 } }] }), /FORMATION_APPROVAL_MISMATCH/);
  assert.equal(publicationSnapshot(f.path), before);
  control.discard({ candidateSha256: candidate.candidateSha256 }); control.close();
  assert.throws(() => control.discard({ candidateSha256: candidate.candidateSha256 }), /PERCEPTUAL_MEMORY_CLOSED/);
  const denied = controller(cycle.owner, f.store, f.run, scripted([modelItem(0, 'synthetic location')]).config,
    { transientRawText: true, publish: false, invalidate: false, recall: true });
  const deniedCandidate = await formed(denied);
  assert.throws(() => denied.approve({ candidateSha256: deniedCandidate.candidateSha256, itemIds: [], invalidations: [] }), /PERCEPTUAL_MEMORY_PERMISSION/);
  denied.discard({ candidateSha256: deniedCandidate.candidateSha256 });
  assert.equal(publicationSnapshot(f.path), before);
});

test('native heard -> structured formation -> explicit approval -> persisted trace -> original recall and fact consumer', async t => {
  const root = directory(t, 'native heard processed-only'), cycle = nativeCycle(t, root), f = ram(t, root);
  const original = '😀甲在房间。RAW_PRIVATE_TAIL_MUST_NOT_BE_A_MEMORY'; cycle.heard(original);
  const model = scripted([modelItem()]), control = controller(cycle.owner, f.store, f.run, model.config);
  const candidate = await formed(control);
  assert.equal(f.store.search(f.run, '甲').length, 0);
  assert.equal(candidate.memories[0]!.trace.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
  assert.deepEqual(candidate.memories[0]!.trace.contributors[0]!.spans, [{ start: 2, end: 6, quoteSha256: sha('甲在房间') }]);
  assert.equal(candidate.record.receivedAtMs, 1_000_000); assert.equal(candidate.extractionRecipeSha256, sha(model.wires[0]!));
  assert.equal(JSON.parse(model.wires[0]!).response_format.json_schema.name, 'memory_formation_semantic_v1');
  assert(!JSON.stringify(candidate).includes(original)); assert(!JSON.stringify(candidate).includes('RAW_PRIVATE_TAIL'));
  const receipt = approve(control, candidate), recalled = control.recall({ query: '甲', limit: 4 });
  assert.equal(receipt.results.length, 1); assert.equal(recalled[0]!.statement, '甲的位置是房间');
  assert.equal(recalled[0]!.validFrom, Date.parse(DAY + 'T00:00:00.000Z')); assert.deepEqual(recalled[0]!.trace, candidate.memories[0]!.trace);
  const body = databaseBodies(f.path); assert(!body.includes('RAW_PRIVATE_TAIL')); assert(!body.includes('甲在房间')); assert(body.includes(PERCEPTUAL_MEMORY_SOURCE_MARKER));
  const fact = memoryTraceFactRow(recalled[0]!); assert.equal(fact.status, 'COMPLETE');
  assert.equal(fact.memory.originalText, '甲的位置是房间'); assert.equal(fact.memory.observedAt, 1_000_000); assert.notEqual(fact.memory.observedAt, recalled[0]!.recordedAt);
  assert.equal(fact.mentions[0]!.unresolved, true); assert.equal(fact.mentions[0]!.identity, null);
  assert.equal(fact.facts[0]!.time.kind, 'unresolved'); assert.equal(fact.facts[0]!.relation, '位置'); assert(memoryFactPassages([fact]).length > 0);
  assert.throws(() => control.approve({ candidateSha256: candidate.candidateSha256, itemIds: [0], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
  await assert.rejects(() => formed(controller(cycle.owner, f.store, f.run, model.config)), /PERCEPTUAL_ALREADY_CONSUMED/); assert.equal(model.wires.length, 1);
});

test('unread arrival is not input; actual READ receipt supplies text and copied owners confer no access', async t => {
  const root = directory(t, 'READ selection'), cycle = nativeCycle(t, root), f = ram(t, root);
  assert.equal(cycle.owner.receive({ iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq: cycle.next(),
    device: 'chat', item: 'opaque-item', sender_label: 'Reader', t_arrival: 100, clock: CLOCK, size: 'short' }).outcome, 'ADMITTED');
  assert.equal(readPerceptualMemoryInput(cycle.owner, 0), null);
  assert.throws(() => readPerceptualMemoryInput({ ...cycle.owner }, 0), /PERCEPTUAL_MEMORY_OWNER_REQUIRED/);
  const model = scripted([modelItem()]), control = controller(cycle.owner, f.store, f.run, model.config);
  await assert.rejects(() => formed(control), /PERCEPTUAL_MEMORY_NOT_KNOWN/); assert.equal(model.wires.length, 0);
  const snapshot = cycle.owner.port.capture();
  cycle.owner.port.commit({ requestId: 'synthetic-read', snapshot, action: { kind: 'read', item: snapshot.readableItems[0]! }, validateBeforeSend: () => true });
  const command = cycle.sent[0] as ReadCommand; assert.equal(command.kind, 'read'); cycle.wall.advanceTo(1001); cycle.mono.advanceTo(1001);
  assert.equal(cycle.owner.receive({ iface: EDGE_IFACE, kind: 'read_result', body_id: BODY, session: SESSION, seq: cycle.next(),
    action: command.action, nonce: command.nonce, device: command.device, item: command.item, sender_label: 'Reader',
    text: '甲在房间', from: command.from, upto: 4, total: 9, complete: false, read_s: 1,
    interrupted_by: 'speech_to_her', t_start: 100, t_end: 101, clock: CLOCK }).outcome, 'ADMITTED');
  const candidate = await formed(control); assert.equal(candidate.record.percept, 'read'); assert.equal(candidate.record.readAction, command.action);
  assert.equal(candidate.record.contentUnits, 4); assert.equal(candidate.record.receivedAtMs, 1_001_000);
  approve(control, candidate); assert.equal(control.recall({ query: '甲', limit: 1 }).length, 1);
  assert.equal(JSON.parse(JSON.parse(model.wires[0]!).messages[1].content).dialogue.turns[0].text, '甲在房间');
});

test('transient-text permission, owner lifetime and abort are checked before raw calls', async t => {
  const root = directory(t, 'permission lifecycle'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('甲在房间'); const model = scripted([modelItem()]);
  const denied = controller(cycle.owner, f.store, f.run, model.config, { transientRawText: false, publish: true, invalidate: true, recall: true });
  await assert.rejects(() => formed(denied), /PERCEPTUAL_MEMORY_PERMISSION/); assert.equal(model.wires.length, 0);
  const control = controller(cycle.owner, f.store, f.run, model.config), aborted = new AbortController(); aborted.abort();
  await assert.rejects(() => control.form({ historyIndex: 0, requestId: 'aborted', language: 'zh', date: DAY, targetSourceRefs: [], signal: aborted.signal }));
  assert.equal(model.wires.length, 0); cycle.owner.close(); await assert.rejects(() => formed(control), /PERCEPTUAL_CLOSED/); assert.equal(model.wires.length, 0);
});

test('bad quote spares independent items while invalid corrections and dependencies retain suppression', async t => {
  const root = directory(t, 'partial refusal closure'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('alpha beta');
  const items = [modelItem(0, 'alpha', 'incorrect-A'), modelItem(1, 'not-present', 'correction-B', { op: 'correct', targets: [0] }),
    modelItem(2, 'alpha', 'withdraw-B', { op: 'withdraw', targets: [1] }), modelItem(3, 'beta', 'independent-C'),
    modelItem(4, 'beta', 'dependent-D', { op: 'change', targets: [1] })];
  const model = scripted(items, { itemPolicy: 'reject-invalid-v1' }), control = controller(cycle.owner, f.store, f.run, model.config), c = await formed(control);
  assert.deepEqual(c.rejected.map(r => [r.id, r.reason]), [[1, 'QUOTE_NOT_FOUND'], [2, 'DEPENDENCY_REJECTED'], [4, 'DEPENDENCY_REJECTED']]);
  assert.deepEqual(c.suppressedItemIds, [0, 1]); assert.deepEqual(c.memories.map(m => m.itemId), [3]); assert.deepEqual(c.topology[1], { id: 1, op: 'correct', targets: [0] });
  assert.throws(() => control.approve({ candidateSha256: c.candidateSha256, itemIds: [0], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
  assert.deepEqual(approve(control, c).results.map(r => r.itemId), [3]);
  const bodies = databaseBodies(f.path); assert(!bodies.includes('incorrect-A')); assert(!bodies.includes('correction-B')); assert(bodies.includes('QUOTE_NOT_FOUND')); assert(bodies.includes('DEPENDENCY_REJECTED'));
});

test('ambiguous quotes refuse and malformed control topology cannot be salvaged', async () => {
  assert.deepEqual(locateFormationQuote('😀甲在房间', '甲在房间'), { start: 2, end: 6 });
  assert.throws(() => locateFormationQuote('甲 甲', '甲')); assert.throws(() => locateFormationQuote('😀甲', '\ud83d'));
  const d = { dialogueId: 'quotes', lang: 'zh' as const, date: DAY, turns: [{ lang: 'zh' as const, speaker: 'partner' as const, text: '甲 甲 乙' }] };
  const model = scripted([modelItem(0, '甲'), modelItem(1, '乙')], { itemPolicy: 'reject-invalid-v1' });
  const result = await createMemoryFormation(model.config).form({ dialogue: d, requestId: 'quotes', signal: signal() });
  assert.equal(result.status, 'COMPLETE'); if (result.status !== 'COMPLETE') return;
  assert.deepEqual(result.actions.items.map(i => i.id), [1]); assert.equal(result.actions.validation!.rejected[0]!.reason, 'QUOTE_AMBIGUOUS');
  const malformed = scripted([modelItem(0, '乙'), modelItem(1, '乙', 'bad', { op: 'correct', targets: [99] })], { itemPolicy: 'reject-invalid-v1' });
  const rejected = await createMemoryFormation(malformed.config).form({ dialogue: d, requestId: 'topology', signal: signal() });
  assert.equal(rejected.status, 'INCOMPLETE'); if (rejected.status === 'INCOMPLETE') assert.equal(rejected.reason, 'EXTRACTION_INVALID');
});

test('approval cannot add facts, alter a trace or invalidate an unselected source', async t => {
  const root = directory(t, 'approval binding'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('甲在房间');
  const control = controller(cycle.owner, f.store, f.run, scripted([modelItem()]).config), c = await formed(control);
  assert(Object.isFrozen(c.memories[0]!.trace.semantics));
  assert.throws(() => control.approve({ candidateSha256: 'f'.repeat(64), itemIds: [0], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
  assert.throws(() => control.approve({ candidateSha256: c.candidateSha256, itemIds: [0], invalidations: [], semantics: semantic('forged', 'value') } as never));
  assert.throws(() => control.approve({ candidateSha256: c.candidateSha256, itemIds: [0], invalidations: [{ itemId: 0, sourceRef: { id: 'unselected', revision: 1 } }] }), /FORMATION_APPROVAL_MISMATCH/);
  assert.equal(f.store.search(f.run, '甲').length, 0); approve(control, c);
});
test('A -> corrected B -> withdrawal of B never resurrects A, including cold Store and native journal reopen', async t => {
  const root = directory(t, 'correction withdrawal cold'), cycle = nativeCycle(t, root), path = join(root, 'memory.sqlite');
  let store = new MemoryStore(path, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } });
  let closed = false; t.after(() => { if (!closed) store.close(); });
  const scope = store.ensureScope(WHO); let run = store.beginRun(scope);
  cycle.heard('甲在旧屋'); let model = scripted([modelItem(0, '甲在旧屋', '甲的位置是旧屋', { semantics: semantic('甲', '旧屋') })]);
  let control = controller(cycle.owner, store, run, model.config), c = await formed(control);
  const recordA = c.record, a = approve(control, c), refA = a.results[0]!.ref;
  cycle.heard('更正：甲在新屋'); model = scripted([modelItem(0, '甲在新屋', '甲的位置是新屋', { op: 'correct', semantics: semantic('甲', '新屋') })]);
  control = controller(cycle.owner, store, run, model.config); c = await formed(control, 1, [a.sourceRef]);
  const recordB = c.record, b = approve(control, c, [{ itemId: 0, sourceRef: a.sourceRef }]), refB = b.results[0]!.ref;
  run = store.beginRun(store.scope(scope.id)); assert.equal(store.read(run, refA), null); assert(store.read(run, refB));
  assert.deepEqual(store.read(run, refB)!.sourceRefs, [b.sourceRef], 'new memory has no invalid-old-source dependency');
  cycle.heard('撤回新屋这条说法'); model = scripted([modelItem(0, '撤回新屋', '撤回新屋的位置说法', { op: 'withdraw', semantics: semantic('甲', '新屋') })]);
  control = controller(cycle.owner, store, run, model.config); c = await formed(control, 2, [b.sourceRef]);
  assert.equal(c.memories.length, 0); approve(control, c, [{ itemId: 0, sourceRef: b.sourceRef }]);
  run = store.beginRun(store.scope(scope.id)); assert.equal(store.read(run, refA), null); assert.equal(store.read(run, refB), null);
  store.close(); closed = true; cycle.owner.close();
  store = new MemoryStore(path, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } }); closed = false;
  run = store.beginRun(store.scope(scope.id)); const reopened = createPerceptualCycle(cycle.options); t.after(() => reopened.close());
  assert.equal(store.read(run, refA), null); assert.equal(store.read(run, refB), null);
  assert.equal(store.readPerceptualMemoryReceipt(run, recordA)!.currentStatus, 'revoked'); assert.equal(store.readPerceptualMemoryReceipt(run, recordB)!.currentStatus, 'revoked');
  const noReplay = scripted([modelItem()]); await assert.rejects(() => formed(controller(reopened, store, run, noReplay.config)), /PERCEPTUAL_ALREADY_CONSUMED/);
  assert.equal(noReplay.wires.length, 0); assert.equal(store.search(run, '旧屋').length, 0); assert.equal(store.search(run, '新屋').length, 0);
});

test('late SQL failure rolls back invalidation, ledger, new once slot and publication together', async t => {
  const root = directory(t, 'atomic late failure'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('甲在旧屋');
  let control = controller(cycle.owner, f.store, f.run, scripted([modelItem(0, '甲在旧屋', '甲的位置是旧屋')]).config);
  let c = await formed(control); const a = approve(control, c), oldHighWater = f.store.revocationHighWater();
  cycle.heard('更正甲在新屋'); control = controller(cycle.owner, f.store, f.run, scripted([modelItem(0, '甲在新屋', '甲的位置是新屋', { op: 'correct' })]).config);
  c = await formed(control, 1, [a.sourceRef]);
  // Real SQL abort at the later memory INSERT, after invalidation, in this test-owned database only.
  const fault = new DatabaseSync(f.path);
  fault.exec("CREATE TRIGGER synthetic_reject_trace BEFORE INSERT ON nodes WHEN NEW.type='memory' BEGIN SELECT RAISE(ABORT,'synthetic late publish failure'); END;");
  try { assert.throws(() => approve(control, c, [{ itemId: 0, sourceRef: a.sourceRef }]), /synthetic late publish failure/); }
  finally { fault.exec('DROP TRIGGER synthetic_reject_trace'); fault.close(); }
  assert(f.store.read(f.run, a.results[0]!.ref)); assert.equal(f.store.revocationHighWater(), oldHighWater);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run, c.record), null); assert.equal(f.store.search(f.run, '新屋').length, 0);
  assert.throws(() => approve(control, c, [{ itemId: 0, sourceRef: a.sourceRef }]), /FORMATION_APPROVAL_MISMATCH/);
  assert.throws(() => control.discard({ candidateSha256: c.candidateSha256 }), /FORMATION_APPROVAL_MISMATCH/);
  await assert.rejects(() => formed(control, 1, [a.sourceRef]), /PERCEPTUAL_FORM_ALREADY_ATTEMPTED/);
});

test('legacy paths cannot turn a percept marker into source text or replace its source revision', async t => {
  const root = directory(t, 'legacy isolation'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('甲在房间');
  const control = controller(cycle.owner, f.store, f.run, scripted([modelItem()]).config), receipt = approve(control, await formed(control));
  const job = f.store.beginJob(f.run, [receipt.sourceRef]), lease = f.store.claimLease(f.run, job.id);
  assert.throws(() => f.store.jobEvidence(f.run, job.id, lease.token), /PERCEPTUAL_RAW_CONTENT_UNAVAILABLE/);
  assert.throws(() => f.store.propose(f.run, job.id, lease.token, { kind: 'claim', basis: 'observation', statement: 'invented quote', validFrom: null, validTo: null }), /PERCEPTUAL_ATOMIC_PUBLICATION_REQUIRED/);
  assert.throws(() => f.store.reviseEvent(f.run, receipt.sourceRef, { speakerId: BODY, speakerRole: 'sensor', mode: 'observation', selectedText: 'old bytes', occurredAt: null }), /PERCEPTUAL_SOURCE_IMMUTABLE/);
});

test('trace corruption refuses cold image inspection and Store construction', async t => {
  const root = directory(t, 'cold extension validation'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('甲在房间');
  const control = controller(cycle.owner, f.store, f.run, scripted([modelItem()]).config), receipt = approve(control, await formed(control));
  const db = coldSnapshotCopy(root, 'cold-tamper', f.store);
  try {
    const valid = db.serialize(); assert.equal(inspectMemoryImage(valid, 3).schema, 3);
    const cold = new MemoryStore(':memory:', { schemaVersion: 3, image: valid, clock: { wall: () => NOW, monotonic: () => 0 } });
    try { assert.equal(cold.read(cold.beginRun(f.scope), receipt.results[0]!.ref)!.statement, '甲的位置是房间'); }
    finally { cold.close(); }
    const row = db.prepare('SELECT body FROM nodes WHERE id=?').get(receipt.results[0]!.ref.id)!;
    const body = JSON.parse(row.body as string); body.trace.source.contentSha256 = 'malformed';
    editColdSnapshot(db, () => { db.prepare('UPDATE nodes SET body=? WHERE id=?').run(JSON.stringify(body), receipt.results[0]!.ref.id); });
    const corrupted = db.serialize();
    assert.throws(() => inspectMemoryImage(corrupted, 3), /MEMORY_TRACE|WF1_DIGEST/);
    assert.throws(() => new MemoryStore(':memory:', { schemaVersion: 3, image: corrupted }), /MEMORY_TRACE|WF1_DIGEST/);
  } finally { db.close(); }
});

test('escaped JSON trace keys retain cold validation of digests and native provenance', async t => {
  const root = directory(t, 'escaped cold trace keys'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('甲在房间');
  const control = controller(cycle.owner, f.store, f.run, scripted([modelItem()]).config), receipt = approve(control, await formed(control));
  const escaped = (body: unknown) => JSON.stringify(body).replace('"traceSource":', '"trace\\u0053ource":').replace('"trace":', '"tr\\u0061ce":');
  for (const defect of ['trace-digest', 'source-digest', 'provenance'] as const) {
    const db = coldSnapshotCopy(root, 'escaped-' + defect, f.store);
    try {
      const event = JSON.parse(db.prepare('SELECT body FROM nodes WHERE id=?').get(receipt.sourceRef.id)!.body as string);
      const memory = JSON.parse(db.prepare('SELECT body FROM nodes WHERE id=?').get(receipt.results[0]!.ref.id)!.body as string);
      const write = () => editColdSnapshot(db, () => {
        db.prepare('UPDATE nodes SET body=? WHERE id=?').run(escaped(event), receipt.sourceRef.id);
        db.prepare('UPDATE nodes SET body=? WHERE id=?').run(escaped(memory), receipt.results[0]!.ref.id);
      });
      write(); const valid = db.serialize(); assert.equal(inspectMemoryImage(valid, 3).schema, 3);
      const cold = new MemoryStore(':memory:', { schemaVersion: 3, image: valid, clock: { wall: () => NOW, monotonic: () => 0 } });
      try { const trace = cold.read(cold.beginRun(f.scope), receipt.results[0]!.ref)!.trace!;
        assert(trace.version === 1); assert.equal(trace.source.contentSha256, sha('甲在房间')); }
      finally { cold.close(); }
      if (defect === 'trace-digest') memory.trace.source.contentSha256 = 'malformed';
      else if (defect === 'source-digest') event.traceSource.record.contentSha256 = 'malformed';
      else memory.trace.source.session = 'forged-native-session';
      write(); const invalid = db.serialize();
      assert.throws(() => inspectMemoryImage(invalid, 3), /MEMORY_TRACE|WF1_DIGEST/);
      assert.throws(() => new MemoryStore(':memory:', { schemaVersion: 3, image: invalid }), /MEMORY_TRACE|WF1_DIGEST/);
    } finally { db.close(); }
  }
});

test('phase budgets bind actual effort, complete byte admission and publication projection', async () => {
  const bank = { sourceSha256: 'c'.repeat(64), encoder: ENCODER,
    records: [{ memoryId: 'prior', sourceEventId: 'prior-event', lang: 'zh' as const, kind: 'fact' as const, basis: 'observation',
      statement: '甲的位置', createdAt: DAY + 'T00:00:00Z', validFrom: DAY, validTo: null, revoked: false }], embeddings: [{ memoryId: 'prior', embedding: unit }] };
  const phaseBudgets = { extraction: { maxTokens: 4096, maxFinalBytes: 16384 }, conflict: { maxTokens: 8192, maxFinalBytes: 32768 } };
  const d = { dialogueId: 'phase-budget', lang: 'zh' as const, date: DAY, turns: [{ lang: 'zh' as const, speaker: 'partner' as const, text: '甲在房间' }] };
  const m = scripted([modelItem()], { bank, phaseBudgets }, { maxTokens: 8192, maxFinalBytes: 32768, maxResponseBytes: 131072 }, 18000);
  const result = await createMemoryFormation(m.config).form({ dialogue: d, requestId: 'phase', signal: signal() });
  assert.equal(result.status, 'COMPLETE'); if (result.status !== 'COMPLETE') return;
  assert.deepEqual(m.wires.map(w => JSON.parse(w).max_tokens), [4096, 8192]); assert.deepEqual(result.receipts.calls.map(c => c.raw!.actualMaxTokens), [4096, 8192]);
  const projection = projectFormationPublication({ dialogue: d, completeUtf8: JSON.stringify(result), extractionRequest: {
    model: m.config.rawConfig.model, maxTokens: 8192, phaseBudgets, structuredOutput: 'json-schema-v1', evidenceMode: 'quote-v1', semanticMode: 'subject-relation-v1' } });
  assert.equal(projection.contributors[0]![0]!.id, 0);
  const tooSmall = scripted([modelItem()], { bank, phaseBudgets: { ...phaseBudgets, conflict: { maxTokens: 8192, maxFinalBytes: 16384 } } },
    { maxTokens: 8192, maxFinalBytes: 32768, maxResponseBytes: 131072 }, 18000);
  const refused = await createMemoryFormation(tooSmall.config).form({ dialogue: d, requestId: 'no-truncate', signal: signal() });
  assert.equal(refused.status, 'INCOMPLETE'); if (refused.status === 'INCOMPLETE') assert.equal(refused.reason, 'CONFLICT_INVALID');
  const context = scripted([modelItem()], { bank, phaseBudgets, budget: { contextTokens: 8192, countPromptTokens: () => 1 } },
    { maxTokens: 8192, maxFinalBytes: 32768, maxResponseBytes: 131072 });
  const noRoom = await createMemoryFormation(context.config).form({ dialogue: d, requestId: 'no-context', signal: signal() });
  assert.equal(noRoom.status, 'INCOMPLETE'); if (noRoom.status === 'INCOMPLETE') assert.equal(noRoom.reason, 'REQUEST_BUDGET');
  assert.equal(context.wires.length, 1);
});

test('absent modes preserve the original offset wire and whole-result rejection', async () => {
  const d = { dialogueId: 'legacy', lang: 'zh' as const, date: DAY, turns: [{ lang: 'zh' as const, speaker: 'partner' as const, text: '甲在房间' }] };
  const legacy: FormationItem = { id: 0, op: 'assert', kind: 'fact', statement: '甲在房间', validFrom: DAY, validTo: null, targets: [], evidence: [{ turn: 0, start: 0, end: 4 }] };
  const made = scripted([legacy]), { semanticMode: _s, evidenceMode: _e, structuredOutput: _f, ...plain } = made.config;
  const result = await createMemoryFormation(plain).form({ dialogue: d, requestId: 'legacy', signal: signal() }); assert.equal(result.status, 'COMPLETE');
  const wire = JSON.parse(made.wires[0]!); assert.equal(wire.messages[0].content, MEMORY_FORMATION_EXTRACTION_PROMPT); assert.equal(Object.hasOwn(wire, 'response_format'), false);
  if (result.status === 'COMPLETE') { assert.equal(Object.hasOwn(result.actions, 'validation'), false); assert.deepEqual(result.actions.items, [legacy]); }
  const bad = scripted([legacy, { ...legacy, id: 1, evidence: [{ turn: 0, start: 9, end: 10 }] }]);
  const { semanticMode: _s2, evidenceMode: _e2, structuredOutput: _f2, ...legacyBad } = bad.config;
  assert.equal((await createMemoryFormation(legacyBad).form({ dialogue: d, requestId: 'bad-legacy', signal: signal() })).status, 'INCOMPLETE');
});

test('unknown semantic fields do not become fabricated structured facts', async t => {
  const root = directory(t, 'unknown semantic mapping'), cycle = nativeCycle(t, root), f = ram(t, root); cycle.heard('可能有人在房间');
  const control = controller(cycle.owner, f.store, f.run, scripted([modelItem(0, '可能有人在房间', '有人可能在房间', {
    semantics: { subject: null, relation: null, value: null, polarity: 'unknown', modality: 'uncertain' },
  })]).config); approve(control, await formed(control));
  const row = memoryTraceFactRow(control.recall({ query: '房间', limit: 1 })[0]!);
  assert.equal(row.status, 'INCOMPLETE'); assert.equal(row.reason, 'UNRESOLVED_TRACE_SEMANTICS'); assert.deepEqual(row.facts, []);
});

test('AnchoredVault retains traces and native tombstones in a fresh child process', async t => {
  const root = directory(t, 'anchored child cold'), cycle = nativeCycle(t, root), keys = generateKeySet();
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'authority-domain' };
  const authority = LocalSqliteAuthority.create(authorityConfig);
  const config = { directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic-trace', storageDomain: 'payload-domain', schemaVersion: 3 as const };
  const vault = AnchoredVault.create({ ...config, authority, keys }, 0, { clock: { wall: () => NOW, monotonic: () => 0 } });
  let closed = false; t.after(() => { if (!closed) { vault.close(); authority.close(); } });
  const store = vault.store, scope = store.ensureScope(WHO); let run = store.beginRun(scope); cycle.heard('甲在旧屋 RAW_COLD_ONLY');
  let control = controller(cycle.owner, store, run, scripted([modelItem(0, '甲在旧屋', '甲的位置是旧屋')]).config);
  let candidate = await formed(control); const oldRecord = candidate.record, old = approve(control, candidate);
  cycle.heard('更正甲在新屋 RAW_NEW_ONLY');
  control = controller(cycle.owner, store, run, scripted([modelItem(0, '甲在新屋', '甲的位置是新屋', { op: 'correct' })]).config);
  candidate = await formed(control, 1, [old.sourceRef]); const current = approve(control, candidate, [{ itemId: 0, sourceRef: old.sourceRef }]);
  run = store.beginRun(store.scope(scope.id)); const memory = store.read(run, current.results[0]!.ref)!;
  vault.close(); authority.close(); closed = true;
  const child = `
import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { AnchoredVault } from ${JSON.stringify(new URL('../src/anchored-vault.ts', import.meta.url).href)};
import { LocalSqliteAuthority } from ${JSON.stringify(new URL('../src/local-sqlite-authority.ts', import.meta.url).href)};
const chunks=[];for await(const c of process.stdin)chunks.push(c);const i=JSON.parse(Buffer.concat(chunks).toString('utf8'));
const authority=LocalSqliteAuthority.open(i.authority);
const keys={version:2,keyEpoch:i.keys.keyEpoch,storageDEK:Buffer.from(i.keys.storageDEK,'base64'),ingressKey:Buffer.from(i.keys.ingressKey,'base64')};
const vault=AnchoredVault.open({...i.config,authority,keys},0,{clock:{wall:()=>i.now,monotonic:()=>0}});
try{const s=vault.store,run=s.beginRun(s.scope(i.scopeId));assert.notEqual(process.pid,i.parentPid);
assert.equal(s.read(run,i.oldRef),null);assert.equal(s.readPerceptualMemoryReceipt(run,i.oldRecord).currentStatus,'revoked');
assert.deepEqual(s.read(run,i.currentRef).trace,i.trace);assert.equal(s.read(run,i.currentRef).statement,'甲的位置是新屋');
const db=new DatabaseSync(':memory:');try{db.deserialize(s.snapshot());const bodies=JSON.stringify(db.prepare('SELECT body,search_text FROM nodes').all());
assert.equal(bodies.includes('RAW_COLD_ONLY'),false);assert.equal(bodies.includes('RAW_NEW_ONLY'),false);}finally{db.close();}
process.stdout.write(JSON.stringify({status:'PASS',pid:process.pid}));}finally{vault.close();authority.close();}`;
  const result = spawnSync(process.execPath, ['--input-type=module', '-e', child], { encoding: 'utf8', windowsHide: true,
    timeout: 30_000, maxBuffer: 1024 * 1024, input: JSON.stringify({ authority: authorityConfig, config, now: NOW,
      scopeId: scope.id, parentPid: process.pid, oldRef: old.results[0]!.ref, oldRecord, currentRef: current.results[0]!.ref,
      trace: memory.trace, keys: { keyEpoch: keys.keyEpoch, storageDEK: Buffer.from(keys.storageDEK).toString('base64'), ingressKey: Buffer.from(keys.ingressKey).toString('base64') } }) });
  assert.equal(result.status, 0, result.stderr); assert.equal(JSON.parse(result.stdout).status, 'PASS');
});
test('refused original IDs stay sparse through retrieval, conflict input and COMPLETE projection', async () => {
  const bank = { sourceSha256: 'c'.repeat(64), encoder: ENCODER,
    records: [{ memoryId: 'prior', sourceEventId: 'prior-event', lang: 'zh' as const, kind: 'fact' as const, basis: 'observation',
      statement: '乙', createdAt: DAY + 'T00:00:00Z', validFrom: DAY, validTo: null, revoked: false }], embeddings: [{ memoryId: 'prior', embedding: unit }] };
  const d = { dialogueId: 'sparse', lang: 'zh' as const, date: DAY, turns: [{ lang: 'zh' as const, speaker: 'partner' as const, text: '甲 甲 乙' }] };
  const m = scripted([modelItem(0, '甲'), modelItem(1, '乙', '乙的位置是房间')], { bank, itemPolicy: 'reject-invalid-v1' });
  const result = await createMemoryFormation(m.config).form({ dialogue: d, requestId: 'sparse', signal: signal() });
  assert.equal(result.status, 'COMPLETE'); if (result.status !== 'COMPLETE') return;
  assert.equal(result.receipts.encodeInvocations, 1); assert.equal(result.receipts.rawInvocations, 2);
  const conflict = JSON.parse(JSON.parse(m.wires[1]!).messages[1].content); assert.deepEqual(conflict.items.map((item: { id: number }) => item.id), [1]);
  const projected = projectFormationPublication({ dialogue: d, completeUtf8: JSON.stringify(result), extractionRequest: {
    model: m.config.rawConfig.model, maxTokens: 4096, structuredOutput: 'json-schema-v1', evidenceMode: 'quote-v1',
    semanticMode: 'subject-relation-v1', itemPolicy: 'reject-invalid-v1' } });
  assert.deepEqual(projected.items!.map(item => item.id), [1]); assert.deepEqual(projected.validation!.rejected.map(item => item.id), [0]);
});

test('formed day bounds control original recall and map only explicit processed-statement dates', async t => {
  const root = directory(t, 'explicit validity'), cycle = nativeCycle(t, root), f = ram(t, root);
  const statement = '甲在2026-11-08至2026-11-10位于房间';
  cycle.heard('记录：' + statement + '。', { clock: 'unanchored-synthetic-clock' });
  const control = controller(cycle.owner, f.store, f.run, scripted([modelItem(0, statement, statement,
    { validFrom: '2026-11-08', validTo: '2026-11-10' })]).config);
  const c = await formed(control); assert.equal(c.record.observedAtMs, null);
  const receipt = approve(control, c), ref = receipt.results[0]!.ref, record = f.store.read(f.run, ref)!;
  assert.equal(record.validFrom, Date.parse('2026-11-08T00:00:00.000Z'));
  assert.equal(record.validTo, Date.parse('2026-11-11T00:00:00.000Z'));
  assert.equal(f.store.read(f.run, ref, Date.parse('2026-11-07T23:59:59.999Z')), null);
  assert.equal(f.store.read(f.run, ref, Date.parse('2026-11-11T00:00:00.000Z')), null);
  const row = memoryTraceFactRow(record); assert.equal(row.status, 'COMPLETE');
  assert.equal(row.facts[0]!.time.kind, 'explicit'); assert.equal(row.facts[0]!.time.start, '2026-11-08T00:00:00.000Z');
  assert(record.trace?.version === 1);
  assert.equal(row.facts[0]!.time.end, '2026-11-11T00:00:00.000Z'); assert.equal(record.trace!.source.observedAtMs, null);
  assert(memoryFactPassages([row]).length > 0);
});
