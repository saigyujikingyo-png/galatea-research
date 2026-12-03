import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import type { TestContext } from 'node:test';
import type { SourceRef } from '../src/contracts.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, ReadCommand } from '../src/edge-percept-contract.ts';
import type { FormationEncoderIdentity, FormationItem, MemoryFormationConfig } from '../src/memory-formation.ts';
import type { PerceptualMemoryInvalidation, PerceptualMemorySource } from '../src/memory-trace.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import { createPerceptualMemoryFormation } from '../src/perceptual-memory-formation.ts';
import type { PerceptualMemoryCandidate, PerceptualMemoryFormation } from '../src/perceptual-memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../src/raw-text-http.ts';
import { MemoryStore } from '../src/store.ts';

// Synthetic ingress and RawText/embedding boundaries; real cycle, HTTP codec, formation, projection and Store.
// Retain portable fixtures. The runner owns TEMP/TMP/TMPDIR; no local paths or source bodies are logged.
const DAY = '2026-11-09', NOW = Date.parse(DAY + 'T12:00:00.000Z');
const BODY = 'synthetic-body', SESSION = 'synthetic-session', CLOCK = 'synthetic-clock';
const ENCODER: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const unit = Array.from({ length: 384 }, (_, i) => Number(i === 0));
const BANK: MemoryFormationConfig['bank'] = { sourceSha256: 'c'.repeat(64), encoder: ENCODER,
  records: [{ memoryId: 'synthetic-prior', sourceEventId: 'synthetic-prior-event', lang: 'zh', kind: 'fact', basis: 'observation',
    statement: '既有合成位置', createdAt: DAY + 'T00:00:00Z', validFrom: DAY, validTo: null, revoked: false }],
  embeddings: [{ memoryId: 'synthetic-prior', embedding: unit }] };
const sha = (text: string) => createHash('sha256').update(text, 'utf8').digest('hex');
type QuoteItem = Omit<FormationItem, 'evidence'> & { evidence: readonly { turn: number; quote: string }[] };
function item(id = 0, quote = '甲在房间', statement = '甲的位置是房间', extra: Partial<QuoteItem> = {}): QuoteItem {
  return { id, op: 'assert', kind: 'fact', statement, validFrom: DAY, validTo: null, targets: [], evidence: [{ turn: 0, quote }],
    semantics: { subject: { text: '甲', kind: 'named' }, relation: '位置', value: { kind: 'text', text: '房间', unit: null },
      polarity: 'positive', modality: 'asserted' }, ...extra };
}
function offsetItem(id: number, start: number, end: number, statement = '甲的位置是房间'): FormationItem {
  return { ...item(id, '', statement), evidence: [{ turn: 0, start, end }] };
}
function scripted(items: readonly unknown[], options: Partial<MemoryFormationConfig> = {}, raw: Partial<RawTextHttpConfig> = {}, conflictPadding = 0) {
  const wires: string[] = [], embeddingQueries: string[] = [];
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-default-formation', maxTokens: 4096, ...raw };
  const handle = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    assert.equal(typeof init?.body, 'string'); wires.push(init!.body as string);
    const wire = JSON.parse(wires.at(-1)!) as { messages: { content: string }[] };
    const payload = JSON.parse(wire.messages[1]!.content) as { dialogue: { dialogueId: string }; pageId?: number };
    const content = payload.pageId === undefined
      ? JSON.stringify({ version: 1, dialogueId: payload.dialogue.dialogueId, items })
      : JSON.stringify({ version: 1, dialogueId: payload.dialogue.dialogueId, pageId: payload.pageId, relations: [] }) + ' '.repeat(conflictPadding);
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content } }] }),
      { headers: { 'content-type': 'application/json' } });
  } });
  // Neither native default is supplied by this fixture.
  const config: MemoryFormationConfig = { rawText: handle.port, rawConfig, encoder: ENCODER,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder: ENCODER, embeddings: [] },
    embedding: { async encode(request) { embeddingQueries.push(request.query); return { query: unit, candidates: [] }; } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1', ...options };
  return { config, wires, embeddingQueries };
}
function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'perceptual-memory-defaults-')), path = join(root, 'memory.sqlite');
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, suite: 'perceptual-memory-defaults', retain: true }) + '\n');
  const perception = join(root, 'perception'); mkdirSync(perception, { mode: 0o700 });
  const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000), sent: EffectorCommand[] = [];
  const cycle = createPerceptualCycle({ instanceDirectory: perception, journalId: 'synthetic-journal',
    body: { body_id: BODY, label: 'synthetic' }, clock: wall.sample, monotonic: mono.sample,
    send(command) { sent.push(command); return 'handed_over'; } });
  t.after(() => cycle.close());
  const store = new MemoryStore(path, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } });
  t.after(() => store.close());
  const scope = store.ensureScope({ tenantId: 'synthetic', subjectId: 'subject', personaId: 'native-defaults', relationshipId: 'test' });
  const run = () => store.beginRun(store.scope(scope.id));
  let sequence = 0; const next = () => ++sequence, probe = cycle.probe();
  assert.equal(cycle.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: next(),
    nonce: probe.nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  function heard(content: string) {
    const record: HeardRecord = { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: next(),
      artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100,
      clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: sequence, content, confidence: 0.7,
      alternatives: [], lang: 'zh', affect_other: null, events: [], track_id: 'synthetic-track', speaker_hyp: null,
      addressed: { value: 'to_her', confidence: 0.8 }, retain: 'text', self_output: false, raw_ref: null };
    assert.equal(cycle.receive(record).outcome, 'ADMITTED');
  }
  function read(content: string) {
    assert.equal(cycle.receive({ iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq: next(),
      device: 'chat', item: 'synthetic-item', sender_label: 'Synthetic', t_arrival: 100, clock: CLOCK, size: 'short' }).outcome, 'ADMITTED');
    assert.equal(readPerceptualMemoryInput(cycle, 0), null);
    const snapshot = cycle.port.capture();
    cycle.port.commit({ requestId: 'synthetic-read', snapshot, action: { kind: 'read', item: snapshot.readableItems[0]! }, validateBeforeSend: () => true });
    const command = sent[0] as ReadCommand; assert.equal(command.kind, 'read'); wall.advanceTo(1001); mono.advanceTo(1001);
    // READ cursors count code points; the formation evidence below must still use UTF-16 units.
    assert.equal(cycle.receive({ iface: EDGE_IFACE, kind: 'read_result', body_id: BODY, session: SESSION, seq: next(),
      action: command.action, nonce: command.nonce, device: command.device, item: command.item, sender_label: 'Synthetic',
      text: content, from: command.from, upto: [...content].length, total: [...content].length, complete: true, read_s: 1,
      interrupted_by: null, t_start: 100, t_end: 101, clock: CLOCK }).outcome, 'ADMITTED');
  }
  function open(items: readonly unknown[], options: Partial<MemoryFormationConfig> = {}, raw: Partial<RawTextHttpConfig> = {}, conflictPadding = 0) {
    const model = scripted(items, options, raw, conflictPadding);
    const control = createPerceptualMemoryFormation({ cycle, store, run: run(), formation: model.config, bindTraceProducer: bindSyntheticTraceProducer,
      permissions: { transientRawText: true, publish: true, invalidate: true, recall: true } });
    t.after(() => control.close()); return { ...model, control };
  }
  return { cycle, store, path, run, heard, read, open };
}
function input(historyIndex = 0, targetSourceRefs: readonly SourceRef[] = []) {
  return { historyIndex, requestId: 'synthetic-form-' + historyIndex, language: 'zh' as const, date: DAY,
    targetSourceRefs, signal: new AbortController().signal };
}
async function formed(control: PerceptualMemoryFormation, historyIndex = 0, targets: readonly SourceRef[] = []): Promise<PerceptualMemoryCandidate> {
  const result = await control.form(input(historyIndex, targets));
  assert.equal(result.status, 'FORMED_NOT_PUBLISHED'); assert(result.status === 'FORMED_NOT_PUBLISHED'); return result;
}
function approve(control: PerceptualMemoryFormation, candidate: PerceptualMemoryCandidate, itemIds: readonly number[],
  invalidations: readonly PerceptualMemoryInvalidation[] = []) {
  const result = control.approve({ candidateSha256: candidate.candidateSha256, itemIds, invalidations });
  assert(!('status' in result), 'this helper expects an actual publication'); return result;
}
function source(path: string, ref: SourceRef): PerceptualMemorySource {
  const db = new DatabaseSync(path, { readOnly: true });
  try {
    const row = db.prepare('SELECT body FROM nodes WHERE id=?').get(ref.id); assert(row);
    return (JSON.parse(row.body as string) as { traceSource: PerceptualMemorySource }).traceSource;
  } finally { db.close(); }
}
function evidenceFields(wire: string): unknown {
  return JSON.parse(wire).response_format.json_schema.schema.properties.items.items.properties.evidence.items.required;
}

for (const percept of ['heard', 'read'] as const) test(`native ${percept} defaults locate full Unicode quotes before explicit Store approval`, async t => {
  const f = fixture(t), original = '😀甲在房间🧭。SYNTHETIC_ONLY_TAIL'; f[percept](original);
  const m = f.open([item(0, '甲在房间🧭')]), c = await formed(m.control);
  assert.equal(Object.hasOwn(m.config, 'evidenceMode'), false); assert.equal(Object.hasOwn(m.config, 'itemPolicy'), false);
  assert.equal(c.record.percept, percept); assert.equal(c.record.contentUnits, original.length);
  assert.equal(c.memories[0]!.trace.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
  assert.deepEqual(c.memories[0]!.trace.contributors[0]!.spans, [{ start: 2, end: 8, quoteSha256: sha('甲在房间🧭') }]);
  assert.deepEqual(evidenceFields(m.wires[0]!), ['turn', 'quote']); assert.equal(JSON.parse(m.wires[0]!).max_tokens, 4096);
  assert.equal(c.extractionRecipeSha256, sha(m.wires[0]!)); assert.deepEqual(c.invocations, { raw: 1, embedding: 0 });
  assert.equal(f.store.search(f.run(), '甲').length, 0); assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), c.record), null);
  assert.equal(JSON.stringify(c).includes('SYNTHETIC_ONLY_TAIL'), false);
  const receipt = approve(m.control, c, [0]), stored = f.store.read(f.run(), receipt.results[0]!.ref)!;
  assert.equal(stored.statement, '甲的位置是房间'); assert.deepEqual(stored.trace, c.memories[0]!.trace);
  assert.deepEqual(m.control.recall({ query: '甲', limit: 4 }).map(row => row.statement), ['甲的位置是房间']);
  assert.deepEqual(f.store.readPerceptualMemoryReceipt(f.run(), c.record), receipt);
  assert.equal(JSON.stringify(source(f.path, receipt.sourceRef)).includes('SYNTHETIC_ONLY_TAIL'), false);
  assert.throws(() => approve(m.control, c, [0]), /FORMATION_APPROVAL_MISMATCH/);
});

const policies: readonly { name: string; options: Partial<MemoryFormationConfig>; quote: boolean; partial: boolean }[] = [
  { name: 'both omitted', options: {}, quote: true, partial: true },
  { name: 'evidence omitted with explicit all-or-nothing', options: { itemPolicy: 'all-or-nothing' }, quote: true, partial: false },
  { name: 'policy omitted with explicit quote', options: { evidenceMode: 'quote-v1' }, quote: true, partial: true },
  { name: 'policy omitted with explicit offsets', options: { evidenceMode: 'utf16-offsets' }, quote: false, partial: true },
  { name: 'explicit quote/reject', options: { evidenceMode: 'quote-v1', itemPolicy: 'reject-invalid-v1' }, quote: true, partial: true },
  { name: 'explicit quote/all', options: { evidenceMode: 'quote-v1', itemPolicy: 'all-or-nothing' }, quote: true, partial: false },
  { name: 'explicit offsets/reject', options: { evidenceMode: 'utf16-offsets', itemPolicy: 'reject-invalid-v1' }, quote: false, partial: true },
  { name: 'explicit legacy offsets/all', options: { evidenceMode: 'utf16-offsets', itemPolicy: 'all-or-nothing' }, quote: false, partial: false },
  { name: 'explicit undefined', options: { evidenceMode: undefined, itemPolicy: undefined } as unknown as Partial<MemoryFormationConfig>, quote: true, partial: true },
];
for (const p of policies) test(`native policy selection: ${p.name}`, async t => {
  const f = fixture(t); f.heard('😀甲在房间');
  const first = f.open([p.quote ? item() : offsetItem(0, 2, 6)], p.options), c = await formed(first.control);
  assert.deepEqual(evidenceFields(first.wires[0]!), p.quote ? ['turn', 'quote'] : ['turn', 'start', 'end']);
  assert.deepEqual(c.memories[0]!.trace.contributors[0]!.spans, [{ start: 2, end: 6, quoteSha256: sha('甲在房间') }]);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), c.record), null);
  const old = approve(first.control, c, [0]); assert.equal(f.store.read(f.run(), old.results[0]!.ref)!.statement, '甲的位置是房间');
  f.heard('乙在庭院');
  const mixed = f.open(p.quote ? [item(0, 'missing'), item(1, '乙在庭院', '乙的位置是庭院')]
    : [offsetItem(0, 99, 100), offsetItem(1, 0, 4, '乙的位置是庭院')], p.options);
  const result = await mixed.control.form(input(1));
  if (p.partial) {
    assert.equal(result.status, 'FORMED_NOT_PUBLISHED'); assert(result.status === 'FORMED_NOT_PUBLISHED');
    assert.deepEqual(result.rejected.map(row => row.id), [0]); assert.deepEqual(result.memories.map(row => row.itemId), [1]);
    assert.deepEqual(result.topology, [{ id: 0, op: 'assert', targets: [] }, { id: 1, op: 'assert', targets: [] }]);
    assert.equal(f.store.search(f.run(), '乙').length, 0);
    const receipt = approve(mixed.control, result, [1]); assert.deepEqual(receipt.results.map(row => row.itemId), [1]);
    assert.equal(f.store.read(f.run(), receipt.results[0]!.ref)!.statement, '乙的位置是庭院');
  } else {
    assert.deepEqual(result, { status: 'INCOMPLETE', reason: 'EXTRACTION_INVALID', invocations: { raw: 1, embedding: 0 } });
    assert.throws(() => mixed.control.approve({ candidateSha256: 'f'.repeat(64), itemIds: [1], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
    assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), readPerceptualMemoryInput(f.cycle, 1)!.record), null);
    assert.equal(f.store.search(f.run(), '乙').length, 0);
  }
  assert.equal(mixed.wires.length, 1); assert(f.store.read(f.run(), old.results[0]!.ref));
});

test('default rejection keeps sparse IDs and target order through retrieval, conflict and Store', async t => {
  const f = fixture(t); f.heard('甲 甲 乙在庭院');
  const m = f.open([item(0, '甲'), item(1, '乙在庭院', '乙的位置是庭院'), item(2, 'missing'),
    item(3, '乙在庭院', '乙仍在庭院', { op: 'change', targets: [1] }),
    item(4, '乙在庭院', '乙继续在庭院', { op: 'change', targets: [3, 1] })], { bank: BANK });
  const c = await formed(m.control);
  assert.deepEqual(c.rejected.map(row => [row.id, row.reason]), [[0, 'QUOTE_AMBIGUOUS'], [2, 'QUOTE_NOT_FOUND']]);
  const topology = [{ id: 0, op: 'assert', targets: [] }, { id: 1, op: 'assert', targets: [] },
    { id: 2, op: 'assert', targets: [] }, { id: 3, op: 'change', targets: [1] }, { id: 4, op: 'change', targets: [3, 1] }];
  assert.deepEqual(c.topology, topology); assert.deepEqual(c.memories.map(row => row.itemId), [1, 3, 4]);
  assert.deepEqual(c.invocations, { raw: 2, embedding: 3 }); assert.deepEqual(m.embeddingQueries, ['乙的位置是庭院', '乙仍在庭院', '乙继续在庭院']);
  const conflict = JSON.parse(JSON.parse(m.wires[1]!).messages[1].content) as { items: FormationItem[] };
  assert.deepEqual(conflict.items.map(row => [row.id, row.targets]), [[1, []], [3, [1]], [4, [3, 1]]]);
  assert.throws(() => approve(m.control, c, [0, 1]), /FORMATION_APPROVAL_MISMATCH/);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), c.record), null);
  const receipt = approve(m.control, c, [1, 3, 4]); assert.deepEqual(receipt.results.map(row => row.itemId), [1, 3, 4]);
  const saved = source(f.path, receipt.sourceRef); assert.deepEqual(saved.topology, topology); assert.deepEqual(saved.rejected, c.rejected);
  assert.deepEqual(saved.approvedItemIds, [1, 3, 4]);
  assert.deepEqual(f.store.read(f.run(), receipt.results[2]!.ref)!.trace!.contributors.map(row => [row.itemId, row.targets]), [[4, [3, 1]]]);
});

for (const defect of [
  { name: 'out-of-range target', extra: { targets: [99] } },
  { name: 'self target', extra: { targets: [2] } },
  { name: 'duplicate targets', extra: { targets: [0, 0] } },
  { name: 'assert with target', extra: { op: 'assert', targets: [0] } },
  { name: 'renumbered ID', extra: { id: 9 } },
]) test(`default policy refuses the whole native result for ${defect.name}`, async t => {
  const f = fixture(t); f.heard('甲在房间 乙在庭院');
  const m = f.open([item(), item(1, '乙在庭院', '乙的位置是庭院'),
    { ...item(2, 'missing', '无效控制', { op: 'correct', targets: [0] }), ...defect.extra }]);
  assert.deepEqual(await m.control.form(input()), { status: 'INCOMPLETE', reason: 'EXTRACTION_INVALID', invocations: { raw: 1, embedding: 0 } });
  assert.throws(() => m.control.approve({ candidateSha256: 'f'.repeat(64), itemIds: [0, 1], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
  assert.equal(f.store.search(f.run(), '甲').length, 0);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), readPerceptualMemoryInput(f.cycle, 0)!.record), null);
});

for (const op of ['correct', 'withdraw', 'do_not_remember', 'joke'] as const) {
  test(`rejected ${op} retains suppression and dependency closure without authorizing invalidation`, async t => {
    const f = fixture(t); f.heard('丙在旧屋');
    const seed = f.open([item(0, '丙在旧屋', '丙的位置是旧屋')]), old = approve(seed.control, await formed(seed.control), [0]);
    f.heard('甲在房间 乙在庭院');
    const m = f.open([item(), item(1, 'missing', '无效控制', { op, targets: [0] }),
      item(2, '甲在房间', '依赖撤回', { op: 'withdraw', targets: [1] }),
      item(3, '甲在房间', '传递依赖', { op: 'change', targets: [2] }), item(4, '乙在庭院', '乙的位置是庭院')]);
    const c = await formed(m.control, 1, [old.sourceRef]);
    assert.deepEqual(c.rejected.map(row => [row.id, row.reason]), [[1, 'QUOTE_NOT_FOUND'], [2, 'DEPENDENCY_REJECTED'], [3, 'DEPENDENCY_REJECTED']]);
    assert.deepEqual(c.topology, [{ id: 0, op: 'assert', targets: [] }, { id: 1, op, targets: [0] },
      { id: 2, op: 'withdraw', targets: [1] }, { id: 3, op: 'change', targets: [2] }, { id: 4, op: 'assert', targets: [] }]);
    assert.deepEqual(c.suppressedItemIds, [0, 1]); assert.deepEqual(c.memories.map(row => row.itemId), [4]); assert.deepEqual(c.controls, []);
    assert.throws(() => approve(m.control, c, [0, 4]), /FORMATION_APPROVAL_MISMATCH/);
    for (const itemId of [1, 2, 3]) assert.throws(() => approve(m.control, c, [4], [{ itemId, sourceRef: old.sourceRef }]), /FORMATION_APPROVAL_MISMATCH/);
    assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), c.record), null); assert(f.store.read(f.run(), old.results[0]!.ref));
    const receipt = approve(m.control, c, [4]), saved = source(f.path, receipt.sourceRef);
    assert.deepEqual(receipt.results.map(row => row.itemId), [4]); assert.deepEqual(saved.topology, c.topology);
    assert.deepEqual(saved.suppressedItemIds, [0, 1]); assert.deepEqual(saved.rejected, c.rejected); assert.deepEqual(saved.invalidations, []);
    assert.equal(f.store.search(f.run(), '甲').length, 0); assert.equal(f.store.read(f.run(), receipt.results[0]!.ref)!.statement, '乙的位置是庭院');
    assert(f.store.read(f.run(), old.results[0]!.ref));
  });
  test(`valid ${op} survives a rejected independent item and preserves its original target`, async t => {
    const f = fixture(t); f.heard('甲在房间 甲在新屋 乙在庭院');
    const m = f.open([item(0, 'missing'), item(1), item(2, '甲在新屋', '甲的位置是新屋', { op, targets: [1] }),
      item(3, '乙在庭院', '乙的位置是庭院')]), c = await formed(m.control);
    assert.deepEqual(c.rejected.map(row => row.id), [0]); assert.deepEqual(c.controls, [{ itemId: 2, op }]);
    assert.deepEqual(c.suppressedItemIds, [1]); assert.deepEqual(c.topology[2], { id: 2, op, targets: [1] });
    const approved = op === 'correct' ? [2, 3] : [3]; assert.deepEqual(c.memories.map(row => row.itemId), approved);
    assert.throws(() => approve(m.control, c, [1, 3]), /FORMATION_APPROVAL_MISMATCH/);
    const receipt = approve(m.control, c, approved), saved = source(f.path, receipt.sourceRef);
    assert.deepEqual(receipt.results.map(row => row.itemId), approved); assert.deepEqual(saved.topology, c.topology);
    assert.deepEqual(saved.approvedItemIds, approved); assert.deepEqual(saved.suppressedItemIds, [1]);
    assert.equal(f.store.search(f.run(), '房间').length, 0);
    if (op === 'correct') assert.deepEqual(f.store.read(f.run(), receipt.results[0]!.ref)!.trace!.contributors[0]!.targets, [1]);
    assert.equal(f.store.read(f.run(), receipt.results.at(-1)!.ref)!.statement, '乙的位置是庭院');
  });
}

test('default partial rejection retains real correction and withdrawal without resurrecting an older Store memory', async t => {
  const f = fixture(t); f.heard('甲在旧屋');
  const a = f.open([item(0, '甲在旧屋', '甲的位置是旧屋')]), ca = await formed(a.control), ra = approve(a.control, ca, [0]);
  f.heard('甲在新屋');
  const b = f.open([item(0, 'missing'), item(1, '甲在新屋', '甲的位置是新屋', { op: 'correct' })]);
  const cb = await formed(b.control, 1, [ra.sourceRef]); assert.deepEqual(cb.controls, [{ itemId: 1, op: 'correct' }]);
  assert.throws(() => approve(b.control, cb, [1], [{ itemId: 0, sourceRef: ra.sourceRef }]), /FORMATION_APPROVAL_MISMATCH/);
  assert.throws(() => approve(b.control, cb, [1], [{ itemId: 1, sourceRef: ra.results[0]!.ref }]), /FORMATION_APPROVAL_MISMATCH/);
  assert(f.store.read(f.run(), ra.results[0]!.ref)); assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), cb.record), null);
  const rb = approve(b.control, cb, [1], [{ itemId: 1, sourceRef: ra.sourceRef }]);
  assert.equal(f.store.read(f.run(), ra.results[0]!.ref), null); assert.equal(f.store.read(f.run(), rb.results[0]!.ref)!.statement, '甲的位置是新屋');
  f.heard('撤回新屋说法');
  const w = f.open([item(0, 'missing'), item(1, '撤回新屋', '撤回新屋说法', { op: 'withdraw' })]);
  const cw = await formed(w.control, 2, [rb.sourceRef]); assert.deepEqual(cw.controls, [{ itemId: 1, op: 'withdraw' }]); assert.deepEqual(cw.memories, []);
  const rw = approve(w.control, cw, [], [{ itemId: 1, sourceRef: rb.sourceRef }]); assert.deepEqual(rw.results, []);
  assert.equal(f.store.read(f.run(), ra.results[0]!.ref), null); assert.equal(f.store.read(f.run(), rb.results[0]!.ref), null);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), ca.record)!.currentStatus, 'revoked');
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), cb.record)!.currentStatus, 'revoked');
  assert.throws(() => w.control.recall({ query: '甲', limit: 4 }), { code: 'STALE_RUN' });
  const fresh = f.open([]);
  assert.equal(fresh.control.recall({ query: '甲', limit: 4 }).length, 0);
  assert.deepEqual(source(f.path, rw.sourceRef).invalidations, [{ itemId: 1, sourceRef: rb.sourceRef }]);
});

test('a selected memory reference cannot masquerade as an invalidation source during partial approval', async t => {
  const f = fixture(t); f.heard('甲在旧屋');
  const a = f.open([item(0, '甲在旧屋', '甲的位置是旧屋')]), old = approve(a.control, await formed(a.control), [0]);
  f.heard('甲在新屋');
  const b = f.open([item(0, 'missing'), item(1, '甲在新屋', '甲的位置是新屋', { op: 'correct' })]);
  const c = await formed(b.control, 1, [old.results[0]!.ref]);
  assert.throws(() => approve(b.control, c, [1], [{ itemId: 1, sourceRef: old.results[0]!.ref }]), /PERCEPTUAL_TARGET_SOURCE_REQUIRED/);
  assert(f.store.read(f.run(), old.results[0]!.ref)); assert.equal(f.store.search(f.run(), '新屋').length, 0);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), c.record), null);
  assert.throws(() => approve(b.control, c, [1], [{ itemId: 1, sourceRef: old.results[0]!.ref }]), /FORMATION_APPROVAL_MISMATCH/);
});

for (const field of ['evidenceMode', 'itemPolicy'] as const) for (const value of [null, false, '', 'unsupported']) {
  test(`native ${field} rejects explicit ${JSON.stringify(value)} instead of defaulting`, async t => {
    const f = fixture(t); f.heard('甲在房间');
    const m = f.open([item()], { [field]: value } as unknown as Partial<MemoryFormationConfig>);
    assert.deepEqual(await m.control.form(input()), { status: 'INCOMPLETE', reason: 'CONFIG_INVALID', invocations: { raw: 0, embedding: 0 } });
    assert.equal(m.wires.length, 0); assert.equal(f.store.search(f.run(), '甲').length, 0);
    assert.throws(() => m.control.approve({ candidateSha256: 'f'.repeat(64), itemIds: [0], invalidations: [] }), /FORMATION_APPROVAL_MISMATCH/);
    assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), readPerceptualMemoryInput(f.cycle, 0)!.record), null);
  });
}

test('native defaults preserve explicit extraction/conflict budgets and the existing 8192/32768 ceiling', async t => {
  const f = fixture(t); f.heard('甲在房间');
  const m = f.open([item()], { bank: BANK, phaseBudgets: {
    extraction: { maxTokens: 4096, maxFinalBytes: 16384 }, conflict: { maxTokens: 8192, maxFinalBytes: 32768 } } },
    { maxTokens: 8192, maxFinalBytes: 32768, maxResponseBytes: 131072 }, 18000);
  const c = await formed(m.control); assert.deepEqual(c.invocations, { raw: 2, embedding: 1 });
  assert.deepEqual(m.wires.map(wire => JSON.parse(wire).max_tokens), [4096, 8192]);
  assert.equal(c.extractionRecipeSha256, sha(m.wires[0]!)); assert.deepEqual(evidenceFields(m.wires[0]!), ['turn', 'quote']);
  assert.equal(f.store.readPerceptualMemoryReceipt(f.run(), c.record), null);
  const receipt = approve(m.control, c, [0]); assert.equal(f.store.read(f.run(), receipt.results[0]!.ref)!.statement, '甲的位置是房间');
});
