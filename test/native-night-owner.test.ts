import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { backup, DatabaseSync } from 'node:sqlite';
import { assertTraceSource, captureMemoryTrace, capturePerceptualMemorySource, traceTextDigest } from '../src/memory-trace.ts';
import { createPerceptualCycle, readPerceptualDialogue } from '../src/perceptual-cycle.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, SayCommand, WriteCommand, ReadCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { FormationEncoderIdentity } from '../src/memory-formation.ts';
import { MemoryStore } from '../src/store.ts';
import { createNativeNightOwner } from '../src/native-night-owner.ts';
import type { NativeNightModelBinding, NativeNightOwnerConfig } from '../src/native-night-owner.ts';
import type { NightOwnerStage, NightPreSleepCopy } from '../src/night-consolidation.ts';
const BODY = 'synthetic-body', SESSION = 'synthetic-session', CLOCK = 'edge-synthetic';
const NOW = Date.parse('2026-11-13T12:00:00Z'), DAY = '2026-11-13';
const PIN: NightPreSleepCopy = { kind: 'PRE_SLEEP_SELF_COPY', referenceDigest: 'a'.repeat(64), snapshotDigest: 'b'.repeat(64), receiptDigest: 'c'.repeat(64) };
const ENCODER: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
  manifestSha256: 'd'.repeat(64), workerSha256: 'e'.repeat(64), dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
function fixture(t: TestContext) {
  const directory = mkdtempSync(join(tmpdir(), 'native-night-')); writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true }));
  t.diagnostic('RETAINED: ' + directory); const perception = join(directory, 'perception'); mkdirSync(perception);
  let clockReads = 0; const wall = createManualLiveChoiceClock(1000, () => clockReads++), mono = createManualLiveChoiceClock(1000, () => clockReads++);
  const sent: EffectorCommand[] = [];
  const options = { instanceDirectory: perception, journalId: 'journal', body: { body_id: BODY, label: 'synthetic' },
    clock: wall.sample, monotonic: mono.sample, send(command: EffectorCommand) { sent.push(command); return 'handed_over' as const; } };
  const cycle = createPerceptualCycle(options); t.after(() => cycle.close()); let sequence = 0;
  const next = () => ++sequence, probe = cycle.probe();
  assert.equal(cycle.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: next(), nonce: probe.nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  const heard = (content: string) => {
    const record: HeardRecord = { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: next(),
      artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100, clock: CLOCK,
      clock_unc: 0, valid_until: null, stage: 'final', segment: sequence, content, confidence: 0.7, alternatives: [], lang: 'en',
      affect_other: null, events: [], track_id: 'synthetic-track', speaker_hyp: null, addressed: { value: 'to_her', confidence: 0.8 },
      retain: 'text', self_output: false, raw_ref: null };
    assert.equal(cycle.receive(record).outcome, 'ADMITTED'); return record;
  };
  const commit = (id: string, mode: 'SAY' | 'WRITE', content: string) => {
    const utterance = mode === 'SAY' ? { mode, say: content } : { mode, write: content };
    cycle.port.commit({ requestId: id, snapshot: cycle.port.capture(), action: { kind: 'output', option: 'SPEAK', utterance }, validateBeforeSend: () => true });
    return sent.at(-1)!;
  };
  const playback = (command: SayCommand, textUnits = [...command.text].length) => {
    wall.advanceTo(1001); mono.advanceTo(1001);
    return cycle.receive({ iface: EDGE_IFACE, kind: 'playback', body_id: BODY, session: SESSION, seq: next(), action: command.action, nonce: command.nonce,
      played_units: textUnits, total_units: [...command.text].length, complete: textUnits === [...command.text].length,
      interrupted_by: textUnits === [...command.text].length ? null : 'speech_to_her', t_start: 100, t_end: 101, clock: CLOCK });
  };
  const write = (command: WriteCommand, state: 'sent' | 'handed_over') => cycle.receive({ iface: EDGE_IFACE, kind: 'write_receipt',
    body_id: BODY, session: SESSION, seq: next(), action: command.action, nonce: command.nonce, state, delivery: 'UNKNOWN', why: null, typing_s: 1, t: 101, clock: CLOCK });
  const path = join(directory, 'memory.sqlite'), store = new MemoryStore(path, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } });
  t.after(() => store.close()); const scope = store.ensureScope({ tenantId: 'synthetic', subjectId: 'subject', personaId: 'night', relationshipId: 'test' }), run = store.beginRun(scope);
  return { cycle, options, directory, path, store, scope, run, heard, commit, playback, write, next, sent, clockReads: () => clockReads };
}
function sem(value: string) { return { subject: { text: 'Rin', kind: 'named' }, relation: 'lives in', value: { kind: 'text', text: value, unit: null }, polarity: 'positive', modality: 'asserted' }; }
function item(id: number, turn: number, quote: string, city: string, op = 'assert', targets: number[] = []) {
  return { id, op, kind: 'fact', statement: 'Rin lives in ' + city, validFrom: DAY, validTo: null,
    evidence: [{ turn, quote }], targets, semantics: sem(city) };
}
function model(f: ReturnType<typeof fixture>, options: { clean?: number[]; audit?: number[]; afterClean?: () => void;
  holdAudit?: Promise<void>; settle?: NightOwnerStage<unknown>['settled']; items?: unknown[]; fractionalRecipe?: boolean; segmentStartHistoryIndices?: number[] } = {}) {
  const wires: Record<string, any>[] = []; let cancels = 0, frozen = 0, valid = true;
  const rawConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions', model: 'frozen-current-synthetic', protocol: 'openai-chat-completions' as const, maxTokens: 4096,
    ...(options.fractionalRecipe ? { requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: .6, topP: .95 } } : {}) };
  const handle = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const wire = JSON.parse(init!.body as string); wires.push(wire); const payload = JSON.parse(wire.messages[1].content);
    const name = wire.response_format?.json_schema?.name as string;
    let response: unknown;
    if (name === 'night_clean_v1') { response = { version: 1, eligibleTurns: options.clean ?? payload.dialogue.turns.map((_: unknown, i: number) => i) }; options.afterClean?.(); }
    else if (name === 'night_audit_v1') { if (options.holdAudit) await options.holdAudit;
      response = { version: 1, approvedItemIds: options.audit ?? payload.proposal.memories.filter((m: any) => m.eligible).map((m: any) => m.itemId), invalidations: [] }; }
    else { response = { version: 1, dialogueId: payload.dialogue.dialogueId, items: options.items ?? [item(0, 0, payload.dialogue.turns[0].text, 'Kyoto')] }; }
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(response) } }] }), { headers: { 'content-type': 'application/json' } });
  } });
  const config: NativeNightOwnerConfig = { cycle: f.cycle, store: f.store, run: f.run,
    dialogue: { fromHistoryIndex: 0, untilHistoryIndex: null, dialogueId: 'synthetic-whole', language: 'en', date: DAY,
      ...(options.segmentStartHistoryIndices === undefined ? {} : { segmentStartHistoryIndices: options.segmentStartHistoryIndices }) },
    permissions: { transientRawText: true, publish: true, invalidate: false }, targetSourceRefs: [],
    formation: { encoder: ENCODER, bank: { sourceSha256: 'f'.repeat(64), encoder: ENCODER, records: [], embeddings: [] },
      embedding: { async encode() { throw new Error('NO_BANK_NO_EMBED'); } }, budget: { contextTokens: 16384, countPromptTokens: () => 100 },
      structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1', evidenceMode: 'quote-v1', itemPolicy: 'reject-invalid-v1' },
    source: { freezeCurrent(input) { frozen++; return { operationId: 'freeze',
      result: Promise.resolve({ operationId: 'freeze', referenceDigest: input.referenceDigest, value: PIN }),
      settled: Promise.resolve({ operationId: 'freeze', status: 'PHYSICALLY_SETTLED', receiptDigest: '1'.repeat(64) }), cancel() { cancels++; } }; },
      bind() { return { reference: PIN, rawText: handle.port, rawConfig, current: () => valid,
        settled: operationId => options.settle ?? Promise.resolve({ operationId, status: 'PHYSICALLY_SETTLED', receiptDigest: '2'.repeat(64) }),
        cancel() { cancels++; } } satisfies NativeNightModelBinding; } } };
  const owner = createNativeNightOwner(config);
  const freeze = async () => { const stage = owner.freezeCurrent({ run: f.run, requestId: 'once', referenceDigest: PIN.referenceDigest }); await stage.result; await stage.settled; };
  const light = () => owner.light!({ run: f.run, requestId: 'once', reference: PIN });
  return { owner, config, wires, freeze, light, invalidate: () => { valid = false; }, count: () => ({ cancels, frozen }) };
}
test('actual journal full dialogue -> clean -> Formation correction -> independent audit -> multi-source Store', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const spoken = f.commit('clarify', 'SAY', 'Do you mean Kyoto?') as SayCommand;
  assert.equal(f.playback(spoken).outcome, 'ADMITTED'); f.heard('Correction: Rin lives in Osaka.');
  const first = item(0, 0, 'Rin lives in Kyoto.', 'Kyoto');
  const second = { ...item(1, 2, 'Rin lives in Osaka.', 'Osaka', 'correct', [0]), evidence: [{ turn: 0, quote: 'Rin lives in Kyoto.' }, { turn: 2, quote: 'Rin lives in Osaka.' }] };
  const m = model(f, { items: [first, second] }); await m.freeze();
  const stage = m.light(), result = await stage.result; await stage.settled;
  assert.equal(result.value.completeDialogues, 1); assert.equal(result.value.publishedRefs.length, 1); assert.equal(m.wires.length, 3);
  const prompts = m.wires.map(w => JSON.parse(w.messages[1].content));
  assert.deepEqual(prompts.map(p => p.dialogue.turns.map((x: any) => x.text)), Array(3).fill(['Rin lives in Kyoto.', 'Do you mean Kyoto?', 'Correction: Rin lives in Osaka.']));
  assert.deepEqual(Object.keys(prompts[2]).sort(), ['allowedInvalidationTargets', 'dialogue', 'observations', 'proposal', 'version']);
  assert.equal(JSON.stringify(prompts[2]).includes('plannedBody'), false); assert.equal(JSON.stringify(prompts[2]).includes('receipts'), false);
  const record = f.store.read(f.run, result.value.publishedRefs[0]!)!; assert.equal(record.statement, 'Rin lives in Osaka');
  assert.equal(record.sourceRefs.length, 3); assert(record.trace?.version === 2);
  assert.deepEqual(record.trace.contributors[0]!.spans.map(s => s.turn), [0, 2]);
  assert.deepEqual(record.trace.sources.map(s => s.percept), ['heard', 'said', 'heard']);
  assert.deepEqual(result.value.records, record.trace.sources);
  assert(Object.isFrozen(result.value.records));
  const originalReceipt = f.store.readDialogueMemoryReceipt(f.run, result.value.records!);
  assert.deepEqual(originalReceipt!.results.filter(r => r.currentStatus === 'active').map(r => r.ref), result.value.publishedRefs);
  assert.equal(record.trace.referenceDigest, PIN.referenceDigest);
  assert.equal(JSON.stringify(prompts).includes(PIN.referenceDigest), false);
  const backedUp = join(f.directory, 'trace-backup.sqlite');
  const db = new DatabaseSync(f.path, { readOnly: true }); try {
    const nodes = db.prepare('SELECT body FROM nodes').all().map(row => JSON.parse(row.body as string));
    const sources = nodes.filter(node => node.traceSource).map(node => capturePerceptualMemorySource(node.traceSource));
    assert.equal(sources.length, 3);
    for (const source of sources) {
      assert.equal(source.referenceDigest, PIN.referenceDigest);
      assert.throws(() => assertTraceSource(record.trace!, { ...source, referenceDigest: PIN.snapshotDigest }));
      const { referenceDigest: _sourceVersion, ...oldSource } = source;
      assert.throws(() => assertTraceSource(record.trace!, oldSource));
      const { referenceDigest: _traceVersion, ...oldTrace } = record.trace;
      assertTraceSource(captureMemoryTrace(oldTrace), capturePerceptualMemorySource(oldSource));
      assert.equal(Object.hasOwn(captureMemoryTrace(oldTrace), 'referenceDigest'), false);
    }
    for (const original of ['Rin lives in Kyoto.', 'Do you mean Kyoto?', 'Correction: Rin lives in Osaka.']) assert.equal(JSON.stringify(nodes).includes(original), false);
    await backup(db, backedUp);
  } finally { db.close(); }
  const restored = new MemoryStore(backedUp, { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } });
  try {
    const copy = restored.read(restored.beginRun(f.scope), result.value.publishedRefs[0]!)!;
    assert.deepEqual(copy.trace, record.trace);
  } finally { restored.close(); }
  assert.throws(m.light, /NATIVE_NIGHT_ONCE/); assert.equal(m.wires.length, 3);
});
test('freeze captures null tail once; later evidence stays outside this whole-segment publication', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const m = model(f);
  await m.freeze(); f.heard('Later separate dialogue.'); const stage = m.light(); const result = await stage.result; await stage.settled;
  assert.equal(f.store.read(f.run, result.value.publishedRefs[0]!)!.sourceRefs.length, 1);
  assert(m.wires.every(w => JSON.parse(w.messages[1].content).dialogue.turns.length === 1));
});
test('cleaned-out evidence is still visible in full understanding, but cannot be approved', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const m = model(f, { clean: [], audit: [0] }); await m.freeze();
  const stage = m.light(); await assert.rejects(stage.result, /NATIVE_NIGHT_AUDIT_APPROVAL/); await stage.settled;
  assert.equal(m.wires.length, 3); assert.equal(f.store.readDialogueMemoryReceipt(f.run, readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null }).turns.map(t => t.record)), null);
  assert.throws(m.light, /NATIVE_NIGHT_ONCE/);
});
test('same digests do not replace current-self producer validity before the next actual model call', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); let m: ReturnType<typeof model>;
  m = model(f, { afterClean: () => m.invalidate() }); await m.freeze(); const stage = m.light();
  await assert.rejects(stage.result, /NATIVE_NIGHT_SELF_CHANGED/); await stage.settled;
  assert.equal(m.wires.length, 1); assert.throws(m.light, /NATIVE_NIGHT_ONCE/);
});
test('cancel is once and original pending Raw work plus physical receipt are not logically refunded', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); let releaseAudit!: () => void;
  const holdAudit = new Promise<void>(resolve => { releaseAudit = resolve; });
  let releasePhysical!: (value: any) => void; const physical = new Promise<any>(resolve => { releasePhysical = resolve; });
  const m = model(f, { holdAudit, settle: physical }); await m.freeze(); const stage = m.light();
  let settled = false; void stage.settled.then(() => { settled = true; });
  t.after(() => { releaseAudit(); releasePhysical({ operationId: stage.operationId, status: 'PHYSICALLY_SETTLED', receiptDigest: '2'.repeat(64) }); });
  for (let i = 0; i < 100 && m.wires.length < 3; i++) await new Promise(resolve => setImmediate(resolve));
  assert.equal(m.wires.length, 3);
  stage.cancel(); stage.cancel(); assert.equal(m.count().cancels, 1); assert.equal(settled, false);
  releaseAudit(); await assert.rejects(stage.result); assert.equal(settled, false);
  releasePhysical({ operationId: stage.operationId, status: 'PHYSICALLY_SETTLED', receiptDigest: '2'.repeat(64) }); await stage.settled;
  assert.equal(settled, true); assert.throws(m.light, /NATIVE_NIGHT_ONCE/);
});
test('readonly source capture adds no clocks/covers and only reported speech/sent writing enter as own turns', t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const speech = f.commit('say-prefix', 'SAY', 'Hello later') as SayCommand;
  const initial = readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null });
  assert.equal(initial.turns.length, 1); // a command without playback is not speech
  assert.equal(f.playback(speech, 5).outcome, 'ADMITTED');
  const writing = f.commit('write', 'WRITE', 'Written only') as WriteCommand;
  assert.equal(f.write(writing, 'handed_over').outcome, 'ADMITTED');
  const cut = readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null });
  assert.deepEqual(cut.turns.map(t => t.content), ['Rin lives in Kyoto.', 'Hello']);
  assert.equal(f.write(writing, 'sent').outcome, 'ADMITTED');
  const reads = f.clockReads(), snapshot = f.cycle.port.capture(); const afterCapture = f.clockReads();
  const whole = readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null });
  assert.deepEqual(whole.turns.map(t => t.content), ['Rin lives in Kyoto.', 'Hello', 'Written only']);
  assert.equal(whole.turns.at(-1)!.outcome, 'sent:UNKNOWN');
  assert.deepEqual(readPerceptualDialogue(f.cycle, { fromHistoryIndex: cut.fromHistoryIndex, untilHistoryIndex: cut.untilHistoryIndex }), cut);
  assert.equal(f.clockReads(), afterCapture); assert(afterCapture >= reads);
  assert.equal(snapshot.current(), true);
  f.cycle.close(); const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.deepEqual(readPerceptualDialogue(cold, { fromHistoryIndex: 0, untilHistoryIndex: null }), whole);
  assert.throws(() => readPerceptualDialogue({ ...cold }, { fromHistoryIndex: 0, untilHistoryIndex: null }), /OWNER_REQUIRED/);
});
test('whole source budget refuses an overlong segment rather than dropping its later correction', t => {
  const f = fixture(t); for (let i = 0; i < 33; i++) f.heard('Synthetic turn ' + i);
  assert.throws(() => readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null }), /PERCEPTUAL_DIALOGUE_SOURCE_LIMIT/);
  assert.equal(readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: 32 }).turns.length, 32);
});

test('the whole reader includes only actual READ text with the original partial-completion status', t => {
  const f = fixture(t);
  assert.equal(f.cycle.receive({ iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq: f.next(),
    device: 'chat', item: 'synthetic-message', sender_label: 'Synthetic', t_arrival: 100, clock: CLOCK, size: 'short' }).outcome, 'ADMITTED');
  const snapshot = f.cycle.port.capture();
  f.cycle.port.commit({ requestId: 'read', snapshot, action: { kind: 'read', item: snapshot.readableItems[0]! }, validateBeforeSend: () => true });
  const command = f.sent.at(-1)!; assert(command.kind === 'read');
  assert.equal(readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null }).turns.length, 0);
  assert.equal(f.cycle.receive({ iface: EDGE_IFACE, kind: 'read_result', body_id: BODY, session: SESSION, seq: f.next(), action: command.action,
    nonce: command.nonce, device: command.device, item: command.item, sender_label: 'Synthetic', text: 'Read fragment', from: command.from,
    upto: command.from + 13, total: 20, complete: false, read_s: 1, interrupted_by: 'speech_to_her', t_start: 100, t_end: 101, clock: CLOCK }).outcome, 'ADMITTED');
  const captured = readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null });
  assert.equal(captured.turns.length, 1); assert.equal(captured.turns[0]!.record.percept, 'read');
  assert.equal(captured.turns[0]!.content, 'Read fragment'); assert.equal(captured.turns[0]!.outcome, 'read_partly');
});

test('freeze completion includes independent physical settlement before resolving the one null-tail cut', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const base = model(f);
  let release!: (value: any) => void; const settled = new Promise<any>(resolve => { release = resolve; });
  const original = base.config.source.freezeCurrent;
  const owner = createNativeNightOwner({ ...base.config, source: { ...base.config.source, freezeCurrent(input) {
    const stage = original(input); return { ...stage, settled };
  } } });
  const frozen = owner.freezeCurrent({ run: f.run, requestId: 'pending-freeze', referenceDigest: PIN.referenceDigest });
  let returned = false; void frozen.result.then(() => { returned = true; }); await new Promise(resolve => setImmediate(resolve));
  assert.equal(returned, false); f.heard('An actual turn while freeze is settling.');
  release({ operationId: 'freeze', status: 'PHYSICALLY_SETTLED', receiptDigest: '1'.repeat(64) }); await frozen.result;
  f.heard('A later next-batch turn.');
  const light = owner.light!({ run: f.run, requestId: 'pending-freeze', reference: PIN }); await light.result; await light.settled;
  assert(base.wires.every(wire => JSON.parse(wire.messages[1].content).dialogue.turns.length === 2));
});


test('native Light accepts the actual fractional N recipe through original Raw validation', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const m = model(f, { fractionalRecipe: true }); await m.freeze();
  const stage = m.light(), result = await stage.result; await stage.settled;
  assert.equal(m.wires.length, 3); assert(m.wires.every(w => w.temperature === .6 && w.top_p === .95));
  assert.equal(f.store.read(f.run, result.value.publishedRefs[0]!)!.statement, 'Rin lives in Kyoto');
});

test('native Light snapshots legitimate fractional bank vectors before actual Formation; no approval change', async t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const m = model(f), vector = [.6, .8, ...Array<number>(382).fill(0)];
  const prior = { memoryId: 'prior-revoked', sourceEventId: 'prior-source', lang: 'en' as const, kind: 'fact' as const,
    basis: 'synthetic-original', statement: 'An unrelated prior note', createdAt: '2026-11-12T00:00:00Z', validFrom: '2026-11-12', validTo: null, revoked: true };
  const owner = createNativeNightOwner({ ...m.config, formation: { ...m.config.formation,
    bank: { ...m.config.formation.bank, records: [prior], embeddings: [{ memoryId: prior.memoryId, embedding: vector }] } } });
  vector[0] = NaN; // Later caller mutation must not alter the captured real numeric bank.
  const frozen = owner.freezeCurrent({ run: f.run, requestId: 'fractional-bank', referenceDigest: PIN.referenceDigest }); await frozen.result; await frozen.settled;
  const stage = owner.light!({ run: f.run, requestId: 'fractional-bank', reference: PIN }); const result = await stage.result; await stage.settled;
  assert.equal(m.wires.length, 3); assert.equal(result.value.publishedRefs.length, 1);
  assert.equal(f.store.read(f.run, result.value.publishedRefs[0]!)!.trace!.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
});

test('fractional bank capture still refuses accessors and nonfinite numbers without reading a getter or calling Raw', t => {
  const f = fixture(t); f.heard('Rin lives in Kyoto.'); const m = model(f); let reads = 0;
  const accessor = Array<number>(384).fill(0); Object.defineProperty(accessor, '0', { enumerable: true, get() { reads++; return .6; } });
  for (const vector of [accessor, [NaN, ...Array<number>(383).fill(0)]]) {
    assert.throws(() => createNativeNightOwner({ ...m.config, formation: { ...m.config.formation,
      bank: { ...m.config.formation.bank, embeddings: [{ memoryId: 'unread', embedding: vector }] } } }));
  }
  assert.equal(reads, 0); assert.equal(m.wires.length, 0);
});

const MORNING = 'Rin packed 12 trays.';
const AFTERNOON = 'Kao packed 21 trays.';
const premises = [{ turn: 0, quote: MORNING }, { turn: 1, quote: AFTERNOON }];
function quantity(id: number, subject: string, amount: string, evidence = premises) {
  return { id, op: 'assert', kind: 'fact', statement: subject + ' packed ' + amount + ' trays',
    validFrom: DAY, validTo: null, evidence, targets: [], semantics: { subject: { text: subject, kind: 'named' },
      relation: 'packed', value: { kind: 'number', text: amount, unit: 'trays' }, polarity: 'positive', modality: 'asserted' } };
}

test('segmented LIGHT publishes direct observations and a dated inference with original premise hashes', async t => {
  const f = fixture(t); f.heard(MORNING); f.heard(AFTERNOON);
  const inference = { id: 2, op: 'assert', kind: 'inference', statement: 'They may have worked together',
    validFrom: DAY, validTo: DAY, evidence: premises, targets: [],
    semantics: { subject: null, relation: null, value: null, polarity: 'unknown', modality: 'uncertain' } };
  const m = model(f, { segmentStartHistoryIndices: [0,1], items: [
    quantity(0,'Rin','12',[premises[0]!]), quantity(1,'Kao','21',[premises[1]!]), inference] });
  await m.freeze(); const stage = m.light(); const { value } = await stage.result; await stage.settled;
  assert.equal(value.completeDialogues, 2); assert.deepEqual(value.segmentStartTurns, [0, 1]);
  for (const wire of m.wires) assert.deepEqual(JSON.parse(wire.messages[1].content).dialogue.segmentStartTurns, [0,1]);
  const receipt = f.store.readDialogueMemoryReceipt(f.run, value.records!);
  assert.deepEqual(receipt!.results.map(row => row.ref), value.publishedRefs);
  const records = value.publishedRefs.map(ref => f.store.read(f.run, ref)!);
  assert.deepEqual(records.map(r => r.basis), ['observation','observation','inference']);
  assert.equal(records[2]!.kind, 'belief'); assert.equal(records[2]!.validTo, Date.parse(DAY+'T00:00:00Z')+86400000);
  const trace = records[2]!.trace;
  assert(trace?.version === 2); assert.deepEqual(trace.segmentStartTurns, [0,1]);
  assert.deepEqual(trace.contributors[0]!.spans.map(s => [trace.sources[s.turn]!.historyIndex,s.quoteSha256]),
    [[0,traceTextDigest(MORNING)],[1,traceTextDigest(AFTERNOON)]]);
  assert.equal(trace.referenceDigest, PIN.referenceDigest);
  const db = new DatabaseSync(f.path,{readOnly:true});
  try {
    const source = db.prepare("SELECT body FROM nodes WHERE type='event' ORDER BY rowid LIMIT 1").get()!;
    const evidence = capturePerceptualMemorySource(JSON.parse(source.body as string).traceSource);
    assert(evidence.version === 2); assertTraceSource(trace,evidence);
    const {segmentStartTurns: _starts,...withoutBoundaries} = evidence;
    assert.throws(() => assertTraceSource(trace,withoutBoundaries));
  } finally { db.close(); }
  f.store.revoke(f.run, receipt!.sourceRefs[0]!);
  const currentRun = f.store.beginRun(f.scope);
  assert.equal(f.store.readDialogueMemoryReceipt(currentRun, value.records!)!.results[2]!.currentStatus,'revoked');
});

test('two correct segment quotations cannot publish a changed number or move it to another subject', async t => {
  for (const [subject,amount] of [['Rin','13'],['Kao','12']] as const) {
    const f=fixture(t); f.heard(MORNING); f.heard(AFTERNOON);
    const m=model(f,{segmentStartHistoryIndices:[0,1], items:[quantity(0,subject,amount)],audit:[0]});
    await m.freeze(); const stage=m.light();
    await assert.rejects(stage.result,/NATIVE_NIGHT_AUDIT_APPROVAL/); await stage.settled;
    const proposed = JSON.parse(m.wires[2]!.messages[1].content).proposal.memories[0];
    assert.equal(proposed.eligible,false);
    const originals=readPerceptualDialogue(f.cycle,{fromHistoryIndex:0,untilHistoryIndex:null});
    assert.deepEqual(originals.turns.map(t=>t.content),[MORNING,AFTERNOON]);
    assert.equal(f.store.readDialogueMemoryReceipt(f.run,originals.turns.map(t=>t.record)),null);
    assert.throws(m.light,/NATIVE_NIGHT_ONCE/);
  }
});

test('LIGHT requires each named segment start to resolve in the frozen journal interval', async t => {
  for (const bad of [[0,2],[1,0],[0,0]]) {
    const f=fixture(t); f.heard(MORNING); f.heard(AFTERNOON);
    const m=model(f,{segmentStartHistoryIndices:bad});
    await assert.rejects(m.freeze()); assert.equal(m.wires.length,0);
  }
});
