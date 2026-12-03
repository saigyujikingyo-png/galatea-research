import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createPerceptualCycle, readPerceptualMemoryInput, readPerceptualDialogue, takeNativeVisualInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { NativePerceptualSnapshot } from '../src/perceptual-cycle-port.ts';
import type { EffectorCommand, SayCommand, WriteCommand } from '../src/edge-percept-contract.ts';
import { captureVisualEnvelope, visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { MemoryStore } from '../src/store.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import { createPerceptualMemoryFormation } from '../src/perceptual-memory-formation.ts';
import type { PerceptualMemoryCandidate } from '../src/perceptual-memory-formation.ts';
import { captureMemoryTrace, capturePerceptualMemorySource, traceDigest, traceProposalFields } from '../src/memory-trace.ts';
import type { ApprovedDialogueMemories, DialogueRecordRef } from '../src/memory-trace.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import type { FormationEncoderIdentity, MemoryFormationConfig } from '../src/memory-formation.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { bindPerceptualMemoryChoice } from '../src/perceptual-memory-choice.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { captureToolRecordRef, captureDialogueRecordRef, perceptualMemoryNativeKey } from '../src/memory-trace.ts';

const locator = { kind: 'percept_record_ref', journalId: 'synthetic-journal', bodyId: 'body', session: 'session',
  sequence: 7, historyIndex: 2, contentSha256: 'a'.repeat(64), contentUnits: 12, receivedAtMs: 100000, observedAtMs: null };

test('legacy heard/read locators retain their exact shape and serialized bytes', () => {
  for (const percept of ['heard', 'read'] as const) {
    const original = { kind: locator.kind, journalId: locator.journalId, bodyId: locator.bodyId, session: locator.session,
      sequence: locator.sequence, historyIndex: locator.historyIndex, percept, readAction: percept === 'heard' ? null : 'read-1',
      contentSha256: locator.contentSha256, contentUnits: locator.contentUnits,
      receivedAtMs: locator.receivedAtMs, observedAtMs: locator.observedAtMs };
    assert.equal(JSON.stringify(captureToolRecordRef(original)), JSON.stringify(original));
    assert.throws(() => captureToolRecordRef({ ...original, outcome: 'said_in_full' }));
    assert.throws(() => captureToolRecordRef({ ...original, visualMetadataSha256: 'b'.repeat(64) }));
  }
});

test('own locators use the same original once tuple as dialogue and exclude digest/outcome', () => {
  for (const [percept, outcome] of [['said', 'said_partly'], ['wrote', 'sent:UNKNOWN']] as const) {
    const own = captureToolRecordRef({ ...locator, percept, action: 'output-1', outcome, visualMetadataSha256: 'b'.repeat(64) });
    const dialogue = captureDialogueRecordRef({ ...locator, kind: 'dialogue_record_ref', percept, action: 'output-1' });
    assert.equal(perceptualMemoryNativeKey(own), perceptualMemoryNativeKey(dialogue));
    assert.equal(perceptualMemoryNativeKey(own), perceptualMemoryNativeKey(captureToolRecordRef({ ...locator,
      percept, action: 'output-1', outcome: percept === 'said' ? 'said_in_full' : 'sent:CLIENT_REPORTED_RECEIVED',
      visualMetadataSha256: 'c'.repeat(64), contentSha256: 'd'.repeat(64) })));
    assert(Object.isFrozen(own));
  }
});

test('own locator closed outcomes cannot claim unsent text, private thoughts, or media', () => {
  const source = { ...locator, percept: 'said', action: 'output-1', outcome: 'said_partly' };
  assert.equal(captureToolRecordRef(source).percept, 'said');
  for (const changed of [
    { outcome: 'handed_over' }, { outcome: 'sent:UNKNOWN' }, { action: null }, { readAction: null },
    { percept: 'think' }, { visualMetadataSha256: 'not-a-digest' }, { image: 'data:image/jpeg;base64,AA==' },
  ]) assert.throws(() => captureToolRecordRef({ ...source, ...changed }));
  assert.throws(() => captureToolRecordRef({ ...source, percept: 'wrote' }));
  let reads = 0;
  assert.throws(() => captureToolRecordRef({ ...source, get outcome() { reads++; return 'said_in_full'; } }));
  assert.equal(reads, 0);
});


// Original native journal/receipt, formation and Store paths; only response bodies and
// vectors are synthetic. JPEG headers below test attribution, never visual recognition.
const DAY = '2026-11-14', NOW = Date.parse(DAY + 'T12:00:00Z');
const WHO = { tenantId: 'synthetic', subjectId: 'subject', personaId: 'own-output-memory', relationshipId: 'test' };
const QUOTE = 'I saw a blue object.', STATEMENT = 'I observed a blue object';
const VECTOR = Array.from({ length: 384 }, (_, i) => Number(i === 0));
const ENCODER: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const sha = (x: string) => createHash('sha256').update(x).digest('hex');
function root(t: TestContext): string {
  const r = mkdtempSync(join(tmpdir(), 'own-output-memory-'));
  writeFileSync(join(r, 'INDEX.md'), 'Synthetic native own-output memory fixture; retained. No physical media or model.\n');
  t.diagnostic('retained fixture: ' + r); return r;
}
function jpeg(width: number, height: number): string {
  return 'data:image/jpeg;base64,' + Buffer.from([255,216,255,226,0,2,255,192,0,11,8,height>>8,height&255,width>>8,width&255,
    1,1,17,0,255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
}
function native(t: TestContext, directory = root(t)) {
  const path = join(directory, 'perception'); mkdirSync(path, { mode: 0o700 });
  const clock = createManualLiveChoiceClock(100), sent: EffectorCommand[] = [];
  let seq = 0, operation = 0, sendResult: 'handed_over' | 'not_sent' = 'handed_over';
  const options: PerceptualCycleOptions = { instanceDirectory: path, journalId: 'own-journal',
    body: { body_id: 'body', label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample, observationVersion: 'V2',
    eyes: { clock: 'edge', motion_threshold: { value: .15, source: 'synthetic' } },
    visualGlance: { version: 'visual-glance/2', reflex: 'REPORT_ONLY' },
    send(command) { sent.push(command); return sendResult; } };
  let cycle = createPerceptualCycle(options); t.after(() => cycle.close());
  const receive = (record: Record<string, unknown>) => cycle.receive({ body_id: 'body', session: 'session', seq: ++seq, ...record });
  const echo = () => assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: cycle.probe().nonce,
    clocks: { edge: clock.sample() } }).outcome, 'ADMITTED');
  echo();
  const end = () => readPerceptualDialogue(cycle, { fromHistoryIndex: 0, untilHistoryIndex: null }).untilHistoryIndex;
  const output = (text: string, mode: 'SAY' | 'WRITE' = 'SAY', snapshot = cycle.port.capture(), option: 'SPEAK' | 'ASK' = 'SPEAK') => {
    cycle.port.commit({ requestId: 'output-' + ++operation, snapshot, selectedOption: option,
      action: { kind: 'output', option, utterance: mode === 'SAY' ? { mode, say: text } : { mode, write: text } },
      validateBeforeSend: () => true });
    const command = sent.at(-1); assert(command?.kind === 'say' || command?.kind === 'write'); return command;
  };
  const playback = (command: SayCommand, played = [...command.text].length) => {
    const index = end(), total = [...command.text].length;
    const record = { iface: 'edge-perception/0.3', kind: 'playback', body_id: 'body', session: 'session', seq: ++seq,
      action: command.action, nonce: command.nonce, played_units: played, total_units: total, complete: played === total,
      interrupted_by: played === total ? null : 'stopped', t_start: 100, t_end: 100, clock: 'edge' };
    assert.equal(cycle.receive(record).outcome, 'ADMITTED'); assert.equal(end(), index + 1); return { index, record };
  };
  const receipt = (command: WriteCommand, state: 'sent' | 'handed_over' | 'unsent', delivery: 'UNKNOWN' | 'CLIENT_REPORTED_RECEIVED' | null) => {
    const index = end();
    assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'write_receipt', action: command.action, nonce: command.nonce,
      state, delivery, why: state === 'unsent' ? 'stopped' : null, typing_s: .1, t: 100, clock: 'edge' }).outcome, 'ADMITTED');
    assert.equal(end(), index + 1); return index;
  };
  const view = () => {
    assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state: 'open', frame_ready: true,
      action: null, nonce: null, why: null, t: 100, clock: 'edge' }).outcome, 'ADMITTED');
    cycle.port.commit({ requestId: 'look-' + ++operation, snapshot: cycle.port.capture(), selectedOption: 'ACT',
      action: { kind: 'visual', action: { action: 'LOOK' } }, validateBeforeSend: () => true });
    const command = sent.at(-1) as VisualCommand; assert.equal(command.kind, 'look');
    const gaze = command.gaze, crop = visualCrop(640, 480, gaze);
    const result = { iface: 'visual-glance/2', kind: 'look_result', body_id: 'body', session: 'session', seq: ++seq,
      action: command.action, nonce: command.nonce, status: 'seen', why: null, t: 100, clock: 'edge', gaze,
      frame: { source: 'synthetic', sourceEpoch: 'capture-epoch', sampleSeq: 1, t: 100, clock: 'edge', width: 640, height: 480 }, crop,
      features: { sourceVersion: 'edge-visual-features/1', sourceEpoch: 'capture-epoch', sampleSeq: 1,
        values: [.8,0,.2,0,.5,.3,.1,-.5,.5,2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(640*480)],
        known: [true,false,true,false,true,true,true,true,true,true,true,true] }, lightReference: null,
      images: [{ type: 'image_url', image_url: { url: jpeg(384,216) } }, { type: 'image_url', image_url: { url: jpeg(448,448) } }] };
    const metadata = captureVisualEnvelope(result).record;
    assert.equal(cycle.receive(result).outcome, 'ADMITTED'); return { snapshot: cycle.port.capture(), metadata, result };
  };
  return { directory, path, sent, clock, get cycle() { return cycle; }, end, output, playback, receipt, view,
    setNotSent() { sendResult = 'not_sent'; },
    cold() { cycle.close(); cycle = createPerceptualCycle(options); return cycle; },
    records() { cycle.close(); const journal = PerceptualJournal.open({ instanceDirectory: path, journalId: 'own-journal', bodyId: 'body' });
      try { return journal.recover().records; } finally { journal.close(); } } };
}
function memory(t: TestContext, directory: string) {
  const store = new MemoryStore(join(directory, 'memory.sqlite'), { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 } });
  t.after(() => store.close()); const scope = store.ensureScope(WHO); return { store, scope, run: store.beginRun(scope) };
}
const rawConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions' as const,
  model: 'synthetic-own-memory', maxTokens: 4096 };
const response = (content: string) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content } }] }), { headers: { 'content-type': 'application/json' } });
function formation(cycle: ReturnType<typeof native>['cycle'], store: MemoryStore, run: RunTicket, quote = QUOTE) {
  const wires: Array<{ messages: RawTextMessage[] }> = [];
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const request = JSON.parse(init!.body as string); wires.push(request);
    assert.equal(typeof request.messages[1].content, 'string'); const payload = JSON.parse(request.messages[1].content);
    return response(JSON.stringify(payload.pageId === undefined ? { version: 1, dialogueId: payload.dialogue.dialogueId,
      items: [{ id: 0, op: 'assert', kind: 'episode', statement: STATEMENT, validFrom: DAY, validTo: null,
        evidence: [{ turn: 0, quote }], targets: [], semantics: { subject: { text: 'I', kind: 'pronoun' }, relation: 'observed',
          value: { kind: 'text', text: 'a blue object', unit: null }, polarity: 'positive', modality: 'asserted' } }] }
      : { version: 1, dialogueId: payload.dialogue.dialogueId, pageId: payload.pageId, relations: [] }));
  } });
  const config: MemoryFormationConfig = { rawText: raw.port, rawConfig, encoder: ENCODER,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder: ENCODER, embeddings: [] },
    embedding: { async encode() { return { query: VECTOR, candidates: [] }; } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    semanticMode: 'subject-relation-v1', structuredOutput: 'json-schema-v1', evidenceMode: 'quote-v1' };
  const control = createPerceptualMemoryFormation({ cycle, store, run, formation: config, bindTraceProducer: bindSyntheticTraceProducer,
    permissions: { transientRawText: true, publish: true, invalidate: true, recall: true } });
  return { control, wires, async form(index: number) {
    const result = await control.form({ historyIndex: index, requestId: 'form-' + index, language: 'en', date: DAY,
      targetSourceRefs: [], signal: new AbortController().signal });
    assert.equal(result.status, 'FORMED_NOT_PUBLISHED'); return result as PerceptualMemoryCandidate;
  }, approve(candidate: PerceptualMemoryCandidate) {
    const receipt = control.approve({ candidateSha256: candidate.candidateSha256, itemIds: [0], invalidations: [] });
    assert('results' in receipt); return receipt;
  } };
}
function dialoguePayload(candidate: PerceptualMemoryCandidate, record: DialogueRecordRef): ApprovedDialogueMemories {
  const original = candidate.memories[0]!.trace;
  const { source: _source, ...rest } = original;
  const trace = captureMemoryTrace({ ...rest, version: 2, sources: [record],
    contributors: original.contributors.map(c => ({ ...c, spans: c.spans.map(s => ({ ...s, turn: 0 })) })) });
  const source = capturePerceptualMemorySource({ version: 2, kind: 'perceptual_memory_source', record, referenceDigest: trace.referenceDigest,
    dialogue: { index: 0, count: 1, recordsSha256: traceDigest([record]) }, formationSha256: candidate.formationSha256,
    extractionRecipeSha256: candidate.extractionRecipeSha256, topology: candidate.topology, rejected: candidate.rejected,
    suppressedItemIds: candidate.suppressedItemIds, approvedItemIds: [0], invalidations: [] });
  return { sources: [source], items: [{ itemId: 0, proposal: { ...traceProposalFields(trace), trace } }] };
}

for (const option of ['SPEAK', 'ASK'] as const) test(`actual ${option} playback forms only the played prefix as her own statement`, async t => {
  const f = native(t), m = memory(t, f.directory), command = f.output(QUOTE + ' I also saw a red object.', 'SAY', undefined, option);
  assert.equal(readPerceptualMemoryInput(f.cycle, f.end()), null, 'handed-over command is not actual speech');
  assert.equal(command.kind, 'say'); if (command.kind !== 'say') assert.fail();
  const { index, record } = f.playback(command, QUOTE.length), source = readPerceptualMemoryInput(f.cycle, index)!;
  assert.equal(source.content, QUOTE); assert.equal(source.speaker, 'her'); assert.equal(source.record.percept, 'said');
  if (source.record.percept !== 'said') assert.fail();
  assert.equal(source.record.outcome, 'said_partly'); assert.equal(source.record.action, command.action);
  assert.equal(f.cycle.receive(record).outcome, 'DUPLICATE'); assert.equal(f.end(), index + 1);
  const form = formation(f.cycle, m.store, m.run), candidate = await form.form(index);
  const content = form.wires[0]!.messages[1]!.content; assert.equal(typeof content, 'string');
  const dialogue = JSON.parse(content as string).dialogue; assert.equal(dialogue.turns[0].speaker, 'her');
  assert.equal(dialogue.turns[0].text, QUOTE); assert.equal(JSON.stringify(form.wires).includes('red object'), false);
  assert.equal(m.store.readPerceptualMemoryReceipt(m.run, source.record), null);
  const receipt = form.approve(candidate); assert.equal(m.store.read(m.run, receipt.results[0]!.ref)!.trace!.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
});

test('WRITE needs original sent evidence; handed-over and unsent are not remembered as delivered', async t => {
  const f = native(t), m = memory(t, f.directory), command = f.output(QUOTE, 'WRITE');
  if (command.kind !== 'write') assert.fail();
  const handed = f.receipt(command, 'handed_over', 'UNKNOWN'); assert.equal(readPerceptualMemoryInput(f.cycle, handed), null);
  const sent = f.receipt(command, 'sent', 'UNKNOWN'), source = readPerceptualMemoryInput(f.cycle, sent)!;
  assert.equal(source.content, QUOTE); assert.equal(source.record.percept, 'wrote');
  if (source.record.percept !== 'wrote') assert.fail();
  assert.equal(source.record.outcome, 'sent:UNKNOWN'); assert.equal(source.record.action, command.action);
  const form = formation(f.cycle, m.store, m.run); assert.equal((await form.form(sent)).record.historyIndex, sent);
  const another = f.output('never delivered', 'WRITE'); if (another.kind !== 'write') assert.fail();
  assert.equal(readPerceptualMemoryInput(f.cycle, f.receipt(another, 'unsent', null)), null);
});

for (const consumed of ['same-snapshot', 'different-snapshot', 'not-consumed'] as const)
  test(`visual provenance requires actual image consumption by the ${consumed} output capture`, t => {
    const f = native(t), v = f.view(); let selected: NativePerceptualSnapshot = v.snapshot;
    if (consumed === 'different-snapshot') selected = f.cycle.port.capture();
    if (consumed !== 'not-consumed') assert.equal(takeNativeVisualInput(f.cycle.port, v.snapshot)?.length, 3);
    const command = f.output(QUOTE, 'SAY', selected); if (command.kind !== 'say') assert.fail();
    const { index } = f.playback(command), source = readPerceptualMemoryInput(f.cycle, index)!;
    if (source.record.percept !== 'said') assert.fail();
    assert.equal(source.record.visualMetadataSha256, consumed === 'same-snapshot' ? sha(JSON.stringify(v.metadata)) : undefined);
    const before = JSON.stringify(source); f.cold(); assert.equal(JSON.stringify(readPerceptualMemoryInput(f.cycle, index)), before);
    assert.equal(takeNativeVisualInput(f.cycle.port, f.cycle.port.capture()), null, 'cold reopen never restores images');
    const records = JSON.stringify(f.records()); assert.equal(records.includes('data:image'), false); assert.equal(records.includes('base64'), false);
  });

test('unsent output, empty playback, and private THINK without output do not create a known memory source', t => {
  const f = native(t); f.setNotSent(); const index = f.end(); f.output(QUOTE);
  assert.equal(readPerceptualMemoryInput(f.cycle, index), null);
  const before = f.end(); f.cycle.port.commit({ requestId: 'private-think', snapshot: f.cycle.port.capture(),
    action: null, selectedOption: 'THINK', validateBeforeSend: () => true });
  assert.equal(f.end(), before); assert.equal(readPerceptualMemoryInput(f.cycle, before), null);
  assert.throws(() => readPerceptualMemoryInput({ ...f.cycle }, index), /PERCEPTUAL_MEMORY_OWNER_REQUIRED/);
  const empty = native(t), command = empty.output(QUOTE); if (command.kind !== 'say') assert.fail();
  assert.equal(readPerceptualMemoryInput(empty.cycle, empty.playback(command, 0).index), null);
});

for (const first of ['single', 'dialogue'] as const) test(`${first} publication consumes the same actual own-output source across both original entry points`, async t => {
  const f = native(t), m = memory(t, f.directory), command = f.output(QUOTE); if (command.kind !== 'say') assert.fail();
  const { index } = f.playback(command), form = formation(f.cycle, m.store, m.run), candidate = await form.form(index);
  const original = readPerceptualDialogue(f.cycle, { fromHistoryIndex: index, untilHistoryIndex: index + 1 }).turns[0]!;
  assert.equal(original.speaker, 'her'); const group = dialoguePayload(candidate, original.record);
  if (first === 'single') {
    form.approve(candidate); assert.throws(() => m.store.publishApprovedDialogueMemories(m.run, group), /PERCEPTUAL_ALREADY_CONSUMED/);
  } else {
    m.store.publishApprovedDialogueMemories(m.run, group);
    assert.throws(() => form.approve(candidate), /PERCEPTUAL_ALREADY_CONSUMED/);
    const fresh = formation(f.cycle, m.store, m.run); await assert.rejects(() => fresh.form(index), /PERCEPTUAL_ALREADY_CONSUMED/);
    assert.equal(fresh.wires.length, 0);
  }
});

test('post-COMMIT UNKNOWN approval is not replayed; cold original receipt retains the once slot', async t => {
  const f = native(t); let fail = false, saved: Uint8Array | undefined;
  const store = new MemoryStore(':memory:', { schemaVersion: 3, clock: { wall: () => NOW, monotonic: () => 0 },
    persist(image) { saved = Uint8Array.from(image); if (fail) throw new Error('SYNTHETIC_POST_COMMIT'); } });
  t.after(() => store.close()); const scope = store.ensureScope(WHO), run = store.beginRun(scope);
  const command = f.output(QUOTE); if (command.kind !== 'say') assert.fail();
  const { index } = f.playback(command), form = formation(f.cycle, store, run), candidate = await form.form(index);
  fail = true; assert.throws(() => form.approve(candidate), /SYNTHETIC_POST_COMMIT/);
  assert.throws(() => form.approve(candidate), /FORMATION_APPROVAL_MISMATCH/);
  assert(saved); const cold = new MemoryStore(':memory:', { schemaVersion: 3, image: saved, clock: { wall: () => NOW, monotonic: () => 0 } });
  t.after(() => cold.close()); const coldRun = cold.beginRun(scope); assert(cold.readPerceptualMemoryReceipt(coldRun, candidate.record));
  f.cold(); const later = formation(f.cycle, cold, coldRun);
  await assert.rejects(() => later.form(index), /PERCEPTUAL_ALREADY_CONSUMED/); assert.equal(later.wires.length, 0);
});

function cognitiveContext(messages: readonly RawTextMessage[]): { memory: Array<{ text: string }> } {
  for (const message of messages) if (typeof message.content === 'string') {
    try { const value = JSON.parse(message.content); if (value.purpose === 'bounded-cognitive-cycle-context') return value; }
    catch { /* Original system text is not JSON. */ }
  }
  throw new Error('ACTUAL_COGNITIVE_CONTEXT_MISSING');
}

test('actual visual output receipt reaches form, explicit approve, original bind/RECALL and the next Host request', async t => {
  const directory = root(t), f = native(t, directory), wall = createManualLiveChoiceClock(NOW), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'own-authority', custodyDomain: 'own-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'own-vault', identity: 'own-instance',
    storageDomain: 'own-payload', authority, keys: generateKeySet(), schemaVersion: 3 }, 16, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(scope);
  const v = f.view(); assert.equal(takeNativeVisualInput(f.cycle.port, v.snapshot)?.length, 3);
  const command = f.output(QUOTE, 'SAY', v.snapshot); if (command.kind !== 'say') assert.fail();
  const { index } = f.playback(command), form = formation(f.cycle, store, run), candidate = await form.form(index);
  const wires: Array<{ messages: RawTextMessage[] }> = [], counted: string[] = [];
  let option: 'RECALL' | 'SILENT' = 'RECALL';
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    wires.push(JSON.parse(init!.body as string)); return response(JSON.stringify({ version: 5,
      z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])),
      payloads: option === 'RECALL' ? { RECALL: { query: 'blue object' } } : {} }));
  } });
  const admission = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.port, memory: admission,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://synthetic.invalid',
    sender: { id: 'sender', displayName: 'Synthetic' }, channel: { id: 'channel', displayName: 'Synthetic' }, clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'own-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'own-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'NONE' },
    timeoutMs: 5000, clock: mono.read, cognitiveCycle: {
      context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768, tokenizerId: 'synthetic-count',
        countMessages(messages) { counted.push(JSON.stringify(messages)); return messages.length; } },
      self: () => self.context({ kind: 'identity' }), perception: f.cycle.port,
      decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11,
        read: () => ({ modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 }, initiative: false }) },
      recall: { scope: 'native-4', modelId: 'synthetic-vector', limit: 4,
        policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
          centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
        async encode(request) { assert.equal(request.validateBeforeSend(), true);
          return { query: VECTOR, candidates: request.candidates.map(c => ({ ref: c.ref, embedding: VECTOR })) }; } },
    } });
  t.after(() => { form.control.close(); host.close(); service.owner.close(); admission.close(); vault.close(); authority.close(); });
  const bind = () => bindPerceptualMemoryChoice({ store, run, host, record: candidate.record,
    itemRoles: [{ itemId: 0, role: 'adoptedConclusion' }], disclosure: 'NONE' });
  assert.equal(store.readPerceptualMemoryReceipt(run, candidate.record), null); assert.throws(bind, /NOT_PUBLISHED/);
  const receipt = form.approve(candidate), binding = bind(); assert.deepEqual(binding.refs, receipt.results.map(r => r.ref));
  const call = async (requestId: string) => {
    const result = await host.considerCognitive({ requestId, selection: binding.select() });
    for (let i = 0; i < 100 && host.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(host.snapshot().actualPending, false); return result;
  };
  const recall = await call('actual-recall'); assert.equal(recall.kind === 'SELECTED' && recall.option, 'RECALL');
  if (recall.kind !== 'SELECTED' || recall.option !== 'RECALL') assert.fail();
  assert.deepEqual(host.readRecallCandidates(recall.candidates), binding.refs);
  assert.deepEqual(cognitiveContext(wires[0]!.messages).memory, [], 'approval and binding alone do not expose remembered text');
  option = 'SILENT'; const next = await call('actual-use'); assert.equal(next.kind === 'SELECTED' && next.option, 'SILENT');
  assert.deepEqual(cognitiveContext(wires.at(-1)!.messages).memory.map(x => x.text), [STATEMENT]);
  assert(counted.includes(JSON.stringify(wires.at(-1)!.messages)));
  const stored = store.read(run, receipt.results[0]!.ref)!; assert(stored.trace?.version === 1);
  if (stored.trace.source.percept !== 'said') assert.fail();
  assert.equal(stored.trace.source.visualMetadataSha256, sha(JSON.stringify(v.metadata)));
  assert.equal(JSON.stringify(store.retrievalSnapshotForRun(run, binding.refs)).includes('data:image'), false);
  writeFileSync(join(directory, 'actual-requests.json'), JSON.stringify({ formation: form.wires, cognitive: wires }, null, 2) + '\n');
});
