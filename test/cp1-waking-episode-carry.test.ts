import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { createHash } from 'node:crypto';
import { syncBuiltinESMExports } from 'node:module';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { WakingTrialOptions } from '../examples/cp1-waking-trial.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import type { Cp1LocalBindings, Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import type { FormationEncoderIdentity } from '../src/memory-formation.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';

test('waking startup binds two previously approved episodes across UTC days and rejects a bad second item atomically', async t => {
  // The Store and journal capture the wall-clock function on import.
  let wall = Date.parse('2026-06-07T23:59:59.800Z');
  t.mock.method(Date, 'now', () => wall);
  const { cp1BodyFixtureConfig } = await import('./fixtures/cp1-body-config.ts');
  const { wakingAffectFixture, wakingPhysiology } = await import('./fixtures/waking-physiology.ts');
  const { createWakingTrialBindings } = await import('../examples/cp1-waking-trial.ts');
  const { loadWakingAffectProfile } = await import('../examples/cp1-waking-affect-profile.ts');
  const { createRawTextHttpPortWithDiagnostics } = await import('../src/raw-text-http.ts');
  const { MemoryStore } = await import('../src/store.ts');
  const { BODY_SUMMARY_UNITS } = await import('../src/edge-body-summary.ts');
  const { DECISION_OPTIONS } = await import('../src/cognitive-decision-codec.ts');
  const { EDGE_IFACE } = await import('../src/edge-percept-contract.ts');
  const root = mkdtempSync(join(tmpdir(), 'waking-episode-carry-')), runDirectory = join(root, 'run');
  mkdirSync(runDirectory, { mode: 0o700 });
  const template = cp1BodyFixtureConfig(root, runDirectory);
  const base = { ...template, vault: { ...template.vault, maxCalls: 8 }, limits: { total: 8, hourly: 8, daily: 8 },
    sleep: wakingPhysiology(), perception: { ...template.perception, taskFeedback: true as const } };
  const affect = loadWakingAffectProfile(wakingAffectFixture(root));
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://formation.synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-formation', maxTokens: 4096 };
  const notes = ['The first parcel has a copper label.', 'The second parcel has a silver label.'] as const;
  const suffixes = [' Source slip Aster.', ' Source slip Iris.'] as const;
  const reply = (data: unknown) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
    message: { role: 'assistant', content: JSON.stringify(data) } }] }), { headers: { 'content-type': 'application/json' } });
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const req = JSON.parse(JSON.parse(String(init!.body)).messages[1].content), dialogue = req.dialogue;
    const statement = notes.find(note => dialogue.turns[0].text.startsWith(note));
    assert(statement);
    const colour = statement === notes[0] ? 'copper' : 'silver';
    const data = req.pageId !== undefined ? { version: 1, dialogueId: dialogue.dialogueId, pageId: req.pageId, relations: [] }
      : { version: 1, dialogueId: dialogue.dialogueId, items: [{ id: 0, op: 'assert', kind: 'fact', statement,
        validFrom: dialogue.date, validTo: null, targets: [], evidence: [{ turn: 0, quote: statement }],
        semantics: { subject: { text: statement === notes[0] ? 'first parcel' : 'second parcel', kind: 'description' }, relation: 'label', value: { kind: 'text', text: colour, unit: null },
          polarity: 'positive', modality: 'asserted' } }] };
    return reply(data);
  } });
  const encoder: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
    revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', workerSha256: 'a'.repeat(64), manifestSha256: 'b'.repeat(64),
    dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
  const vector = Array.from({ length: 384 }, (_, i) => Number(i === 0));
  const calibrated = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  const perceptualMemory: NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> = {
    formation: { rawConfig, rawText: raw.port, encoder, bank: { sourceSha256: 'c'.repeat(64), records: [], encoder, embeddings: [] },
      embedding: { async encode() { return assert.fail('empty synthetic bank'); } }, budget: { contextTokens: 16384, countPromptTokens: () => 100 },
      validateBeforeSend: () => true, structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1' },
    bindTraceProducer: bindSyntheticTraceProducer,
    permissions: { transientRawText: true, publish: true, invalidate: false, recall: true },
    dayRecall: { claimLookupBudget: 0, authorizeOriginal() { return assert.fail('no original read during carry or note recall'); } },
    recall: { scope: 'native-4', modelId: 'synthetic-fixed-encoder', limit: 2,
      policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
        centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibrated, dense: calibrated, hybrid: calibrated } },
      async encode(input) { assert(input.validateBeforeSend()); return { query: vector, candidates: input.candidates.map(c => ({ ref: c.ref, embedding: vector })) }; } } };
  let closedPorts = 0;
  const options = { affect, memoryPorts: { perceptualMemory, async close() { closedPorts++; } },
    formation: { choose: () => null, review: () => null } };
  const ports = { send() { return assert.fail('no device action during startup'); } };
  // The ordinary launcher uses the current run ticket from its START observation on each cold open.
  function reopen(): Cp1LocalBindingsConfig {
    const starts = readdirSync(runDirectory).filter(file => file.startsWith('cp1-observations-'))
      .map(file => JSON.parse(readFileSync(join(runDirectory, file), 'utf8').split('\n')[0]!).run as RunTicket);
    const run = starts.sort((a, b) => b.runtimeEpoch - a.runtimeEpoch)[0]!;
    return { ...base, mode: 'open', run, authority: { ...base.authority, mode: 'open' } };
  }

  const counted: RawTextMessage[][] = [], sent: RawTextMessage[][] = [];
  const counter = t.mock.method(childProcess, 'spawnSync', ((cmd: string, _args: unknown, options: { input: string }) => {
    assert.equal(cmd, base.tokenizer.pythonPath);
    const request = JSON.parse(options.input);
    assert.equal(createHash('sha256').update(JSON.stringify(request.messages)).digest('hex'), request.messagesSha256);
    counted.push(request.messages);
    const stdout = JSON.stringify({ tokens: request.messages.length, messagesSha256: request.messagesSha256 });
    return { pid: 0, status: 0, stderr: '', stdout, signal: null, output: [null, stdout, ''] };
  }) as typeof childProcess.spawnSync);
  syncBuiltinESMExports();
  let option: 'SILENT' | 'RECALL' = 'SILENT', calls = 0;
  const priorFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    assert.equal(String(url), base.http.endpoint);
    sent.push(JSON.parse(String(init!.body)).messages);
    const query = JSON.stringify({ dayClaim: 2, cue: 'first parcel', day: '2026-06-07', basis: 'note' });
    return reply({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(name => [name, name === option ? 4 : -4])),
      payloads: option === 'RECALL' ? { RECALL: { query } } : {} });
  };
  t.after(() => { globalThis.fetch = priorFetch; counter.mock.restore(); syncBuiltinESMExports(); });
  async function ask(bindings: Cp1LocalBindings, selected: typeof option) {
    option = selected;
    const start = counted.length, previous = sent.length;
    const result = await bindings.host.considerCognitive({ requestId: 'waking-carry-' + ++calls, selection: bindings.select() });
    for (let i = 0; i < 100 && bindings.host.snapshot().actualPending; i++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(result.kind === 'SELECTED' && result.option, selected, JSON.stringify(result));
    assert.equal(sent.length, previous + 1);
    const messages = sent.at(-1)!, countedHere = counted.slice(start);
    assert(countedHere.some(row => JSON.stringify(row) === JSON.stringify(messages)));
    return { result, messages, countedHere };
  }

  const openPaged = (selected: WakingTrialOptions) => createWakingTrialBindings(base, ports, selected);
  const seed = await openPaged({ ...options, carry: { day: 'yesterday', choose: () => null } });
  t.after(() => seed.bindings.close());
  assert.equal(seed.carry.pages, 1);
  assert.equal(seed.carry.status, 'EMPTY');
  function connect(bindings: Cp1LocalBindings, session: string) {
    const perception = bindings.perception, clock = 'edge-mono';
    let seq = 0;
    const envelope = () => ({ iface: EDGE_IFACE, body_id: base.perception.body.body_id, session, seq: ++seq });
    assert.equal(perception.receive({ ...envelope(), kind: 'link_echo', nonce: perception.probe().nonce, clocks: { [clock]: 100 } }).outcome, 'ADMITTED');
    const values = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k, k === 'cpu_load' ? { value: .3, n: 30 } : { unknown: 'unsupported' }]));
    assert.equal(perception.receive({ ...envelope(), iface: 'edge-perception/0.4', kind: 'body_summary', clock,
      t_start: 70, t_end: 100, t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2',
      source: base.perception.interoception!.source, values, unreadable_limits: [] }).outcome, 'ADMITTED');
    return (content: string) => assert.equal(perception.receive({ ...envelope(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' },
      label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100, clock, clock_unc: 0, valid_until: null, stage: 'final',
      segment: seq, content, confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null,
      speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  }
  const recordHearing = connect(seed.bindings, 'synthetic-parcels');
  async function publish(content: string, historyIndex: number) {
    recordHearing(content);
    const memory = seed.bindings.perceptualMemory!;
    const formed = await memory.form({ historyIndex, requestId: 'parcel-' + historyIndex, date: new Date(wall).toISOString().slice(0, 10),
      language: 'en', targetSourceRefs: [], signal: new AbortController().signal });
    assert.equal(formed.status, 'FORMED_NOT_PUBLISHED');
    const receipt = memory.approve({ candidateSha256: formed.candidateSha256, itemIds: [0], invalidations: [] });
    assert('results' in receipt);
    return { selection: { record: formed.record, itemId: 0 }, ref: receipt.results[0]!.ref };
  }
  const earlier = await publish(notes[0] + suffixes[0], 0);
  wall += 400;
  const later = await publish(notes[1] + suffixes[1], 1);
  assert.notEqual(new Date(earlier.selection.record.receivedAtMs).getUTCDate(), new Date(later.selection.record.receivedAtMs).getUTCDate());
  await seed.bindings.close();

  const legacy = await createWakingTrialBindings(reopen(), ports, { ...options, carry: { day: 'yesterday', maxPages: 1, choose(candidates) {
    assert.deepEqual(candidates.map(c => c.ref), [earlier.ref]);
    return { record: candidates[0]!.record, itemId: candidates[0]!.itemId, role: 'goal' };
  } } });
  t.after(() => legacy.bindings.close());
  assert.equal(legacy.carry.status, 'BOUND');
  assert.equal(legacy.carry.utcDay, '2026-06-07');
  assert.deepEqual(legacy.carry.ref, earlier.ref);
  const neutral = connect(legacy.bindings, 'synthetic-neutrals');
  const atReopen = await ask(legacy.bindings, 'SILENT');
  t.diagnostic('Initial cold reopen retained synthetic source words: ' + notes.map(note => JSON.stringify(atReopen.messages).includes(note)).join(','));
  for (let i = 0; i < 14; i++) neutral('Routine checkpoint ' + i + '.');
  await ask(legacy.bindings, 'SILENT');
  await legacy.bindings.close();

  const episodes = [{ ...earlier.selection, role: 'goal' }, { ...later.selection, role: 'openQuestion' }] as const;
  const question = 'What did yesterday\'s note say about the first parcel?';
  const otherOnly = await createWakingTrialBindings(reopen(), ports, { ...options, carry: { episodes: [episodes[1]] } });
  t.after(() => otherOnly.bindings.close());
  assert.deepEqual(otherOnly.carry.slots, { goal: null, openQuestion: later.ref, adoptedConclusion: null, nextStep: null });
  connect(otherOnly.bindings, 'synthetic-nontarget')(question);
  const control = await ask(otherOnly.bindings, 'RECALL');
  assert.equal(control.result.dayClaim?.outcome, 'UNKNOWN');
  assert.equal(control.result.dayClaim.statement, null);
  const controlNext = await ask(otherOnly.bindings, 'SILENT');
  assert(!JSON.stringify([...control.countedHere, ...controlNext.countedHere]).includes('copper'));
  await otherOnly.bindings.close();

  const snapshots = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun');
  const selectedEarlier = () => snapshots.mock.calls.some(call => call.arguments[1].some((ref: SourceRef) => ref.id === earlier.ref.id));
  const trial = await createWakingTrialBindings(reopen(), ports, { ...options, carry: { episodes } });
  t.after(() => trial.bindings.close());
  const slots = { goal: earlier.ref, openQuestion: later.ref, adoptedConclusion: null, nextStep: null };
  assert.deepEqual(trial.carry, { status: 'EPISODES_BOUND', slots, hostUse: 'NOT_OBSERVED' });
  assert.deepEqual(trial.carry.slots, slots);
  assert.equal(selectedEarlier(), true);
  assert.equal(trial.bindings.select().version, 1);
  assert.equal(trial.bindings.host.select(slots).version, 1);
  connect(trial.bindings, 'synthetic-recall')(question);
  const before = await ask(trial.bindings, 'RECALL');
  assert(JSON.stringify(before.messages).includes(question));
  for (const request of before.countedHere) for (const message of request) {
    for (const text of [...notes, ...suffixes, 'copper', 'silver']) assert(!JSON.stringify(message).includes(text));
  }
  assert.equal(before.result.dayClaim?.outcome, 'ATTRIBUTED_NOTE');
  assert.deepEqual(before.result.dayClaim.witness?.ref, earlier.ref);
  assert.deepEqual(before.result.dayClaim.lookup, { budget: 0, attempts: 0, completedReads: 0 });
  const after = await ask(trial.bindings, 'SILENT');
  const memory = after.messages.flatMap(message => {
    if (typeof message.content !== 'string') return [];
    try {
      const section = JSON.parse(message.content);
      return section.purpose === 'bounded-cognitive-cycle-context' ? [section.memory] : [];
    } catch { return []; }
  });
  assert.equal(memory.length, 1);
  const [use] = memory[0];
  assert.equal(memory[0].length, 1);
  assert.equal(use.text, notes[0]); assert.deepEqual(use.evidence.channels, ['heard']);
  const citation = 'ref-' + createHash('sha256').update(JSON.stringify([earlier.ref.id, earlier.ref.revision])).digest('hex');
  assert.equal(use.id, citation); assert.deepEqual(use.citations, [citation]);
  for (const request of after.countedHere) for (const message of request) {
    const serialized = JSON.stringify(message);
    assert(![notes[1], ...suffixes].some(text => serialized.includes(text)));
    if (serialized.includes(notes[0])) assert.equal(JSON.parse(String(message.content)).purpose, 'bounded-cognitive-cycle-context');
  }
  await trial.bindings.close();

  snapshots.mock.resetCalls();
  await assert.rejects(createWakingTrialBindings(reopen(), ports, { ...options, carry: {
    episodes: [episodes[0], { ...episodes[1], itemId: 9 }] } }), /DAY_MEMORY_ITEM_NOT_APPROVED/);
  assert.equal(selectedEarlier(), false);
  await assert.rejects(createWakingTrialBindings(reopen(), ports, { ...options, carry: { episodes: [] } }), /WF1_LIMIT/);
  await assert.rejects(createWakingTrialBindings(reopen(), ports, { ...options, carry: {
    episodes: [...episodes, ...episodes, episodes[0]] } }), /WF1_LIMIT/);
  await assert.rejects(createWakingTrialBindings(reopen(), ports, { ...options, carry: {
    episodes, day: 'yesterday', choose: () => null } }), /WF1_FIELDS/);
  assert.equal(selectedEarlier(), false);
  assert.equal(closedPorts, 8);
});
