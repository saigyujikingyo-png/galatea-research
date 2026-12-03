import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { withWakingMemory } from '../examples/cp1-waking-memory-profile.ts';
import { withWakingTurnMemory } from '../examples/cp1-waking-turn-memory.ts';
import type { WakingTurnMemoryPolicy } from '../examples/cp1-waking-turn-memory.ts';
import { createWakingTrialBindings } from '../examples/cp1-waking-trial.ts';
import { loadWakingAffectProfile } from '../examples/cp1-waking-affect-profile.ts';
import { wakingAffectFixture, wakingPhysiology } from './fixtures/waking-physiology.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import type { ReadCommand } from '../src/edge-percept-contract.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { BODY_SUMMARY_UNITS } from '../src/edge-body-summary.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';
import type { FormationEncoderIdentity } from '../src/memory-formation.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';

const statement = 'The blue lamp might be absent.';
const raw = 'Perhaps the blue lamp was absent. Synthetic private tail 17.';
const notebook = 'The green notebook might be absent.';
const hash = (value: string) => createHash('sha256').update(value).digest('hex');
const vector = Array.from({ length: 384 }, (_, index) => Number(index === 0));
const encoder: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', workerSha256: 'a'.repeat(64), manifestSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const reply = (body: unknown) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content: JSON.stringify(body) } }] }), { headers: { 'content-type': 'application/json' } });
function memoryConfig(formed: string[], publish: boolean): NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> {
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://formation.synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-formation', maxTokens: 4096 };
  const transport = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const request = JSON.parse(JSON.parse(String(init!.body)).messages[1].content);
    if (request.pageId !== undefined) return reply({ version: 1, dialogueId: request.dialogue.dialogueId, pageId: request.pageId, relations: [] });
    const content = request.dialogue.turns[0].text;
    formed.push(content);
    const second = content === notebook;
    return reply({ version: 1, dialogueId: request.dialogue.dialogueId, items: [{ id: 0, op: 'assert', kind: 'inference', statement: second ? notebook : statement,
      validFrom: request.dialogue.date, validTo: request.dialogue.date, targets: [], evidence: [{ turn: 0, quote: request.dialogue.turns[0].text }],
      semantics: { subject: { text: second ? 'green notebook' : 'blue lamp', kind: 'description' }, relation: 'presence',
        value: { kind: 'text', text: 'absent', unit: null }, polarity: 'negative', modality: 'uncertain' } }] });
  } });
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  return { formation: { rawText: transport.port, rawConfig, encoder,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder, embeddings: [] },
    embedding: { async encode() { throw new Error('EMPTY_SYNTHETIC_BANK'); } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1' },
    bindTraceProducer: bindSyntheticTraceProducer,
    permissions: { transientRawText: true, publish, invalidate: false, recall: true },
    dayRecall: { authorizeOriginal: () => false },
    recall: { scope: 'native-4', modelId: 'synthetic-encoder', limit: 4,
      policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
        centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
      async encode(input) { assert(input.validateBeforeSend()); return { query: vector, candidates: input.candidates.map(c => ({ ref: c.ref, embedding: vector })) }; } } };
}

const step = () => new Promise<void>(resolve => setImmediate(resolve));
function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>(settle => { resolve = settle; });
  return { promise, resolve };
}
const relevant = (sources: Parameters<WakingTurnMemoryPolicy['choose']>[0]) => {
  const record = sources.find(source => source.contentSha256 === hash(raw) || source.contentSha256 === hash(notebook));
  return record ? { record, language: 'en' as const } : null;
};
async function setup(t: TestContext, policy: WakingTurnMemoryPolicy, integrated?: 'analytic' | 'trained', publish = true) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-waking-turn-')), runDirectory = join(root, 'run');
  mkdirSync(runDirectory, { mode: 0o700 }); t.diagnostic('retained synthetic native driver ' + root);
  const { body: nativeBody, ...base } = cp1BodyFixtureConfig(root, runDirectory), formed: string[] = [];
  const config = withWakingMemory({ ...base, perceptualMemory: memoryConfig(formed, publish), limits: { total: 20, hourly: 20, daily: 20 },
    vault: { ...base.vault, maxCalls: 20 } });
  const body = base.perception.body.body_id, session = 'synthetic-turn', clock = integrated ? 'edge-mono' : 'edge';
  const counter = t.mock.method(childProcess, 'spawnSync', ((cmd: string, _args: unknown, options: { input: string }) => {
    assert.equal(cmd, config.tokenizer.pythonPath); const request = JSON.parse(options.input);
    assert.equal(hash(JSON.stringify(request.messages)), request.messagesSha256);
    const stdout = JSON.stringify({ tokens: request.messages.length, messagesSha256: request.messagesSha256 });
    return { pid: 0, status: 0, stderr: '', stdout, signal: null, output: [null, stdout, ''] };
  }) as typeof childProcess.spawnSync); syncBuiltinESMExports();
  const previous = globalThis.fetch, contexts: { memory: Array<{ text: string; evidence?: { channels: string[] } }> }[] = [];
  let scripted: 'SILENT' | 'RECALL' | 'READ' | 'INVALID' = 'SILENT', read: ReadCommand | undefined;
  let hold: (() => Promise<void>) | undefined, recallQuery = 'blue lamp';
  globalThis.fetch = async (url, init) => {
    assert.equal(String(url), config.http.endpoint);
    const messages: RawTextMessage[] = JSON.parse(String(init!.body)).messages;
    const context = messages.flatMap(message => { if (typeof message.content !== 'string') return [];
      try { const parsed = JSON.parse(message.content); return parsed.purpose === 'bounded-cognitive-cycle-context' ? [parsed] : []; } catch { return []; } });
    assert.equal(context.length, 1); contexts.push(context[0]);
    const next = scripted; scripted = 'SILENT';
    const gate = hold; hold = undefined; if (gate) await gate();
    if (next === 'INVALID') return reply({ synthetic: 'undecodable' });
    const option = next === 'READ' ? 'ACT' : next;
    return reply({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])),
      payloads: next === 'RECALL' ? { RECALL: { query: recallQuery } } : next === 'READ' ? { ACT: { action: 'READ', item: '1' } } : {} });
  };
  const ports: Parameters<typeof createCp1LocalBindings>[1] = { send(command) {
    assert.equal(command.kind, 'read'); read = command as ReadCommand; return 'handed_over';
  } };
  let disposed = 0;
  const { perceptualMemory, ...baseTrial } = config;
  function trainedProfile() {
    const bytes = readFileSync(process.env.WAKING_AFFECT_SPEC!);
    assert.equal(createHash('sha256').update(bytes).digest('hex'), process.env.WAKING_AFFECT_SPEC_SHA256);
    return JSON.parse(bytes.toString('utf8'));
  }
  const affect = integrated === undefined ? null : loadWakingAffectProfile(integrated === 'analytic'
    ? wakingAffectFixture(root) : trainedProfile());
  const together = affect === null ? null : await createWakingTrialBindings({ ...baseTrial, body: nativeBody, sleep: wakingPhysiology(),
    perception: { ...config.perception, taskFeedback: true } }, ports, {
    affect, memoryPorts: { perceptualMemory, async close() { disposed++; } },
    carry: { day: 'yesterday', choose: () => null }, formation: policy });
  const original = together?.bindings ?? createCp1LocalBindings(config, ports);
  let seq = 0;
  const next = () => ({ iface: EDGE_IFACE, body_id: body, session, seq: ++seq });
  function heard(content: string) { return { ...next(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' },
    label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100, clock, clock_unc: 0,
    valid_until: null, stage: 'final', segment: seq, content, confidence: .8, alternatives: [], lang: 'en', affect_other: null,
    events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }; }
  assert.equal(original.perception.receive({ ...next(), kind: 'link_echo', nonce: original.perception.probe().nonce, clocks: { [clock]: 100 } }).outcome, 'ADMITTED');
  if (integrated) {
    const values = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k, k === 'cpu_load' ? { value: .3, n: 30 } : { unknown: 'unsupported' }]));
    assert.equal(original.perception.receive({ ...next(), iface: 'edge-perception/0.4', kind: 'body_summary', clock,
      t_start: 70, t_end: 100, t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2',
      source: config.perception.interoception!.source, values, unreadable_limits: [] }).outcome, 'ADMITTED');
  }
  assert.equal(original.perception.receive(heard('old synthetic journal; do not select')).outcome, 'ADMITTED');
  const turns = together ? { ...together.memory, bindings: together.bindings } : withWakingTurnMemory(original, policy), results: CognitiveCycleResult[] = [], errors: string[] = [];
  assert.equal(turns.bindings.perception, original.perception);
  assert.throws(() => withWakingTurnMemory(turns.bindings, policy), /ALREADY_INSTALLED/);
  const driver = createPerceptualDriver(turns.bindings, { onResult: (_id, result) => results.push(result), onError: e => errors.push(e.code) });
  t.after(async () => { try { await driver.close(); } finally { globalThis.fetch = previous; counter.mock.restore(); syncBuiltinESMExports(); } });
  const receive = (record: unknown) => { const result = driver.receive(record); assert.equal(result.outcome, 'ADMITTED', result.code ?? undefined); };
  return { root, original, turns, driver, affect, disposed: () => disposed, carry: together?.carry, contexts, results, errors, formed, hear: (content: string) => receive(heard(content)),
    async quiet() { await driver.idle(); await turns.idle(); },
    script(option: typeof scripted, query = 'blue lamp') { scripted = option; recallQuery = query; },
    holdNext() {
      let entered!: () => void, release!: () => void;
      const ready = new Promise<void>(resolve => { entered = resolve; }), wait = new Promise<void>(resolve => { release = resolve; });
      hold = () => { entered(); return wait; };
      return { ready, release };
    },
    async readText(content: string) {
      scripted = 'READ'; receive({ ...next(), kind: 'text_arrival', device: 'chat', item: 'synthetic-item', sender_label: 'Synthetic',
        t_arrival: 100, clock, size: 'short' });
      for (let i = 0; i < 200 && !read; i++) await step();
      assert(read, 'real Host must hand off a READ command');
      receive({ ...next(), kind: 'read_result', action: read.action, nonce: read.nonce, device: read.device, item: read.item,
        sender_label: 'Synthetic', text: content, from: read.from, upto: read.from + content.length, total: read.from + content.length,
        complete: true, read_s: 2, interrupted_by: null, t_start: 98, t_end: 100, clock });
      await driver.idle(); await turns.idle();
    },
  };
}

test('real driver offers only fresh covered hearing, confirms a reviewed approved item once and the next Host can recall it', async t => {
  const offered: number[][] = [];
  const f = await setup(t, { choose(sources) {
    offered.push(sources.map(ref => ref.historyIndex)); assert(!JSON.stringify(sources).includes(raw));
    const selected = sources.find(ref => ref.contentSha256 === hash(raw));
    return selected ? { record: selected, language: 'en' } : null;
  }, review(candidate) {
    assert.equal(candidate.record.percept, 'heard'); assert.equal(candidate.memories[0]!.eligibility, 'ELIGIBLE');
    return { itemId: 0, role: 'adoptedConclusion' };
  } });
  f.script('INVALID'); f.hear('uncertain synthetic Host'); await f.quiet();
  assert.equal(f.formed.length, 0); assert.equal(f.turns.status().skippedUncertain, 1);
  f.hear('synthetic unselected turn'); await f.quiet();
  assert.deepEqual(offered, [[2]]);
  f.hear(raw); await f.quiet();
  assert.deepEqual(offered, [[2], [3]]); assert.deepEqual(f.formed, [raw]);
  assert.equal(f.turns.status().phase, 'APPLIED'); assert.equal(f.turns.status().binding, 'BOUND');
  assert.deepEqual(f.contexts.at(-1)!.memory, []);
  f.script('RECALL'); f.hear('Recall the blue light.'); await f.quiet();
  assert.equal(f.results.at(-1)?.kind, 'SELECTED');
  // This hearing already cues the approved note; the explicit lookup still has its own next turn.
  assert.deepEqual(f.contexts.at(-1)!.memory.map(m => [m.text, m.evidence?.channels]), [[statement, ['heard']]]);
  assert(!JSON.stringify(f.contexts.at(-1)!.memory).includes('Synthetic private tail'));
  f.hear('Now use the reviewed memory.'); await f.quiet();
  assert.deepEqual(f.contexts.at(-1)!.memory.map(item => [item.text, item.evidence?.channels]), [[statement, ['heard']]]);
  assert.equal(f.formed.length, 1); assert.deepEqual(f.errors, []);
  await f.driver.close(); assert.equal(f.turns.status().phase, 'APPLIED'); assert(f.turns.status().closed);
});

test('an input arriving while the model is busy stays with the next completed native history cut', async t => {
  const batches: number[][] = [];
  const f = await setup(t, { choose(sources) { batches.push(sources.map(ref => ref.historyIndex)); return null; },
    review() { return assert.fail('no source was selected for formation'); } });
  const gate = f.holdNext();
  f.hear('earlier synthetic hearing'); await gate.ready;
  try { f.hear('later synthetic hearing during the held Host call'); } finally { gate.release(); }
  await f.quiet();
  assert.deepEqual(batches, [[1], [2]]); assert.equal(f.formed.length, 0);
  assert.equal(f.turns.status().phase, 'ARMED'); assert.equal(f.results.length, 2);
});

test('only a native READ receipt covered by the Host is offered, and close fences a pending local review', async t => {
  const sources: string[] = [];
  let release!: () => void, reviewed!: () => void;
  const hold = new Promise<void>(resolve => { release = resolve; }), atReview = new Promise<void>(resolve => { reviewed = resolve; });
  const f = await setup(t, { choose(offered) {
    sources.push(...offered.map(ref => ref.percept)); const record = offered.find(ref => ref.percept === 'read');
    return record ? { record, language: 'en' } : null;
  }, async review(candidate) {
    assert.equal(candidate.record.percept, 'read'); reviewed(); await hold; return { itemId: 0, role: 'goal' };
  } });
  const reading = f.readText(raw);
  try {
    await Promise.race([atReview, reading.then(() => assert.fail('no reviewed native read receipt'))]);
    assert.deepEqual(sources, ['read']); assert.deepEqual(f.formed, [raw]); assert.equal(f.turns.status().phase, 'FORMING');
    await f.driver.close(); assert.equal(f.turns.status().closed, true); assert.equal(f.turns.status().binding, 'NONE');
  } finally { release(); }
  await reading; assert.equal(f.turns.status().phase, 'CLOSED_BEFORE_APPROVAL');
  assert.equal(f.turns.status().binding, 'NONE'); assert.equal(f.formed.length, 1);
});

for (const mode of ['analytic', 'trained'] as const) test('one waking Host forms and consumes new hearing with ' + mode + ' physiology values',
  { skip: mode === 'trained' && !process.env.WAKING_AFFECT_SPEC }, async t => {
    const f = await setup(t, { choose(sources) {
      const record = sources.find(item => item.contentSha256 === hash(raw));
      return record ? { record, language: 'en' } : null;
    }, review(candidate) { return { itemId: candidate.memories[0]!.itemId, role: 'openQuestion' }; } }, mode);
    assert.equal(f.carry?.status, 'EMPTY');
    assert.equal(typeof Object.getOwnPropertyDescriptor(f.original, 'host')?.get, 'function');
    assert.equal(f.original.perception.currentTaskGoal?.(), null);
    f.hear(raw); await f.quiet();
    assert.equal(f.turns.status().binding, 'BOUND');
    const value = f.results.at(-1)?.observation?.diagnostic?.decision?.actionValueV2;
    assert.equal(value?.weightsSha256, f.affect!.value!.sha256);
    assert.equal(value?.source, 'learned-candidate-value');
    assert.equal(f.original.sleep!.snapshot().physiology.v2!.p16.sourceVersion, 'core-physiology/1');
    // A neutral hearing isolates the scripted active retrieval from the separate passive cue.
    f.script('RECALL'); f.hear('Please continue.'); await f.quiet();
    assert.deepEqual(f.contexts.at(-1)?.memory, []);
    f.hear('Now use it.'); await f.quiet();
    const used = f.contexts.at(-1)!.memory;
    assert.deepEqual(used.map(m => [m.text, m.evidence?.channels]), [[statement, ['heard']]]);
    assert.deepEqual(f.formed, [raw]);
    assert.deepEqual(f.errors, []);
    await f.driver.close(); await f.original.close(); assert.equal(f.disposed(), 1);
  });

test('integrated close retains the memory ports until its cancelled native formation and review finish', async t => {
  let release!: () => void, arrived!: () => void;
  const pending = new Promise<void>(resolve => { release = resolve; });
  const reviewing = new Promise<void>(resolve => { arrived = resolve; });
  const f = await setup(t, {
    choose(sources) { return { record: sources[0]!, language: 'en' }; },
    async review() { arrived(); await pending; return { itemId: 0, role: 'goal' }; },
  }, 'analytic');
  f.hear(raw);
  await Promise.race([reviewing, f.quiet().then(() => assert.fail('expected a pending native review'))]);
  const closing = f.original.close();
  try { assert(f.turns.status().closed); assert.equal(f.disposed(), 0); }
  finally { release(); }
  await closing;
  assert.equal(f.turns.status().phase, 'CLOSED_BEFORE_APPROVAL');
  assert.equal(f.turns.status().binding, 'NONE');
  assert.equal(f.disposed(), 1);
});

test('the waking trial forms two separately covered heard/read facts, preserves both day claims and stops at its selected limit', async t => {
  const reviewed: number[] = [];
  const f = await setup(t, { maxFormations: 2, choose: relevant, review(candidate) {
    reviewed.push(candidate.record.historyIndex);
    return reviewed.length === 1 ? { itemId: 0, role: 'goal' } : { itemId: 0 };
  } }, 'analytic');
  const day = () => f.original.perceptualMemory!.dayRecall!.page({ day: 'today', limit: 8 }).entries
    .flatMap(entry => entry.claims.map(claim => ({ record: entry.record, statement: claim.statement, ref: claim.ref })));
  f.hear(raw); await f.quiet();
  const first = day(); assert.equal(first.length, 1);
  assert.equal(first[0]!.record.contentSha256, hash(raw)); assert.equal(first[0]!.statement, statement);
  assert.equal(f.turns.status().binding, 'BOUND');
  await f.readText(notebook);
  const both = day();
  assert.deepEqual(both.map(row => [row.record.percept, row.record.contentSha256, row.statement]), [
    ['heard', hash(raw), statement], ['read', hash(notebook), notebook]]);
  assert.deepEqual(both[0], first[0]); assert.notDeepEqual(both[0]!.ref, both[1]!.ref);
  assert.deepEqual(reviewed, both.map(row => row.record.historyIndex));
  const last = f.turns.status();
  assert.equal(last.phase, 'APPLIED'); assert.equal(last.historyIndex, reviewed[1]);
  assert.equal(last.binding, 'NONE'); assert.equal(last.attemptedFormations, 2); assert.equal(last.appliedFormations, 2);
  f.hear(raw); await f.quiet();
  assert.deepEqual(day(), both); assert.deepEqual(f.turns.status(), last);
  assert.deepEqual(f.formed, [raw, notebook]); assert.deepEqual(f.errors, []);
});

test('a busy native opportunity is accounted once and never reviewed later, even when the selector reenters the observer', async t => {
  const started = deferred(), release = deferred();
  const seen: number[] = [], offered: string[] = [];
  const busyFact = 'A different synthetic fact arriving while review is pending.';
  let reenter: (() => void) | undefined;
  const f = await setup(t, { maxFormations: 2, choose(sources) {
    offered.push(...sources.map(source => source.contentSha256));
    reenter?.();
    const busyRecord = sources.find(source => source.contentSha256 === hash(busyFact));
    return busyRecord ? { record: busyRecord, language: 'en' } : relevant(sources);
  }, async review(candidate) {
    seen.push(candidate.record.historyIndex);
    if (seen.length === 1) { started.resolve(); await release.promise; }
    return { itemId: 0, role: 'goal' };
  } }, 'analytic');
  f.hear(raw);
  await Promise.race([started.promise, f.quiet().then(() => assert.fail('expected first review'))]);
  try {
    f.hear(busyFact); await f.driver.idle();
    assert.deepEqual(f.formed, [raw]); assert.equal(f.turns.status().phase, 'FORMING');
    assert.equal(f.turns.status().historyIndex, seen[0]); assert.equal(f.turns.status().skippedBusy, 1);
  } finally { release.resolve(); }
  await f.quiet();
  const busy = f.results.at(-1)!;
  const requestId = busy.observation?.diagnostic?.requestId; assert(requestId);
  reenter = () => f.turns.bindings.observe!({ phase: 'HOST_RETURN', requestId, result: busy });
  reenter(); assert.equal(f.turns.status().skippedBusy, 1);
  f.hear(notebook); await f.quiet();
  assert.deepEqual(f.formed, [raw, notebook]); assert.deepEqual(seen, [1, 3]);
  assert(!offered.includes(hash(busyFact)));
  const claims = f.original.perceptualMemory!.dayRecall!.page({ day: 'today', limit: 8 }).entries;
  assert.deepEqual(claims.map(row => [row.record.contentSha256, row.claims[0]!.statement]), [[hash(raw), statement], [hash(notebook), notebook]]);
  assert.equal(f.turns.status().appliedFormations, 2); assert.equal(f.turns.status().skippedBusy, 1);
  f.script('RECALL', 'green notebook'); f.hear('Recall the green notebook.'); await f.quiet();
  f.hear('Now use that reviewed evidence.'); await f.quiet();
  assert.deepEqual(f.contexts.at(-1)!.memory.map(item => [item.text, item.evidence?.channels]), [[notebook, ['heard']]]);
});

test('close during the second review keeps the first publication separate and fences the pending approval', async t => {
  const started = deferred(), release = deferred();
  const f = await setup(t, { maxFormations: 3, choose: relevant, async review(candidate) {
    if (candidate.record.contentSha256 === hash(notebook)) { started.resolve(); await release.promise; }
    return { itemId: 0, role: 'goal' };
  } }, 'analytic');
  f.hear(raw); await f.quiet(); assert.equal(f.turns.status().binding, 'BOUND');
  f.hear(notebook);
  await Promise.race([started.promise, f.quiet().then(() => assert.fail('expected second review'))]);
  const active = f.turns.status(); assert.equal(active.phase, 'FORMING'); assert.equal(active.itemId, null);
  assert.equal(active.binding, 'NONE'); assert.equal(active.attemptedFormations, 2); assert.equal(active.appliedFormations, 1);
  const closing = f.original.close();
  try { assert.equal(f.turns.status().closed, true); assert.equal(f.disposed(), 0); }
  finally { release.resolve(); }
  await closing;
  assert.equal(f.turns.status().phase, 'CLOSED_BEFORE_APPROVAL'); assert.equal(f.turns.status().binding, 'NONE');
  assert.equal(f.turns.status().appliedFormations, 1); assert.equal(f.disposed(), 1);
});

test('ambiguous approval consumes the attempt and never replays the original event or starts another one', async t => {
  const f = await setup(t, { maxFormations: Number.MAX_SAFE_INTEGER, choose: relevant, review: () => ({ itemId: 0, role: 'goal' }) }, 'analytic', false);
  f.hear(raw); await f.quiet();
  const unknown = f.turns.status(); assert.equal(unknown.phase, 'UNKNOWN'); assert.equal(unknown.appliedFormations, 0);
  const prior = f.results.at(-1)!;
  const requestId = prior.observation?.diagnostic?.requestId; assert(requestId);
  f.turns.bindings.observe!({ phase: 'HOST_RETURN', requestId, result: prior });
  f.hear(notebook); await f.quiet();
  assert.deepEqual(f.formed, [raw]); assert.deepEqual(f.turns.status(), unknown);
  assert.deepEqual(f.original.perceptualMemory!.dayRecall!.page({ day: 'today', limit: 8 }).entries, []);
});

test('decline consumes its selected source and budget; a distinct source can still be explicitly published', async t => {
  const f = await setup(t, { maxFormations: 2, choose: relevant, review(candidate) {
    return candidate.record.contentSha256 === hash(raw) ? null : { itemId: 0, role: 'goal' };
  } }, 'analytic');
  for (const limit of [0, -1, 1.5, NaN, Infinity]) {
    assert.throws(() => withWakingTurnMemory(f.original, { maxFormations: limit, choose: relevant, review: () => null }), /WF1_NUMBER/);
  }
  f.hear(raw); await f.quiet();
  const declined = f.turns.status(); assert.equal(declined.phase, 'DECLINED'); assert.equal(declined.attemptedFormations, 1);
  assert.equal(declined.appliedFormations, 0);
  const prior = f.results.at(-1)!, requestId = prior.observation?.diagnostic?.requestId; assert(requestId);
  f.turns.bindings.observe!({ phase: 'HOST_RETURN', requestId, result: prior });
  assert.deepEqual(f.turns.status(), declined);
  f.hear(notebook); await f.quiet(); f.hear(raw); await f.quiet();
  assert.deepEqual(f.formed, [raw, notebook]);
  assert.equal(f.turns.status().appliedFormations, 1); assert.equal(f.turns.status().attemptedFormations, 2);
  const entries = f.original.perceptualMemory!.dayRecall!.page({ day: 'today', limit: 8 }).entries;
  assert.deepEqual(entries.map(row => row.record.contentSha256), [hash(notebook)]);
});

test('the next selection cannot reuse an earlier grant or manufacture a new published day claim', async t => {
  let old: ReturnType<typeof relevant> = null;
  const f = await setup(t, { maxFormations: 2, choose(sources) {
    const current = relevant(sources);
    if (current === null) return null;
    old ??= current;
    return old;
  }, review: () => ({ itemId: 0, role: 'goal' }) }, 'analytic');
  f.hear(raw); await f.quiet(); assert.equal(f.turns.status().binding, 'BOUND');
  f.hear(notebook); await f.quiet();
  const last = f.turns.status(); assert.equal(last.phase, 'UNAVAILABLE'); assert.equal(last.binding, 'NONE');
  assert.equal(last.historyIndex, null); assert.equal(last.itemId, null); assert.equal(last.appliedFormations, 1);
  assert.equal(last.attemptedFormations, 1); assert.deepEqual(f.formed, [raw]);
  const entries = f.original.perceptualMemory!.dayRecall!.page({ day: 'today', limit: 8 }).entries;
  assert.deepEqual(entries.map(row => row.record.contentSha256), [hash(raw)]);
});

test('an over-capacity native opportunity is consumed as one cut even if its genuine return is observed again', async t => {
  const offered: string[] = [];
  const f = await setup(t, { maxFormations: 2, choose(sources) {
    offered.push(...sources.map(source => source.contentSha256)); return relevant(sources);
  }, review: () => ({ itemId: 0 }) }, 'analytic');
  for (let index = 0; index < 12; index++) f.hear('Synthetic coalesced source ' + index);
  await f.quiet();
  assert.equal(f.turns.status().skippedOverCapacity, 1); assert.deepEqual(offered, []);
  const prior = f.results.at(-1)!, requestId = prior.observation?.diagnostic?.requestId; assert(requestId);
  f.turns.bindings.observe!({ phase: 'HOST_RETURN', requestId, result: prior });
  assert.deepEqual(offered, []);
  f.hear(notebook); await f.quiet();
  assert.deepEqual(offered, [hash(notebook)]); assert.deepEqual(f.formed, [notebook]);
});

test('a 24-source covered burst leaves the next separately covered fact available, including when it is already in the journal', async t => {
  const offered: string[] = [];
  const f = await setup(t, { maxFormations: 2, choose(sources) {
    offered.push(...sources.map(source => source.contentSha256)); return relevant(sources);
  }, review: () => ({ itemId: 0 }) }, 'analytic');
  const gate = f.holdNext();
  for (let index = 0; index < 24; index++) f.hear('Synthetic oversized batch ' + index);
  await gate.ready;
  try { f.hear(notebook); } finally { gate.release(); }
  await f.quiet();
  assert.equal(f.results.length, 2); assert.equal(f.turns.status().skippedOverCapacity, 1);
  assert.deepEqual(offered, [hash(notebook)]); assert.deepEqual(f.formed, [notebook]);
  const first = f.results[0]!, requestId = first.observation?.diagnostic?.requestId; assert(requestId);
  f.turns.bindings.observe!({ phase: 'HOST_RETURN', requestId, result: first });
  f.hear(raw); await f.quiet();
  assert.deepEqual(offered, [hash(notebook), hash(raw)]); assert.deepEqual(f.formed, [notebook, raw]);
});

test('closing immediately after choosing a source fences formation before its first native request', async t => {
  let closeAfterSelection!: () => void, closing: Promise<unknown> | undefined;
  const f = await setup(t, { maxFormations: 2, choose(sources) {
    const selected = relevant(sources);
    if (selected) queueMicrotask(closeAfterSelection);
    return selected;
  }, review: () => assert.fail('closed before formation') }, 'analytic');
  closeAfterSelection = () => { closing = Promise.resolve(f.original.close()); };
  f.hear(raw); await f.quiet();
  assert(closing); await closing;
  assert.deepEqual(f.formed, []);
  const status = f.turns.status();
  assert.equal(status.phase, 'CLOSED_BEFORE_APPROVAL'); assert.equal(status.closed, true);
  assert.equal(status.binding, 'NONE'); assert.equal(status.attemptedFormations, 1); assert.equal(status.appliedFormations, 0);
});
