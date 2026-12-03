import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test, { type TestContext } from 'node:test';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import type { DayClaimPrediction, DayRecallQuestion } from '../src/day-claim-recall.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import type { FormationEncoderIdentity } from '../src/memory-formation.ts';
import type { RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';

import type { ToolRecordRef } from '../src/memory-trace.ts';

const hash = (bytes: string) => createHash('sha256').update(bytes).digest('hex');
const reply = (data: unknown) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content: JSON.stringify(data) } }] }), { headers: { 'content-type': 'application/json' } });
const day1 = '2026-05-07', day2 = '2026-05-08';
const first = 'The paper lantern is amber.', second = 'The paper lantern is violet.';
const prefix = '备忘🌱 ', durable = 'The station clock shows noon.';
const rival = 'The paper lantern is indigo.';
const mixed = [first, durable, rival].join(' ');
const laterClock = 'Service log: The station clock shows six.';
const spool = '彩绸线轴在抽屉里轻响两声。';
// Native readers bind their wall-clock function on first import. Both serial scenarios
// reset this same clock before opening their own fresh vault, driver and record journal.
let wall = 0;
const syntheticNow = () => wall;

async function memoryFor(allowed: () => boolean, lookups: number[], predictions: DayClaimPrediction[], encoded: string[][] = []) {
  const { createRawTextHttpPortWithDiagnostics } = await import('../src/raw-text-http.ts');
  const rawConfig: RawTextHttpConfig = { endpoint: 'https://formation.synthetic.invalid/v1/chat/completions',
    protocol: 'openai-chat-completions', model: 'synthetic-formation', maxTokens: 4096 };
  const transport = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const request = JSON.parse(JSON.parse(String(init!.body)).messages[1].content), d = request.dialogue;
    if (request.pageId !== undefined) return reply({ version: 1, dialogueId: d.dialogueId, pageId: request.pageId, relations: [] });
    const content: string = d.turns[0].text, current = content.includes(second), statement = current ? second : first;
    const item = (id: number, sentence: string, subject: string, relation: string, value: string, validTo: string | null, quote: string) => ({
      id, op: 'assert', kind: 'fact', statement: sentence, validFrom: d.date, validTo, targets: [], evidence: [{ turn: 0, quote }],
      semantics: { subject: { kind: 'description', text: subject }, relation, value: { kind: 'text', text: value, unit: null },
        polarity: 'positive', modality: 'asserted' } });
    const items = [item(0, statement, 'paper lantern', 'colour', current ? 'violet' : 'amber', d.date,
      current ? prefix + statement + ' Synthetic unused tail.' : statement)];
    if (content === spool) return reply({ version: 1, dialogueId: d.dialogueId,
      items: [item(0, spool, '彩绸线轴', '响声', '两声', null, spool)] });
    if (content === laterClock) return reply({ version: 1, dialogueId: d.dialogueId,
      items: [item(0, laterClock, 'station clock', 'reading', 'six', null, laterClock)] });
    if (content === mixed) items.push(item(1, durable, 'station clock', 'reading', 'noon', null, durable),
      item(2, rival, 'paper lantern', 'colour', 'indigo', d.date, rival));
    return reply({ version: 1, dialogueId: d.dialogueId, items });
  } });
  const encoder: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
    revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', workerSha256: 'a'.repeat(64), manifestSha256: 'b'.repeat(64),
    dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  const vector = Array.from({ length: 384 }, (_, i) => Number(i === 0));
  const memory: NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> = {
    formation: { rawConfig, rawText: transport.port, encoder, bank: { sourceSha256: 'c'.repeat(64), records: [], encoder, embeddings: [] },
      embedding: { async encode() { throw new Error('empty synthetic bank'); } }, budget: { contextTokens: 16384, countPromptTokens: () => 100 },
      validateBeforeSend: () => true, structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1' },
    bindTraceProducer: bindSyntheticTraceProducer,
    permissions: { transientRawText: true, publish: true, invalidate: false, recall: true },
    dayRecall: { claimLookupBudget: 1, authorizeOriginal(record, prediction) { assert(prediction && Object.isFrozen(prediction));
      predictions.push(prediction); lookups.push(record.historyIndex); return allowed(); } },
    recall: { scope: 'native-4', modelId: 'synthetic-encoder', limit: 4, policy: { version: 1,
      featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0), centers: Array(9).fill(0),
      scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
      async encode(input) { assert(input.validateBeforeSend()); assert(['paper lantern colour', 'station clock reading', 'clock by station', 'Where did we hear the evening chimes?', 'station clock', '彩绸线轴'].includes(input.query));
        encoded.push(input.candidates.map(c => c.text));
        const otherAxis = Array.from({ length: 384 }, (_, i) => Number(i === 1));
        return { query: vector, candidates: input.candidates.map(c => ({ ref: c.ref,
          embedding: input.query === 'Where did we hear the evening chimes?' && c.text !== laterClock ? otherAxis : vector })) }; } } };
  return memory;
}

test('ordinary waking driver forms today, checks its original, speaks from the counted note, and handles a next-day change and denial',
  t => exerciseWakingDay(t, 'cross-day'));
test('the waking driver carries one verified wording into the next counted request and withholds unavailable wording',
  t => exerciseWakingDay(t, 'wording'));

async function exerciseWakingDay(t: TestContext, scenario: 'cross-day' | 'wording') {
  // Bind the synthetic wall before importing the native readers. The production monotonic clock is untouched.
  wall = Date.parse(day1 + 'T23:59:59.800Z');
  const realNow = Date.now;
  Date.now = syntheticNow;
  t.after(() => { Date.now = realNow; });
  const { cp1BodyFixtureConfig } = await import('./fixtures/cp1-body-config.ts');
  const { wakingAffectFixture, wakingPhysiology } = await import('./fixtures/waking-physiology.ts');
  const { createWakingTrialBindings } = await import('../examples/cp1-waking-trial.ts');
  const { loadWakingAffectProfile } = await import('../examples/cp1-waking-affect-profile.ts');
  const { createPerceptualDriver } = await import('../src/perceptual-driver.ts');
  const { BODY_SUMMARY_UNITS } = await import('../src/edge-body-summary.ts');
  const { DECISION_OPTIONS } = await import('../src/cognitive-decision-codec.ts');
  const { EDGE_IFACE } = await import('../src/edge-percept-contract.ts');
  const root = mkdtempSync(join(tmpdir(), 'day-claim-')), runDirectory = join(root, 'run');
  mkdirSync(runDirectory, { mode: 0o700 });
  const base = cp1BodyFixtureConfig(root, runDirectory), lookups: number[] = [], predictions: DayClaimPrediction[] = [];
  let authorized = true;
  const encoded: string[][] = [];
  const memory = await memoryFor(() => authorized, lookups, predictions, encoded);
  const tokenizer = t.mock.method(childProcess, 'spawnSync', ((cmd: string, _args: unknown, options: { input: string }) => {
    assert.equal(cmd, base.tokenizer.pythonPath);
    const req = JSON.parse(options.input); assert.equal(hash(JSON.stringify(req.messages)), req.messagesSha256);
    const stdout = JSON.stringify({ tokens: req.messages.length, messagesSha256: req.messagesSha256 });
    return { pid: 0, status: 0, stderr: '', stdout, signal: null, output: [null, stdout, ''] };
  }) as typeof childProcess.spawnSync);
  syncBuiltinESMExports();
  const prior = globalThis.fetch, sent: string[] = [], contexts: Array<{ outcome: string | null; values: string[] }> = [];
  let ask: DayRecallQuestion | null = null;
  let clarify: { topic: string; source: string; knownAtMs: number } | null = null;
  globalThis.fetch = async (url, init) => {
    assert.equal(String(url), base.http.endpoint);
    const msgs: RawTextMessage[] = JSON.parse(String(init!.body)).messages;
    const sections = msgs.flatMap(m => { if (typeof m.content !== 'string') return [];
      try { return [JSON.parse(m.content)]; } catch { return []; } });
    const guide = sections.find(s => s.purpose === 'day-claim-recall');
    assert.equal(guide?.requestAtMs, wall); assert.equal(guide.requestUtcDay, new Date(wall).toISOString().slice(0, 10));
    const evidence = sections.find(s => s.purpose === 'native-day-claim');
    const bounded = sections.find(s => s.purpose === 'bounded-cognitive-cycle-context');
    if (evidence?.knownByMs !== undefined && evidence.knownByMs < evidence.requestAtMs) {
      assert.equal(evidence.historicalAnswer?.throughMs, evidence.knownByMs);
      assert.match(evidence.historicalAnswer.evidence, /dated evidence in this receipt/);
      assert.match(evidence.historicalAnswer.livePerception, /Current sensory input/);
    } else assert.equal(evidence?.historicalAnswer, undefined);
    const values: string[] = bounded.memory.map((m: { text: string }) => m.text);
    contexts.push({ outcome: evidence?.outcome ?? null, values });
    const matched = evidence && bounded.memory.find((m: { id: string }) => m.id === evidence.citedMemoryId);
    const suggestion = evidence?.clarificationCandidates?.[0];
    const topic = suggestion && bounded.memory.find((m: { id: string }) => m.id === suggestion.memoryId);
    if (topic) clarify = { topic: topic.text, source: suggestion.source, knownAtMs: suggestion.knownAtMs };
    const sourceLabel = evidence?.conflict && bounded.memory.find((m: { id: string }) =>
      evidence.timeline.some((entry: { memoryId: string; position: string }) => entry.memoryId === m.id && entry.position === 'AT'));
    const option = ask ? 'RECALL' : matched && evidence.outcome !== 'UNKNOWN' ? 'SPEAK' : topic || sourceLabel ? 'ASK' : 'SILENT';
    const payloads = ask ? { RECALL: { query: JSON.stringify(ask) } }
      : option === 'SPEAK' ? { SPEAK: { mode: 'SAY', say: matched.text } }
      : option === 'ASK' ? { ASK: { mode: 'SAY', say: sourceLabel ? 'Do you mean the note labelled ' + sourceLabel.text + '?'
        : 'Do you mean the ' + topic.text + '?', purpose: 'clarify_input' } } : {};
    ask = null;
    return reply({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads });
  };
  t.after(() => { globalThis.fetch = prior; tokenizer.mock.restore(); syncBuiltinESMExports(); });
  const raws = scenario === 'wording' ? [spool] : [first, second].map(s => prefix + s + ' Synthetic unused tail.');
  const together = await createWakingTrialBindings({ ...base, sleep: wakingPhysiology(), limits: { total: 28, hourly: 28, daily: 28 },
    vault: { ...base.vault, maxCalls: 28 }, perception: { ...base.perception, taskFeedback: true } },
    { send(command) { if (command.kind === 'say' && 'text' in command) sent.push(String(command.text)); return 'handed_over'; } },
    { affect: loadWakingAffectProfile(wakingAffectFixture(root)), memoryPorts: { perceptualMemory: memory, async close() {} },
      carry: { day: 'yesterday', choose: () => null },
      formation: { maxFormations: 2, choose(sources) {
        const record = sources.find(s => raws.some(raw => hash(raw) === s.contentSha256));
        return record ? { record, language: scenario === 'wording' ? 'zh' : 'en' } : null;
      }, review: () => ({ itemId: 0, role: 'openQuestion' }) } });
  const bindings = together.bindings, body = base.perception.body.body_id, clock = 'edge-mono', session = 'lantern';
  let seq = 0;
  const next = () => ({ iface: EDGE_IFACE, body_id: body, session, seq: ++seq });
  assert.equal(bindings.perception.receive({ ...next(), kind: 'link_echo', nonce: bindings.perception.probe().nonce, clocks: { [clock]: 100 } }).outcome, 'ADMITTED');
  const values = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k, k === 'cpu_load' ? { value: .3, n: 30 } : { unknown: 'unsupported' }]));
  assert.equal(bindings.perception.receive({ ...next(), iface: 'edge-perception/0.4', kind: 'body_summary', clock,
    t_start: 70, t_end: 100, t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2',
    source: base.perception.interoception!.source, values, unreadable_limits: [] }).outcome, 'ADMITTED');
  const results: CognitiveCycleResult[] = [], errors: string[] = [];
  const driver = createPerceptualDriver(bindings, { onResult: (_id, result) => results.push(result), onError: err => errors.push(err.code) });
  t.after(async () => { await driver.close(); });
  async function hear(content: string) {
    const count = results.length;
    assert.equal(driver.receive({ ...next(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' },
      label_ns: 'synthetic', calib: { asr: null }, t_start: 99, t_end: 100, clock, clock_unc: 0, valid_until: null, stage: 'final',
      segment: seq, content, confidence: .8, alternatives: [], lang: scenario === 'wording' ? 'zh' : 'en', affect_other: null, events: [], track_id: null,
      speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
    await driver.idle(); await together.memory.idle(); assert.deepEqual(errors, []); assert.equal(results.length, count + 1);
    return results.at(-1)!;
  }
  async function query(day: string, basis: 'note' | 'original' = 'original', subject = 'paper lantern', relation = 'colour') {
    ask = { dayClaim: 1, subject, relation, source: 'heard', day, basis };
    const got = await hear('What colour did the hearing record give for the paper lantern on ' + day + '?');
    assert.equal(got.kind === 'SELECTED' && got.option, 'RECALL', JSON.stringify({ kind: got.kind, code: 'code' in got && got.code }));
    assert(got.dayClaim);
    return got.dayClaim;
  }
  await hear(raws[0]!);
  assert.equal(together.memory.status().binding, 'BOUND');
  if (scenario === 'wording') {
    const original = async (cue: string, askedFor?: string) => {
      ask = { dayClaim: 2, day: day1, cue, ...(askedFor === undefined ? {} : { askedFor }), basis: 'original', source: 'heard' };
      const got = await hear(askedFor ? cue + '，' + askedFor : cue);
      assert(got.kind === 'SELECTED' && got.option === 'RECALL' && got.dayClaim);
      return got.dayClaim;
    };
    const wording = '我指的是彩绸线轴。请核对笔记里写的是怎样的原话？';
    const verified = await original(wording);
    assert.equal(verified.statement, spool); assert.equal(verified.outcome, 'ATTRIBUTED_QUOTE');
    assert.deepEqual(verified.lookup, { budget: 1, attempts: 1, completedReads: 1 });
    assert.deepEqual(verified.range, { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(spool) });
    const spoken = await hear('请把刚才核过的那句话念给我。');
    assert(spoken.kind === 'SELECTED' && spoken.option === 'SPEAK');
    assert.deepEqual(contexts.at(-1), { outcome: 'ATTRIBUTED_QUOTE', values: [spool] }); assert.equal(sent.at(-1), spool);
    const missing = await original('我指的是彩绸线轴。它的价格是多少？请核对原话。');
    assert.equal(missing.reason, 'UNRECORDED_ATTRIBUTE'); assert.equal(missing.lookup.attempts, 0);
    await hear('刚才查到它的价格了吗？');
    assert.deepEqual(contexts.at(-1), { outcome: 'UNKNOWN', values: [] });
    authorized = false;
    const denied = await original('彩绸线轴', '原文如何表述？');
    assert.equal(denied.reason, 'ORIGINAL_NOT_AUTHORIZED'); assert.deepEqual(denied.lookup, { budget: 1, attempts: 1, completedReads: 0 });
    await hear('现在能核实原话吗？'); assert.deepEqual(contexts.at(-1), { outcome: 'UNKNOWN', values: [] });
    assert.equal(lookups.length, 2); return;
  }
  const same = await query(day1);
  assert.equal(same.outcome, 'ATTRIBUTED_QUOTE'); assert.equal(same.statement, first); assert.equal(same.action, 'LOOKUP');
  assert.deepEqual(same.range, { unit: 'UTF8_BYTES', startInclusive: Buffer.byteLength(prefix), endExclusive: Buffer.byteLength(prefix + first) });
  assert.equal(same.requestAtMs, wall); assert.equal(same.witness?.origin.percept, 'heard');
  assert.deepEqual(same.lookup, { budget: 1, attempts: 1, completedReads: 1 });
  const speech = await hear('Please finish the previous question.');
  assert.equal(speech.kind === 'SELECTED' && speech.option, 'SPEAK');
  assert(speech.perception?.commands.some(c => c.kind === 'SAY' && c.state === 'HANDED_OVER'));
  assert.deepEqual(contexts.at(-1), { outcome: 'ATTRIBUTED_QUOTE', values: [first] });
  assert.equal(contexts.at(-2)?.outcome, null); assert.deepEqual(sent, [first]);
  wall += 20;
  await hear(mixed);
  const { readPerceptualDaySources } = await import('../src/perceptual-cycle.ts');
  const journal = readPerceptualDaySources(bindings.perception, { fromMs: wall, untilMs: wall + 1, afterSequence: 0,
    throughSequence: null, limit: 8 });
  const source = journal.rows.find(row => row.record?.contentSha256 === hash(mixed))?.record;
  assert(source);
  const daily = bindings.perceptualMemory!;
  const formed = await daily.form({ historyIndex: source.historyIndex, requestId: 'publish-two-claims', date: day1, language: 'en',
    targetSourceRefs: [], signal: new AbortController().signal });
  assert.equal(formed.status, 'FORMED_NOT_PUBLISHED');
  if (formed.status !== 'FORMED_NOT_PUBLISHED') assert.fail('expected native publication candidate');
  assert.deepEqual(formed.memories.map(m => m.eligibility), ['ELIGIBLE', 'ELIGIBLE', 'ELIGIBLE']);
  daily.approve({ candidateSha256: formed.candidateSha256, itemIds: [0, 1, 2], invalidations: [] });
  daily.bind({ record: source, itemRoles: [{ itemId: 0, role: 'openQuestion' }, { itemId: 2, role: 'goal' }] });
  const competing = await query(day1);
  assert.equal(competing.reason, 'AMBIGUOUS'); assert.equal(competing.lookup.attempts, 0); assert.equal(competing.confidence, null);
  const two = daily.bind({ record: source, itemRoles: [{ itemId: 0, role: 'openQuestion' }, { itemId: 1, role: 'goal' }] });
  wall = Date.parse(day2 + 'T00:00:00.200Z');
  const survivor = await query(day2, 'note', 'station clock', 'reading');
  assert.deepEqual(survivor.witness?.ref, two.slots.goal); assert.equal(survivor.statement, durable);
  const history = await query(day1, 'note', 'station clock', 'reading');
  assert.equal(history.requestAtMs, wall); assert.equal(history.question?.day, day1); assert.equal(history.statement, durable);
  const noExpired = await query(day1, 'note'); assert.equal(noExpired.reason, 'NO_GRANTED_MATCH');
  await hear('Please finish that earlier question.');
  await hear(raws[1]!); assert.equal(together.memory.status().appliedFormations, 2);
  assert.deepEqual(contexts.at(-1), { outcome: null, values: [] });
  const changed = await query(day2);
  assert.equal(changed.statement, second); assert.notDeepEqual(changed.witness?.ref, same.witness?.ref);
  assert.equal(changed.witness?.validFromDay, day2); assert.equal(changed.requestAtMs, wall);
  assert.equal(changed.preLookup?.matchingRanges, 0); assert.equal(changed.preLookup?.longerRanges, 1);
  assert.equal(changed.preLookup, predictions[1]); assert.equal(changed.range?.startInclusive, Buffer.byteLength(prefix));
  const secondSpeech = await hear('Please finish the second-day question.');
  assert.equal(secondSpeech.kind === 'SELECTED' && secondSpeech.option, 'SPEAK'); assert.equal(sent.at(-1), second);
  const historic = await query(day1);
  assert.equal(historic.outcome, 'UNKNOWN'); assert.equal(historic.reason, 'NO_GRANTED_MATCH');
  assert.deepEqual(historic.lookup, { budget: 1, attempts: 0, completedReads: 0 });
  authorized = false;
  const denied = await query(day2);
  assert.equal(denied.reason, 'ORIGINAL_NOT_AUTHORIZED'); assert.equal(denied.statement, null); assert.equal(denied.confidence, null);
  assert.deepEqual(denied.lookup, { budget: 1, attempts: 1, completedReads: 0 });
  const silent = await hear('Please finish the previous question.');
  assert.equal(silent.kind === 'SELECTED' && silent.option, 'SILENT'); assert.deepEqual(contexts.at(-1), { outcome: 'UNKNOWN', values: [] });
  const noted = await query(day2, 'note');
  assert.equal(noted.statement, second); assert.equal(noted.action, 'ANSWER'); assert.equal(noted.confidence?.event, 'APPROVED_NOTE_REPORTS_STATEMENT');
  assert.deepEqual(noted.lookup, { budget: 1, attempts: 0, completedReads: 0 }); assert.equal(lookups.length, 3);
  assert.equal(same.preLookup, predictions[0]); assert.equal(denied.preLookup, predictions[2]);
  assert.equal(same.preLookup?.matchingRanges, 1); assert.equal(same.preLookup?.probability, 13 / 14);
  assert.equal(changed.preLookup?.probability, 13 / 38);
  assert.equal(noted.preLookup, null);
  const observationLog = readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-'))!;
  const logged = readFileSync(join(runDirectory, observationLog), 'utf8').trim().split('\n').map(line => JSON.parse(line))
    .filter(row => row.phase === 'HOST_RETURN').map(row => row.result.dayClaim).filter(Boolean);
  assert(logged.some(row => row.preLookup?.probability === 13 / 38 && row.verifiedEvent === 'CITED_RANGE_CONTAINS_STATEMENT'));
  assert(logged.some(row => row.reason === 'ORIGINAL_NOT_AUTHORIZED' && row.lookup.completedReads === 0));
  for (const row of logged) {
    assert.deepEqual(Object.keys(row).sort(), ['action', 'lookup', 'outcome', 'preLookup', 'reason', 'verifiedEvent']);
    if (row.preLookup) assert.deepEqual(Object.keys(row.preLookup).sort(), ['citedRanges', 'event', 'longerRanges', 'matchingRanges', 'probability']);
  }
  const { narrowStalePerceptualChoice } = await import('../src/perceptual-memory-choice.ts');
  assert.throws(() => narrowStalePerceptualChoice(two), /GRANT_REFUSED/);
  const kept = await query(day2, 'note'); assert.deepEqual(kept.witness?.ref, changed.witness?.ref);
  assert(!JSON.stringify(noted).includes('Synthetic unused tail')); assert.equal(same.confidence?.event, 'CITED_RANGE_CONTAINS_STATEMENT');

  // Keep yesterday's ongoing publication and today's separate hearing in one explicit local grant.
  const priorKnowledge = Date.parse(day1 + 'T23:59:59.990Z');
  wall += 10;
  await hear(laterClock);
  const later = readPerceptualDaySources(bindings.perception, { fromMs: wall, untilMs: wall + 1, afterSequence: 0,
    throughSequence: null, limit: 8 }).rows.find(row => row.record?.contentSha256 === hash(laterClock))?.record;
  assert(later);
  const fresh = await daily.form({ historyIndex: later.historyIndex, requestId: 'publish-later-clock', date: day2, language: 'en',
    targetSourceRefs: [], signal: new AbortController().signal });
  assert.equal(fresh.status, 'FORMED_NOT_PUBLISHED');
  if (fresh.status !== 'FORMED_NOT_PUBLISHED') assert.fail('expected a native candidate');
  daily.approve({ candidateSha256: fresh.candidateSha256, itemIds: [0], invalidations: [] });
  const items = [{ record: source, itemId: 1, role: 'goal' }, { record: later, itemId: 0, role: 'openQuestion' }] as const;
  const day = daily.dayRecall!;
  const choice = day.bindEpisodes({ items });
  assert.equal(choice.refs.length, 2);
  assert.equal(choice, day.bindEpisodes({ items }));
  assert.throws(() => day.bindEpisodes({ items: [items[0], { ...items[1], itemId: 7 }] }));
  const recall = async (askedDay: string, knownByMs?: number, cue = 'clock by station') => {
    ask = { dayClaim: 2, cue, day: askedDay, ...(knownByMs === undefined ? {} : { knownByMs }) };
    const got = await hear('What does the note about the clock by the station say?');
    assert(got.kind === 'SELECTED' && got.option === 'RECALL' && got.dayClaim?.episode);
    return got.dayClaim;
  };
  const reads = lookups.length;
  const asKnown = await recall(day1, priorKnowledge);
  assert.equal(asKnown.statement, durable); assert.deepEqual(encoded.at(-1), [durable]);
  assert.deepEqual(asKnown.episode!.timeline.map(e => e.position), ['AT']);
  await hear('Please finish that earlier question.');
  assert.deepEqual(contexts.at(-1), { outcome: 'ATTRIBUTED_NOTE', values: [durable] });
  const retrospect = await recall(day1);
  assert.deepEqual(retrospect.episode!.timeline.map(e => e.position), ['AT', 'AFTER']);
  assert.equal(retrospect.statement, durable); assert.deepEqual(retrospect.episode!.links, []);
  await hear('Please finish the retrospective question.');
  assert.deepEqual(new Set(contexts.at(-1)!.values), new Set([durable, laterClock])); assert.equal(sent.at(-1), durable);
  const clash = await recall(day2);
  assert.equal(clash.reason, 'AMBIGUOUS'); assert.equal(clash.statement, null);
  const disputed = await hear('Please finish the unresolved question.');
  assert(disputed.kind === 'SELECTED' && disputed.option === 'ASK');
  assert.deepEqual(contexts.at(-1), { outcome: 'UNKNOWN', values: ['Service log'] });
  assert.equal(sent.at(-1), 'Do you mean the note labelled Service log?'); assert.equal(lookups.length, reads);
  const paper = changed.witness?.origin; assert(paper?.kind === 'percept_record_ref');
  day.bindEpisodes({ items: [items[1], { record: paper, itemId: 0, role: 'goal' }] });
  const uncertain = await recall(day2, undefined, 'Where did we hear the evening chimes?');
  assert.equal(uncertain.episode?.navigation?.route, 'SEMANTIC_LEAD_ONLY'); assert.equal(uncertain.statement, null);
  assert.equal(uncertain.lookup.attempts, 0);
  const follow = await hear('Could you clarify which experience?');
  assert(follow.kind === 'SELECTED' && follow.option === 'ASK');
  assert.deepEqual(clarify, { topic: 'station clock', source: 'heard', knownAtMs: wall });
  assert.deepEqual(contexts.at(-1), { outcome: 'UNKNOWN', values: ['station clock'] });
  assert.equal(sent.at(-1), 'Do you mean the station clock?'); assert.equal(lookups.length, reads);
  // The user's explicit clarification is a new counted opportunity. It may identify the note,
  // but does not grant an original read or replay the old unresolved result.
  const confirmation = 'I confused the two. Which reading belongs to station clock?';
  ask = { dayClaim: 2, day: day2, cue: confirmation, source: 'heard', basis: 'note' };
  const confirmed = await hear(confirmation);
  assert(confirmed.kind === 'SELECTED' && confirmed.option === 'RECALL' && confirmed.dayClaim);
  assert.equal(confirmed.dayClaim.statement, laterClock); assert.equal(confirmed.dayClaim.outcome, 'ATTRIBUTED_NOTE');
  assert.notEqual(confirmed.dayClaim.requestId, uncertain.requestId); assert.equal(confirmed.dayClaim.lookup.attempts, 0);
  const finished = await hear('What was its reading?');
  assert(finished.kind === 'SELECTED' && finished.option === 'SPEAK');
  assert.deepEqual(contexts.at(-1), { outcome: 'ATTRIBUTED_NOTE', values: [laterClock] });
  assert.equal(sent.at(-1), laterClock); assert.equal(lookups.length, reads);
}

test('field original access binds an exact approved record, live owner and original lookup allocation', async () => {
  const { withWakingClaimAccess } = await import('../examples/cp1-waking-claim-access.ts');
  let current = true, previous = true, revokeInPrior = false;
  const memory = await memoryFor(() => previous, [], []);
  const record: ToolRecordRef = { kind: 'percept_record_ref', journalId: 'synthetic', bodyId: 'fixture', session: 'fixture',
    sequence: 2, historyIndex: 1, contentSha256: hash(first), contentUnits: first.length, receivedAtMs: 30,
    observedAtMs: 29, percept: 'heard', readAction: null };
  function mount(records: ToolRecordRef[], budget?: 0 | 1) {
    return withWakingClaimAccess({ perceptualMemory: { ...memory, dayRecall: {
      ...(budget === undefined ? {} : { claimLookupBudget: budget }), authorizeOriginal: () => { if (revokeInPrior) current = false; return previous; } } }, async close() {} },
    records, () => current).perceptualMemory.dayRecall!;
  }
  assert.equal(mount([]).claimLookupBudget, 1); assert.equal(mount([]).authorizeOriginal!(record), false);
  const original = [record], enabled = mount(original);
  original.length = 0;
  assert.equal(enabled.authorizeOriginal!(record), true);
  assert.equal(enabled.authorizeOriginal!({ ...record, sequence: 3 }), false);
  previous = false; assert.equal(enabled.authorizeOriginal!(record), false);
  previous = true; current = false; assert.equal(enabled.authorizeOriginal!(record), false);
  current = true; revokeInPrior = true;
  assert.equal(enabled.authorizeOriginal!(record), false);
  assert.equal(mount([record], 0).claimLookupBudget, 0);
  const noteOnly = withWakingClaimAccess({ perceptualMemory: { ...memory, dayRecall: {},
    permissions: { ...memory.permissions, transientRawText: false } }, async close() {} }, [], () => true);
  assert.equal(noteOnly.perceptualMemory.dayRecall!.authorizeOriginal, undefined);
});
