import { bindSyntheticTraceProducer } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import type { CycleContextMemory } from '../src/cognitive-cycle-context.ts';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig, Cp1SleepContext } from '../src/cp1-local-bindings.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { createNativeNightOwner } from '../src/native-night-owner.ts';
import type { NightPreSleepCopy } from '../src/night-consolidation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import type { FormationEncoderIdentity, MemoryFormationConfig } from '../src/memory-formation.ts';
import type { DialogueMemoryReceipt } from '../src/memory-trace.ts';
import { BODY_SUMMARY_UNITS } from '../src/edge-body-summary.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';

// Real CP1 factory, driver, Host, Body, Night, native dialogue formation/approval,
// Store, PWS, V5 RECALL and outgoing request. Only sensor/Raw/encoder/counter and
// current-self physical-owner responses are synthetic. No model/device acceptance.
const DAY = '2026-11-14', OLD = 'Rin lives in Kyoto.', NEW = 'Correction: Rin lives in Osaka.';
const PIN: NightPreSleepCopy = { kind: 'PRE_SLEEP_SELF_COPY', referenceDigest: '1'.repeat(64), snapshotDigest: '2'.repeat(64), receiptDigest: '3'.repeat(64) };
const VECTOR = Array.from({ length: 384 }, (_, i) => Number(i === 0));
const ENCODER: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3',
  manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64), dimension: 384, maxLength: 512,
  queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const pause = () => new Promise<void>(r => setTimeout(r, 10));
async function until(check: () => boolean) { for (let i = 0; i < 200; i++) { if (check()) return; await pause(); } assert.fail('bounded synthetic wait expired'); }
const reply = (value: unknown) => new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
  message: { role: 'assistant', content: JSON.stringify(value) } }] }), { headers: { 'content-type': 'application/json' } });
function context(wire: { messages: RawTextMessage[] }): { memory: CycleContextMemory[] } {
  for (const message of wire.messages) {
    const content = message.content;
    assert.ok(typeof content === 'string');
    try { const c = JSON.parse(content); if (c.purpose === 'bounded-cognitive-cycle-context') return c; } catch {}
  }
  throw new Error('ACTUAL_CONTEXT_MISSING');
}
function setup(t: TestContext, options: { roles?: 'enabled' | 'empty' | 'absent' | 'revoke'; hold?: boolean; minimumSleepMs?: number; dayRecall?: true; segmented?: true } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-light-memory-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ synthetic: true, realN: false, devices: false })); t.diagnostic('RETAINED: ' + root);
  const base = cp1BodyFixtureConfig(root, runDirectory), roleMode = options.roles ?? 'enabled';
  let roleCalls = 0, freezeCalls = 0, cancels = 0, ctx: Cp1SleepContext | undefined, receipt: DialogueMemoryReceipt | undefined;
  let resolveSettlement!: () => void;
  const settlement = new Promise<void>(r => { resolveSettlement = r; }); if (!options.hold) resolveSettlement();
  const wires: { messages: RawTextMessage[] }[] = [], lightWires: any[] = [], counted: RawTextMessage[][] = [];
  const commands: EffectorCommand[] = [], results: CognitiveCycleResult[] = [], errors: string[] = [];
  const rawConfig = { endpoint: 'https://synthetic-light.invalid/v1/chat/completions', protocol: 'openai-chat-completions' as const,
    model: 'synthetic-frozen-current', maxTokens: 4096 };
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async (_url, init) => {
    const wire = JSON.parse(init!.body as string), payload = JSON.parse(wire.messages[1].content); lightWires.push(wire);
    const name = wire.response_format?.json_schema?.name;
    if (name === 'night_clean_v1') return reply({ version: 1, eligibleTurns: payload.dialogue.turns.map((_: unknown, i: number) => i) });
    if (name === 'night_audit_v1') return reply({ version: 1, approvedItemIds: [1], invalidations: [] });
    const old = payload.dialogue.turns.findIndex((turn: any) => turn.text === OLD), corrected = payload.dialogue.turns.findIndex((turn: any) => turn.text === NEW);
    assert(old >= 0 && corrected > old);
    const semantic = (city: string) => ({ subject: { text: 'Rin', kind: 'named' }, relation: 'lives in',
      value: { kind: 'text', text: city, unit: null }, polarity: 'positive', modality: 'asserted' });
    return reply({ version: 1, dialogueId: payload.dialogue.dialogueId, items: [
      { id: 0, op: 'assert', kind: 'fact', statement: 'Rin lives in Kyoto', validFrom: DAY, validTo: null,
        targets: [], evidence: [{ turn: old, quote: OLD }], semantics: semantic('Kyoto') },
      { id: 1, op: 'correct', kind: 'fact', statement: 'Rin lives in Osaka', validFrom: DAY, validTo: null,
        targets: [0], evidence: [{ turn: old, quote: OLD }, { turn: corrected, quote: 'Rin lives in Osaka.' }], semantics: semantic('Osaka') },
    ] });
  } });
  const formation: MemoryFormationConfig = { rawText: raw.port, rawConfig, encoder: ENCODER,
    bank: { sourceSha256: 'c'.repeat(64), records: [], encoder: ENCODER, embeddings: [] },
    embedding: { async encode() { throw new Error('EMPTY_BANK_NO_ENCODING'); } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true,
    structuredOutput: 'json-schema-v1', semanticMode: 'subject-relation-v1' };
  const calibration = { status: 'QUALIFIED' as const, minimumTopScore: .1, minimumGap: 0, counts: null };
  const memory: NonNullable<Cp1LocalBindingsConfig['perceptualMemory']> = { formation,
    ...(options.dayRecall ? { dayRecall: { authorizeOriginal: () => true } } : {}),
    bindTraceProducer: bindSyntheticTraceProducer,
    permissions: { transientRawText: true, publish: true, invalidate: true, recall: true }, recall: {
      scope: 'native-4', modelId: 'synthetic-contract', limit: 4,
      policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
        centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
      async encode(input) { assert(input.validateBeforeSend()); return { query: VECTOR, candidates: input.candidates.map(c => ({ ref: c.ref, embedding: VECTOR })) }; },
    } };
  const counter = t.mock.method(childProcess, 'spawnSync', ((_command: unknown, _args: unknown, options: any) => {
    const input = JSON.parse(options.input); counted.push(input.messages);
    const stdout = JSON.stringify({ tokens: input.messages.length, messagesSha256: input.messagesSha256 });
    return { pid: 0, output: [null, stdout, ''], stdout, stderr: '', status: 0, signal: null };
  }) as typeof childProcess.spawnSync); syncBuiltinESMExports();
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    assert.equal(String(url), base.http.endpoint); wires.push(JSON.parse(init!.body as string)); const n = wires.length;
    const option: DecisionOption = n === 1 ? 'SPEAK' : n === 2 ? 'ACT' : n === 3 && (roleMode === 'enabled' || roleMode === 'revoke' || options.dayRecall) ? 'RECALL' : 'SILENT';
    const payloads: DecisionV5['payloads'] = option === 'SPEAK' ? { SPEAK: { mode: 'SAY', say: 'I heard you.' } }
      : option === 'ACT' ? { ACT: { action: 'RETAIN_COMMITMENT', selectedId: 'sleep-0-light' } }
      : option === 'RECALL' ? { RECALL: { query: 'Where does Rin live?' } } : {};
    return reply({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads });
  };
  const bindings = createCp1LocalBindings({ ...base, perceptualMemory: memory,
    ...(options.dayRecall ? { cognition: { ...base.cognition, memoryFeeling: { mode: 'categorical', demand: .5, sourceMonitoring: true } as const } } : {}),
    // Short declared synthetic recovery; production time constants are not changed.
    sleep: { physiology: { wakeTauMs: 3600000, sleepTauMs: 20, circadianPeriodMs: 86400000, circadianAmplitude: 0,
      sleepThreshold: .9, wakeThreshold: .1, minimumSleepMs: options.minimumSleepMs ?? 50, maximumSleepMs: 5000 }, initial: { pressure: .5, circadianPhase: 0 },
      intervalMs: 50, opportunityIntervalMs: 1000, maximumOpportunities: 0,
      plans: [{ id: 'light', text: 'Review this complete dialogue then wake.', stages: { light: true, deep: false, dream: false }, finish: 'KEEP_CURRENT' }],
      ...(roleMode === 'absent' ? {} : { lightMemoryRoles(value: DialogueMemoryReceipt) {
        roleCalls++; receipt = value; assert(Object.isFrozen(value)); assert.equal(value.currentStatus, 'active');
        if (roleMode === 'revoke') ctx!.vault.store.revoke(ctx!.run, value.sourceRefs[0]!);
        return roleMode === 'empty' ? [] : [{ itemId: value.results[0]!.itemId, role: 'adoptedConclusion' as const }];
      } }),
      prepare(value) {
        ctx = value; const { rawText: _raw, rawConfig: _http, validateBeforeSend: _guard, onDiagnostic: _diagnostic, ...originalFormation } = formation;
        const automatic = createNativeNightOwner({ cycle: value.perception, store: value.vault.store, run: value.run,
          dialogue: { fromHistoryIndex: 0, untilHistoryIndex: null, dialogueId: 'native-cp1-light', language: 'en', date: DAY,
            ...(options.segmented ? { segmentStartHistoryIndices: [0, 2] } : {}) },
          permissions: { transientRawText: true, publish: true, invalidate: false }, targetSourceRefs: [], formation: originalFormation,
          source: { freezeCurrent() { freezeCalls++; return { operationId: 'freeze-once',
            result: Promise.resolve({ operationId: 'freeze-once', referenceDigest: PIN.referenceDigest, value: PIN }),
            settled: Promise.resolve({ operationId: 'freeze-once', status: 'PHYSICALLY_SETTLED', receiptDigest: '4'.repeat(64) }), cancel() { cancels++; } }; },
            bind() { return { reference: PIN, rawText: raw.port, rawConfig, current: () => true,
              settled: async operationId => { await settlement; return { operationId, status: 'PHYSICALLY_SETTLED', receiptDigest: '5'.repeat(64) }; },
              cancel() { cancels++; } }; },
          } });
        return { bindings: { mode: 'LIGHT_ONLY', automatic }, input: { mode: 'LIGHT_ONLY', referenceVersionDigest: PIN.referenceDigest } };
      },
    } }, { send(command) { commands.push(command); return 'handed_over'; } });
  const driver = createPerceptualDriver(bindings, { onResult: (_id, result) => results.push(result), onError: error => errors.push(error.code) });
  t.after(async () => { resolveSettlement(); await driver.close(); globalThis.fetch = originalFetch; counter.mock.restore(); syncBuiltinESMExports(); });
  let seq = 0;
  const common = () => ({ iface: 'edge-perception/0.3', body_id: 'synthetic-body', session: 'session', seq: ++seq });
  assert.equal(driver.receive({ ...common(), kind: 'link_echo', nonce: driver.probe().nonce, clocks: { 'edge-mono': 100 } }).outcome, 'ADMITTED');
  const values = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k, { unknown: 'unsupported' }])); values.cpu_load = { value: .3, n: 30 } as never;
  assert.equal(driver.receive({ ...common(), iface: 'edge-perception/0.4', kind: 'body_summary', clock: 'edge-mono', t_start: 70, t_end: 100, t_reported: 100,
    collector: 'edge-intero/0.2; intero-summary/0.2', source: base.perception.interoception.source, values, unreadable_limits: [] }).outcome, 'ADMITTED');
  function hear(content: string) { return driver.receive({ ...common(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic' },
    label_ns: 'synthetic', calib: { asr: null }, t_start: 100, t_end: 100, clock: 'edge-mono', clock_unc: 0, valid_until: null,
    stage: 'final', segment: seq, content, confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null,
    speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }); }
  async function start() {
    assert.equal(hear(OLD).outcome, 'ADMITTED'); await driver.idle(); assert.equal(results[0]!.kind === 'SELECTED' && results[0]!.option, 'SPEAK');
    const said = commands.find(c => c.kind === 'say') as SayCommand; assert(said);
    assert.equal(driver.receive({ ...common(), kind: 'playback', action: said.action, nonce: said.nonce, played_units: [...said.text].length,
      total_units: [...said.text].length, complete: true, interrupted_by: null, t_start: 100, t_end: 101, clock: 'edge-mono' }).outcome, 'ADMITTED');
    assert.equal(hear(NEW).outcome, 'ADMITTED'); await driver.idle(); assert.equal(results[1]!.kind === 'SELECTED' && results[1]!.option, 'ACT');
  }
  return { root, bindings, driver, start, hear, wires, lightWires, counted, commands, results, errors,
    release: resolveSettlement, ctx: () => ctx!, receipt: () => receipt!, stats: () => ({ roleCalls, freezeCalls, cancels }),
    observations: () => readdirSync(runDirectory).filter(n => n.startsWith('cp1-observations-')).flatMap(n => readFileSync(join(runDirectory, n), 'utf8').trim().split('\n').map(s => JSON.parse(s))) };
}

test('actual CP1 driver heard/SAY/playback -> ACT LIGHT_ONLY -> approved V2 -> automatic bind -> RECALL -> next request', async t => {
  const f = setup(t, { hold: true, minimumSleepMs: 1000 }); const original = f.bindings.host; await f.start();
  // CP1 owns the real clock. Hold the original synthetic physical settlement until
  // its observed wake threshold, rather than assuming we sample a brief WAKE phase.
  await until(() => f.lightWires.length === 3 && f.bindings.sleep!.snapshot().night?.automatic?.ownerPhysicalPending === true);
  await until(() => f.bindings.sleep!.snapshot().physiology.recommendation === 'CONSIDER_WAKE');
  const resting = f.bindings.sleep!.snapshot();
  assert.equal(resting.night?.automatic?.phase, 'LIGHT');
  assert.equal(resting.night.automatic.ownerPhysicalPending, true);
  assert.equal(resting.physiology.phase, 'LIGHT');
  assert(resting.physiology.sleepElapsedMs >= 1000);
  assert.equal(resting.physiology.recommendation, 'CONSIDER_WAKE');
  assert.equal(original.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.stats().roleCalls, 0); assert.equal(f.wires.length, 2);
  f.release();
  await until(() => f.bindings.sleep!.snapshot().night === null);
  assert.equal(f.bindings.sleep!.snapshot().failed, null); assert.strictEqual(f.bindings.host, original);
  assert.equal(original.snapshot().bodyMode, 'AWAKE_IDLE'); assert.equal(f.stats().roleCalls, 0);
  assert.equal(f.lightWires.length, 3);
  const texts = JSON.parse(f.lightWires[0].messages[1].content).dialogue.turns.map((turn: any) => turn.text);
  assert.deepEqual(texts, [OLD, 'I heard you.', NEW], 'only actual reported own speech joins the original full dialogue');
  f.hear('Recall our earlier conversation.'); await f.driver.idle();
  assert.equal(f.errors.length, 0); assert.equal(f.results[2]!.kind === 'SELECTED' && f.results[2]!.option, 'RECALL');
  assert.equal(f.stats().roleCalls, 1); assert.equal(f.receipt().sourceRefs.length, 3);
  assert.deepEqual(context(f.wires[2]!).memory, [], 'PWS binding must not skip actual RECALL');
  f.hear('Now use that approved memory.'); await f.driver.idle();
  assert.equal(f.stats().roleCalls, 1); assert.equal(f.wires.length, 4); assert.equal(f.stats().freezeCalls, 1);
  const ref = f.receipt().results[0]!.ref, citation = 'ref-' + createHash('sha256').update(JSON.stringify([ref.id, ref.revision])).digest('hex');
  assert.deepEqual(context(f.wires[3]!).memory.map(({ id, text, citations }) => ({ id, text, citations })),
    [{ id: citation, text: 'Rin lives in Osaka', citations: [citation] }]);
  assert(f.counted.some(m => JSON.stringify(m) === JSON.stringify(f.wires[3]!.messages)));
  assert.equal(f.commands.filter(c => c.kind === 'say').length, 1); f.ctx().vault.store.validateRun(f.ctx().run);
  const record = f.ctx().vault.store.read(f.ctx().run, ref)!; assert.equal(record.trace!.qualification, 'MODEL_CLAIMS_NOT_VERIFIED');
  writeFileSync(join(f.root, 'actual-requests.json'), JSON.stringify({ host: f.wires, light: f.lightWires }, null, 2));
});
test('the day view resolves V2 cited turns and keeps own speech used only as dialogue context out of original quotations', async t => {
  const f = setup(t, { roles: 'absent', dayRecall: true }); await f.start();
  await until(() => f.bindings.sleep!.snapshot().night === null);
  const day = f.bindings.perceptualMemory!.dayRecall!, page = day.page({ day: 'today', limit: 8 });
  assert.deepEqual(page.entries.map(row => [row.basis, row.claims[0]!.sourceUse]), [
    ['HEARD_ASR_HYPOTHESIS', 'CITED_TURN'], ['ACTUALLY_SAID', 'DIALOGUE_CONTEXT'], ['HEARD_ASR_HYPOTHESIS', 'CITED_TURN'],
  ]);
  assert.throws(() => day.original({ record: page.entries[1]!.record }), /ORIGINAL_NOT_AUTHORIZED/);
  const row = page.entries[2]!;
  assert.equal(day.original({ record: row.record }).content, NEW);
  const selected = day.bind({ record: row.record, itemId: row.claims[0]!.itemId, role: 'adoptedConclusion' });
  assert('sourceRefs' in selected); assert.equal(selected.sourceRefs.length, 3);
  f.hear('Recall the selected trace.'); await f.driver.idle();
  assert.equal(f.results[2]!.kind === 'SELECTED' && f.results[2]!.option, 'RECALL');
  f.hear('Use the result.'); await f.driver.idle();
  const presented = context(f.wires[3]!).memory;
  assert.deepEqual(presented.map(item => item.text), ['Rin lives in Osaka']);
  assert.deepEqual(presented[0]!.evidence, { form: 'model_formed_statement', basis: 'observation',
    channels: ['heard'], polarity: 'positive', modality: 'asserted' });
  assert(f.counted.some(messages => JSON.stringify(messages) === JSON.stringify(f.wires[3]!.messages)));
  assert.equal(f.stats().roleCalls, 0);
});
for (const roles of ['absent', 'empty'] as const) test('actual CP1 Light ' + roles + ' memory policy leaves the original empty PWS/recall unchanged', async t => {
  const f = setup(t, { roles }); await f.start(); await until(() => f.bindings.sleep!.snapshot().night === null);
  f.hear('A fresh quiet opportunity.'); await f.driver.idle();
  assert.equal(f.errors.length, 0); assert.equal(f.results[2]!.kind === 'SELECTED' && f.results[2]!.option, 'SILENT');
  assert.deepEqual(context(f.wires[2]!).memory, []); assert.equal(f.stats().roleCalls, roles === 'absent' ? 0 : 1);
});
test('actual CP1 rechecks source revocation after trusted Light role selection before any next N request', async t => {
  const f = setup(t, { roles: 'revoke' }); await f.start(); await until(() => f.bindings.sleep!.snapshot().night === null);
  f.hear('Try recalling the now revoked source.'); await f.driver.idle();
  assert.deepEqual(f.errors, ['SELECTION_FAILED']); assert.equal(f.wires.length, 2); assert.equal(f.stats().roleCalls, 1);
  assert.throws(() => f.ctx().vault.store.validateRun(f.ctx().run));
});
test('actual CP1 Light owner remains held through close until original settlement; no post-cancel memory binding', async t => {
  const f = setup(t, { hold: true }); await f.start();
  await until(() => f.lightWires.length === 3 && f.bindings.sleep!.snapshot().night?.automatic?.ownerPhysicalPending === true);
  assert.equal(f.bindings.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(f.stats().roleCalls, 0);
  let closed = false; const closing = f.driver.close().then(() => { closed = true; }); await pause();
  assert.equal(closed, false); assert.equal(f.stats().cancels, 1); f.release(); await closing;
  assert.equal(f.stats().roleCalls, 0); assert.equal(f.wires.length, 2);
  assert.equal(f.observations().filter(r => r.phase === 'CLOSE').length, 1);
});

test('two source segments survive LIGHT, wake, original Store binding and the next CP1 recall', async t => {
  const f = setup(t, { segmented: true });
  await f.start();
  await until(() => f.bindings.sleep!.snapshot().night === null);
  assert.equal(f.bindings.sleep!.snapshot().failed, null);
  f.hear('Recall our earlier conversation.'); await f.driver.idle();
  f.hear('Use the approved memory.'); await f.driver.idle();
  const record = f.ctx().vault.store.read(f.ctx().run, f.receipt().results[0]!.ref)!;
  assert(record.trace?.version === 2);
  assert.deepEqual(record.trace.segmentStartTurns, [0, 2]);
  assert.deepEqual(context(f.wires[3]!).memory.map(row => row.text), ['Rin lives in Osaka']);
});
