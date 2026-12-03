import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5, EffectorUtterance } from '../src/cognitive-effector-decision.ts';
import { captureCognitiveSituatedConfig, createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveNativeSources } from '../src/cognitive-cycle-runtime.ts';
import { composeCycleContext } from '../src/cognitive-cycle-context.ts';
import { captureCognitiveReconstructionInput, COGNITIVE_RECONSTRUCTION_SOURCE_PINS } from '../src/cognitive-reconstruction-input.ts';
import { BASE_SCHEMA, QUERY_FORMAT, QUERY_SCHEMA_FINGERPRINT, canonicalJson } from '../scripts/reconstruction-projection-provider.ts';
import type { CycleContextInput } from '../src/cognitive-cycle-context.ts';
import { EDGE_IFACE, EYE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, ReadCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPerceptualCycle, readNativePerceptualSituation } from '../src/perceptual-cycle.ts';
import type { RawTextMessage, RawTextPort } from '../src/raw-text-http.ts';
import { renderSituatedContext } from '../src/situated-context.ts';
import type { SituatedInput } from '../src/situated-context.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

function textContent(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected text-only fixture content');
  return value;
}

const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const all = Object.fromEntries(DECISION_OPTIONS.map(o => [o, true])) as DecisionMask;
const wire = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}): DecisionV5 => ({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])) as DecisionV5['z'], payloads });
const both = { voice: true, text: true };
const declared = ['Synthetic declaration one.', 'Synthetic declaration two.'];

// Same bounded no-observation synthetic result as the existing native reconstruction test.
function privateReconstruction(forCycleId: string): NonNullable<CognitiveCycleConfig['reconstruction']> {
  const sha = (bytes: string | Uint8Array) => createHash('sha256').update(bytes).digest('hex');
  const modelId = 'categorical-diffusion:' + 'a'.repeat(64), profileId = 'b'.repeat(64), checkpoint = 'c'.repeat(64);
  const request = { format: 'if14-reconstruction-request/v1', query_id: 'synthetic-private-think',
    observed_values: {}, observed_mask: Object.fromEntries(BASE_SCHEMA.fields.map(field => [field.key, false])),
    cue_values: {}, evidence_refs: [], expected_model_id: modelId, expected_profile_id: profileId };
  const result = { kind: 'reconstructed', fields: BASE_SCHEMA.fields.map(field => ({ field: field.key, value: null,
    probabilities: Object.fromEntries(field.categories.map(category => [category, 1 / field.categories.length])), normalized_entropy: 1,
    status: 'unknown', basis: 'inference', reason: 'no_original_observations', predictor_supported: false, chain_variance: null })),
    source_refs: [], conditioning_projection_ref: null, model_id: modelId, schema_id: BASE_SCHEMA.schema_id,
    schema_fingerprint: QUERY_SCHEMA_FINGERPRINT, profile_id: profileId, calibration_state: 'NOT_CALIBRATED', nearest_match_count: null,
    readiness: 'NOT_USABLE', format: 'if14-conditional-reconstruction/v1', query_id: request.query_id,
    semantics: 'CONDITIONAL_INFERENCE_NOT_FACT', visible_query_key: sha(canonicalJson({ format: QUERY_FORMAT,
      query_schema_fingerprint: QUERY_SCHEMA_FINGERPRINT, observed_values: {}, observed_mask: request.observed_mask, cue_values: {} })),
    sampler: { steps: 16, chains: 8, hidden: 368, time_width: 16, cosine_offset: .008, auxiliary_ce: 1, sampler_seed: 20261106 },
    source_authorization: 'CALLER_MUST_REVALIDATE_CURRENT_SOURCES', uncertainty_semantics: 'FINITE_CHAIN_DISAGREEMENT_NOT_CALIBRATED_ERROR_BOUND' };
  const requestBytes = Buffer.from(JSON.stringify(request)), resultBytes = Buffer.from(JSON.stringify(result));
  const processReceiptBytes = Buffer.from(JSON.stringify({ worker_pid: 401, parent_pid: 402, optimizer_calls: 0, checkpoint_sha256: checkpoint,
    output_sha256: sha(resultBytes), request_sha256: sha(requestBytes), source_pins: COGNITIVE_RECONSTRUCTION_SOURCE_PINS,
    state: 'INFERENCE_COMPLETE_NOT_SOURCE_AUTHENTICATION', model_id: modelId, profile_id: profileId, elapsed_seconds: .125, peak_rss_bytes: 1024 }));
  return captureCognitiveReconstructionInput({ requestBytes, resultBytes, processReceiptBytes, sourceBindings: [], forCycleId,
    expectedPins: { requestSha256: sha(requestBytes), resultSha256: sha(resultBytes), processReceiptSha256: sha(processReceiptBytes),
      checkpointSha256: checkpoint, modelId, profileId, workerPid: 401, parentPid: 402 } });
}

function setup(t: TestContext, options: { channels?: typeof both; session?: boolean; privateNote?: boolean; eyes?: boolean;
  configure?: (config: CognitiveCycleConfig, chooseId: (decision: DecisionV5, expected: DecisionOption, mask?: DecisionMask) => string) => CognitiveCycleConfig } = {}) {
  const root = mkdtempSync(join(tmpdir(), 'situated-host-'));
  assert(!root.toLowerCase().includes('onedrive')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000), edgeTime = createManualLiveChoiceClock(1000);
  const sent: EffectorCommand[] = [], requests: Parameters<RawTextPort['generate']>[0][] = [];
  mkdirSync(join(root, 'journal'));
  const perception = createPerceptualCycle({ instanceDirectory: join(root, 'journal'), journalId: 'situated-journal',
    body: { body_id: 'situated-body', label: 'synthetic body' }, clock: edgeTime.read, monotonic: edgeTime.read,
    ...(options.eyes ? { eyes: { clock: 'synthetic-clock', motion_threshold: { value: .1, source: 'synthetic' } } } : {}),
    send: command => { sent.push(command); return 'handed_over'; } });
  let seq = 0;
  const ref = (eye = false) => ({ iface: eye ? EYE_IFACE : EDGE_IFACE, body_id: 'situated-body', session: 'synthetic-session', seq: ++seq });
  if (options.session !== false) {
    const probe = perception.probe();
    assert.equal(perception.receive({ ...ref(), kind: 'link_echo', nonce: probe.nonce, clocks: { 'synthetic-clock': 100 } }).outcome, 'ADMITTED');
  }
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'situated-authority', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'situated-vault', identity: 'situated-instance',
    storageDomain: 'synthetic-payload', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const admission = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const script = scriptedRaw();
  const worker = createAnchoredLiveChoiceWorker({ vault, memory: admission,
    raw: { generate(request) { requests.push(request); return script.raw.generate(request); } },
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://situated.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  let calls = 0;
  const idFor = (decision: DecisionV5, expected: DecisionOption, mask: DecisionMask = all) => {
    for (let i = 0; i < 4096; i++) {
      const id = 'situated-' + calls + '-' + i;
      const seed = createHash('sha256').update(JSON.stringify([11, run, id])).digest().readUInt32BE(0);
      if (selectDecision({ decision: projectDecisionV5(decision), mask, modulation, initiative: false, seed,
        parameters: MODEL_ONLY_DECISION_POLICY }).selected?.option === expected) { calls++; return id; }
    }
    throw new Error('NO_SYNTHETIC_SEED');
  };
  const initial: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536,
    tokenizerId: 'synthetic-counter', countMessages: messages => messages.length },
    self: () => self.context({ kind: 'identity' }), perception: perception.port,
    situated: { version: 'situated-v1', channels: options.channels ?? both, declared },
    diagnostics: { maxBytes: 131072 }, decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11,
      read: () => ({ modulation, initiative: false }) } };
  const config = options.configure?.(initial, idFor) ?? initial;
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'situated-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true,
      disclosure: options.privateNote ? 'NONE' : 'BOUND_ROUTE' }, timeoutMs: 5000, clock: mono.read, cognitiveCycle: config });
  t.after(() => { host.close(); perception.close(); service.owner.close(); admission.close(); vault.close(); authority.close(); });
  const selection = host.select(emptySlots());
  const act = async (decision: DecisionV5, expected: DecisionOption, mask: DecisionMask = all) => {
    script.answer(JSON.stringify(decision));
    const result = await host.considerCognitive({ requestId: idFor(decision, expected, mask), selection });
    assert.equal(result.kind, 'SELECTED'); assert.equal(result.kind === 'SELECTED' && result.option, expected);
    await until(() => !host.snapshot().actualPending); return result;
  };
  const input = (availability: SituatedInput['availability'], note: SituatedInput['note'] = 'none'): SituatedInput => ({
    availability, note, memory: 'not_connected', declared, self: [], body: { label: 'synthetic body',
      hearing: options.session === false ? 'not_connected' : 'unknown',
      voice: (options.channels ?? both).voice ? options.session === false ? 'not_connected' : 'unknown' : 'off',
      sight: options.eyes ? 'unknown' : 'not_connected',
      textIn: (options.channels ?? both).text ? options.session === false ? 'not_connected' : 'unknown' : 'off',
      textOut: (options.channels ?? both).text ? options.session === false ? 'not_connected' : 'unknown' : 'off' } });
  const checkPrompt = (value: SituatedInput) => {
    const messages = requests.at(-1)!.messages, text = renderSituatedContext(value);
    assert.equal(messages.length, 5);
    assert.equal(messages[3]!.content, text.legend + '\n\n' + text.body + '\n\n' + text.now);
    const context = JSON.parse(textContent(messages[4]!.content));
    assert.deepEqual(context.identity, { english: text.self, citations: [] });
    assert(!messages[3]!.content.includes('no public response is authorized'));
    assert(!context.identity.english.includes('no-supported-evidence'));
    return context;
  };
  return { host, config, perception, ref, sent, requests, script, run, act, input, checkPrompt, selection, idFor, edgeTime,
    sources: { run, asOf: 100000, refs: [], dependencyRefs: [], memories: [], current: () => true, timeCurrent: () => true,
      complete: () => { throw new Error('UNUSED_COMPLETE'); } } as CognitiveNativeSources };
}

test('W2 ordinary V5 uses the sole renderer, declarations and original SAY content', async t => {
  const f = setup(t), utterance = { mode: 'SAY' as const, say: 'Synthetic answer.', lang: 'en' };
  await f.act(wire('SPEAK', { SPEAK: utterance }), 'SPEAK');
  f.checkPrompt(f.input({ say: true, write: true, recall: false, readableItems: 0 }));
  assert.equal(f.sent.length, 1); assert.equal(f.sent[0]!.kind, 'say');
  assert.equal('text' in f.sent[0]! && f.sent[0]!.text, utterance.say);
});

for (const option of ['SPEAK', 'ASK'] as const) for (const mode of ['SAY', 'WRITE', 'BOTH'] as const)
  test('W2 voice-only ' + option + ' ' + mode + ' uses the same prompt and mode mask', async t => {
    const f = setup(t, { channels: { voice: true, text: false } });
    const utterance: EffectorUtterance = mode === 'SAY' ? { mode, say: 'Synthetic spoken.' }
      : mode === 'WRITE' ? { mode, write: 'Synthetic written.' } : { mode, say: 'Synthetic spoken.', write: 'Synthetic written.' };
    const decision = wire(option, { [option]: option === 'ASK' ? { ...utterance, purpose: 'clarify_input' } : utterance });
    const mask = { ...all, [option]: mode === 'SAY' };
    const result = await f.act(decision, mode === 'SAY' ? option : 'SILENT', mask);
    f.checkPrompt(f.input({ say: true, write: false, recall: false, readableItems: 0 }));
    assert.equal(f.sent.length, Number(mode === 'SAY'));
    assert.equal(result.observation?.diagnostic?.decision?.mask[option], mode === 'SAY');
  });

test('W2 text-only WRITE executes without a spoken command', async t => {
  const f = setup(t, { channels: { voice: false, text: true } });
  await f.act(wire('SPEAK', { SPEAK: { mode: 'WRITE', write: 'Written only.' } }), 'SPEAK');
  f.checkPrompt(f.input({ say: false, write: true, recall: false, readableItems: 0 }));
  assert.deepEqual(f.sent.map(row => row.kind), ['write']);
});

for (const privateNote of [false, true]) test('W2 ' + (privateNote ? 'private' : 'usable') + ' note retains original source restrictions', async t => {
  const f = setup(t, { privateNote });
  await f.act(wire('THINK', { THINK: { note: 'Synthetic private reasoning.' } }), 'THINK');
  const reply = wire('SPEAK', { SPEAK: { mode: 'SAY', say: 'A newly composed response.' } });
  await f.act(reply, privateNote ? 'SILENT' : 'SPEAK', { ...all, SPEAK: !privateNote });
  const context = f.checkPrompt(f.input({ say: !privateNote, write: !privateNote, recall: false, readableItems: 0 }, privateNote ? 'private' : 'usable'));
  assert.equal(context.think.text, 'Synthetic private reasoning.');
  assert.equal(f.sent.length, Number(!privateNote));
});

test('W2 no current session states no output and never sends', async t => {
  const f = setup(t, { session: false });
  await f.act(wire('SPEAK', { SPEAK: { mode: 'SAY', say: 'Not routed.' } }), 'SILENT', { ...all, SPEAK: false });
  f.checkPrompt(f.input({ say: false, write: false, recall: false, readableItems: 0 }));
  assert.equal(f.sent.length, 0);
});

test('W2 a retained unread cue without a current session is not offered as executable READ', async t => {
  const f = setup(t, { session: false });
  assert.equal(f.perception.receive({ ...f.ref(), kind: 'text_arrival', device: 'chat', item: 'message-1', sender_label: 'Synthetic',
    t_arrival: 100, clock: 'synthetic-clock', size: 'short' }).outcome, 'ADMITTED');
  assert.equal(f.perception.port.capture().readableItems.length, 1);
  await f.act(wire('ACT', { ACT: { action: 'READ', item: '1' } }), 'SILENT', { ...all, ACT: false });
  f.checkPrompt(f.input({ say: false, write: false, recall: false, readableItems: 0 }));
  assert.equal(f.sent.length, 0);
});

test('W2 private reconstruction and a later THINK derivative never extend note expression', async t => {
  const think = wire('THINK', { THINK: { note: 'Synthetic derived private note.' } });
  let requestId = '';
  const f = setup(t, { configure: (config, chooseId) => {
    requestId = chooseId(think, 'THINK');
    return { ...config, reconstruction: privateReconstruction(requestId) };
  } });
  f.script.answer(JSON.stringify(think));
  const first = await f.host.considerCognitive({ requestId, selection: f.selection });
  assert.equal(first.kind === 'SELECTED' && first.option, 'THINK');
  f.checkPrompt(f.input({ say: false, write: false, recall: false, readableItems: 0 }));
  await until(() => !f.host.snapshot().actualPending);
  await f.act(think, 'THINK');
  f.checkPrompt(f.input({ say: false, write: false, recall: false, readableItems: 0 }, 'private'));
  await f.act(wire('SPEAK', { SPEAK: { mode: 'SAY', say: 'Never sent.' } }), 'SILENT', { ...all, SPEAK: false });
  f.checkPrompt(f.input({ say: false, write: false, recall: false, readableItems: 0 }, 'private'));
  assert.equal(f.sent.length, 0);
});

test('W2 actual unread item is offered and original READ plus child executes', async t => {
  const f = setup(t);
  assert.equal(f.perception.receive({ ...f.ref(), kind: 'text_arrival', device: 'chat', item: 'message-1', sender_label: 'Synthetic',
    t_arrival: 100, clock: 'synthetic-clock', size: 'short' }).outcome, 'ADMITTED');
  const decision = wire('ACT', { ACT: { action: 'READ', item: '1' } });
  f.script.answer(JSON.stringify(decision)); f.script.answer(JSON.stringify(wire('SILENT')));
  const pending = f.host.considerCognitive({ requestId: f.idFor(decision, 'ACT'), selection: f.selection });
  await until(() => f.sent.length > 0);
  f.checkPrompt(f.input({ say: true, write: true, recall: false, readableItems: 1 }));
  const read = f.sent[0] as ReadCommand;
  assert.equal(read.kind, 'read');
  f.edgeTime.advanceTo(1001);
  assert.equal(f.perception.receive({ ...f.ref(), kind: 'read_result', action: read.action, nonce: read.nonce,
    device: read.device, item: read.item, sender_label: 'Synthetic', text: 'seven', from: read.from, upto: read.from + 5,
    total: read.from + 5, complete: true, read_s: 1, interrupted_by: null, t_start: 100, t_end: 101, clock: 'synthetic-clock' }).outcome, 'ADMITTED');
  const result = await pending;
  assert.equal(result.kind === 'SELECTED' && result.option, 'ACT');
  assert.equal(result.readContinuation?.status, 'COMPLETED');
  assert.match(textContent(f.requests[1]!.messages[1]!.content), /seven/);
});

test('W2 body facts remain attached to the original capture', t => {
  const f = setup(t, { eyes: true }), first = f.perception.port.capture();
  assert.equal(readNativePerceptualSituation(f.config.perception!, first)?.eyes?.state, 'unknown');
  assert.equal(f.perception.receive({ ...f.ref(true), kind: 'sensory_status', sense: 'camera', state: 'open', frame_ready: true,
    action: null, nonce: null, t: 100, clock: 'synthetic-clock', why: null }).outcome, 'ADMITTED');
  const second = f.perception.port.capture();
  assert.equal(readNativePerceptualSituation(f.config.perception!, first)?.eyes?.state, 'unknown');
  assert.deepEqual(readNativePerceptualSituation(f.config.perception!, second)?.eyes, { state: 'open', frameReady: true });
});

test('W2 repeated synthetic sessions produce identical requests', async t => {
  const a = setup(t), b = setup(t);
  await a.act(wire('SILENT'), 'SILENT'); await b.act(wire('SILENT'), 'SILENT');
  assert.deepEqual(a.requests[0]!.messages, b.requests[0]!.messages);
});

test('W2 shared early validator rejects version or multiline declarations without invoking any port', () => {
  for (const input of [{ version: 'future', channels: both, declared: [] },
    { version: 'situated-v1', channels: both, declared: ['line one\nline two'] }])
    assert.throws(() => captureCognitiveSituatedConfig(input), { code: 'SITUATED_CONTEXT' });
  const source = { version: 'situated-v1', channels: { ...both }, declared: ['Synthetic.'] };
  const captured = captureCognitiveSituatedConfig(source); source.channels.voice = false; source.declared[0] = 'Changed';
  assert.deepEqual(captured, { version: 'situated-v1', channels: both, declared: ['Synthetic.'] });
  assert(Object.isFrozen(captured.channels)); assert(Object.isFrozen(captured.declared));
});

test('W2 provided describes final memory selection, never a budget-omitted hit', () => {
  const situated: SituatedInput = { body: { label: 'synthetic', hearing: 'unknown', voice: 'unknown', sight: 'not_connected', textIn: 'off', textOut: 'off' },
    availability: { say: true, write: false, recall: true, readableItems: 0 }, note: 'none', memory: 'provided', declared: [], self: [] };
  const input: CycleContextInput = { identity: { english: 'Synthetic original self', citations: [] }, currentInput: null, history: [], think: null,
    openItems: [], body: null, situated, memory: [{ id: 'memory-1', text: 'Synthetic recalled fact', citations: [], rank: { available: true, score: 1 } }] };
  const settings = { strategy: 'structured' as const, maxInputTokens: 10, maxMessageBytes: 65536, tokenizerId: 'synthetic',
    protocolMessages: [{ role: 'system' as const, content: 'Synthetic grammar' }], countMessages: (messages: readonly RawTextMessage[]) =>
      messages.some(m => textContent(m.content).includes('Synthetic recalled fact')) ? 11 : 1 };
  const omitted = composeCycleContext(input, settings), included = composeCycleContext(input, { ...settings, maxInputTokens: 20 });
  assert.equal(omitted.status, 'available'); assert.equal(included.status, 'available');
  if (omitted.status !== 'available' || included.status !== 'available') return;
  assert.deepEqual(omitted.selectedIds.memory, []); assert.deepEqual(included.selectedIds.memory, ['memory-1']);
  assert(!textContent(omitted.messages[1]!.content).includes('What you remembered is listed'));
  assert(textContent(included.messages[1]!.content).includes('What you remembered is listed'));
});

test('W2 lookup UNKNOWN is retained even with memoryFeeling disabled', t => {
  const f = setup(t), calibration = { status: 'NO_QUALIFIED_POLICY' as const, minimumTopScore: null, minimumGap: null, counts: null };
  const runtime = createCognitiveCycleRuntime({ ...f.config, recall: { scope: 'native-4', modelId: 'synthetic', limit: 1,
    policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
      centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } },
    encode: () => { throw new Error('MUST_NOT_RUN_ENCODER'); } } });
  const input = { requestId: 'lookup-context', sources: f.sources, protocolMessages: [{ role: 'system' as const, content: 'Synthetic grammar' }],
    currentInput: null, think: null, body: null, readMail: false, callsRemaining: 1, perception: f.perception.port.capture(),
    situatedAuthority: { allowInput: true, allowOutput: true, hasPreviousNote: false } };
  assert.match(textContent(runtime.prepare(input).messages[3]!.content), /You have not tried to remember/);
  runtime.beginRecall('lookup-once', 'Synthetic query');
  const prepared = runtime.prepare(input);
  assert.match(textContent(prepared.messages[3]!.content), /Your memory cannot be reached/);
  assert(!textContent(prepared.messages[3]!.content).includes('You have not tried'));
  let current = true;
  runtime.rememberRecall('lookup-once', 'Synthetic query', { status: 'rejected', reason: 'empty-index', calibrated: false,
    hits: [], ranked: [], topScore: null, scoreGap: null }, { ...f.sources, current: () => current });
  assert.match(textContent(runtime.prepare(input).messages[3]!.content), /You tried to remember and nothing came up/);
  current = false;
  assert.match(textContent(runtime.prepare(input).messages[3]!.content), /Your memory cannot be reached/);
});

test('W2 sourced present and chosen statements retain their meaning and invalid lines are omissions', t => {
  const f = setup(t), ref = { id: 'synthetic-source', revision: 1 };
  const original = f.config.self();
  const base = { category: 'identity' as const, status: 'present' as const, value: 'synthetic', period: 'current' as const,
    support: 'sourced-declaration' as const, sourceRefs: [ref], recordedAt: 1, validFrom: null, validTo: null, timeDomain: 'wall' as const };
  const runtime = createCognitiveCycleRuntime({ ...f.config, self: () => ({ ...original, sourceRefs: [ref], selectedFacts: [
    { ...base, id: 'name', target: 'name', status: 'chosen', statementEn: 'The recorded name choice is "Synthetic name".' },
    { ...base, id: 'fact', target: 'description', statementEn: 'Synthetic declared description.' },
    { ...base, id: 'core', target: 'core-id', statementEn: 'Technical internal identifier.' },
    { ...base, id: 'unsupported', target: 'unsupported', sourceRefs: [], statementEn: 'This lacks a source.' },
    { ...base, id: 'bad-line', target: 'bad-line', statementEn: 'Two\nlines.' },
    { ...base, id: 'unknown', target: 'unknown', status: 'unknown', statementEn: 'Unknown target.' },
  ] }) });
  const prepared = runtime.prepare({ requestId: 'self-read', sources: { ...f.sources, refs: [ref], dependencyRefs: [ref] },
    protocolMessages: [{ role: 'system', content: 'Synthetic grammar' }], currentInput: null, think: null, body: null,
    readMail: false, callsRemaining: 1, perception: f.perception.port.capture(),
    situatedAuthority: { allowInput: true, allowOutput: true, hasPreviousNote: false } });
  const identity = JSON.parse(textContent(prepared.messages[4]!.content)).identity;
  assert.match(identity.english, /The recorded name choice is "Synthetic name"/);
  assert.match(identity.english, /Synthetic declared description/);
  assert(!identity.english.includes('Technical internal')); assert(!identity.english.includes('Unknown target'));
  assert.equal(identity.citations.length, 1);
  assert.deepEqual(prepared.context.omissions, [
    { section: 'self', id: 'unsupported', reason: 'UNSUPPORTED' }, { section: 'self', id: 'bad-line', reason: 'INVALID_TEXT' }]);
  assert(Object.isFrozen(prepared.situated!.availability));
});
