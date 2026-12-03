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
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import type { BodyControl, CoreBodyControlAdvance, CoreBodyPort } from '../src/core-body-control.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import type { NormalSleepResult } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MEMORY_HYBRID_FEATURE_SCHEMA } from '../src/memory-hybrid-retrieval.ts';
import type { MemoryHybridPolicy } from '../src/memory-hybrid-retrieval.ts';
import { createPerceptualCycle, captureNativePerceptualLink, readNativePerceptualSpeech } from '../src/perceptual-cycle.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { publish } from './retrieval-fixtures.ts';
import { emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

// Real native owners, journal, Host, working state and load kernel. Only the sensor,
// edge transport and RawText outputs are synthetic. Root binds the portable tmpdir
// to its external indexed test root; no author-side model/device execution.
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const all = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
const value = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}): DecisionV5 => ({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])) as DecisionV5['z'], payloads });
function advanced(result: CoreBodyControlAdvance) {
  if (result.status !== 'advanced') assert.fail(JSON.stringify(result));
  return result;
}
const drive = (result: Extract<CoreBodyControlAdvance, { status: 'advanced' }>) => [
  { channel: 'reserve', value: result.state.reserve },
  { channel: 'fast:load', value: result.state.channels[0]!.fast },
  { channel: 'slow:load', value: result.state.channels[0]!.slow },
];

function fixture(t: TestContext, options: { maxAgeMs?: number; timeoutMs?: number; bodyControl?: boolean; linkBodyId?: string } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'core-body-host-'));
  assert(!directory.toLowerCase().includes('onedrive')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const hostTime = createManualLiveChoiceClock(1000), wall = createManualLiveChoiceClock(100_000);
  const bodyTime = createManualLiveChoiceClock(100), edgeTime = createManualLiveChoiceClock(1000);
  const channel: BodyChannel = { id: 'load', unit: 'percent', calibrationVersion: 'synthetic-v1', low: 0, high: 100,
    fastTauMs: 100, slowTauMs: 1000, maxAgeMs: options.maxAgeMs ?? 5000 };
  const body = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-body-clock', channels: [channel], clock: bodyTime.read });
  const identity = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' }, publisher = body.bindSource(identity);
  let sequence = 0;
  function sample(reading: number | BodyMissingReason, observedAtMs = bodyTime.read()) {
    publisher.ingest({ ...identity, sequence: ++sequence, observedAtMs, readings: [typeof reading === 'number'
      ? { channelId: channel.id, kind: 'value', value: reading } : { channelId: channel.id, kind: 'unknown', reason: reading }] });
  }
  sample(100);
  const initial = body.snapshot(), source = initial.source!;
  const expected = { ownerEpoch: initial.ownerEpoch, deviceId: initial.deviceId, clockDomain: initial.clockDomain,
    sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: source.epoch };
  const commands: EffectorCommand[] = [], attempts: BodyControl[] = [], controls: BodyControl[] = [];
  let commandUnknown = false, controlResult: ReturnType<CoreBodyPort['send']> = 'handed_over', controlHook: (() => void) | null = null;
  const bodyId = 'synthetic-edge-body', clock = 'synthetic-edge-clock';
  let session = 'synthetic-edge-session', edgeSequence = 0;
  mkdirSync(join(directory, 'perception'), { mode: 0o700 });
  const edge = createPerceptualCycle({ instanceDirectory: join(directory, 'perception'), journalId: 'synthetic-body-journal',
    body: { body_id: bodyId, label: 'synthetic body' }, clock: edgeTime.read, monotonic: edgeTime.read,
    send(command) { commands.push(command); if (commandUnknown) throw new Error('SYNTHETIC_UNKNOWN'); return 'handed_over'; } });
  const ref = () => ({ iface: EDGE_IFACE, body_id: bodyId, session, seq: ++edgeSequence });
  function link(next = session) {
    session = next;
    assert.equal(edge.receive({ ...ref(), kind: 'link_echo', nonce: edge.probe().nonce, clocks: { [clock]: 100 } }).outcome, 'ADMITTED');
  }
  link();
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic-body-authority', custodyDomain: 'synthetic-body-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'synthetic-body-vault', identity: 'synthetic-body-instance',
    storageDomain: 'synthetic-body-payload', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: hostTime.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const event = store.acceptEvent(store.scope(scope.id), { source: 'synthetic', eventKey: 'body-host-one',
    evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'Synthetic triangle memory', occurredAt: null } });
  const fact = publish(store, store.scope(scope.id), [event], { kind: 'claim', basis: 'self_report', statement: 'Synthetic triangle memory', validFrom: null, validTo: null });
  const refs = [{ id: fact.id, revision: fact.revision }];
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: hostTime.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const script = scriptedRaw(), worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: hostTime.read });
  const service = createChatHttpService({ publicOrigin: 'https://body.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: hostTime.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-body-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  // Deliberately unqualified retrieval: verifies native recall execution, never learned quality.
  const unqualified = { status: 'NO_QUALIFIED_POLICY' as const, minimumTopScore: null, minimumGap: null, counts: null };
  const policy: MemoryHybridPolicy = { version: 1, featureSchema: MEMORY_HYBRID_FEATURE_SCHEMA,
    coefficients: Array(10).fill(0), centers: Array(9).fill(0), scales: Array(9).fill(1),
    calibration: { lexical: unqualified, dense: unqualified, hybrid: unqualified } };
  let encodes = 0;
  const config: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
    tokenizerId: 'synthetic-counter', countMessages: messages => messages.length }, self: () => self.context({ kind: 'identity' }),
    perception: edge.port, decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ modulation, initiative: false }) },
    recall: { scope: 'native-4', modelId: 'synthetic-unit-vector', limit: 1, policy, encode(request) {
      assert.equal(request.validateBeforeSend(), true); encodes++;
      const embedding = Array.from({ length: 384 }, (_, i) => i === 0 ? 1 : 0);
      return Promise.resolve({ query: embedding, candidates: request.candidates.map(candidate => ({ ref: candidate.ref, embedding })) });
    } },
    ...(options.bodyControl === false ? {} : { bodyControl: {
      linkBody: { bodyId: options.linkBodyId ?? bodyId, deviceId: expected.deviceId }, inputs: [{ channel, direction: 'increasing' as const }],
      profile: { refillPerSecond: .2, channels: [{ id: channel.id, workCostPerSecond: .8,
        fast: { formationPerSecond: .6, recoveryPerSecond: .4, recoveryCost: 0 }, slow: { formationPerSecond: .06, recoveryPerSecond: .04, recoveryCost: 0 } }] },
      initialState: { atSeconds: .1, reserve: .9, channels: [{ id: channel.id, fast: 0, slow: 0 }] },
      numerics: { absoluteTolerance: 1e-7, maxStepSeconds: 1 }, send(packet: BodyControl, validate: () => boolean) {
        attempts.push(packet); const hook = controlHook; controlHook = null; hook?.();
        if (!validate()) return 'not_sent' as const;
        controls.push(packet); return controlResult;
      },
    } }),
  };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'synthetic-body-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: options.timeoutMs ?? 5000, clock: hostTime.read, cognitiveCycle: config,
    bodyChoice: { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner: body, expected, channel, clock: bodyTime.read } });
  const select = () => host.select({ ...emptySlots(), goal: refs[0]! });
  const idFor = (wire: DecisionV5, prefix: string, mask = all) => {
    const option = DECISION_OPTIONS.find(o => wire.z[o] === 4)!;
    for (let n = 0; n < 4096; n++) {
      const id = prefix + n, seed = createHash('sha256').update(JSON.stringify([11, run, id])).digest().readUInt32BE(0);
      if (selectDecision({ decision: projectDecisionV5(wire), mask, modulation, initiative: false, seed, parameters: MODEL_ONLY_DECISION_POLICY }).selected?.option === option) return id;
    }
    throw new Error('SYNTHETIC_SEED_NOT_FOUND');
  };
  const runCycle = async (wire: DecisionV5, prefix: string, selection = select(), mask = all) => {
    script.answer(JSON.stringify(wire));
    const result = await host.considerCognitive({ requestId: idFor(wire, prefix, mask), selection });
    await until(() => !host.snapshot().actualPending); return result;
  };
  const hear = (content: string) => edge.receive({ ...ref(), kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic-asr' },
    label_ns: 'synthetic-labels', calib: { asr: 'synthetic-calibration' }, t_start: 99, t_end: 100, clock, clock_unc: 0,
    valid_until: null, stage: 'final', segment: 1, content, confidence: .7, alternatives: [], lang: 'en', affect_other: null,
    events: [], track_id: 'synthetic-track', speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text',
    self_output: false, raw_ref: null, turn: { endProbability: .8, backchannel: false, event: 'ended' } });
  const played = (command: SayCommand) => { edgeTime.advanceTo(1001); return edge.receive({ ...ref(), kind: 'playback', action: command.action, nonce: command.nonce,
    played_units: [...command.text].length, total_units: [...command.text].length, complete: true, interrupted_by: null, t_start: 100, t_end: 101, clock }); };
  const arrive = () => edge.receive({ ...ref(), kind: 'text_arrival', device: 'chat', item: 'synthetic-unread',
    sender_label: 'Reader', t_arrival: 100, clock, size: 'short' });
  t.after(() => { host.close(); edge.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  return { host, body, bodyTime, hostTime, edge, edgeTime, expected, sample, link, hear, played, arrive, select, idFor, runCycle,
    script, vault, commands, attempts, controls, get encodes() { return encodes; },
    initialize: () => advanced(host.advanceBodyControl({ fromMs: 100, toMs: 100 })),
    at(t: number) { bodyTime.advanceTo(t); body.advance(); },
    nextControl(result: ReturnType<CoreBodyPort['send']>, hook: (() => void) | null = null) { controlResult = result; controlHook = hook; },
    unknownSpeech() { commandUnknown = true; },
  };
}

test('native Host carries calculated load into the same control and follows original SAY settlement', async t => {
  const f = fixture(t); f.initialize(); f.at(1100);
  const loaded = advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 1100 }));
  assert(Math.abs(loaded.state.reserve - (.2 + .7 * Math.exp(-1))) < 5e-4);
  assert(loaded.state.channels[0]!.fast > 4 * loaded.state.channels[0]!.slow);
  const wire = value('SPEAK', { SPEAK: { mode: 'SAY', say: 'Synthetic speech' } });
  const result = await f.runCycle(wire, 'speech-');
  assert.equal(result.kind === 'SELECTED' && result.option, 'SPEAK');
  assert.equal(result.bodyControl?.status, 'handed_over');
  const packet = f.controls[0]!;
  assert.equal(packet.requestId, f.idFor(wire, 'speech-')); assert.equal(packet.mode, 'AWAKE_TALKING');
  assert.deepEqual(packet.values, { drive: drive(loaded), gain: null, gate: null, teaching: null });
  const link = captureNativePerceptualLink(f.edge.port)!;
  assert.equal(packet.linkSession, link.session); assert.equal(packet.generation, link.generation);
  assert.deepEqual(packet.binding, f.expected); assert.equal(f.host.snapshot().bodyMode, 'AWAKE_TALKING');
  const speech = f.commands.find((command): command is SayCommand => command.kind === 'say')!;
  assert.equal(f.played(speech).outcome, 'ADMITTED');
  assert.equal(readNativePerceptualSpeech(f.edge.port), 'idle'); assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
  f.unknownSpeech();
  await f.runCycle(wire, 'uncertain-speech-');
  assert.equal(readNativePerceptualSpeech(f.edge.port), 'unknown'); assert.equal(f.host.snapshot().bodyMode, 'AWAKE_TALKING');
});

test('explicit sleep and wake each hand over one UUID and preserve the engineering reserve', async t => {
  const f = fixture(t); f.initialize(); f.at(1100);
  const loaded = advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 1100 })), oldSelection = f.select();
  const sleep = f.host.enterNormalSleep();
  assert.equal(sleep.kind, 'SLEEPING'); assert.equal(sleep.bodyControl.status, 'handed_over');
  assert.equal(f.controls[0]!.mode, 'NORMAL_SLEEP'); assert.deepEqual(f.controls[0]!.values.drive, drive(loaded));
  assert.match(f.controls[0]!.requestId, /^[0-9a-f]{8}-[0-9a-f-]{27}$/);
  assert.equal(f.host.enterNormalSleep().bodyControl.reason, 'unchanged'); assert.equal(f.attempts.length, 1);
  assert.throws(() => f.select(), /SELECTION_REFUSED/);
  assert.deepEqual(await f.host.considerCognitive({ requestId: 'asleep', selection: oldSelection }), { kind: 'NOT_STARTED', code: 'UNAVAILABLE' });
  f.at(1200);
  const stillLoaded = advanced(f.host.advanceBodyControl({ fromMs: 1100, toMs: 1200 }));
  assert(stillLoaded.state.reserve < loaded.state.reserve, 'sleep alone cannot invent resting input');
  f.sample(0);
  advanced(f.host.advanceBodyControl({ fromMs: 1200, toMs: 1200 }));
  f.at(2200);
  const rested = advanced(f.host.advanceBodyControl({ fromMs: 1200, toMs: 2200 }));
  assert(rested.state.reserve > stillLoaded.state.reserve); assert(rested.state.reserve < .9);
  const wake = f.host.wakeFromSleep();
  assert.equal(wake.kind, 'AWAKE'); assert.equal(wake.kind === 'AWAKE' && wake.body.raw, 0);
  assert.equal(wake.kind === 'AWAKE' && wake.body.sequence, 2);
  assert.equal(wake.bodyControl.status, 'handed_over'); assert.equal(f.controls[1]!.mode, 'AWAKE_IDLE');
  assert.deepEqual(f.controls[1]!.values.drive, drive(rested)); assert.equal(f.controls[1]!.sequence, 2);
  assert.notEqual(f.controls[0]!.requestId, f.controls[1]!.requestId);
  assert.equal(f.host.wakeFromSleep().bodyControl.reason, 'already-awake'); assert.equal(f.attempts.length, 2);
  assert.equal(f.script.calls.length, 0); assert.equal(f.vault.reserved, 0);
  assert.notEqual((await f.host.considerCognitive({ requestId: 'old-selection', selection: oldSelection })).kind, 'SELECTED');
  assert.equal(f.script.calls.length, 0);
  const result = await f.runCycle(value('REST'), 'fresh-awake-');
  assert.equal(result.kind === 'SELECTED' && result.option, 'REST'); assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
});

test('awake idle can REST, perceive new input, RECALL and THINK; sleep retires the private note and selection', async t => {
  const f = fixture(t); f.initialize();
  assert.equal((await f.runCycle(value('REST'), 'rest-')).kind, 'SELECTED');
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
  assert.equal(f.hear('violet triangle new input').outcome, 'ADMITTED');
  const recall = await f.runCycle(value('RECALL', { RECALL: { query: 'triangle' } }), 'recall-');
  assert.equal(recall.kind === 'SELECTED' && recall.option, 'RECALL'); assert.equal(f.encodes, 1);
  assert.match(f.script.calls.at(-1)!.messages, /violet triangle new input/);
  const selection = f.select();
  const think = await f.runCycle(value('THINK', { THINK: { note: 'private note to discard on sleep' } }), 'think-', selection);
  assert.equal(think.kind === 'SELECTED' && think.option, 'THINK'); assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
  assert.equal(f.host.enterNormalSleep().kind, 'SLEEPING'); assert.equal(f.host.wakeFromSleep().kind, 'AWAKE');
  const calls = f.script.calls.length;
  assert.notEqual((await f.host.considerCognitive({ requestId: 'old-private-source', selection })).kind, 'SELECTED');
  assert.equal(f.script.calls.length, calls);
  assert.equal((await f.runCycle(value('SILENT'), 'after-sleep-')).kind, 'SELECTED');
  assert(!f.script.calls.at(-1)!.messages.includes('private note to discard on sleep'));
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
});

test('sleep cancels logical work but keeps physical Raw occupancy and original once state', async t => {
  const f = fixture(t); f.initialize(); const selection = f.select(), wire = value('REST'), requestId = f.idFor(wire, 'held-');
  const hold = f.script.hold(JSON.stringify(wire));
  const pending = f.host.considerCognitive({ requestId, selection });
  await until(() => f.script.gates[0] === true);
  try {
    f.host.enterNormalSleep();
    const result = await pending;
    assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.host.snapshot().actualPending, true);
    assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown'); assert.equal(f.vault.reserved, 1);
    assert.equal(f.host.wakeFromSleep().kind, 'AWAKE');
    assert.deepEqual(await f.host.considerCognitive({ requestId: 'while-held', selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.throws(() => f.select(), /BUSY/); assert.equal(f.script.calls.length, 1);
  } finally { hold.release(); await until(() => !f.host.snapshot().actualPending); }
  assert.deepEqual(await f.host.considerCognitive({ requestId, selection: f.select() }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(f.vault.reserved, 1);
});

test('UNKNOWN transition is consumed once; a refused transition also consumes its control sequence', t => {
  const f = fixture(t); f.initialize(); f.nextControl('unknown');
  assert.equal(f.host.enterNormalSleep().bodyControl.status, 'unknown');
  assert.equal(f.host.enterNormalSleep().bodyControl.status, 'not_sent'); assert.equal(f.attempts.length, 1);
  f.nextControl('not_sent');
  assert.equal(f.host.wakeFromSleep().bodyControl.status, 'not_sent'); assert.equal(f.attempts[1]!.sequence, 2);
  assert.equal(f.host.wakeFromSleep().bodyControl.reason, 'already-awake'); assert.equal(f.attempts.length, 2);
  f.nextControl('handed_over');
  assert.equal(f.host.enterNormalSleep().bodyControl.status, 'handed_over'); assert.equal(f.controls.at(-1)!.sequence, 3);
  assert.equal(new Set(f.attempts.map(packet => packet.requestId)).size, 3);
});

test('sleep during the actual control callback fences locally without recursively poisoning the load engine', async t => {
  const f = fixture(t); f.initialize(); let nested: NormalSleepResult | null = null;
  f.nextControl('handed_over', () => { nested = f.host.enterNormalSleep(); });
  const result = await f.runCycle(value('REST'), 'callback-sleep-');
  assert.equal(result.bodyControl?.status, 'not_sent');
  assert.equal((nested as NormalSleepResult | null)?.bodyControl.reason, 'reentrant');
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(f.attempts.length, 1);
  const wake = f.host.wakeFromSleep();
  assert.equal(wake.bodyControl.status, 'handed_over'); assert.equal(f.controls[0]!.sequence, 3);
  assert.equal(f.host.advanceBodyControl({ fromMs: 100, toMs: 100 }).status, 'advanced');
});

test('UNKNOWN Body refuses wake and a missing interval never becomes implicit sleep recovery', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep();
  f.bodyTime.advanceTo(101); f.sample('sensor-error');
  assert.equal(f.host.wakeFromSleep().kind, 'UNAVAILABLE'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.host.advanceBodyControl({ fromMs: 100, toMs: 100 }).status, 'unavailable');
  f.at(200); f.sample(0);
  assert.equal(f.host.advanceBodyControl({ fromMs: 100, toMs: 200 }).status, 'unavailable');
  const wake = f.host.wakeFromSleep();
  assert.equal(wake.kind, 'AWAKE', 'a fresh explicit Body read may wake cognition');
  assert.equal(wake.bodyControl.status, 'not_sent', 'wake must not reset the invalid engineering reserve');
  assert.equal(f.attempts.length, 1);
});

test('continuous replacement can cross the first sample expiry; an uncovered gap cannot', t => {
  const continuous = fixture(t, { maxAgeMs: 1000 }); continuous.initialize();
  continuous.at(900); continuous.sample(0);
  advanced(continuous.host.advanceBodyControl({ fromMs: 100, toMs: 900 }));
  continuous.at(1200);
  assert.equal(continuous.host.advanceBodyControl({ fromMs: 900, toMs: 1200 }).status, 'advanced');
  assert.equal(continuous.host.enterNormalSleep().bodyControl.status, 'handed_over');
  assert.equal(continuous.controls[0]!.sourceExpiresAtMs, 1900);
  const gap = fixture(t, { maxAgeMs: 1000 }); gap.initialize(); gap.at(1200); gap.sample(0);
  assert.equal(gap.host.advanceBodyControl({ fromMs: 100, toMs: 1200 }).status, 'unavailable');
  assert.equal(gap.host.enterNormalSleep().bodyControl.status, 'not_sent'); assert.equal(gap.attempts.length, 0);
});

test('closed native link retains unresolved TALKING and cannot send; a new native epoch cannot reuse load state', async t => {
  const f = fixture(t); f.initialize(); f.unknownSpeech();
  await f.runCycle(value('SPEAK', { SPEAK: { mode: 'SAY', say: 'unresolved speech' } }), 'unknown-');
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_TALKING'); const attempts = f.attempts.length;
  f.edge.close(); assert.equal(captureNativePerceptualLink(f.edge.port), null);
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_TALKING');
  assert.equal(f.host.enterNormalSleep().bodyControl.reason, 'link-unavailable');
  assert.equal(f.host.wakeFromSleep().kind, 'UNAVAILABLE'); assert.equal(f.attempts.length, attempts);
  const rebound = fixture(t); rebound.initialize();
  const before = captureNativePerceptualLink(rebound.edge.port)!; rebound.link('new-synthetic-session');
  assert.equal(before.current(), false);
  assert.equal(rebound.host.advanceBodyControl({ fromMs: 100, toMs: 100 }).status, 'unavailable');
  assert.equal(rebound.host.enterNormalSleep().bodyControl.status, 'not_sent'); assert.equal(rebound.attempts.length, 0);
});

test('trusted link body mapping is checked against the original native owner', t => {
  const f = fixture(t, { linkBodyId: 'another-body' });
  assert.equal(f.host.advanceBodyControl({ fromMs: 100, toMs: 100 }).status, 'unavailable');
  assert.equal(f.host.enterNormalSleep().bodyControl.reason, 'link-unavailable'); assert.equal(f.attempts.length, 0);
});

test('Body source TTL survives independent Host and Body clock domains', async t => {
  const f = fixture(t, { maxAgeMs: 900, timeoutMs: 500 }); f.initialize(); f.at(900);
  advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 900 }));
  const result = await f.runCycle(value('REST'), 'ttl-');
  assert.equal(result.bodyControl?.status, 'handed_over');
  const packet = f.controls[0]!;
  assert.equal(packet.sourceObservedAtMs, 100); assert.equal(packet.sourceExpiresAtMs, 1000);
  assert.equal(packet.issuedAtMs, 900); assert.equal(packet.expiresAtMs, 1000); assert.equal(packet.remainingTtlMs, 100);
  assert.equal(f.hostTime.read(), 1000, 'Host absolute time is never subtracted from Body absolute time');
});

for (const at of [1000, 1001]) test('the final Body check rejects half-open source expiry at ' + at, async t => {
  const f = fixture(t, { maxAgeMs: 900, timeoutMs: 500 }); f.initialize(); f.at(900);
  advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 900 }));
  f.nextControl('handed_over', () => f.bodyTime.advanceTo(at));
  const result = await f.runCycle(value('REST'), 'body-expiry-');
  assert.equal(result.bodyControl?.status, 'not_sent'); assert.equal(f.controls.length, 0);
});

test('final original Host deadline also rejects while Body time is still fresh', async t => {
  const f = fixture(t, { timeoutMs: 500 }); f.initialize();
  f.nextControl('handed_over', () => f.hostTime.advanceTo(1500));
  const result = await f.runCycle(value('REST'), 'host-expiry-');
  assert.equal(result.bodyControl?.status, 'not_sent'); assert.equal(f.controls.length, 0);
  assert.equal(f.bodyTime.read(), 100);
});

test('administrative pause remains independent of sleep and cannot be lifted by wake', t => {
  const f = fixture(t); f.initialize(); f.host.pause();
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
  assert.equal(f.host.enterNormalSleep().bodyControl.reason, 'paused');
  assert.equal(f.host.snapshot().state, 'PAUSED'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.host.wakeFromSleep().bodyControl.reason, 'paused');
  f.host.resume(); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.host.wakeFromSleep().kind, 'AWAKE'); assert.equal(f.controls[0]!.sequence, 2);
  f.host.close(); assert.equal(f.host.enterNormalSleep().bodyControl.reason, 'closed');
  assert.equal(f.host.wakeFromSleep().bodyControl.reason, 'closed');
});

test('perception refuses all public legacy choice entries before claim, input, budget or Raw', async t => {
  const f = fixture(t, { bodyControl: false }), selection = f.select();
  assert.equal(f.host.snapshot().bodyMode, undefined);
  const request = { requestId: 'legacy-unused', selection };
  const denied = { kind: 'NOT_STARTED', code: 'UNAVAILABLE' };
  for (const result of [await f.host.consider(request), await f.host.wakeOnce(request), await f.host.considerSeven(request),
    await f.host.considerSevenWithBody(request), await f.host.considerSevenWithPrivateNote({ ...request, maxNoteBytes: 512 })]) assert.deepEqual(result, denied);
  for (const result of [await f.host.considerObserved(request), await f.host.considerSevenObserved(request)]) {
    assert.deepEqual(result.nativeResult, denied); assert.equal(result.rawBinding, 'NOT_ENTERED');
    assert.equal(result.callsConsumedBefore, 0); assert.equal(result.callsConsumedAfter, 0); assert.equal(result.publicText, null);
  }
  assert.equal(f.vault.requestReceipt(request.requestId), null); assert.equal(f.vault.reserved, 0);
  assert.equal(f.script.calls.length, 0); assert.equal(f.commands.length, 0); assert.equal(f.attempts.length, 0);
  assert.equal(f.host.snapshot().lastCycle, null);
  assert.equal(f.host.enterNormalSleep().bodyControl.reason, 'not-configured');
  assert.equal((await f.runCycle(value('SILENT'), 'v5-enabled-', selection)).kind, 'SELECTED');
  assert.equal(f.vault.reserved, 1); assert.equal(f.host.snapshot().bodyMode, undefined);
});

test('sleep cancels an original READ wait without retrying its command or clearing its unknown receipt', async t => {
  const f = fixture(t); f.initialize(); assert.equal(f.arrive().outcome, 'ADMITTED');
  const wire = value('ACT', { ACT: { action: 'READ', item: '1' } }), requestId = f.idFor(wire, 'read-sleep-');
  f.script.answer(JSON.stringify(wire));
  const pending = f.host.considerCognitive({ requestId, selection: f.select() });
  await until(() => f.commands.some(command => command.kind === 'read') && f.host.snapshot().logicalPending);
  f.host.enterNormalSleep(); const result = await pending;
  assert(['UNKNOWN', 'NOT_CONTINUED'].includes(result.readContinuation?.status ?? ''));
  assert.equal(f.host.snapshot().logicalPending, false); assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown');
  assert.equal(f.host.wakeFromSleep().kind, 'AWAKE');
  assert.equal(f.commands.filter(command => command.kind === 'read').length, 1); assert.equal(f.script.calls.length, 1);
});

test('wake from a control callback cannot replace the local sleep transition', t => {
  const f = fixture(t); f.initialize(); let wakeReason: string | null = null;
  f.nextControl('handed_over', () => { wakeReason = f.host.wakeFromSleep().bodyControl.reason; });
  const sleeping = f.host.enterNormalSleep();
  assert.equal(wakeReason, 'reentrant'); assert.equal(sleeping.bodyControl.status, 'handed_over');
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(f.attempts.length, 1);
});

test('a native SAY terminal during the control handoff rejects the stale TALKING packet', async t => {
  const f = fixture(t); f.initialize();
  f.nextControl('handed_over', () => {
    const speech = f.commands.find((command): command is SayCommand => command.kind === 'say')!;
    assert.equal(f.played(speech).outcome, 'ADMITTED');
  });
  const result = await f.runCycle(value('SPEAK', { SPEAK: { mode: 'SAY', say: 'already completed' } }), 'terminal-at-handoff-');
  assert.equal(result.bodyControl?.status, 'not_sent'); assert.equal(f.controls.length, 0);
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE'); assert.equal(f.commands.length, 1);
});
