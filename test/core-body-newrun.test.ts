import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceReceiptContext, createAnchoredLiveChoiceWorker,
  createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import type { BodyChoiceContextConfig } from '../src/body-choice-context.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel, BodyMissingReason } from '../src/body-state.ts';
import type { BodyControl, BodyRunHandoff, CoreBodyControlAdvance, CoreBodyPort } from '../src/core-body-control.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { CognitiveBodyControlConfig, CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import type { RunTicket } from '../src/contracts.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, ReadCommand, SayCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import type { BodyDetachResult } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPerceptualCycle, captureNativePerceptualLink, readNativePerceptualSpeech } from '../src/perceptual-cycle.ts';
import type { PerceptualCyclePort } from '../src/perceptual-cycle-port.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { publish } from './retrieval-fixtures.ts';
import { emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

// Real anchored factory, Store activation, Body/load kernel and native perceptual journal.
// Artifact manifests are synthetic registry fixtures, not trained models or a claim about
// activation quality. Root supplies the external indexed TEMP root when running these tests.
type Host = ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>;
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const all = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
const value = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}): DecisionV5 => ({ version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])) as DecisionV5['z'], payloads });
function advanced(result: CoreBodyControlAdvance) {
  if (result.status !== 'advanced') assert.fail(JSON.stringify(result));
  return result;
}
function detached(result: BodyDetachResult): BodyRunHandoff {
  if (result.kind !== 'DETACHED') assert.fail(JSON.stringify(result));
  return result.handoff;
}
const drive = (result: Extract<CoreBodyControlAdvance, { status: 'advanced' }>) => [
  { channel: 'reserve', value: result.state.reserve },
  { channel: 'fast:load', value: result.state.channels[0]!.fast },
  { channel: 'slow:load', value: result.state.channels[0]!.slow },
];
function fixture(t: TestContext, maxAgeMs = 5000) {
  const directory = mkdtempSync(join(tmpdir(), 'core-body-newrun-'));
  assert(!directory.toLowerCase().includes('onedrive')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const hostTime = createManualLiveChoiceClock(1000), wall = createManualLiveChoiceClock(100_000);
  let clockHook: (() => void) | null = null;
  const bodyTime = createManualLiveChoiceClock(100, () => clockHook?.()), edgeTime = createManualLiveChoiceClock(1000);
  const channel: BodyChannel = { id: 'load', unit: 'percent', calibrationVersion: 'synthetic-v1', low: 0, high: 100,
    fastTauMs: 100, slowTauMs: 1000, maxAgeMs };
  const body = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-body-clock', channels: [channel], clock: bodyTime.sample });
  const identity = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' }, publisher = body.bindSource(identity);
  let sequence = 0;
  function sample(reading: number | BodyMissingReason) {
    publisher.ingest({ ...identity, sequence: ++sequence, observedAtMs: bodyTime.read(), readings: [typeof reading === 'number'
      ? { channelId: channel.id, kind: 'value', value: reading } : { channelId: channel.id, kind: 'unknown', reason: reading }] });
  }
  sample(100);
  const snapshot = body.snapshot(), source = snapshot.source!;
  const expected = { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
    sourceId: source.sourceId, bootId: source.bootId, sourceEpoch: source.epoch };
  const bodyChoice: BodyChoiceContextConfig = { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner: body, expected, channel, clock: bodyTime.sample };
  const commands: EffectorCommand[] = [], attempts: BodyControl[] = [];
  let commandUnknown = false, controlResult: ReturnType<CoreBodyPort['send']> = 'handed_over', controlHook: (() => void) | null = null;
  const bodyId = 'synthetic-edge-body', clock = 'synthetic-edge-clock';
  let session = 'synthetic-edge-session', edgeSequence = 0;
  mkdirSync(join(directory, 'perception'), { mode: 0o700 });
  const edge = createPerceptualCycle({ instanceDirectory: join(directory, 'perception'), journalId: 'synthetic-newrun-journal',
    body: { body_id: bodyId, label: 'synthetic body' }, clock: edgeTime.read, monotonic: edgeTime.read,
    send(command) { commands.push(command); if (commandUnknown) throw new Error('SYNTHETIC_UNKNOWN'); return 'handed_over'; } });
  const ref = () => ({ iface: EDGE_IFACE, body_id: bodyId, session, seq: ++edgeSequence });
  function link(next = session) {
    session = next;
    assert.equal(edge.receive({ ...ref(), kind: 'link_echo', nonce: edge.probe().nonce, clocks: { [clock]: 100 } }).outcome, 'ADMITTED');
  }
  link();
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic-newrun-authority', custodyDomain: 'synthetic-newrun-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'synthetic-newrun-vault', identity: 'synthetic-newrun-instance',
    storageDomain: 'synthetic-newrun-payload', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: hostTime.read } });
  const store = vault.store, scope = store.setLearningConsent(store.ensureScope(WHO), true), run = store.beginRun(scope);
  const event = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'newrun-one',
    evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'Synthetic triangle memory', occurredAt: null } });
  const fact = publish(store, scope, [event], { kind: 'claim', basis: 'self_report', statement: 'Synthetic triangle memory', validFrom: null, validTo: null });
  const refs = [{ id: fact.id, revision: fact.revision }];
  let artifactSequence = 0;
  function activate() {
    const job = store.beginJob(scope, refs, 'training'), lease = store.claimLease(scope, job.id);
    const receipt = store.registerArtifact(scope, job.id, lease.token, { implementation: 'synthetic-registry-only',
      sha256: createHash('sha256').update('synthetic-artifact-' + ++artifactSequence).digest('hex') });
    return { run: store.activateArtifact(scope, receipt.id) };
  }
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: hostTime.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const script = scriptedRaw(), worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: hostTime.read });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-newrun-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const common = {
    linkBody: { bodyId, deviceId: expected.deviceId }, inputs: [{ channel, direction: 'increasing' as const }],
    profile: { refillPerSecond: .2, channels: [{ id: channel.id, workCostPerSecond: .8,
      fast: { formationPerSecond: .6, recoveryPerSecond: .4, recoveryCost: 0 }, slow: { formationPerSecond: .06, recoveryPerSecond: .04, recoveryCost: 0 } }] },
    numerics: { absoluteTolerance: 1e-7, maxStepSeconds: 1 },
    send(packet: BodyControl, validate: () => boolean): ReturnType<CoreBodyPort['send']> {
      attempts.push(packet); const hook = controlHook; controlHook = null; hook?.();
      return validate() ? controlResult : 'not_sent';
    },
  };
  const initial = { atSeconds: .1, reserve: .9, channels: [{ id: channel.id, fast: 0, slow: 0 }] };
  const hosts: Host[] = [], services: ReturnType<typeof createChatHttpService>[] = [];
  function make(nextRun: RunTicket, control: CognitiveBodyControlConfig,
    overrides: { bodyChoice?: BodyChoiceContextConfig; perception?: PerceptualCyclePort } = {}) {
    const service = createChatHttpService({ publicOrigin: 'https://newrun.synthetic.invalid',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
      clock: { wall: wall.read, monotonic: hostTime.read } });
    services.push(service);
    const cognitive: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-counter', countMessages: messages => messages.length }, self: () => self.context({ kind: 'identity' }),
      perception: overrides.perception ?? edge.port, decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ modulation, initiative: false }) },
      bodyControl: control };
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run: nextRun, identity: WHO, service,
      route: { lease: 'synthetic-newrun-route-' + services.length, senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
      timeoutMs: 5000, clock: hostTime.read, cognitiveCycle: cognitive, bodyChoice: overrides.bodyChoice ?? bodyChoice });
    hosts.push(host); return host;
  }
  const host = make(run, { ...common, initialState: initial });
  const select = (h = host) => h.select({ ...emptySlots(), goal: refs[0]! });
  function idFor(wire: DecisionV5, target: RunTicket, prefix: string) {
    const option = DECISION_OPTIONS.find(o => wire.z[o] === 4)!;
    for (let n = 0; n < 4096; n++) {
      const id = prefix + n, seed = createHash('sha256').update(JSON.stringify([11, target, id])).digest().readUInt32BE(0);
      if (selectDecision({ decision: projectDecisionV5(wire), mask: all, modulation, initiative: false, seed, parameters: MODEL_ONLY_DECISION_POLICY }).selected?.option === option) return id;
    }
    throw new Error('SYNTHETIC_SEED_NOT_FOUND');
  }
  const cycle = async (h: Host, target: RunTicket, wire: DecisionV5, prefix: string) => {
    script.answer(JSON.stringify(wire)); const result = await h.considerCognitive({ requestId: idFor(wire, target, prefix), selection: select(h) });
    await until(() => !h.snapshot().actualPending); return result;
  };
  const arrive = () => edge.receive({ ...ref(), kind: 'text_arrival', device: 'chat', item: 'synthetic-unread',
    sender_label: 'Reader', t_arrival: 100, clock, size: 'short' });
  const completeRead = (command: ReadCommand) => {
    edgeTime.advanceTo(1001);
    return edge.receive({ ...ref(), kind: 'read_result', action: command.action, nonce: command.nonce,
      device: command.device, item: command.item, sender_label: 'Reader', text: 'violet-read-seven',
      from: command.from, upto: command.from + 17, total: command.from + 17, complete: true, read_s: 1,
      interrupted_by: null, t_start: 100, t_end: 101, clock });
  };
  const played = (command: SayCommand) => { edgeTime.advanceTo(1001); return edge.receive({ ...ref(), kind: 'playback', action: command.action, nonce: command.nonce,
    played_units: [...command.text].length, total_units: [...command.text].length, complete: true, interrupted_by: null, t_start: 100, t_end: 101, clock }); };
  t.after(() => { for (const h of hosts) h.close(); edge.close(); for (const service of services) service.owner.close(); memory.close(); vault.close(); authority.close(); });
  return { host, run, make, common, initial, bodyChoice, body, bodyTime, edge, expected, sample, link, activate, select, idFor, cycle,
    script, store, vault, commands, attempts, arrive, completeRead, played,
    initialize: () => advanced(host.advanceBodyControl({ fromMs: 100, toMs: 100 })),
    at(t: number) { bodyTime.advanceTo(t); body.advance(); },
    nextControl(result: ReturnType<CoreBodyPort['send']>, hook: (() => void) | null = null) { controlResult = result; controlHook = hook; },
    onBodyClock(hook: (() => void) | null) { clockHook = hook; },
    unknownCommands() { commandUnknown = true; },
  };
}

test('confirmed native successor retains held load, original TTL, mode and consumed sequence', async t => {
  const f = fixture(t, 1000); f.initialize();
  const oldReceipt = createAnchoredLiveChoiceReceiptContext(f.host);
  const think = await f.cycle(f.host, f.run, value('THINK', { THINK: { note: 'old-run-private-note' } }), 'old-think-');
  assert.equal(think.kind === 'SELECTED' && think.option, 'THINK');
  const oldSelection = f.select();
  f.at(900); f.sample(0);
  const loaded = advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 900 }));
  assert(loaded.state.reserve < .9); assert(loaded.state.channels[0]!.fast > 4 * loaded.state.channels[0]!.slow);
  f.nextControl('unknown'); assert.equal(f.host.enterNormalSleep().bodyControl.status, 'unknown');
  const previous = f.attempts.at(-1)!;
  const activation = f.activate(); assert.throws(() => f.store.validateRun(f.run), /STALE_RUN/);
  const handoff = detached(f.host.detachBodyForRunChange(activation.run));
  assert.equal(f.host.snapshot().state, 'CLOSED'); assert.equal(oldReceipt.read().kind, 'UNAVAILABLE');
  assert.deepEqual(f.host.detachBodyForRunChange(activation.run), { kind: 'NOT_DETACHED', reason: 'ALREADY_DETACHED' });
  assert.equal(f.host.advanceBodyControl({ fromMs: 900, toMs: 900 }).status, 'unavailable');
  const next = f.make(activation.run, { ...f.common, handoff });
  assert.equal(next.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(next.snapshot().state, 'AWAY');
  assert.throws(() => f.select(next), /SELECTION_REFUSED/);
  assert.equal(next.enterNormalSleep().bodyControl.reason, 'unchanged'); assert.equal(f.attempts.at(-1), previous);
  assert.equal(f.script.calls.length, 1, 'construction and detach perform no inference');
  f.at(1200); // The first input expired at 1100, but its legal integration is already in the same engine.
  const recovered = advanced(next.advanceBodyControl({ fromMs: 900, toMs: 1200 }));
  assert(recovered.state.reserve > loaded.state.reserve && recovered.state.reserve < .9);
  assert(recovered.state.channels[0]!.fast > 0 && recovered.state.channels[0]!.fast < loaded.state.channels[0]!.fast);
  assert(recovered.state.channels[0]!.slow > 0 && recovered.state.channels[0]!.slow < loaded.state.channels[0]!.slow);
  f.nextControl('handed_over'); const wake = next.wakeFromSleep();
  assert.equal(wake.kind, 'AWAKE'); assert.equal(wake.bodyControl.status, 'handed_over');
  const packet = f.attempts.at(-1)!;
  assert.equal(packet.sequence, previous.sequence + 1); assert.notEqual(packet.requestId, previous.requestId);
  assert.equal(packet.mode, 'AWAKE_IDLE'); assert.deepEqual(packet.values.drive, drive(recovered));
  assert.equal(packet.sourceObservedAtMs, 900); assert.equal(packet.sourceExpiresAtMs, 1900);
  assert.equal(packet.issuedAtMs, 1200); assert.equal(packet.expiresAtMs, 1900); assert.equal(packet.remainingTtlMs, 700);
  assert.equal(packet.linkSession, previous.linkSession); assert.equal(packet.generation, previous.generation);
  assert.deepEqual(packet.binding, previous.binding);
  assert.notEqual((await next.considerCognitive({ requestId: 'old-selection', selection: oldSelection })).kind, 'SELECTED');
  assert.equal(f.script.calls.length, 1);
  assert.equal((await f.cycle(next, activation.run, value('REST'), 'fresh-run-')).kind, 'SELECTED');
  assert(!f.script.calls.at(-1)!.messages.includes('old-run-private-note'));
});

test('opaque identity and exclusive initial state prevent clone, replay and numeric restoration', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep(); const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run));
  assert.throws(() => f.make(activation.run, { ...f.common, handoff: Object.freeze({ ...handoff }) as BodyRunHandoff }), /INVALID_CONFIG/);
  assert.throws(() => f.make(activation.run, { ...f.common, handoff, initialState: f.initial } as unknown as CognitiveBodyControlConfig), /INVALID_CONFIG/);
  const next = f.make(activation.run, { ...f.common, handoff });
  assert.equal(next.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }), /INVALID_CONFIG/);
  assert.equal(f.attempts.length, 1); assert.equal(f.script.calls.length, 0);
});

test('pre-claim run refusal leaves a handle pending; exact target mismatch after claim burns it', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep();
  const target = { ...f.run, runtimeEpoch: f.run.runtimeEpoch + 1, artifactId: 'synthetic-unconfirmed-artifact' };
  const handoff = detached(f.host.detachBodyForRunChange(target));
  // A structurally plausible ticket is not proof of activation. The native Store refuses it.
  assert.throws(() => f.make(target, { ...f.common, handoff }), /INVALID_CONFIG/);
  assert.equal(f.host.snapshot().state, 'CLOSED');
  const activation = f.activate();
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }), /INVALID_CONFIG/);
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }), /INVALID_CONFIG/);
  assert.equal(f.attempts.length, 1); assert.equal(f.script.calls.length, 0);
});

test('a changed physical definition after claim consumes the handoff and never creates a reset engine', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep(); const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run));
  assert.throws(() => f.make(activation.run, { ...f.common, handoff,
    profile: { ...f.common.profile, refillPerSecond: .3 } }), /INVALID_CONFIG/);
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }), /INVALID_CONFIG/);
  assert.equal(f.host.snapshot().state, 'CLOSED'); assert.equal(f.attempts.length, 1);
});

for (const key of ['capture', 'commit', 'waitRead'] as const) test('handoff requires the original native perception ' + key + ' identity', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep(); const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run));
  const original = f.edge.port;
  const replacement: PerceptualCyclePort = { ...original,
    ...(key === 'capture' ? { capture: () => original.capture() } : {}),
    ...(key === 'commit' ? { commit: (input: Parameters<PerceptualCyclePort['commit']>[0]) => original.commit(input) } : {}),
    ...(key === 'waitRead' ? { waitRead: (action: string, signal: AbortSignal) => original.waitRead(action, signal) } : {}) };
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }, { perception: replacement }), /INVALID_CONFIG/);
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }), /INVALID_CONFIG/);
  assert.equal(f.commands.length, 0);
});

for (const change of ['clock', 'owner', 'source', 'link'] as const) test('handoff rejects changed physical ' + change + ' without recovery', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep(); const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run));
  let bodyChoice = f.bodyChoice;
  if (change === 'clock') bodyChoice = { ...bodyChoice, clock: f.bodyTime.read };
  if (change === 'owner') bodyChoice = { ...bodyChoice, owner: new BodyStateOwner({ deviceId: f.expected.deviceId,
    clockDomain: f.expected.clockDomain, channels: [bodyChoice.channel], clock: f.bodyTime.sample }) };
  if (change === 'source') f.body.bindSource({ sourceId: 'new-source', bootId: 'new-boot' });
  if (change === 'link') f.link('new-native-session');
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }, { bodyChoice }), /INVALID_CONFIG/);
  assert.throws(() => f.make(activation.run, { ...f.common, handoff }), /INVALID_CONFIG/);
  assert.equal(f.attempts.length, 1);
});

test('sleep and target validation fail locally without retiring the original Host', t => {
  const f = fixture(t); f.initialize();
  const target = { ...f.run, runtimeEpoch: f.run.runtimeEpoch + 1, artifactId: 'synthetic-target' };
  assert.deepEqual(f.host.detachBodyForRunChange(target), { kind: 'NOT_DETACHED', reason: 'NOT_SLEEPING' });
  f.host.enterNormalSleep();
  for (const bad of [f.run, { ...target, id: 'wrong-scope' }, { ...target, generation: target.generation + 1 },
    { ...target, consentRevision: target.consentRevision + 1 }, { ...target, artifactId: null }]) {
    assert.deepEqual(f.host.detachBodyForRunChange(bad), { kind: 'NOT_DETACHED', reason: 'INVALID_SUCCESSOR' });
    assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.notEqual(f.host.snapshot().state, 'CLOSED');
  }
  const activation = f.activate();
  assert.equal(f.host.detachBodyForRunChange(activation.run).kind, 'DETACHED', 'stale old run is not an extra detach gate');
});

for (const state of ['PAUSED', 'CLOSED'] as const) test('pre-existing ' + state + ' cannot be removed by detachment', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep();
  if (state === 'PAUSED') f.host.pause(); else f.host.close();
  const activation = f.activate();
  assert.deepEqual(f.host.detachBodyForRunChange(activation.run), { kind: 'NOT_DETACHED', reason: state });
  assert.equal(f.host.snapshot().state, state); assert.equal(f.attempts.length, 1);
});

test('control callback cannot detach an engine while that same engine is sending', t => {
  const f = fixture(t); f.initialize();
  const target = { ...f.run, runtimeEpoch: f.run.runtimeEpoch + 1, artifactId: 'synthetic-target' };
  let nested: BodyDetachResult | null = null;
  f.nextControl('handed_over', () => { nested = f.host.detachBodyForRunChange(target); });
  assert.equal(f.host.enterNormalSleep().bodyControl.status, 'handed_over');
  assert.deepEqual(nested, { kind: 'NOT_DETACHED', reason: 'REENTRANT' });
  assert.equal(f.host.advanceBodyControl({ fromMs: 100, toMs: 100 }).status, 'advanced');
  const activation = f.activate(); assert.equal(f.host.detachBodyForRunChange(activation.run).kind, 'DETACHED');
});

test('interval accessors and proxies cannot transfer ownership from inside an old advance', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep(); f.at(200);
  let entered = 0, nestedHost: Host | null = null;
  const transfer = () => {
    entered++;
    const activation = f.activate(), handoff = detached(f.host.detachBodyForRunChange(activation.run));
    nestedHost = f.make(activation.run, { ...f.common, handoff });
  };
  // The original fromMs getter would run after the Host's final local guard, inside
  // the busy kernel. It could activate/detach/adopt before that old update resumed.
  const inputs = [
    { get fromMs() { transfer(); return 100; }, toMs: 200 },
    { fromMs: 100, get toMs() { transfer(); return 200; } },
    new Proxy({ fromMs: 100, toMs: 200 }, { get(target, key) { transfer(); return Reflect.get(target, key); },
      getOwnPropertyDescriptor(target, key) { transfer(); return Reflect.getOwnPropertyDescriptor(target, key); } }),
  ];
  for (const input of inputs) {
    assert.deepEqual(f.host.advanceBodyControl(input), { status: 'unavailable', reason: 'invalid-interval', state: null });
    assert.equal(entered, 0); assert.equal(nestedHost, null);
    assert.notEqual(f.host.snapshot().state, 'CLOSED'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
    f.store.validateRun(f.run);
  }
  const before = advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 200 }));
  const activation = f.activate(), handoff = detached(f.host.detachBodyForRunChange(activation.run));
  const next = f.make(activation.run, { ...f.common, handoff });
  f.at(300);
  assert.equal(f.host.advanceBodyControl({ fromMs: 200, toMs: 300 }).status, 'unavailable');
  const after = advanced(next.advanceBodyControl({ fromMs: 200, toMs: 300 }));
  assert(after.state.reserve < before.state.reserve);
  assert(after.state.channels[0]!.fast > before.state.channels[0]!.fast);
  assert.equal(f.commands.length, 0); assert.equal(f.script.calls.length, 0);
});

test('raw cancellation preserves its real permit and UNKNOWN once before a later settled transfer', async t => {
  const f = fixture(t); f.initialize(); const wire = value('REST'), requestId = f.idFor(wire, f.run, 'held-');
  const hold = f.script.hold(JSON.stringify(wire));
  const pending = f.host.considerCognitive({ requestId, selection: f.select() });
  await until(() => f.script.gates[0] === true);
  let activation: ReturnType<typeof f.activate> | null = null;
  try {
    f.host.enterNormalSleep(); assert.equal((await pending).kind, 'UNKNOWN');
    assert.equal(f.host.snapshot().actualPending, true); assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown');
    activation = f.activate();
    assert.deepEqual(f.host.detachBodyForRunChange(activation.run), { kind: 'NOT_DETACHED', reason: 'BUSY' });
    assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.notEqual(f.host.snapshot().state, 'CLOSED');
  } finally { hold.release(); await until(() => !f.host.snapshot().actualPending); }
  assert(activation !== null);
  const handoff = detached(f.host.detachBodyForRunChange(activation.run)), next = f.make(activation.run, { ...f.common, handoff });
  assert.equal(next.wakeFromSleep().kind, 'AWAKE');
  assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown');
  const result = await next.considerCognitive({ requestId, selection: f.select(next) });
  assert.equal(result.kind, 'NOT_STARTED');
  assert.equal(f.script.calls.length, 1); assert.equal(f.vault.reserved, 1);
});

for (const unknown of [false, true]) test('cancelled READ ledger ' + (unknown ? 'UNKNOWN' : 'in_progress') + ' crosses runs without an old continuation', async t => {
  const f = fixture(t); f.initialize(); assert.equal(f.arrive().outcome, 'ADMITTED');
  if (unknown) f.unknownCommands();
  const wire = value('ACT', { ACT: { action: 'READ', item: '1' } }), requestId = f.idFor(wire, f.run, 'old-read-');
  f.script.answer(JSON.stringify(wire));
  const pending = f.host.considerCognitive({ requestId, selection: f.select() });
  await until(() => f.commands.length === 1);
  assert.equal(f.commands[0]!.kind, 'read'); f.host.enterNormalSleep();
  const first = await pending;
  assert(['UNKNOWN', 'NOT_CONTINUED'].includes(first.readContinuation?.status ?? ''));
  await until(() => !f.host.snapshot().actualPending && !f.host.snapshot().logicalPending);
  const ledgerBefore = f.edge.port.capture().text;
  assert.equal(JSON.parse(ledgerBefore).now.unread[0].progress, unknown ? 'unread' : 'reading now');
  const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run)), next = f.make(activation.run, { ...f.common, handoff });
  assert.equal(f.edge.port.capture().text, ledgerBefore, 'handoff never changes edge READ state or consumes the receipt');
  assert.equal(f.commands.length, 1); assert.equal(f.script.calls.length, 1);
  assert.equal(f.completeRead(f.commands[0] as ReadCommand).outcome, 'ADMITTED');
  assert.equal(JSON.parse(f.edge.port.capture().text).now.read[0].read, 'violet-read-seven');
  assert.equal(f.script.calls.length, 1, 'late old nonce does not restart its old cognitive continuation');
  assert.equal(f.vault.requestReceipt(requestId)?.state, 'unknown');
  assert.equal(next.wakeFromSleep().kind, 'AWAKE');
  assert.equal((await f.cycle(next, activation.run, value('REST'), 'new-after-read-')).kind, 'SELECTED');
  assert(f.script.calls.at(-1)!.messages.includes('violet-read-seven'));
  assert.equal(f.commands.length, 1); assert.equal(f.vault.reserved, 2);
});

test('SAY UNKNOWN survives activation as TALKING until its original terminal arrives', async t => {
  const f = fixture(t); f.initialize(); f.unknownCommands();
  await f.cycle(f.host, f.run, value('SPEAK', { SPEAK: { mode: 'SAY', say: 'synthetic unresolved speech' } }), 'unknown-say-');
  assert.equal(readNativePerceptualSpeech(f.edge.port), 'unknown');
  f.host.enterNormalSleep(); const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run)), next = f.make(activation.run, { ...f.common, handoff });
  assert.equal(next.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(next.wakeFromSleep().kind, 'AWAKE'); assert.equal(next.snapshot().bodyMode, 'AWAKE_TALKING');
  assert.equal(f.attempts.at(-1)!.mode, 'AWAKE_TALKING'); assert.equal(f.commands.length, 1);
  assert.equal(f.played(f.commands[0] as SayCommand).outcome, 'ADMITTED');
  assert.equal(next.snapshot().bodyMode, 'AWAKE_IDLE'); assert.equal(f.commands.length, 1);
});

test('Body UNKNOWN fault remains unavailable after a fresh sample and a confirmed successor', t => {
  const f = fixture(t); f.initialize(); f.host.enterNormalSleep(); f.at(101); f.sample('sensor-error');
  const failed = f.host.advanceBodyControl({ fromMs: 100, toMs: 101 }); assert.equal(failed.status, 'unavailable');
  const activation = f.activate(); const handoff = detached(f.host.detachBodyForRunChange(activation.run));
  f.at(200); f.sample(0);
  const next = f.make(activation.run, { ...f.common, handoff });
  assert.deepEqual(next.advanceBodyControl({ fromMs: 100, toMs: 200 }), failed);
  const wake = next.wakeFromSleep(); assert.equal(wake.kind, 'AWAKE'); assert.equal(wake.bodyControl.status, 'not_sent');
  assert.equal(f.attempts.length, 1, 'the known native reading cannot initialize a new healthy reserve');
});

test('time spent between Hosts is never filled with implicit rest or a renewed source expiry', t => {
  const f = fixture(t, 1000); f.initialize(); f.host.enterNormalSleep(); const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run));
  f.at(1200); f.sample(0);
  const next = f.make(activation.run, { ...f.common, handoff });
  assert.equal(next.advanceBodyControl({ fromMs: 100, toMs: 1200 }).status, 'unavailable');
  assert.equal(next.wakeFromSleep().bodyControl.status, 'not_sent'); assert.equal(f.attempts.length, 1);
});

test('the original passive clock monitor and source fence survive adoption together', t => {
  const f = fixture(t); f.initialize(); let remaining = 2;
  // First sample is send B0; the second is inside the original Body source closure.
  f.onBodyClock(() => { if (--remaining === 0) throw new Error('SYNTHETIC_CLOCK_FAILURE'); });
  assert.equal(f.host.enterNormalSleep().bodyControl.status, 'not_sent');
  f.onBodyClock(null); const activation = f.activate();
  const handoff = detached(f.host.detachBodyForRunChange(activation.run)), next = f.make(activation.run, { ...f.common, handoff });
  assert.equal(next.advanceBodyControl({ fromMs: 100, toMs: 100 }).status, 'unavailable');
  assert.equal(next.wakeFromSleep().kind, 'UNAVAILABLE'); assert.equal(next.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.attempts.length, 0); assert(captureNativePerceptualLink(f.edge.port)!.current());
});
