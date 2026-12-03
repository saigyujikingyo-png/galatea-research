import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { EDGE_IFACE, EYE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord } from '../src/edge-percept-contract.ts';
import { captureEyeAttention, createEyeState, reduceEyeState } from '../src/eye-state.ts';
import type { EyeState } from '../src/eye-state.ts';
import type { EyeJournalEntry } from '../src/percept-history.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import { renderPerceptualText } from '../src/perceptual-renderer.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

// Real native ingress, journal and Host; only RawText and device inputs are scripted.
// Evidence is retained under portable tmpdir(), with no real model or device access.
const BODY = 'eye-prompt-body', SESSION = 'eye-prompt-session', CLOCK = 'eye-prompt-clock';
const identity = { tenantId: 'eye-prompt-tenant', subjectId: 'eye-prompt-subject',
  personaId: 'eye-prompt-persona', relationshipId: 'eye-prompt-relationship' };
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const silent: DecisionV5 = { version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SILENT' ? 4 : -4])) as DecisionV5['z'], payloads: {} };
type Request = Parameters<RawTextPort['generate']>[0];

function heard(seq: number, content = 'Synthetic eye prompt trigger'): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic-labels', calib: { asr: 'synthetic-calibration' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content, confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 },
    retain: 'text', self_output: false, raw_ref: null };
}
function fixture(t: TestContext, withEyes: boolean, name: string) {
  const directory = mkdtempSync(join(tmpdir(), `eye-prompt-${name}-`));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  mkdirSync(join(directory, 'perception'), { mode: 0o700 });
  const eyeWall = createManualLiveChoiceClock(1000), eyeMono = createManualLiveChoiceClock(1000);
  const sent: EffectorCommand[] = [];
  const owner = createPerceptualCycle({ instanceDirectory: join(directory, 'perception'), journalId: 'eye-prompt-journal',
    body: { body_id: BODY, label: 'synthetic body' }, clock: eyeWall.sample, monotonic: eyeMono.sample, observationVersion: 'V2',
    ...(withEyes ? { eyes: { clock: CLOCK, motion_threshold: { value: .15, source: 'synthetic-eye-calibration' } } } : {}),
    send(command) { sent.push(command); return 'handed_over'; } });
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'eye-prompt-authority',
    custodyDomain: 'eye-prompt-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'eye-prompt-vault', identity: 'eye-prompt-instance',
    storageDomain: 'eye-prompt-storage', authority, keys: generateKeySet() }, 4, { clock: { wall: wall.read, monotonic: mono.read } });
  const scope = vault.store.ensureScope(identity), run = vault.store.beginRun(vault.store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const calls: Request[] = [];
  const raw: RawTextPort = Object.freeze({ generate(request: Request) {
    calls.push(request);
    assert.equal(request.validateBeforeSend(), true);
    writeFileSync(join(directory, 'model-messages.json'), JSON.stringify(request.messages), { flag: 'wx' });
    return Promise.resolve(JSON.stringify(silent));
  } });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 4, hourly: 4, daily: 4 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://eye-prompt.synthetic.invalid',
    sender: { id: 'eye-prompt-sender', displayName: 'Synthetic' }, channel: { id: 'eye-prompt-channel', displayName: 'Synthetic' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'eye-prompt-self', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity, service,
    route: { lease: 'eye-prompt-route', senderId: 'eye-prompt-sender', channelId: 'eye-prompt-channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 5000, clock: mono.read,
    cognitiveCycle: { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-message-count-not-tokenizer', countMessages: messages => messages.length },
    self: () => self.context({ kind: 'identity' }), perception: owner.port,
    diagnostics: { version: 'V2', maxBytes: 131072 },
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ modulation, initiative: false }) } } });
  const all = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
  let requestId: string | null = null;
  for (let n = 0; n < 4096 && requestId === null; n++) {
    const candidate = 'eye-prompt-choice-' + n;
    const seed = createHash('sha256').update(JSON.stringify([11, run, candidate])).digest().readUInt32BE(0);
    if (selectDecision({ decision: projectDecisionV5(silent), mask: all, modulation, initiative: false, seed,
      parameters: MODEL_ONLY_DECISION_POLICY }).selected?.option === 'SILENT') requestId = candidate;
  }
  assert(requestId, 'SYNTHETIC_SILENT_SEED_NOT_FOUND');
  const selectedRequest = requestId;
  t.after(() => { host.close(); service.owner.close(); owner.close(); memory.close(); vault.close(); authority.close(); });
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 1,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  return { directory, owner, sent, calls,
    async choose(seq: number, content?: string) {
      assert.equal(owner.receive(heard(seq, content)).salient, 'heard');
      const result = await host.considerCognitive({ requestId: selectedRequest,
        selection: host.select({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null }) });
      assert.equal(result.kind, 'SELECTED'); assert.equal(calls.length, 1);
      const percept = calls[0]!.messages.flatMap(message => {
        assert.ok(typeof message.content === 'string');
        try { const value = JSON.parse(message.content); return value?.now && Array.isArray(value.earlier) ? [value] : []; }
        catch { return []; }
      });
      assert.equal(percept.length, 1, 'ORIGINAL_HOST_PERCEPTION_NOT_DELIVERED');
      return percept[0];
    } };
}

test('actual Host receives only known eye facts before any device report', async t => {
  const f = fixture(t, true, 'unobserved');
  const native = f.owner.eyes!.read();
  assert.deepEqual(native.A, { value: .5, source: 'neutral-config' });
  assert.deepEqual(native.sleep, { bound: false, source: 'UNBOUND' });
  const p = await f.choose(2);
  assert.deepEqual(p.now.eyes, { device: { state: 'unknown', frame_ready: false }, attention: [] });
  assert.equal(f.sent.length, 0);
});

test('no-eye default actual Host request keeps the original perception shape', async t => {
  const f = fixture(t, false, 'noeyes');
  assert.equal(f.owner.eyes, undefined);
  const p = await f.choose(2);
  assert.equal(Object.hasOwn(p.now, 'eyes'), false);
  assert.equal(p.now.heard[0].heard, 'Synthetic eye prompt trigger');
  assert.equal(f.sent.length, 0);
});


function visualRequest(seq: number) {
  return { iface: EYE_IFACE, kind: 'wake_request', sense: 'camera', body_id: BODY, session: SESSION, seq,
    cause: 'brighter', magnitude: 3 * Math.LN2, suddenness: 1, late: false, repeats: 0,
    self_caused: false, self_caused_by: null, close_action: null, close_nonce: null,
    t: 99, t_evaluated: 100, t_reported: 100, clock: CLOCK, reflex: null } as const;
}
const privateEyeFields = /UNSET|UNBOUND|neutral-config|affectConsumer|expectation_sources|engineering/;

test('actual Host separates a requested closure from a failed device and preserves the heard words', async t => {
  const f = fixture(t, true, 'closure');
  f.owner.eyes!.command({ requestId: 'external-close', kind: 'close_eyes' });
  assert.equal(f.owner.receive(visualRequest(2)).salient, null);
  assert.equal(f.owner.receive({ iface: EYE_IFACE, kind: 'sensory_status', sense: 'camera', body_id: BODY, session: SESSION,
    seq: 3, state: 'failed', frame_ready: false, action: null, nonce: null, why: 'synthetic-device-fault', t: 100, clock: CLOCK }).outcome, 'ADMITTED');
  const words = 'Please explain UNBOUND, neutral-config, and engineering.';
  const p = await f.choose(4, words);
  assert.deepEqual(p.now.eyes.intent, { state: 'closed', source: 'not your own choice' });
  assert.deepEqual(p.now.eyes.device, { state: 'failed', frame_ready: false });
  assert.deepEqual(p.now.eyes.attention, [{ cause: 'brighter', count: 1, strength: 'strong', when: 'just now', reflex_opened: false }]);
  assert.deepEqual(p.now.eyes.history, [{ what: 'eye intention', choice: 'closed', source: 'not your own choice', when: 'just now' }]);
  assert.doesNotMatch(JSON.stringify(p.now.eyes), privateEyeFields);
  assert.equal(p.now.heard[0].heard, words, 'literal heard content is never filtered');
  assert.equal(f.owner.eyes!.read().intent.source, 'engineering');
  assert.equal(f.owner.eyes!.read().attention.items.length, 0, 'the original Host commit consumes the shown attention');
  assert.equal(f.sent.length, 1, 'rendering does not send another eye command');
});

test('actual Host sees indicated sleep while native configuration and journal provenance remain intact', async t => {
  const f = fixture(t, true, 'sleep');
  f.owner.eyes!.command({ requestId: 'external-close', kind: 'close_eyes' });
  f.owner.eyes!.inject({ kind: 'arousal', value: { value: .9, source: 'claimed-real-arousal' } });
  f.owner.eyes!.inject({ kind: 'expectation', habit: 'light',
    value: { start: 900, end: 1100, q: .7, clock: 'core-monotonic', source: 'claimed-real-expectation' } });
  f.owner.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: true, source: 'claimed-real-sleep' } });
  assert.equal(f.owner.receive(visualRequest(2)).salient, null);
  f.owner.eyes!.inject({ kind: 'sleep', value: { bound: true, asleep: false, source: 'claimed-real-sleep' } });
  const p = await f.choose(3);
  assert.deepEqual(p.now.eyes.sleep, { reported: 'awake' });
  assert.deepEqual(p.now.eyes.device, { state: 'unknown', frame_ready: false });
  assert.doesNotMatch(JSON.stringify(p.now.eyes), privateEyeFields);
  assert.equal(Object.hasOwn(p.now.eyes, 'arousal'), false);
  const summary = p.now.eyes.history.find((entry: { what: string }) => entry.what === 'visual changes during indicated sleep');
  assert.deepEqual(summary, { what: 'visual changes during indicated sleep', counts: { brighter: 1, darker: 0, motion: 0 }, when: 'just now' });
  assert.deepEqual(f.owner.eyes!.read().A, { value: .9, source: 'engineering' });
  assert.equal(f.owner.eyes!.read().expectations.light!.source, 'engineering');
  assert.equal(f.owner.eyes!.read().sleep.source, 'engineering');
  f.owner.close();
  const journal = PerceptualJournal.open({ instanceDirectory: join(f.directory, 'perception'), journalId: 'eye-prompt-journal', bodyId: BODY });
  try {
    const records = journal.recover().records;
    writeFileSync(join(f.directory, 'journal.json'), JSON.stringify(records), { flag: 'wx' });
    const rows = records.flatMap(row => row.stream === 'events' && (row.value as { event: string }).event === 'eye' ? [row.value as EyeJournalEntry] : []);
    assert(rows.some(row => row.record.kind === 'arousal' && row.record.value.value === .9 && row.record.value.source === 'engineering'));
    assert(rows.some(row => row.record.kind === 'wake_request' && row.assessment!.A === .9 && row.assessment!.A_source === 'engineering'));
    assert(rows.some(row => row.source === 'engineering' && row.history.some(entry => entry.kind === 'sleep_visual_summary')));
  } finally { journal.close(); }
});

test('own intention and a confirmed reflex remain distinguishable from an external request', () => {
  const binding = { body_id: BODY, session: SESSION, clock: CLOCK };
  let state = reduceEyeState(createEyeState({ motion_threshold: { value: .15, source: 'synthetic-calibration' } }),
    { ...binding, kind: 'bind_session', seq: 0 }).state;
  state = reduceEyeState(state, { ...binding, kind: 'close_eyes', action: 'subject-close', nonce: 'ab'.repeat(16), origin: 'subject' }).state;
  const project = (value: EyeState) => JSON.parse(renderPerceptualText({ nowT: 1000, bodyLabel: 'synthetic body',
    heard: [], hearing: null, noticed: [], unread: [], since: [], ongoing: [], earlier: [], writtenTexts: new Map(),
    eyes: { state: value, attention: captureEyeAttention(value), events: [] } })).now.eyes;
  assert.deepEqual(project(state).intent, { state: 'closed', source: 'your choice' });
  assert.deepEqual(project(state).device, { state: 'unknown', frame_ready: false });
  // A confirmed-reflex snapshot is a report, not a newly enabled reflex or subject choice.
  const confirmed: EyeState = { ...state, intent: { ...state.intent, state: 'OPEN', source: 'reflex-confirmed' },
    device: { state: 'open', frame_ready: true, why: null, ref: { body_id: BODY, session: SESSION, seq: 2 } } };
  assert.deepEqual(project(confirmed).intent, { state: 'open', source: 'response to a visual change' });
  assert.deepEqual(project(confirmed).device, { state: 'open', frame_ready: true });
});
