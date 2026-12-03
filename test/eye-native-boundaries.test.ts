import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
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
import { decodeEdgeRecord, EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord } from '../src/edge-percept-contract.ts';
import type { EyeWakeRequest } from '../src/eye-state.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { captureNativePerceptualLink, createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

// Independent vertical contracts, not a repeat of eye-state helper arithmetic.
// Real ingress/journal/driver/Host are used with fresh synthetic storage and a
// scripted RawTextPort. This is neither model quality nor device acceptance.
const BODY = 'eye-boundary-body', SESSION = 'eye-boundary-session', CLOCK = 'eye-boundary-clock';
const EYE_IFACE = 'edge-perception/0.4' as const;
const JOURNAL = 'eye-native-boundaries';
const identity = { tenantId: 'eye-synthetic-tenant', subjectId: 'eye-synthetic-subject',
  personaId: 'eye-synthetic-persona', relationshipId: 'eye-synthetic-relationship' };
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const slots = () => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
const silent: DecisionV5 = { version: 5,
  z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SILENT' ? 4 : -4])) as DecisionV5['z'], payloads: {} };
const eyeRefs = (owner: PerceptualCycle) => owner.eyes!.read().attention.coveredRefs.map(ref => ref.seq);

function openCycle(directory: string, sent: EffectorCommand[], unknownSend = false) {
  const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000);
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: JOURNAL,
    body: { body_id: BODY, label: 'synthetic body' }, clock: wall.sample, monotonic: mono.sample, observationVersion: 'V2',
    eyes: { clock: CLOCK, motion_threshold: { value: .15, source: 'edge-eyelid/MOTION_THRESHOLD' } },
    send: command => { sent.push(command); if (unknownSend) throw new Error('SYNTHETIC_REPLY_LOST'); return 'handed_over'; } };
  return { owner: createPerceptualCycle(options), options, wall, mono };
}
function fixture(t: TestContext, unknownSend = false) {
  const directory = mkdtempSync(join(tmpdir(), 'eye-native-boundaries-'));
  assert(!directory.toLowerCase().includes('onedrive'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const sent: EffectorCommand[] = [], opened = openCycle(directory, sent, unknownSend);
  t.after(() => opened.owner.close());
  const connect = () => opened.owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY,
    session: SESSION, seq: 1, nonce: opened.owner.probe().nonce, clocks: { [CLOCK]: 100 } });
  return { ...opened, directory, sent, connect };
}
function closeEyes(owner: PerceptualCycle, requestId = 'engineering-close') {
  return owner.eyes!.command({ requestId, kind: 'close_eyes' });
}
function wake(owner: PerceptualCycle, seq: number, patch: Partial<EyeWakeRequest> = {}) {
  const command = owner.eyes!.read().command;
  const closing = command?.kind === 'close_eyes' ? command : null;
  return { iface: EYE_IFACE, kind: 'wake_request' as const, sense: 'camera' as const, body_id: BODY, session: SESSION, seq,
    cause: 'brighter' as const, magnitude: 3 * Math.LN2, suddenness: 1, late: false, repeats: 0,
    self_caused: false, self_caused_by: null, close_action: closing?.action ?? null, close_nonce: closing?.nonce ?? null,
    t: 99, t_evaluated: 100, t_reported: 100, clock: CLOCK, reflex: null, ...patch };
}
function heard(seq: number, content = 'Synthetic heard trigger'): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic-labels', calib: { asr: 'synthetic-calibration' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content, confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 },
    retain: 'text', self_output: false, raw_ref: null };
}
function recover(directory: string) {
  const journal = PerceptualJournal.openOrCreate({ instanceDirectory: directory, journalId: JOURNAL, bodyId: BODY });
  try { return journal.recover().records; } finally { journal.close(); }
}
function preserveJournal(directory: string) {
  const records = recover(directory);
  writeFileSync(join(directory, 'independent-journal.json'), JSON.stringify(records, null, 2));
  return records;
}
async function until(predicate: () => boolean) {
  const deadline = performance.now() + 5000;
  while (!predicate()) { assert(performance.now() < deadline, 'SYNTHETIC_CONDITION_TIMEOUT'); await new Promise<void>(resolve => setImmediate(resolve)); }
}

function nativeHost(t: TestContext, owner: PerceptualCycle, maxInputTokens = 8192) {
  const directory = mkdtempSync(join(tmpdir(), 'eye-native-host-'));
  t.diagnostic('RETAINED_SYNTHETIC_HOST: ' + directory);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'eye-test-authority', custodyDomain: 'eye-test-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'eye-test-vault', identity: 'eye-test-instance',
    storageDomain: 'eye-test-storage', authority, keys: generateKeySet() }, 4, { clock: { wall: wall.read, monotonic: mono.read } });
  const scope = vault.store.ensureScope(identity), run = vault.store.beginRun(vault.store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  type Request = Parameters<RawTextPort['generate']>[0];
  const calls: Request[] = [], releases: Array<() => void> = [];
  const steps: Array<(request: Request) => Promise<string>> = [];
  const raw: RawTextPort = Object.freeze({ generate(request: Request) {
    calls.push(request);
    if (!request.validateBeforeSend()) return Promise.reject(new Error('SYNTHETIC_RAW_GATE_FAILED'));
    const step = steps.shift();
    return step ? step(request) : Promise.reject(new Error('UNEXPECTED_SYNTHETIC_RAW'));
  } });
  const answer = () => steps.push(() => Promise.resolve(JSON.stringify(silent)));
  const hold = () => {
    let release = () => {};
    steps.push(() => new Promise(resolve => { release = () => resolve(JSON.stringify(silent)); releases.push(release); }));
    return () => release();
  };
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: 4, hourly: 4, daily: 4 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://eye-boundary.synthetic.invalid',
    sender: { id: 'eye-sender', displayName: 'Synthetic' }, channel: { id: 'eye-channel', displayName: 'Synthetic' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'eye-test-self', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity, service,
    route: { lease: 'eye-test-route', senderId: 'eye-sender', channelId: 'eye-channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 5000, clock: mono.read,
    cognitiveCycle: { context: { strategy: 'structured', maxInputTokens, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-message-count-not-tokenizer', countMessages: messages => messages.length },
      self: () => self.context({ kind: 'identity' }), perception: owner.port,
      diagnostics: { version: 'V2', maxBytes: 131072 },
      decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ modulation, initiative: false }) } } });
  const all = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
  const idFor = (prefix: string) => {
    for (let n = 0; n < 4096; n++) {
      const id = prefix + n, seed = createHash('sha256').update(JSON.stringify([11, run, id])).digest().readUInt32BE(0);
      if (selectDecision({ decision: projectDecisionV5(silent), mask: all, modulation, initiative: false, seed,
        parameters: MODEL_ONLY_DECISION_POLICY }).selected?.option === 'SILENT') return id;
    }
    throw new Error('SYNTHETIC_SILENT_SEED_NOT_FOUND');
  };
  t.after(() => { for (const release of releases) release(); host.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  return { host, vault, calls, answer, hold, idFor, directory };
}
function rawPercept(call: Parameters<RawTextPort['generate']>[0]) {
  const objects = call.messages.map(message => {
    const content = message.content;
    assert.ok(typeof content === 'string');
    try { return JSON.parse(content); } catch { return null; }
  });
  const percept = objects.find(value => value?.now && Array.isArray(value.earlier));
  assert(percept, 'ORIGINAL_HOST_PERCEPTION_NOT_DELIVERED');
  return percept;
}

// A true fresh Node process: imports and native owners are recreated, no RAM state
// or clock anchor is sent by the parent. Paths refer only to this test's own data.
if (process.argv[2] === '--eye-recovery-child') {
  const directory = process.argv[3]!;
  const sent: EffectorCommand[] = [], { owner } = openCycle(directory, sent);
  try {
    const before = owner.eyes!.read(), snapshot = owner.port.capture();
    const duplicate = closeEyes(owner, 'unknown-close');
    assert.throws(() => owner.eyes!.command({ requestId: 'no-anchor-open', kind: 'open_eyes' }));
    const beforeEcho = { view: before, outputAvailable: snapshot.outputAvailable,
      link: captureNativePerceptualLink(owner.port), duplicate, sent: sent.length };
    const probe = owner.probe();
    const echo = owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION,
      seq: 10, nonce: probe.nonce, clocks: { [CLOCK]: 100 } });
    const afterEcho = { outcome: echo.outcome, linked: captureNativePerceptualLink(owner.port) !== null,
      sent: sent.length, intent: owner.eyes!.read().intent, attention: owner.eyes!.read().attention };
    const next = owner.receive(wake(owner, 11));
    const afterNew = { outcome: next.outcome, attention: owner.eyes!.read().attention, sent: sent.length };
    process.stdout.write(JSON.stringify({ beforeEcho, afterEcho, afterNew }));
  } finally { owner.close(); }
} else {
  test('native shared ingress keeps out-of-order eyes and rejects cross-kind seq conflicts', t => {
    const f = fixture(t); assert.equal(f.connect().outcome, 'ADMITTED'); closeEyes(f.owner);
    assert.equal(EDGE_IFACE, 'edge-perception/0.3');
    const first = wake(f.owner, 3), late = wake(f.owner, 2, { t: 98, t_evaluated: 99, t_reported: 100, late: true });
    assert.equal(decodeEdgeRecord(first).kind, 'wake_request');
    assert.throws(() => decodeEdgeRecord({ ...first, iface: EDGE_IFACE }));
    assert.throws(() => decodeEdgeRecord({ ...heard(4), iface: EYE_IFACE }));
    assert.deepEqual(f.owner.receive(first), { outcome: 'ADMITTED', code: null, salient: null });
    assert.deepEqual(f.owner.receive(late), { outcome: 'ADMITTED', code: null, salient: null });
    assert.deepEqual(eyeRefs(f.owner), [3, 2]);
    assert.equal(f.owner.receive(late).outcome, 'DUPLICATE');
    const conflict = f.owner.receive(heard(2));
    assert.equal(conflict.outcome, 'REFUSED'); assert.equal(conflict.code, 'SEQ_CONFLICT');
    assert.deepEqual(eyeRefs(f.owner), [3, 2]);
    assert.equal(f.owner.eyes!.read().ingressMaxSeq, 3);
    f.owner.close();
    const rows = preserveJournal(f.directory).filter(row => row.stream === 'events')
      .map(row => row.value as { event: string; record?: { kind: string; seq?: number }; pulse?: unknown });
    const eyeRequests = rows.filter(row => row.event === 'eye' && row.record?.kind === 'wake_request');
    assert.deepEqual(eyeRequests.map(row => row.record!.seq), [3, 2]);
    assert.equal(eyeRequests.filter(row => row.pulse !== null && row.pulse !== undefined).length, 2);
  });

  test('eyes open no opportunity; a heard-triggered real Host consumes only its captured attention once', { timeout: 15000 }, async t => {
    const e = fixture(t); assert.equal(e.connect().outcome, 'ADMITTED'); closeEyes(e.owner);
    const f = nativeHost(t, e.owner), ids = [f.idFor('heard-one-'), f.idFor('heard-two-')];
    let selections = 0, roots = 0;
    const results: Awaited<ReturnType<typeof f.host.considerCognitive>>[] = [], errors: unknown[] = [];
    const driver = createPerceptualDriver({ perception: e.owner,
      host: { considerCognitive: request => f.host.considerCognitive({ ...request, requestId: ids[roots++]! }) },
      select: () => { selections++; return f.host.select(slots()); }, close: () => f.host.close() },
      { onResult: (_id, result) => results.push(result), onError: error => errors.push(error) });
    t.after(() => driver.close());
    const initial = wake(e.owner, 2);
    assert.equal(driver.receive(initial).salient, null); await driver.idle();
    assert.equal(roots, 0); assert.equal(selections, 0); assert.equal(f.calls.length, 0); assert.equal(f.vault.reserved, 0);
    const release = f.hold();
    assert.equal(driver.receive(heard(3)).salient, 'heard'); await until(() => f.calls.length === 1);
    assert.deepEqual(eyeRefs(e.owner), [2], 'capture must not consume before a successful Host commit');
    const incoming = wake(e.owner, 4, { cause: 'motion', magnitude: .3 });
    assert.equal(driver.receive(incoming).salient, null);
    release(); await driver.idle();
    assert.deepEqual(errors, []); assert.equal(results.length, 1);
    assert.equal(results[0]!.kind, 'SELECTED'); assert.equal(roots, 1); assert.equal(f.calls.length, 1);
    assert.deepEqual(rawPercept(f.calls[0]!).now.eyes.attention.map((item: { cause: string }) => item.cause), ['brighter']);
    assert.deepEqual(eyeRefs(e.owner), [4], 'arrival after capture cannot be consumed by the earlier commit');
    const firstCommit = readNativePerceptualCommit(e.owner.port, ids[0]!); assert(firstCommit);
    f.answer(); assert.equal(driver.receive(heard(5, 'Synthetic next heard trigger')).salient, 'heard'); await driver.idle();
    assert.equal(results[1]!.kind, 'SELECTED'); assert.equal(roots, 2); assert.equal(selections, 2);
    assert.equal(f.calls.length, 2); assert.equal(f.vault.reserved, 2);
    assert.deepEqual(rawPercept(f.calls[1]!).now.eyes.attention.map((item: { cause: string }) => item.cause), ['motion']);
    assert.deepEqual(eyeRefs(e.owner), []);
    assert.equal(driver.receive(incoming).outcome, 'DUPLICATE'); await driver.idle();
    assert.equal(roots, 2); assert.equal(f.calls.length, 2); assert.deepEqual(eyeRefs(e.owner), []);
    const current = e.owner.port.capture();
    e.owner.port.commit({ requestId: ids[0]!, snapshot: current, action: null, validateBeforeSend: () => true });
    assert.deepEqual(readNativePerceptualCommit(e.owner.port, ids[0]!), firstCommit);
    writeFileSync(join(f.directory, 'independent-raw-messages.json'), JSON.stringify(f.calls.map(call => call.messages), null, 2));
    await driver.close(); preserveJournal(e.directory);
  });

  test('required-context budget refusal and an uncommitted capture keep all pending eyes', { timeout: 15000 }, async t => {
    const e = fixture(t); assert.equal(e.connect().outcome, 'ADMITTED'); closeEyes(e.owner);
    assert.equal(e.owner.receive(wake(e.owner, 2)).outcome, 'ADMITTED');
    const abandoned = e.owner.port.capture();
    assert.deepEqual(eyeRefs(e.owner), [2]);
    assert.throws(() => e.owner.port.commit({ requestId: 'fabricated-snapshot', snapshot: { ...abandoned },
      action: null, validateBeforeSend: () => true }), /PERCEPTUAL_SNAPSHOT_STALE/);
    assert.equal(readNativePerceptualCommit(e.owner.port, 'fabricated-snapshot'), null);
    const f = nativeHost(t, e.owner, 1), requestId = 'required-context-too-large';
    const result = await f.host.considerCognitive({ requestId, selection: f.host.select(slots()) });
    assert.notEqual(result.kind, 'SELECTED'); assert.equal(f.calls.length, 0);
    assert.equal(readNativePerceptualCommit(e.owner.port, requestId), null);
    assert.deepEqual(eyeRefs(e.owner), [2]);
    assert.equal(e.sent.length, 1, 'only the explicit prior close command was sent');
    // There is no partial-eye truncation API: the complete percept is required.
    // This tests the reachable pre-Raw refusal, not a fabricated truncation path.
    writeFileSync(join(f.directory, 'independent-budget-result.json'), JSON.stringify(result, null, 2));
  });

  test('engineering command once rows neither resend UNKNOWN nor claim unrelated perceptual covers', t => {
    const f = fixture(t, true); assert.equal(f.connect().outcome, 'ADMITTED');
    assert.equal(f.owner.receive(heard(2, 'Unconsumed heard before eye command')).outcome, 'ADMITTED');
    const close = closeEyes(f.owner, 'same-command');
    assert.equal(close.commands[0]!.kind, 'CLOSE_EYES'); assert.equal(close.commands[0]!.state, 'UNKNOWN');
    const cut = readNativePerceptualCommit(f.owner.port, 'same-command'); assert(cut);
    assert.deepEqual(cut.covers, { history: [0, 0], events: [0, 0] });
    assert.equal(f.owner.receive(wake(f.owner, 3)).outcome, 'ADMITTED');
    const duplicate = f.owner.eyes!.command({ requestId: 'same-command', kind: 'open_eyes' });
    assert.deepEqual(duplicate, close); assert.equal(f.sent.length, 1); assert.equal(f.owner.eyes!.read().intent.state, 'CLOSED');
    assert.equal(JSON.parse(f.owner.port.capture().text).now.heard[0].heard, 'Unconsumed heard before eye command');
    assert.deepEqual(eyeRefs(f.owner), [3]);
    const opened = f.owner.eyes!.command({ requestId: 'second-command', kind: 'open_eyes' });
    assert.equal(opened.commands[0]!.kind, 'OPEN_EYES'); assert.equal(opened.commands[0]!.state, 'UNKNOWN');
    assert.equal(f.owner.eyes!.read().intent.state, 'OPEN'); assert.equal(f.sent.length, 2);
    assert.deepEqual(readNativePerceptualCommit(f.owner.port, 'second-command')!.covers, { history: [0, 0], events: [0, 0] });
    assert.deepEqual(eyeRefs(f.owner), [3]);
    const captured = f.owner.port.capture();
    f.owner.port.commit({ requestId: 'actual-covered-choice', snapshot: captured, action: null, validateBeforeSend: () => true });
    assert.deepEqual(eyeRefs(f.owner), []); assert.equal(JSON.parse(f.owner.port.capture().text).now.heard, undefined);
    assert.deepEqual(closeEyes(f.owner, 'same-command'), close); assert.equal(f.sent.length, 2);
    assert.equal(f.owner.eyes!.read().intent.state, 'OPEN', 'replaying old close cannot undo later intent');
    f.owner.close(); preserveJournal(f.directory);
  });

  test('cold journal recovery preserves intent and attention, not the old anchor or send authority', t => {
    const f = fixture(t, true); assert.equal(f.connect().outcome, 'ADMITTED');
    const sent = closeEyes(f.owner, 'unknown-close'); assert.equal(sent.commands[0]!.state, 'UNKNOWN');
    assert.deepEqual(f.owner.eyes!.read().sleep, { bound: false, source: 'UNBOUND' });
    assert.equal(f.owner.eyes!.read().A.value, .5);
    f.owner.eyes!.inject({ kind: 'arousal', value: { value: .9, source: 'engineering' } });
    f.owner.eyes!.inject({ kind: 'expectation', habit: 'light', value: {
      start: 990, end: 1010, q: .8, clock: 'core-monotonic', source: 'engineering' } });
    assert.equal(f.owner.receive(wake(f.owner, 2)).outcome, 'ADMITTED');
    const before = f.owner.eyes!.read();
    assert.equal(before.A.value, .9); assert.equal(before.A.source, 'engineering');
    assert(Math.abs(before.attention.items[0]!.max_strength - .2) < 1e-12);
    assert(captureNativePerceptualLink(f.owner.port));
    f.owner.close();
    const original = preserveJournal(f.directory);
    type EyeRow = { event: string; record?: { kind: string; seq?: number }; pulse?: unknown;
      assessment?: { q: number; q_source: string; A: number; A_source: string; s: number } };
    const requestRows = (rows: ReturnType<typeof recover>) => rows.filter(row => row.stream === 'events')
      .map(row => row.value as EyeRow).filter(row => row.event === 'eye' && row.record?.kind === 'wake_request');
    const originalRequest = requestRows(original)[0]!;
    assert.equal(originalRequest.assessment!.q, .8); assert.equal(originalRequest.assessment!.q_source, 'engineering');
    assert.equal(originalRequest.assessment!.A, .9); assert.equal(originalRequest.assessment!.A_source, 'engineering');
    const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), '--eye-recovery-child', f.directory],
      { encoding: 'utf8', timeout: 15000, maxBuffer: 1024 * 1024, windowsHide: true, env: { ...process.env } });
    writeFileSync(join(f.directory, 'independent-child-stdout.json'), child.stdout ?? '');
    writeFileSync(join(f.directory, 'independent-child-stderr.txt'), child.stderr ?? '');
    writeFileSync(join(f.directory, 'independent-child-exit.json'), JSON.stringify({ status: child.status, signal: child.signal,
      errorCode: (child.error as NodeJS.ErrnoException | undefined)?.code ?? null }));
    assert.equal(child.status, 0, child.stderr); assert.equal(child.signal, null);
    const result = JSON.parse(child.stdout);
    assert.deepEqual(result.beforeEcho.view.intent, before.intent);
    assert.deepEqual(result.beforeEcho.view.attention, before.attention);
    assert.equal(result.beforeEcho.view.expectations.light, null, 'old Core monotonic q window cannot survive a process restart');
    assert.equal(result.beforeEcho.outputAvailable, false); assert.equal(result.beforeEcho.link, null);
    assert.equal(result.beforeEcho.duplicate.commands[0].state, 'UNKNOWN'); assert.equal(result.beforeEcho.sent, 0);
    assert.equal(result.afterEcho.outcome, 'ADMITTED'); assert.equal(result.afterEcho.linked, true); assert.equal(result.afterEcho.sent, 0);
    assert.deepEqual(result.afterEcho.intent, before.intent); assert.deepEqual(result.afterEcho.attention, before.attention);
    assert.equal(result.afterNew.outcome, 'ADMITTED'); assert.equal(result.afterNew.sent, 0);
    assert.equal(f.sent.length, 1);
    const requests = requestRows(preserveJournal(f.directory));
    assert.equal(requests.length, 2, 'recovery must not append a replayed request or pulse');
    assert.deepEqual(requests[0], originalRequest, 'old q/A/strength evidence must not be recomputed under cold defaults');
    assert.equal(requests[1]!.assessment!.q, 0); assert.equal(requests[1]!.assessment!.q_source, 'UNBOUND');
    assert.equal(requests[1]!.assessment!.s, 1, 'the same numeric time in the new process cannot reuse the old q window');
  });
}
