import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { LIVE_NETWORK_FORMAT, loadLiveNetwork } from '../src/affect-live-network.ts';
import type { LiveNetworkWeights } from '../src/affect-live-network.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionModulation } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { CognitiveCycleConfig, CognitiveDecisionTrace } from '../src/cognitive-cycle-runtime.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import { createRawTextHttpPort } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

// Native Host, Raw HTTP codec, SQLite authority/vault/journal. Only the HTTP reply,
// memory sample and message counter are synthetic; no model, tokenizer or device acceptance.
// This file deliberately does not call readLiveNetwork/settleLiveNetwork or the native consume helper.
const BODY = 'network-host-synthetic-body', SESSION = 'network-host-synthetic-session';
const CLOCK = 'network-host-synthetic-clock', JOURNAL = 'network-host-synthetic-journal';
const neutral: DecisionModulation = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5,
  restBias: .5, verbosity: .5, riskAversion: .5 });
const legacy: DecisionModulation = Object.freeze({ explorationTemperature: .6, proactiveThreshold: .4,
  restBias: .45, verbosity: .8, riskAversion: .35 });
const parameters = Object.freeze({ ...FIXED_DECISION_POLICY, selection: 'top' as const });
const slots = () => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
function heard(seq: number): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'SYNTHETIC_ADDRESSED_INPUT', confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null };
}
function wire(mode: 'contrast' | 'silent' | 'speak' = 'contrast'): DecisionV5 {
  const z = Object.fromEntries(DECISION_OPTIONS.map(option => [option, -4])) as Record<typeof DECISION_OPTIONS[number], number>;
  z.SILENT = mode === 'silent' ? 4 : mode === 'speak' ? -4 : 0;
  z.SPEAK = mode === 'speak' ? 4 : mode === 'silent' ? -4 : .02;
  // These unavailable payloads deliberately outrank both eligible alternatives.
  // The neutral counterfactual must use the Host's effective mask, not an all-true mask.
  z.ACT = 4; z.RECALL = 3;
  return { version: 5, z, payloads: { SPEAK: { mode: 'SAY', say: 'SYNTHETIC_NETWORK_REPLY' },
    ACT: { action: 'READ', item: 't999' }, RECALL: { query: 'synthetic unavailable recall' } } };
}
function weights(): LiveNetworkWeights {
  // H=1, r=z=1/2, n=tanh(addressed). Only the pressure head has weight 2.
  // All stored values are exactly representable f32. This is an analytic fixture,
  // not learned weights or a replacement implementation of the 20-dimensional encoder.
  const wih = Array<number>(60).fill(0); wih[40] = 1;
  const values = [...wih, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1_800_000, 0, 2, 0, 0, 0, 0];
  const bytes = Buffer.alloc(values.length * 4);
  values.forEach((value, index) => bytes.writeFloatLE(value, index * 4));
  const sha256 = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetwork({ format: LIVE_NETWORK_FORMAT, hidden: 1, inputs: 20, weightsSha256: sha256 }, bytes, sha256);
}
function expectedAfterAddressed(count: number): DecisionModulation {
  // Same-time inputs: h_k=tanh(1)*(1-2^-k), excess_pressure=tanh(h_k).
  const hidden = Math.tanh(1) * (1 - 2 ** -count);
  return { ...neutral, verbosity: .5 - .2 * Math.tanh(hidden) };
}
function modulationEqual(actual: DecisionModulation, expected: DecisionModulation): void {
  for (const key of Object.keys(expected) as (keyof DecisionModulation)[])
    assert(Math.abs(actual[key] - expected[key]) < 1e-12, `${key}: ${actual[key]} != ${expected[key]}`);
}
function trace(result: CognitiveCycleResult): CognitiveDecisionTrace {
  const decision = result.observation?.diagnostic?.decision;
  assert(decision, JSON.stringify(result)); return decision;
}
function affect(result: CognitiveCycleResult) {
  const value = trace(result).affect; assert(value, 'network-only decision diagnostic missing'); return value;
}
function selected(result: CognitiveCycleResult, option: 'SPEAK' | 'SILENT'): void {
  assert.equal(result.kind, 'SELECTED', JSON.stringify(result));
  assert.equal(result.observation?.selectedOption, option);
}
function checkNeutral(result: CognitiveCycleResult, decision: DecisionV5): void {
  const actual = trace(result);
  assert.equal(actual.mask.ACT, false); assert.equal(actual.mask.RECALL, false);
  const expected = selectDecision({ decision: projectDecisionV5(decision), mask: actual.mask,
    modulation: neutral, initiative: actual.initiative, seed: actual.seed, parameters,
    ...(actual.opportunityUtilities === null ? {} : { opportunityUtilities: actual.opportunityUtilities }) });
  assert.equal(affect(result).neutralChoice, expected.selected?.option ?? null);
  assert.equal(expected.selected?.option, decision.z.SILENT === 4 ? 'SILENT' : 'SPEAK');
}
type AffectConfig = { mode: 'off' } | { mode: 'network'; weights: LiveNetworkWeights | null };
type Hooks = { self: (() => void) | null; countFailure: boolean;
  reply: () => string | Promise<string>; sendFailure: boolean };
type OpenOptions = { affect?: AffectConfig; directory?: string };
function open(root: string, options: OpenOptions = {}) {
  const directory = options.directory ?? join(root, 'perception'); mkdirSync(directory, { recursive: true });
  const posts: string[] = [], results: CognitiveCycleResult[] = [], sent: EffectorCommand[] = [];
  const hooks: Hooks = { self: null, countFailure: false, reply: () => JSON.stringify(wire()), sendFailure: false };
  const observations = { policyReads: 0, perceptionClockReads: 0 };
  const edgeWall = createManualLiveChoiceClock(1000, () => observations.perceptionClockReads++);
  const edgeMono = createManualLiveChoiceClock(1000, () => observations.perceptionClockReads++);
  const perception = createPerceptualCycle({ instanceDirectory: directory, journalId: JOURNAL,
    body: { body_id: BODY, label: 'Synthetic body' }, observationVersion: 'V2', clock: edgeWall.sample, monotonic: edgeMono.sample,
    ...(options.affect?.mode === 'network' ? { affectNetwork: true as const } : {}),
    send(command) { sent.push(command); if (hooks.sendFailure) throw new Error('SYNTHETIC_SEND_UNKNOWN'); return 'handed_over'; } });
  const wall = createManualLiveChoiceClock(100000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic-instance',
    storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: mono.read } });
  const identity = { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
  const scope = vault.store.ensureScope(identity), ticket = vault.store.beginRun(vault.store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const raw = createRawTextHttpPort({ endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions',
    model: 'synthetic-uncontacted', maxRequestBytes: 32768, maxTokens: 256,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    { fetch: (async (_url, init) => {
      posts.push(String(init?.body));
      const content = await hooks.reply();
      return new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }] }),
        { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://synthetic.invalid', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
    channel: { id: 'synthetic-channel', displayName: 'Synthetic' }, clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
  const cognitiveCycle: CognitiveCycleConfig = {
    context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-message-count-not-tokenizer', countMessages(messages) {
        if (hooks.countFailure) throw new Error('SYNTHETIC_COUNT_FAILURE'); return messages.length;
      } },
    self: () => { hooks.self?.(); return self.context({ kind: 'identity' }); },
    perception: perception.port, diagnostics: { version: 'V2', maxBytes: 131072 },
    decision: { parameters, seed: 11, ...(options.affect === undefined ? {} : { affect: options.affect }),
      read: () => { observations.policyReads++; return { modulation: legacy, initiative: false }; } },
  };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run: ticket, identity, service,
    route: { lease: 'synthetic-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 5000, clock: mono.read, cognitiveCycle });
  let closed = false;
  const close = () => {
    if (closed) return; closed = true;
    try { writeFileSync(join(root, 'host-evidence.json'), JSON.stringify({ posts, results, sent, observations, reserved: vault.reserved }, null, 2)); }
    finally { host.close(); perception.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); }
  };
  return { root, directory, perception, host, vault, hooks, posts, sent, observations, close,
    connect: (seq = 1) => perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq,
      nonce: perception.probe().nonce, clocks: { [CLOCK]: 100 } }),
    async run(requestId: string, selection = host.select(slots())) {
      const result = await host.considerCognitive({ requestId, selection });
      results.push(result); return result;
    } };
}
function fixture(t: TestContext, options: OpenOptions = {}) {
  const root = mkdtempSync(join(tmpdir(), 'affect-network-host-')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const f = open(root, options); t.after(f.close); return f;
}
function deferred<T>() {
  let resolve!: (value: T) => void; const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve };
}
async function bounded<T>(promise: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try { return await Promise.race([promise, new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error('SYNTHETIC_WAIT_TIMEOUT')), 5000); })]); }
  finally { if (timer !== undefined) clearTimeout(timer); }
}

// New Node process, same original perception journal, fresh synthetic Host authority.
// This tests journal recovery + runtime RAM reset, not CP1 key/weight file loading.
if (process.argv[2] === '--network-host-cold') {
  const root = process.argv[3]!, directory = process.argv[4]!;
  const f = open(root, { directory, affect: { mode: 'network', weights: weights() } });
  try {
    assert.equal(f.posts.length, 0); assert.equal(f.sent.length, 0);
    assert.equal(f.perception.receive(heard(3)).outcome, 'DUPLICATE');
    f.hooks.reply = () => JSON.stringify(wire('silent'));
    const old = await f.run('cold-old-history'); selected(old, 'SILENT');
    assert.equal(affect(old).eventCount, 0); modulationEqual(trace(old).modulation, neutral);
    assert.equal(affect(old).quietStreakBefore, 0);
    assert.equal(f.connect(10).outcome, 'ADMITTED');
    assert.equal(f.perception.receive(heard(11)).outcome, 'ADMITTED');
    f.hooks.reply = () => JSON.stringify(wire());
    const fresh = await f.run('cold-new-event'); selected(fresh, 'SILENT');
    assert.equal(affect(fresh).eventCount, 1); modulationEqual(trace(fresh).modulation, expectedAfterAddressed(1));
    assert.equal(affect(fresh).quietStreakBefore, 0); assert.equal(affect(fresh).quietStreakAfter, 1);
    assert.equal(f.posts.length, 2); assert.equal(f.vault.reserved, 2); assert.equal(f.sent.length, 0);
    writeFileSync(join(root, 'cold-result.json'), JSON.stringify({ pid: process.pid, old: trace(old), fresh: trace(fresh), posts: f.posts.length }, null, 2));
  } finally { f.close(); }
  process.exit(0);
}

test('default/off preserve full POST and legacy policy; network changes the same real Host selection with the actual mask', async t => {
  const absent = fixture(t), off = fixture(t, { affect: { mode: 'off' } });
  const w = weights(), active = fixture(t, { affect: { mode: 'network', weights: w } });
  const unavailable = fixture(t, { affect: { mode: 'network', weights: null } });
  const returned: CognitiveCycleResult[] = [];
  for (const f of [absent, off, active, unavailable]) {
    assert.equal(f.connect().outcome, 'ADMITTED'); assert.equal(f.perception.receive(heard(2)).outcome, 'ADMITTED');
    assert.equal(f.posts.length, 0, 'a native event must not open a model opportunity');
    returned.push(await f.run('same-host-request'));
    assert.equal(f.posts.length, 1); assert.equal(f.vault.reserved, 1);
  }
  const [a, o, n, missing] = returned as [CognitiveCycleResult, CognitiveCycleResult, CognitiveCycleResult, CognitiveCycleResult];
  selected(a, 'SPEAK'); selected(o, 'SPEAK'); selected(n, 'SILENT'); selected(missing, 'SPEAK');
  assert.deepEqual(absent.posts, off.posts); assert.deepEqual(absent.posts, active.posts); assert.deepEqual(absent.posts, unavailable.posts);
  assert.deepEqual(absent.observations, off.observations);
  for (const result of [a, o]) {
    assert(!Object.hasOwn(trace(result), 'affect')); assert.deepEqual(trace(result).modulation, legacy);
    const row = trace(result);
    assert.deepEqual(row.selection, selectDecision({ decision: projectDecisionV5(wire()), mask: row.mask,
      modulation: legacy, initiative: row.initiative, seed: row.seed, parameters,
      ...(row.opportunityUtilities === null ? {} : { opportunityUtilities: row.opportunityUtilities }) }));
  }
  assert.equal(affect(n).source, 'network'); assert.equal(affect(n).weightsSha256, w.sha256);
  assert.equal(affect(n).eventCount, 1); assert.equal(affect(n).asOfMs, 1_000_000);
  modulationEqual(trace(n).modulation, expectedAfterAddressed(1)); checkNeutral(n, wire());
  assert.equal(active.sent.length, 0); assert.equal(absent.sent.length, 1); assert.equal(off.sent.length, 1);
  assert.equal(affect(missing).source, 'neutral'); assert.equal(affect(missing).weightsSha256, null);
  modulationEqual(trace(missing).modulation, neutral); checkNeutral(missing, wire());
});

test('capture cut, busy, compilation rejection and UNKNOWN each preserve exactly-once native input consumption', async t => {
  const f = fixture(t, { affect: { mode: 'network', weights: weights() } });
  assert.equal(f.connect().outcome, 'ADMITTED'); assert.equal(f.perception.receive(heard(2)).outcome, 'ADMITTED');
  let injected = false;
  f.hooks.self = () => {
    if (injected) return; injected = true;
    assert.equal(f.perception.receive(heard(3)).outcome, 'ADMITTED');
    assert.equal(f.perception.receive(heard(3)).outcome, 'DUPLICATE');
  };
  const entered = deferred<void>(), release = deferred<string>();
  f.hooks.reply = () => { entered.resolve(); return release.promise; };
  // Issue the probe selection while idle; select() itself correctly rejects BUSY.
  const busySelection = f.host.select(slots());
  const running = f.run('held-first');
  let first!: CognitiveCycleResult;
  try {
    await bounded(entered.promise);
    const busy = await f.run('busy-no-admission', busySelection); assert.equal(busy.kind, 'NOT_STARTED');
    if (busy.kind === 'NOT_STARTED') assert.equal(busy.code, 'BUSY');
    assert.equal(f.posts.length, 1); assert.equal(f.vault.reserved, 1);
  } finally {
    release.resolve(JSON.stringify(wire()));
    first = await bounded(running); // Settle the owned call even when the BUSY assertion fails.
  }
  selected(first, 'SILENT');
  assert.equal(affect(first).eventCount, 1); modulationEqual(trace(first).modulation, expectedAfterAddressed(1));
  assert.equal(affect(first).quietStreakAfter, 1);
  f.hooks.reply = () => JSON.stringify(wire('silent'));
  const repeat = await f.run('held-first'); assert.equal(repeat.kind, 'NOT_STARTED');
  if (repeat.kind === 'NOT_STARTED') assert.equal(repeat.code, 'INTERACTION_TERMINATED');
  assert.equal(f.posts.length, 1);
  const second = await f.run('next-cut'); selected(second, 'SILENT');
  assert.equal(affect(second).eventCount, 1); modulationEqual(trace(second).modulation, expectedAfterAddressed(2));
  assert.equal(affect(second).quietStreakBefore, 1); assert.equal(affect(second).quietStreakAfter, 0);

  assert.equal(f.perception.receive(heard(4)).outcome, 'ADMITTED');
  f.hooks.countFailure = true;
  const compileFailure = await f.run('compile-refused'); assert.notEqual(compileFailure.kind, 'SELECTED');
  assert.equal(f.posts.length, 2); assert.equal(f.vault.reserved, 2);
  f.hooks.countFailure = false; f.hooks.reply = () => '{synthetic malformed decision';
  const decodeFailure = await f.run('decode-unknown'); assert.equal(decodeFailure.kind, 'UNKNOWN');
  assert.equal(f.posts.length, 3); assert.equal(f.vault.reserved, 3);
  const retry = await f.run('decode-unknown'); assert.equal(retry.kind, 'NOT_STARTED'); assert.equal(f.posts.length, 3);
  f.hooks.reply = () => JSON.stringify(wire('silent'));
  const after = await f.run('after-decode'); selected(after, 'SILENT');
  assert.equal(affect(after).eventCount, 0); modulationEqual(trace(after).modulation, expectedAfterAddressed(3));
  assert.equal(affect(after).quietStreakBefore, 0); assert.equal(affect(after).quietStreakAfter, 0);
  assert.equal(f.posts.length, 4); assert.equal(f.vault.reserved, 4); assert.equal(f.sent.length, 0);
});

test('quiet changes remain reports beyond three rounds; decode failure and UNKNOWN dispatch do not double settle', async t => {
  const f = fixture(t, { affect: { mode: 'network', weights: weights() } });
  assert.equal(f.connect().outcome, 'ADMITTED'); assert.equal(f.perception.receive(heard(2)).outcome, 'ADMITTED');
  const first = await f.run('quiet-one'); selected(first, 'SILENT');
  assert.equal(affect(first).quietStreakBefore, 0); assert.equal(affect(first).quietStreakAfter, 1);
  f.hooks.reply = () => '{synthetic decode failure';
  const invalid = await f.run('quiet-invalid'); assert.equal(invalid.kind, 'UNKNOWN');
  f.hooks.reply = () => JSON.stringify(wire());
  const second = await f.run('quiet-two'); selected(second, 'SILENT');
  assert.equal(affect(second).quietStreakBefore, 1); assert.equal(affect(second).quietStreakAfter, 2);
  const third = await f.run('quiet-three'); selected(third, 'SILENT');
  assert.equal(affect(third).source, 'network'); assert.equal(affect(third).quietStreakBefore, 2);
  assert.equal(affect(third).quietStreakAfter, 3); assert.equal(affect(third).activeStreakAfter, 0);
  assert.equal(affect(third).fallback, null);
  modulationEqual(trace(third).modulation, expectedAfterAddressed(1)); checkNeutral(third, wire());
  const fourth = await f.run('after-three'); selected(fourth, 'SILENT');
  assert.equal(affect(fourth).source, 'network'); modulationEqual(trace(fourth).modulation, expectedAfterAddressed(1));
  assert.equal(affect(fourth).quietStreakAfter, 4); assert.equal(affect(fourth).fallback, null);
  assert.equal(f.perception.receive(heard(3)).outcome, 'ADMITTED');
  const stillLive = await f.run('still-live-after-new-event'); selected(stillLive, 'SILENT');
  assert.equal(affect(stillLive).source, 'network'); modulationEqual(trace(stillLive).modulation, expectedAfterAddressed(2));
  assert.equal(affect(stillLive).quietStreakAfter, 5); assert.equal(affect(stillLive).fallback, null);
  assert.equal(f.posts.length, 6); assert.equal(f.vault.reserved, 6);

  const u = fixture(t, { affect: { mode: 'network', weights: weights() } });
  assert.equal(u.connect().outcome, 'ADMITTED'); assert.equal(u.perception.receive(heard(2)).outcome, 'ADMITTED');
  const prior = await u.run('before-unknown-send'); selected(prior, 'SILENT'); assert.equal(affect(prior).quietStreakAfter, 1);
  u.hooks.reply = () => JSON.stringify(wire('speak')); u.hooks.sendFailure = true;
  const uncertain = await u.run('unknown-send'); selected(uncertain, 'SPEAK');
  assert.equal(uncertain.perception?.commands.length, 1);
  assert.equal(uncertain.perception?.commands[0]?.state, 'UNKNOWN'); assert.equal(u.sent.length, 1);
  assert.equal(affect(uncertain).quietStreakBefore, 1); assert.equal(affect(uncertain).quietStreakAfter, 0);
  const repeated = await u.run('unknown-send'); assert.equal(repeated.kind, 'NOT_STARTED'); assert.equal(u.sent.length, 1);
  u.hooks.reply = () => JSON.stringify(wire());
  const next = await u.run('after-unknown-send'); selected(next, 'SILENT');
  assert.equal(affect(next).eventCount, 0); modulationEqual(trace(next).modulation, expectedAfterAddressed(1));
  assert.equal(affect(next).quietStreakBefore, 0); assert.equal(affect(next).quietStreakAfter, 1);
  assert.equal(u.posts.length, 3); assert.equal(u.vault.reserved, 3);
});

test('a real cold child reopens the journal without replaying pending events or restoring hidden state', async t => {
  const f = fixture(t, { affect: { mode: 'network', weights: weights() } });
  assert.equal(f.connect().outcome, 'ADMITTED'); assert.equal(f.perception.receive(heard(2)).outcome, 'ADMITTED');
  const prior = await f.run('warm-hidden'); selected(prior, 'SILENT'); modulationEqual(trace(prior).modulation, expectedAfterAddressed(1));
  assert.equal(f.perception.receive(heard(3)).outcome, 'ADMITTED'); // Pending in RAM at shutdown; durable fact must not be replayed as a new event.
  assert.equal(f.posts.length, 1); f.close();
  const root = mkdtempSync(join(tmpdir(), 'affect-network-host-cold-')); t.diagnostic('RETAINED_SYNTHETIC_CHILD_ROOT: ' + root);
  const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), '--network-host-cold', root, f.directory],
    { encoding: 'utf8', timeout: 30000, env: process.env, windowsHide: true });
  writeFileSync(join(root, 'child.stdout.log'), child.stdout ?? ''); writeFileSync(join(root, 'child.stderr.log'), child.stderr ?? '');
  writeFileSync(join(root, 'child-execution.json'), JSON.stringify({ pid: child.pid, status: child.status, signal: child.signal,
    error: child.error?.message ?? null, executable: process.execPath }, null, 2));
  assert.equal(child.error, undefined); assert.equal(child.signal, null); assert.equal(child.status, 0, child.stderr);
  const report = JSON.parse(readFileSync(join(root, 'cold-result.json'), 'utf8')) as { pid: number; posts: number };
  assert.equal(report.pid, child.pid); assert.notEqual(report.pid, process.pid); assert.equal(report.posts, 2);
});
