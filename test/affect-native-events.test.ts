import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, SayCommand, WriteCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { PerceptualJournal, PerceptualJournalError } from '../src/perceptual-journal.ts';
import type { PerceptualAction } from '../src/perceptual-cycle-port.ts';
import { recordNativeAffectFact } from '../src/affect-event-input.ts';
import type { AffectNativeFact } from '../src/affect-event-input.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createRawTextHttpPort } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

const BODY = 'affect-synthetic-body', SESSION = 'affect-synthetic-session', CLOCK = 'affect-synthetic-clock', JOURNAL = 'affect-synthetic-journal';
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
function heard(seq: number, patch: Partial<HeardRecord> = {}): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'PRIVATE_SYNTHETIC_WORDS', confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null, ...patch };
}
function played(command: SayCommand, seq: number, patch: object = {}) {
  return { iface: EDGE_IFACE, kind: 'playback', body_id: BODY, session: command.session, seq, action: command.action, nonce: command.nonce,
    played_units: [...command.text].length, total_units: [...command.text].length, complete: true, interrupted_by: null,
    t_start: 100, t_end: 100, clock: CLOCK, ...patch };
}
function written(command: WriteCommand, seq: number, patch: object = {}) {
  return { iface: EDGE_IFACE, kind: 'write_receipt', body_id: BODY, session: command.session, seq, action: command.action, nonce: command.nonce,
    state: 'handed_over', delivery: 'UNKNOWN', why: null, typing_s: 1, t: 100, clock: CLOCK, ...patch };
}
const speak: PerceptualAction = { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'PRIVATE_SYNTHETIC_REPLY' } };
const both: PerceptualAction = { kind: 'output', option: 'SPEAK', utterance: { mode: 'BOTH', say: 'PRIVATE_SYNTHETIC_REPLY', write: 'PRIVATE_SYNTHETIC_WRITE' } };
function commit(owner: PerceptualCycle, requestId: string, action: PerceptualAction | null = speak) {
  return owner.port.commit({ requestId, snapshot: owner.port.capture(), action, validateBeforeSend: () => true });
}
function open(directory: string, enabled = true, handler?: (c: EffectorCommand) => unknown, observer?: () => void,
  sink?: (facts: readonly AffectNativeFact[]) => void) {
  const facts: AffectNativeFact[] = [], sent: EffectorCommand[] = [];
  const wall = createManualLiveChoiceClock(1000, observer), mono = createManualLiveChoiceClock(1000, observer);
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: JOURNAL,
    body: { body_id: BODY, label: 'Synthetic body' }, observationVersion: 'V2', clock: wall.sample, monotonic: mono.sample,
    send(c) { sent.push(c); return (handler === undefined ? 'handed_over' : handler(c)) as 'handed_over' | 'not_sent'; },
    ...(enabled ? { affectEventSink(batch) { facts.push(...batch); sink?.(batch); } } : {}) };
  const owner = createPerceptualCycle(options);
  const connect = (seq = 1) => owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } });
  return { owner, options, facts, sent, wall, mono, connect };
}
function fixture(t: TestContext, handler?: (c: EffectorCommand) => unknown, sink?: (facts: readonly AffectNativeFact[]) => void) {
  const directory = mkdtempSync(join(tmpdir(), 'affect-native-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const f = open(directory, true, handler, undefined, sink);
  t.after(() => f.owner.close());
  return { ...f, directory };
}
const events = (facts: readonly AffectNativeFact[]) => facts.map(recordNativeAffectFact).flatMap(row => row.event === null ? [] : [row.event]);

// A real cold Node process, with only this test's synthetic original journal and nonce.
if (process.argv[2] === '--affect-native-child') {
  const directory = process.argv[3]!, command = JSON.parse(process.argv[4]!) as SayCommand, old = JSON.parse(process.argv[5]!) as HeardRecord;
  const f = open(directory);
  const initial = f.facts.length;
  const duplicate = f.owner.receive(old).outcome;
  const beforeNew = f.facts.length;
  const admitted = f.owner.receive(played(command, 50)).outcome;
  const repeated = f.owner.receive(played(command, 51)).outcome;
  f.owner.close();
  process.stdout.write(JSON.stringify({ pid: process.pid, initial, duplicate, beforeNew, admitted, repeated, facts: f.facts, sends: f.sent.length }));
  process.exit(0);
}

test('admitted finals project once, including out-of-order seq; partial/self echo/conflict/refusal never add stimuli', t => {
  const f = fixture(t); assert.equal(f.connect().outcome, 'ADMITTED');
  const partial = heard(3, { stage: 'partial', segment: 3, turn: { endProbability: .25, backchannel: false, event: 'continuing' } });
  assert.equal(f.owner.receive(partial).outcome, 'ADMITTED'); assert.equal(f.facts.length, 0);
  const final = heard(4, { segment: 3, turn: { endProbability: .6, backchannel: false, event: 'ended' } });
  assert.equal(f.owner.receive(final).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(final).outcome, 'DUPLICATE');
  assert.equal(f.owner.receive({ iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq: 4,
    device: 'chat', item: 'synthetic-item', sender_label: null, t_arrival: 100, clock: CLOCK, size: 'short' }).code, 'SEQ_CONFLICT');
  assert.equal(f.owner.receive(heard(2)).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(heard(5, { self_output: true })).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(heard(6, { addressed: { value: 'unknown', confidence: 0 } })).outcome, 'ADMITTED');
  assert.equal(f.owner.receive({ ...heard(7), content: 42 }).outcome, 'REFUSED');
  const output = events(f.facts);
  assert.equal(output.length, 2); assert.deepEqual(output[0]!.values, { turnEnd: .6 }); assert.equal(output[1]!.values, undefined);
  assert.equal(output[0]!.tMs, 1000000);
  assert(!JSON.stringify(f.facts).includes('PRIVATE_SYNTHETIC_WORDS'));
  assert.equal(f.sent.length, 0);
});
test('late and unanchored admitted speech stay recorded with independent times but are not current stimuli', t => {
  const f = fixture(t);
  assert.equal(f.owner.receive(heard(2)).outcome, 'ADMITTED');
  assert.equal(f.facts[0]!.kind, 'heard');
  assert.equal('observedCoreWallSeconds' in f.facts[0]! && f.facts[0]!.observedCoreWallSeconds, null);
  assert.equal(events(f.facts).length, 0);
  assert.equal(f.connect(3).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(heard(4, { t_start: 0, t_end: 1 })).outcome, 'ADMITTED');
  const last = f.facts.at(-1)!; assert.equal(last.kind, 'heard');
  if (last.kind !== 'heard') throw new Error('EXPECTED_HEARD');
  assert.equal(last.late, true); assert.equal(last.tMs, 1000000); assert.equal(last.edgeTime.t, 1);
  assert.equal(events(f.facts).length, 0);
});
test('typed NOT_SENT history and dispatch produce one failed event per original action, with no repeat send', t => {
  const f = fixture(t, () => 'not_sent'); f.connect();
  const result = commit(f.owner, 'not-sent', both);
  assert.deepEqual(result.commands.map(c => c.state), ['NOT_SENT', 'NOT_SENT']);
  assert.equal(events(f.facts).filter(e => e.kind === 'failed').length, 2);
  assert.equal(f.facts.filter(fact => fact.kind === 'dispatch').length, 2);
  for (const command of f.sent) {
    const facts = f.facts.filter(fact => fact.actionId === command.action);
    assert.equal(facts.length, 2); assert(facts.every(fact => fact.nonce === command.nonce));
  }
  commit(f.owner, 'not-sent', both); assert.equal(f.sent.length, 2); assert.equal(f.facts.length, 4);
});
test('handed-over then unsent produces a single failure; UNKNOWN and unrelated stop do not', t => {
  const f = fixture(t); f.connect(); commit(f.owner, 'write', { kind: 'output', option: 'SPEAK', utterance: { mode: 'WRITE', write: 'private' } });
  const command = f.sent[0] as WriteCommand;
  assert.equal(f.owner.receive(written(command, 2)).outcome, 'ADMITTED'); assert.equal(events(f.facts).length, 0);
  assert.equal(f.owner.receive(written(command, 3, { state: 'unsent', delivery: null, why: 'stopped' })).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(written(command, 4, { state: 'unsent', delivery: null, why: 'stopped' })).outcome, 'REFUSED');
  assert.deepEqual(events(f.facts).map(e => e.kind), ['failed']);
});
for (const throws of [false, true]) for (const complete of [false, true]) {
  test('synchronous terminal receipt survives later ' + (throws ? 'throw' : 'not_sent') + ': ' + (complete ? 'complete' : 'interrupted'), t => {
    let owner!: PerceptualCycle;
    const f = fixture(t, command => {
      assert.equal(owner.receive(played(command as SayCommand, 2, complete ? {} :
        { complete: false, interrupted_by: 'speech_to_her', played_units: 1 })).outcome, 'ADMITTED');
      if (throws) throw new Error('SYNTHETIC_LOST_ACK');
      return 'not_sent';
    }); owner = f.owner; f.connect();
    const result = commit(owner, 'sync');
    assert.equal(result.commands[0]!.state, 'UNKNOWN');
    assert.deepEqual(events(f.facts).map(e => e.kind), [complete ? 'own_speech' : 'interrupted']);
    assert.equal(f.facts.length, 2); assert.equal(f.facts[0]!.kind, 'said'); assert.equal(f.facts[1]!.kind, 'dispatch');
    assert.equal(owner.receive(played(f.sent[0] as SayCommand, 3)).outcome, 'REFUSED'); assert.equal(f.facts.length, 2);
  });
}
test('a failed or uncertain original transaction emits no facts, even if bytes committed before COMMIT_UNKNOWN', t => {
  for (const afterCommit of [false, true]) {
    const f = fixture(t); f.connect();
    const original = PerceptualJournal.prototype.transaction;
    const patched = t.mock.method(PerceptualJournal.prototype, 'transaction', function<T>(this: PerceptualJournal, apply: () => T): T {
      if (afterCommit) original.call(this, apply);
      throw new PerceptualJournalError(afterCommit ? 'COMMIT_UNKNOWN' : 'IO_FAILED');
    });
    assert.equal(f.owner.receive(heard(2)).code, afterCommit ? 'COMMIT_UNKNOWN' : 'IO_FAILED');
    assert.equal(f.facts.length, 0); patched.mock.restore(); f.owner.close();
    const recovered = open(f.directory); t.after(() => recovered.owner.close());
    assert.equal(recovered.facts.length, 0);
    if (afterCommit) assert.equal(recovered.owner.receive(heard(2)).outcome, 'DUPLICATE');
  }
});
test('a sink exception cannot turn committed receive into refusal or fence subsequent native operations', t => {
  const f = fixture(t, undefined, () => { throw new Error('SYNTHETIC_SINK_ERROR'); }); f.connect();
  assert.equal(f.owner.receive(heard(2)).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(heard(3)).outcome, 'ADMITTED');
  assert.equal(events(f.facts).length, 2);
  assert.equal(commit(f.owner, 'after-error').commands[0]!.state, 'HANDED_OVER');
});
test('cold process does not replay original facts or send, but one new matching receipt can settle old UNKNOWN', t => {
  const f = fixture(t, () => { throw new Error('SYNTHETIC_REPLY_LOST'); }); f.connect();
  const old = heard(2); f.owner.receive(old); assert.equal(commit(f.owner, 'cold').commands[0]!.state, 'UNKNOWN');
  f.owner.close();
  const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), '--affect-native-child', f.directory,
    JSON.stringify(f.sent[0]), JSON.stringify(old)], { encoding: 'utf8', timeout: 15000, env: process.env });
  writeFileSync(join(f.directory, 'cold.stdout'), child.stdout); writeFileSync(join(f.directory, 'cold.stderr'), child.stderr);
  assert.equal(child.status, 0, child.stderr);
  const result = JSON.parse(child.stdout);
  assert.notEqual(result.pid, process.pid); assert.equal(result.initial, 0); assert.equal(result.beforeNew, 0);
  assert.equal(result.duplicate, 'DUPLICATE'); assert.equal(result.admitted, 'ADMITTED'); assert.equal(result.repeated, 'REFUSED');
  assert.equal(result.sends, 0); assert.deepEqual(events(result.facts).map(e => e.kind), ['own_speech']);
});
test('opt-in recording leaves V2 prompt bytes, snapshot digest and all native clock calls unchanged', t => {
  const run = (enabled: boolean) => {
    let reads = 0;
    const directory = mkdtempSync(join(tmpdir(), 'affect-native-pair-'));
    const f = open(directory, enabled, undefined, () => { reads++; }); t.after(() => f.owner.close()); f.connect();
    f.owner.receive(heard(2, { turn: { endProbability: .4, backchannel: false, event: 'ended' } }));
    const before = f.owner.port.capture(); commit(f.owner, 'silent', null);
    return { text: before.text, digest: before.digest, after: f.owner.port.capture().text, reads, sends: f.sent.length, facts: f.facts };
  };
  const off = run(false), on = run(true);
  assert.deepEqual({ ...on, facts: [] }, off); assert.equal(on.facts.length, 1);
});
function cp1(t: TestContext, record: boolean, version2 = true) {
  const root = mkdtempSync(join(tmpdir(), 'affect-cp1-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  const config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 2 },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: JOURNAL, body: { body_id: BODY, label: 'Synthetic' }, ...(record ? { affectEvents: { mode: 'record' as const } } : {}) },
    disclosure: 'BOUND_ROUTE', expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
      maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 2, hourly: 2, daily: 2 }, timeoutMs: 5000, maxInputTokens: 8192,
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 1, initiative: false, modulation },
    ...(version2 ? { observationVersion: 'V2' as const } : {}) };
  const bindings = createCp1LocalBindings(config, { send: () => 'not_sent' }); t.after(() => bindings.close());
  const path = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-'))!);
  const rows = () => readFileSync(path, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  return { bindings, path, rows, config };
}
test('CP1 record mode uses its original NDJSON and process id without retaining text; default V1/V2 have no new rows', t => {
  for (const record of [false, true]) for (const version2 of [false, true]) {
    if (record && !version2) continue;
    const f = cp1(t, record, version2);
    // No clock anchor: the fact is valid but late; no current event is invented.
    assert.equal(f.bindings.perception.receive(heard(2)).outcome, 'ADMITTED');
    f.bindings.close();
    const rows = f.rows(), facts = rows.filter(row => row.phase === 'AFFECT_EVENT');
    assert.equal(facts.length, record ? 1 : 0);
    assert.deepEqual(rows.filter(row => row.phase !== 'AFFECT_EVENT').map(row => row.phase), ['START', 'CLOSE']);
    if (record) {
      assert.equal(facts[0].processId, rows[0].processId);
      assert.equal(facts[0].affect.fact.ref.seq, 2); assert.equal(facts[0].affect.event, null);
      assert(facts[0].affect.fact.tMs <= facts[0].monotonicMs);
    }
    assert(!JSON.stringify(rows).includes('PRIVATE_SYNTHETIC_WORDS'));
  }
});
test('invalid recording configuration is refused before authority or tokenizer setup', () => {
  for (const [version, mode] of [[undefined, 'record'], [undefined, 'live'], ['V2', 'live']] as const) {
    const reads: string[] = [];
    function resource(name: string): never {
      reads.push(name);
      throw new Error('Unexpected resource access: ' + name);
    }
    const config = { mode: 'create', run: null, disclosure: 'BOUND_ROUTE',
      authority: { mode: 'create', get directory() { return resource('authority directory'); } },
      vault: { maxCalls: 2, get keys() { return resource('vault keys'); } },
      limits: { total: 2, hourly: 2, daily: 2 }, observationVersion: version,
      perception: { affectEvents: { mode } },
      get tokenizer() { return resource('tokenizer'); }, get runDirectory() { return resource('run directory'); },
    } as unknown as Cp1LocalBindingsConfig;
    assert.throws(() => createCp1LocalBindings(config, { send: () => 'not_sent' }), { message: 'CP1_CONFIG' });
    assert.deepEqual(reads, []);
  }
});
test('actual CP1 log write failure marks incomplete once without reversing or retrying native work', t => {
  const f = cp1(t, true);
  assert.equal(dirname(f.path), f.config.runDirectory);
  renameSync(f.path, f.path + '.retained-original'); mkdirSync(f.path); // own synthetic path only; original is retained
  let incomplete = 0;
  const stderr = t.mock.method(process.stderr, 'write', ((chunk: unknown) => {
    if (String(chunk).includes('CP1_OBSERVATIONS_INCOMPLETE')) incomplete++;
    return true;
  }) as typeof process.stderr.write);
  assert.equal(f.bindings.perception.receive(heard(2)).outcome, 'ADMITTED');
  assert.equal(f.bindings.perception.receive(heard(3)).outcome, 'ADMITTED');
  assert.equal(f.bindings.perception.receive(heard(3)).outcome, 'DUPLICATE');
  f.bindings.close(); stderr.mock.restore(); assert.equal(incomplete, 1);
  const original = readFileSync(f.path + '.retained-original', 'utf8');
  assert.equal(original.trim().split('\n').length, 1); assert(original.includes('START'));
});

test('real native Host and Raw HTTP assembly emit identical POST/choice/modulation with recording on or off', async t => {
  const run = async (enabled: boolean) => {
    const root = mkdtempSync(join(tmpdir(), 'affect-native-host-')), directory = join(root, 'perception'); mkdirSync(directory);
    t.diagnostic('RETAINED_SYNTHETIC_HOST: ' + root);
    const f = open(directory, enabled); f.connect(); f.owner.receive(heard(2));
    const wall = createManualLiveChoiceClock(100000), mono = createManualLiveChoiceClock(1000);
    const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' });
    const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic-instance',
      storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 2, { clock: { wall: wall.read, monotonic: mono.read } });
    const identity = { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
    const scope = vault.store.ensureScope(identity), ticket = vault.store.beginRun(vault.store.scope(scope.id));
    const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
      { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
    const decision: DecisionV5 = { version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(option =>
      [option, option === 'SILENT' ? 4 : -4])) as DecisionV5['z'], payloads: {} };
    const posts: string[] = [];
    const raw = createRawTextHttpPort({ endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions',
      model: 'synthetic-uncontacted', maxRequestBytes: 32768, maxTokens: 256,
      requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
      { fetch: (async (_url, init) => {
        posts.push(String(init?.body));
        return new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: JSON.stringify(decision) }, finish_reason: 'stop' }] }),
          { status: 200, headers: { 'content-type': 'application/json' } });
      }) as typeof fetch });
    const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 2, hourly: 2, daily: 2 }, clock: mono.read });
    const service = createChatHttpService({ publicOrigin: 'https://synthetic.invalid', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic' }, clock: { wall: wall.read, monotonic: mono.read } });
    const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
    const reads: unknown[] = [];
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run: ticket, identity, service,
      route: { lease: 'synthetic-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
      timeoutMs: 5000, clock: mono.read, cognitiveCycle: {
        context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
          tokenizerId: 'synthetic-message-count-not-tokenizer', countMessages: messages => messages.length },
        self: () => self.context({ kind: 'identity' }), perception: f.owner.port, diagnostics: { version: 'V2', maxBytes: 131072 },
        decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11,
          read: () => { reads.push(modulation); return { modulation, initiative: false }; } },
      } });
    try {
      const result = await host.considerCognitive({ requestId: 'same-native-request', selection: host.select({
        goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null }) });
      writeFileSync(join(root, 'post.json'), JSON.stringify(posts, null, 2));
      writeFileSync(join(root, 'result.json'), JSON.stringify(result, null, 2));
      assert.equal(result.kind, 'SELECTED'); assert.equal(result.observation?.selectedOption, 'SILENT');
      assert.equal(posts.length, 1); assert.equal(f.sent.length, 0);
      return { posts, reads, option: result.observation!.selectedOption,
        selection: result.observation!.diagnostic!.decision!.selection, eventCount: events(f.facts).length };
    } finally { host.close(); f.owner.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); }
  };
  const off = await run(false), on = await run(true);
  assert.deepEqual({ ...on, eventCount: 0 }, off);
  assert.equal(on.eventCount, 1); assert(!on.posts[0]!.includes('affect-native-event'));
});
