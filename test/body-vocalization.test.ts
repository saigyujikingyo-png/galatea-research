import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { decodeEdgeRecord, EDGE_LIMITS } from '../src/edge-percept-contract.ts';
import type { BodyVocalizationRecord, EffectorCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { bindNativePerceptualAffectContinuous, captureNativePerceptualLink, createPerceptualCycle,
  readPerceptualDialogue, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import type { NativePerceptualAffect } from '../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import { perceptCandidate, perceptEvidence } from '../src/percept-history.ts';
import type { HistoryEntry } from '../src/percept-history.ts';
import { renderPerceptualText } from '../src/perceptual-renderer.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { bindCognitiveCycleHttpBudget } from '../src/cognitive-cycle-runtime.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { emptySlots, until, WHO } from './fixtures/text-instance-launcher-child.ts';

const BODY = 'synthetic-vocal-body', SESSION = 'synthetic-vocal-session';
function wire(seq = 2, patch: Partial<BodyVocalizationRecord> = {}): BodyVocalizationRecord {
  return { iface: 'edge-perception/0.4', kind: 'body_vocalization', version: 'body-vocalization/1',
    body_id: BODY, session: SESSION, seq, clip_id: -1, context: 'mid', text: 'mm', lang: 'en',
    outcome: 'completed', played24: 2400, queued24: 2400, t_start: 99.8, t_end: 99.9, clock: 'edge-mono', ...patch };
}
type ShortSound = { when: string; your_short_sound?: { text: string | null; outcome: string; meaning: string }; you_said?: string };
type View = { now: { your_output?: ShortSound[]; heard?: { heard: string }[] }; earlier: ShortSound[] };
const parsed = (text: string): View => JSON.parse(text) as View;
function fixture(t: TestContext, anchored = true) {
  const root = mkdtempSync(join(tmpdir(), 'body-vocalization-')), instanceDirectory = join(root, 'journal');
  mkdirSync(instanceDirectory);
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic body-vocalization history/Host fixtures; retained. No devices or models.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const wall = createManualLiveChoiceClock(10000), mono = createManualLiveChoiceClock(1000), sent: EffectorCommand[] = [];
  const facts: unknown[] = [], inputs: NativePerceptualAffect[] = [];
  const options = { instanceDirectory, journalId: 'synthetic-vocal-journal', body: { body_id: BODY, label: 'Synthetic' },
    observationVersion: 'V2' as const, affectNetwork: 'n2' as const, clock: wall.sample, monotonic: mono.sample,
    policy: { maxClockDrift: 0 }, affectEventSink(rows: readonly unknown[]) { facts.push(...rows); },
    send(command: EffectorCommand) { sent.push(command); return 'handed_over' as const; } };
  let cycle = createPerceptualCycle(options); t.after(() => cycle.close());
  const echo = (session = SESSION, seq = 1) => cycle.receive({ iface: 'edge-perception/0.3', kind: 'link_echo',
    body_id: BODY, session, seq, nonce: cycle.probe().nonce, clocks: { 'edge-mono': 100 } });
  if (anchored) assert.equal(echo().outcome, 'ADMITTED');
  const bound = bindNativePerceptualAffectContinuous(cycle.port, {
    consume(input) { inputs.push(input); }, capture() { return null; } });
  assert(bound);
  const heard = (seq = 10) => cycle.receive({ iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic',
    body_id: BODY, session: SESSION, seq, artifact: {}, label_ns: 'synthetic', calib: {},
    t_start: 100, t_end: 100, clock: 'edge-mono', clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'Synthetic next request.', confidence: 1, alternatives: [], lang: 'en', affect_other: null,
    events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 },
    retain: 'text', self_output: false, raw_ref: null });
  return { root, options, sent, facts, inputs, wall, mono, heard, echo, bound, get cycle() { return cycle; },
    cold() { cycle.close(); cycle = createPerceptualCycle(options); },
    records() {
      cycle.close(); const journal = PerceptualJournal.open({ instanceDirectory, journalId: options.journalId, bodyId: BODY });
      try { return { history: journal.stream<HistoryEntry>('history').all(), said: journal.stream('said').all(),
        written: journal.stream('written').all(), reading: journal.stream('reading').all() }; }
      finally { journal.close(); }
    } };
}

test('completed short sound has closed immutable v0.4 evidence; humming may have no words', () => {
  const original = wire(), record = decodeEdgeRecord(original);
  assert.deepEqual(record, original); assert.notEqual(record, original); assert(Object.isFrozen(record));
  assert.equal(decodeEdgeRecord(wire(3, { text: null, lang: null })).kind, 'body_vocalization');
  assert.throws(() => decodeEdgeRecord({ ...wire(), iface: 'edge-perception/0.3' }));
});

test('bad counts, absent completion proof, inferred partial words, authority fields and getters are refused', () => {
  const patches: Record<string, unknown>[] = [
    { version: 'body-vocalization/2' }, { clip_id: 0 }, { clip_id: 1 }, { clip_id: -1.5 }, { clip_id: -Infinity },
    { context: 'probe' }, { clock: 'device-wall' }, { queued24: 2300 }, { played24: 0, queued24: 0 },
    { played24: null }, { queued24: null }, { played24: 1.5 }, { queued24: -1 },
    { t_start: null }, { t_end: null }, { t_start: 100 }, { t_end: 99.8 }, { t_start: NaN },
    { outcome: 'interrupted' }, { outcome: 'unknown' }, { outcome: 'not_started', text: null, lang: null },
    { text: 'x'.repeat(EDGE_LIMITS.sayBytes + 1) }, { text: '\u0000' }, { lang: 'not a language' },
    { action: 'fake-action' }, { nonce: 'a'.repeat(32) }, { confidence: 1 }, { kind: 'playback' },
  ];
  for (const patch of patches) assert.throws(() => decodeEdgeRecord({ ...wire(), ...patch }), JSON.stringify(patch));
  assert.throws(() => decodeEdgeRecord(wire(3, { outcome: 'interrupted', text: null, lang: 'en' })));
  let reads = 0;
  assert.throws(() => decodeEdgeRecord({ ...wire(), get text() { reads++; return 'mm'; } }));
  assert.throws(() => decodeEdgeRecord(new Proxy(wire(), {}))); assert.equal(reads, 0);
});

test('interrupted, not-started and unknown preserve missing counts/time without invented words or time zero', t => {
  const f = fixture(t);
  const patches: Partial<BodyVocalizationRecord>[] = [
    { outcome: 'interrupted', played24: 1200, t_start: 99.8, t_end: 99.85 },
    { outcome: 'not_started', played24: 0, t_start: null, t_end: null },
    { outcome: 'unknown', played24: null, queued24: null, t_start: null, t_end: null },
  ];
  patches.forEach((patch, i) => assert.deepEqual(f.cycle.receive(wire(2 + i,
    { ...patch, clip_id: -i - 1, text: null, lang: null })), { outcome: 'ADMITTED', code: null, salient: null }));
  const output = parsed(f.cycle.port.capture().text).now.your_output!;
  assert.deepEqual(output.map(e => e.your_short_sound?.outcome), ['interrupted', 'not_started', 'unknown']);
  assert(output.every(e => e.your_short_sound?.text === null));
  assert.equal(output[2]!.when, 'not sure when');
  const rows = f.records().history; assert.equal(rows.length, 3);
  for (const row of rows.slice(1)) {
    assert.equal(row.entry, 'vocalized'); assert(row.entry === 'vocalized');
    assert.equal(row.at, null); assert.equal(row.started, null); assert.equal(row.ended, null);
    assert.equal(row.observed, null); assert.equal(row.received, 10000);
  }
});

test('no anchor admits historical receipt with unknown occurrence, without establishing a live session', t => {
  const f = fixture(t, false);
  assert.deepEqual(f.cycle.receive(wire()), { outcome: 'ADMITTED', code: null, salient: null });
  const snapshot = f.cycle.port.capture(); assert.equal(captureNativePerceptualLink(f.cycle.port), null);
  assert.equal(parsed(snapshot.text).now.your_output?.[0]?.when, 'not sure when');
  const row = f.records().history[0]!; assert.equal(row.observed, null); assert.equal(row.at?.t, 99.9);
});

test('same session/clip terminal is once across new seq and cold reopen; conflicts never upgrade UNKNOWN', t => {
  const f = fixture(t), original = wire();
  assert.equal(f.cycle.receive(original).outcome, 'ADMITTED');
  assert.equal(f.cycle.receive(original).outcome, 'DUPLICATE');
  assert.equal(f.cycle.receive(wire(3)).outcome, 'DUPLICATE');
  assert.equal(f.cycle.receive(wire(3, { text: 'hmm' })).code, 'SEQ_CONFLICT');
  assert.equal(f.cycle.receive(wire(4, { text: 'hmm' })).code, 'BODY_VOCALIZATION_CONFLICT');
  const unknown = wire(5, { clip_id: -2, outcome: 'unknown', text: null, lang: null,
    played24: null, queued24: null, t_start: null, t_end: null });
  assert.equal(f.cycle.receive(unknown).outcome, 'ADMITTED'); f.cold();
  assert.equal(f.cycle.receive(wire(6)).outcome, 'DUPLICATE');
  assert.equal(f.cycle.receive({ ...unknown, seq: 7 }).outcome, 'DUPLICATE');
  assert.equal(f.cycle.receive(wire(8, { clip_id: -2 })).code, 'BODY_VOCALIZATION_CONFLICT');
  assert.equal(f.cycle.receive(wire(9, { session: 'another-session' })).outcome, 'ADMITTED');
  assert.equal(f.sent.length, 0);
  const records = f.records(); assert.equal(records.history.length, 3);
  assert.deepEqual([records.said, records.written, records.reading], [[], [], []]);
});

test('short sound is frozen by the original snapshot cut, shown next then earlier, never a formal memory or reply', t => {
  const f = fixture(t), before = f.cycle.port.capture(), original = before.text;
  assert.equal(f.cycle.receive(wire()).outcome, 'ADMITTED');
  assert.equal(before.text, original); assert.doesNotMatch(before.text, /your_short_sound/);
  const after = f.cycle.port.capture(), view = parsed(after.text);
  assert.equal(view.now.your_output?.[0]?.your_short_sound?.text, 'mm');
  assert.match(view.now.your_output![0]!.your_short_sound!.meaning, /not a chosen reply, agreement or promise/);
  assert.doesNotMatch(after.text, /clip_id|synthetic-vocal|played24|queued24|body-vocalization\/1/);
  assert.equal(readPerceptualMemoryInput(f.cycle, 0), null);
  const dialogue = readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null });
  assert.deepEqual(dialogue.turns, []);
  assert.deepEqual(dialogue.excluded, [{ historyIndex: 0, reason: 'BODY_SHORT_SOUND_NOT_DIALOGUE' }]);
  f.cycle.port.commit({ requestId: 'synthetic-silent', snapshot: after, selectedOption: 'SILENT', action: null, validateBeforeSend: () => true });
  const later = parsed(f.cycle.port.capture().text);
  assert.equal(later.now.your_output, undefined); assert.equal(later.earlier[0]?.your_short_sound?.text, 'mm');
  const row = f.records().history[0]!;
  assert.equal(perceptEvidence(row), null); assert.equal(perceptCandidate(row), null);
});

test('body sound neither creates a trigger nor emits native n2 said facts; a subsequent heard still does', t => {
  const f = fixture(t);
  assert.deepEqual(f.cycle.receive(wire()), { outcome: 'ADMITTED', code: null, salient: null });
  assert.deepEqual(f.facts, []); assert.equal(f.inputs.length, 0);
  const captured = f.bound.read(f.cycle.port.capture()); assert(captured);
  assert.equal(captured.eventCount, 0);
  assert.equal(f.heard().salient, 'heard'); assert.equal(f.facts.length, 1);
  assert.equal(f.inputs.flatMap(row => row.events).length, 1);
  assert.equal(f.sent.length, 0);
});

for (const afterCommit of [false, true]) test('actual SQLite COMMIT failure fences and cold open does not replay (' + afterCommit + ')', t => {
  const f = fixture(t), exec = DatabaseSync.prototype.exec;
  let armed = true, hits = 0;
  const mock = t.mock.method(DatabaseSync.prototype, 'exec', function (this: DatabaseSync, sql: string) {
    if (armed && sql === 'COMMIT') {
      armed = false; hits++; if (afterCommit) exec.call(this, sql);
      throw new Error('synthetic commit uncertainty');
    }
    return exec.call(this, sql);
  });
  assert.equal(f.cycle.receive(wire()).code, 'COMMIT_UNKNOWN'); assert.equal(hits, 1);
  assert.throws(() => f.cycle.port.capture(), /PERCEPTUAL_CLOSED/);
  assert.deepEqual(f.facts, []); assert.deepEqual(f.inputs, []); assert.deepEqual(f.sent, []);
  mock.mock.restore(); f.cold();
  assert.equal(f.cycle.port.capture().text.includes('your_short_sound'), afterCommit);
  if (afterCommit) assert.equal(f.cycle.receive(wire(3)).outcome, 'DUPLICATE');
  assert.equal(f.records().history.length, afterCommit ? 1 : 0);
});

test('legacy empty renderer and actual SAY receipt retain their original exact shapes', t => {
  assert.equal(renderPerceptualText({ nowT: 100, bodyLabel: 'Synthetic', heard: [], hearing: null, noticed: [], unread: [],
    since: [], ongoing: [], earlier: [], writtenTexts: new Map() }), '{"now":{},"earlier":[]}');
  const f = fixture(t);
  assert.equal(f.cycle.receive(wire()).outcome, 'ADMITTED');
  f.cycle.port.commit({ requestId: 'consumed-body-sound', snapshot: f.cycle.port.capture(), selectedOption: 'SILENT',
    action: null, validateBeforeSend: () => true });
  f.cycle.port.commit({ requestId: 'say', snapshot: f.cycle.port.capture(), selectedOption: 'SPEAK',
    action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'Synthetic chosen words.' } }, validateBeforeSend: () => true });
  const command = f.sent[0]; assert(command?.kind === 'say');
  const record = { iface: 'edge-perception/0.3', kind: 'playback', body_id: BODY, session: SESSION, seq: 3,
    action: command.action, nonce: command.nonce, played_units: 23, total_units: 23,
    complete: true, interrupted_by: null, t_start: 99, t_end: 100, clock: 'edge-mono' };
  assert.equal(JSON.stringify(decodeEdgeRecord(record)), JSON.stringify(record));
  assert.equal(f.cycle.receive(record).outcome, 'ADMITTED');
  assert.deepEqual(parsed(f.cycle.port.capture().text).now.your_output, [{ when: 'just now', you_said: command.text }]);
});

test('real original Host includes the committed short sound in its next normal request, with no extra Raw call', async t => {
  const f = fixture(t), clock = createManualLiveChoiceClock(100000), wall = createManualLiveChoiceClock(1000000);
  const authority = LocalSqliteAuthority.create({ directory: join(f.root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(f.root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 4, { clock: { wall: wall.read, monotonic: clock.read } });
  const scope = vault.store.ensureScope(WHO), run = vault.store.beginRun(vault.store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: clock.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const posts: { messages: { role: string; content: unknown }[] }[] = [], replies: string[] = [];
  const http = { endpoint: 'https://synthetic.invalid/v1/chat/completions', model: 'synthetic',
    protocol: 'openai-chat-completions' as const, maxTokens: 256 };
  const raw = createRawTextHttpPortWithDiagnostics(http, { fetch: async (_url, init) => {
    assert(typeof init?.body === 'string'); posts.push(JSON.parse(init.body)); assert(replies.length);
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
      message: { role: 'assistant', content: replies.shift() } }] }), { headers: { 'content-type': 'application/json' } });
  } }).port;
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 4, hourly: 4, daily: 4 }, clock: clock.read });
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-chat.invalid',
    sender: { id: 'sender', displayName: 'Synthetic' }, channel: { id: 'channel', displayName: 'Synthetic' }, clock: { wall: wall.read, monotonic: clock.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const config = bindCognitiveCycleHttpBudget({ context: { strategy: 'structured', maxInputTokens: 16384, maxMessageBytes: 131072,
    tokenizerId: 'synthetic', countMessages: () => 100 }, self: () => self.context({ kind: 'identity' }),
    perception: f.cycle.port, situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
    decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11,
      read: () => ({ modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 }, initiative: false }) } }, http);
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 8000, clock: clock.read, cognitiveCycle: config });
  t.after(() => { host.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  const call = async (id: string, option: DecisionOption) => {
    replies.push(JSON.stringify({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads: {} }));
    const result = await host.considerCognitive({ requestId: id, selection: host.select(emptySlots()) });
    await until(() => !host.snapshot().actualPending); assert.equal(result.kind, 'SELECTED');
  };
  await call('before-sound', 'SILENT');
  assert.equal(f.cycle.receive(wire()).salient, null);
  assert.equal(posts.length, 1); assert.equal(vault.reserved, 1);
  assert.equal(f.heard().salient, 'heard'); await call('normal-next', 'SILENT');
  const views = posts[1]!.messages.flatMap(m => {
    if (typeof m.content !== 'string') return [];
    try { const p = parsed(m.content); return p.now && p.earlier ? [p] : []; } catch { return []; }
  });
  assert.equal(views.length, 1); assert.equal(views[0]!.now.your_output?.[0]?.your_short_sound?.text, 'mm');
  assert.equal(views[0]!.now.heard?.[0]?.heard, 'Synthetic next request.');
  assert.equal(views[0]!.now.your_output?.[0]?.you_said, undefined);
  assert.equal(posts.length, 2); assert.equal(vault.reserved, 2); assert.equal(f.sent.length, 0);
});
