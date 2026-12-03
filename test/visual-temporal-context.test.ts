import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { syncBuiltinESMExports } from 'node:module';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, takeNativeVisualInput, readNativeVisualSituation } from '../src/perceptual-cycle.ts';
import type { NativePerceptualSnapshot } from '../src/perceptual-cycle-port.ts';
import type { EffectorCommand, SayCommand, WriteCommand } from '../src/edge-percept-contract.ts';
import type { VisualCommand } from '../src/visual-glance-contract.ts';
import { visualCrop } from '../src/visual-glance-contract.ts';
import { renderPerceptualText } from '../src/perceptual-renderer.ts';
import { PERCEPTUAL_JOURNAL_FILE } from '../src/perceptual-journal.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createPersistentExactCounter } from '../src/cp1-token-counter.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { bindCognitiveCycleHttpBudget } from '../src/cognitive-cycle-runtime.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { emptySlots, until, WHO } from './fixtures/text-instance-launcher-child.ts';

const B = 'synthetic-temporal-body', C = 'synthetic-camera-clock';
function jpeg(w = 384, h = 216): string {
  return 'data:image/jpeg;base64,' + Buffer.from([255,216,255,226,0,2,255,192,0,11,8,h>>8,h&255,w>>8,w&255,1,1,17,0,
    255,218,0,8,1,1,0,0,63,0,63,255,217]).toString('base64');
}
type Basis = { imageAgeMs: number | null; meaning: string };
type View = {
  now: { heard?: { heard: string }[]; your_output?: { you_said?: string; unsaid?: string; you_wrote?: string;
    your_message?: string; visual_basis?: Basis }[] };
  earlier: { you_said?: string; visual_basis?: Basis }[];
  visual?: { view: string; lastObservation: { imageAgeMs: number | null; inputUseAtCapture: string } | null;
    lastResult: { status: string } | null; notice: string };
};
const parse = (snapshot: NativePerceptualSnapshot): View => JSON.parse(snapshot.text) as View;
function native(t: TestContext, visual = true) {
  const root = mkdtempSync(join(tmpdir(), 'visual-temporal-')), journal = join(root, 'journal'); mkdirSync(journal);
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic original Host/journal/receipt temporal projection; no model or physical media.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const wall = createManualLiveChoiceClock(10000);
  let mono = createManualLiveChoiceClock(100), edge = 7, session = 'synthetic-session', seq = 0, operation = 0;
  const sent: EffectorCommand[] = [];
  const make = () => createPerceptualCycle({ instanceDirectory: journal, journalId: 'temporal-journal',
    body: { body_id: B, label: 'Synthetic' }, clock: wall.sample, monotonic: mono.sample, observationVersion: 'V2',
    eyes: { clock: C, motion_threshold: { value: .15, source: 'synthetic' } },
    ...(visual ? { visualGlance: { version: 'visual-glance/2' as const, reflex: 'REPORT_ONLY' as const } } : {}),
    send(command) { sent.push(command); return 'handed_over'; } });
  let cycle = make(); t.after(() => cycle.close());
  const receive = (record: Record<string, unknown>) => cycle.receive({ body_id: B, session, seq: ++seq, ...record });
  const echo = () => assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'link_echo',
    nonce: cycle.probe().nonce, clocks: { [C]: edge } }).outcome, 'ADMITTED');
  const status = () => assert.equal(receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera',
    state: 'open', frame_ready: true, action: null, nonce: null, why: null, t: edge, clock: C }).outcome, 'ADMITTED');
  const commit = (snapshot = cycle.port.capture()) => cycle.port.commit({ requestId: 'quiet-' + ++operation,
    snapshot, action: null, validateBeforeSend: () => true });
  const output = (text: string, snapshot = cycle.port.capture(), mode: 'SAY' | 'WRITE' = 'SAY') => {
    cycle.port.commit({ requestId: 'output-' + ++operation, snapshot, action: { kind: 'output', option: 'SPEAK',
      utterance: mode === 'SAY' ? { mode, say: text } : { mode, write: text } }, validateBeforeSend: () => true });
    const command = sent.at(-1); assert(command?.kind === 'say' || command?.kind === 'write'); return command;
  };
  const playback = (command: SayCommand, played = [...command.text].length) => {
    const total = [...command.text].length;
    const record = { iface: 'edge-perception/0.3', kind: 'playback', body_id: B, session, seq: ++seq,
      action: command.action, nonce: command.nonce, played_units: played, total_units: total, complete: played === total,
      interrupted_by: played === total ? null : 'stopped', t_start: edge, t_end: edge, clock: C };
    assert.equal(cycle.receive(record).outcome, 'ADMITTED'); return record;
  };
  const writeReceipt = (command: WriteCommand, state: 'handed_over' | 'sent') => {
    assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'write_receipt', action: command.action,
      nonce: command.nonce, state, delivery: state === 'sent' ? 'CLIENT_REPORTED_RECEIVED' : 'UNKNOWN',
      why: null, typing_s: .1, t: edge, clock: C }).outcome, 'ADMITTED');
  };
  const look = () => {
    cycle.port.commit({ requestId: 'look-' + ++operation, snapshot: cycle.port.capture(),
      action: { kind: 'visual', action: { action: 'LOOK' } }, validateBeforeSend: () => true });
    const command = sent.at(-1); assert(command?.kind === 'look'); return command;
  };
  let sampleSeq = 0;
  const frame = (command: VisualCommand, sampleTime = edge) => {
    const gaze = command.gaze, crop = visualCrop(640, 480, gaze);
    const record = { iface: 'visual-glance/2', kind: 'look_result', body_id: B, session, seq: ++seq,
      action: command.action, nonce: command.nonce, status: 'seen', why: null, t: edge, clock: C, gaze,
      frame: { source: 'synthetic', sourceEpoch: 'synthetic-capture', sampleSeq: ++sampleSeq,
        t: sampleTime, clock: C, width: 640, height: 480 }, crop,
      features: { sourceVersion: 'edge-visual-features/1', sourceEpoch: 'synthetic-capture', sampleSeq,
        values: [.8,0,.2,0,.5,.3,.1,-.5,.5,2*gaze.x-1,2*gaze.y-1,crop.width*crop.height/(640*480)],
        known: [true,false,true,false,true,true,true,true,true,true,true,true] }, lightReference: null,
      images: [{ type: 'image_url', image_url: { url: jpeg() } }, { type: 'image_url', image_url: { url: jpeg(448,448) } }] };
    assert.equal(cycle.receive(record).outcome, 'ADMITTED'); return record;
  };
  const heard = (text: string) => assert.equal(receive({ iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic',
    artifact: {}, label_ns: 'synthetic', calib: {}, t_start: edge, t_end: edge, clock: C, clock_unc: 0,
    valid_until: null, stage: 'final', segment: seq + 1, content: text, confidence: 1, alternatives: [], lang: 'en',
    affect_other: null, events: [], track_id: null, speaker_hyp: null,
    addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null }).outcome, 'ADMITTED');
  echo(); status();
  return { root, journal, sent, wall, get mono() { return mono; }, get cycle() { return cycle; },
    receive, frame, look, commit, output, playback, writeReceipt, heard,
    advance(seconds: number) { wall.advanceTo(wall.sample() + seconds); mono.advanceTo(mono.sample() + seconds); edge += seconds; },
    moveWall(seconds: number) { wall.advanceTo(wall.sample() + seconds); },
    refreshAnchor() { echo(); },
    reconnect() { session = 'synthetic-new-session'; echo(); status(); },
    stepClock() { edge += 100; echo(); status(); },
    cold() { cycle.close(); mono = createManualLiveChoiceClock(1); cycle = make(); echo(); status(); },
  };
}

test('capture is not take; age uses original monotonic frame time and an old cut never mutates', t => {
  const f = native(t); f.frame(f.look()); const a = f.cycle.port.capture(), b = f.cycle.port.capture();
  const before = parse(a); assert.equal(before.visual?.lastObservation?.imageAgeMs, 0);
  assert.equal(before.visual?.lastObservation?.inputUseAtCapture, 'not_taken');
  f.advance(2); const pair = takeNativeVisualInput(f.cycle.port, a); assert(pair); assert.equal(pair[0]?.type, 'text');
  assert(pair[0]?.type === 'text'); assert.equal((JSON.parse(pair[0].text) as { ageMs: number }).ageMs, 2000);
  assert.equal(takeNativeVisualInput(f.cycle.port, a), null); assert.equal(takeNativeVisualInput(f.cycle.port, b), null);
  assert.deepEqual(parse(a), before);
  f.moveWall(3600);
  const after = parse(f.cycle.port.capture());
  assert.equal(after.visual?.view, 'no-image-in-this-call');
  assert.equal(after.visual?.lastObservation?.imageAgeMs, 2000, 'wall-clock jump is not image age');
  assert.equal(after.visual?.lastObservation?.inputUseAtCapture, 'taken_for_decision_input');
});

test('same-cut actual partial speech keeps its original visual basis, not a later frame or inferred absence', t => {
  const f = native(t), first = f.frame(f.look()), cut = f.cycle.port.capture(); assert(takeNativeVisualInput(f.cycle.port, cut));
  const said = f.output('I saw a synthetic object.', cut); assert(said.kind === 'say');
  const receipt = f.playback(said, 5); assert.equal(f.cycle.receive(receipt).outcome, 'DUPLICATE');
  f.advance(420); f.heard('Synthetic next question: what is visible now?');
  const old = f.cycle.port.capture(), v = parse(old), output = v.now.your_output?.[0];
  assert.equal(output?.you_said, 'I saw'); assert.equal(output?.unsaid, ' a synthetic object.');
  assert.equal(output?.visual_basis?.imageAgeMs, 420000);
  assert.match(output!.visual_basis!.meaning, /not evidence of the current scene/);
  assert.match(v.visual!.notice, /does not establish that an object is absent/);
  for (const hidden of [first.action, first.nonce, first.frame.sourceEpoch, 'data:image', 'visualMetadataSha256'])
    assert.equal(old.text.includes(hidden), false);
  f.refreshAnchor(); // Tighten only the new observation; never re-date the old frame.
  const next = f.look(); f.frame(next); const fresh = parse(f.cycle.port.capture());
  assert.equal(fresh.visual?.lastObservation?.imageAgeMs, 0);
  assert.equal(fresh.earlier.find(e => e.you_said === 'I saw')?.visual_basis?.imageAgeMs, 420000);
  assert.deepEqual(parse(old), v, 'a later frame never changes the earlier snapshot');
});

test('a replacement received after capture cannot be taken through the old snapshot', t => {
  const f = native(t); f.frame(f.look()); const old = f.cycle.port.capture(), frozen = old.text;
  f.advance(1); f.frame(f.look()); assert.equal(takeNativeVisualInput(f.cycle.port, old), null);
  const current = f.cycle.port.capture(); assert(takeNativeVisualInput(f.cycle.port, current));
  assert.equal(old.text, frozen); assert.equal(parse(old).visual?.lastObservation?.inputUseAtCapture, 'not_taken');
});

test('write receipt folding and a later standalone delivery preserve the action-linked visual basis', t => {
  for (const separate of [false, true]) {
    const f = native(t); f.frame(f.look()); const cut = f.cycle.port.capture(); assert(takeNativeVisualInput(f.cycle.port, cut));
    const command = f.output('Synthetic visual description.', cut, 'WRITE'); assert(command.kind === 'write');
    f.writeReceipt(command, 'handed_over'); if (separate) f.commit();
    f.advance(3); f.writeReceipt(command, 'sent');
    const v = parse(f.cycle.port.capture()), row = v.now.your_output?.[0];
    assert.equal(v.now.your_output?.length, 1); assert.equal(row?.visual_basis?.imageAgeMs, 3000);
    assert.equal(separate ? row?.your_message : row?.you_wrote, command.text);
  }
});

test('cold recovery or a new link generation preserves past provenance with unknown age and no JPEG replay', t => {
  for (const boundary of ['cold', 'session', 'clock']) {
    const f = native(t); f.frame(f.look()); const cut = f.cycle.port.capture(); assert(takeNativeVisualInput(f.cycle.port, cut));
    const command = f.output('Synthetic old view.', cut); assert(command.kind === 'say'); f.playback(command);
    if (boundary === 'cold') f.cold(); else if (boundary === 'session') f.reconnect(); else f.stepClock();
    const now = f.cycle.port.capture(), v = parse(now);
    assert.equal(v.visual?.lastObservation?.imageAgeMs, null);
    if (boundary === 'cold') assert.equal(v.visual?.lastObservation?.inputUseAtCapture, 'unknown');
    assert.equal(v.now.your_output?.[0]?.visual_basis?.imageAgeMs, null);
    assert.equal(takeNativeVisualInput(f.cycle.port, now), null);
    assert.equal(readFileSync(join(f.journal, PERCEPTUAL_JOURNAL_FILE)).includes(Buffer.from('data:image/')), false);
  }
});

test('merely received or captured images do not become an output source without the original take', t => {
  const f = native(t); f.frame(f.look()); const cut = f.cycle.port.capture();
  const command = f.output('Synthetic text-only output.', cut); assert(command.kind === 'say'); f.playback(command);
  const v = parse(f.cycle.port.capture());
  assert.equal(v.now.your_output?.[0]?.visual_basis, undefined);
  assert.equal(v.visual?.lastObservation?.inputUseAtCapture, 'not_taken');
});

test('default text renderer bytes and visual-off native shape remain unchanged', t => {
  assert.equal(renderPerceptualText({ nowT: 100, bodyLabel: 'Synthetic', heard: [], hearing: null, noticed: [], unread: [],
    since: [], ongoing: [], earlier: [], writtenTexts: new Map() }), '{"now":{},"earlier":[]}');
  const f = native(t, false); assert.equal(parse(f.cycle.port.capture()).visual, undefined);
  assert.equal(readNativeVisualSituation(f.cycle.port, f.cycle.port.capture()), null);
});

// Actual original Host, Vault, counter identity, Raw decoder and playback journal.
// Only counter transport and Raw answers are scripted; no model, network or camera.
async function hostFixture(t: TestContext) {
  const f = native(t), counted: unknown[] = [];
  class Counter extends EventEmitter {
    readonly control: Int32Array;
    constructor(options?: WorkerOptions) { super(); this.control = new Int32Array(options!.workerData.control); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number; encoded?: string }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      assert.equal(message.kind, 'count'); assert.equal(typeof message.encoded, 'string'); counted.push(JSON.parse(message.encoded!));
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!); Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  const mock = t.mock.method(workerThreads, 'Worker', function (_path: string | URL, options?: WorkerOptions) { return new Counter(options); });
  syncBuiltinESMExports();
  const clock = createManualLiveChoiceClock(100000), wall = createManualLiveChoiceClock(1000000);
  const authority = LocalSqliteAuthority.create({ directory: join(f.root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(f.root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 8, { clock: { wall: wall.read, monotonic: clock.read } });
  const scope = vault.store.ensureScope(WHO), run = vault.store.beginRun(vault.store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: clock.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const counter = createPersistentExactCounter({ pythonPath: 'synthetic-unused-python', assetRoot: 'synthetic-unused-assets',
    runtime: { python: '3.12.0', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } }, 'off',
    { imageTokenization: { endpoint: 'https://synthetic.invalid/tokenize', model: 'synthetic-visual', maxModelLen: 16384, timeoutMs: 1000 } });
  const posts: { messages: { role: string; content: unknown }[] }[] = [], replies: string[] = [];
  const http = { endpoint: 'https://synthetic.invalid/v1/chat/completions', model: 'synthetic-visual',
    protocol: 'openai-chat-completions' as const, maxTokens: 256, imageInputProfile: 'nemotron-look-pair-v2' as const,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: 0, topP: 1 } };
  const raw = createRawTextHttpPortWithDiagnostics(http, { fetch: async (_url, init) => {
    assert(typeof init?.body === 'string'); posts.push(JSON.parse(init.body)); assert(replies.length);
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
      message: { role: 'assistant', content: replies.shift() } }] }), { headers: { 'content-type': 'application/json' } });
  } }).port;
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 8, hourly: 8, daily: 8 }, clock: clock.read });
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-chat.invalid',
    sender: { id: 'sender', displayName: 'Synthetic' }, channel: { id: 'channel', displayName: 'Synthetic' }, clock: { wall: wall.read, monotonic: clock.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const config = bindCognitiveCycleHttpBudget({ context: { strategy: 'structured', maxInputTokens: 16384, maxMessageBytes: 131072,
    tokenizerId: 'synthetic', countMessages: counter.countMessages }, self: () => self.context({ kind: 'identity' }),
    perception: f.cycle.port, situated: { version: 'situated-v1', channels: { voice: true, text: false }, declared: [] },
    visualGlance: true, diagnostics: { version: 'V2', maxBytes: 131072 },
    decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11,
      read: () => ({ modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 }, initiative: false }) } }, http);
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 8000, clock: clock.read, cognitiveCycle: config });
  t.after(async () => {
    host.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); await counter.close();
    mock.mock.restore(); syncBuiltinESMExports();
  });
  return { ...f, posts, counted, async call(id: string, option: DecisionOption, payloads: Record<string, unknown> = {}) {
    replies.push(JSON.stringify({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])), payloads }));
    const result = await host.considerCognitive({ requestId: id, selection: host.select(emptySlots()) });
    await until(() => !host.snapshot().actualPending); assert.equal(result.kind, 'SELECTED'); return result;
  } };
}
test('actual Host sees a one-use view then a new heard and the aged basis of its real said receipt', async t => {
  const f = await hostFixture(t);
  await f.call('look', 'ACT', { ACT: { action: 'LOOK' } }); const command = f.sent.at(-1); assert(command?.kind === 'look'); f.frame(command);
  await f.call('describe', 'SPEAK', { SPEAK: { mode: 'SAY', say: 'A synthetic object was in that image.' } });
  const say = f.sent.at(-1); assert(say?.kind === 'say'); f.playback(say);
  f.advance(420); f.heard('Synthetic changed scene: what do you know now?');
  await f.call('new-heard', 'SILENT');
  assert.equal(f.posts.length, 3); assert.deepEqual(f.posts.map(p => p.messages.some(m => Array.isArray(m.content))), [false, true, false]);
  const views = f.posts[2]!.messages.flatMap(m => {
    if (typeof m.content !== 'string') return [];
    try { const p = JSON.parse(m.content) as View; return p.now && p.visual ? [p] : []; } catch { return []; }
  });
  assert.equal(views.length, 1);
  const v = views[0]!; assert.equal(v.now.heard?.[0]?.heard, 'Synthetic changed scene: what do you know now?');
  assert.equal(v.visual?.view, 'no-image-in-this-call'); assert.equal(v.visual?.lastObservation?.imageAgeMs, 420000);
  assert.equal(v.visual?.lastObservation?.inputUseAtCapture, 'taken_for_decision_input');
  assert.equal(v.now.your_output?.[0]?.you_said, say.text); assert.equal(v.now.your_output?.[0]?.visual_basis?.imageAgeMs, 420000);
  assert.equal(f.posts[2]!.messages.some(m => typeof m.content === 'string' && m.content.includes('empty-handed')), false);
  assert(f.counted.some(m => JSON.stringify(m) === JSON.stringify(f.posts[1]!.messages)));
  assert.equal(readFileSync(join(f.journal, PERCEPTUAL_JOURNAL_FILE)).includes(Buffer.from('data:image/')), false);
});
