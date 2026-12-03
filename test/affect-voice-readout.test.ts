import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough, Writable } from 'node:stream';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { captureAffectVoiceConfig, projectAffectVoice, NEUTRAL_AFFECT_VOICE } from '../src/affect-voice-readout.ts';
import type { AffectVoiceConfig, VoiceModulationCommand } from '../src/affect-voice-readout.ts';
import { failLiveNetworkN2, liveNetworkN2TensorLayout, loadLiveNetworkN2, readLiveNetworkN2, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Session } from '../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION, nativeEventForN2 } from '../src/affect-feature-input.ts';
import { captureCognitiveCycleConfig, createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { bindNativePerceptualAffectContinuous, createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { PERCEPTUAL_JOURNAL_FILE } from '../src/perceptual-journal.ts';
import { runPerceptualStdio } from '../src/perceptual-stdio.ts';
import type { PerceptualBindingsFactory } from '../src/perceptual-stdio.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';

const VOICE: AffectVoiceConfig = { version: 'affect-voice-v1', ttlMs: 5000 };
const BODY = 'synthetic-voice-body', SESSION = 'synthetic-voice-session', CLOCK = 'synthetic-clock';
const MODULATION = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
function root(t: TestContext) {
  const path = mkdtempSync(join(tmpdir(), 'affect-voice-')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + path); return path;
}
function model() {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const, physiologyProfile: 'P16-v1' as const };
  const rows = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(rows.reduce((n, r) => n + r.length, 0) * 4);
  const put = (name: string, i: number, value: number) => bytes.writeFloatLE(value, 4 * (rows.find(r => r.name === name)!.offset + i));
  for (const r of rows) if (r.name.endsWith('.tauMs')) put(r.name, 0, 60000);
  put('groups.P16.weight', 0, 2); put('groups.native19.weight', 0, 2); put('layers.0.weight_ih', 2, 1);
  for (let i = 0; i < 7; i++) put('heads.weight', i, 4);
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest = { format: 'affect-live-n2', ...shape, weightsSha256: sha, measurementProfile: 'source-sample-v1',
    physiologyMaxAgeMs: 30000, sourceVersions: { native19: NATIVE_N2_SOURCE_VERSION, B12: 'synthetic-b', D6: 'synthetic-d',
      E64: 'disabled', P16: 'core-physiology/1' }, e64Binding: null };
  return { weights: loadLiveNetworkN2(manifest, bytes, sha), manifest, bytes, sha };
}
function physiology(seq: number, atMs: number) {
  return { sourceVersion: 'core-physiology/1' as const, ownerEpoch: 'synthetic-owner', clockDomain: 'synthetic-ms',
    configDigest: '1'.repeat(64), sampleSeq: seq, atMs, values: [.8, .2, 0, 1, 0, 0, atMs / 1000, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    known: [true, true, true, true, true, false, true, true, true, true, false, false, true, true, true, true] };
}
function fixture(t: TestContext, options: { enabled?: boolean; port?: boolean; send?: PerceptualCycleOptions['sendVoiceModulation'] } = {}) {
  const directory = root(t), packets: VoiceModulationCommand[] = []; let samples = 0, actions = 0;
  const clock = createManualLiveChoiceClock(0, () => { samples++; });
  const owner = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-voice-journal',
    body: { body_id: BODY, label: 'Synthetic' }, observationVersion: 'V2', affectNetwork: 'n2', physiology: true,
    clock: clock.sample, monotonic: clock.sample, send: () => { actions++; return 'handed_over'; },
    ...(options.enabled === false ? {} : { voiceModulation: VOICE }),
    ...(options.port === false ? {} : { sendVoiceModulation: options.send ?? (packet => { packets.push(packet); return 'handed_over'; }) }) });
  t.after(() => owner.close());
  const echo = (session = SESSION, seq = 0) => owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session, seq,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: clock.sample() } });
  return { owner, clock, echo, packets, directory, samples: () => samples, actions: () => actions };
}
function runtime(t: TestContext, f: ReturnType<typeof fixture>, predicted = true) {
  const m = model();
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-voice-self', primaryLanguage: 'en', facts: [],
    scopeIdentity: { tenantId: 'synthetic', subjectId: 'synthetic', personaId: 'synthetic', relationshipId: 'synthetic' } } });
  const r = createCognitiveCycleRuntime(captureCognitiveCycleConfig({
    context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 65536, tokenizerId: 'synthetic', countMessages: () => 1 },
    self: () => self.context({ kind: 'identity' }), perception: f.owner.port, diagnostics: { version: 'V2', maxBytes: 65536 },
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 1, read: () => ({ modulation: MODULATION, initiative: false }),
      affect: { mode: 'network-n2', weights: m.weights, ...(predicted ? {} : { usePredictedModulation: false as const }) } },
  })); t.after(() => r.dispose()); return r;
}

test('closed opt-in and pure five-field readout preserve source time and neutral defaults', () => {
  assert.equal(captureAffectVoiceConfig(undefined), undefined);
  assert.deepEqual(captureAffectVoiceConfig(VOICE), VOICE);
  for (const v of [{ ...VOICE, ttlMs: 0 }, { ...VOICE, ttlMs: 60001 }, { ...VOICE, ttlMs: NaN },
    { ...VOICE, extra: 1 }, { version: 'other', ttlMs: 1000 }, { ...VOICE, get ttlMs(): number { throw new Error('GETTER'); } }])
    assert.throws(() => captureAffectVoiceConfig(v), /AFFECT_VOICE_CONFIG/);
  const live = { atMs: 123, mode: 'live' as const, modulation: { ...MODULATION, verbosity: .3, restBias: .2 } };
  assert.deepEqual(projectAffectVoice(live), { asOfMs: 123, source: 'n2-engineering', values: { ...NEUTRAL_AFFECT_VOICE,
    backchannel_length: .3, backchannel_strength: .8 } });
  assert.deepEqual(projectAffectVoice({ ...live, mode: 'fallback' })?.values, NEUTRAL_AFFECT_VOICE);
  assert.equal(projectAffectVoice({ ...live, modulation: { ...MODULATION, verbosity: NaN } }), null);
  assert.equal(projectAffectVoice(null), null);
});

test('disabled cycle adds no publisher, send, sample or journal row', t => {
  const f = fixture(t, { enabled: false }); assert.equal(f.owner.publishVoiceModulation, undefined);
  assert.equal(f.echo().outcome, 'ADMITTED'); runtime(t, f); f.owner.observePhysiology!(physiology(0, 0));
  assert.equal(f.packets.length, 0); assert.equal(f.actions(), 0);
});

test('actual native n2 runtime supplies nonneutral voice from existing physiology state without another tick', t => {
  const f = fixture(t); runtime(t, f); assert.equal(f.echo().outcome, 'ADMITTED');
  f.owner.observePhysiology!(physiology(0, 0));
  const journalBefore = readFileSync(join(f.directory, PERCEPTUAL_JOURNAL_FILE)), samples = f.samples();
  assert.equal(f.owner.publishVoiceModulation!().status, 'handed_over');
  const p = f.packets[0]!; assert.equal(p.source, 'affect-voice-v1:n2-engineering');
  assert(p.values.backchannel_length < .5); assert(p.values.backchannel_strength > .5);
  assert.deepEqual([p.values.patience, p.values.overlap_tolerance, p.values.backchannel_rate], [.5, .5, .3]);
  assert.equal(p.ttl_s, 5); assert.equal(p.generation, 1);
  assert(!Object.hasOwn(p, 'action')); assert(!Object.hasOwn(p, 'nonce'));
  assert.equal(f.owner.publishVoiceModulation!().code, 'DUPLICATE');
  assert.equal(f.samples(), samples); assert.equal(f.actions(), 0);
  assert.deepEqual(readFileSync(join(f.directory, PERCEPTUAL_JOURNAL_FILE)), journalBefore);
});

test('source age is deducted once; polling cannot renew a queued or expired state', t => {
  const f = fixture(t); runtime(t, f); f.echo(); f.owner.observePhysiology!(physiology(0, 0));
  f.clock.advanceTo(2); const first = f.owner.publishVoiceModulation!();
  assert.equal(first.sourceAsOfMs, 0); assert.equal(f.packets[0]!.ttl_s, 3);
  f.clock.advanceTo(3); assert.equal(f.owner.publishVoiceModulation!().code, 'DUPLICATE');
  f.clock.advanceTo(6); assert.equal(f.owner.publishVoiceModulation!().status, 'not_sent'); assert.equal(f.packets.length, 1);
  const old = fixture(t); runtime(t, old); old.echo(); old.owner.observePhysiology!(physiology(0, 0));
  old.clock.advanceTo(5); assert.equal(old.owner.publishVoiceModulation!().code, 'EXPIRED'); assert.equal(old.packets.length, 0);
});

test('new committed input updates generation while a new session never inherits the old neural source', t => {
  const f = fixture(t), r = runtime(t, f); f.echo(); f.owner.observePhysiology!(physiology(0, 0));
  f.owner.publishVoiceModulation!(); f.clock.advanceTo(1); f.owner.observePhysiology!(physiology(1, 1000));
  f.owner.publishVoiceModulation!(); assert.equal(f.packets[1]!.generation, 2);
  assert.equal(f.echo('synthetic-new-session').outcome, 'ADMITTED');
  f.owner.publishVoiceModulation!(); assert.deepEqual(f.packets[2]!.values, NEUTRAL_AFFECT_VOICE);
  f.clock.advanceTo(2); f.owner.observePhysiology!(physiology(2, 2000)); f.owner.publishVoiceModulation!();
  assert.equal(f.packets.length, 3, 'old recurrent owner cannot rebind itself to the new link');
  r.dispose(); runtime(t, f); f.clock.advanceTo(3); f.owner.observePhysiology!(physiology(3, 3000));
  f.owner.publishVoiceModulation!(); assert.equal(f.packets.at(-1)!.source, 'affect-voice-v1:n2-engineering');
  assert(f.packets.at(-1)!.generation > 3);
});

test('missing owner and explicit representation-only mode stay neutral, with no hand-set fallback', t => {
  for (const bind of [false, true]) {
    const f = fixture(t); if (bind) runtime(t, f, false); f.echo(); f.owner.observePhysiology!(physiology(0, 0));
    f.owner.publishVoiceModulation!(); assert.deepEqual(f.packets[0]!.values, NEUTRAL_AFFECT_VOICE);
    assert.equal(f.packets[0]!.source, 'affect-voice-v1:neutral');
  }
});

test('numeric n2 fallback is neutral and not a voice-head inference', t => {
  const f = fixture(t), w = model().weights; let state = startLiveNetworkN2(w, 0);
  const binding = bindNativePerceptualAffectContinuous(f.owner.port, { physiologyProfile: 'P16-v1',
    consume(input) { state = readLiveNetworkN2(w, state, input.asOfMs,
      (input.n2Events ?? []).map(e => 'arrivalMs' in e ? e : nativeEventForN2(e))).session; },
    capture: () => state, peekVoice: () => state }); assert(binding); t.after(() => binding.close());
  f.echo(); f.owner.observePhysiology!(physiology(0, 0)); f.owner.publishVoiceModulation!();
  f.clock.advanceTo(1); state = failLiveNetworkN2(state, 1000); f.owner.publishVoiceModulation!();
  assert.equal(f.packets.length, 2); assert.deepEqual(f.packets[1]!.values, NEUTRAL_AFFECT_VOICE);
  assert.equal(f.owner.publishVoiceModulation!().code, 'DUPLICATE');
});

test('missing typed port, close and original journal fence cannot send', t => {
  const missing = fixture(t, { port: false }); missing.echo();
  assert.equal(missing.owner.publishVoiceModulation!().code, 'PORT_UNAVAILABLE'); assert.equal(missing.actions(), 0);
  const closed = fixture(t); closed.echo(); closed.owner.close();
  assert.equal(closed.owner.publishVoiceModulation!().code, 'NOT_CURRENT'); assert.equal(closed.packets.length, 0);
  const fenced = fixture(t); fenced.echo(); appendFileSync(join(fenced.directory, PERCEPTUAL_JOURNAL_FILE), '{}\n');
  assert.equal(fenced.echo(SESSION, 1).outcome, 'REFUSED');
  assert.equal(fenced.owner.publishVoiceModulation!().code, 'NOT_CURRENT'); assert.equal(fenced.packets.length, 0);
});

test('reentrant transport and ambiguous handoff are consumed once without an action retry', t => {
  let f: ReturnType<typeof fixture>; let calls = 0;
  f = fixture(t, { send: () => { calls++; assert.equal(f.owner.publishVoiceModulation!().code, 'NOT_CURRENT'); throw new Error('SYNTHETIC_HANDOFF_UNKNOWN'); } });
  f.echo(); assert.equal(f.owner.publishVoiceModulation!().status, 'unknown');
  assert.equal(f.owner.publishVoiceModulation!().code, 'DUPLICATE'); assert.equal(calls, 1); assert.equal(f.actions(), 0);
});

test('read callback reentrancy cannot publish twice or survive a close', t => {
  const f = fixture(t), w = model().weights; let state: LiveNetworkN2Session = startLiveNetworkN2(w, 0);
  let close = false;
  const binding = bindNativePerceptualAffectContinuous(f.owner.port, { physiologyProfile: 'P16-v1',
    consume(input) { state = readLiveNetworkN2(w, state, input.asOfMs,
      (input.n2Events ?? []).map(e => 'arrivalMs' in e ? e : nativeEventForN2(e))).session; },
    capture: () => state, peekVoice() { assert.equal(f.owner.publishVoiceModulation!().code, 'NOT_CURRENT'); if (close) f.owner.close(); return state; } });
  assert(binding); t.after(() => binding.close()); f.echo(); f.owner.observePhysiology!(physiology(0, 0));
  f.owner.publishVoiceModulation!(); assert.equal(f.packets.length, 1);
  f.clock.advanceTo(1); f.owner.observePhysiology!(physiology(1, 1000)); close = true;
  assert.equal(f.owner.publishVoiceModulation!().code, 'NOT_CURRENT'); assert.equal(f.packets.length, 1);
});

function cp1Config(t: TestContext): Cp1LocalBindingsConfig {
  const directory = root(t), runDirectory = join(directory, 'run'); mkdirSync(runDirectory);
  return { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(directory, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 2 },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: 'synthetic-journal', body: { body_id: BODY, label: 'Synthetic' } },
    disclosure: 'BOUND_ROUTE', observationVersion: 'V2', expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
      maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(directory, 'MUST_NOT_EXECUTE'), assetRoot: join(directory, 'MUST_NOT_READ'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 2, hourly: 2, daily: 2 }, timeoutMs: 5000, maxInputTokens: 8192,
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 1, initiative: false, modulation: { ...MODULATION, verbosity: .1 } } };
}
function startup(config: Cp1LocalBindingsConfig) {
  return JSON.parse(readFileSync(join(config.runDirectory, readdirSync(config.runDirectory).find(n => n.startsWith('cp1-observations-'))!), 'utf8').trim().split('\n')[0]!);
}

test('actual CP1 opt-in binds native post-receive outlet; off/default and unavailable artifacts stay explicit', t => {
  for (const mode of ['default', 'off', 'missing', 'no-port'] as const) {
    const base = cp1Config(t), config: Cp1LocalBindingsConfig = { ...base,
      ...(mode === 'default' ? {} : { voiceModulation: VOICE }),
      decision: { ...base.decision, ...(mode === 'missing' ? { affect: { mode: 'network-n2', manifestPath: join(base.runDirectory, 'missing.json'),
        weightsPath: join(base.runDirectory, 'missing.f32'), weightsSha256: '0'.repeat(64) } as const } : { affect: { mode: 'off' as const } }) } };
    const packets: VoiceModulationCommand[] = [];
    const bindings = createCp1LocalBindings(config, { send: () => { throw new Error('NO_ACTION'); },
      ...(mode === 'no-port' ? {} : { sendVoiceModulation: (p: VoiceModulationCommand) => { packets.push(p); return 'handed_over' as const; } }) });
    t.after(() => bindings.close());
    const echo = bindings.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 0,
      nonce: bindings.perception.probe().nonce, clocks: { [CLOCK]: 0 } }); assert.equal(echo.outcome, 'ADMITTED');
    bindings.afterReceive?.(echo); const meta = startup(config);
    if (mode === 'default') { assert.equal(meta.voiceModulation, undefined); assert.equal(bindings.perception.publishVoiceModulation, undefined); }
    else { assert.equal(meta.voiceModulation.trainedVoiceHead, false); assert.equal(meta.voiceModulation.portAvailable, mode !== 'no-port'); }
    if (mode === 'off' || mode === 'missing') { assert.equal(packets.length, 1); assert.deepEqual(packets[0]!.values, NEUTRAL_AFFECT_VOICE); }
    else assert.equal(packets.length, 0);
  }
});

test('CP1 validates the whole new option before authority/files; no getter or implicit V2', t => {
  const base = cp1Config(t);
  for (const input of [{ ...VOICE, ttlMs: 0 }, { ...VOICE, bogus: true }, { ...VOICE, get ttlMs(): number { throw new Error('GETTER'); } }]) {
    assert.throws(() => createCp1LocalBindings({ ...base, voiceModulation: input }, { send: () => 'not_sent' }), /AFFECT_VOICE_CONFIG/);
    assert.equal(existsSync(base.authority.directory), false);
  }
  const { observationVersion: _version, ...legacy } = base;
  assert.throws(() => createCp1LocalBindings({ ...legacy, voiceModulation: VOICE }, { send: () => 'not_sent' }), /REQUIRES_V2/);
  assert.throws(() => createCp1LocalBindings({ ...base, get voiceModulation(): AffectVoiceConfig { throw new Error('GETTER'); } },
    { send: () => 'not_sent' }), /VOICE_MODULATION_CONFIG/);
  assert.equal(existsSync(base.authority.directory), false);
});

test('stdio emits the original command frame through the separate typed port and refuses queued/closed snapshots', async t => {
  const input = new PassThrough(), chunks: string[] = []; let hold = false;
  const captured: { ports: Parameters<PerceptualBindingsFactory>[0] | null; held: (() => void) | null } = { ports: null, held: null };
  const output = new Writable({ write(chunk, _encoding, callback) { chunks.push(chunk.toString()); if (hold) captured.held = callback; else callback(); } });
  const config = cp1Config(t), packets: VoiceModulationCommand[] = [];
  const done = runPerceptualStdio({ input, output, createBindings(p) { captured.ports = p;
    return createCp1LocalBindings({ ...config, voiceModulation: VOICE }, { ...p, sendVoiceModulation(command) {
      packets.push(command); return p.sendVoiceModulation!(command);
    } }); } });
  await new Promise<void>(resolve => setImmediate(resolve));
  const first = JSON.parse(chunks[0]!); assert.equal(first.type, 'probe');
  input.write(JSON.stringify({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 0,
    nonce: first.probe.nonce, clocks: { [CLOCK]: 0 } }) + '\n');
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(packets.length, 1);
  assert.deepEqual(chunks.map(s => JSON.parse(s)).find(v => v.type === 'command'), { type: 'command', command: packets[0] });
  assert(captured.ports); const sendVoice = captured.ports.sendVoiceModulation; assert(sendVoice);
  hold = true; output.write('synthetic held bytes');
  assert.equal(sendVoice(packets[0]!), 'not_sent');
  assert(captured.held); captured.held(); hold = false; input.end();
  assert.equal((await done).reason, 'EOF'); assert.equal(sendVoice(packets[0]!), 'not_sent');
});


test('CP1 loaded native n2 reaches its actual post-receive port from admitted synthetic hearing', t => {
  const base = cp1Config(t), m = model(), manifestPath = join(base.runDirectory, 'synthetic-n2.json'), weightsPath = join(base.runDirectory, 'synthetic-n2.f32');
  writeFileSync(manifestPath, JSON.stringify(m.manifest)); writeFileSync(weightsPath, m.bytes);
  const config: Cp1LocalBindingsConfig = { ...base, voiceModulation: VOICE,
    decision: { ...base.decision, affect: { mode: 'network-n2', manifestPath, weightsPath, weightsSha256: m.sha } } };
  const packets: VoiceModulationCommand[] = [];
  const bindings = createCp1LocalBindings(config, { send: () => { throw new Error('NO_ACTION'); },
    sendVoiceModulation(packet) { packets.push(packet); return 'handed_over'; } }); t.after(() => bindings.close());
  const echo = bindings.perception.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 0,
    nonce: bindings.perception.probe().nonce, clocks: { [CLOCK]: 0 } }); assert.equal(echo.outcome, 'ADMITTED');
  bindings.afterReceive!(echo);
  // The genuine production post-receive callback is invoked synchronously; no Host
  // opportunity/model request is scheduled by this isolated assembly test.
  const result = bindings.perception.receive({ iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: 1,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 0, t_end: 0, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: 1,
    content: 'Synthetic utterance', confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null });
  assert.equal(result.outcome, 'ADMITTED'); bindings.afterReceive!(result);
  const p = packets.at(-1)!; assert.equal(p.source, 'affect-voice-v1:n2-engineering');
  assert(p.values.backchannel_length < .5); assert(p.values.backchannel_strength > .5);
  assert(p.ttl_s > 0 && p.ttl_s <= 5); assert.equal(startup(config).affect.loaded, true);
  bindings.afterReceive!(result); assert.equal(packets.at(-1), p, 'the same admitted source is not a renewed snapshot');
  assert.equal(startup(config).tokenizer.missAttempts, 0);
});
