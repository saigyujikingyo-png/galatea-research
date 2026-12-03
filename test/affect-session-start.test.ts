import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { recordNativeAffectFact } from '../src/affect-event-input.ts';
import type { AffectNativeFact } from '../src/affect-event-input.ts';
import { loadLiveNetwork, readLiveNetwork, startLiveNetwork } from '../src/affect-live-network.ts';
import { FIXED_DECISION_POLICY, MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import type { DecisionPolicyParameters } from '../src/cognitive-decision-policy.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { HeardRecord } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock, processClock } from '../src/passive-time.ts';
import * as native from '../src/perceptual-cycle.ts';
import type { NativePerceptualAffectSession, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { PerceptualCyclePort } from '../src/perceptual-cycle-port.ts';

const BODY = 'session-synthetic-body', SESSION = 'session-synthetic-edge', CLOCK = 'session-synthetic-clock';
// Namespace access lets the retained old-source counterexample reach its missing START assertion.
const readSession = (native as { readNativePerceptualAffectSession(port: PerceptualCyclePort): NativePerceptualAffectSession | null })
  .readNativePerceptualAffectSession;
const sha = (value: unknown) => createHash('sha256').update(JSON.stringify(value)).digest('hex');
function blockFetch(t: TestContext) {
  const original = globalThis.fetch;
  globalThis.fetch = async () => { throw new Error('MUST_NOT_FETCH'); };
  t.after(() => { globalThis.fetch = original; });
}
function retained(t: TestContext, prefix: string) {
  const root = mkdtempSync(join(tmpdir(), prefix)); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root); return root;
}
function heard(seq = 2): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'Synthetic session words', confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null };
}
function nativeFixture(t: TestContext, mode: 'off' | 'record' | 'network' | 'both', initialSeconds = 1, directory?: string) {
  const facts: AffectNativeFact[] = []; let samples = 0;
  // Native custom readers use seconds; the session and event interface uses milliseconds.
  const wall = createManualLiveChoiceClock(100, () => { samples++; });
  const mono = createManualLiveChoiceClock(initialSeconds, () => { samples++; });
  const options: PerceptualCycleOptions = { instanceDirectory: directory ?? retained(t, 'affect-session-native-'),
    journalId: 'session-synthetic-journal', body: { body_id: BODY, label: 'Synthetic body' }, observationVersion: 'V2',
    clock: wall.sample, monotonic: mono.sample, send: () => 'not_sent',
    ...(mode === 'record' || mode === 'both' ? { affectEventSink(batch: readonly AffectNativeFact[]) { facts.push(...batch); } } : {}),
    ...(mode === 'network' || mode === 'both' ? { affectNetwork: true as const } : {}) };
  const owner = native.createPerceptualCycle(options); t.after(() => owner.close());
  const connect = (seq = 1) => owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } });
  return { owner, options, wall, mono, facts, connect, samples: () => samples };
}
function cp1Config(root: string, record = true, network = false, parameters: DecisionPolicyParameters = MODEL_ONLY_DECISION_POLICY): Cp1LocalBindingsConfig {
  const runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  return { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 2 },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: 'session-synthetic-journal', body: { body_id: BODY, label: 'Synthetic' },
      ...(record ? { affectEvents: { mode: 'record' as const } } : {}) },
    disclosure: 'BOUND_ROUTE', expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
      maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 2, hourly: 2, daily: 2 }, timeoutMs: 5000, maxInputTokens: 8192,
    decision: { parameters, seed: 1, initiative: false,
      modulation: { explorationTemperature: .6, proactiveThreshold: .55, restBias: .4, verbosity: .3, riskAversion: .65 },
      ...(network ? { affect: { mode: 'network' as const, manifestPath: join(root, 'missing-manifest.json'),
        weightsPath: join(root, 'missing-weights.f32'), weightsSha256: '0'.repeat(64) } } : {}) }, observationVersion: 'V2' };
}
function observations(directory: string) {
  return readdirSync(directory).filter(name => name.startsWith('cp1-observations-')).flatMap(name =>
    readFileSync(join(directory, name), 'utf8').trim().split('\n').filter(Boolean).map(line => JSON.parse(line)));
}
function openCp1(config: Cp1LocalBindingsConfig) {
  return createCp1LocalBindings(config, { send() { throw new Error('MUST_NOT_SEND'); } });
}

if (process.argv[2] === '--session-start-child') {
  globalThis.fetch = async () => { throw new Error('MUST_NOT_FETCH'); };
  process.once('message', (config: Cp1LocalBindingsConfig) => {
    let bindings: ReturnType<typeof openCp1> | undefined;
    try {
      const priorIds = new Set(observations(config.runDirectory).map(row => row.processId));
      const before = processClock(); bindings = openCp1(config); const after = processClock();
      const starts = observations(config.runDirectory).filter(row => row.phase === 'START' && !priorIds.has(row.processId));
      assert.equal(starts.length, 1);
      const start = starts[0], session = readSession(bindings.perception.port);
      const beforeReceive = observations(config.runDirectory).filter(row => row.processId === start.processId);
      const duplicate = bindings.perception.receive(heard(2)).outcome;
      const admitted = bindings.perception.receive(heard(3)).outcome;
      bindings.close();
      const rows = observations(config.runDirectory).filter(row => row.processId === start.processId);
      process.send!({ ok: true, pid: process.pid, before, after, start, session, beforeReceive, duplicate, admitted, rows }, () => process.disconnect());
    } catch (error) {
      bindings?.close(); process.exitCode = 1;
      process.send!({ ok: false, error: error instanceof Error ? error.message : String(error) }, () => process.disconnect());
    }
  });
} else {
  test('record-only CP1 START exposes the original session origin, not the first event or the logging boundary', t => {
    blockFetch(t);
    const config = cp1Config(retained(t, 'affect-session-cp1-')), before = processClock();
    const bindings = openCp1(config); t.after(() => bindings.close()); const after = processClock();
    const start = observations(config.runDirectory)[0];
    assert.equal(start.phase, 'START'); assert.equal(typeof start.affectSession?.startMs, 'number');
    assert.deepEqual(start.affectSession, readSession(bindings.perception.port));
    assert.equal(start.affectSession.timeBasis, 'CORE_MONOTONIC_MS');
    assert(start.affectSession.startMs >= before && start.affectSession.startMs <= after);
    assert(start.affectSession.startMs <= start.monotonicMs); assert.equal(start.affect, undefined);
    assert.equal(bindings.perception.receive(heard()).outcome, 'ADMITTED'); bindings.close();
    const rows = observations(config.runDirectory), facts = rows.filter(row => row.phase === 'AFFECT_EVENT');
    assert.deepEqual(rows.map(row => row.phase), ['START', 'AFFECT_EVENT', 'CLOSE']);
    assert.equal(facts.length, 1); assert.equal(facts[0].processId, start.processId);
    assert(facts[0].affect.fact.tMs >= start.affectSession.startMs);
    assert.equal(facts[0].affect.event, null); // No edge anchor: no current stimulus is invented.
  });

  test('record, network and both share the startup sample and retain the first thirty seconds of quiet', t => {
    for (const mode of ['record', 'network', 'both'] as const) {
      const f = nativeFixture(t, mode), info = readSession(f.owner.port)!;
      assert.deepEqual(info, { startMs: 1000, timeBasis: 'CORE_MONOTONIC_MS' }); assert(Object.isFrozen(info));
      assert.equal(Reflect.set(info, 'startMs', 31_000), false);
      const before = f.samples();
      for (let i = 0; i < 3; i++) assert.equal(readSession(f.owner.port), info);
      assert.equal(f.samples(), before);
      f.mono.advanceTo(31); f.wall.advanceTo(130); assert.equal(f.connect().outcome, 'ADMITTED');
      assert.equal(f.owner.receive(heard()).outcome, 'ADMITTED');
      const snapshot = f.owner.port.capture(), beforeRead = f.samples();
      assert.equal(readSession(f.owner.port), info);
      const captured = native.consumeNativePerceptualAffect(f.owner.port, snapshot);
      const events = mode === 'record' ? f.facts.flatMap(fact => {
        const e = recordNativeAffectFact(fact).event; return e === null ? [] : [e];
      }) : captured!.events;
      assert.equal(f.samples(), beforeRead); assert.equal(events.length, 1); assert.equal(events[0]!.tMs, 31_000);
      if (mode === 'record') assert.equal(captured, null); // Recording does not allocate a network queue.
      else {
        assert.equal(captured!.startMs, info.startMs);
        assert.deepEqual(native.consumeNativePerceptualAffect(f.owner.port, snapshot)!.events, []);
      }
      // A one-unit synthetic network driven only by gap distinguishes start=1000 from firstEvent=31000.
      const data = new Float32Array(76); data[59] = 1; data[69] = 5000;
      const bytes = new Uint8Array(data.buffer), digest = createHash('sha256').update(bytes).digest('hex');
      const weights = loadLiveNetwork({ format: 'affect-live-n1', hidden: 1, inputs: 20, weightsSha256: digest }, bytes, digest);
      const result = readLiveNetwork(weights, startLiveNetwork(weights, info.startMs), 31_000, events);
      const expected = .5 * Math.tanh(Math.log1p(30) / Math.log1p(3600));
      assert(Math.abs(result.session.hidden[0]! - expected) < 1e-12);
      assert.equal(readLiveNetwork(weights, startLiveNetwork(weights, 31_000), 31_000, events).session.hidden[0], 0);
      if (mode !== 'network') {
        f.owner.port.commit({ requestId: 'synthetic-output', snapshot: f.owner.port.capture(), validateBeforeSend: () => true,
          action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'Synthetic reply' } } });
        assert(f.facts.some(fact => fact.kind === 'dispatch'));
        assert(f.facts.every(fact => fact.tMs >= info.startMs));
      }
    }
  });

  test('native session inspection cannot invoke a forged capture or add clocks, coverage or prompt bytes', t => {
    const run = (mode: 'off' | 'record') => {
      const f = nativeFixture(t, mode); assert.equal(f.connect().outcome, 'ADMITTED'); f.owner.receive(heard());
      const snapshot = f.owner.port.capture(), before = f.samples();
      const info = readSession(f.owner.port); assert.equal(f.samples(), before);
      assert.equal(native.consumeNativePerceptualAffect(f.owner.port, snapshot), null);
      return { info, text: snapshot.text, digest: snapshot.digest, samples: f.samples() };
    };
    const off = run('off'), record = run('record'); assert.equal(off.info, null);
    assert.deepEqual({ ...record, info: null }, off);
    let called = 0;
    const forged = { get capture() { called++; throw new Error('MUST_NOT_CALL'); } } as unknown as PerceptualCyclePort;
    assert.equal(readSession(forged), null); assert.equal(called, 0);
  });

  test('reopening the native journal starts a fresh clock origin and never replays recorded or queued facts', t => {
    const first = nativeFixture(t, 'both', 10); first.connect(); first.mono.advanceTo(11); first.owner.receive(heard());
    assert.equal(readSession(first.owner.port)!.startMs, 10_000); first.owner.close();
    const second = nativeFixture(t, 'both', 1, first.options.instanceDirectory);
    assert.deepEqual(readSession(second.owner.port), { startMs: 1000, timeBasis: 'CORE_MONOTONIC_MS' });
    assert.equal(second.facts.length, 0);
    assert.deepEqual(native.consumeNativePerceptualAffect(second.owner.port, second.owner.port.capture())!.events, []);
    assert.equal(second.owner.receive(heard()).outcome, 'DUPLICATE'); assert.equal(second.facts.length, 0);
    second.mono.advanceTo(2); assert.equal(second.connect(10).outcome, 'ADMITTED');
    assert.equal(second.owner.receive(heard(11)).outcome, 'ADMITTED');
    const captured = native.consumeNativePerceptualAffect(second.owner.port, second.owner.port.capture())!;
    assert.equal(captured.startMs, 1000); assert.equal(captured.events.length, 1); assert.equal(captured.events[0]!.tMs, 2000);
  });

  test('CP1 network startup reports the complete captured policy and literal all-zero weights without changing caller parameters', t => {
    blockFetch(t);
    const tiny = { ...MODEL_ONLY_DECISION_POLICY, weights: { ...MODEL_ONLY_DECISION_POLICY.weights,
      REST: [0, 0, 2 ** -40, 0, 0] as const } };
    for (const [parameters, zero] of [[MODEL_ONLY_DECISION_POLICY, true],
      [{ ...MODEL_ONLY_DECISION_POLICY, temperatureBase: .7, temperatureSlope: .6, selection: 'top' }, true],
      [FIXED_DECISION_POLICY, false], [tiny, false]] as const) {
      const config = cp1Config(retained(t, 'affect-session-policy-'), false, true, parameters);
      const expected = JSON.stringify(config.decision.parameters), bindings = openCp1(config); t.after(() => bindings.close());
      const start = observations(config.runDirectory)[0];
      assert.equal(start.affect.decisionWeightsAllZero, zero);
      assert.equal(start.affect.decisionParametersSha256, sha(parameters));
      assert.equal(JSON.stringify(config.decision.parameters), expected);
      assert.equal(start.affect.loaded, false); // Even an unavailable network retains truthful operator diagnostics.
      assert.deepEqual(start.affectSession, readSession(bindings.perception.port));
      bindings.close();
    }
  });

  test('absent and explicit off keep equivalent startup metadata outside fresh identities and timestamps', t => {
    blockFetch(t);
    const run = (off: boolean) => {
      const c = cp1Config(retained(t, 'affect-session-off-'), false);
      const config = off ? { ...c, decision: { ...c.decision, affect: { mode: 'off' as const } } } : c;
      const bindings = openCp1(config); t.after(() => bindings.close()); bindings.close();
      const rows = observations(config.runDirectory);
      assert.equal(readSession(bindings.perception.port), null);
      assert.equal(Object.hasOwn(rows[0], 'affectSession'), false); assert.equal(Object.hasOwn(rows[0], 'affect'), false);
      assert.match(rows[0].run.id, /^[0-9a-f-]{36}$/);
      assert(rows.every(row => row.processId === rows[0].processId));
      return rows.map(({ processId, wallTimeMs, monotonicMs, ...row }) => ({ ...row,
        ...(row.run === undefined ? {} : { run: { ...row.run, id: 'SYNTHETIC_GENERATED_RUN_ID' } }) }));
    };
    assert.deepEqual(run(false), run(true));
  });

  test('a cold CP1 Node binds its new session to the existing process identity without replaying historical affect', async t => {
    blockFetch(t);
    const root = retained(t, 'affect-session-cold-'), config = cp1Config(root), bindings = openCp1(config);
    t.after(() => bindings.close()); bindings.perception.receive(heard()); bindings.close();
    const old = observations(config.runDirectory)[0];
    const reopened: Cp1LocalBindingsConfig = { ...config, mode: 'open', run: old.run, authority: { ...config.authority, mode: 'open' } };
    const child = fork(fileURLToPath(import.meta.url), ['--session-start-child'], { stdio: ['ignore', 'pipe', 'pipe', 'ipc'],
      serialization: 'advanced', timeout: 15_000, execArgv: process.execArgv.filter(arg => !arg.startsWith('--test')), env: process.env });
    t.after(() => { if (child.exitCode === null && child.signalCode === null) child.kill(); });
    let stdout = '', stderr = '', result: any;
    child.stdout!.on('data', data => { stdout += data; }); child.stderr!.on('data', data => { stderr += data; });
    child.on('message', value => { result = value; });
    const settled = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve, reject) => {
      child.once('error', reject); child.once('close', (code, signal) => resolve({ code, signal }));
    });
    // Only this newly generated KeySet crosses RAM IPC; never argv, environment, logs or a config file.
    child.send(reopened);
    const terminal = await settled;
    writeFileSync(join(root, 'child.stdout.log'), stdout); writeFileSync(join(root, 'child.stderr.log'), stderr);
    writeFileSync(join(root, 'child-receipt.json'), JSON.stringify({ pid: child.pid, ...terminal, result }, null, 2));
    assert.equal(terminal.code, 0, stderr); assert.equal(terminal.signal, null); assert.equal(result?.ok, true, result?.error);
    assert.equal(result.pid, child.pid); assert.notEqual(result.start.processId, old.processId);
    assert.deepEqual(result.beforeReceive.map((row: any) => row.phase), ['START']);
    assert.deepEqual(result.start.affectSession, result.session);
    assert(result.session.startMs >= result.before && result.session.startMs <= result.after);
    assert.equal(result.duplicate, 'DUPLICATE'); assert.equal(result.admitted, 'ADMITTED');
    assert.deepEqual(result.rows.map((row: any) => row.phase), ['START', 'AFFECT_EVENT', 'CLOSE']);
    const fact = result.rows[1]; assert.equal(fact.processId, result.start.processId);
    assert(fact.affect.fact.tMs >= result.session.startMs); assert.equal(fact.affect.fact.ref.seq, 3);
  });
}
