/** Source-time study. Original Host/owner/encoder/labeler; no training or device entry. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { captureActionValueGoal, loadActionValue } from '../../src/cognitive-action-value.ts';
import type { ActionValueGoal } from '../../src/cognitive-action-value.ts';
import { loadLiveNetworkN2 } from '../../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../../src/affect-feature-input.ts';
import { DECISION_OPTIONS } from '../../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY } from '../../src/cognitive-decision-policy.ts';
import type { DecisionV5 } from '../../src/cognitive-effector-decision.ts';
import { TASK_FEEDBACK_PROFILE, TASK_FEEDBACK_SOURCE_VERSION } from '../../src/task-feedback-input.ts';
import { labelNativeHorizons } from '../affect-live-n1/native-labels.ts';
import { collectNativeLoopScene } from '../affect-live-n2/native-loop.ts';
import type { NativeLoopResearch, NativeLoopScenario, NativeLoopStep } from '../affect-live-n2/native-loop.ts';

const HERE = fileURLToPath(new URL('.', import.meta.url)), SOURCE = resolve(HERE, '../..');
const START = 1_000_000, BEHAVIOR = 'source-time-write1-sha256-family-opportunity-mu-v1';
const OUTPUT_TERMINAL_MS = 1000;
const sha = (x: Uint8Array | string) => createHash('sha256').update(x).digest('hex');
const write = (path: string, value: unknown) => writeFileSync(path, JSON.stringify(value, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
const neutral = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 });
const parameters = Object.freeze({ ...FIXED_DECISION_POLICY, temperatureBase: .7, temperatureSlope: 0, selection: 'top' as const });
type Option = 'SPEAK' | 'ASK' | 'SILENT';
export type Spec = Readonly<{ sceneId: string; familyId: string; task: 'retention-result' | 'revision-result';
  split: 'train' | 'dev' | 'test'; muSeed: number; opportunitiesMs: readonly number[]; endMs: number;
  initialDesiredOutcome: number; historyClearanceSign: number; density: 1 | 4 | 16;
  featureOrder: 'BD' | 'DB'; suite: 'primary' | 'late-first-source' | 'correction'; probeKind: 'goal_set' | 'achieved' | 'not-achieved' | null;
  feedbackDelayMs: number; probeSubmitMs: number | null; baseSceneId: string }>;
type Emission = Readonly<{ localIndex: number; atMs: number; kind: string; goal: ActionValueGoal;
  completionOutcome?: number | null; effort?: number; interruption?: number; coverage?: string }>;
type Reply = { id: number; pid: number; ok: true; goal?: ActionValueGoal; emissions?: Emission[]; steps?: NativeLoopStep[];
  frames?: unknown[]; producerCounts?: unknown; specs?: Spec[]; producerPins?: Record<string, string>; sourceVersions?: Record<string, string> };
type Choice = { id: string; atMs: number; eventCut: number; goal: ActionValueGoal; option: Option;
  selectionRef: string; actionRef: string | null; execution: 'confirmed' | 'not_sent' | 'unknown';
  worldStart: number; worldKnown: boolean };

/** New study's 128-update file boundary; the old 96-update loader is not weakened. */
export function loadTaskBundle(directory: string, expected: string) {
  const root = resolve(directory), bytes = readFileSync(join(root, 'bundle.json'));
  assert.equal(sha(bytes), expected); const b = JSON.parse(bytes.toString('utf8'));
  assert.equal(b.format, 'affect-action-value-bundle-v1'); assert.equal(b.arm, 'MC');
  assert.ok(Number.isSafeInteger(b.seed) && b.seed >= 0); assert.equal(b.updates, 128);
  const backboneBytes = readFileSync(join(root, 'backbone/manifest.json'));
  assert.equal(sha(backboneBytes), b.backbone.manifestSha256);
  const manifest = JSON.parse(backboneBytes.toString('utf8'));
  const backbone = loadLiveNetworkN2(manifest, readFileSync(join(root, 'backbone/weights.f32')), b.backbone.weightsSha256);
  assert.deepEqual([backbone.hidden, backbone.projection, backbone.layers, backbone.gainMode], [16, 64, 1, 'learned']);
  assert.equal(backbone.e64Binding, null); assert.equal(backbone.taskFeedbackProfile, TASK_FEEDBACK_PROFILE);
  assert.equal(backbone.measurementProfile, 'source-sample-v1'); assert.equal(backbone.inputUnits, 'physical-units-v1');
  assert.equal(manifest.transitionProfile, 'rms-bounded-v1');
  assert.ok(manifest.writeProfile === undefined || manifest.writeProfile === 'source-time-split-v1');
  const factor = manifest.writeProfile === undefined ? 'bounded-chrono' : 'source-time-split';
  assert.notEqual(b.value, null);
  const qBytes = readFileSync(join(root, 'value/manifest.json')); assert.equal(sha(qBytes), b.value.manifestSha256);
  const q = JSON.parse(qBytes.toString('utf8'));
  assert.deepEqual(q.backbone, { format: manifest.format, manifestSha256: sha(backboneBytes), weightsSha256: backbone.sha256 });
  assert.equal(q.target, 'monte-carlo'); assert.equal(q.hidden, backbone.hidden);
  assert.deepEqual(q.supportedOptions, ['SPEAK', 'ASK', 'SILENT']);
  const value = loadActionValue(q, readFileSync(join(root, 'value/weights.f32')), b.value.weightsSha256);
  return Object.freeze({ root, sha256: expected, arm: 'MC' as const, factor, seed: b.seed as number, backbone, value });
}
type Bundle = ReturnType<typeof loadTaskBundle>;

/** Sequential owned world child. The interpreter must report the spawned identity. */
export function worldBridge(python: string, edgeSource: string, output: string, checkDeadline: () => void, openTest = false) {
  const argv = ['-B', join(HERE, 'world.py'), '--serve-edge-source', resolve(edgeSource), ...(openTest ? ['--open-test'] : [])];
  const child = spawn(python, argv, { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'],
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONUTF8: '1', CUDA_VISIBLE_DEVICES: '',
      OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1', OPENBLAS_NUM_THREADS: '1' } });
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity })[Symbol.asyncIterator]();
  const started = performance.now(); let serial = 0, stderr = '', reportedPid: number | null = null, ended = false;
  let spawnError: string | null = null;
  child.stdin.on('error', () => { /* Pending write and original owned close retain the failure. */ });
  child.stderr.on('data', chunk => { stderr += String(chunk); if (stderr.length > 1_000_000) child.kill('SIGTERM'); });
  const closed = new Promise<{ code: number | null; signal: string | null }>(done => {
    child.on('error', () => { spawnError = 'WORLD_SPAWN_FAILED'; });
    child.once('close', (code, signal) => { ended = true; done({ code, signal }); });
  });
  async function bounded<T>(promise: Promise<T>, ms: number): Promise<T> {
    let timer: NodeJS.Timeout | undefined;
    try { return await Promise.race([promise, new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error('WORLD_TIMEOUT')), ms); })]); }
    finally { if (timer !== undefined) clearTimeout(timer); }
  }
  async function request(op: string, fields: Record<string, unknown> = {}): Promise<Reply> {
    checkDeadline(); assert.ok(!ended, 'WORLD_EXITED'); const id = ++serial;
    await new Promise<void>((done, fail) => child.stdin.write(JSON.stringify({ id, op, ...fields }) + '\n', e => e ? fail(e) : done()));
    const line = await bounded(lines.next(), 10000); assert.equal(line.done, false, 'WORLD_EOF');
    assert.ok(line.value!.length < 2_000_000, 'WORLD_REPLY_SIZE'); const response: Reply = JSON.parse(line.value!);
    assert.equal(response.id, id); assert.equal(response.ok, true); assert.equal(response.pid, child.pid, 'WORLD_DIRECT_PYTHON_REQUIRED');
    reportedPid = response.pid; checkDeadline(); return response;
  }
  async function close(normal: boolean) {
    let failed: unknown;
    try { if (normal && !ended) { await request('close'); child.stdin.end(); await bounded(closed, 5000); } }
    catch (e) { failed = e; }
    finally {
      if (!ended) {
        child.kill('SIGTERM'); try { await bounded(closed, 5000); } catch { child.kill('SIGKILL'); await bounded(closed, 5000); }
      }
      const result = await closed;
      write(join(output, 'world-process.json'), { executable: python, argv, spawnedPid: child.pid ?? null, reportedPid,
        ...result, spawnError, elapsedMs: performance.now() - started, requests: serial, normalRequested: normal });
      writeFileSync(join(output, 'world.stderr.log'), stderr, { flag: 'wx' });
      if (normal) { assert.equal(spawnError, null); assert.equal(result.code, 0); assert.equal(result.signal, null); }
    }
    if (failed !== undefined) throw failed;
  }
  return { request, close };
}
type Bridge = ReturnType<typeof worldBridge>;

export function explorationOption(spec: Pick<Spec, 'muSeed'>, index: number): Option {
  assert.ok(Number.isSafeInteger(index) && index >= 0 && index < 6);
  return (['SPEAK', 'ASK', 'SILENT'] as const)[createHash('sha256').update(JSON.stringify([spec.muSeed, index])).digest().readUInt32BE(0) % 3]!;
}
export function probeIndex(spec: Spec): number | null {
  return spec.probeKind === null ? null : spec.opportunitiesMs.indexOf(spec.probeKind === 'goal_set' ? 80000 : spec.probeSubmitMs! + spec.feedbackDelayMs);
}
export function prefixOption(spec: Spec, index: number): Option | null {
  const target = probeIndex(spec);
  return target === null || index >= target ? null : spec.opportunitiesMs[index] === spec.probeSubmitMs ? 'SPEAK' : 'SILENT';
}
export function rawDecision(spec: Spec, index: number, evaluate: boolean): DecisionV5 {
  const z = Object.fromEntries(DECISION_OPTIONS.map(o => [o, -4])) as Record<typeof DECISION_OPTIONS[number], number>;
  for (const option of ['SPEAK', 'ASK', 'SILENT'] as const) z[option] = 0;
  if (!evaluate) z[explorationOption(spec, index)] = 2;
  const prefix = prefixOption(spec, index);
  if (prefix !== null) { for (const o of ['SPEAK', 'ASK', 'SILENT'] as const) z[o] = -4; z[prefix] = 4; }
  return { version: 5, z, payloads: { SPEAK: { mode: 'SAY', say: 'Synthetic submission.' },
    ASK: { mode: 'SAY', say: 'Synthetic clarification request.', purpose: 'clarify_input' } } };
}
const sameGoal = (a: ActionValueGoal, b: ActionValueGoal) => a.id === b.id && a.revision === b.revision;

export async function collectTaskScene(spec: Spec, bridge: Bridge, directory: string, bundle: Bundle | null, checkDeadline: () => void) {
  let goal = captureActionValueGoal((await bridge.request('open', { spec })).goal);
  const emissions: Emission[] = [], calls: unknown[] = [], frames: unknown[] = [], choices: Choice[] = [];
  let worldKnown = true;
  function keep(reply: Reply, operation: unknown) {
    goal = captureActionValueGoal(reply.goal);
    calls.push({ operation, goal, emissions: reply.emissions ?? [], frames: reply.frames ?? [] });
    emissions.push(...reply.emissions ?? []); frames.push(...reply.frames ?? []);
    if (reply.emissions?.some(e => e.kind === 'unresolved-action')) worldKnown = false;
  }
  const scenario: NativeLoopScenario = { format: 'affect-native-loop/1', sceneId: spec.sceneId, familyId: spec.familyId,
    split: spec.split, startMs: START, endMs: START + spec.endMs,
    schedule: spec.opportunitiesMs.map((dt, i) => ({ kind: 'decide', id: 'decision-' + i, atMs: START + dt,
      decision: rawDecision(spec, i, bundle !== null),
      outcome: { dispatch: 'handed_over', playbackStartAfterMs: 100, terminalAfterMs: OUTPUT_TERMINAL_MS, terminal: 'complete' } })) };
  const research: NativeLoopResearch = {
    measurementProfile: 'source-sample-v1', taskFeedbackProfile: TASK_FEEDBACK_PROFILE, afterDecisionSteps: 'observed-steps-v1',
    decision: { parameters, seed: spec.muSeed, read: () => ({ modulation: neutral, initiative: false }),
      affect: bundle === null ? { mode: 'off' } : { mode: 'network-n2', weights: bundle.backbone, usePredictedModulation: false } },
    ...(bundle === null ? {} : { actionValue: { weights: bundle.value, goal: () => goal } }),
    async beforeDecision(step) {
      checkDeadline(); const reply = await bridge.request('advance', { toMs: step.atMs - START });
      keep(reply, { kind: 'advance-before-decision', requestId: step.id, atMs: step.atMs }); return reply.steps ?? [];
    },
    async afterDecision(point) {
      checkDeadline(); const result = point.result, option = result.observation?.selectedOption;
      assert.equal(result.kind, 'SELECTED', 'planned Raw is not an action');
      assert.ok(option === 'ASK' || option === 'SPEAK' || option === 'SILENT'); assert.equal(result.option, option);
      if (bundle !== null) {
        const trace = result.observation?.diagnostic?.decision;
        assert.equal(trace?.affect?.source, 'network', 'do not evaluate a fallback as the trained arm');
        assert.equal(trace?.actionValue?.source, 'learned-option-value');
        assert.deepEqual(trace?.actionValue?.goal, goal); assert.equal(trace?.actionValue?.asOfMs, point.atMs);
      }
      const prefix = prefixOption(spec, choices.length); if (prefix !== null) assert.equal(option, prefix, 'ACTUAL_COMMON_PREFIX');
      const commands = result.perception?.commands ?? [];
      let execution: Choice['execution'], actionRef: string | null = null, actionId: string | null = null;
      if (option === 'SILENT') {
        assert.equal(result.observation?.execution.status, 'COMPLETED_NO_OUTPUT'); assert.equal(commands.length, 0);
        assert.equal(point.commands.length, 0); assert.equal(point.attempts.length, 0); execution = 'confirmed';
      } else {
        assert.equal(commands.length, 1); assert.equal(commands[0]!.kind, 'SAY'); actionId = commands[0]!.actionId; actionRef = 'action:' + actionId;
        execution = commands[0]!.state === 'HANDED_OVER' ? 'confirmed' : commands[0]!.state === 'NOT_SENT' ? 'not_sent' : 'unknown';
        if (execution === 'confirmed') {
          assert.equal(point.commands.length, 1); assert.equal(point.attempts.length, 1);
          assert.equal(point.commands[0]!.command.action, actionId);
        }
      }
      const selectionRef = 'raw-evidence.json:decisions:' + choices.length;
      choices.push({ id: point.id, atMs: point.atMs, eventCut: point.eventCut, goal, option,
        selectionRef, actionRef, execution, worldStart: emissions.length, worldKnown });
      const cause = { requestId: point.id, actionId, option };
      // This is the existing controlled SAY schedule after an actual handover.
      // It is not evidence of the future terminal; original receipts remain required.
      const deliveryWindow = execution === 'confirmed' && actionId !== null
        ? { fromMs: point.atMs, throughMs: point.atMs + OUTPUT_TERMINAL_MS, requestId: point.id, actionId } : null;
      const reply = await bridge.request('choose', { atMs: point.atMs - START, option, execution, cause, deliveryWindow });
      keep(reply, { kind: 'after-native-choice', selectionRef, cause, execution,
        originalCommands: point.commands, originalAttempts: point.attempts });
      return reply.steps ?? [];
    },
    async beforeFinish() {
      const reply = await bridge.request('advance', { toMs: spec.endMs });
      keep(reply, { kind: 'advance-to-observed-end', atMs: START + spec.endMs }); return reply.steps ?? [];
    },
  };
  let native: Awaited<ReturnType<typeof collectNativeLoopScene>>;
  try { native = await collectNativeLoopScene(scenario, { directory, arm: bundle === null ? { mode: 'neutral' } : { mode: 'n2', weights: bundle.backbone }, research }); }
  finally { write(join(directory, 'world-evidence.json'), { source: 'CONTROLLED_SYNTHETIC_WORLD_NOT_NATIVE_RECEIPTS', spec,
    frameInput: 'synthetic-producer-frame', continuousEpisode: true, calls, emissions, frames, choices }); }
  const finished = await bridge.request('finish'); checkDeadline();
  assert.ok(finished.producerCounts); write(join(directory, 'producer-proof.json'), finished.producerCounts);
  assert.equal(native.receipt.nativeCalls, 6); assert.equal(native.receipt.opportunities, 6); assert.equal(choices.length, 6);
  const events = native.n2.events;
  for (const event of events) for (const name of ['B12', 'D6'] as const) {
    const group = event.groups[name]; if (group !== undefined) assert.ok(group.measurement, 'original producer measurement required');
  }
  if (bundle === null) choices.forEach((d, i) => assert.equal(d.option, explorationOption(spec, i)));
  const visible = (at: number) => events.reduce((n, e) => n + Number(e.arrivalMs <= at), 0);
  const pointCuts = new Map<string, { asOfMs: number; eventCut: number }>();
  for (const p of native.n2.points) pointCuts.set(p.asOfMs + ':' + visible(p.asOfMs), { asOfMs: p.asOfMs, eventCut: visible(p.asOfMs) });
  for (const d of choices) pointCuts.set(d.atMs + ':' + d.eventCut, { asOfMs: d.atMs, eventCut: d.eventCut });
  pointCuts.set((START + spec.endMs) + ':' + events.length, { asOfMs: START + spec.endMs, eventCut: events.length });
  const points = [...pointCuts.values()].sort((a, b) => a.asOfMs - b.asOfMs || a.eventCut - b.eventCut).map(p => ({ ...p,
    phase: 'original' as const, labels: Object.fromEntries(Object.entries(labelNativeHorizons(native.input, p.asOfMs)).map(([head, label]) =>
      [head, { y: label.y, status: label.status, targetRef: label.targetRef }])) }));
  const coverage: unknown[] = [];
  const decisions = choices.map((d, i) => {
    const next = choices[i + 1], endIndex = next?.worldStart ?? emissions.length;
    const slice = emissions.slice(d.worldStart, endIndex).filter(e => sameGoal(e.goal, d.goal));
    const terminal = slice.find(e => e.kind === 'goal-terminal');
    const throughMs = terminal === undefined ? next?.atMs ?? START + spec.endMs : START + terminal.atMs;
    const known = d.worldKnown && !slice.some(e => e.kind === 'unresolved-action') && terminal?.coverage !== 'unknown';
    const coverageRef = 'world-coverage-' + i;
    coverage.push({ recordRef: coverageRef, source: 'COMPLETED_CONTROLLED_CAPTURE', processId: native.input.start.processId,
      startMs: d.atMs, throughMs, fromWorldIndex: d.worldStart, toWorldIndex: endIndex, known });
    return { id: d.id, pointIndex: points.findIndex(p => p.asOfMs === d.atMs && p.eventCut === d.eventCut), goal: d.goal,
      option: d.option, selectionRef: d.selectionRef, actionRef: d.actionRef, execution: d.execution,
      rewardInterval: { status: known ? 'known' : 'unknown', throughMs, coverageRef, terminal: terminal !== undefined,
        terminalRef: terminal === undefined ? null : 'world-' + terminal.localIndex,
        rewards: slice.filter(e => e.kind === 'task-reward').map(e => ({ ref: 'world-' + e.localIndex, atMs: START + e.atMs,
          completionOutcome: e.completionOutcome, effort: e.effort, interruption: e.interruption })) } };
  });
  write(join(directory, 'world-coverage.json'), coverage);
  const numeric = { sceneId: spec.sceneId, familyId: spec.familyId, task: spec.task, startMs: START,
    endMs: START + spec.endMs, events, points, decisions };
  write(join(directory, 'action-value.scene.json'), numeric);
  const rewards = emissions.filter(e => e.kind === 'task-reward');
  const total = rewards.reduce((n, e) => n + (e.completionOutcome === e.goal.values[0] ? e.goal.values[1] : 0)
    - .05*e.goal.values[2]*e.effort! - .10*e.goal.values[3]*e.interruption!, 0);
  const raw = JSON.parse(readFileSync(join(directory, 'raw-evidence.json'), 'utf8'));
  const metrics = { source: 'CONTROLLED_SYNTHETIC_TASK', allReturnsKnown: worldKnown, undiscountedNetReturn: worldKnown ? total : null,
    successfulCompletions: rewards.filter(e => e.completionOutcome === e.goal.values[0]).length,
    effort: rewards.reduce((n, e) => n + e.effort!, 0), interruptions: rewards.reduce((n, e) => n + e.interruption!, 0),
    nativeCalls: native.receipt.nativeCalls, actualSends: native.receipt.actualSends,
    choiceCounts: Object.fromEntries(['ASK', 'SPEAK', 'SILENT'].map(o => [o, choices.filter(d => d.option === o).length])),
    unknownDecisions: choices.filter(d => d.execution === 'unknown').length,
    taskObservations: raw.taskFeedback.length, taskInputs: events.filter(e => e.groups.T15 !== undefined).length,
    qualityAcceptance: 'NOT_DECIDED_BY_COLLECTOR' };
  write(join(directory, 'task-metrics.json'), metrics);
  return { numeric, metrics, native: native.receipt };
}

export async function runSourceTimeCollection(args: readonly string[]) {
  const allowed = ['--mode', '--python', '--edge-source', '--output', '--bundle', '--bundle-sha', '--max-seconds'];
  const a = new Map<string, string>(); assert.equal(args.length % 2, 0);
  for (let i = 0; i < args.length; i += 2) { assert.ok(allowed.includes(args[i]!)); assert.ok(!a.has(args[i]!)); a.set(args[i]!, args[i + 1]!); }
  const mode = a.get('--mode'); assert.ok(mode === 'collect' || mode === 'evaluate-dev' || mode === 'evaluate-test' || mode === 'evaluate-late' || mode === 'evaluate-probes');
  for (const key of ['--python', '--edge-source', '--output', '--max-seconds']) assert.ok(a.get(key));
  const openTest = mode === 'evaluate-test' || mode === 'evaluate-late' || mode === 'evaluate-probes';
  const suite = mode === 'evaluate-late' ? 'late-first-source' : mode === 'evaluate-probes' ? 'correction' : 'primary';
  const seconds = Number(a.get('--max-seconds')); assert.ok(Number.isFinite(seconds) && seconds > 0 && seconds <= 2400);
  const started = performance.now(), checkDeadline = () => assert.ok(performance.now() - started <= seconds*1000, 'COLLECTION_DEADLINE');
  let bundle: Bundle | null = null;
  if (mode === 'collect') assert.ok(!a.has('--bundle') && !a.has('--bundle-sha'));
  else { assert.ok(a.get('--bundle') && a.get('--bundle-sha')); bundle = loadTaskBundle(a.get('--bundle')!, a.get('--bundle-sha')!); }
  const output = resolve(a.get('--output')!); mkdirSync(output, { mode: 0o700 });
  write(join(output, 'INDEX.json'), { source: 'CONTROLLED_SYNTHETIC', mode, pid: process.pid, parentPid: process.ppid,
    maxSeconds: seconds, noTraining: true, noModelOrTokenizer: true, inputLevel: 'synthetic-producer-frame', bundleSha256: bundle?.sha256 ?? null });
  const names = ['research/affect-source-time-write-1/collect.ts', 'research/affect-source-time-write-1/world.py', 'research/affect-source-time-write-1/PROTOCOL.md',
    'research/affect-task-feedback-1/world.py',
    'research/affect-input-units-1/scenarios.py', 'research/affect-action-value-1/scenarios.py', 'research/affect-live-n2/native-loop.ts',
    'research/affect-live-n1/native-labels.ts', 'src/task-feedback-input.ts', 'src/affect-feature-input.ts', 'src/affect-event-input.ts',
    'src/affect-n2-unit-scaling.ts', 'src/affect-live-network-n2.ts', 'src/cognitive-action-value.ts', 'src/perceptual-cycle.ts',
    'src/perceptual-journal.ts', 'src/sensory-ingress.ts', 'src/cognitive-cycle-runtime.ts', 'src/live-choice-host.ts', 'src/cognitive-decision-policy.ts'];
  const sourcePins = Object.fromEntries(names.map(p => [p, sha(readFileSync(join(SOURCE, p)))]));
  const bridge = worldBridge(a.get('--python')!, a.get('--edge-source')!, output, checkDeadline, openTest);
  const results: unknown[] = [], entries: unknown[] = [];
  let completed = false, failure: string | null = null, meta: Reply | null = null;
  try {
    meta = await bridge.request('meta'); assert.equal(meta.sourceVersions?.native19, NATIVE_N2_SOURCE_VERSION);
    assert.equal(meta.sourceVersions?.T15, TASK_FEEDBACK_SOURCE_VERSION);
    if (bundle !== null) assert.deepEqual(bundle.backbone.sourceVersions, meta.sourceVersions);
    const splits = mode === 'collect' ? ['train', 'dev'] : [openTest ? 'test' : 'dev'];
    for (const split of splits) {
      const reply = await bridge.request('list', { split, suite }); assert.ok(reply.specs);
      assert.equal(reply.specs.length, split === 'train' ? 288 : split === 'dev' ? 72 : suite === 'primary' ? 288 : suite === 'correction' ? 72 : 48);
      write(join(output, split + '-world-specs.json'), reply.specs);
      for (const spec of reply.specs) {
        checkDeadline(); assert.equal(spec.split, split);
        const directory = join(output, spec.sceneId), result = await collectTaskScene(spec, bridge, directory, bundle, checkDeadline);
        const path = spec.sceneId + '/action-value.scene.json';
        entries.push({ sceneId: spec.sceneId, familyId: spec.familyId, task: spec.task, split, path, sha256: sha(readFileSync(join(output, path))) });
        results.push({ sceneId: spec.sceneId, familyId: spec.familyId, task: spec.task, ...result.metrics });
      }
    }
    for (const [path, pin] of Object.entries(sourcePins)) assert.equal(sha(readFileSync(join(SOURCE, path))), pin, 'SOURCE_CHANGED');
    if (mode === 'collect') write(join(output, 'manifest.json'), { schemaVersion: 'affect-source-time-write-data-v1', purpose: 'synthetic-closed-loop',
      clock: 'core-monotonic-ms', protocolSha256: sourcePins['research/affect-source-time-write-1/PROTOCOL.md'],
      labelRuleSha256: sourcePins['research/affect-live-n1/native-labels.ts'], behaviorPolicyId: BEHAVIOR,
      sourceVersions: meta.sourceVersions, e64Binding: null, measurementProfile: 'source-sample-v1', taskFeedbackProfile: TASK_FEEDBACK_PROFILE, scenes: entries });
    completed = true;
  } catch (e) { failure = e instanceof Error ? e.message : 'COLLECTION_FAILED'; throw e; }
  finally {
    try { await bridge.close(completed); }
    catch (e) { completed = false; failure = e instanceof Error ? e.message : 'WORLD_CLOSE_FAILED'; throw e; }
    finally { write(join(output, 'collection-result.json'), { completed, failure, mode, sourcePins,
      producerPins: meta?.producerPins ?? null, sourceVersions: meta?.sourceVersions ?? null,
      bundleSha256: bundle?.sha256 ?? null, arm: bundle?.arm ?? 'mu', factor: bundle?.factor ?? null, suite, seed: bundle?.seed ?? null,
      taskFeedbackProfile: TASK_FEEDBACK_PROFILE, measurementProfile: 'source-sample-v1',
      elapsedMs: performance.now() - started, totalScenes: results.length, results, testOpened: openTest,
      qualityAcceptance: 'NOT_DECIDED_BY_COLLECTOR' }); }
  }
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { await runSourceTimeCollection(process.argv.slice(2)); }
  catch (e) { process.stderr.write((e instanceof Error ? e.message : 'TASK_FEEDBACK_COLLECT_FAILED') + '\n'); process.exitCode = 1; }
}
