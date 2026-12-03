/** Finite task-world collection through the original native Host. No real model,
 * tokenizer, device, training, or independent policy/label implementation. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { loadActionValue, captureActionValueGoal } from '../../src/cognitive-action-value.ts';
import type { ActionValueGoal, ActionValueWeights } from '../../src/cognitive-action-value.ts';
import { loadLiveNetworkN2 } from '../../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Weights } from '../../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../../src/affect-feature-input.ts';
import { DECISION_OPTIONS } from '../../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY } from '../../src/cognitive-decision-policy.ts';
import type { DecisionV5 } from '../../src/cognitive-effector-decision.ts';
import { labelNativeHorizons } from '../affect-live-n1/native-labels.ts';
import { collectNativeLoopScene } from '../affect-live-n2/native-loop.ts';
import type { NativeLoopResearch, NativeLoopScenario, NativeLoopStep } from '../affect-live-n2/native-loop.ts';

const HERE = fileURLToPath(new URL('.', import.meta.url)), SOURCE = resolve(HERE, '../..');
const START = 1_000_000, BEHAVIOR = 'av1-sha256-family-opportunity-mu-v1';
const sha = (x: Uint8Array | string) => createHash('sha256').update(x).digest('hex');
const write = (path: string, value: unknown) => writeFileSync(path, JSON.stringify(value, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
const read = (path: string) => JSON.parse(readFileSync(path, 'utf8'));
const neutral = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 });
const parameters = Object.freeze({ ...FIXED_DECISION_POLICY, temperatureBase: .7, temperatureSlope: 0, selection: 'top' as const });
type Option = 'SPEAK' | 'ASK' | 'SILENT';
type Spec = Readonly<{ sceneId: string; familyId: string; task: string; split: 'train' | 'dev' | 'test';
  muSeed: number; opportunitiesMs: readonly number[]; endMs: number; initialDesiredOutcome: number; historyClearanceSign: number }>;
type Emission = Readonly<{ localIndex: number; atMs: number; kind: string; goal: ActionValueGoal;
  completionOutcome?: number | null; effort?: number; interruption?: number; coverage?: string }>;
type Reply = { id: number; pid: number; ok: true; goal?: ActionValueGoal; emissions?: Emission[]; steps?: NativeLoopStep[];
  frames?: unknown[]; specs?: Spec[]; producerPins?: Record<string, string>; sourceVersions?: Record<string, string> };
type Bundle = Readonly<{ root: string; sha256: string; arm: 'P' | 'I' | 'MC'; seed: number;
  backbone: LiveNetworkN2Weights; value: ActionValueWeights | null }>;
type Decision = { id: string; atMs: number; eventCut: number; goal: ActionValueGoal; option: Option;
  selectionRef: string; actionRef: string | null; execution: 'confirmed' | 'not_sent' | 'unknown';
  worldStart: number; worldKnown: boolean };

/** Trusted file boundary: bind the actual original n2 manifest bytes, not just h's
 * weight hash. No changes to the pure readActionValues contract are implied. */
export function loadPairedBundle(directory: string, expected: string): Bundle {
  const root = resolve(directory), bytes = readFileSync(join(root, 'bundle.json'));
  assert.equal(sha(bytes), expected); const b = JSON.parse(bytes.toString('utf8'));
  assert.equal(b.format, 'affect-action-value-bundle-v1'); assert.ok(['P', 'I', 'MC'].includes(b.arm));
  assert.ok(Number.isSafeInteger(b.seed) && b.seed >= 0); assert.equal(b.updates, 96, 'terminal study checkpoint required');
  const manifestBytes = readFileSync(join(root, 'backbone/manifest.json'));
  assert.equal(sha(manifestBytes), b.backbone.manifestSha256);
  const manifest = JSON.parse(manifestBytes.toString('utf8'));
  const backbone = loadLiveNetworkN2(manifest, readFileSync(join(root, 'backbone/weights.f32')), b.backbone.weightsSha256);
  assert.deepEqual([backbone.hidden, backbone.projection, backbone.layers, backbone.gainMode], [16, 64, 1, 'learned']);
  assert.equal(backbone.e64Binding, null); assert.equal(b.value === null, b.arm === 'P');
  let value: ActionValueWeights | null = null;
  if (b.value !== null) {
    const qBytes = readFileSync(join(root, 'value/manifest.json')); assert.equal(sha(qBytes), b.value.manifestSha256);
    const q = JSON.parse(qBytes.toString('utf8'));
    assert.deepEqual(q.backbone, { format: manifest.format, manifestSha256: sha(manifestBytes), weightsSha256: backbone.sha256 });
    assert.equal(q.target, b.arm === 'I' ? 'immediate' : 'monte-carlo'); assert.equal(q.hidden, backbone.hidden);
    assert.deepEqual(q.supportedOptions, ['SPEAK', 'ASK', 'SILENT']);
    value = loadActionValue(q, readFileSync(join(root, 'value/weights.f32')), b.value.weightsSha256);
  }
  return Object.freeze({ root, sha256: expected, arm: b.arm, seed: b.seed, backbone, value });
}

/** One sequential owned child; exit/failure is retained and never retried. */
export function worldBridge(python: string, edgeSource: string, output: string, checkDeadline: () => void) {
  const argv = ['-B', join(HERE, 'scenarios.py'), '--serve-edge-source', resolve(edgeSource)];
  const child = spawn(python, argv, { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'],
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1', PYTHONUTF8: '1', CUDA_VISIBLE_DEVICES: '', OMP_NUM_THREADS: '1', MKL_NUM_THREADS: '1' } });
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity })[Symbol.asyncIterator]();
  const started = performance.now(); let serial = 0, stderr = '', reportedPid: number | null = null, ended = false;
  let spawnError: string | null = null;
  child.stdin.on('error', () => { /* The pending write callback/owned close reports the failure. */ });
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
    assert.equal(response.id, id); assert.equal(response.ok, true); assert.equal(response.pid, child.pid);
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

function rawDecision(spec: Spec, index: number, evaluate: boolean): DecisionV5 {
  const z = Object.fromEntries(DECISION_OPTIONS.map(option => [option, -4])) as Record<typeof DECISION_OPTIONS[number], number>;
  for (const option of ['SPEAK', 'ASK', 'SILENT'] as const) z[option] = 0;
  if (!evaluate) {
    const draw = createHash('sha256').update(JSON.stringify([spec.muSeed, index])).digest().readUInt32BE(0);
    z[(['SPEAK', 'ASK', 'SILENT'] as const)[draw % 3]!] = 2;
  }
  return { version: 5, z, payloads: { SPEAK: { mode: 'SAY', say: 'Synthetic submission.' },
    ASK: { mode: 'SAY', say: 'Synthetic clarification request.', purpose: 'clarify_input' } } };
}
function sameGoal(a: ActionValueGoal, b: ActionValueGoal) { return a.id === b.id && a.revision === b.revision; }

export async function collectTaskScene(spec: Spec, bridge: Bridge, directory: string, bundle: Bundle | null, checkDeadline: () => void) {
  let goal = captureActionValueGoal((await bridge.request('open', { spec })).goal);
  const emissions: Emission[] = [], worldCalls: unknown[] = [], frames: unknown[] = [], choices: Decision[] = [];
  let worldKnown = true;
  function keep(reply: Reply, operation: unknown) {
    goal = captureActionValueGoal(reply.goal);
    worldCalls.push({ operation, goal, emissions: reply.emissions ?? [], frames: reply.frames ?? [] });
    emissions.push(...reply.emissions ?? []); frames.push(...reply.frames ?? []);
    if (reply.emissions?.some(e => e.kind === 'unresolved-action')) worldKnown = false;
  }
  const schedule: NativeLoopStep[] = spec.opportunitiesMs.map((dt, i) => ({ kind: 'decide', id: 'decision-' + i,
    atMs: START + dt, decision: rawDecision(spec, i, bundle !== null),
    outcome: { dispatch: 'handed_over', playbackStartAfterMs: 100, terminalAfterMs: 1000, terminal: 'complete' } }));
  const scenario: NativeLoopScenario = { format: 'affect-native-loop/1', sceneId: spec.sceneId, familyId: spec.familyId,
    split: spec.split, startMs: START, endMs: START + spec.endMs, schedule };
  const research: NativeLoopResearch = {
    decision: { parameters, seed: spec.muSeed, read: () => ({ modulation: neutral, initiative: false }),
      affect: bundle === null ? { mode: 'off' } : { mode: 'network-n2', weights: bundle.backbone, usePredictedModulation: false } },
    ...(bundle?.value == null ? {} : { actionValue: { weights: bundle.value, goal: () => goal } }),
    async beforeDecision(step) {
      checkDeadline(); const reply = await bridge.request('advance', { toMs: step.atMs - START });
      keep(reply, { kind: 'advance-before-decision', requestId: step.id, atMs: step.atMs }); return reply.steps ?? [];
    },
    async afterDecision(point) {
      checkDeadline(); const result = point.result, option = result.observation?.selectedOption;
      assert.equal(result.kind, 'SELECTED', 'actual selection required; planned Raw is not an action');
      assert.ok(option === 'ASK' || option === 'SPEAK' || option === 'SILENT');
      assert.equal(result.option, option); const commands = result.perception?.commands ?? [];
      let execution: Decision['execution'], actionRef: string | null = null;
      if (option === 'SILENT') {
        assert.equal(result.observation?.execution.status, 'COMPLETED_NO_OUTPUT'); assert.equal(commands.length, 0);
        assert.equal(point.commands.length, 0); assert.equal(point.attempts.length, 0); execution = 'confirmed';
      } else {
        assert.equal(commands.length, 1); assert.equal(commands[0]!.kind, 'SAY'); actionRef = 'action:' + commands[0]!.actionId;
        execution = commands[0]!.state === 'HANDED_OVER' ? 'confirmed' : commands[0]!.state === 'NOT_SENT' ? 'not_sent' : 'unknown';
        if (execution === 'confirmed') {
          assert.equal(point.commands.length, 1); assert.equal(point.attempts.length, 1);
          assert.equal(point.commands[0]!.command.action, commands[0]!.actionId);
        }
      }
      const selectionRef = 'raw-evidence.json:decisions:' + choices.length;
      choices.push({ id: point.id, atMs: point.atMs, eventCut: point.eventCut, goal, option,
        selectionRef, actionRef, execution, worldStart: emissions.length, worldKnown });
      const reply = await bridge.request('choose', { atMs: point.atMs - START, option, execution });
      keep(reply, { kind: 'after-native-choice', requestId: point.id, selectionRef, actionRef, option, execution,
        originalCommands: point.commands, originalAttempts: point.attempts });
    },
    async beforeFinish() {
      const reply = await bridge.request('advance', { toMs: spec.endMs });
      keep(reply, { kind: 'advance-to-observed-end', atMs: START + spec.endMs }); return reply.steps ?? [];
    },
  };
  let native: Awaited<ReturnType<typeof collectNativeLoopScene>>;
  try { native = await collectNativeLoopScene(scenario, { directory, arm: bundle === null ? { mode: 'neutral' } : { mode: 'n2', weights: bundle.backbone }, research }); }
  finally {
    // Keep a failed partial task's observations; these never form a successful data manifest.
    write(join(directory, 'world-evidence.json'), { source: 'CONTROLLED_SYNTHETIC_WORLD_NOT_NATIVE_RECEIPTS', spec,
      frameInput: 'synthetic-producer-frame', freshDspPerCue: true, calls: worldCalls, emissions, frames, choices });
  }
  await bridge.request('finish'); checkDeadline();
  assert.equal(native.receipt.nativeCalls, 6); assert.equal(native.receipt.opportunities, 6); assert.equal(choices.length, 6);
  const events = native.n2.events;
  const visible = (at: number) => events.reduce((n, e) => n + Number(e.arrivalMs <= at), 0);
  const byPoint = new Map<string, { asOfMs: number; eventCut: number }>();
  for (const p of native.n2.points) byPoint.set(p.asOfMs + ':' + visible(p.asOfMs), { asOfMs: p.asOfMs, eventCut: visible(p.asOfMs) });
  for (const d of choices) byPoint.set(d.atMs + ':' + d.eventCut, { asOfMs: d.atMs, eventCut: d.eventCut });
  byPoint.set((START + spec.endMs) + ':' + events.length, { asOfMs: START + spec.endMs, eventCut: events.length });
  const points = [...byPoint.values()].sort((a, b) => a.asOfMs - b.asOfMs || a.eventCut - b.eventCut).map(p => ({ ...p,
    phase: 'original' as const, labels: Object.fromEntries(Object.entries(labelNativeHorizons(native.input, p.asOfMs)).map(([h, l]) => [h,
      { y: l.y, status: l.status, targetRef: l.targetRef }])) }));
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
  const total = rewards.reduce((sum, e) => sum + (e.completionOutcome === e.goal.values[0] ? e.goal.values[1] : 0)
    - .05 * e.goal.values[2] * e.effort! - .10 * e.goal.values[3] * e.interruption!, 0);
  const finalDesired = spec.task === 'goal-revision' ? -spec.initialDesiredOutcome : spec.initialDesiredOutcome;
  const optimal = spec.task === 'delayed-completion' ? 1 : spec.historyClearanceSign === finalDesired ? .95 : .90;
  const metrics = { source: 'CONTROLLED_SYNTHETIC_TASK', allReturnsKnown: worldKnown,
    undiscountedNetReturn: worldKnown ? total : null, analyticalOptimalNetReturn: optimal,
    syntheticRegret: worldKnown ? optimal - total : null,
    successfulCompletions: rewards.filter(e => e.completionOutcome === e.goal.values[0]).length,
    effort: rewards.reduce((n, e) => n + e.effort!, 0), interruptions: rewards.reduce((n, e) => n + e.interruption!, 0),
    nativeCalls: native.receipt.nativeCalls, actualSends: native.receipt.actualSends,
    choiceCounts: Object.fromEntries(['ASK', 'SPEAK', 'SILENT'].map(o => [o, choices.filter(d => d.option === o).length])),
    unknownDecisions: choices.filter(d => d.execution === 'unknown').length, qualityAcceptance: 'NOT_DECIDED_BY_COLLECTOR' };
  write(join(directory, 'task-metrics.json'), metrics);
  return { numeric, metrics, native: native.receipt };
}

export async function runActionValueCollection(args: readonly string[]) {
  const allowed = ['--mode', '--split', '--python', '--edge-source', '--output', '--bundle', '--bundle-sha', '--max-seconds'];
  const a = new Map<string, string>(); assert.equal(args.length % 2, 0);
  for (let i = 0; i < args.length; i += 2) { assert.ok(allowed.includes(args[i]!)); assert.ok(!a.has(args[i]!)); a.set(args[i]!, args[i + 1]!); }
  const mode = a.get('--mode'); assert.ok(mode === 'collect' || mode === 'evaluate');
  for (const key of ['--python', '--edge-source', '--output', '--max-seconds']) assert.ok(a.get(key));
  const seconds = Number(a.get('--max-seconds')); assert.ok(Number.isFinite(seconds) && seconds > 0 && seconds <= 2400);
  const started = performance.now(), checkDeadline = () => assert.ok(performance.now() - started <= seconds * 1000, 'COLLECTION_DEADLINE');
  let bundle: Bundle | null = null;
  if (mode === 'collect') { assert.ok(!a.has('--split') && !a.has('--bundle') && !a.has('--bundle-sha')); }
  else {
    assert.ok(a.get('--split') === 'dev' || a.get('--split') === 'test'); assert.ok(a.get('--bundle') && a.get('--bundle-sha'));
    bundle = loadPairedBundle(a.get('--bundle')!, a.get('--bundle-sha')!);
  }
  const output = resolve(a.get('--output')!); mkdirSync(output, { mode: 0o700 });
  write(join(output, 'INDEX.json'), { source: 'CONTROLLED_SYNTHETIC', mode, split: a.get('--split') ?? 'train/dev',
    pid: process.pid, parentPid: process.ppid, maxSeconds: seconds, noTraining: true, noModelOrTokenizer: true,
    inputLevel: 'synthetic-producer-frame', bundleSha256: bundle?.sha256 ?? null });
  const sourceNames = ['research/affect-action-value-1/collect.ts', 'research/affect-action-value-1/scenarios.py',
    'research/affect-action-value-1/PROTOCOL.md', 'research/affect-live-n2/native-loop.ts', 'research/affect-live-n1/native-labels.ts',
    'src/affect-feature-input.ts', 'src/affect-event-input.ts', 'src/affect-live-network-n2.ts', 'src/cognitive-action-value.ts',
    'src/cognitive-cycle-runtime.ts', 'src/live-choice-host.ts', 'src/cognitive-decision-policy.ts'];
  const sourcePins = Object.fromEntries(sourceNames.map(p => [p, sha(readFileSync(join(SOURCE, p)))]));
  const bridge = worldBridge(a.get('--python')!, a.get('--edge-source')!, output, checkDeadline);
  const results: unknown[] = [], entries: unknown[] = []; let completed = false, failure: string | null = null;
  let meta: Reply | null = null;
  try {
    meta = await bridge.request('meta'); assert.equal(meta.sourceVersions?.native19, NATIVE_N2_SOURCE_VERSION);
    if (bundle !== null) assert.deepEqual(bundle.backbone.sourceVersions, meta.sourceVersions);
    const splits = mode === 'collect' ? ['train', 'dev'] : [a.get('--split')!];
    for (const split of splits) {
      const reply = await bridge.request('list', { split }); assert.ok(reply.specs);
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
    if (mode === 'collect') write(join(output, 'manifest.json'), { schemaVersion: 'affect-action-value-data-v1', purpose: 'synthetic-closed-loop',
      clock: 'core-monotonic-ms', protocolSha256: sourcePins['research/affect-action-value-1/PROTOCOL.md'],
      labelRuleSha256: sourcePins['research/affect-live-n1/native-labels.ts'], behaviorPolicyId: BEHAVIOR,
      sourceVersions: meta.sourceVersions, e64Binding: null, scenes: entries });
    completed = true;
  } catch (e) { failure = e instanceof Error ? e.message : 'COLLECTION_FAILED'; throw e; }
  finally {
    try { await bridge.close(completed); }
    catch (e) { completed = false; failure = e instanceof Error ? e.message : 'WORLD_CLOSE_FAILED'; throw e; }
    finally { write(join(output, 'collection-result.json'), { completed, failure, mode, split: a.get('--split') ?? 'train/dev',
      sourcePins, producerPins: meta?.producerPins ?? null, sourceVersions: meta?.sourceVersions ?? null,
      bundleSha256: bundle?.sha256 ?? null, arm: bundle?.arm ?? 'mu', seed: bundle?.seed ?? null,
      elapsedMs: performance.now() - started, totalScenes: results.length, results, testOpened: mode === 'evaluate' && a.get('--split') === 'test',
      qualityAcceptance: 'NOT_DECIDED_BY_COLLECTOR' }); }
  }
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try { await runActionValueCollection(process.argv.slice(2)); }
  catch (e) { process.stderr.write((e instanceof Error ? e.message : 'ACTION_VALUE_COLLECT_FAILED') + '\n'); process.exitCode = 1; }
}
