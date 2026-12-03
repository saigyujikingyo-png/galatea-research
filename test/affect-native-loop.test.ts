import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { loadLiveNetwork, LIVE_NETWORK_FORMAT } from '../src/affect-live-network.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../src/affect-feature-input.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { captureNativeLoopScenario, collectNativeLoopScene, runNativeLoopCli } from '../research/affect-live-n2/native-loop.ts';
import type { NativeLoopArm, NativeLoopOutcome, NativeLoopScenario, NativeLoopStep } from '../research/affect-live-n2/native-loop.ts';

const START = 1_000_000;
const decision = (quiet = false): DecisionV5 => ({ version: 5,
  z: { THINK: -4, RECALL: -4, SPEAK: quiet ? -4 : 2, ASK: -4, ACT: -4, REST: -4, SILENT: quiet ? 4 : -2 },
  payloads: { SPEAK: { mode: 'SAY', say: 'SYNTHETIC_REPLY' } } });
const complete: NativeLoopOutcome = { dispatch: 'handed_over', playbackStartAfterMs: 500, terminalAfterMs: 1000, terminal: 'complete' };
const base = (schedule: NativeLoopStep[], id = 'scene'): NativeLoopScenario => ({ format: 'affect-native-loop/1',
  sceneId: id, familyId: 'family', split: 'train', startMs: START, endMs: START + 400_000, schedule });
const say = (at: number, id = 'say', outcome = complete): NativeLoopStep => ({ kind: 'decide', id, atMs: START + at, decision: decision(), outcome });
const hear = (at: number, id = 'heard', sampleAt = at): NativeLoopStep => ({ kind: 'heard', id, atMs: START + at,
  sampleStartMs: START + Math.max(0, sampleAt - 100), sampleEndMs: START + sampleAt, text: 'SYNTHETIC_ADDRESSED',
  turn: { endProbability: .8, backchannel: false, event: 'ended' } });
const dense = (at: number, source: string | null, group: 'B12' | 'D6', sampleAt = at, id = 'dense'): NativeLoopStep => ({
  kind: 'features', id, atMs: START + at, sampleStartMs: START + sampleAt, sampleEndMs: START + sampleAt,
  sourceHeardId: source, groups: { [group]: { sourceVersion: 'synthetic-' + group,
    values: Array(group === 'B12' ? 12 : 6).fill(.2), mask: Array(group === 'B12' ? 12 : 6).fill(true) } } });
function root(t: TestContext) { const p = mkdtempSync(join(tmpdir(), 'native-affect-loop-')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + p); return p; }
async function run(t: TestContext, scenario: NativeLoopScenario, arm: NativeLoopArm = { mode: 'neutral' }) {
  const directory = join(root(t), 'scene'); return { directory, ...(await collectNativeLoopScene(scenario, { directory, arm })) };
}
function zeroN1() {
  const values = Array(76).fill(0) as number[]; values[69] = 10_000;
  const bytes = Buffer.alloc(values.length * 4); values.forEach((v, i) => bytes.writeFloatLE(v, i * 4));
  const digest = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetwork({ format: LIVE_NETWORK_FORMAT, hidden: 1, inputs: 20, weightsSha256: digest }, bytes, digest);
}
function zeroN2(prior = false) {
  const architecture = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const };
  const layout = liveNetworkN2TensorLayout(architecture), last = layout.at(-1)!;
  const bytes = Buffer.alloc((last.offset + last.length) * 4);
  for (const tensor of layout) if (tensor.name.endsWith('.tauMs')) bytes.writeFloatLE(10_000, tensor.offset * 4);
  const digest = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetworkN2({ format: prior ? 'affect-live-n2-prior-v1' : 'affect-live-n2', ...architecture, weightsSha256: digest,
    ...(prior ? { readoutBaseline: { estimator: 'scene-macro-known-v1', probabilities: Array(7).fill(.5),
      trainManifestSha256: '1'.repeat(64), labelRuleSha256: '2'.repeat(64) } } : {}),
    sourceVersions: { native19: NATIVE_N2_SOURCE_VERSION, B12: 'synthetic-B12', D6: 'synthetic-D6', E64: 'disabled-synthetic-E64' }, e64Binding: null }, bytes, digest);
}

test('scenario validation rejects future/backward data, invalid turn, WRITE/READ and imagined not-sent feedback', () => {
  const scenario = base([hear(1000), say(2000)]);
  assert.deepEqual(captureNativeLoopScenario(scenario), scenario);
  assert.throws(() => captureNativeLoopScenario({ ...scenario, desiredLabel: 0 }));
  assert.throws(() => captureNativeLoopScenario(base([say(2000), hear(1000)])), /ORDER/);
  assert.throws(() => captureNativeLoopScenario(base([hear(1000, 'h', 2000), say(3000)])), /SAMPLE_TIME/);
  assert.throws(() => captureNativeLoopScenario(base([{ ...hear(1000), turn: { endProbability: NaN, event: 'ended', backchannel: false } } as NativeLoopStep, say(2000)])));
  assert.throws(() => captureNativeLoopScenario(base([{ ...say(2000), decision: { ...decision(), payloads: { SPEAK: { mode: 'WRITE', write: 'synthetic' } } } } as NativeLoopStep])), /SAY_ONLY/);
  assert.throws(() => captureNativeLoopScenario(base([{ ...say(2000), decision: { ...decision(), payloads: { ACT: { action: 'READ', item: 't1' } } } } as NativeLoopStep])), /SAY_ONLY/);
  assert.throws(() => captureNativeLoopScenario(base([say(2000, 'bad', { ...complete, dispatch: 'not_sent' })])), /NOT_SENT_FEEDBACK/);
  assert.throws(() => captureNativeLoopScenario(base([dense(1000, 'missing', 'B12'), say(2000)])), /HEARD_REFERENCE/);
  assert.throws(() => captureNativeLoopScenario(base([dense(1000, null, 'B12'), say(2000)])));
});

test('neutral native trajectory preserves actual starts, journal-bound vectors, conditional labels and same-time order', async t => {
  const result = await run(t, base([hear(1000), dense(1000, 'heard', 'B12'), dense(1000, null, 'D6', 1000, 'd'), say(2000),
    hear(15000, 'later'), { ...say(20000, 'quiet'), decision: decision(true) } as NativeLoopStep]));
  assert.equal(result.receipt.startMs, START); assert.equal(result.receipt.nativeCalls, 2);
  assert.equal(result.receipt.actualSends, 1); assert.equal(result.receipt.actualPlaybackStarts, 1); assert.equal(result.receipt.admittedReceipts, 1);
  assert.equal(result.input.playbacks[0]!.start?.source, 'core');
  assert.deepEqual(result.n2.events.slice(0, 3).map(e => Object.keys(e.groups)), [['native19'], ['B12'], ['D6']]);
  assert.deepEqual(result.n2.events.slice(0, 3).map(e => e.arrivalMs), [START + 1000, START + 1000, START + 1000]);
  assert.deepEqual(result.n2.events.slice(0, 3).map(e => e.externalStimulus), [true, false, false]);
  assert.equal(result.n1.events[0]!.values?.turnEnd, .8);
  assert.equal(result.n1.events.filter(e => e.kind === 'own_speech').length, 1);
  const labels = result.detailedLabels.find(p => p.asOfMs === START + 1000)!.labels;
  assert.equal(labels.p1_10.y, 0); assert.equal(labels.p1_30.y, 1); assert.equal(labels.p2_10.y, 0); assert.equal(labels.p3_next.y, 0);
  assert.equal(result.n2.points.filter(p => p.asOfMs === START + 1000).length, 1);
  const raw = JSON.parse(readFileSync(join(result.directory, 'raw-evidence.json'), 'utf8'));
  assert.equal(raw.completed, true); assert.deepEqual(raw.captureErrors, []); assert.deepEqual(raw.closeErrors, []);
  assert.equal(raw.posts.length, 2); assert(raw.posts.every((p: string) => !p.includes('synthetic-B12')));
  for (const name of Object.keys(result.receipt.files)) assert.equal(createHash('sha256').update(readFileSync(join(result.directory, name))).digest('hex'), result.receipt.files[name]);
});

test('no first sound means no p2 exposure; entered NOT_SENT is p3 failure while UNKNOWN and cancellation stay unknown', async t => {
  const cases: { name: string; outcome: NativeLoopOutcome; p2: number | null; p3: number | null; status3: string }[] = [
    { name: 'not-sent', outcome: { dispatch: 'not_sent', playbackStartAfterMs: null, terminalAfterMs: null, terminal: null }, p2: null, p3: 1, status3: 'known' },
    { name: 'unknown', outcome: { dispatch: 'unknown', playbackStartAfterMs: null, terminalAfterMs: null, terminal: null }, p2: null, p3: null, status3: 'unknown' },
    { name: 'interrupted', outcome: { ...complete, terminal: 'speech_to_her' }, p2: 1, p3: null, status3: 'unknown' },
    { name: 'cancelled', outcome: { ...complete, terminal: 'cancelled' }, p2: null, p3: null, status3: 'unknown' },
    { name: 'fault', outcome: { ...complete, terminal: 'fault' }, p2: null, p3: 1, status3: 'known' },
  ];
  for (const item of cases) {
    const r = await run(t, base([hear(1000), say(2000, 'send', item.outcome)], item.name));
    const labels = r.detailedLabels.find(p => p.asOfMs === START + 1000)!.labels;
    assert.equal(r.receipt.actualSends, 1); assert.equal(labels.p2_30.y, item.p2); assert.equal(labels.p3_next.y, item.p3);
    assert.equal(labels.p3_next.status, item.status3);
    if (item.outcome.playbackStartAfterMs === null) { assert.equal(r.input.playbacks.length, 0); assert.equal(labels.p2_30.status, 'unexposed'); }
    if (item.name === 'not-sent') assert.equal(r.n1.events.filter(e => e.kind === 'failed').length, 1, 'history and dispatch cannot double-count failure');
  }
});

test('late first measurements retain actual arrival and age without inventing addressed stimuli', async t => {
  const r = await run(t, base([hear(40_000, 'old', 0), dense(40_000, 'old', 'B12', 0), say(41_000)]));
  assert.equal(r.n1.events.filter(e => e.kind === 'addressed').length, 0);
  const observed = r.input.records.find(row => row.affect.fact.kind === 'heard'); assert(observed); assert.equal(observed.affect.event, null);
  const denseEvent = r.n2.events.find(e => e.groups.B12 !== undefined)!;
  assert.equal(denseEvent.arrivalMs, START + 40_000); assert.equal(denseEvent.groups.B12!.ageMs, 40_000);
  assert.equal(denseEvent.externalStimulus, false);
});

test('frozen n1/n2 artifacts use actual Host selection and each arm has only its own commands and feedback', async t => {
  const scene = base([hear(1000), dense(1000, 'heard', 'B12'), say(2000), { ...say(5000, 'quiet'), decision: decision(true) } as NativeLoopStep]);
  for (const arm of [{ mode: 'neutral' } as const, { mode: 'n1', weights: zeroN1() } as const,
    { mode: 'n2', weights: zeroN2() } as const, { mode: 'n2', weights: zeroN2(true) } as const]) {
    const r = await run(t, scene, arm);
    assert.equal(r.receipt.nativeCalls, 2); assert.equal(r.receipt.actualSends, 1); assert.equal(r.input.commands.length, 1);
    const trace = r.decisions[0]!.result.observation!.diagnostic!.decision!;
    assert.equal(r.decisions[0]!.result.observation!.selectedOption, 'SPEAK');
    assert.equal(r.decisions[1]!.result.observation!.selectedOption, 'SILENT');
    if (arm.mode === 'neutral') assert.equal(trace.affect, undefined);
    else {
      assert.equal(trace.affect!.source, 'network'); assert.equal(trace.affect!.weightsSha256, arm.weights.sha256);
      assert.equal(trace.affect!.eventCount, arm.mode === 'n1' ? 1 : 2); assert.equal(trace.affect!.neutralChoice, 'SPEAK');
      if (arm.mode === 'n2') assert.equal(trace.affect!.networkFormat, arm.weights.format);
    }
    const command = r.input.commands[0]!.command;
    assert(r.input.receipts.every(row => row.receipt.action === command.action && row.receipt.nonce === command.nonce));
    assert.equal(r.receipt.qualityAcceptance, 'NOT_RUN');
  }
});

test('end-of-capture censors future feedback rather than replaying it or manufacturing completion', async t => {
  const scene = { ...base([hear(1000), say(2000)]), endMs: START + 2200 };
  const r = await run(t, scene);
  assert.equal(r.receipt.actualSends, 1); assert.equal(r.receipt.retainedAfterEnd, 2);
  assert.equal(r.input.playbacks.length, 0); assert.equal(r.input.receipts.length, 0);
  const labels = r.detailedLabels[0]!.labels;
  assert.equal(labels.p2_30.status, 'censored'); assert.equal(labels.p3_next.status, 'censored'); assert.equal(labels.p3_next.y, null);
});

test('rejected n2 handles cannot invoke a format getter through Host diagnostics', async t => {
  let reads = 0;
  const weights = Object.defineProperty({}, 'format', { get() { reads++; throw new Error('UNTRUSTED_FORMAT'); } }) as ReturnType<typeof zeroN2>;
  const r = await run(t, base([hear(1000), say(2000)]), { mode: 'n2', weights });
  assert.equal(reads, 0);
  assert.equal(r.receipt.nativeCalls, 1);
  const affect = r.decisions[0]!.result.observation!.diagnostic!.decision!.affect!;
  assert.equal(affect.source, 'neutral');
  assert.equal(affect.weightsSha256, null);
  assert.equal(affect.networkFormat, 'affect-live-n2');
});

test('explicit CLI runs in a fresh owned Node, keeps scenario files separate, and does not overwrite an old output', async t => {
  const dir = root(t), scenarios = join(dir, 'scenarios.json'), output = join(dir, 'output');
  writeFileSync(scenarios, JSON.stringify([base([hear(1000), say(2000)], 'one'), base([hear(1000), say(2000)], 'two')]));
  const executable = fileURLToPath(new URL('../research/affect-live-n2/native-loop.ts', import.meta.url));
  const child = spawnSync(process.execPath, [executable, '--scenarios', scenarios, '--output', output, '--arm', 'neutral'],
    { env: process.env, encoding: 'utf8', timeout: 30_000, windowsHide: true });
  writeFileSync(join(dir, 'child.stdout.log'), child.stdout ?? ''); writeFileSync(join(dir, 'child.stderr.log'), child.stderr ?? '');
  writeFileSync(join(dir, 'child-process.json'), JSON.stringify({ pid: child.pid, status: child.status, signal: child.signal, error: child.error?.message ?? null }));
  assert.equal(child.error, undefined); assert.equal(child.signal, null); assert.equal(child.status, 0, child.stderr);
  const index = JSON.parse(readFileSync(join(output, 'INDEX.json'), 'utf8')); assert.equal(index.pid, child.pid);
  const results = JSON.parse(readFileSync(join(output, 'results.json'), 'utf8')); assert.equal(results.length, 2);
  assert(results.every((r: { nativeCalls: number }) => r.nativeCalls === 1));
  assert(existsSync(join(output, 'one', 'journal.json'))); assert(existsSync(join(output, 'two', 'journal.json')));
  const original = readFileSync(join(output, 'results.json'));
  await assert.rejects(runNativeLoopCli(['--scenarios', scenarios, '--output', output, '--arm', 'neutral']), /EEXIST/);
  assert.deepEqual(readFileSync(join(output, 'results.json')), original);
  assert.throws(() => { captureNativeLoopScenario({ ...base([say(0)]), split: 'production' }); });
});
