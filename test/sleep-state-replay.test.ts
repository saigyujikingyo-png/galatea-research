import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { SourceRef } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal } from '../src/training-journal.ts';
import { SyntheticTrainAdapter } from '../src/train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, SyntheticTrainingPlan, SyntheticTrainer } from '../src/train-adapter-lifecycle.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingArtifactVersionDigest,
  inspectTrainingArtifactVersion, trainingAdapterSnapshotDigest } from '../src/training-artifact-version.ts';
import type { TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { LOGPROB_CONTRACT, validateLogprobReceipt } from '../src/logprob-contract.ts';
import { computeReplayKL } from '../src/sleep-replay-core.ts';
import {
  freezeSleepState, SLEEP_CHANNELS, SLEEP_Q, sleepBytesHash, sleepCanonical, sleepHash, sleepRoundEven, sleepSqrt,
} from '../src/sleep-state-features.ts';
import type { FrozenSleepState, SleepStatePolicy, SleepStateTrace } from '../src/sleep-state-features.ts';
import {
  bindStateReplayTraining, planStateReplay, quantizeSleepNll, readSleepTrainingRow, STATE_REPLAY_WEIGHTS_Q,
  stateReplayContextDigest, stateReplayRowKey, verifyStateReplayConsumption,
} from '../src/sleep-state-replay.ts';
import type {
  SleepEventEvidence, SleepEventSignal, SleepReplayCandidate, SleepStateRecipe, SleepTrainingRow,
  StateReplayActualRow, StateReplayMode, StateReplayPolicy,
} from '../src/sleep-state-replay.ts';

const Q = SLEEP_Q, DAY = 86_400_000, HOUR = 3_600_000, ASOF = 20 * DAY;
const SEED = 'sleep-state-replay-v1-20261105';
const REGISTRATION_SHA256 = '076a8f36d5328da407bd831e68161a107172684ae6c4649c23ba62569563f852';
const MASK = Object.freeze([0, 1, 0, 1, 0, 0, 1, 0]);
const PRE_Q = Object.freeze([0, 0, 0, 0, 0, 0, 0, 0, 0]);
const REFERENCE_Q = Object.freeze([0, 0, 0, 2_000_000, 500_000, -250_000, -1_000_000, -300_000, 100_000]);
const PRE = PRE_Q.map(x => x / Q), REFERENCE = REFERENCE_Q.map(x => x / Q);
const h = (n: number): string => n.toString(16).padStart(64, '0');
const statePolicy: SleepStatePolicy = { windowStartMs: ASOF - DAY, asOfMs: ASOF, warmupMs: 6 * DAY };
function version(): TrainingVersionRequest {
  const binding = { baseDigest: h(1), layoutDigest: h(2) };
  const data = { ...binding, weightsDigest: sleepHash(PRE_Q), parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root = { ...data, digest: plasticSnapshotDigest(data) };
  return { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    target: { ...binding, plasticSnapshotDigest: root.digest, adapterDigest: null }, current: null,
    snapshots: [root], adapters: [], revocations: [] };
}
const PRE_VERSION = trainingArtifactVersionDigest(version().target);
function policy(delta: Partial<StateReplayPolicy> = {}): StateReplayPolicy {
  return { asOfMs: ASOF, recentSinceMs: ASOF - HOUR, tokenBudget: 256, maxSourceRefs: 32, seed: SEED,
    tokenizerDigest: h(20), weightsQ: STATE_REPLAY_WEIGHTS_Q, excessLossScaleQ: Q,
    lossModels: { preSleep: { versionDigest: PRE_VERSION, weightsDigest: sleepHash(PRE_Q) },
      referenceLoss: { versionDigest: h(21), weightsDigest: sleepHash(REFERENCE_Q) } },
    lossRecipe: { ceReduction: 'MEAN_ACTIVE_TOKENS', updates: 2, learningRateQ: 100_000,
      kl: { direction: 'PRE_SLEEP_TO_CANDIDATE', referenceVersionDigest: PRE_VERSION, temperatureQ: 2 * Q, coefficientQ: 150_000 } },
    ...delta };
}
const ROOT_FILES = ['src/sleep-state-features.ts', 'src/sleep-state-replay.ts', 'test/sleep-state-replay.test.ts', 'research/core-sleep/STATE-SAMPLING.md'];
const REPO = dirname(dirname(fileURLToPath(import.meta.url)));
function outside(parent: string, child: string): boolean {
  const p = relative(parent, child);
  return p === '..' || p.startsWith('..\\') || p.startsWith('../') || isAbsolute(p);
}
function writeJson(directory: string, name: string, value: unknown): void {
  writeFileSync(join(directory, name), JSON.stringify(value, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' });
}
function fixtureRoot(name: string): string {
  const configured = process.env.SLEEP_STATE_REPLAY_TEST_ROOT;
  if (configured !== undefined) assert.ok(isAbsolute(configured), 'SLEEP_STATE_REPLAY_TEST_ROOT must be absolute when provided.');
  const root = realpathSync(configured ?? tmpdir());
  assert.ok(outside(realpathSync(REPO), root), 'no source checkout runtime data');
  const directory = join(mkdtempSync(join(root, name + '-')), 'INDEX'); mkdirSync(directory);
  writeJson(directory, 'regression-definition.json', {
    runKind: 'REGRESSION_ONLY', scenario: name,
    historicalProtocol: { path: 'research/core-sleep/STATE-SAMPLING.md', registrationSha256: REGISTRATION_SHA256,
      primaryExperiment: 'CONSUMED_NOT_REPLAYED', retainedQualityGate: 'FAIL', importantSelected: 17, importantDenominator: 20 },
    seed: SEED, fixtureDefaultPolicy: policy(), statePolicy,
    attendedTokensPerRow: 8, activeMask: MASK, preSleepWeightsQ: PRE_Q, referenceLossWeightsQ: REFERENCE_Q,
    candidateInitialization: 'EXACT_PRE_SLEEP_WEIGHTS', qualityEvaluation: 'NOT_RUN',
    sourceSha256: Object.fromEntries(ROOT_FILES.map(p => [p, createHash('sha256').update(readFileSync(join(REPO, p))).digest('hex')])),
    noRetuning: true,
    evidence: 'SYNTHETIC_ONLY', actualNumericProducer: 'causal-toy-softmax/v1',
    declaredProfile: 'CONTRACT_SYNTHETIC_NEMOTRON', serverExecution: 'UNKNOWN',
  });
  return directory;
}
function scenario(name: string, fn: (t: TestContext, directory: string) => void | Promise<void>): void {
  test(name, { concurrency: false }, async t => {
    const directory = fixtureRoot(name);
    try { await fn(t, directory); writeJson(directory, 'mechanism-result.json', { status: 'PASS' }); }
    catch (error) {
      writeJson(directory, 'mechanism-result.json', { status: 'FAIL', error: error instanceof Error ? error.stack : String(error) });
      throw error;
    }
    t.diagnostic('Preserved fixture INDEX: ' + directory);
  });
}
function trace(values: Partial<Record<typeof SLEEP_CHANNELS[number], number>> = {}, step = 120_000,
  start = ASOF - 7 * DAY, end = ASOF): SleepStateTrace {
  const samples: Array<SleepStateTrace['samples'][number]> = [];
  for (const channel of SLEEP_CHANNELS) for (let t = start; t <= end; t += step)
    samples.push({ channel, timestampMs: t, valueQ: values[channel] ?? 0 });
  return { schema: 'sleep-state-trace/v1', provenance: 'SYNTHETIC_NONINTERACTIVE',
    dependencies: ['SYNTHETIC_CLOCK', 'SYNTHETIC_NONINTERACTIVE_DRIVER'], samples };
}
let neutralCache: FrozenSleepState | undefined, shiftCache: FrozenSleepState | undefined;
function neutral(): FrozenSleepState { return neutralCache ??= freezeSleepState(trace(), statePolicy); }
function shifted(): FrozenSleepState {
  if (!shiftCache) {
    const base = trace({ fatigue: 600_000, load: 300_000 });
    shiftCache = freezeSleepState({ ...base, samples: base.samples.map(s => s.channel === 'arousal' || s.channel === 'uncertainty'
      ? { ...s, valueQ: s.timestampMs >= ASOF - 6 * HOUR ? Q : -Q } : s) }, statePolicy);
  }
  return shiftCache;
}
function row(tokens: readonly number[], mask: readonly number[] = MASK): SleepTrainingRow {
  return { schema: 'sleep-causal-row/v1', tokenIds: [...tokens], attentionMask: tokens.map(() => 1), lossMask: [...mask],
    renderedUtf8: 'SYNTHETIC token sequence: ' + tokens.join(' '), templateOptions: '{"thinking":"disabled","synthetic":true}',
    tokenizerDigest: h(20), tokenizerRevision: 'b'.repeat(40), chatTemplateDigest: h(22), contextVersion: h(23) };
}
function primaryRow(i: number): SleepTrainingRow {
  return { ...row(Array.from({ length: 8 }, (_, j) => (i * i + j + (i % 5) * j) % 3)),
    contextVersion: sleepHash(['primary-synthetic-context/v1', i]) };
}
function toyX(r: SleepTrainingRow, position: number): number[] {
  assert.ok(position > 0 && position < r.tokenIds.length);
  const prefix = r.tokenIds.slice(0, position);
  return [1, prefix.at(-1)! / 2, prefix.reduce((a, b) => a + b, 0) / (2 * prefix.length)];
}
function logits(weights: readonly number[], r: SleepTrainingRow, position: number): number[] {
  const x = toyX(r, position);
  return [0, 1, 2].map(k => x.reduce((s, v, j) => s + v * weights[3 * k + j]!, 0));
}
function logSoftmax(z: readonly number[]): number[] {
  const max = Math.max(...z), logSum = Math.log(z.reduce((s, x) => s + Math.exp(x - max), 0));
  return z.map(x => x - max - logSum);
}
/** Legacy Nemotron fields are a synthetic declared contract profile. Every actual
 * number here is produced by the causal toy, NOT by Nemotron or a model server. */
function receipt(r: SleepTrainingRow, weights: readonly number[], weightsDigest: string, id: string) {
  return {
    schema: LOGPROB_CONTRACT.schema, profile: 'reference-forward-v1', provenance: 'SYNTHETIC',
    attempt: { id, status: 'COMPLETED' },
    model: { modelId: LOGPROB_CONTRACT.modelId, modelRevision: LOGPROB_CONTRACT.modelRevision,
      baseWeightsSha256: weightsDigest, adapterSha256: null, tokenizerRevision: r.tokenizerRevision,
      tokenizerArtifactsSha256: r.tokenizerDigest, chatTemplateSha256: r.chatTemplateDigest },
    input: { promptTokenIds: [...r.tokenIds], scorePositions: r.lossMask.flatMap((v, i) => v ? [i] : []),
      renderedUtf8Sha256: sleepBytesHash(r.renderedUtf8), templateOptionsSha256: sleepBytesHash(r.templateOptions),
      thinking: 'disabled', addGenerationPrompt: false, continueFinalMessage: false, assembly: 'render-once-tokenize-once',
      bosTokenId: null, eosTokenId: 99, eosIncluded: false, addSpecialTokens: false, truncation: 'none', modality: 'text-only-unpadded' },
    runtime: { engineVersion: 'synthetic-toy-v1', engineCommit: 'c'.repeat(40), contextSha256: stateReplayContextDigest(r),
      logprobsMode: 'raw_logprobs', weightStorage: 'mixed-nvfp4', computeDtype: 'float64', kvCacheDtype: 'float64',
      ssmStateDtype: 'float64', prefixCaching: false, speculativeDecoding: false },
    request: null,
    response: { prompt_token_ids: [...r.tokenIds], token_logprobs: r.tokenIds.map((token, j) =>
      j === 0 ? null : logSoftmax(logits(weights, r, j))[token]!),
      semantics: 'ln-p-token-i-given-tokens-before-i' },
  };
}
function observed(valueQ: number, sourceRefs: readonly SourceRef[], timestampMs: number): SleepEventSignal {
  const evidence: SleepEventEvidence = { provenance: 'SYNTHETIC', sourceRefs, timestampMs, producerVersion: 'synthetic-event-signals/v1',
    dependencies: ['SYNTHETIC_NONINTERACTIVE_DRIVER'] };
  return { mask: true, valueQ, evidence };
}
function example(i: number, sourceRefs: readonly SourceRef[] = [{ id: 'synthetic-' + String(i).padStart(3, '0'), revision: 1 }],
  r = primaryRow(i), p = policy()): SleepReplayCandidate {
  const timestampMs = Math.floor(i / 6) % 2 === 0 ? ASOF - 2 * HOUR : ASOF - 30 * 60_000;
  const rowBytes = sleepCanonical(r), exampleDigest = sleepBytesHash(rowBytes);
  // Frozen arithmetic fixture, no gold/target field or gold lookup in candidates.
  const strength = Math.floor((95 - i % 96) * Q / 95), sig = (v: number) => observed(v, sourceRefs, timestampMs);
  const valence = [-600_000, 0, 600_000][i % 3]!, arousal = Math.floor(i / 3) % 2 ? 700_000 : -700_000;
  return { sourceRefs, timestampMs, tokenCost: r.tokenIds.length, exampleDigest, rowBytes,
    tags: { arousal: sig(arousal), uncertainty: sig(i % 2 ? 500_000 : -500_000) },
    m4Salience: sig(strength), valence: sig(valence), explicitImportance: sig(strength),
    unfinished: { status: i % 3 ? 'UNFINISHED' : 'FINISHED', priorityQ: strength,
      evidence: (sig(0) as Extract<SleepEventSignal, { mask: true }>).evidence },
    nll: { kind: 'SYNTHETIC_NUMERIC', actualNumericProducer: 'causal-toy-softmax/v1',
      declaredProfile: 'CONTRACT_SYNTHETIC_NEMOTRON', serverExecution: 'UNKNOWN',
      preSleep: { sourceRefs, exampleDigest, versionDigest: p.lossModels.preSleep.versionDigest,
        receiptJson: JSON.stringify(receipt(r, PRE, p.lossModels.preSleep.weightsDigest, 'pre-' + i)) },
      referenceLoss: { sourceRefs, exampleDigest, versionDigest: p.lossModels.referenceLoss.versionDigest,
        receiptJson: JSON.stringify(receipt(r, REFERENCE, p.lossModels.referenceLoss.weightsDigest, 'ref-' + i)) } } };
}
function selectionRows(recipe: SleepStateRecipe): StateReplayActualRow[] {
  const byKey = new Map(recipe.pool.map(e => [stateReplayRowKey(e), e]));
  return recipe.selected.map(s => { const e = byKey.get(s.rowKey)!; return { sourceRefs: e.sourceRefs, rowBytes: e.rowBytes }; });
}
function context(recipe: SleepStateRecipe, job: PrepareTrainingInput['job'], leaseToken: string, arm = 'fixture'): PrepareTrainingInput {
  return { executionMode: 'SYNTHETIC_FIXTURE', runId: 'state-replay-' + arm, attemptId: 'attempt-' + arm,
    runnerId: 'state-replay-toy', job, leaseToken, datasetDigest: recipe.datasetDigest, splitDigest: h(30),
    tokenizerDigest: recipe.policy.tokenizerDigest, configDigest: recipe.configDigest, evaluationPolicyDigest: h(31),
    plannedSteps: String(recipe.policy.lossRecipe.updates), inputVersion: version(), outputKind: 'ADAPTER' };
}
const selectedKeys = (r: SleepStateRecipe): string[] => r.selected.map(s => s.rowKey);
const randomKeys = (r: SleepStateRecipe): string[] => r.selected.filter(s => s.phase === 'RANDOM').map(s => s.rowKey);


scenario('integer-state-goldens', (_t, directory) => {
  assert.equal(sleepRoundEven(5n, 2n), 2n); assert.equal(sleepRoundEven(7n, 2n), 4n);
  assert.equal(sleepRoundEven(-5n, 2n), -2n); assert.equal(sleepRoundEven(-7n, 2n), -4n);
  assert.equal(sleepSqrt(15n), 3n); assert.equal(sleepSqrt(16n), 4n);
  const constant = freezeSleepState(trace(Object.fromEntries(SLEEP_CHANNELS.map(c => [c, 123456]))), statePolicy);
  for (const c of SLEEP_CHANNELS) {
    const s = constant.channels[c];
    assert.equal(s.fast.meanQ, 123456); assert.equal(s.slow.meanQ, 123456);
    assert.equal(s.fast.varQ2, 0); assert.equal(s.fast.volQ, 0); assert.equal(s.delta.valueQ, 0);
    assert.equal(s.slopePerHour.valueQ, 0); assert.equal(s.fast.coverageQ, Q); assert.equal(s.slow.coverageQ, Q);
  }
  const raw = trace();
  const spike = freezeSleepState({ ...raw, samples: [...raw.samples, { channel: 'arousal', timestampMs: ASOF - 60_000, valueQ: Q }] }, statePolicy);
  // Independent numeric goldens: one final full-minute pulse in seven days.
  // p is effectively 1/256: Q^2*p*(1-p) = 3,890,991,210.9375 to this precision.
  const fast = spike.channels.arousal.fast;
  assert.equal(fast.S, ((1n << 96n) * 60_000n * 1_000_000n).toString());
  assert.equal(fast.meanQ, 3906); assert.equal(fast.varQ2, 3_890_991_211); assert.equal(fast.volQ, 62377);
  assert.equal(spike.channels.arousal.slow.meanQ, 267);
  assert.equal(spike.channels.arousal.delta.valueQ, 1820);
  assert.equal(spike.channels.arousal.slopePerHour.valueQ, 3906);
  assert.ok(Object.isFrozen(spike.channels.arousal.bins[0]));
  assert.throws(() => sleepCanonical({ floating: 0.1 }), /INTEGER/);
  writeJson(directory, 'numeric-goldens.json', { constant: constant.channels.arousal.fast, spike: spike.channels.arousal });
});

scenario('variance-translation-and-constant-shift', (_t, directory) => {
  const inputs = [false, true].flatMap(constant => [999_998, 999_999].map(baseQ => {
    const samples: Array<SleepStateTrace['samples'][number]> = [];
    for (let timestampMs = ASOF - 7 * DAY; timestampMs < ASOF; timestampMs += 60_000) {
      samples.push({ channel: 'arousal', timestampMs, valueQ: baseQ },
        { channel: 'arousal', timestampMs: timestampMs + 30_000, valueQ: constant ? baseQ : baseQ + 1 });
    }
    samples.push({ channel: 'arousal', timestampMs: ASOF, valueQ: baseQ });
    const input: SleepStateTrace = { schema: 'sleep-state-trace/v1', provenance: 'SYNTHETIC_NONINTERACTIVE',
      dependencies: ['SYNTHETIC_CLOCK'], samples };
    return { constant, baseQ, trace: input };
  }));
  writeJson(directory, 'variance-translation-inputs.json', { policy: statePolicy, inputs });
  const results = inputs.map(input => {
    const state = freezeSleepState(input.trace, statePolicy), { fast, slow } = state.channels.arousal;
    for (const m of [fast, slow]) {
      assert.equal(m.mask, true); assert.equal(m.coverageQ, Q);
      const W = BigInt(m.W), S = BigInt(m.S), S2 = BigInt(m.S2);
      // Independent rational gold: every bin contains the same two half-minute
      // values. Their true variance is exactly 1/4, regardless of the EW kernel
      // or a +1 translation; a constant's variance is exactly zero.
      assert.equal(4n * (S2 * W - S * S), input.constant ? 0n : W * W);
      assert.equal(2n * S, BigInt(2 * input.baseQ + Number(!input.constant)) * W);
      assert.equal(m.varQ2, 0); assert.equal(m.volQ, 0); // RNE(1/4)=0.
      assert.equal(m.meanQ, input.constant ? input.baseQ : input.baseQ === 999_998 ? 999_998 : 1_000_000);
    }
    return { constant: input.constant, baseQ: input.baseQ, fast, slow };
  });
  assert.equal(results[0]!.fast.varQ2, results[1]!.fast.varQ2);
  assert.equal(results[2]!.fast.varQ2, results[3]!.fast.varQ2);
  writeJson(directory, 'variance-translation-results.json', results);
});

scenario('resampling-missing-and-cold-start', (_t, directory) => {
  const raw = trace({ fatigue: 250_000, arousal: 500_000 });
  const coarse = freezeSleepState(raw, statePolicy);
  const dense = freezeSleepState(trace({ fatigue: 250_000, arousal: 500_000 }, 60_000), statePolicy);
  const duplicated = freezeSleepState({ ...raw, samples: [...raw.samples, raw.samples[0]!].reverse() }, statePolicy);
  assert.equal(coarse.stateDigest, duplicated.stateDigest);
  assert.notEqual(coarse.traceDigest, dense.traceDigest); assert.notEqual(coarse.stateDigest, dense.stateDigest);
  assert.deepEqual(coarse.channels, dense.channels);
  const pool = Array.from({ length: 12 }, (_, i) => example(i));
  writeJson(directory, 'input-pool.json', pool);
  assert.deepEqual(selectedKeys(planStateReplay(pool, coarse, policy(), 'STATE_RULE')),
    selectedKeys(planStateReplay(pool, dense, policy(), 'STATE_RULE')));
  const cold = freezeSleepState(trace({}, 120_000, ASOF - DAY), { ...statePolicy, warmupMs: 0 });
  assert.ok(cold.channels.arousal.fast.coverageQ >= 800_000);
  assert.ok(cold.channels.arousal.slow.coverageQ < 500_000);
  assert.equal(cold.channels.arousal.fast.mask, true); assert.equal(cold.channels.arousal.slow.mask, false);
  assert.equal(cold.channels.arousal.slow.meanQ, null); assert.equal(cold.channels.arousal.delta.mask, false);
  const sparse: SleepStateTrace = { ...raw, samples: [
    { channel: 'arousal', timestampMs: ASOF - 10 * 60_000, valueQ: Q },
    { channel: 'arousal', timestampMs: ASOF, valueQ: Q },
  ] };
  const gap = freezeSleepState(sparse, statePolicy);
  assert.equal(gap.channels.arousal.fast.validDurationMs, 120_000);
  assert.equal(gap.channels.arousal.fast.mask, false); assert.equal(gap.channels.arousal.fast.meanQ, null);
  assert.equal(gap.channels.fatigue.fast.meanQ, null);
  const empty = freezeSleepState({ ...raw, samples: [] }, statePolicy);
  assert.equal(empty.channels.arousal.fast.coverageQ, 0);
  assert.equal(empty.channels.arousal.fast.meanQ, null);
  const missing = planStateReplay(pool, empty, policy(), 'STATE_RULE');
  assert.equal(missing.status, 'DEGRADED');
  assert.deepEqual(selectedKeys(missing), selectedKeys(planStateReplay(pool, empty, policy(), 'RULE')));
  writeJson(directory, 'coverage.json', {
    coarse: coarse.stateDigest, dense: dense.stateDigest, duplicate: duplicated.stateDigest,
    singleDay: { fast: cold.channels.arousal.fast, slow: cold.channels.arousal.slow },
    gap: gap.channels.arousal.fast, missingReason: empty.channels.arousal.fast.reason,
  });
});

scenario('time-interaction-and-dependency-rejection', (_t, directory) => {
  const raw: SleepStateTrace = { schema: 'sleep-state-trace/v1', provenance: 'SYNTHETIC_NONINTERACTIVE',
    dependencies: ['SYNTHETIC_CLOCK'], samples: [] };
  const s = { channel: 'fatigue' as const, timestampMs: ASOF, valueQ: 0 };
  assert.throws(() => freezeSleepState({ ...raw, samples: [s, { ...s, valueQ: 1 }] }, statePolicy), /TIMESTAMP_CONFLICT/);
  for (const timestampMs of [ASOF + 1, ASOF - 7 * DAY - 120_001, ASOF + 0.5])
    assert.throws(() => freezeSleepState({ ...raw, samples: [{ ...s, timestampMs }] }, statePolicy), /INTEGER/);
  assert.throws(() => freezeSleepState({ ...raw, dependencies: ['interaction'] } as unknown as SleepStateTrace, statePolicy), /DEPENDENCY/);
  assert.throws(() => freezeSleepState({ ...raw, samples: [{ ...s, channel: 'interaction' }] } as unknown as SleepStateTrace, statePolicy), /CHANNEL/);
  assert.throws(() => freezeSleepState({ ...raw, interaction: 0 } as SleepStateTrace, statePolicy), /FIELDS/);
  assert.throws(() => freezeSleepState(raw, { ...statePolicy, windowStartMs: ASOF - DAY - 1 }), /HISTORY_WINDOW/);
  assert.throws(() => freezeSleepState(raw, { ...statePolicy, warmupMs: 6 * DAY + 1 }), /INTEGER/);
  assert.throws(() => freezeSleepState({ ...raw, samples: [{ ...s, valueQ: Q + 1 }] }, statePolicy), /INTEGER/);
  const getter = Object.defineProperty({}, 'samples', { enumerable: true, get() { throw new Error('getter executed'); } });
  assert.throws(() => freezeSleepState(getter as SleepStateTrace, statePolicy), /DATA_ONLY/);
  writeJson(directory, 'boundary-cases.json', { rejected: ['future', 'fractional UTC ms', 'history overflow', 'conflict',
    'interaction channel', 'interaction dependency', 'extra field', 'getter', 'out of range Q'] });
});

scenario('neutral-state-bounds-and-capture-selection', (_t, directory) => {
  const pool = Array.from({ length: 36 }, (_, i) => example(i));
  writeJson(directory, 'input-pool.json', pool);
  const rule = planStateReplay(pool, neutral(), policy(), 'RULE');
  const zero = planStateReplay(pool, neutral(), policy(), 'STATE_RULE');
  assert.deepEqual(selectedKeys(zero), selectedKeys(rule));
  assert.deepEqual(zero.scores.map(s => s.scoreQ), rule.scores.map(s => s.scoreQ));
  const lowState = freezeSleepState(trace({ fatigue: Q, load: Q }), statePolicy);
  const highState = freezeSleepState(trace({ fatigue: -Q, load: -Q }), statePolicy);
  const allOne = row(Array(8).fill(1));
  const base = example(0, undefined, allOne);
  const noExplicit = { ...base, explicitImportance: observed(0, base.sourceRefs, base.timestampMs) };
  const capRows: unknown[] = [];
  for (const baseScore of [1, 2]) for (const state of [lowState, highState]) {
    const p = policy({ weightsQ: [baseScore, 0, 0, Q - baseScore, 0], excessLossScaleQ: 1 });
    const s = planStateReplay([noExplicit], state, p, 'STATE_RULE').scores[0]!;
    assert.equal(s.baseScoreQ, baseScore);
    assert.equal(s.scoreQ, baseScore); // inward rounding forbids 2 -> 3 (+50%) and 2 -> 1 (-50%).
    assert.ok(s.scoreQ * 10 >= s.baseScoreQ * 7 && s.scoreQ * 10 <= s.baseScoreQ * 13);
    capRows.push(s);
  }
  const p = policy({ weightsQ: [Q, 0, 0, 0, 0], excessLossScaleQ: 1 });
  const lower = planStateReplay([base], lowState, p, 'STATE_RULE').scores[0]!;
  const upper = planStateReplay([base], highState, p, 'STATE_RULE').scores[0]!;
  assert.equal(lower.factorsQ[0], 700_000); assert.equal(upper.factorsQ[0], 1_300_000);
  assert.equal(lower.scoreQ, 700_000); assert.equal(upper.scoreQ, 1_300_000);
  const a = example(0, [{ id: 'capture-a', revision: 1 }], row([0, 1], [0, 1]));
  const b = example(1, [{ id: 'capture-b', revision: 1 }], row([0, 1], [0, 1]));
  const capturePool = [
    { ...a, explicitImportance: observed(600_000, a.sourceRefs, a.timestampMs),
      tags: { ...a.tags, arousal: observed(-Q, a.sourceRefs, a.timestampMs), uncertainty: observed(0, a.sourceRefs, a.timestampMs) } },
    { ...b, explicitImportance: observed(599_000, b.sourceRefs, b.timestampMs),
      tags: { ...b.tags, arousal: observed(Q, b.sourceRefs, b.timestampMs), uncertainty: observed(0, b.sourceRefs, b.timestampMs) } },
  ];
  const cp = policy({ tokenBudget: 4, maxSourceRefs: 3, weightsQ: [0, 0, 0, Q, 0] });
  writeJson(directory, 'capture-input.json', { pool: capturePool, policy: cp, stateDigest: shifted().stateDigest });
  const cr = planStateReplay(capturePool, shifted(), cp, 'RULE'), cs = planStateReplay(capturePool, shifted(), cp, 'STATE_RULE');
  assert.equal(cr.selected[0]!.rowKey, stateReplayRowKey(a));
  assert.equal(cs.selected[0]!.rowKey, stateReplayRowKey(b));
  assert.equal(cr.selected.length, 1); assert.equal(cs.selected.length, 1);
  assert.ok(cs.scores.every(s => s.captureQ >= 850_000 && s.captureQ <= 1_150_000));
  assert.ok(cs.scores.some(s => s.captureQ !== Q)); assert.equal(cs.packing.captureMode, 'SELECTION_ONLY');
  assert.equal(cr.lossConfigHash, cs.lossConfigHash);
  const zeroBase = planStateReplay([{ ...a, explicitImportance: observed(0, a.sourceRefs, a.timestampMs) }], shifted(), cp, 'STATE_RULE');
  assert.equal(zeroBase.scores[0]!.baseScoreQ, 0); assert.equal(zeroBase.scores[0]!.scoreQ, 0);
  writeJson(directory, 'scores.json', { lower, upper, smallBase: capRows, captureRule: cr.scores, captureStateRule: cs.scores });
});

scenario('random-invariance-and-packing-boundaries', (_t, directory) => {
  const pool = Array.from({ length: 33 }, (_, i) => example(i));
  writeJson(directory, 'input-pool.json', pool);
  const arms = (['RULE', 'STATE_RULE', 'UNIFORM'] as const).map(mode => planStateReplay(pool, shifted(), policy(), mode));
  const reweighted = planStateReplay(pool, shifted(), policy({ weightsQ: [0, 0, 0, Q, 0] }), 'RULE');
  const neutralArm = planStateReplay(pool, neutral(), policy(), 'STATE_RULE');
  for (const r of [...arms, reweighted, neutralArm]) {
    assert.equal(r.randomUniverseDigest, arms[0]!.randomUniverseDigest);
    assert.deepEqual(randomKeys(r), randomKeys(arms[0]!));
    assert.deepEqual(r.scores.map(s => s.randomHash), arms[0]!.scores.map(s => s.randomHash));
    assert.ok(r.usage.refs <= 32); assert.ok(r.usage.tokens <= 256);
    assert.equal(r.phases.RANDOM.tokenBudget, 64); assert.equal(r.phases.RANDOM.refBudget, 8);
    assert.equal(r.phases.RULE.tokenBudget, 192); assert.equal(r.phases.RULE.refBudget, 24);
    assert.equal(r.usage.refs, 32); assert.equal(r.usage.tokens, 256);
  }
  const oneLess = planStateReplay(pool, neutral(), policy({ tokenBudget: 255 }), 'RULE');
  assert.equal(oneLess.usage.tokens, 248); assert.equal(oneLess.selected.length, 31);
  assert.equal(oneLess.phases.RANDOM.tokenBudget, 63); assert.equal(oneLess.phases.RULE.tokenBudget, 192);
  assert.throws(() => planStateReplay(pool, neutral(), policy({ maxSourceRefs: 33 }), 'RULE'), /INTEGER/);
  const sharedRef = [{ id: 'one-shared-ref', revision: 1 }];
  const shared = Array.from({ length: 6 }, (_, i) => example(i, sharedRef));
  const noRandomRef = planStateReplay(shared, neutral(), policy({ tokenBudget: 32, maxSourceRefs: 1 }), 'RULE');
  assert.equal(noRandomRef.phases.RANDOM.refBudget, 0); assert.equal(noRandomRef.phases.RANDOM.rows, 0);
  assert.equal(noRandomRef.usage.tokens, 24); assert.equal(noRandomRef.phases.RANDOM.unusedTokens, 8);
  const noRandomToken = planStateReplay([example(0, undefined, row([0, 1], [0, 1]))],
    neutral(), policy({ tokenBudget: 3 }), 'RULE');
  assert.equal(noRandomToken.phases.RANDOM.tokenBudget, 0); assert.equal(noRandomToken.phases.RANDOM.rows, 0);
  const zero = planStateReplay(pool, neutral(), policy({ tokenBudget: 0 }), 'UNIFORM');
  assert.equal(zero.selected.length, 0); assert.equal(zero.readiness, 'NOT_READY_EMPTY');
  assert.equal(zero.usage.tokenUtilization.fractionQ, null);
  assert.ok(zero.exclusions.every(e => e.random.includes('PHASE_TOKEN_BUDGET') && e.rule.includes('PHASE_TOKEN_BUDGET')));
  writeJson(directory, 'packing.json', { arms: arms.map(r => ({ mode: r.mode, usage: r.usage, phases: r.phases })),
    budgetMinusOne: oneLess.usage, zeroRandomRefs: noRandomRef.phases, zeroRandomTokens: noRandomToken.phases });
});

scenario('shared-refs-conflicts-regions-and-variable-cost', (_t, directory) => {
  const unique = Array.from({ length: 32 }, (_, i) => example(i));
  const shared = Array.from({ length: 8 }, (_, i) => {
    const r = row([0, 1, 2, 1, 2, 0, i % 3, 1]);
    const e = example(i + 70, unique[i]!.sourceRefs, r);
    return { ...e, m4Salience: observed(0, e.sourceRefs, e.timestampMs), explicitImportance: observed(0, e.sourceRefs, e.timestampMs),
      unfinished: { status: 'FINISHED' as const, priorityQ: 0, evidence: (e.m4Salience as Extract<SleepEventSignal, { mask: true }>).evidence } };
  });
  writeJson(directory, 'shared-input.json', { unique, shared });
  const r = planStateReplay([...unique, ...shared], neutral(), policy({ tokenBudget: 512 }), 'RULE');
  assert.equal(r.usage.refs, 32); assert.equal(r.selected.length, 40); assert.equal(r.usage.tokens, 320);
  let introduced = 0, zeroAfterFull = false;
  for (const s of r.selected) { if (introduced === 32 && s.addedRefs === 0) zeroAfterFull = true; introduced += s.addedRefs; }
  assert.ok(zeroAfterFull, 'full source slots still permit additional whole rows with zero new refs');
  const conflict = example(90, [{ id: unique[0]!.sourceRefs[0]!.id, revision: 2 }]);
  assert.throws(() => planStateReplay([...unique, conflict], neutral(), policy(), 'RULE'), /SOURCE_REVISION_CONFLICT/);
  const repeated = planStateReplay([...unique, unique[0]!], neutral(), policy(), 'RULE');
  assert.equal(repeated.eligibility.duplicateCount, 1);
  assert.throws(() => planStateReplay([unique[0]!, { ...unique[0]!, tokenCost: 7 }], neutral(), policy(), 'RULE'), /EXAMPLE_BINDING/);
  const regionOnly = Array.from({ length: 12 }, (_, i) => {
    const e = example(i); return { ...e, valence: observed(0, e.sourceRefs, e.timestampMs),
      tags: { ...e.tags, arousal: observed(-Q, e.sourceRefs, e.timestampMs) } };
  });
  const bad = planStateReplay(regionOnly, neutral(), policy(), 'RULE');
  assert.ok(bad.usage.tokens <= 128 && bad.usage.tokens > 0);
  assert.equal(bad.readiness, 'NOT_READY_REGION_SHARE');
  assert.equal(bad.usage.regions.ZERO_LOW.tokenShare.fractionQ, Q);
  assert.throws(() => bindStateReplayTraining(bad, context(bad, { id: 'declaration',
    epoch: { id: 'synthetic', generation: 1, consentRevision: 1 }, sourceRefs: [...bad.sourceRefs] }, 'synthetic')), /NOT_READY_REGION_SHARE/);
  const variable = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13].map((n, i) =>
    example(i, i < 2 ? [{ id: 'variable-shared', revision: 1 }] : undefined,
      row(Array.from({ length: n }, (_, j) => (i + j) % 3), Array.from({ length: n }, (_, j) => Number(j > 0 && j % 2 === 1)))));
  for (const mode of ['RULE', 'STATE_RULE', 'UNIFORM'] as const) {
    const v = planStateReplay(variable, shifted(), policy({ tokenBudget: 63, maxSourceRefs: 9 }), mode);
    assert.equal(v.usage.tokens, v.selected.reduce((n, s) => n + s.tokenCost, 0));
    assert.ok(v.usage.tokens <= 63 && v.usage.refs <= 9);
    assert.ok(Object.values(v.usage.regions).every(x => x.tokens <= 31));
  }
  writeJson(directory, 'shared-and-region-results.json', { shared: r.usage, regionFailure: bad.readiness,
    regionUsage: bad.usage, variableInput: variable, causalClaim: 'VARIABLE_COST_COUNTEREXAMPLE_ONLY_NOT_GAIN_ATTRIBUTION' });
});


scenario('nll-causal-mask-context-and-reference-binding', (_t, directory) => {
  const baseRow = row([0, 1, 2, 1, 0, 2, 1, 0]);
  const rs = [{ id: 'numeric-binding', revision: 1 }];
  const original = example(0, rs, baseRow);
  const activeRow = row([0, 1, 2, 1, 0, 2, 2, 0]); // changes the THIRD active target, not position 1.
  const maskRow = row(baseRow.tokenIds, [0, 0, 1, 1, 0, 0, 1, 0]); // same active count, new positions.
  const contextRow = row([2, ...baseRow.tokenIds.slice(1)]); // masked token 0 is actual causal context.
  const variants = [original, example(0, rs, activeRow), example(0, rs, maskRow), example(0, rs, contextRow)];
  const altQ = [0, 0, 0, 1_000_000, 500_000, -250_000, -1_000_000, -300_000, 100_000];
  const altPolicy = policy({ lossModels: { ...policy().lossModels,
    referenceLoss: { versionDigest: h(88), weightsDigest: sleepHash(altQ) } } });
  assert.equal(original.nll.kind, 'SYNTHETIC_NUMERIC');
  if (original.nll.kind !== 'SYNTHETIC_NUMERIC') throw Error('fixture');
  const alt = { ...original, nll: { ...original.nll,
    referenceLoss: { ...original.nll.referenceLoss, versionDigest: h(88),
      receiptJson: JSON.stringify(receipt(baseRow, altQ.map(x => x / Q), sleepHash(altQ), 'ref-alt')) } } };
  writeJson(directory, 'fully-rebound-inputs.json', { variants, alternateReference: alt, altPolicy });
  const results = variants.map(e => planStateReplay([e], neutral(), policy(), 'RULE').scores[0]!.nll);
  for (const result of results) {
    assert.equal(result.mask, true); assert.equal(result.evidence, 'SYNTHETIC_ONLY');
    assert.equal(result.actualNumericProducer, 'causal-toy-softmax/v1'); assert.equal(result.serverExecution, 'UNKNOWN');
  }
  assert.deepEqual(results[0]!.activePositions, [1, 3, 6]); assert.deepEqual(results[2]!.activePositions, [2, 3, 6]);
  assert.notEqual(results[0]!.signedDeltaQ, results[1]!.signedDeltaQ);
  assert.notEqual(results[0]!.signedDeltaQ, results[2]!.signedDeltaQ);
  assert.notEqual(results[0]!.signedDeltaQ, results[3]!.signedDeltaQ);
  const actualPre = receipt(baseRow, PRE, sleepHash(PRE_Q), 'pre-check');
  const actualReference = receipt(baseRow, REFERENCE, sleepHash(REFERENCE_Q), 'ref-check');
  assert.equal(validateLogprobReceipt(actualPre).status, 'VALID');
  const active = [1, 3, 6];
  const expectedSigned = Number(sleepRoundEven(active.reduce((sum, i) => sum +
    BigInt(quantizeSleepNll(-actualPre.response.token_logprobs[i]!)) -
    BigInt(quantizeSleepNll(-actualReference.response.token_logprobs[i]!)), 0n), 3n));
  assert.equal(results[0]!.signedDeltaQ, expectedSigned);
  const refResult = planStateReplay([alt], neutral(), altPolicy, 'RULE').scores[0]!.nll;
  assert.equal(refResult.mask, true); assert.notEqual(refResult.signedDeltaQ, results[0]!.signedDeltaQ);
  assert.equal(altPolicy.lossRecipe.kl.referenceVersionDigest, PRE_VERSION);
  const staleCases: SleepReplayCandidate[] = [
    { ...variants[1]!, nll: original.nll },
    { ...variants[2]!, nll: { ...original.nll,
      preSleep: { ...original.nll.preSleep, exampleDigest: variants[2]!.exampleDigest },
      referenceLoss: { ...original.nll.referenceLoss, exampleDigest: variants[2]!.exampleDigest } } },
    { ...variants[3]!, nll: { ...original.nll,
      preSleep: { ...original.nll.preSleep, exampleDigest: variants[3]!.exampleDigest },
      referenceLoss: { ...original.nll.referenceLoss, exampleDigest: variants[3]!.exampleDigest } } },
    { ...original, nll: { ...original.nll, referenceLoss: { ...original.nll.referenceLoss, versionDigest: h(999) } } },
    { ...original, nll: { ...original.nll, referenceLoss: { ...original.nll.referenceLoss, sourceRefs: [{ id: 'wrong-source', revision: 1 }] } } },
  ];
  const invalid = staleCases.map(e => planStateReplay([e], neutral(), policy(), 'RULE').scores[0]!.nll);
  assert.ok(invalid.every(n => !n.mask && n.valueQ === null && n.reason !== null));
  const negative = example(0, rs, row(Array(8).fill(2)));
  const neg = planStateReplay([negative], neutral(), policy(), 'RULE').scores[0]!.nll;
  assert.ok(neg.signedDeltaQ! < 0); assert.equal(neg.valueQ, 0); assert.equal(neg.mask, true);
  const missing = planStateReplay([{ ...original, nll: { kind: 'MISSING', reason: 'REFERENCE_LOSS_UNAVAILABLE' } }],
    neutral(), policy(), 'RULE').scores[0]!;
  assert.equal(missing.status, 'DEGRADED'); assert.equal(missing.nll.valueQ, null);
  assert.throws(() => readSleepTrainingRow(sleepCanonical({ ...baseRow, targetIds: Array(8).fill(2) })), /FIELDS/);
  assert.throws(() => readSleepTrainingRow(sleepCanonical({ ...baseRow, lossMask: [1, 0, 0, 0, 0, 0, 0, 0] })), /CAUSAL_MASK/);
  writeJson(directory, 'nll-results.json', { results, refResult, invalid, negative: neg, missing: missing.nll });
});

/** This is the submit consumer: all selected rows and EVERY active causal token,
 * two identical-start updates for all arms, full CE plus fixed-preSleep KL. */
function numericalStep(recipe: SleepStateRecipe, actualRows: readonly StateReplayActualRow[], plan: SyntheticTrainingPlan) {
  const checked = verifyStateReplayConsumption(recipe, actualRows, plan);
  const positions = checked.rows.flatMap(entry => entry.row.lossMask.flatMap((active, position) =>
    active ? [{ rowKey: entry.rowKey, sourceKey: sleepCanonical(entry.sourceRefs), row: entry.row, position }] : []));
  const kl = { direction: 'PRE_SLEEP_TO_CANDIDATE' as const, referenceVersionDigest: PRE_VERSION,
    temperature: checked.lossRecipe.kl.temperatureQ / Q, coefficient: checked.lossRecipe.kl.coefficientQ / Q };
  let weights = [...PRE];
  const objective = (candidate: readonly number[], r: SleepTrainingRow, position: number) => {
    const z = logits(candidate, r, position), lp = logSoftmax(z);
    const target = r.tokenIds[position]!; assert.ok(target >= 0 && target < 3);
    const penalty = computeReplayKL({ versionDigest: PRE_VERSION, logits: logits(PRE, r, position) }, z, kl);
    return { ce: -lp[target]!, loss: -lp[target]! + penalty.loss, penalty, probabilities: lp.map(Math.exp), target };
  };
  const steps: Array<{ update: number; lossBefore: number; lossAfter: number; ceBefore: number; klBefore: number;
    klGradientNorm: number; gradient: number[]; weightsBefore: number[]; weightsAfter: number[]; executedPositions: number }> = [];
  for (let update = 0; update < checked.lossRecipe.updates; update++) {
    const gradient = Array<number>(9).fill(0), klGradient = Array<number>(9).fill(0);
    let loss = 0, ce = 0, klLoss = 0;
    for (const { row: r, position } of positions) {
      const o = objective(weights, r, position), x = toyX(r, position);
      loss += o.loss; ce += o.ce; klLoss += o.penalty.loss;
      for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) {
        const index = 3 * k + j, kg = o.penalty.candidateGradient[k]! * x[j]!;
        gradient[index] = gradient[index]! + (o.probabilities[k]! - Number(o.target === k)) * x[j]! + kg;
        klGradient[index] = klGradient[index]! + kg;
      }
    }
    for (let j = 0; j < gradient.length; j++) {
      gradient[j] = gradient[j]! / checked.lossTokens; klGradient[j] = klGradient[j]! / checked.lossTokens;
    }
    const after = weights.map((w, j) => w - checked.lossRecipe.learningRateQ / Q * gradient[j]!);
    const afterLoss = positions.reduce((n, p) => n + objective(after, p.row, p.position).loss, 0) / checked.lossTokens;
    steps.push({ update: update + 1, lossBefore: loss / checked.lossTokens, lossAfter: afterLoss, ceBefore: ce / checked.lossTokens,
      klBefore: klLoss / checked.lossTokens, klGradientNorm: Math.hypot(...klGradient),
      gradient, weightsBefore: weights, weightsAfter: after, executedPositions: positions.length });
    weights = after;
  }
  return { evidence: 'SYNTHETIC_ONLY', actualNumericProducer: 'causal-toy-softmax/v1', serverExecution: 'UNKNOWN',
    declaredProfile: 'CONTRACT_SYNTHETIC_NEMOTRON', realModelWeightsUpdated: false, toyWeightsUpdated: true,
    examples: checked.rows.length, inputTokens: checked.inputTokens, lossTokens: checked.lossTokens,
    totalInputTokens: checked.inputTokens * steps.length, totalLossTokens: checked.lossTokens * steps.length,
    updates: steps.length, parametersBefore: [...PRE], parametersAfter: weights, steps,
    executedPositions: positions.map(p => ({ rowKey: p.rowKey, sourceKey: p.sourceKey, position: p.position, targetToken: p.row.tokenIds[p.position] })),
    selectedObjectiveGain: steps[0]!.lossBefore - steps.at(-1)!.lossAfter,
    gainScope: 'SYNTHETIC_SELECTED_OBJECTIVE_ONLY_NOT_REAL_MODEL_OR_HELDOUT_GAIN' };
}

scenario('fully-rebound-numeric-controls', (_t, directory) => {
  const rs = [{ id: 'numeric-control', revision: 1 }];
  const base = row([0, 1, 2, 1, 0, 2, 1, 0]);
  const controls = [base, row([0, 1, 2, 1, 0, 2, 2, 0]),
    row(base.tokenIds, [0, 0, 1, 1, 0, 0, 1, 0]), row([2, ...base.tokenIds.slice(1)])];
  const pools = controls.map(r => [example(0, rs, r), example(1, [{ id: 'control-other-region', revision: 1 }])]);
  writeJson(directory, 'rebound-input-pools.json', pools);
  const results = pools.map(pool => {
    const recipe = planStateReplay(pool, neutral(), policy({ tokenBudget: 32, maxSourceRefs: 4 }), 'RULE');
    assert.equal(recipe.readiness, 'READY_SYNTHETIC');
    const input = bindStateReplayTraining(recipe, context(recipe, { id: 'synthetic-numeric-declaration',
      epoch: { id: 'synthetic', generation: 1, consentRevision: 1 }, sourceRefs: [...recipe.sourceRefs].reverse() }, 'not-a-native-lease'));
    const { leaseToken: _lease, ...plan } = input;
    return { recipeDigest: recipe.configDigest, result: numericalStep(recipe, selectionRows(recipe), plan) };
  });
  for (const r of results) { assert.equal(r.result.inputTokens, 16); assert.equal(r.result.lossTokens, 6); assert.equal(r.result.updates, 2); }
  for (const r of results.slice(1)) {
    assert.notEqual(r.recipeDigest, results[0]!.recipeDigest);
    assert.notDeepEqual(r.result.steps[0]!.gradient, results[0]!.result.steps[0]!.gradient);
  }
  assert.equal(results[0]!.result.steps[0]!.klGradientNorm, 0);
  assert.ok(results[0]!.result.steps[1]!.klGradientNorm > 0);
  writeJson(directory, 'numerical-controls.json', results);
});

function nativeFixture(t: TestContext, directory: string, count = 96) {
  const store = new MemoryStore(':memory:', { clock: { wall: () => ASOF, monotonic: () => 0 } });
  t.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic',
    personaId: 'synthetic', relationshipId: 'synthetic' }), true);
  const accepted: SourceRef[] = [];
  for (let i = 0; i < count; i++) {
    const timestamp = Math.floor(i / 6) % 2 === 0 ? ASOF - 2 * HOUR : ASOF - 30 * 60_000;
    const receipt = store.acceptEvent(scope, { source: 'synthetic-state-replay', eventKey: 'event-' + i,
      evidence: { speakerId: 'synthetic-sensor', speakerRole: 'sensor', mode: 'observation',
        selectedText: 'SYNTHETIC causal toy fixture ' + i, occurredAt: timestamp } });
    assert.equal(receipt.currentStatus, 'active'); accepted.push({ id: receipt.id, revision: receipt.revision });
  }
  const ticket = store.beginRun(scope);
  const pool = accepted.map((ref, i) => {
    const native = store.selectedEventForRun(ticket, { source: 'synthetic-state-replay', eventKey: 'event-' + i });
    assert.deepEqual(native!.ref, ref);
    const e = example(i, [native!.ref]); assert.equal(e.timestampMs, native!.evidence.occurredAt);
    return e;
  });
  const inputDigest = sleepHash(pool);
  // The ONE native UUID mapping is frozen to real JSON BEFORE the first selection.
  writeJson(directory, 'native-input-mapping.json', { schema: 'sleep-state-native-mapping/v1', inputDigest,
    seed: SEED, policy: policy(), frozenState: shifted(), candidates:
      pool.map((e, logicalIndex) => ({ logicalIndex, rowKey: stateReplayRowKey(e), sourceKey: sleepCanonical(e.sourceRefs), candidate: e })) });
  const journalDir = join(directory, 'journal'); mkdirSync(journalDir);
  const journal = TrainingJournal.create({ directory: journalDir, journalId: 'state-replay-synthetic',
    authority: () => ({ scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
      runtimeId: 'state-replay-runtime', now: ASOF, expiresAt: ASOF + DAY, read: true, write: true, export: true }) });
  t.after(() => journal.close());
  type Record = { recipe: SleepStateRecipe; actual: StateReplayActualRow[]; plan: SyntheticTrainingPlan;
    submits: number; numerical: ReturnType<typeof numericalStep> | null };
  const records = new Map<string, Record>();
  const trainer: SyntheticTrainer = { executionMode: 'SYNTHETIC_FIXTURE', runnerId: 'state-replay-toy',
    submit(plan) {
      const r = records.get(plan.job.id); assert.ok(r); r.submits++;
      assert.equal(sleepCanonical(plan), sleepCanonical(r.plan));
      r.numerical = numericalStep(r.recipe, r.actual, plan);
      return { started: Promise.resolve(), result: Promise.resolve({ outcome: 'COMPLETED' as const }), settled: Promise.resolve(),
        cancel() {}, async checkpoint() { throw Error('toy fixture never exports a model checkpoint'); } };
    } };
  const owner = new SyntheticTrainAdapter(store, journal, trainer);
  function prepare(recipe: SleepStateRecipe, arm: string, corrupt = false) {
    const orderedRefs = [...recipe.sourceRefs].reverse().map(r => ({ ...r }));
    const job = store.beginJob(scope, orderedRefs, 'training'), lease = store.claimLease(scope, job.id);
    const original = context(recipe, job, lease.token, arm), bound = bindStateReplayTraining(recipe, original);
    assert.deepEqual(bound, original); assert.deepEqual(bound.job.sourceRefs, orderedRefs);
    const { leaseToken: _lease, ...plan } = bound, actual = selectionRows(recipe);
    if (corrupt) {
      const old = actual[0]!, r = readSleepTrainingRow(old.rowBytes), tokens = [...r.tokenIds];
      tokens[1] = (tokens[1]! + 1) % 3;
      actual[0] = { ...old, rowBytes: sleepCanonical({ ...r, tokenIds: tokens, renderedUtf8: 'SYNTHETIC token sequence: ' + tokens.join(' ') }) };
    }
    const record: Record = { recipe, actual, plan, submits: 0, numerical: null };
    records.set(job.id, record); writeJson(directory, 'plan-' + arm + '.json', plan);
    return { prepared: owner.prepare(bound), record, original, bound };
  }
  return { store, scope, pool, inputDigest, owner, journal, prepare };
}
const settle = (): Promise<void> => new Promise(resolve => setImmediate(resolve));

test('historical: primary-three-arm-native-consumption is consumed evidence', {
  skip: 'Do not replay or retune: the original STATE_RULE quality gate failed at 17/20 important recall; retain its registered evidence.',
}, async t => {
  const directory = fixtureRoot('primary-three-arm-native-consumption');
  const f = nativeFixture(t, directory);
  const gold = Array.from({ length: 96 }, (_, i) => i < 20 ? 'IMPORTANT' : i < 84 ? 'ACCEPTABLE' : 'AVOID');
  writeJson(directory, 'independent-gold.json', { gold, targetArm: 'STATE_RULE', thresholds: { recall: 0.9, falseSelectionRate: 0.1 } });
  const byKey = new Map(f.pool.map((e, i) => [stateReplayRowKey(e), i]));
  const metrics: unknown[] = [], completedArms: StateReplayMode[] = [];
  let targetGate = 'NOT_EVALUATED', mechanism = 'FAIL';
  try {
    const arms = (['RULE', 'STATE_RULE', 'UNIFORM'] as const).map(mode => planStateReplay(f.pool, shifted(), policy(), mode));
    assert.equal(sleepHash(f.pool), f.inputDigest);
    for (const recipe of arms) {
      const selectedIndices = recipe.selected.map(s => byKey.get(s.rowKey)!);
      const important = selectedIndices.filter(i => gold[i] === 'IMPORTANT').length;
      const avoid = selectedIndices.filter(i => gold[i] === 'AVOID').length;
      const importantRecall = important / 20;
      const falseSelectionRate = selectedIndices.length ? avoid / selectedIndices.length : null;
      const thresholdResult = selectedIndices.length && important * 10 >= 20 * 9 && avoid * 10 <= selectedIndices.length ? 'PASS' : 'FAIL';
      if (recipe.mode === 'STATE_RULE') targetGate = thresholdResult;
      const selectionReport = { arm: recipe.mode, role: recipe.mode === 'STATE_RULE' ? 'PREREGISTERED_TARGET' : 'CONTROL',
        qualityGate: recipe.mode === 'STATE_RULE' ? thresholdResult : 'NOT_APPLICABLE_CONTROL',
        importantSelected: important, importantDenominator: 20, importantRecall,
        avoidSelected: avoid, selectedCount: selectedIndices.length, falseSelectionRate,
        selectedIndices, usage: recipe.usage, phases: recipe.phases, exclusions: recipe.exclusions, scores: recipe.scores,
        readiness: recipe.readiness, status: recipe.status, inputDigest: f.inputDigest,
        randomUniverseDigest: recipe.randomUniverseDigest, datasetDigest: recipe.datasetDigest, configDigest: recipe.configDigest };
      // Preserve measured selection metrics even if a later native gate fails.
      metrics.push({ ...selectionReport, consumption: 'NOT_RUN' });
      writeJson(directory, 'selection-' + recipe.mode + '.json', selectionReport);
      assert.equal(recipe.eligibility.inputCount, 96); assert.equal(recipe.selected.length, 32);
      assert.equal(recipe.usage.tokens, 256); assert.equal(recipe.usage.refs, 32);
      assert.equal(recipe.readiness, 'READY_SYNTHETIC');
      assert.equal(recipe.randomUniverseDigest, arms[0]!.randomUniverseDigest);
      assert.deepEqual(randomKeys(recipe), randomKeys(arms[0]!));
      assert.equal(recipe.phases.RANDOM.oldTokens, 32); assert.equal(recipe.phases.RANDOM.newTokens, 32);
      assert.equal(recipe.phases.RULE.oldTokens, 96); assert.equal(recipe.phases.RULE.newTokens, 96);
      const prepared = f.prepare(recipe, recipe.mode);
      const handle = f.owner.run(prepared.prepared); await settle();
      const result = prepared.record.numerical;
      const report = { ...selectionReport, consumption: f.owner.status(handle), submits: prepared.record.submits, numerical: result };
      metrics[metrics.length - 1] = report;
      writeJson(directory, 'arm-' + recipe.mode + '.json', report);
      assert.ok(result);
      assert.equal(prepared.record.submits, 1); assert.equal(f.owner.run(prepared.prepared), handle);
      assert.equal(prepared.record.submits, 1);
      assert.equal(f.owner.status(handle).state, 'COMPLETED'); assert.equal(f.owner.status(handle).physical, 'SETTLED');
      assert.equal(result.examples, 32); assert.equal(result.inputTokens, 256); assert.equal(result.lossTokens, 96);
      assert.equal(result.totalInputTokens, 512); assert.equal(result.totalLossTokens, 192); assert.equal(result.updates, 2);
      assert.deepEqual(result.parametersBefore, PRE);
      assert.equal(result.steps[0]!.klBefore, 0); assert.equal(result.steps[0]!.klGradientNorm, 0);
      assert.ok(result.steps[1]!.klBefore > 0); assert.ok(result.steps[1]!.klGradientNorm > 0);
      assert.notDeepEqual(result.parametersAfter, result.parametersBefore);
      assert.equal(result.executedPositions.length, 96);
      const expected = recipe.selected.flatMap(s => [1, 3, 6].map(position => ({ rowKey: s.rowKey, position })));
      assert.deepEqual(result.executedPositions.map(({ rowKey, position }) => ({ rowKey, position })), expected);
      completedArms.push(recipe.mode);
    }
    mechanism = 'PASS';
  } finally {
    // Never rerun for a summary: partial failure, NOT_RUN arms and quality FAIL
    // all survive in ordinary JSON, separate from the mechanism outcome.
    writeJson(directory, 'three-arm-metrics.json', { inputDigest: f.inputDigest, seed: SEED,
      mechanism, qualityTarget: 'STATE_RULE', qualityGate: targetGate,
      qualityThresholds: { importantRecall: 0.9, falseSelectionRate: 0.1 }, arms: metrics, completedArms,
      incompleteArms: (['RULE', 'STATE_RULE', 'UNIFORM'] as const).filter(arm => !completedArms.includes(arm)),
      noRetuning: true, realModelWeights: 'NOT_RUN', serverExecution: 'UNKNOWN', evidence: 'SYNTHETIC_ONLY' });
  }
  t.diagnostic('STATE_RULE qualityGate=' + targetGate + '; read three-arm-metrics.json (not TAP-escaped source keys)');
});

scenario('native-revocation-final-gate-zero-submit', (t, directory) => {
  const f = nativeFixture(t, directory, 36), recipe = planStateReplay(f.pool, neutral(), policy(), 'RULE');
  const p = f.prepare(recipe, 'revoked');
  f.store.revoke(f.scope, recipe.sourceRefs[0]!);
  assert.throws(() => f.owner.run(p.prepared));
  assert.equal(p.record.submits, 0); assert.equal(f.journal.status().events, 0);
  writeJson(directory, 'revocation.json', { submits: p.record.submits, journalEvents: f.journal.status().events,
    boundary: 'ORIGINAL_STORE_FINAL_LEASE_GATE_AFTER_PREPARE' });
});

scenario('native-tamper-unknown-held-no-retry', async (t, directory) => {
  const f = nativeFixture(t, directory, 36), recipe = planStateReplay(f.pool, neutral(), policy(), 'RULE');
  const p = f.prepare(recipe, 'tampered', true), handle = f.owner.run(p.prepared); await settle();
  assert.equal(p.record.submits, 1); assert.equal(p.record.numerical, null);
  assert.equal(f.owner.status(handle).state, 'UNKNOWN'); assert.equal(f.owner.status(handle).physical, 'HELD');
  assert.equal(f.owner.run(p.prepared), handle); assert.equal(p.record.submits, 1);
  writeJson(directory, 'tamper.json', { submits: p.record.submits, numerical: p.record.numerical, status: f.owner.status(handle),
    repeatedHandle: 'SAME_HANDLE_NO_SECOND_SUBMIT', retry: 'NOT_PERFORMED' });
});


scenario('pre-sleep-snapshot-weights-and-adapter-binding', (_t, directory) => {
  const versionA = version(), policyA = policy(), poolA = [example(0), example(1)];
  const weightsBQ = [300_000, -100_000, 50_000, -200_000, 150_000, 100_000, 100_000, -50_000, -150_000];
  const weightsBDigest = sleepHash(weightsBQ);
  const policyB = policy({ lossModels: { ...policyA.lossModels,
    preSleep: { ...policyA.lossModels.preSleep, weightsDigest: weightsBDigest } } });
  const rebindPre = (versionDigest: string, weightsQ: readonly number[], weightsDigest: string, prefix: string): SleepReplayCandidate[] =>
    poolA.map((e, i) => {
      if (e.nll.kind !== 'SYNTHETIC_NUMERIC') throw Error('numeric fixture required');
      const actualRow = readSleepTrainingRow(e.rowBytes);
      return { ...e, nll: { ...e.nll, preSleep: { ...e.nll.preSleep, versionDigest,
        receiptJson: JSON.stringify(receipt(actualRow, weightsQ.map(x => x / Q), weightsDigest, prefix + i)) } } };
    });
  // Keep valid version A (and its target digest) intact. Recompute every actual
  // pre-sleep token NLL with B, its policy weight digest and its receipt binding.
  const poolB = rebindPre(PRE_VERSION, weightsBQ, weightsBDigest, 'pre-weight-b-');
  const snapshotA = versionA.snapshots[0]!;
  const adapterData = { baseDigest: snapshotA.baseDigest, layoutDigest: snapshotA.layoutDigest,
    weightsDigest: h(89), plasticSnapshotDigest: snapshotA.digest, parentAdapterDigest: null };
  const adapter = { ...adapterData, digest: trainingAdapterSnapshotDigest(adapterData) };
  const adaptedVersion: TrainingVersionRequest = { ...versionA,
    target: { ...versionA.target, adapterDigest: adapter.digest }, adapters: [adapter] };
  const adaptedDigest = trainingArtifactVersionDigest(adaptedVersion.target);
  const adaptedPolicy = policy({ lossModels: { ...policyA.lossModels,
    preSleep: { ...policyA.lossModels.preSleep, versionDigest: adaptedDigest } },
    lossRecipe: { ...policyA.lossRecipe, kl: { ...policyA.lossRecipe.kl, referenceVersionDigest: adaptedDigest } } });
  const adaptedPool = rebindPre(adaptedDigest, PRE_Q, policyA.lossModels.preSleep.weightsDigest, 'pre-adapter-declared-');
  writeJson(directory, 'version-weight-binding-inputs.json', { versionA, policyA, poolA, weightsBQ, policyB, poolB,
    adaptedVersion, adaptedPolicy, adaptedPool });
  assert.equal(inspectTrainingArtifactVersion(versionA).review, 'REVIEWABLE_DECLARATIONS');
  assert.equal(inspectTrainingArtifactVersion(adaptedVersion).review, 'REVIEWABLE_DECLARATIONS');
  assert.equal(policyB.lossModels.preSleep.versionDigest, PRE_VERSION);
  assert.notEqual(weightsBDigest, snapshotA.weightsDigest);
  const recipeA = planStateReplay(poolA, neutral(), policyA, 'RULE');
  const recipeB = planStateReplay(poolB, neutral(), policyB, 'RULE');
  const adaptedRecipe = planStateReplay(adaptedPool, neutral(), adaptedPolicy, 'RULE');
  for (const r of [recipeA, recipeB, adaptedRecipe]) {
    assert.equal(r.readiness, 'READY_SYNTHETIC'); assert.ok(r.scores.every(s => s.nll.mask));
  }
  assert.deepEqual(randomKeys(recipeB), randomKeys(recipeA));
  for (let i = 0; i < poolA.length; i++) {
    const a = poolA[i]!.nll, b = poolB[i]!.nll;
    if (a.kind !== 'SYNTHETIC_NUMERIC' || b.kind !== 'SYNTHETIC_NUMERIC') throw Error('numeric fixture required');
    const checkedA = validateLogprobReceipt(JSON.parse(a.preSleep.receiptJson));
    const checkedB = validateLogprobReceipt(JSON.parse(b.preSleep.receiptJson));
    assert.equal(checkedA.status, 'VALID'); assert.equal(checkedB.status, 'VALID');
    if (checkedA.status !== 'VALID' || checkedB.status !== 'VALID') throw Error('valid receipt required');
    assert.notDeepEqual(checkedA.values, checkedB.values);
  }
  const job: PrepareTrainingInput['job'] = { id: 'snapshot-binding-declaration-only',
    epoch: { id: 'synthetic', generation: 1, consentRevision: 1 }, sourceRefs: [...recipeA.sourceRefs].reverse() };
  const inputA = { ...context(recipeA, job, 'synthetic-lease'), inputVersion: versionA };
  const boundA = bindStateReplayTraining(recipeA, inputA);
  assert.deepEqual(boundA, inputA);
  const { leaseToken: _leaseA, ...planA } = boundA;
  assert.equal(verifyStateReplayConsumption(recipeA, selectionRows(recipeA), planA).inputTokens, 16);
  const inputB = { ...context(recipeB, job, 'synthetic-lease'), inputVersion: versionA };
  const { leaseToken: _leaseB, ...planB } = inputB;
  assert.throws(() => bindStateReplayTraining(recipeB, inputB), /KL_WEIGHTS_BINDING/);
  assert.throws(() => verifyStateReplayConsumption(recipeB, selectionRows(recipeB), planB), /KL_WEIGHTS_BINDING/);
  const adaptedInput = { ...context(adaptedRecipe, job, 'synthetic-lease'), inputVersion: adaptedVersion };
  const { leaseToken: _leaseAdapter, ...adaptedPlan } = adaptedInput;
  assert.throws(() => bindStateReplayTraining(adaptedRecipe, adaptedInput), /KL_ADAPTER_UNSUPPORTED/);
  assert.throws(() => verifyStateReplayConsumption(adaptedRecipe, selectionRows(adaptedRecipe), adaptedPlan), /KL_ADAPTER_UNSUPPORTED/);
  const corruptVersion: TrainingVersionRequest = { ...versionA,
    snapshots: versionA.snapshots.map(s => ({ ...s, weightsDigest: weightsBDigest })) };
  assert.throws(() => bindStateReplayTraining(recipeB, { ...inputB, inputVersion: corruptVersion }), /KL_VERSION/);
  writeJson(directory, 'version-weight-binding-results.json', { positiveA: 'DECLARATIONS_MATCH',
    fullyReboundB: 'KL_WEIGHTS_BINDING', validNonNullAdapter: 'KL_ADAPTER_UNSUPPORTED',
    inconsistentSnapshot: 'KL_VERSION', authority: 'NOT_AUTHENTICATED', serverExecution: 'UNKNOWN' });
});

scenario('recipe-job-and-whole-row-binding', (_t, directory) => {
  const pool = Array.from({ length: 12 }, (_, i) => example(i));
  const recipe = planStateReplay(pool, neutral(), policy(), 'RULE');
  const job: PrepareTrainingInput['job'] = { id: 'native-declaration-only',
    epoch: { id: 'synthetic', generation: 7, consentRevision: 3 }, sourceRefs: [...recipe.sourceRefs].reverse() };
  const input = context(recipe, job, 'synthetic-declaration-lease'), bound = bindStateReplayTraining(recipe, input);
  assert.deepEqual(bound, input); assert.ok(Object.isFrozen(bound.job.sourceRefs));
  assert.equal(bound.job.id, job.id); assert.deepEqual(bound.job.epoch, job.epoch);
  assert.equal(bound.splitDigest, h(30)); assert.equal(bound.evaluationPolicyDigest, h(31));
  const { leaseToken: _lease, ...plan } = bound;
  const actual = selectionRows(recipe), checked = verifyStateReplayConsumption(recipe, actual, plan);
  assert.equal(checked.inputTokens, 96); assert.equal(checked.lossTokens, 36);
  assert.throws(() => verifyStateReplayConsumption(recipe, actual.slice(1), plan), /CONSUMPTION_ROW_COUNT/);
  assert.throws(() => verifyStateReplayConsumption(recipe, [...actual].reverse(), plan), /CONSUMPTION_ROW_BINDING/);
  for (const key of ['datasetDigest', 'configDigest', 'tokenizerDigest'] as const)
    assert.throws(() => bindStateReplayTraining(recipe, { ...input, [key]: h(999) }), /TRAINING_DIGEST_BINDING/);
  assert.throws(() => bindStateReplayTraining(recipe, { ...input, plannedSteps: '1' }), /TRAINING_DIGEST_BINDING/);
  const sourceSets = [
    job.sourceRefs.slice(1), [...job.sourceRefs, { id: 'extra-native-ref', revision: 1 }],
    [...job.sourceRefs, job.sourceRefs[0]!], job.sourceRefs.map(r => ({ ...r, revision: r.revision + 1 })),
  ];
  for (const sourceRefs of sourceSets)
    assert.throws(() => bindStateReplayTraining(recipe, { ...input, job: { ...job, sourceRefs } }), /JOB_SOURCES/);
  assert.throws(() => bindStateReplayTraining({ ...recipe, usage: { ...recipe.usage, tokens: 0 } }, input), /RECIPE_BINDING/);
  assert.throws(() => bindStateReplayTraining(recipe, { ...input, lossConfigHash: recipe.lossConfigHash } as PrepareTrainingInput), /FIELDS/);
  const missing = { ...pool[0]!, m4Salience: { mask: false as const, valueQ: null, reason: 'NO_NATIVE_PRODUCER' } };
  const degraded = planStateReplay([missing, ...pool.slice(1)], neutral(), policy(), 'RULE');
  const changed = degraded.scores.find(s => s.rowKey === stateReplayRowKey(missing))!;
  const values = changed.features.map(f => f.mask ? f.valueQ! : 0);
  assert.equal(changed.baseScoreQ, Number(sleepRoundEven(values.reduce((n, v, i) =>
    n + BigInt(v) * BigInt(STATE_REPLAY_WEIGHTS_Q[i]!), 0n), BigInt(Q))));
  assert.equal(changed.status, 'DEGRADED'); assert.equal(changed.features[1]!.valueQ, null);
  const interaction = { ...pool[0]!, tags: { ...pool[0]!.tags,
    arousal: { mask: true, valueQ: 1, evidence: { ...(pool[0]!.tags.arousal as Extract<SleepEventSignal, { mask: true }>).evidence,
      dependencies: ['interaction'] } } } } as unknown as SleepReplayCandidate;
  assert.throws(() => planStateReplay([interaction], neutral(), policy(), 'RULE'), /DEPENDENCY/);
  writeJson(directory, 'binding-summary.json', { datasetDigest: recipe.datasetDigest, configDigest: recipe.configDigest,
    inputTokens: checked.inputTokens, lossTokens: checked.lossTokens, nativeAuthority: 'NOT_CLAIMED_BY_PURE_BINDING',
    originalPlan: plan, missingFeatureScore: changed });
});
