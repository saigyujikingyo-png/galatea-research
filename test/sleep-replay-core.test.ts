import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { canonical, frozenCopy } from '../src/curation-types.ts';
import type { Job, SourceRef } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal } from '../src/training-journal.ts';
import { SyntheticTrainAdapter } from '../src/train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, SyntheticTrainer, SyntheticTrainingPlan } from '../src/train-adapter-lifecycle.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingArtifactVersionDigest } from '../src/training-artifact-version.ts';
import type { TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { fitReplaySalience, scoreReplaySalience, selectSleepReplay, selectUniformReplay,
  selectRecentReplay, computeReplayKL, bindSleepReplayTraining } from '../src/sleep-replay-core.ts';
import type { ReplayFeatures, ReplayEpisode, ReplaySelectionOptions, ReplaySalienceExample,
  ReplayKLRecipe, SleepReplayBatch } from '../src/sleep-replay-core.ts';

const h = (n: number): string => n.toString(16).padStart(64, '0');
const hash = (x: unknown): string => createHash('sha256').update(canonical(x)).digest('hex');
const allObserved = { predictionError: true, novelty: true, explicitImportance: true, affect: true };
function signal(x: number): ReplayFeatures {
  return { values: { predictionError: x, novelty: x, explicitImportance: x, affect: x }, mask: { ...allObserved } };
}
function version(): TrainingVersionRequest {
  const binding = { baseDigest: h(1), layoutDigest: h(2) };
  const data = { ...binding, weightsDigest: h(3), parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root = { ...data, digest: plasticSnapshotDigest(data) };
  return { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    target: { ...binding, plasticSnapshotDigest: root.digest, adapterDigest: null }, current: null,
    snapshots: [root], adapters: [], revocations: [] };
}
const preSleepVersion = trainingArtifactVersionDigest(version().target);
const KL: ReplayKLRecipe = { direction: 'PRE_SLEEP_TO_CANDIDATE', referenceVersionDigest: preSleepVersion,
  temperature: 2, coefficient: 0.15 };
const options = (delta: Partial<ReplaySelectionOptions> = {}): ReplaySelectionOptions => ({
  asOf: 1000, recentSince: 500, tokenBudget: 50, maxSourceRefs: 32, oldTokenFraction: 0.4, diversityWeight: 0.25,
  tokenizerDigest: h(20), kl: KL, ...delta,
});
const sample = (id: string, timestamp = 600, cost = 10, strength = 0.5, group = 'topic-a'): ReplayEpisode => ({
  sourceRefs: [{ id, revision: 1 }], timestamp, tokenCost: cost, diversityKey: group,
  features: signal(strength), exampleDigest: hash(['synthetic-row', id]),
});
const smallModel = () => fitReplaySalience([
  { features: signal(0), target: 0 }, { features: signal(0.1), target: 0 },
  { features: signal(0.9), target: 1 }, { features: signal(1), target: 1 },
], { steps: 300, learningRate: 0.5, l2: 0.001 });

// New bounded regression data frozen before execution. No old-day replay or new quality target.
const FIT = { steps: 800, learningRate: 0.5, l2: 0.001 } as const;
const REVISION_UNIFORM_SEED = 0x6a32b001;
const multi = (ids: string[], timestamp = 600, cost = 5, strength = 0.5): ReplayEpisode => ({
  ...sample(ids.join(':'), timestamp, cost, strength), sourceRefs: ids.map(id => ({ id, revision: 1 })),
});
function choices(input: ReplayEpisode[], o: ReplaySelectionOptions) {
  return [selectSleepReplay(input, o, smallModel()), selectUniformReplay(input, o, REVISION_UNIFORM_SEED), selectRecentReplay(input, o)];
}

test('historical: one-day benchmark at 9847f05 is consumed evidence', {
  skip: 'Do not replay or retune: 43/43 at 105 refs is historical; a 32-ref batch has at most 32/43 coverage on that pool.',
}, () => {});

test('revision: exact source dedup, eligibility and conflicts share both budgets', () => {
  const e = multi(['b', 'a'], 100, 10);
  const input = [e, { ...e, sourceRefs: [...e.sourceRefs].reverse() }, sample('future', 1001), sample('oversize', 600, 51), sample('c')];
  const o = options();
  for (const b of choices(input, o)) {
    assert.deepEqual(b.eligibility, { inputCount: 5, eligibleCount: 3, duplicateCount: 1, futureCount: 1 });
    assert.equal(b.usage.tokens, 20); assert.equal(b.usage.uniqueSourceRefs, 3);
    assert.equal(b.unselected.length, 1); assert.equal(b.unselected[0]!.reason, 'TOKEN_BUDGET');
    assert.ok(Object.isFrozen(b.episodes[0]!.features.values));
  }
  const conflict = { ...sample('a'), sourceRefs: [{ id: 'a', revision: 2 }] };
  for (const choose of [(x: ReplayEpisode[], settings = o) => selectSleepReplay(x, settings, smallModel()),
    (x: ReplayEpisode[], settings = o) => selectUniformReplay(x, settings, REVISION_UNIFORM_SEED),
    (x: ReplayEpisode[], settings = o) => selectRecentReplay(x, settings)]) {
    assert.throws(() => choose([sample('a'), conflict]), /SOURCE_REVISION_CONFLICT/);
    assert.throws(() => choose([sample('a'), { ...sample('a'), exampleDigest: h(8) }]), /DUPLICATE_CONFLICT/);
    for (const cap of [0, 33, 1.5]) assert.throws(() => choose([sample('a')], options({ maxSourceRefs: cap })), /INPUT/);
    const { maxSourceRefs: _cap, ...missing } = o;
    assert.throws(() => choose([sample('a')], missing as ReplaySelectionOptions), /INPUT/);
  }
});

test('revision: whole-token packing borrows both budgets and preserves determinism', () => {
  const m = smallModel(), o = options();
  const input = Array.from({ length: 12 }, (_, i) => sample('ref-' + i, i < 6 ? 100 : 600, 10, 0.5, 'topic-' + (i % 3)));
  const b = selectSleepReplay(input, o, m);
  assert.deepEqual(b, selectSleepReplay([...input].reverse(), o, m));
  assert.equal(b.usage.oldTokens, 20); assert.equal(b.usage.newTokens, 30); assert.equal(b.usage.tokens, 50);
  const borrowed = selectSleepReplay([sample('old', 100, 6), sample('new', 600, 6)],
    options({ tokenBudget: 10, maxSourceRefs: 2, oldTokenFraction: 0.5 }), m);
  assert.equal(borrowed.usage.tokens, 6); assert.equal(borrowed.usage.unusedTokens, 4);
  const diverse = selectSleepReplay([sample('a'), sample('b'), sample('c', 600, 10, 0.5, 'topic-b')], options({ tokenBudget: 20 }), m);
  assert.equal(diverse.usage.diversityKeys, 2);
  const empty = selectSleepReplay(input, options({ tokenBudget: 0 }), m);
  assert.equal(empty.usage.oldTokenFraction, null); assert.equal(empty.eligibility.eligibleCount, 12); assert.equal(empty.unselected.length, 12);
  assert.deepEqual(selectUniformReplay(input, o, REVISION_UNIFORM_SEED), selectUniformReplay([...input].reverse(), o, REVISION_UNIFORM_SEED));
  assert.ok(selectRecentReplay(input, o).episodes.every(e => e.timestamp === 600));
});

test('revision: 33 independent refs obey the same 32-ref cap in every selector', () => {
  const input = Array.from({ length: 33 }, (_, i) => sample('cap-' + i, 600, 1));
  for (const b of choices(input, options({ tokenBudget: 64, maxSourceRefs: 32 }))) {
    assert.equal(b.episodes.length, 32); assert.equal(b.usage.uniqueSourceRefs, 32); assert.equal(b.usage.unusedSourceRefs, 0);
    assert.equal(b.usage.tokens, 32); assert.equal(b.eligibility.eligibleCount, 33);
    assert.equal(b.unselected.length, 1); assert.equal(b.unselected[0]!.reason, 'SOURCE_REF_BUDGET');
  }
});

test('revision: shared refs and zero-new-ref rows use union slots without a record cap', () => {
  for (const b of choices([multi(['a', 'b']), multi(['b', 'c'])], options({ tokenBudget: 20, maxSourceRefs: 3 }))) {
    assert.equal(b.usage.uniqueSourceRefs, 3); assert.equal(b.usage.tokens, 10); assert.equal(b.episodes.length, 2);
  }
  const rows = [multi(['a', 'b'], 600, 1, 1), multi(['a'], 600, 2, 0), multi(['b'], 600, 2, 0)];
  for (const b of choices(rows, options({ tokenBudget: 5, maxSourceRefs: 2, oldTokenFraction: 0 }))) {
    assert.equal(b.usage.uniqueSourceRefs, 2); assert.equal(b.episodes.length, 3); assert.equal(b.usage.tokens, 5);
    assert.equal(b.unselected.length, 0);
  }
});

test('revision: incremental union accepts more than 65536 repeated ref occurrences', () => {
  const ids = Array.from({ length: 32 }, (_, i) => 'union-' + i), input: ReplayEpisode[] = [];
  for (let a = 0; a < 30 && input.length < 2304; a++) for (let b = a + 1; b < 31 && input.length < 2304; b++)
    for (let c = b + 1; c < 32 && input.length < 2304; c++) input.push(multi(ids.filter((_, i) => i !== a && i !== b && i !== c), 600, 1));
  assert.equal(input.length, 2304); assert.equal(input.reduce((n, e) => n + e.sourceRefs.length, 0), 66816);
  // Linear ranked packing exercises the shared union path without a quadratic stress run.
  const b = selectRecentReplay(input, options({ tokenBudget: 2304, maxSourceRefs: 32 }));
  assert.equal(b.episodes.length, 2304); assert.equal(b.usage.tokens, 2304); assert.equal(b.usage.uniqueSourceRefs, 32);
  const job: Job = { id: 'synthetic-declaration-only', epoch: { id: 'scope', generation: 1, consentRevision: 1 },
    sourceRefs: b.sourceRefs.map(r => ({ ...r })) };
  assert.equal(bindSleepReplayTraining(b, trainingContext(b, job, 'declaration-only')).job.sourceRefs.length, 32);
});

test('revision: old-first reserves new token and ref capacity then borrows unused slots', () => {
  const old = Array.from({ length: 4 }, (_, i) => sample('old-' + i, 100, 1, 1));
  const o = options({ tokenBudget: 8, maxSourceRefs: 4, oldTokenFraction: 0.5 });
  const b = selectSleepReplay([...old, multi(['new-a', 'new-b'], 600, 2, 0)], o, smallModel());
  assert.equal(b.usage.oldTokens, 2); assert.equal(b.usage.newTokens, 2); assert.equal(b.usage.uniqueSourceRefs, 4);
  assert.ok(b.episodes.some(e => e.sourceRefs.some(r => r.id === 'new-a')));
  const borrowed = selectSleepReplay(old, o, smallModel());
  assert.equal(borrowed.usage.uniqueSourceRefs, 4); assert.equal(borrowed.usage.oldTokenFraction, 1);
});

test('revision: final rejection reasons retain budget-blocked candidates in the denominator', () => {
  const b = selectSleepReplay([multi(['a', 'b'], 600, 4, 1), multi(['a'], 600, 2, 0),
    multi(['c'], 600, 1, 0), multi(['a', 'c'], 600, 2, 0)],
  options({ tokenBudget: 5, maxSourceRefs: 2, oldTokenFraction: 0 }), smallModel());
  assert.equal(b.eligibility.eligibleCount, 4); assert.equal(b.episodes.length, 1); assert.equal(b.unselected.length, 3);
  const byRefs = new Map(b.unselected.map(e => [e.sourceRefs.map(r => r.id).join(','), e.reason]));
  assert.equal(byRefs.get('a'), 'TOKEN_BUDGET'); assert.equal(byRefs.get('c'), 'SOURCE_REF_BUDGET');
  assert.equal(byRefs.get('a,c'), 'TOKEN_AND_SOURCE_REF_BUDGET');
});

test('dev fitting learns weights; masks distinguish missing from zero without using hidden values', () => {
  const examples: ReplaySalienceExample[] = [0, 0.1, 0.2, 0.8, 0.9, 1].map(x => ({
    features: { values: { ...signal(x).values, novelty: 123 }, mask: { ...allObserved, novelty: false } }, target: Number(x > 0.5),
  }));
  const a = fitReplaySalience(examples, FIT);
  const b = fitReplaySalience(examples.map(e => ({ ...e, features: { ...e.features, values: { ...e.features.values, novelty: -999 } } })), FIT);
  assert.deepEqual(a, b); assert.ok(a.finalLoss < a.initialLoss / 2);
  assert.ok(scoreReplaySalience(examples[5]!.features, a) > scoreReplaySalience(examples[0]!.features, a));
  assert.equal(a.weights[1], 0); assert.ok(Object.isFrozen(a.weights));
  assert.throws(() => fitReplaySalience([{ ...examples[0]!, target: 1 }, { ...examples[1]!, target: 1 }], FIT), /DEV_TARGET_VARIATION/);
  assert.throws(() => scoreReplaySalience({ ...signal(1), values: { ...signal(1).values, affect: NaN } }, a), /INPUT/);
  assert.throws(() => selectSleepReplay([{ ...sample('a'), gold: true } as ReplayEpisode], options(), a), /INPUT_KEYS/);
  const getter = Object.defineProperty({}, 'features', { enumerable: true, get() { throw Error('must not invoke'); } });
  assert.throws(() => fitReplaySalience([getter as ReplaySalienceExample, examples[0]!], FIT), /SLEEP_REPLAY_INPUT/);
});

test('forward KL binds the pre-sleep version and has the executable T-squared gradient', () => {
  const r = { ...KL, coefficient: 0.2 }, logits = [2 * Math.log(0.75), 2 * Math.log(0.25)];
  const result = computeReplayKL({ versionDigest: preSleepVersion, logits }, [0, 0], r);
  const expected = 0.75 * Math.log(1.5) + 0.25 * Math.log(0.5);
  assert.ok(Math.abs(result.divergence - expected) < 1e-12);
  assert.ok(Math.abs(result.loss - 0.2 * 4 * expected) < 1e-12);
  assert.ok(Math.abs(result.candidateGradient[0]! + 0.1) < 1e-12);
  const epsilon = 1e-5;
  const plus = computeReplayKL({ versionDigest: preSleepVersion, logits }, [epsilon, 0], r).loss;
  const minus = computeReplayKL({ versionDigest: preSleepVersion, logits }, [-epsilon, 0], r).loss;
  assert.ok(Math.abs((plus - minus) / (2 * epsilon) - result.candidateGradient[0]!) < 1e-8);
  assert.equal(computeReplayKL({ versionDigest: preSleepVersion, logits }, logits, r).loss, 0);
  assert.throws(() => computeReplayKL({ versionDigest: h(99), logits }, [0, 0], r), /KL_VERSION/);
  assert.throws(() => computeReplayKL({ versionDigest: preSleepVersion, logits }, [0], r), /KL_SHAPE/);
});

function trainingContext(b: SleepReplayBatch, job: Job, leaseToken: string): PrepareTrainingInput {
  return { executionMode: 'SYNTHETIC_FIXTURE', runId: 'synthetic-replay-run', attemptId: 'synthetic-replay-attempt',
    runnerId: 'synthetic-replay-runner', job, leaseToken, datasetDigest: b.datasetDigest,
    splitDigest: h(30), tokenizerDigest: b.options.tokenizerDigest, configDigest: b.configDigest,
    evaluationPolicyDigest: h(31), plannedSteps: '1', inputVersion: version(), outputKind: 'ADAPTER' };
}
test('revision: binding recomputes both budgets and preserves the original ordered Job', () => {
  const b = selectSleepReplay([sample('a'), sample('b')], options(), smallModel());
  const job: Job = { id: 'original-job', epoch: { id: 'scope', generation: 1, consentRevision: 1 },
    sourceRefs: [...b.sourceRefs].reverse().map(r => ({ ...r })) };
  const input = trainingContext(b, job, 'original-lease'), bound = bindSleepReplayTraining(b, input);
  assert.deepEqual(bound.job.sourceRefs, job.sourceRefs); assert.deepEqual(bound, input);
  assert.notEqual(bound.job, job); assert.ok(Object.isFrozen(bound.job.sourceRefs));
  for (const name of ['datasetDigest', 'configDigest', 'tokenizerDigest'] as const)
    assert.throws(() => bindSleepReplayTraining(b, { ...input, [name]: h(99) }), /TRAINING_DIGEST_BINDING/);
  for (const sourceRefs of [[job.sourceRefs[0]!], [...job.sourceRefs, { id: 'extra', revision: 1 }],
    job.sourceRefs.map(r => ({ ...r, revision: 2 })), [...job.sourceRefs, job.sourceRefs[0]!]])
    assert.throws(() => bindSleepReplayTraining(b, { ...input, job: { ...job, sourceRefs } }), /JOB_SOURCES|SOURCE_REVISION_CONFLICT/);
  assert.throws(() => bindSleepReplayTraining({ ...b, usage: { ...b.usage, tokens: 0 } }, input), /BUDGET/);
  assert.throws(() => bindSleepReplayTraining({ ...b, usage: { ...b.usage, uniqueSourceRefs: 1 } }, input), /BUDGET/);
  assert.throws(() => bindSleepReplayTraining({ ...b, options: { ...b.options, maxSourceRefs: 1 },
    usage: { ...b.usage, uniqueSourceRefs: 1, unusedSourceRefs: 0 } }, input), /SOURCE_BUDGET/);
  assert.throws(() => bindSleepReplayTraining({ ...b, options: { ...b.options, tokenBudget: 1 },
    usage: { ...b.usage, tokens: 1, unusedTokens: 0 } }, input), /BUDGET/);
  assert.throws(() => bindSleepReplayTraining({ ...b, options: { ...b.options, maxSourceRefs: 31 },
    usage: { ...b.usage, unusedSourceRefs: 29 } }, input), /TRAINING_DIGEST_BINDING/);
  assert.throws(() => bindSleepReplayTraining(b, { ...input, inputVersion: { ...input.inputVersion,
    target: { ...input.inputVersion.target, adapterDigest: h(90) } } }), /KL_VERSION/);
});
type NumericRow = Readonly<{ inputIds: readonly number[]; lossMask: readonly number[]; targetIds: readonly number[] }>;
const toyInput = (row: NumericRow, position: number): number[] => [row.inputIds[position]! / 10, 1];
const toyForward = (weights: readonly number[], row: NumericRow, position: number): number[] => {
  const x = toyInput(row, position); return [0, 1, 2].map(k => weights[2 * k]! * x[0]! + weights[2 * k + 1]!);
};
const PRE_SLEEP_TOY = Object.freeze([0.4, -0.1, -0.2, 0.3, 0.15, -0.25]);
const CANDIDATE_START = Object.freeze([0.1, 0.2, 0.3, -0.1, -0.2, 0.1]);
/** Independent-position readout: position j uses ONLY inputIds[j], never token0
 * or a masked-out position. CE and pre-sleep KL are computed at EVERY mask=1
 * position and reduced by the actual loss-token count. This is not an LLM. */
function numericalStep(batch: SleepReplayBatch, rows: ReadonlyMap<string, NumericRow>) {
  const gradient = Array<number>(6).fill(0), klGradient = Array<number>(6).fill(0);
  const positions: Array<{ sourceKey: string; row: NumericRow; position: number }> = [];
  let attendedTokens = 0;
  for (const e of batch.episodes) {
    const sourceKey = canonical(e.sourceRefs), row = rows.get(sourceKey); assert.ok(row, 'exact selected row absent');
    assert.equal(hash(row), e.exampleDigest, 'actual training row digest mismatch');
    assert.equal(row.inputIds.length, e.tokenCost, 'actual attended token count mismatch');
    assert.equal(row.lossMask.length, row.inputIds.length); assert.equal(row.targetIds.length, row.inputIds.length);
    attendedTokens += row.inputIds.length;
    for (let j = 0; j < row.inputIds.length; j++) {
      assert.ok(Number.isSafeInteger(row.inputIds[j]) && row.inputIds[j]! >= 0);
      assert.ok(Number.isSafeInteger(row.targetIds[j]) && row.targetIds[j]! >= 0 && row.targetIds[j]! < 3);
      assert.ok(row.lossMask[j] === 0 || row.lossMask[j] === 1);
      if (row.lossMask[j] === 1) positions.push({ sourceKey, row, position: j });
    }
  }
  const lossTokens = positions.length; assert.ok(lossTokens > 0, 'no active loss positions');
  let beforeLoss = 0, beforeKL = 0;
  const objective = (weights: readonly number[], row: NumericRow, position: number) => {
    const logits = toyForward(weights, row, position), max = Math.max(...logits);
    const exp = logits.map(x => Math.exp(x - max)), denominator = exp.reduce((a, b) => a + b, 0);
    const probabilities = exp.map(x => x / denominator);
    const kl = computeReplayKL({ versionDigest: preSleepVersion, logits: toyForward(PRE_SLEEP_TOY, row, position) }, logits, batch.options.kl);
    return { loss: -Math.log(probabilities[row.targetIds[position]!]!) + kl.loss, kl, probabilities };
  };
  for (const { row, position } of positions) {
    const result = objective(CANDIDATE_START, row, position), x = toyInput(row, position);
    beforeLoss += result.loss; beforeKL += result.kl.loss;
    for (let k = 0; k < 3; k++) for (let j = 0; j < 2; j++) {
      const idx = 2 * k + j, kd = result.kl.candidateGradient[k]! * x[j]!;
      klGradient[idx] = klGradient[idx]! + kd;
      gradient[idx] = gradient[idx]! + (result.probabilities[k]! - Number(row.targetIds[position] === k)) * x[j]! + kd;
    }
  }
  for (let j = 0; j < 6; j++) { gradient[j] = gradient[j]! / lossTokens; klGradient[j] = klGradient[j]! / lossTokens; }
  const after = CANDIDATE_START.map((w, i) => w - 0.1 * gradient[i]!);
  return { examples: batch.episodes.length, attendedTokens, lossTokens,
    executedPositions: positions.map(({ sourceKey, position }) => ({ sourceKey, position })),
    beforeLoss: beforeLoss / lossTokens,
    afterLoss: positions.reduce((n, p) => n + objective(after, p.row, p.position).loss, 0) / lossTokens,
    beforeKL: beforeKL / lossTokens, gradient, klGradientNorm: Math.hypot(...klGradient),
    parametersBefore: [...CANDIDATE_START], parametersAfter: after, realModelWeightsUpdated: false as const };
}

test('revision: active token and mask-location controls change gradients while independent masked tokens do not', () => {
  const original: NumericRow = { inputIds: [1, 2, 3, 4], targetIds: [0, 1, 2, 0], lossMask: [1, 0, 1, 0] };
  const m = smallModel();
  const run = (raw: NumericRow) => {
    const row = frozenCopy(raw), e = { ...sample('numeric-control', 600, row.inputIds.length), exampleDigest: hash(row) };
    const batch = selectSleepReplay([e], options({ tokenBudget: row.inputIds.length, maxSourceRefs: 1, oldTokenFraction: 0 }), m);
    return { batch, step: numericalStep(batch, new Map([[canonical(batch.episodes[0]!.sourceRefs), row]])) };
  };
  const base = run(original);
  const changedActive = run({ ...original, inputIds: [1, 2, 9, 4] });
  const movedMask = run({ ...original, lossMask: [1, 0, 0, 1] });
  const changedMasked = run({ ...original, inputIds: [1, 99, 3, 4], targetIds: [0, 2, 2, 0] });
  for (const result of [changedActive, movedMask, changedMasked]) {
    assert.notEqual(result.batch.datasetDigest, base.batch.datasetDigest); // Each row/batch was validly rebound, not rejected by hashing.
    assert.equal(result.step.attendedTokens, 4); assert.equal(result.step.lossTokens, 2);
  }
  for (const result of [changedActive, movedMask]) {
    assert.notDeepEqual(result.step.gradient, base.step.gradient); assert.notDeepEqual(result.step.parametersAfter, base.step.parametersAfter);
  }
  assert.deepEqual(base.step.executedPositions.map(p => p.position), [0, 2]);
  assert.deepEqual(movedMask.step.executedPositions.map(p => p.position), [0, 3]);
  assert.deepEqual(changedMasked.step.gradient, base.step.gradient);
  assert.deepEqual(changedMasked.step.parametersAfter, base.step.parametersAfter); assert.equal(changedMasked.step.beforeLoss, base.step.beforeLoss);
  const twice = run({ inputIds: [...original.inputIds, ...original.inputIds],
    targetIds: [...original.targetIds, ...original.targetIds], lossMask: [...original.lossMask, ...original.lossMask] });
  assert.equal(twice.step.attendedTokens, 8); assert.equal(twice.step.lossTokens, 4);
  for (let j = 0; j < 6; j++) assert.ok(Math.abs(twice.step.gradient[j]! - base.step.gradient[j]!) < 1e-12);
});

function journalRoot(): string {
  const configured = process.env.SLEEP_REPLAY_TEST_ROOT;
  if (configured !== undefined) assert.ok(isAbsolute(configured), 'SLEEP_REPLAY_TEST_ROOT must be absolute when provided.');
  const root = realpathSync(configured ?? tmpdir());
  const repo = dirname(dirname(fileURLToPath(import.meta.url))), path = relative(repo, root);
  assert.ok(path.startsWith('..') || isAbsolute(path), 'journal must be outside the source checkout');
  return realpathSync(mkdtempSync(join(root, 'sleep-replay-'))); // Preserve evidence, no cleanup.
}
// Frozen logical native pool: 36 rows, four attended positions each; no quality/gold label.
const NATIVE_OPTIONS = options({ tokenBudget: 128, maxSourceRefs: 32, oldTokenFraction: 0.5 });
function nativeRow(i: number): NumericRow {
  return frozenCopy({ inputIds: [1 + i % 4, 2 + i % 5, 3 + i % 6, 4 + i % 7],
    targetIds: [0, 1, 2, 3].map(j => (i + j) % 3), lossMask: [1, i % 2 === 0 ? 1 : 0, 1, 0] });
}
function adapterFixture(t: TestContext, corruptRow = false) {
  const now = 1000, store = new MemoryStore(':memory:', { clock: { wall: () => now, monotonic: () => 0 } });
  t.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic',
    personaId: 'synthetic', relationshipId: 'synthetic' }), true);
  const accepted: SourceRef[] = [];
  for (let i = 0; i < 36; i++) {
    const receipt = store.acceptEvent(scope, { source: 'synthetic-replay', eventKey: 'episode-' + i,
      evidence: { speakerId: 'synthetic-sensor', speakerRole: 'sensor', mode: 'observation',
        selectedText: 'SYNTHETIC per-position replay fixture ' + i, occurredAt: i < 18 ? 100 : 600 } });
    assert.equal(receipt.currentStatus, 'active'); accepted.push({ id: receipt.id, revision: receipt.revision });
  }
  const ticket = store.beginRun(scope), rows = new Map<string, NumericRow>();
  const episodes = accepted.map((ref, i) => {
    const selected = store.selectedEventForRun(ticket, { source: 'synthetic-replay', eventKey: 'episode-' + i });
    assert.deepEqual(selected!.ref, ref);
    const row = nativeRow(i), sourceRefs = [{ ...selected!.ref }]; rows.set(canonical(sourceRefs), row);
    return { sourceRefs, timestamp: selected!.evidence.occurredAt!, tokenCost: row.inputIds.length,
      diversityKey: 'numeric-topic-' + (i % 6), features: signal(0.2 + 0.6 * (i % 5) / 4), exampleDigest: hash(row) };
  });
  const inputDigest = hash(episodes);
  // Native IDs come from MemoryStore randomUUID; capture them BEFORE any ranking.
  t.diagnostic(JSON.stringify({ scope: 'REVISION_NATIVE_INPUT_BINDING', inputDigest, options: NATIVE_OPTIONS,
    uniformSeed: REVISION_UNIFORM_SEED, logicalRows: episodes.map((e, index) => ({ index, ...e, row: nativeRow(index) })) }));
  const methods = choices(episodes, NATIVE_OPTIONS), batch = methods[0]!;
  assert.equal(hash(episodes), inputDigest);
  for (const method of methods) {
    assert.equal(method.eligibility.eligibleCount, 36); assert.equal(method.episodes.length, 32);
    assert.equal(method.usage.tokens, 128); assert.equal(method.usage.uniqueSourceRefs, 32);
    assert.equal(method.unselected.length, 4);
  }
  t.diagnostic(JSON.stringify({ scope: 'REVISION_SAME_NATIVE_POOL', inputDigest,
    methods: methods.map(b => ({ strategy: b.strategy, usage: b.usage, sourceRefs: b.sourceRefs, unselected: b.unselected })) }));
  // Entire selected batch, not a two-row subset, enters the existing native Job.
  const job = store.beginJob(scope, [...batch.sourceRefs].reverse().map(r => ({ ...r })), 'training');
  const lease = store.claimLease(scope, job.id), input = trainingContext(batch, job, lease.token);
  const bound = bindSleepReplayTraining(batch, input), directory = journalRoot();
  const journal = TrainingJournal.create({ directory, journalId: 'synthetic-sleep-replay', authority: () => ({
    scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
    runtimeId: 'synthetic-replay-runtime', now, expiresAt: 100000, read: true, write: true, export: true }) });
  t.after(() => journal.close());
  const expectedPositions: Array<{ sourceKey: string; position: number }> = [];
  for (const e of batch.episodes) {
    const sourceKey = canonical(e.sourceRefs), row = rows.get(sourceKey)!;
    row.lossMask.forEach((active, position) => { if (active === 1) expectedPositions.push({ sourceKey, position }); });
  }
  if (corruptRow) {
    const key = canonical(batch.episodes[0]!.sourceRefs), row = rows.get(key)!;
    rows.set(key, frozenCopy({ ...row, targetIds: row.targetIds.map((v, j) => j === 0 ? (v + 1) % 3 : v) }));
  }
  let submits = 0, step: ReturnType<typeof numericalStep> | null = null;
  const { leaseToken: _leaseToken, ...expectedPlan } = bound;
  const trainer: SyntheticTrainer = { executionMode: 'SYNTHETIC_FIXTURE', runnerId: input.runnerId,
    submit(plan: SyntheticTrainingPlan) {
      submits++; assert.equal(canonical(plan), canonical(expectedPlan));
      assert.equal(plan.datasetDigest, batch.datasetDigest); assert.equal(plan.configDigest, batch.configDigest);
      assert.equal(trainingArtifactVersionDigest(plan.inputVersion.target), batch.options.kl.referenceVersionDigest);
      step = numericalStep(batch, rows);
      return { started: Promise.resolve(), result: Promise.resolve({ outcome: 'COMPLETED' as const }), settled: Promise.resolve(),
        cancel() {}, async checkpoint() { throw Error('numeric fixture does not export model weights'); } };
    } };
  const owner = new SyntheticTrainAdapter(store, journal, trainer);
  return { store, scope, batch, input, bound, owner, journal, directory, expectedPositions, inputDigest, stats: () => ({ submits, step }) };
}

test('revision: complete selected native batch consumes every active loss position', async t => {
  const f = adapterFixture(t), prepared = f.owner.prepare(f.bound), handle = f.owner.run(prepared);
  await new Promise<void>(resolve => setImmediate(resolve));
  const stats = f.stats(); assert.equal(stats.submits, 1); assert.ok(stats.step);
  assert.equal(stats.step.examples, f.batch.episodes.length); assert.equal(stats.step.examples, 32);
  assert.equal(stats.step.attendedTokens, f.batch.usage.tokens); assert.equal(stats.step.attendedTokens, 128);
  assert.equal(stats.step.lossTokens, f.expectedPositions.length); assert.ok(stats.step.lossTokens < stats.step.attendedTokens);
  assert.deepEqual(stats.step.executedPositions, f.expectedPositions);
  assert.ok(stats.step.klGradientNorm > 0); assert.ok(stats.step.beforeKL > 0); assert.ok(stats.step.afterLoss < stats.step.beforeLoss);
  assert.notDeepEqual(stats.step.parametersAfter, stats.step.parametersBefore);
  assert.equal(f.owner.status(handle).state, 'COMPLETED'); assert.equal(f.owner.status(handle).physical, 'SETTLED');
  assert.equal(f.owner.status(handle).realTrainingPerformed, false);
  assert.equal(f.owner.run(prepared), handle); assert.equal(f.stats().submits, 1);
  t.diagnostic(JSON.stringify({ scope: 'REVISION_PER_POSITION_CONSUMPTION', inputDigest: f.inputDigest,
    sourceRefCount: f.batch.sourceRefs.length, datasetDigest: f.batch.datasetDigest, configDigest: f.batch.configDigest,
    referenceVersionDigest: preSleepVersion, ...stats.step, modelCheckpoint: 'NOT_EXPORTED', activation: 'NOT_PERFORMED' }));
});

test('revision: revoked native sources prevent preparation of the complete selected batch', t => {
  const f = adapterFixture(t); f.store.revoke(f.scope, f.batch.sourceRefs[0]!);
  assert.throws(() => f.owner.prepare(f.bound)); assert.equal(f.stats().submits, 0); assert.equal(f.journal.status().events, 0);
});

test('revision: actual payload substitution remains UNKNOWN without retry', async t => {
  const f = adapterFixture(t, true), prepared = f.owner.prepare(f.bound), handle = f.owner.run(prepared);
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(f.stats().step, null); assert.equal(f.stats().submits, 1);
  assert.equal(f.owner.status(handle).state, 'UNKNOWN'); assert.equal(f.owner.status(handle).physical, 'HELD');
  assert.equal(f.owner.run(prepared), handle); assert.equal(f.stats().submits, 1);
});
