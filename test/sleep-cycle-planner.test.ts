import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { canonical, frozenCopy } from '../src/curation-types.ts';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal } from '../src/training-journal.ts';
import { SyntheticTrainAdapter } from '../src/train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, SyntheticTrainer } from '../src/train-adapter-lifecycle.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingArtifactVersionDigest } from '../src/training-artifact-version.ts';
import type { TrainingVersionRequest } from '../src/training-artifact-version.ts';
import { bindSleepReplayTraining, computeReplayKL, fitReplaySalience, selectSleepReplay } from '../src/sleep-replay-core.ts';
import type { ReplayEpisode, ReplayFeatures, ReplaySelectionOptions } from '../src/sleep-replay-core.ts';
import { planSleepCycles } from '../src/sleep-cycle-planner.ts';
import type { SleepCycleJobInput, SleepCycleMenu, SleepCyclePlanningInput, SleepCyclePolicy,
  SleepCycleScenario, SleepPhaseCost } from '../src/sleep-cycle-planner.ts';

const h = (n: number) => n.toString(16).padStart(64, '0');
const hash = (v: unknown) => createHash('sha256').update(canonical(v)).digest('hex');
const zero: SleepPhaseCost = { durationMs: 0, tokens: 0, steps: 0 };
const TEACHER = [0.1, -0.1, 0.2];
function features(value: number): ReplayFeatures {
  return { values: { predictionError: value, novelty: value, explicitImportance: value, affect: value },
    mask: { predictionError: true, novelty: true, explicitImportance: true, affect: true } };
}
const model = fitReplaySalience([0, 0.1, 0.9, 1].map(x => ({ features: features(x), target: Number(x > 0.5) })),
  { steps: 30, learningRate: 0.5, l2: 0.001 });
function version(): TrainingVersionRequest {
  const binding = { baseDigest: h(1), layoutDigest: h(2) };
  const data = { ...binding, weightsDigest: hash(TEACHER), parentSnapshotDigest: null, absorbedAdapterDigest: null };
  const root = { ...data, digest: plasticSnapshotDigest(data) };
  return { executionMode: 'SYNTHETIC_FIXTURE', operation: 'ACTIVATE',
    baseline: { ...binding, modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: root.digest },
    target: { ...binding, plasticSnapshotDigest: root.digest, adapterDigest: null }, current: null,
    snapshots: [root], adapters: [], revocations: [] };
}
const teacherVersion = trainingArtifactVersionDigest(version().target);
const options: ReplaySelectionOptions = { asOf: 100, recentSince: 50, tokenBudget: 1000, maxSourceRefs: 32,
  oldTokenFraction: 0, diversityWeight: 0, tokenizerDigest: h(4),
  kl: { direction: 'PRE_SLEEP_TO_CANDIDATE', referenceVersionDigest: teacherVersion, temperature: 2, coefficient: 0.15 } };
function episode(key: string): ReplayEpisode {
  return { sourceRefs: [{ id: key, revision: 1 }], timestamp: 75, tokenCost: 2,
    diversityKey: 'synthetic-skill', features: features(0.5), exampleDigest: hash(['synthetic', key]) };
}
function job(id: string, candidates: readonly ReplayEpisode[]): SleepCycleJobInput {
  return { id, candidates, selectionOptions: options, salienceModel: model, exposures: 1,
    trainingMs: 2, trainingSteps: 1, teacherTokens: 0, overhead: { durationMs: 1, tokens: 1, steps: 0 } };
}
function menu(id: string, jobIds: readonly string[]): SleepCycleMenu {
  return { id, jobIds, prepare: { durationMs: 1, tokens: 1, steps: 0 }, switch: zero, dream: zero,
    checkpoint: { durationMs: 1, tokens: 0, steps: 0 }, rollback: { durationMs: 2, tokens: 1, steps: 0 } };
}
function scenario(id: string, menus: readonly SleepCycleMenu[], delta: Partial<SleepCycleScenario> = {}): SleepCycleScenario {
  return { id, probability: 1, wakeAtMs: null, checkpointPasses: Object.fromEntries(menus.map(m => [m.id, true])),
    activationAccepted: true, ...delta };
}
function problem(jobs: SleepCycleJobInput[], menus = jobs.map(j => menu(j.id, [j.id]))): SleepCyclePlanningInput {
  const refs = new Map(jobs.flatMap(j => j.candidates.flatMap(e => e.sourceRefs.map(ref => [ref.id, ref] as const))));
  return { jobs, menus, cycleLimits: [2, 3, 4], budget: { durationMs: 100, tokens: 1000, steps: 100 },
    references: [...refs.values()].map(ref => ({ ref, utility: 1 })), targetCoverage: 0.9,
    scenarios: [scenario('full', menus)] };
}
const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-12, `${a} != ${b}`);

// Independent brute force: enumerate complete observation-policy trees first,
// then evaluate each whole scenario. No production transition, cache or solver.
function allPolicies(menus: readonly SleepCycleMenu[], depth: number, used = new Set<string>()): SleepCyclePolicy[] {
  const result: SleepCyclePolicy[] = [{ kind: 'STOP' }];
  if (!depth) return result;
  for (const m of menus) if (!m.jobIds.some(j => used.has(j))) {
    const nextUsed = new Set([...used, ...m.jobIds]);
    const children = allPolicies(menus, depth - 1, nextUsed);
    for (const pass of children) for (const reject of children) result.push({ kind: 'CYCLE', menuId: m.id, pass, reject });
  }
  return result;
}
function oracle(p: SleepCyclePlanningInput) {
  const selected = new Map(p.jobs.map(j => [j.id, selectSleepReplay(j.candidates, j.selectionOptions, j.salienceModel)]));
  let bestUtility = 0, bestCoverage = 0, bestProbability = 0;
  let count = 0;
  for (const limit of p.cycleLimits) for (const policy of allPolicies(p.menus, limit)) {
    let valid = true, utility = 0, coverage = 0, probability = 0;
    for (const s of p.scenarios) {
      if (!s.probability) continue;
      let time = 0, tokens = 0, steps = 0, stopped = s.wakeAtMs === 0, node = policy;
      const retained = new Set<string>();
      const run = (c: SleepPhaseCost) => {
        tokens += c.tokens; steps += c.steps;
        const end = time + c.durationMs;
        if (s.wakeAtMs !== null && s.wakeAtMs <= end) { time = s.wakeAtMs; stopped = true; } else time = end;
        if (time > p.budget.durationMs || tokens > p.budget.tokens || steps > p.budget.steps) valid = false;
      };
      while (!stopped && node.kind === 'CYCLE') {
        const name = node.menuId, m = p.menus.find(m => m.id === name)!;
        const costs = [m.switch, m.prepare, ...m.jobIds.map(key => {
          const j = p.jobs.find(j => j.id === key)!, b = selected.get(key)!;
          return { durationMs: j.overhead.durationMs + j.trainingMs,
            tokens: j.overhead.tokens + j.teacherTokens + b.episodes.reduce((n, e) => n + e.tokenCost, 0) * j.exposures,
            steps: j.overhead.steps + j.trainingSteps };
        }), m.dream, m.checkpoint];
        for (const c of costs) { run(c); if (stopped || !valid) break; }
        if (stopped || !valid) break;
        const pass = s.checkpointPasses[m.id]!;
        if (pass) for (const key of m.jobIds) for (const r of selected.get(key)!.sourceRefs) retained.add(r.id);
        else run(m.rollback);
        node = pass ? node.pass : node.reject;
      }
      if (!s.activationAccepted) retained.clear();
      utility += s.probability * p.references.reduce((n, r) => n + (retained.has(r.ref.id) ? r.utility : 0), 0);
      coverage += s.probability * retained.size / p.references.length;
      probability += s.probability * Number(retained.size / p.references.length >= p.targetCoverage);
    }
    count++;
    if (valid) { bestUtility = Math.max(bestUtility, utility); bestCoverage = Math.max(bestCoverage, coverage); bestProbability = Math.max(bestProbability, probability); }
  }
  return { bestUtility, bestCoverage, bestProbability, count };
}

test('finite observation policies match independent brute force for costs, wake and checkpoint scenarios', () => {
  const base = problem([job('a', [episode('a')]), job('b', [episode('b')])]);
  for (const wake of [0, 4, 5, 6, 11, null]) for (const reject of [false, true]) {
    const p = { ...base, scenarios: [scenario('one', base.menus, { probability: 0.4, wakeAtMs: wake,
      checkpointPasses: { a: true, b: !reject } }), scenario('two', base.menus, { probability: 0.6 })] };
    const expected = oracle(p), actual = planSleepCycles(p);
    near(actual.expectedActivatedUtility, expected.bestUtility);
    near(actual.coverageBounds.maximumExpectedActivatedCoverage, expected.bestCoverage);
    near(actual.coverageBounds.maximumProbabilityOfTargetCoverage, expected.bestProbability);
    assert.ok(expected.count > 10); assert.ok(actual.evaluatedStates < 200_000);
  }
});

test('43-ref denominator: one native job cannot reach 90%; two jobs can share one cycle', () => {
  const candidates = Array.from({ length: 43 }, (_, i) => episode('r-' + String(i).padStart(2, '0')));
  const first = selectSleepReplay(candidates, options, model), taken = new Set(first.sourceRefs.map(r => r.id));
  const a = job('a', candidates), b = job('b', candidates.filter(e => !taken.has(e.sourceRefs[0]!.id)));
  const one = planSleepCycles(problem([a]));
  near(one.expectedActivatedCoverage, 32 / 43); assert.equal(one.coverageBounds.requiredUniqueRefs, 39);
  assert.equal(one.coverageBounds.maximumProbabilityOfTargetCoverage, 0);
  assert.equal(one.coverageBounds.targetReachability, 'UNREACHABLE');
  const both = planSleepCycles(problem([a, b], [menu('joint', ['a', 'b'])]));
  assert.equal(both.jobs[0]!.batch.sourceRefs.length, 32); assert.equal(both.jobs[1]!.batch.sourceRefs.length, 11);
  assert.equal(both.expectedActivatedCoverage, 1); assert.equal(both.probabilityOfTargetCoverage, 1);
  assert.equal(both.chosenMaxCycles, 2); assert.equal(both.scenarios[0]!.actualCompletedCycles, 1);
  assert.equal(both.scenarios[0]!.acceptedCycles, 1);
  assert.deepEqual(both.jobs[0]!.batch, first);
  assert.ok(Object.isFrozen(both.jobs[0]!.batch.episodes));
});

test('same information set cannot choose using unseen checkpoint outcomes', () => {
  const base = problem([job('a', [episode('a')]), job('b', [episode('b')])]);
  const p = { ...base, budget: { ...base.budget, durationMs: 7 }, scenarios: [
    scenario('a-wins', base.menus, { probability: 0.5, checkpointPasses: { a: true, b: false } }),
    scenario('b-wins', base.menus, { probability: 0.5, checkpointPasses: { a: false, b: true } }),
  ] };
  const result = planSleepCycles(p);
  near(result.expectedActivatedUtility, 0.5); // A clairvoyant choice would give 1.
  assert.equal(result.scenarios[0]!.chosenMenuIds[0], result.scenarios[1]!.chosenMenuIds[0]);
  assert.deepEqual(result.policy, planSleepCycles({ ...p, scenarios: [...p.scenarios].reverse(), jobs: [...p.jobs].reverse() }).policy);
});

test('rollback can be interrupted; prior checkpoint survives and rejected updates do not', () => {
  const base = problem([job('a', [episode('a')]), job('b', [episode('b')])]);
  const p = { ...base, scenarios: [scenario('full', base.menus, { probability: 0.8 }),
    scenario('rollback-wake', base.menus, { probability: 0.2, wakeAtMs: 11, checkpointPasses: { a: true, b: false } })] };
  const result = planSleepCycles(p), interrupted = result.scenarios.find(s => s.scenarioId === 'rollback-wake')!;
  assert.deepEqual(interrupted.chosenMenuIds, ['a', 'b']); assert.equal(interrupted.termination, 'WAKE');
  assert.equal(interrupted.actualCompletedCycles, 2); assert.equal(interrupted.acceptedCycles, 1);
  assert.equal(interrupted.spentUpperBound.durationMs, 11); assert.equal(interrupted.spentUpperBound.tokens, 9);
  assert.deepEqual(interrupted.retainedRefs.map(r => r.id), ['a']); assert.equal(interrupted.completedJobRefs.length, 2);
  near(result.expectedActivatedCoverage, 0.9); near(result.probabilityOfTargetCoverage, 0.8);
});

test('phase-boundary wake is conservative and reserves tokens without claiming completion', () => {
  const base = problem([job('a', [episode('a')])]);
  const p = { ...base, scenarios: [scenario('full', base.menus, { probability: 0.5 }),
    scenario('job-boundary', base.menus, { probability: 0.25, wakeAtMs: 4 }),
    scenario('checkpoint-boundary', base.menus, { probability: 0.25, wakeAtMs: 5 })] };
  const result = planSleepCycles(p), atJob = result.scenarios.find(s => s.scenarioId === 'job-boundary')!,
    atCheckpoint = result.scenarios.find(s => s.scenarioId === 'checkpoint-boundary')!;
  assert.equal(atJob.selectedRefs.length, 1); assert.equal(atJob.completedJobRefs.length, 0);
  assert.equal(atJob.spentUpperBound.tokens, 4); assert.equal(atJob.retainedRefs.length, 0);
  assert.equal(atCheckpoint.completedJobRefs.length, 1); assert.equal(atCheckpoint.actualCompletedCycles, 0);
  assert.equal(atCheckpoint.retainedRefs.length, 0); near(result.expectedActivatedCoverage, 0.5);
});

test('zero utility, all checkpoint rejection and all activation rejection do not invent retained gain', () => {
  const base = problem([job('a', [episode('a')])]);
  for (const p of [
    { ...base, references: base.references.map(r => ({ ...r, utility: 0 })) },
    { ...base, scenarios: [scenario('reject', base.menus, { checkpointPasses: { a: false } })] },
    { ...base, scenarios: [scenario('reject-activation', base.menus, { activationAccepted: false })] },
  ]) {
    const result = planSleepCycles(p); assert.equal(result.expectedActivatedUtility, 0);
    assert.equal(result.policy.kind, 'STOP'); assert.equal(result.feasibility, 'STOP_SELECTED');
    assert.equal(result.scenarios[0]!.actualCompletedCycles, 0); assert.equal(result.chosenMaxCycles, 2);
  }
  const none = planSleepCycles({ ...base, scenarios: [scenario('already-awake', base.menus, { wakeAtMs: 0 })] });
  assert.equal(none.feasibility, 'NO_FEASIBLE_INITIAL_MENU'); assert.equal(none.scenarios[0]!.termination, 'WAKE');
});

test('repeated refs do not add coverage while every exposure pays; shared-ref rows are not capped at 32 records', () => {
  const row = episode('same'), a = { ...job('a', [row]), exposures: 3 }, b = job('b', [row]);
  const p = problem([a, b], [menu('joint', ['a', 'b'])]), result = planSleepCycles(p);
  assert.equal(result.scenarios[0]!.retainedRefs.length, 1); assert.equal(result.jobs[0]!.trainingTokenUpperBound, 6);
  assert.equal(result.worstSpentUpperBound.tokens, 11); // 6+2 row tokens, 2 job overhead, 1 preparation.
  const insufficient = planSleepCycles({ ...p, budget: { ...p.budget, tokens: 10 } });
  assert.equal(insufficient.feasibility, 'NO_FEASIBLE_INITIAL_MENU');
  assert.equal(insufficient.coverageBounds.maximumExpectedActivatedCoverage, 0);
  const refs = Array.from({ length: 8 }, (_, i) => ({ id: 'shared-' + i, revision: 1 }));
  const manyRows = Array.from({ length: 40 }, (_, i) => ({ ...episode('ignored'),
    sourceRefs: refs.filter((_, j) => (i + 1) & (1 << j)), exampleDigest: hash(['row', i]) }));
  const many = planSleepCycles(problem([job('many', manyRows)]));
  assert.equal(many.jobs[0]!.batch.episodes.length, 40); assert.ok(many.jobs[0]!.batch.sourceRefs.length < 32);
});

test('coverage and target-probability bounds optimize their own statistics, not utility', () => {
  const base = problem([job('a', [episode('a')]), job('b', [episode('b'), episode('c')])]);
  const p = { ...base, budget: { ...base.budget, durationMs: 5 }, targetCoverage: 2 / 3,
    references: base.references.map(r => ({ ...r, utility: r.ref.id === 'a' ? 100 : 1 })) };
  const result = planSleepCycles(p);
  near(result.expectedActivatedCoverage, 1 / 3); near(result.probabilityOfTargetCoverage, 0);
  near(result.coverageBounds.maximumExpectedActivatedCoverage, 2 / 3);
  assert.equal(result.coverageBounds.maximumProbabilityOfTargetCoverage, 1);
  assert.equal(result.coverageBounds.targetReachability, 'REACHABLE_WITH_POSITIVE_PROBABILITY');
  const overlapping = problem([job('a', [episode('a'), episode('b'), episode('c')]), job('b', [episode('a'), episode('b')])]);
  const different = planSleepCycles({ ...overlapping, budget: { ...overlapping.budget, durationMs: 7 }, targetCoverage: 1,
    scenarios: [scenario('all-pass', overlapping.menus, { probability: 0.5 }),
      scenario('a-fails', overlapping.menus, { probability: 0.5, checkpointPasses: { a: false, b: true } })] });
  near(different.coverageBounds.maximumExpectedActivatedCoverage, 2 / 3);
  near(different.coverageBounds.maximumProbabilityOfTargetCoverage, 0.5);
});

test('budget applies to every positive-mass path, including rejected-cycle rollback', () => {
  const base = problem([job('a', [episode('a')])]);
  const p = { ...base, budget: { ...base.budget, durationMs: 6 }, scenarios: [
    scenario('usually-pass', base.menus, { probability: 0.999 }),
    scenario('rare-reject', base.menus, { probability: 0.001, checkpointPasses: { a: false } }),
  ] };
  assert.equal(planSleepCycles(p).feasibility, 'NO_FEASIBLE_INITIAL_MENU');
  const noMass = planSleepCycles({ ...p, scenarios: [{ ...p.scenarios[0]!, probability: 1 }, { ...p.scenarios[1]!, probability: 0 }] });
  assert.equal(noMass.scenarios.length, 1); assert.equal(noMass.expectedActivatedCoverage, 1);
});

test('invalid counts, revisions and scenario declarations are rejected without invoking native work', () => {
  const p = problem([job('a', [episode('a')])]);
  assert.throws(() => planSleepCycles({ ...p, cycleLimits: [2, 2] }), /CYCLES/);
  assert.throws(() => planSleepCycles({ ...p, scenarios: [{ ...p.scenarios[0]!, probability: 0.5 }] }), /PROBABILITY/);
  assert.throws(() => planSleepCycles({ ...p, references: [{ ref: { id: 'a', revision: 2 }, utility: 1 }] }), /REFERENCE_CONFLICT/);
  assert.throws(() => planSleepCycles({ ...p, jobs: [{ ...p.jobs[0]!, exposures: 1.5 }] }), /INTEGER/);
  assert.throws(() => planSleepCycles({ ...p, jobs: [{ ...p.jobs[0]!, selectionOptions: { ...options, maxSourceRefs: 33 } }] }), /SLEEP_REPLAY_INPUT/);
  assert.throws(() => planSleepCycles({ ...p, jobs: [{ ...p.jobs[0]!, candidates: [] }] }), /EMPTY_JOB/);
  assert.throws(() => planSleepCycles({ ...p, menus: [{ ...p.menus[0]!, jobIds: ['a', 'a'] }] }), /MENU_JOBS/);
  assert.throws(() => planSleepCycles({ ...p, budget: { ...p.budget, tokens: Number.MAX_SAFE_INTEGER + 1 } }), /INTEGER/);
});

function externalJournalDirectory(): string {
  const configured = process.env.SLEEP_CYCLE_TEST_ROOT ?? tmpdir();
  assert.ok(isAbsolute(configured));
  const root = realpathSync(configured), repo = realpathSync(dirname(dirname(fileURLToPath(import.meta.url))));
  const rel = relative(repo, root);
  assert.ok(rel === '..' || rel.startsWith('..' + sep) || isAbsolute(rel), 'journal must be outside the source checkout');
  return mkdtempSync(join(root, 'native-two-jobs-')); // Retain all evidence.
}

test('real selector to planner to two original native jobs consumes all 43 rows once', async t => {
  const store = new MemoryStore(':memory:', { clock: { wall: () => 100, monotonic: () => 0 } });
  t.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic-cycle', subjectId: 'synthetic-cycle',
    personaId: 'synthetic-cycle', relationshipId: 'synthetic-cycle' }), true);
  type Row = { inputIds: number[]; targetIds: number[]; lossMask: number[] };
  const rows = new Map<string, Row>();
  for (let i = 0; i < 43; i++) store.acceptEvent(scope, { source: 'synthetic-cycle', eventKey: 'row-' + i,
    evidence: { speakerId: 'synthetic-sensor', speakerRole: 'sensor', mode: 'observation',
      selectedText: 'SYNTHETIC numeric skill row ' + i, occurredAt: 75 } });
  const ticket = store.beginRun(scope);
  const candidates = Array.from({ length: 43 }, (_, i): ReplayEpisode => {
    const event = store.selectedEventForRun(ticket, { source: 'synthetic-cycle', eventKey: 'row-' + i }); assert.ok(event);
    const row = { inputIds: [i % 5 + 1, 99], targetIds: [i % 3, 0], lossMask: [1, 0] };
    rows.set(event.ref.id, row);
    return { ...episode(event.ref.id), sourceRefs: [event.ref], exampleDigest: hash(row) };
  });
  const first = selectSleepReplay(candidates, options, model), picked = new Set(first.sourceRefs.map(r => r.id));
  const a = { ...job('a', candidates), teacherTokens: 32 },
    b = { ...job('b', candidates.filter(e => !picked.has(e.sourceRefs[0]!.id))), teacherTokens: 11 };
  const joint = { ...menu('joint', ['a', 'b']), checkpoint: { durationMs: 1, tokens: 43, steps: 0 } };
  const plan = planSleepCycles(problem([a, b], [joint]));
  assert.deepEqual(plan.jobs[0]!.batch, first); assert.equal(plan.scenarios[0]!.actualCompletedCycles, 1);
  assert.equal(plan.expectedActivatedCoverage, 1); assert.equal(plan.worstSpentUpperBound.tokens, 175);
  assert.equal(plan.policy.kind, 'CYCLE');
  assert.equal(plan.policy.menuId, joint.id);
  assert.equal(plan.policy.pass.kind, 'STOP');
  const scheduledJobs = joint.jobIds.map(id => plan.jobs.find(j => j.id === id)!);
  const directory = externalJournalDirectory();
  const journal = TrainingJournal.create({ directory, journalId: 'synthetic-cycle-journal', authority: () => ({
    scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
    runtimeId: 'synthetic-cycle-runtime', now: 100, expiresAt: 10000, read: true, write: true, export: true }) });
  t.after(() => journal.close());
  let submits = 0, attendedTokens = 0, lossTokens = 0, teacherTokens = 0;
  const consumed = new Set<string>(), observed: unknown[] = [];
  const byDigest = new Map(plan.jobs.map(j => [j.batch.datasetDigest, j]));
  const trainer: SyntheticTrainer = { executionMode: 'SYNTHETIC_FIXTURE', runnerId: 'synthetic-cycle-runner', submit(native) {
    submits++;
    const planned = byDigest.get(native.datasetDigest); assert.ok(planned);
    const batch = planned.batch; assert.equal(native.configDigest, batch.configDigest);
    assert.deepEqual(new Set(native.job.sourceRefs.map(r => r.id)), new Set(batch.sourceRefs.map(r => r.id)));
    assert.equal(trainingArtifactVersionDigest(native.inputVersion.target), teacherVersion);
    const gradient = [0, 0, 0], positions: Array<{ x: number; target: number; reference: number[] }> = [];
    let before = 0;
    for (const e of batch.episodes) {
      assert.equal(e.sourceRefs.length, 1); const key = e.sourceRefs[0]!.id, row = rows.get(key); assert.ok(row);
      assert.equal(hash(row), e.exampleDigest); assert.equal(row.inputIds.length, e.tokenCost);
      assert.ok(!consumed.has(key)); consumed.add(key); attendedTokens += row.inputIds.length;
      for (let p = 0; p < row.inputIds.length; p++) if (row.lossMask[p] === 1) {
        const x = row.inputIds[p]! / 5, target = row.targetIds[p]!, reference = TEACHER.map(w => w * x);
        teacherTokens++; lossTokens++; positions.push({ x, target, reference });
        const normalizer = reference.reduce((n, z) => n + Math.exp(z), 0), probabilities = reference.map(z => Math.exp(z) / normalizer);
        const kl = computeReplayKL({ versionDigest: teacherVersion, logits: reference }, reference, batch.options.kl);
        before += -Math.log(probabilities[target]!) + kl.loss;
        for (let k = 0; k < 3; k++) gradient[k] = gradient[k]! + (probabilities[k]! - Number(k === target) + kl.candidateGradient[k]!) * x;
      }
    }
    const weights = TEACHER.map((w, i) => w - 0.1 * gradient[i]! / positions.length);
    const after = positions.reduce((n, p) => {
      const logits = weights.map(w => w * p.x), denominator = logits.reduce((v, z) => v + Math.exp(z), 0);
      return n - Math.log(Math.exp(logits[p.target]!) / denominator) +
        computeReplayKL({ versionDigest: teacherVersion, logits: p.reference }, logits, batch.options.kl).loss;
    }, 0);
    assert.notDeepEqual(weights, TEACHER); assert.ok(after < before);
    observed.push({ job: planned.id, examples: batch.episodes.length, attendedTokens: batch.usage.tokens,
      activeLossTokens: positions.length, beforeLoss: before / positions.length, afterLoss: after / positions.length,
      weightsBefore: TEACHER, weightsAfter: weights, datasetDigest: batch.datasetDigest });
    return { started: Promise.resolve(), result: Promise.resolve({ outcome: 'COMPLETED' as const }), settled: Promise.resolve(),
      cancel() {}, async checkpoint() { throw new Error('no checkpoint export in this numeric consumption fixture'); } };
  } };
  const owner = new SyntheticTrainAdapter(store, journal, trainer);
  for (const planned of scheduledJobs) {
    const nativeJob = store.beginJob(scope, planned.batch.sourceRefs.map(r => ({ ...r })), 'training');
    const lease = store.claimLease(scope, nativeJob.id), batch = planned.batch;
    const input: PrepareTrainingInput = { executionMode: 'SYNTHETIC_FIXTURE', runId: 'cycle-run-' + planned.id,
      attemptId: 'cycle-attempt-' + planned.id, runnerId: trainer.runnerId, job: nativeJob, leaseToken: lease.token,
      datasetDigest: batch.datasetDigest, splitDigest: h(10), tokenizerDigest: batch.options.tokenizerDigest,
      configDigest: batch.configDigest, evaluationPolicyDigest: h(11), plannedSteps: '1', inputVersion: version(), outputKind: 'ADAPTER' };
    const bound = bindSleepReplayTraining(batch, input), prepared = owner.prepare(bound), handle = owner.run(prepared);
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(owner.status(handle).state, 'COMPLETED'); assert.equal(owner.status(handle).physical, 'SETTLED');
    assert.equal(owner.status(handle).realTrainingPerformed, false); assert.equal(owner.run(prepared), handle);
  }
  assert.equal(submits, 2); assert.equal(consumed.size, 43); assert.equal(attendedTokens, 86);
  assert.equal(lossTokens, 43); assert.equal(teacherTokens, 43);
  t.diagnostic(JSON.stringify({ scope: 'NEW_SLEEP_CYCLE_TWO_NATIVE_JOBS', inputDigest: hash(candidates),
    nativeInput: candidates.map(e => ({ ...e, row: rows.get(e.sourceRefs[0]!.id) })),
    chosenMaxCycles: plan.chosenMaxCycles, modeledCompletedCycles: plan.scenarios[0]!.actualCompletedCycles,
    modeledReservedTokenUpperBound: plan.worstSpentUpperBound.tokens,
    actualSubmits: submits, actualAttendedRowTokens: attendedTokens, actualActiveLossPositions: lossTokens,
    actualTeacherPositions: teacherTokens, uniqueConsumedRefs: consumed.size, observed,
    checkpoint: 'NOT_EXPORTED', activation: 'NOT_PERFORMED', multiCycleWeightContinuation: 'NOT_IMPLEMENTED' }));
});
