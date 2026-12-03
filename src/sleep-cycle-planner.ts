import type { SourceRef } from './contracts.ts';
import { frozenCopy } from './curation-types.ts';
import { selectSleepReplay } from './sleep-replay-core.ts';
import type { ReplayEpisode, ReplaySalienceModel, ReplaySelectionOptions, SleepReplayBatch } from './sleep-replay-core.ts';

export type SleepPhaseCost = Readonly<{ durationMs: number; tokens: number; steps: number }>;
export type SleepCycleJobInput = Readonly<{
  id: string; candidates: readonly ReplayEpisode[]; selectionOptions: ReplaySelectionOptions;
  salienceModel: ReplaySalienceModel; exposures: number; trainingMs: number;
  trainingSteps: number; teacherTokens: number; overhead: SleepPhaseCost;
}>;
export type SleepCycleMenu = Readonly<{
  id: string; jobIds: readonly string[]; prepare: SleepPhaseCost; switch: SleepPhaseCost;
  dream: SleepPhaseCost; checkpoint: SleepPhaseCost; rollback: SleepPhaseCost;
}>;
export type SleepCycleScenario = Readonly<{
  id: string; probability: number; wakeAtMs: number | null;
  checkpointPasses: Readonly<Record<string, boolean>>; activationAccepted: boolean;
}>;
export type SleepCyclePlanningInput = Readonly<{
  jobs: readonly SleepCycleJobInput[]; menus: readonly SleepCycleMenu[];
  cycleLimits: readonly (2 | 3 | 4)[]; budget: SleepPhaseCost;
  references: readonly Readonly<{ ref: Readonly<SourceRef>; utility: number }>[];
  targetCoverage: number; scenarios: readonly SleepCycleScenario[];
}>;
export type PlannedSleepJob = Readonly<{
  id: string; batch: SleepReplayBatch; exposures: number; trainingTokenUpperBound: number;
  teacherTokens: number; cost: SleepPhaseCost;
}>;
export type SleepCyclePolicy = Readonly<{ kind: 'STOP' }> | Readonly<{
  kind: 'CYCLE'; menuId: string; pass: SleepCyclePolicy; reject: SleepCyclePolicy;
}>;
export type SleepCycleScenarioResult = Readonly<{
  scenarioId: string; probability: number; termination: 'WAKE' | 'STOP';
  actualCompletedCycles: number; acceptedCycles: number; chosenMenuIds: readonly string[];
  selectedRefs: readonly Readonly<SourceRef>[]; completedJobRefs: readonly Readonly<SourceRef>[];
  retainedRefs: readonly Readonly<SourceRef>[]; activatedRefs: readonly Readonly<SourceRef>[];
  selectedCoverage: number; completedJobCoverage: number; retainedCoverage: number;
  activatedCoverage: number; activatedUtility: number;
  spentUpperBound: SleepPhaseCost;
}>;
export type SleepCyclePlan = Readonly<{
  kind: 'FINITE_SCENARIO_PLAN'; chosenMaxCycles: 2 | 3 | 4; policy: SleepCyclePolicy;
  jobs: readonly PlannedSleepJob[]; scenarios: readonly SleepCycleScenarioResult[];
  expectedActivatedUtility: number; expectedActivatedCoverage: number;
  probabilityOfTargetCoverage: number; worstSpentUpperBound: SleepPhaseCost;
  feasibility: 'NONEMPTY_POLICY' | 'STOP_SELECTED' | 'NO_FEASIBLE_INITIAL_MENU'; evaluatedStates: number;
  coverageBounds: Readonly<{
    scope: 'EXACT_OVER_DECLARED_MENUS_AND_POSITIVE_PROBABILITY_SCENARIOS';
    maximumExpectedActivatedCoverage: number; maximumProbabilityOfTargetCoverage: number;
    target: number; requiredUniqueRefs: number;
    targetReachability: 'REACHABLE_WITH_POSITIVE_PROBABILITY' | 'UNREACHABLE';
  }>;
}>;

const STOP: SleepCyclePolicy = Object.freeze({ kind: 'STOP' });
function fail(code: string): never { throw new Error('SLEEP_CYCLES_' + code); }
const int = (x: number, min = 0, max = Number.MAX_SAFE_INTEGER): number => {
  if (!Number.isSafeInteger(x) || x < min || x > max) fail('INTEGER'); return x;
};
const finite = (x: number, min: number, max: number): number => {
  if (!Number.isFinite(x) || x < min || x > max) fail('NUMBER'); return x;
};
const id = (x: string): string => {
  if (typeof x !== 'string' || !x.trim() || x.length > 128 || x.includes('\0')) fail('ID'); return x;
};
const cost = (x: SleepPhaseCost): SleepPhaseCost => ({ durationMs: int(x.durationMs), tokens: int(x.tokens), steps: int(x.steps) });
const plus = (a: SleepPhaseCost, b: SleepPhaseCost): SleepPhaseCost => cost({
  durationMs: a.durationMs + b.durationMs, tokens: a.tokens + b.tokens, steps: a.steps + b.steps,
});
const refKey = (r: Readonly<SourceRef>): string => JSON.stringify([id(r.id), int(r.revision, 1)]);
const size = (bits: bigint): number => { let n = 0; for (; bits; bits &= bits - 1n) n++; return n; };
type State = SleepPhaseCost & {
  usedJobs: number; selected: bigint; completed: bigint; retained: bigint;
  completedCycles: number; acceptedCycles: number;
};
type Menu = { id: string; jobMask: number; refs: bigint;
  stages: Array<{ cost: SleepPhaseCost; completedRefs: bigint }>; rollback: SleepPhaseCost };
type Transition = { state: State; wake: boolean; passed: boolean };
type Objective = 'UTILITY' | 'COVERAGE' | 'TARGET';
type Choice = { policy: SleepCyclePolicy; score: number; tokens: number; milliseconds: number };

/** Pure finite scenario optimization, not an execution/admission API.
 * Costs/utility/outcomes are caller-declared assumptions. Tokens and steps are
 * conservatively reserved on phase entry; they are NOT measured consumption.
 * Future wake/checkpoint/activation labels never enter a decision's information
 * set. Only survival and the just-observed checkpoint outcome split a branch.
 * No factual content, evaluation labels, services or training callbacks belong here.
 */
export function planSleepCycles(input: SleepCyclePlanningInput): SleepCyclePlan {
  const budget = cost(input.budget);
  if (!Array.isArray(input.references) || !input.references.length || input.references.length > 1024 ||
      !Array.isArray(input.jobs) || !input.jobs.length || input.jobs.length > 8 ||
      !Array.isArray(input.menus) || !input.menus.length || input.menus.length > 8 ||
      !Array.isArray(input.scenarios) || !input.scenarios.length || input.scenarios.length > 16 ||
      !Array.isArray(input.cycleLimits) || !input.cycleLimits.length || input.cycleLimits.length > 3) fail('LIMIT');
  const target = finite(input.targetCoverage, 0, 1);
  const limits = [...input.cycleLimits].sort();
  if (new Set(limits).size !== limits.length || limits.some(n => ![2, 3, 4].includes(n))) fail('CYCLES');
  const references = input.references.map(x => ({ ref: { id: id(x.ref.id), revision: int(x.ref.revision, 1) },
    utility: finite(x.utility, 0, 1_000_000) })).sort((a, b) => a.ref.id < b.ref.id ? -1 : a.ref.id > b.ref.id ? 1 : 0);
  const byId = new Map<string, number>();
  references.forEach((r, i) => { if (byId.has(r.ref.id)) fail('REFERENCE_CONFLICT'); byId.set(r.ref.id, i); });
  const mask = (refs: readonly Readonly<SourceRef>[]): bigint => refs.reduce((bits, r) => {
    const i = byId.get(r.id);
    if (i === undefined || refKey(references[i]!.ref) !== refKey(r)) fail('REFERENCE_CONFLICT');
    return bits | (1n << BigInt(i));
  }, 0n);
  const refsFor = (bits: bigint): SourceRef[] => references.filter((_, i) => (bits & (1n << BigInt(i))) !== 0n).map(x => x.ref);
  const utility = (bits: bigint): number => references.reduce((n, r, i) => n + ((bits & (1n << BigInt(i))) ? r.utility : 0), 0);
  let required = 0;
  // Define the gate by the actual ratio, avoiding ceil(target * n) roundoff.
  while (required / references.length < target) required++;
  const jobs = input.jobs.map(raw => {
    const batch = selectSleepReplay(raw.candidates, raw.selectionOptions, raw.salienceModel);
    if (!batch.episodes.length) fail('EMPTY_JOB');
    mask(batch.sourceRefs); // Exact revisions, not IDs or episode counts alone.
    const exposures = int(raw.exposures, 1, 1024), trainingTokenUpperBound = int(batch.usage.tokens * exposures);
    const teacherTokens = int(raw.teacherTokens);
    return { id: id(raw.id), batch, exposures, trainingTokenUpperBound, teacherTokens,
      cost: plus(cost(raw.overhead), { durationMs: int(raw.trainingMs, 1),
        tokens: int(trainingTokenUpperBound + teacherTokens), steps: int(raw.trainingSteps, 1) }) };
  }).sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  const jobIndex = new Map<string, number>();
  jobs.forEach((j, i) => { if (jobIndex.has(j.id)) fail('DUPLICATE_JOB'); jobIndex.set(j.id, i); });
  const menuIds = new Set<string>();
  const menus: Menu[] = input.menus.map(raw => {
    id(raw.id); if (menuIds.has(raw.id)) fail('DUPLICATE_MENU'); menuIds.add(raw.id);
    if (!Array.isArray(raw.jobIds) || !raw.jobIds.length || raw.jobIds.length > 4 || new Set(raw.jobIds).size !== raw.jobIds.length) fail('MENU_JOBS');
    let jobMask = 0, refs = 0n;
    const stages = [raw.switch, raw.prepare].map(c => ({ cost: cost(c), completedRefs: 0n }));
    for (const key of raw.jobIds) {
      const i = jobIndex.get(key); if (i === undefined) fail('MENU_JOBS');
      const j = jobs[i]!, bits = mask(j.batch.sourceRefs); jobMask |= 1 << i; refs |= bits;
      stages.push({ cost: j.cost, completedRefs: bits });
    }
    stages.push(...[raw.dream, raw.checkpoint].map(c => ({ cost: cost(c), completedRefs: 0n })));
    return { id: raw.id, jobMask, refs, stages, rollback: cost(raw.rollback) };
  }).sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  const scenarios = input.scenarios.map(raw => {
    if (typeof raw.activationAccepted !== 'boolean') fail('SCENARIO');
    const passes: Record<string, boolean> = Object.create(null);
    if (Object.keys(raw.checkpointPasses).length !== menus.length) fail('SCENARIO');
    for (const m of menus) {
      if (typeof raw.checkpointPasses[m.id] !== 'boolean') fail('SCENARIO'); passes[m.id] = raw.checkpointPasses[m.id]!;
    }
    return { id: id(raw.id), probability: finite(raw.probability, 0, 1),
      wakeAtMs: raw.wakeAtMs === null ? null : int(raw.wakeAtMs), checkpointPasses: passes,
      activationAccepted: raw.activationAccepted };
  }).sort((a, b) => a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  if (new Set(scenarios.map(s => s.id)).size !== scenarios.length) fail('DUPLICATE_SCENARIO');
  const mass = scenarios.reduce((n, s) => n + s.probability, 0);
  if (Math.abs(mass - 1) > 1e-12) fail('PROBABILITY');
  for (const s of scenarios) s.probability /= mass;
  const within = (s: SleepPhaseCost): boolean => s.durationMs <= budget.durationMs && s.tokens <= budget.tokens && s.steps <= budget.steps;
  const initial = (): State => ({ durationMs: 0, tokens: 0, steps: 0, usedJobs: 0,
    selected: 0n, completed: 0n, retained: 0n, completedCycles: 0, acceptedCycles: 0 });
  const transition = (start: State, menu: Menu, scenario: SleepCycleScenario): Transition | null => {
    let state = { ...start, usedJobs: start.usedJobs | menu.jobMask, selected: start.selected | menu.refs };
    let wake = false;
    const phase = (c: SleepPhaseCost, completedRefs = 0n): boolean => {
      const end = int(state.durationMs + c.durationMs);
      // Equality is deliberately wake-first, including checkpoint completion.
      wake = scenario.wakeAtMs !== null && scenario.wakeAtMs <= end;
      state = { ...state, tokens: int(state.tokens + c.tokens), steps: int(state.steps + c.steps),
        durationMs: wake ? scenario.wakeAtMs! : end };
      if (!within(state)) return false;
      if (!wake) state.completed |= completedRefs;
      return true;
    };
    for (const stage of menu.stages) {
      if (!phase(stage.cost, stage.completedRefs)) return null;
      if (wake) return { state, wake: true, passed: false };
    }
    state.completedCycles++;
    const passed = scenario.checkpointPasses[menu.id]!;
    if (passed) { state.retained |= menu.refs; state.acceptedCycles++; }
    else if (!phase(menu.rollback)) return null;
    return { state, wake, passed };
  };
  const terminal = (state: State, indices: readonly number[], objective: Objective): Choice => {
    let score = 0, tokens = 0, milliseconds = 0;
    for (const i of indices) {
      const s = scenarios[i]!, bits = s.activationAccepted ? state.retained : 0n;
      score += s.probability * (objective === 'UTILITY' ? utility(bits) : objective === 'COVERAGE' ? size(bits) : Number(size(bits) >= required));
      tokens += s.probability * state.tokens; milliseconds += s.probability * state.durationMs;
    }
    return { policy: STOP, score, tokens, milliseconds };
  };
  const better = (a: Choice, b: Choice): boolean => a.score > b.score ||
    (a.score === b.score && (a.tokens < b.tokens || (a.tokens === b.tokens && a.milliseconds < b.milliseconds)));
  let evaluatedStates = 0;
  const active = scenarios.flatMap((s, i) => s.probability > 0 && s.wakeAtMs !== 0 ? [i] : []);
  const immediate = scenarios.flatMap((s, i) => s.probability > 0 && s.wakeAtMs === 0 ? [i] : []);
  const optimize = (limit: 2 | 3 | 4, objective: Objective): Choice => {
    const cache = new Map<string, Choice>();
    const solve = (state: State, indices: number[], remaining: number): Choice => {
      const key = [remaining, state.durationMs, state.tokens, state.steps, state.usedJobs, state.retained.toString(16), indices.join(',')].join('|');
      const prior = cache.get(key); if (prior) return prior;
      if (++evaluatedStates > 200_000) fail('SEARCH_LIMIT'); // Never certify a partial search.
      let best = terminal(state, indices, objective);
      if (remaining > 0) for (const menu of menus) {
        if (state.usedJobs & menu.jobMask) continue;
        const outcomes = indices.map(i => ({ i, result: transition(state, menu, scenarios[i]!) }));
        if (outcomes.some(o => o.result === null)) continue; // All possible paths must fit.
        const candidate: Choice = { policy: STOP, score: 0, tokens: 0, milliseconds: 0 };
        const groups = new Map<boolean, { state: State; indices: number[] }>();
        for (const { i, result } of outcomes) {
          const r = result!;
          if (r.wake) {
            const end = terminal(r.state, [i], objective);
            candidate.score += end.score; candidate.tokens += end.tokens; candidate.milliseconds += end.milliseconds;
          } else {
            let group = groups.get(r.passed);
            if (!group) { group = { state: r.state, indices: [] }; groups.set(r.passed, group); }
            group.indices.push(i);
          }
        }
        let pass: SleepCyclePolicy = STOP, reject: SleepCyclePolicy = STOP;
        for (const [accepted, group] of groups) {
          const child = solve(group.state, group.indices, remaining - 1);
          candidate.score += child.score; candidate.tokens += child.tokens; candidate.milliseconds += child.milliseconds;
          if (accepted) pass = child.policy; else reject = child.policy;
        }
        candidate.policy = { kind: 'CYCLE', menuId: menu.id, pass, reject };
        if (better(candidate, best)) best = candidate;
      }
      cache.set(key, best); return best;
    };
    const result = solve(initial(), active, limit), early = terminal(initial(), immediate, objective);
    return { ...result, score: result.score + early.score };
  };
  let chosenMaxCycles = limits[0]!, chosen: Choice | undefined, maximumExpectedCount = 0, maximumProbability = 0;
  for (const limit of limits) {
    const candidate = optimize(limit, 'UTILITY');
    if (!chosen || better(candidate, chosen)) { chosen = candidate; chosenMaxCycles = limit; }
    maximumExpectedCount = Math.max(maximumExpectedCount, optimize(limit, 'COVERAGE').score);
    maximumProbability = Math.max(maximumProbability, optimize(limit, 'TARGET').score);
  }
  const results: SleepCycleScenarioResult[] = scenarios.filter(s => s.probability > 0).map(scenario => {
    let state = initial(), node = chosen!.policy;
    const chosenMenuIds: string[] = [];
    let wake = scenario.wakeAtMs === 0;
    while (!wake && node.kind === 'CYCLE') {
      const menuId = node.menuId, menu = menus.find(m => m.id === menuId)!;
      chosenMenuIds.push(menu.id);
      const next = transition(state, menu, scenario); if (!next) fail('INTERNAL_POLICY');
      state = next.state; wake = next.wake; node = next.passed ? node.pass : node.reject;
    }
    const activated = scenario.activationAccepted ? state.retained : 0n;
    return { scenarioId: scenario.id, probability: scenario.probability, termination: wake ? 'WAKE' : 'STOP',
      actualCompletedCycles: state.completedCycles, acceptedCycles: state.acceptedCycles, chosenMenuIds,
      selectedRefs: refsFor(state.selected), completedJobRefs: refsFor(state.completed), retainedRefs: refsFor(state.retained), activatedRefs: refsFor(activated),
      selectedCoverage: size(state.selected) / references.length, completedJobCoverage: size(state.completed) / references.length,
      retainedCoverage: size(state.retained) / references.length, activatedCoverage: size(activated) / references.length,
      activatedUtility: utility(activated), spentUpperBound: cost(state) };
  });
  const hasFeasibleInitialMenu = active.length > 0 && menus.some(m => active.every(i => transition(initial(), m, scenarios[i]!) !== null));
  return frozenCopy({ kind: 'FINITE_SCENARIO_PLAN', chosenMaxCycles, policy: chosen!.policy, jobs, scenarios: results,
    expectedActivatedUtility: results.reduce((n, r) => n + r.probability * r.activatedUtility, 0),
    expectedActivatedCoverage: results.reduce((n, r) => n + r.probability * r.activatedCoverage, 0),
    probabilityOfTargetCoverage: results.reduce((n, r) => n + r.probability * Number(r.activatedRefs.length >= required), 0),
    worstSpentUpperBound: { durationMs: Math.max(...results.map(r => r.spentUpperBound.durationMs)),
      tokens: Math.max(...results.map(r => r.spentUpperBound.tokens)), steps: Math.max(...results.map(r => r.spentUpperBound.steps)) },
    feasibility: chosen!.policy.kind !== 'STOP' ? 'NONEMPTY_POLICY' : hasFeasibleInitialMenu ? 'STOP_SELECTED' : 'NO_FEASIBLE_INITIAL_MENU', evaluatedStates,
    coverageBounds: { scope: 'EXACT_OVER_DECLARED_MENUS_AND_POSITIVE_PROBABILITY_SCENARIOS',
      maximumExpectedActivatedCoverage: maximumExpectedCount / references.length,
      maximumProbabilityOfTargetCoverage: maximumProbability, target, requiredUniqueRefs: required,
      targetReachability: maximumProbability > 0 ? 'REACHABLE_WITH_POSITIVE_PROBABILITY' : 'UNREACHABLE' } });
}
