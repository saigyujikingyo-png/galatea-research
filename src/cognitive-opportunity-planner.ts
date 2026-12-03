/**
 * Bounded, pure opportunity planning. Inputs are projections supplied by the
 * existing owner; this function neither authenticates them nor admits work.
 * A recommendation never changes pending status or reserves/refunds calls.
 */
export type OpportunityCost = Readonly<{ calls: number; effort: number }>;
export type OpportunityCommitment = Readonly<{
  id: string;
  sinceMs: number;
  earliestAtMs: number;
  deadlineMs: number | null;
  durationMs: number;
  cost: OpportunityCost;
  utility: number;
  status: 'PENDING' | 'UNKNOWN' | 'CONSUMED';
}>;
export type OpportunityInput = Readonly<{
  nowMs: number;
  horizonEndMs: number;
  /** All times use one caller-owned clock/epoch, in integer milliseconds. */
  pending: readonly OpportunityCommitment[];
  calls: Readonly<{
    totalRemaining: number;
    hourRemaining: number;
    hourLimit: number;
    dayRemaining: number;
    dayLimit: number;
    /** Releases of calls spent BEFORE now, with known quantities, not resets.
     * Empty means no assumed future credit. Total never replenishes. */
    releases: readonly Readonly<{ atMs: number; hour: number; day: number }>[];
  }>;
  /** Engineering effort in [0,1]; this is NOT tokens or native call credit. */
  effort: Readonly<{ available: number; recoveryPerMs: number }>;
  motives: Readonly<{ affiliation: number; withdrawal: number; restBias: number }>;
  quietWindows: readonly Readonly<{ startMs: number; endMs: number }>[];
  /** A missing future release quantity may request a fresh observation here. */
  reobserveAtMs: number | null;
  /** Age weighting scale; waiting age is measured from since, not release. */
  agingMs: number;
}>;
export type OpportunityRecommendation = Readonly<{
  kind: 'REST' | 'FULFILL_COMMITMENT' | 'WAIT';
  commitmentId: string | null;
  atMs: number;
  durationMs: number;
  cost: OpportunityCost;
  boundedUtility: number;
  /** Ordinal priority within this snapshot: 1 is first, 0 is last.
   * Not a calibrated probability or an authorization. */
  priority: number;
}>;
export type UnplannedReason = 'UNKNOWN' | 'CONSUMED' | 'DEADLINE_MISSED'
  | 'CALL_TOTAL' | 'CALL_WINDOW' | 'EFFORT' | 'TIME_WINDOW'
  | 'NOT_SELECTED_BY_OBJECTIVE';
export type OpportunityPlan = Readonly<{
  selected: OpportunityRecommendation;
  /** First commitment in each best conditional plan, then the idle alternative.
   * REST/WAIT preceding a future commitment remains explicit in schedule. */
  ranked: readonly OpportunityRecommendation[];
  schedule: readonly OpportunityRecommendation[];
  nextObservationAtMs: number;
  unplanned: readonly Readonly<{ id: string; reason: UnplannedReason }>[];
  projected: Readonly<{
    completedIds: readonly string[];
    dueCompleted: number;
    missedDeadlineIds: readonly string[];
    callsSpent: number;
    effortRemaining: number;
    effortRecovered: number;
    serviceValue: number;
  }>;
  search: Readonly<{
    visited: number;
    method: 'ENUMERATE_ORDERS_EARLIEST_FEASIBLE';
    /** Exact over the earliest-feasible schedule for every ordered subset.
     * It is not unrestricted continuous-time global optimization. */
    maximumPending: 8;
  }>;
}>;

const HOUR = 3_600_000, DAY = 86_400_000;
const clamp = (x: number) => Math.max(0, Math.min(1, x));
const compareId = (a: string, b: string) => a < b ? -1 : a > b ? 1 : 0;
const integer = (x: number, minimum = 0) => Number.isSafeInteger(x) && x >= minimum;
const unit = (x: number) => Number.isFinite(x) && x >= 0 && x <= 1;
function requireInput(ok: boolean, name: string): void {
  if (!ok) throw new RangeError('OPPORTUNITY_INPUT:' + name);
}
function validate(input: OpportunityInput): void {
  requireInput(integer(input.nowMs) && integer(input.horizonEndMs)
    && input.horizonEndMs > input.nowMs, 'time');
  requireInput(integer(input.agingMs, 1), 'agingMs');
  requireInput(input.reobserveAtMs === null || (integer(input.reobserveAtMs)
    && input.reobserveAtMs > input.nowMs), 'reobserveAtMs');
  requireInput(input.pending.length <= 8, 'pendingCapacity');
  const ids = new Set<string>();
  for (const p of input.pending) {
    requireInput(typeof p.id === 'string' && p.id.length > 0 && p.id.length <= 128
      && !ids.has(p.id), 'pendingId');
    ids.add(p.id);
    requireInput(integer(p.sinceMs) && p.sinceMs <= input.nowMs
      && integer(p.earliestAtMs) && integer(p.durationMs, 1)
      && (p.deadlineMs === null || integer(p.deadlineMs)), 'pendingTime');
    requireInput(integer(p.cost.calls) && unit(p.cost.effort) && unit(p.utility), 'pendingCost');
    requireInput(['PENDING', 'UNKNOWN', 'CONSUMED'].includes(p.status), 'pendingStatus');
  }
  const c = input.calls;
  requireInput([c.totalRemaining, c.hourRemaining, c.hourLimit, c.dayRemaining, c.dayLimit]
    .every(x => integer(x)) && c.hourRemaining <= c.hourLimit
    && c.dayRemaining <= c.dayLimit, 'calls');
  requireInput(c.releases.length <= 128, 'releaseCapacity');
  let hours = 0, days = 0;
  for (const r of c.releases) {
    requireInput(integer(r.atMs) && r.atMs > input.nowMs
      && integer(r.hour) && integer(r.day), 'release');
    hours += r.hour; days += r.day;
  }
  requireInput(hours <= c.hourLimit - c.hourRemaining
    && days <= c.dayLimit - c.dayRemaining, 'releaseExceedsObservedSpend');
  requireInput(unit(input.effort.available) && Number.isFinite(input.effort.recoveryPerMs)
    && input.effort.recoveryPerMs >= 0 && input.effort.recoveryPerMs <= 1, 'effort');
  requireInput(Object.values(input.motives).every(unit)
    && unit(input.motives.affiliation) && unit(input.motives.withdrawal)
    && unit(input.motives.restBias), 'motives');
  requireInput(input.quietWindows.length <= 64, 'quietCapacity');
  for (const q of input.quietWindows)
    requireInput(integer(q.startMs) && integer(q.endMs) && q.endMs > q.startMs, 'quietWindow');
}

type Step = OpportunityRecommendation;
type Spend = { atMs: number; calls: number };
type State = {
  endMs: number; effort: number; recovered: number; callsSpent: number;
  spends: readonly Spend[]; steps: readonly Step[]; jobs: readonly OpportunityCommitment[];
  due: number; value: number; delay: number;
};
const utility = (p: OpportunityCommitment, input: OpportunityInput) =>
  clamp(p.utility + 0.1 * input.motives.affiliation
    - 0.1 * input.motives.withdrawal - 0.1 * input.motives.restBias);
const restUtility = (effort: number, input: OpportunityInput) => clamp(
  0.5 * (1 - effort) + 0.25 * input.motives.withdrawal
    + 0.25 * input.motives.restBias - 0.1 * input.motives.affiliation);
const serviceValue = (p: OpportunityCommitment, input: OpportunityInput) =>
  1 + utility(p, input) + (input.nowMs - p.sinceMs) / input.agingMs;

function better(a: State, b: State): boolean {
  if (a.due !== b.due) return a.due > b.due;
  if (a.value !== b.value) return a.value > b.value;
  if (a.delay !== b.delay) return a.delay < b.delay;
  if (a.endMs !== b.endMs) return a.endMs < b.endMs;
  for (let i = 0; i < Math.min(a.jobs.length, b.jobs.length); i++) {
    const delta = compareId(a.jobs[i]!.id, b.jobs[i]!.id);
    if (delta) return delta < 0;
  }
  return a.jobs.length < b.jobs.length;
}

/** Find the first integer time whose actual forward projection reaches target.
 * Inverting floating subtraction/division and then ceil can be one ms late (or
 * underfund a task). The predicate here is identical to the spending projection. */
function recoveryDelay(available: number, target: number, rate: number, maximum: number): number | null {
  if (available >= target) return 0;
  if (rate === 0 || Math.min(1, available + maximum * rate) < target) return null;
  let low = 0, high = maximum;
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2);
    if (Math.min(1, available + middle * rate) >= target) high = middle;
    else low = middle + 1;
  }
  return low;
}

function idleSteps(state: State, end: number, input: OpportunityInput): Step[] {
  if (end <= state.endMs) return [];
  const rate = input.effort.recoveryPerMs;
  const restDuration = rate > 0 && state.effort < 1
    ? recoveryDelay(state.effort, 1, rate, end - state.endMs) ?? end - state.endMs : 0;
  const steps: Step[] = [];
  if (restDuration > 0) steps.push({
    kind: 'REST', commitmentId: null, atMs: state.endMs, durationMs: restDuration,
    cost: { calls: 0, effort: 0 }, boundedUtility: restUtility(state.effort, input), priority: 0,
  });
  if (state.endMs + restDuration < end) steps.push({
    kind: 'WAIT', commitmentId: null, atMs: state.endMs + restDuration,
    durationMs: end - state.endMs - restDuration, cost: { calls: 0, effort: 0 },
    boundedUtility: 0, priority: 0,
  });
  return steps;
}

/** Scan only event boundaries; there is no fixed timer or wall-clock read. */
function append(input: OpportunityInput, quiet: OpportunityInput['quietWindows'],
  state: State, job: OpportunityCommitment): State | UnplannedReason {
  if (job.deadlineMs !== null && job.deadlineMs < input.nowMs) return 'DEADLINE_MISSED';
  if (job.cost.calls > input.calls.totalRemaining - state.callsSpent) return 'CALL_TOTAL';
  const limit = Math.min(input.horizonEndMs, job.deadlineMs ?? input.horizonEndMs);
  if (state.endMs > limit - job.durationMs) return 'TIME_WINDOW';
  const recovery = recoveryDelay(state.effort, job.cost.effort, input.effort.recoveryPerMs,
    limit - job.durationMs - state.endMs);
  if (recovery === null) return 'EFFORT';
  let at = Math.max(state.endMs + recovery, job.earliestAtMs);
  let blocked: UnplannedReason = 'TIME_WINDOW';
  while (at <= limit - job.durationMs) {
    const conflict = quiet.find(q => at < q.endMs && at + job.durationMs > q.startMs);
    if (conflict) { at = conflict.endMs; blocked = 'TIME_WINDOW'; continue; }
    let hour = input.calls.hourRemaining, day = input.calls.dayRemaining;
    for (const r of input.calls.releases) {
      if (r.atMs <= at) { hour += r.hour; day += r.day; }
    }
    for (const s of state.spends) {
      if (at - s.atMs < HOUR) hour -= s.calls;
      if (at - s.atMs < DAY) day -= s.calls;
    }
    if (job.cost.calls <= hour && job.cost.calls <= day) {
      const effort = Math.min(1, state.effort + (at - state.endMs) * input.effort.recoveryPerMs);
      const value = serviceValue(job, input), endMs = at + job.durationMs;
      const orderedJobs = [...state.jobs, job];
      const totalValue = [...orderedJobs].sort((a, b) => compareId(a.id, b.id))
        .reduce((sum, p) => sum + serviceValue(p, input), 0);
      const step: Step = { kind: 'FULFILL_COMMITMENT', commitmentId: job.id, atMs: at,
        durationMs: job.durationMs, cost: { ...job.cost }, boundedUtility: utility(job, input), priority: 0 };
      return { endMs, effort: Math.max(0, effort - job.cost.effort),
        recovered: state.recovered + effort - state.effort,
        callsSpent: state.callsSpent + job.cost.calls,
        spends: [...state.spends, { atMs: at, calls: job.cost.calls }],
        steps: [...state.steps, ...idleSteps(state, at, input), step],
        jobs: orderedJobs,
        due: state.due + Number(job.deadlineMs !== null && job.deadlineMs <= input.horizonEndMs),
        value: totalValue, delay: state.delay + (endMs - input.nowMs) * value };
    }
    const events = input.calls.releases.filter(r => r.atMs > at).map(r => r.atMs);
    for (const s of state.spends) {
      if (s.atMs + HOUR > at) events.push(s.atMs + HOUR);
      if (s.atMs + DAY > at) events.push(s.atMs + DAY);
    }
    if (events.length === 0) return 'CALL_WINDOW';
    at = Math.min(...events); blocked = 'CALL_WINDOW';
  }
  return blocked;
}

export function planCognitiveOpportunity(input: OpportunityInput): OpportunityPlan {
  validate(input);
  const pending = [...input.pending].sort((a, b) => compareId(a.id, b.id));
  const jobs = pending.filter(p => p.status === 'PENDING');
  const quiet = [...input.quietWindows].sort((a, b) => a.startMs - b.startMs || a.endMs - b.endMs);
  const initial: State = { endMs: input.nowMs, effort: input.effort.available, recovered: 0,
    callsSpent: 0, spends: [], steps: [], jobs: [], due: 0, value: 0, delay: 0 };
  let best = initial, visited = 0;
  const firstPlans = new Map<string, State>();
  function visit(state: State, mask: number): void {
    visited++;
    if (better(state, best)) best = state;
    const first = state.jobs[0];
    if (first) {
      const previous = firstPlans.get(first.id);
      if (!previous || better(state, previous)) firstPlans.set(first.id, state);
    }
    for (let i = 0; i < jobs.length; i++) if ((mask & (1 << i)) === 0) {
      const next = append(input, quiet, state, jobs[i]!);
      if (typeof next !== 'string') visit(next, mask | (1 << i));
    }
  }
  visit(initial, 0);
  const conditionalPlans = [...firstPlans.values()].sort((a, b) => better(a, b) ? -1 : better(b, a) ? 1 : 0);
  const ranked: Step[] = conditionalPlans.map((state, index) => ({
    ...state.steps.find(s => s.kind === 'FULFILL_COMMITMENT')!,
    priority: 1 - index / Math.max(1, conditionalPlans.length),
  }));
  const idleEnd = Math.min(input.horizonEndMs, input.reobserveAtMs ?? input.horizonEndMs);
  const idle = idleSteps(initial, idleEnd, input);
  const fallback = idle[0]!;
  const idleAlternative: Step = { ...fallback, priority: best.jobs.length ? 0 : 1 };
  ranked.push(idleAlternative);
  const rawSchedule = best.steps.length
    ? best.steps.map(s => ({ ...s, priority: s.kind === 'FULFILL_COMMITMENT'
      ? (ranked.find(r => r.commitmentId === s.commitmentId)?.priority ?? 0) : 1 }))
    : idle.map(s => ({ ...s, priority: 1 }));
  const first = rawSchedule[0]!;
  if (first.kind !== 'FULFILL_COMMITMENT') {
    ranked.pop();
    ranked.unshift({ ...first, priority: 1 });
    for (let i = 1; i < ranked.length; i++)
      ranked[i] = { ...ranked[i]!, priority: 1 - i / ranked.length };
  }
  const schedule = rawSchedule.map(s => ({ ...s, priority:
    ranked.find(r => r.kind === s.kind && r.commitmentId === s.commitmentId
      && r.atMs === s.atMs)?.priority ?? 0 }));
  const selected = schedule[0]!;
  const completedIds = best.jobs.map(p => p.id);
  const completed = new Set(completedIds);
  const unplanned = pending.filter(p => !completed.has(p.id)).map(p => ({
    id: p.id,
    reason: p.status !== 'PENDING' ? p.status
      : (() => { const candidate = append(input, quiet, initial, p);
        return typeof candidate === 'string' ? candidate : 'NOT_SELECTED_BY_OBJECTIVE'; })(),
  }));
  const projectedIdleRecovery = best.steps.length ? 0
    : Math.min(1 - initial.effort, selected.durationMs * input.effort.recoveryPerMs);
  return {
    selected, ranked, schedule,
    nextObservationAtMs: Math.min(input.horizonEndMs, input.reobserveAtMs ?? input.horizonEndMs,
      selected.kind === 'FULFILL_COMMITMENT' ? selected.atMs : selected.atMs + selected.durationMs),
    unplanned,
    projected: { completedIds, dueCompleted: best.due,
      missedDeadlineIds: jobs.filter(p => p.deadlineMs !== null
        && p.deadlineMs <= input.horizonEndMs && !completed.has(p.id)).map(p => p.id),
      callsSpent: best.callsSpent, effortRemaining: best.effort + projectedIdleRecovery,
      effortRecovered: best.recovered + projectedIdleRecovery, serviceValue: best.value },
    search: { visited, method: 'ENUMERATE_ORDERS_EARLIEST_FEASIBLE', maximumPending: 8 },
  };
}
