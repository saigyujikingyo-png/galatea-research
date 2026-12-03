import assert from 'node:assert/strict';
import { test } from 'node:test';
import { planCognitiveOpportunity } from '../src/cognitive-opportunity-planner.ts';
import type { OpportunityInput, OpportunityCommitment } from '../src/cognitive-opportunity-planner.ts';

const HOUR = 3_600_000, DAY = 24 * HOUR;
function job(id: string, patch: Partial<OpportunityCommitment> = {}): OpportunityCommitment {
  return { id, sinceMs: 0, earliestAtMs: 0, deadlineMs: null, durationMs: 10,
    cost: { calls: 1, effort: 0 }, utility: 0.5, status: 'PENDING', ...patch };
}
function input(patch: Partial<OpportunityInput> = {}): OpportunityInput {
  return { nowMs: 0, horizonEndMs: 100, pending: [],
    calls: { totalRemaining: 8, hourRemaining: 8, hourLimit: 8,
      dayRemaining: 8, dayLimit: 8, releases: [] },
    effort: { available: 1, recoveryPerMs: 0 },
    motives: { affiliation: 0, withdrawal: 0, restBias: 0 },
    quietWindows: [], reobserveAtMs: null, agingMs: HOUR, ...patch };
}
function freeze<T>(value: T): T {
  if (typeof value === 'object' && value !== null) {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
  return value;
}

test('lookahead preserves both deadlines where high-utility-first misses one', () => {
  const plan = planCognitiveOpportunity(input({ horizonEndMs: 4, pending: [
    job('high-utility', { durationMs: 2, deadlineMs: 4, utility: 1 }),
    job('urgent', { durationMs: 2, deadlineMs: 2, utility: 0 }),
  ] }));
  assert.equal(plan.selected.commitmentId, 'urgent');
  assert.deepEqual(plan.projected.completedIds, ['urgent', 'high-utility']);
  assert.equal(plan.projected.dueCompleted, 2);
  assert.deepEqual(plan.projected.missedDeadlineIds, []);
  assert.equal(plan.projected.callsSpent, 2);
});

test('quiet checks the whole interval; exact quiet and deadline endpoints are feasible', () => {
  const base = input({ quietWindows: [{ startMs: 10, endMs: 30 }],
    pending: [job('crossing', { durationMs: 20, deadlineMs: 40 })] });
  const blocked = planCognitiveOpportunity(base);
  assert.deepEqual(blocked.projected.completedIds, []);
  assert.deepEqual(blocked.projected.missedDeadlineIds, ['crossing']);
  const exact = planCognitiveOpportunity({ ...base,
    pending: [job('exact', { durationMs: 20, deadlineMs: 50 })] });
  assert.deepEqual(exact.schedule.map(s => [s.kind, s.atMs, s.durationMs]),
    [['WAIT', 0, 30], ['FULFILL_COMMITMENT', 30, 20]]);
  const before = planCognitiveOpportunity({ ...base,
    pending: [job('before', { durationMs: 10, deadlineMs: 10 })] });
  assert.equal(before.selected.atMs, 0);
  assert.equal(before.projected.dueCompleted, 1);
});

test('future known window releases do not replenish the total call allowance', () => {
  const base = input({ pending: [job('one', { durationMs: 1, deadlineMs: 50 })],
    calls: { totalRemaining: 1, hourRemaining: 0, hourLimit: 1,
      dayRemaining: 0, dayLimit: 1,
      releases: [{ atMs: 20, hour: 1, day: 0 }, { atMs: 40, hour: 0, day: 1 }] } });
  const released = planCognitiveOpportunity(base);
  assert.equal(released.selected.kind, 'WAIT');
  assert.equal(released.ranked.find(r => r.commitmentId === 'one')!.atMs, 40);
  assert.equal(released.projected.callsSpent, 1);
  const empty = planCognitiveOpportunity({ ...base, calls: { ...base.calls, totalRemaining: 0 } });
  assert.equal(empty.projected.callsSpent, 0);
  assert.deepEqual(empty.unplanned, [{ id: 'one', reason: 'CALL_TOTAL' }]);
});

test('planned calls themselves remain in rolling windows until actual expiry', () => {
  const plan = planCognitiveOpportunity(input({ horizonEndMs: 2 * HOUR + 100,
    pending: ['a', 'b', 'c'].map(id => job(id, { durationMs: 1 })),
    calls: { totalRemaining: 3, hourRemaining: 1, hourLimit: 1,
      dayRemaining: 3, dayLimit: 3, releases: [] } }));
  const work = plan.schedule.filter(s => s.kind === 'FULFILL_COMMITMENT');
  assert.deepEqual(work.map(s => s.atMs), [0, HOUR, 2 * HOUR]);
  const dayLimited = planCognitiveOpportunity(input({ horizonEndMs: 2 * HOUR + 100,
    pending: ['a', 'b', 'c'].map(id => job(id, { durationMs: 1 })),
    calls: { totalRemaining: 3, hourRemaining: 1, hourLimit: 1,
      dayRemaining: 2, dayLimit: 2, releases: [] } }));
  assert.equal(dayLimited.projected.callsSpent, 2);
});

test('REST recovers effort at an explicit event and never refunds model calls', () => {
  const plan = planCognitiveOpportunity(input({
    effort: { available: 0.2, recoveryPerMs: 0.01 },
    pending: [job('work', { cost: { calls: 1, effort: 0.5 } })] }));
  assert.equal(plan.selected.kind, 'REST');
  assert.equal(plan.selected.durationMs, 30);
  assert.deepEqual(plan.selected.cost, { calls: 0, effort: 0 });
  assert.equal(plan.schedule[1]!.atMs, 30);
  assert.equal(plan.projected.callsSpent, 1);
  assert(Math.abs(plan.projected.effortRemaining) < 1e-12);
  assert(Math.abs(plan.projected.effortRecovered - 0.3) < 1e-12);
});

test('waiting age can outweigh a fresh high-utility undated commitment', () => {
  const plan = planCognitiveOpportunity(input({ nowMs: HOUR, horizonEndMs: HOUR + 100, agingMs: HOUR / 4,
    calls: { totalRemaining: 1, hourRemaining: 1, hourLimit: 1, dayRemaining: 1, dayLimit: 1, releases: [] },
    pending: [job('old', { utility: 0 }), job('new', { sinceMs: HOUR, utility: 1 })] }));
  assert.equal(plan.selected.commitmentId, 'old');
  assert.deepEqual(plan.projected.missedDeadlineIds, []);
  assert.deepEqual(plan.unplanned, [{ id: 'new', reason: 'NOT_SELECTED_BY_OBJECTIVE' }]);
});

test('UNKNOWN and CONSUMED are excluded regardless of utility or deadline', () => {
  const plan = planCognitiveOpportunity(input({ pending: [
    job('unknown', { status: 'UNKNOWN', utility: 1, deadlineMs: 10 }),
    job('consumed', { status: 'CONSUMED', utility: 1 }),
    job('pending', { utility: 0 }),
  ] }));
  assert.deepEqual(plan.projected.completedIds, ['pending']);
  assert.deepEqual(plan.projected.missedDeadlineIds, []);
  assert.deepEqual(plan.unplanned, [{ id: 'consumed', reason: 'CONSUMED' }, { id: 'unknown', reason: 'UNKNOWN' }]);
});

test('input order has no effect and frozen inputs remain untouched', () => {
  const base = input({ pending: [job('b'), job('a')],
    quietWindows: [{ startMs: 60, endMs: 80 }, { startMs: 20, endMs: 30 }] });
  const expected = structuredClone(base), plan = planCognitiveOpportunity(freeze(base));
  const reversed = planCognitiveOpportunity({ ...base,
    pending: [...base.pending].reverse(), quietWindows: [...base.quietWindows].reverse() });
  assert.deepEqual(plan, reversed);
  assert.deepEqual(base, expected);
});

test('unavailable future call quantities request observation without manufacturing credits', () => {
  const plan = planCognitiveOpportunity(input({ reobserveAtMs: 30,
    calls: { totalRemaining: 2, hourRemaining: 0, hourLimit: 2,
      dayRemaining: 2, dayLimit: 2, releases: [] },
    pending: [job('unknown-release')] }));
  assert.equal(plan.selected.kind, 'WAIT');
  assert.equal(plan.selected.durationMs, 30);
  assert.equal(plan.nextObservationAtMs, 30);
  assert.equal(plan.projected.callsSpent, 0);
  assert.equal(plan.unplanned[0]!.reason, 'CALL_WINDOW');
});

test('null deadline remains undated and an expired deadline is explicit', () => {
  const plan = planCognitiveOpportunity(input({ nowMs: 50, pending: [
    job('undated', { earliestAtMs: 101 }),
    job('missed', { deadlineMs: 49 }),
  ] }));
  assert.deepEqual(plan.projected.missedDeadlineIds, ['missed']);
  assert.deepEqual(plan.unplanned, [{ id: 'missed', reason: 'DEADLINE_MISSED' },
    { id: 'undated', reason: 'TIME_WINDOW' }]);
});

test('the eight-item search enumerates a bounded set without pruning the optimum', () => {
  const plan = planCognitiveOpportunity(input({
    pending: Array.from({ length: 8 }, (_, i) => job(String(i), { durationMs: 1 })),
  }));
  assert.equal(plan.search.visited, 109_601);
  assert.equal(plan.projected.completedIds.length, 8);
});

test('invalid status, excess window releases, duplicate ids and zero duration are rejected', () => {
  assert.throws(() => planCognitiveOpportunity(input({ pending: [job('a'), job('a')] })), /pendingId/);
  assert.throws(() => planCognitiveOpportunity(input({ pending: [job('a', { durationMs: 0 })] })), /pendingTime/);
  assert.throws(() => planCognitiveOpportunity(input({ pending: [job('a',
    { status: undefined as unknown as 'PENDING' })] })), /pendingStatus/);
  const base = input();
  assert.throws(() => planCognitiveOpportunity({ ...base, calls: {
    ...base.calls, releases: [{ atMs: 1, hour: 1, day: 0 }] } }), /releaseExceedsObservedSpend/);
});



test('fractional recovery reaches the exact deadline without spending below the target', () => {
  const base = input({ horizonEndMs: 4, effort: { available: 0.1, recoveryPerMs: 0.1 },
    pending: [job('fractional', { durationMs: 1, deadlineMs: 4, cost: { calls: 1, effort: 0.4 } })] });
  const plan = planCognitiveOpportunity(base);
  assert.equal(0.1 + 3 * 0.1, 0.4);
  assert.deepEqual(plan.projected.completedIds, ['fractional']);
  assert.equal(plan.schedule.find(s => s.commitmentId === 'fractional')!.atMs, 3);
  assert.equal(plan.projected.effortRemaining, 0);
  // The inverse can also round in the opposite direction. Follow the actual
  // forward resource value, without an epsilon that spends unavailable effort.
  const underfunded = planCognitiveOpportunity({ ...base,
    effort: { available: 0.1, recoveryPerMs: 0.3 },
    pending: [job('below-one', { durationMs: 1, deadlineMs: 4, cost: { calls: 1, effort: 1 } })] });
  assert(0.1 + 3 * 0.3 < 1);
  assert.deepEqual(underfunded.projected.completedIds, []);
});

test('recovery event agrees with an independent integer-time scan across fractional inputs', () => {
  for (const available of [0.1, 0.2, 0.3, 0.7, 0.9])
    for (const recoveryPerMs of [0.01, 0.1, 0.3])
      for (const target of [0.4, 0.7, 1]) {
        const expected = Array.from({ length: 11 }, (_, t) => t)
          .find(t => Math.min(1, available + t * recoveryPerMs) >= target);
        const plan = planCognitiveOpportunity(input({ horizonEndMs: 11,
          effort: { available, recoveryPerMs },
          pending: [job('scan', { durationMs: 1, deadlineMs: 11,
            cost: { calls: 1, effort: target } })] }));
        const scheduled = plan.schedule.find(s => s.commitmentId === 'scan');
        assert.equal(scheduled?.atMs, expected, JSON.stringify({ available, recoveryPerMs, target }));
      }
});

// Frozen public DEVELOPER benchmark v1. These are not formal dev/sealed data.
// Independent discrete simulator/oracle; neither imports planner internals nor
// uses its utility/priority as a gold label.
const SLOT = HOUR / 2;
type SyntheticJob = { id: string; release: number; deadline: number | null;
  calls: number; effort: number; utility: number };
type SyntheticDay = { name: string; jobs: SyntheticJob[]; quiet: [number, number][];
  total: number; hourly: number; daily: number; initialEffort: number };
type SimState = { slot: number; effort: number; completed: Set<string>;
  spends: { slot: number; calls: number }[] };
type Action = string;
type Policy = 'planner' | 'random' | 'fixed';
type PairStats = { wins: number; pairs: number; positive: number; negative: number; informative: number };
function random(seed: number): () => number {
  let value = seed >>> 0;
  return () => { value ^= value << 13; value ^= value >>> 17; value ^= value << 5;
    return (value >>> 0) / 0x1_0000_0000; };
}
function syntheticDays(): SyntheticDay[] {
  return Array.from({ length: 8 }, (_, d) => {
    const jobs: SyntheticJob[] = [];
    for (let burst = 0; burst < 8; burst++) {
      const release = 2 + 6 * burst;
      jobs.push({ id: 'd' + d + '-urgent-' + burst, release, deadline: release + 1,
        calls: 1, effort: 1, utility: ((d + 2 * burst) % 7) / 6 });
      jobs.push({ id: 'd' + d + '-flex-' + burst, release,
        deadline: burst === 0 || burst === 7 ? null : release + 3,
        calls: (d + burst) % 3 === 0 ? 2 : 1, effort: 2,
        utility: ((3 * d + burst) % 7) / 6 });
    }
    return { name: 'synthetic-day-' + d, jobs,
      quiet: [[10 + d % 3, 12 + d % 3], [30 + d % 2, 32 + d % 2]],
      total: 14 + 2 * (d % 3), hourly: 2 + d % 2, daily: 20, initialEffort: 1 + d % 3 };
  });
}
function active(day: SyntheticDay, state: SimState): SyntheticJob[] {
  return day.jobs.filter(j => j.release <= state.slot && !state.completed.has(j.id)
    && (j.deadline === null || j.deadline >= state.slot + 1));
}
function usage(state: SimState) {
  return { total: state.spends.reduce((sum, x) => sum + x.calls, 0),
    hour: state.spends.filter(x => x.slot > state.slot - 2).reduce((sum, x) => sum + x.calls, 0) };
}
function quietAt(day: SyntheticDay, slot: number) {
  return day.quiet.some(([start, end]) => slot < end && slot + 1 > start);
}
function feasible(day: SyntheticDay, state: SimState): Action[] {
  const spent = usage(state);
  return [
    ...active(day, state).filter(j => !quietAt(day, state.slot) && j.effort <= state.effort
      && spent.total + j.calls <= day.total && spent.total + j.calls <= day.daily
      && spent.hour + j.calls <= day.hourly).map(j => j.id),
    ...(state.effort < 4 ? ['REST'] : []), 'WAIT',
  ];
}
function plannerInput(day: SyntheticDay, state: SimState): OpportunityInput {
  const spent = usage(state), pending = active(day, state);
  assert(pending.length <= 8);
  return input({ nowMs: state.slot * SLOT, horizonEndMs: DAY,
    pending: pending.map(j => job(j.id, { sinceMs: j.release * SLOT,
      earliestAtMs: j.release * SLOT, deadlineMs: j.deadline === null ? null : j.deadline * SLOT,
      durationMs: SLOT, cost: { calls: j.calls, effort: j.effort / 4 }, utility: j.utility })),
    calls: { totalRemaining: day.total - spent.total, hourRemaining: day.hourly - spent.hour,
      hourLimit: day.hourly, dayRemaining: day.daily - spent.total, dayLimit: day.daily,
      releases: state.spends.flatMap(s => [
        ...(s.slot + 2 > state.slot ? [{ atMs: (s.slot + 2) * SLOT, hour: s.calls, day: 0 }] : []),
        { atMs: (s.slot + 48) * SLOT, hour: 0, day: s.calls },
      ]) },
    effort: { available: state.effort / 4, recoveryPerMs: 1 / (4 * SLOT) },
    motives: { affiliation: 0.25, withdrawal: 0.5, restBias: 0.5 },
    quietWindows: day.quiet.map(([start, end]) => ({ startMs: start * SLOT, endMs: end * SLOT })),
    reobserveAtMs: (state.slot + 1) * SLOT, agingMs: 2 * HOUR });
}
function fixedAction(day: SyntheticDay, state: SimState, every = 2): Action {
  const allowed = new Set(feasible(day, state));
  if (state.slot % every === 0) {
    const chosen = active(day, state).filter(j => allowed.has(j.id)).sort((a, b) =>
      (a.deadline ?? 49) - (b.deadline ?? 49) || a.release - b.release
      || (a.id < b.id ? -1 : 1))[0];
    if (chosen) return chosen.id;
  }
  return state.effort < 4 ? 'REST' : 'WAIT';
}
function choose(policy: Policy, day: SyntheticDay, state: SimState, rng: () => number): Action {
  if (policy === 'random') {
    const choices = feasible(day, state);
    return choices[Math.floor(rng() * choices.length)]!;
  }
  if (policy === 'fixed') return fixedAction(day, state);
  const plan = planCognitiveOpportunity(plannerInput(day, state));
  assert.equal(plan.selected.atMs, state.slot * SLOT);
  return plan.selected.commitmentId ?? plan.selected.kind;
}
function advance(day: SyntheticDay, state: SimState, action: Action): void {
  assert(feasible(day, state).includes(action), 'infeasible proposed action: ' + action);
  const selected = active(day, state).find(j => j.id === action);
  if (selected) {
    state.completed.add(selected.id); state.effort -= selected.effort;
    state.spends.push({ slot: state.slot, calls: selected.calls });
  } else if (action === 'REST') state.effort = Math.min(4, state.effort + 1);
  state.slot++;
}

/** Discrete dynamic program, independent of the event-search implementation.
 * Q(a) is the maximum number of currently known dated jobs completed on time
 * after one forced immediate action. No future arrivals or utility gold labels. */
function oracleValues(day: SyntheticDay, state: SimState): Map<Action, number> {
  const known = active(day, state);
  const horizon = Math.max(state.slot + 1, ...known.map(j => j.deadline ?? state.slot + 1));
  const spent = usage(state), memo = new Map<string, number>();
  const allowed = (slot: number, mask: number, energy: number, total: number, daily: number,
    previous: number) => known.flatMap((j, i) => ((mask & (1 << i)) === 0
      && j.release <= slot && (j.deadline === null || slot + 1 <= j.deadline)
      && !quietAt(day, slot) && j.effort <= energy && j.calls <= total
      && j.calls <= daily && previous + j.calls <= day.hourly) ? [i] : []);
  function solve(slot: number, mask: number, energy: number, total: number,
    daily: number, previous: number): number {
    if (slot >= horizon || slot >= 48) return 0;
    const key = [slot, mask, energy, total, daily, previous].join(',');
    const cached = memo.get(key); if (cached !== undefined) return cached;
    // REST dominates WAIT for deadline-count value, though both remain actions.
    let best = solve(slot + 1, mask, Math.min(4, energy + 1), total, daily, 0);
    for (const i of allowed(slot, mask, energy, total, daily, previous)) {
      const j = known[i]!;
      const value = Number(j.deadline !== null) + solve(slot + 1, mask | (1 << i),
        energy - j.effort, total - j.calls, daily - j.calls, j.calls);
      best = Math.max(best, value);
    }
    memo.set(key, best); return best;
  }
  const result = new Map<Action, number>();
  for (const action of feasible(day, state)) {
    const i = known.findIndex(j => j.id === action), j = known[i];
    const reward = j && j.deadline !== null ? 1 : 0;
    result.set(action, reward + solve(state.slot + 1, i < 0 ? 0 : 1 << i,
      j ? state.effort - j.effort : action === 'REST' ? Math.min(4, state.effort + 1) : state.effort,
      day.total - spent.total - (j?.calls ?? 0),
      day.daily - spent.total - (j?.calls ?? 0), j?.calls ?? 0));
  }
  return result;
}
function newPairStats(): PairStats {
  return { wins: 0, pairs: 0, positive: 0, negative: 0, informative: 0 };
}
function addAuc(stats: PairStats, gold: Map<Action, number>, scores: Map<Action, number>) {
  const best = Math.max(...gold.values());
  const positives = [...gold].filter(([, q]) => q === best).map(([a]) => a);
  const negatives = [...gold].filter(([, q]) => q < best).map(([a]) => a);
  stats.positive += positives.length; stats.negative += negatives.length;
  if (!positives.length || !negatives.length) return;
  stats.informative++;
  for (const p of positives) for (const n of negatives) {
    stats.pairs++;
    const delta = scores.get(p)! - scores.get(n)!;
    stats.wins += delta > 0 ? 1 : delta === 0 ? 0.5 : 0;
  }
}
function rankingDay(day: SyntheticDay, dayIndex: number): Record<Policy, PairStats> {
  const state: SimState = { slot: 0, effort: day.initialEffort, completed: new Set(), spends: [] };
  const result = { planner: newPairStats(), random: newPairStats(), fixed: newPairStats() };
  const rng = random(0x6312ab07 + dayIndex);
  for (let tick = 0; tick < 48; tick++) {
    const gold = oracleValues(day, state), plan = planCognitiveOpportunity(plannerInput(day, state));
    const fixed = fixedAction(day, state);
    const scores = new Map<Action, number>();
    for (const action of gold.keys()) scores.set(action,
      action === 'REST' || action === 'WAIT'
        ? Number(plan.selected.kind === action)
        : (plan.ranked.find(r => r.commitmentId === action)?.priority ?? 0));
    addAuc(result.planner, gold, scores);
    addAuc(result.random, gold, new Map([...gold.keys()].map(a => [a, rng()])));
    addAuc(result.fixed, gold, new Map([...gold.keys()].map(a => [a, Number(a === fixed)])));
    // Frozen exogenous reference trace: every third slot EDF, otherwise recover.
    // Neither planner nor oracle controls the states used for ranking evaluation.
    advance(day, state, fixedAction(day, state, 3));
  }
  return result;
}
function rolloutDay(day: SyntheticDay, dayIndex: number, policy: Policy) {
  const state: SimState = { slot: 0, effort: day.initialEffort, completed: new Set(), spends: [] };
  const rng = random(0x7415dc03 + dayIndex);
  let restSlots = 0, effortSpent = 0, quietViolations = 0, budgetViolations = 0;
  const trace: string[] = [];
  for (let tick = 0; tick < 48; tick++) {
    const action = choose(policy, day, state, rng), j = active(day, state).find(x => x.id === action);
    if (j) {
      const spent = usage(state);
      quietViolations += Number(quietAt(day, state.slot));
      budgetViolations += Number(j.effort > state.effort || spent.total + j.calls > day.total
        || spent.total + j.calls > day.daily || spent.hour + j.calls > day.hourly);
      effortSpent += j.effort / 4;
    }
    if (action === 'REST') restSlots++;
    trace.push(action);
    advance(day, state, action);
  }
  const dated = day.jobs.filter(j => j.deadline !== null);
  const met = dated.filter(j => state.completed.has(j.id)).length;
  return { policy, opportunities: 48, dated: dated.length, met, missed: dated.length - met,
    undatedCompleted: day.jobs.filter(j => j.deadline === null && state.completed.has(j.id)).length,
    callsSpent: usage(state).total, callBudget: day.total, effortSpent, restSlots,
    quietViolations, budgetViolations, trace };
}

test('independent discrete oracle distinguishes urgent work, recovery and waiting', () => {
  const day: SyntheticDay = { name: 'oracle-sanity', jobs: [
    { id: 'urgent', release: 0, deadline: 1, calls: 1, effort: 1, utility: 0 },
    { id: 'later', release: 0, deadline: 2, calls: 1, effort: 1, utility: 1 },
  ], quiet: [], total: 2, hourly: 2, daily: 2, initialEffort: 2 };
  const state: SimState = { slot: 0, effort: 2, completed: new Set(), spends: [] };
  assert.deepEqual([...oracleValues(day, state)], [['urgent', 2], ['later', 1], ['REST', 1], ['WAIT', 1]]);
  const recovering = { ...day, jobs: [day.jobs[1]!], initialEffort: 0 };
  assert.deepEqual([...oracleValues(recovering, { ...state, effort: 0 })], [['REST', 1], ['WAIT', 0]]);
});

test('frozen developer benchmark: eight 24h days, 48 opportunities, independent oracle and two baselines', t => {
  const policies: Policy[] = ['planner', 'random', 'fixed'];
  const days = syntheticDays();
  const report = days.map((day, index) => ({ day: day.name, ranking: rankingDay(day, index),
    rollouts: policies.map(policy => rolloutDay(day, index, policy)) }));
  const totals = policies.map(policy => {
    const ranks = report.map(row => row.ranking[policy]);
    const outcomes = report.flatMap(row => row.rollouts.filter(r => r.policy === policy));
    const sum = <T>(rows: T[], value: (row: T) => number) => rows.reduce((a, b) => a + value(b), 0);
    const pairs = sum(ranks, r => r.pairs);
    return { policy, conditionalPairAuc: sum(ranks, r => r.wins) / pairs, pairs,
      informativeSnapshots: sum(ranks, r => r.informative),
      positiveActions: sum(ranks, r => r.positive), negativeActions: sum(ranks, r => r.negative),
      opportunities: sum(outcomes, r => r.opportunities), met: sum(outcomes, r => r.met),
      missed: sum(outcomes, r => r.missed), callsSpent: sum(outcomes, r => r.callsSpent),
      effortSpent: sum(outcomes, r => r.effortSpent),
      quietViolations: sum(outcomes, r => r.quietViolations),
      budgetViolations: sum(outcomes, r => r.budgetViolations) };
  });
  t.diagnostic(JSON.stringify({ protocol: 'DEVELOPER_8D48_V1', totals, days: report }));
  const ours = totals[0]!, randomized = totals[1]!, periodic = totals[2]!;
  assert.equal(ours.opportunities, 384);
  assert(ours.pairs > 0 && ours.informativeSnapshots > 0);
  assert(ours.conditionalPairAuc >= 0.75, 'conditional pair AUC below frozen 0.75 target');
  assert.equal(ours.quietViolations, 0); assert.equal(ours.budgetViolations, 0);
  assert(ours.missed <= randomized.missed && ours.missed <= periodic.missed);
});
