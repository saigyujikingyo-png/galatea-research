import { performance } from 'node:perf_hooks';
import type { ActionReceipt } from '../../src/cognitive-loop-contracts.ts';
import type { WorkingStateSlots } from '../../src/private-working-state.ts';
import type { PrivateNoteDecision } from '../../src/cognitive-private-note-codec.ts';
import type { SourceRef } from '../../src/contracts.ts';

const roles = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
const ownKeys = ['activity', 'intention', 'lastOutcome', ...roles];
type Version = string | number;
type Versions = Readonly<Record<string, Version>>;
type Context = Readonly<Record<string, unknown>>;
type Activity = Readonly<{ intentId: string; label: string; state: 'running' | 'unknown' }>;
type Intention = Readonly<{ cycleId: string; text: string; nextStep: Readonly<SourceRef> | null }>;
type Outcome = Readonly<Pick<ActionReceipt, 'receiptId' | 'intentId' | 'state' | 'at'>>;
export type SelfSnapshot = Readonly<{
  activity: Activity | null; intention: Intention | null; lastOutcome: Outcome | null;
  working: WorkingStateSlots; versions: Versions; external: Context;
}>;

function copy<T>(input: T): T {
  const value = structuredClone(input);
  function freeze(v: unknown): void {
    if (v !== null && typeof v === 'object') {
      for (const child of Object.values(v)) freeze(child);
      Object.freeze(v);
    }
  }
  freeze(value); return value;
}

/** A projection of already accepted events, not a second task authority or memory Store. */
export function createSelfProjection() {
  let activity: Activity | null = null, intention: Intention | null = null, lastOutcome: Outcome | null = null;
  let working: WorkingStateSlots = copy({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
  const versions: Record<string, Version> = Object.fromEntries(ownKeys.map(key => [key, 0]));
  const external: Record<string, unknown> = Object.create(null);
  function changed(key: string, before: unknown, after: unknown): void {
    if (JSON.stringify(before) !== JSON.stringify(after)) versions[key] = (versions[key] as number) + 1;
  }
  return {
    startAction(intentId: string, label: string) {
      const next: Activity = copy({ intentId, label, state: 'running' });
      changed('activity', activity, next); activity = next;
    },
    observeOutcome(receipt: Outcome) {
      const next = copy({ receiptId: receipt.receiptId, intentId: receipt.intentId, state: receipt.state, at: receipt.at });
      changed('lastOutcome', lastOutcome, next); lastOutcome = next;
      if (activity?.intentId === receipt.intentId) {
        const nextActivity: Activity | null = receipt.state === 'unknown' ? copy({ ...activity, state: 'unknown' }) : null;
        changed('activity', activity, nextActivity); activity = nextActivity;
      }
    },
    // The caller supplies a validated THINK projection. It is never interpreted as an action result.
    setIntention(cycleId: string, note: Extract<PrivateNoteDecision, { choice: 'PRIVATE_NOTE' }> | null,
      nextStep: Readonly<SourceRef> | null = null) {
      const next = note === null ? null : copy({ cycleId, text: note.text, nextStep });
      changed('intention', intention, next); intention = next;
    },
    selectWorking(slots: WorkingStateSlots) {
      for (const role of roles) changed(role, working[role], slots[role]);
      working = copy(slots);
    },
    setExternal(key: string, version: Version, value: unknown) {
      if (ownKeys.includes(key)) throw new Error('RESERVED_PROJECTION_KEY');
      if (Object.hasOwn(external, key) && versions[key] === version
        && JSON.stringify(external[key]) !== JSON.stringify(value)) throw new Error('VERSION_REUSED');
      versions[key] = version; external[key] = copy(value);
    },
    read(): SelfSnapshot { return copy({ activity, intention, lastOutcome, working, versions, external }); },
  };
}

function contextOf(state: SelfSnapshot, keys: readonly string[]): Context {
  return copy(Object.fromEntries(keys.map(key => {
    if (!Object.hasOwn(state.versions, key)) throw new Error('MISSING_DEPENDENCY');
    const value = key === 'activity' ? state.activity : key === 'intention' ? state.intention
      : key === 'lastOutcome' ? state.lastOutcome : roles.includes(key as typeof roles[number])
        ? state.working[key as typeof roles[number]] : state.external[key];
    return [key, value];
  })));
}
function capture(state: SelfSnapshot, keys: readonly string[]): Versions {
  contextOf(state, keys);
  return copy(Object.fromEntries(keys.map(key => [key, state.versions[key]!])));
}
function current(versions: Versions, state: SelfSnapshot): boolean {
  return Object.entries(versions).every(([key, version]) => state.versions[key] === version);
}

/** Small learned intent forecast. Features are supplied by perception, not parsed as instructions.
 * Laplace-smoothed Bernoulli naive Bayes; age mixes evidence back toward the learned prior.
 * This is a synthetic prototype estimator, not an assertion of calibrated real-world confidence. */
export class IntentForecast {
  readonly labels: readonly string[];
  private counts = new Map<string, number>();
  private present = new Map<string, Map<string, number>>();
  private vocabulary = new Set<string>();
  constructor(labels: readonly string[]) {
    if (labels.length < 2 || labels.length > 8 || new Set(labels).size !== labels.length) throw new Error('LABELS');
    this.labels = Object.freeze([...labels]);
    for (const label of labels) { this.counts.set(label, 0); this.present.set(label, new Map()); }
  }
  learn(label: string, features: readonly string[]): void {
    const n = this.counts.get(label);
    if (n === undefined) throw new Error('LABEL');
    this.counts.set(label, n + 1);
    for (const feature of new Set(features)) {
      this.vocabulary.add(feature);
      const row = this.present.get(label)!;
      row.set(feature, (row.get(feature) ?? 0) + 1);
    }
  }
  baseRates(): Readonly<Record<string, number>> {
    const total = [...this.counts.values()].reduce((sum, count) => sum + count, this.labels.length);
    return copy(Object.fromEntries(this.labels.map(label => [label, (this.counts.get(label)! + 1) / total])));
  }
  probabilities(features: readonly string[], ageMs = 0, halfLifeMs = 1000): Readonly<Record<string, number>> {
    if (!Number.isFinite(ageMs) || ageMs < 0 || !Number.isFinite(halfLifeMs) || halfLifeMs <= 0) throw new Error('FORECAST_TIME');
    const active = new Set(features), rates = this.baseRates();
    const prior = this.labels.map(label => rates[label]!);
    const logs = this.labels.map((label, index) => {
      const count = this.counts.get(label)!, row = this.present.get(label)!;
      let score = Math.log(prior[index]!);
      for (const feature of this.vocabulary) {
        const p = ((row.get(feature) ?? 0) + 1) / (count + 2);
        score += Math.log(active.has(feature) ? p : 1 - p);
      }
      return score;
    });
    const maximum = Math.max(...logs), weights = logs.map(log => Math.exp(log - maximum));
    const sum = weights.reduce((a, b) => a + b, 0), freshness = 2 ** (-ageMs / halfLifeMs);
    return copy(Object.fromEntries(this.labels.map((label, i) =>
      [label, freshness * weights[i]! / sum + (1 - freshness) * prior[i]!])));
  }
}

export type Branch = Readonly<{
  intent: string; anticipatedInput: string; dependencies: readonly string[];
  estimatedSavedMs: number; estimatedPreparationMs: number; foregroundPenaltyMs?: number;
}>;
type Ranked = Readonly<{ branch: Branch; probability: number; utilityMs: number }>;
/** Exact enumeration for at most two alternatives, under a per-turn estimated preparation budget. */
export function chooseBranches(branches: readonly Branch[], probabilities: Readonly<Record<string, number>>,
  budgetMs: number, computePrice: number, slots = 2): readonly Ranked[] {
  if (branches.length > 8 || new Set(branches.map(b => b.intent)).size !== branches.length
    || !Number.isFinite(budgetMs) || budgetMs < 0 || !Number.isFinite(computePrice) || computePrice < 0
    || !Number.isInteger(slots) || slots < 0 || slots > 2) throw new Error('PLAN');
  const ranked = branches.map(branch => {
    const p = probabilities[branch.intent] ?? 0, penalty = branch.foregroundPenaltyMs ?? 0;
    if (![branch.estimatedSavedMs, branch.estimatedPreparationMs, penalty].every(n => Number.isFinite(n) && n >= 0)
      || !Number.isFinite(p) || p < 0 || p > 1) throw new Error('COST');
    return { branch, probability: p, utilityMs: p * branch.estimatedSavedMs - computePrice * branch.estimatedPreparationMs - penalty };
  }).filter(row => row.utilityMs > 0);
  let best: Ranked[] = [], bestUtility = 0;
  for (let i = 0; i < ranked.length; i++) {
    const single = [ranked[i]!], choices = [single];
    if (slots === 2) for (let j = i + 1; j < ranked.length; j++) choices.push([...single, ranked[j]!]);
    for (const choice of choices) {
      const cost = choice.reduce((sum, row) => sum + row.branch.estimatedPreparationMs, 0);
      const utility = choice.reduce((sum, row) => sum + row.utilityMs, 0);
      if (choice.length <= slots && cost <= budgetMs && utility > bestUtility) { best = choice; bestUtility = utility; }
    }
  }
  return copy(best.sort((a, b) => b.utilityMs - a.utilityMs));
}

export type Proposal = Readonly<{
  version: 1; requestId: string; targetKey: string; intent: string; anticipatedInput: string;
  draftTokens: readonly number[]; dependencyVersions: Versions; createdAtMs: number; expiresAtMs: number;
}>;
export type PartialInput = Readonly<{ text: string; features: readonly string[]; observedAtMs: number }>;
export type FinalInput = Readonly<{ text: string; features: readonly string[]; dependencies: readonly string[] }>;
export type DraftRequest = Readonly<{
  requestId: string; targetKey: string; partialInput: string; anticipatedInput: string; intent: string; context: Context;
}>;
export type DraftResult = Readonly<{ targetKey: string; tokens: readonly number[]; workUnits?: number }>;
export type PrepareDraft = (input: DraftRequest, signal: AbortSignal) => Promise<DraftResult>;
export type TargetRequest = Readonly<{ requestId: string; targetKey: string; input: string; context: Context }>;
export type Verification<T> = Readonly<{
  output: T; acceptedDraftTokens: number | null;
  // Optional comparable units from a defined benchmark, not measured GPU milliseconds.
  work?: Readonly<{ baselineTarget: number; target: number }>;
}>;
export type TargetVerifier<T> = (request: TargetRequest, proposal: Proposal | null) => Promise<Verification<T>>;
export type FinalResult<T> = Readonly<{ status: 'validated'; output: T }> |
  Readonly<{ status: 'unavailable'; reason: 'already-finalized' | 'no-verifier' | 'target-failed' | 'state-changed' | 'discarded' }>;

export type ListeningSchedule = Readonly<{
  cutoffMs: number;
  switchDrainMs?: number;
  current(atMs: number): Readonly<{ text: string; probabilities: Readonly<Record<string, number>> }>;
  estimatedMs(branch: Branch): number;
  recordCost(intent: string, elapsedMs: number, completed: boolean): void;
}>;

export function createPreparationTurn(options: Readonly<{
  requestId: string; targetKey: string; forecast: IntentForecast; readState(): SelfSnapshot; prepareDraft: PrepareDraft;
  budgetMs: number; computePrice: number; ttlMs: number; maxDraftTokens?: number; now?(): number; listening?: ListeningSchedule;
}>) {
  options = Object.freeze({ ...options });
  const now = options.now ?? (() => performance.now()), maxTokens = options.maxDraftTokens ?? 64;
  if (!Number.isFinite(options.ttlMs) || options.ttlMs <= 0 || !Number.isInteger(maxTokens) || maxTokens < 1)
    throw new Error('PREPARATION_OPTIONS');
  const listeningExpiry = options.listening ? now() + options.ttlMs : undefined;
  let phase: 'open' | 'finalizing' | 'closed' = 'open', preparing = false, estimatedSpent = 0;
  let active: { controller: AbortController; versions: Versions; expiresAtMs: number; branch: Branch; startedAt: number } | null = null;
  const attempted = new Set<string>(), proposals = new Map<string, Proposal>();
  const metrics = { attempts: 0, failedPreparations: 0, cancelledPreparations: 0, invalidatedProposals: 0,
    generatedTokens: 0, acceptedDraftTokens: 0 as number | null, effectiveHits: 0 as number | null, preparationWallMs: 0, verificationWallMs: 0 };
  let preparationWork: number | null = 0, baselineWork: number | null = null, targetWork: number | null = null;

  function abortActive(): void {
    if (active !== null && !active.controller.signal.aborted) {
      metrics.cancelledPreparations++; active.controller.abort();
    }
  }
  function refresh(): void {
    const state = options.readState(), at = now();
    for (const [key, proposal] of proposals) if (at >= proposal.expiresAtMs || !current(proposal.dependencyVersions, state)) {
      proposals.delete(key); metrics.invalidatedProposals++;
    }
    if (active !== null && (at >= active.expiresAtMs || !current(active.versions, state))) abortActive();
  }
  return {
    refresh,
    /** A revised perception can preempt an unfinished private draft. Its slot and cost remain charged. */
    reconsider(branches: readonly Branch[]): boolean {
      const schedule = options.listening, work = active;
      if (phase !== 'open' || !work || work.controller.signal.aborted || schedule?.switchDrainMs === undefined) return false;
      const at = now(), drain = schedule.switchDrainMs;
      const slack = Math.min(options.budgetMs - estimatedSpent, schedule.cutoffMs - at - drain);
      if (!Number.isFinite(drain) || drain < 0 || slack <= 0 || attempted.size >= 2) return false;
      const p = schedule.current(at).probabilities;
      const candidates = branches.filter(b => !attempted.has(b.intent)).map(b => ({ ...b, estimatedPreparationMs: schedule.estimatedMs(b) }));
      const replacement = chooseBranches(candidates, p, slack, options.computePrice, 1)[0];
      const remaining = Math.max(0, work.branch.estimatedPreparationMs - (at - work.startedAt));
      const keep = (p[work.branch.intent] ?? 0) * work.branch.estimatedSavedMs - options.computePrice * remaining
        - (work.branch.foregroundPenaltyMs ?? 0);
      if (!replacement || replacement.utilityMs <= keep + options.computePrice * drain) return false;
      abortActive();
      return true;
    },
    async prepare(input: PartialInput, branches: readonly Branch[]): Promise<void> {
      if (phase !== 'open') throw new Error('TURN_CLOSED');
      if (preparing) throw new Error('PREPARATION_IN_PROGRESS');
      refresh();
      const partial = copy(input), state = options.readState(), capturedAtMs = now();
      const expiresAtMs = listeningExpiry ?? capturedAtMs + options.ttlMs;
      const pool = copy(branches), schedule = options.listening;
      const rank = (candidates: readonly Branch[], probabilities: Readonly<Record<string, number>>, budget: number) =>
        chooseBranches(candidates.filter(b => !attempted.has(b.intent)), probabilities, budget,
          options.computePrice, Math.max(0, 2 - attempted.size));
      const remainingBudget = () => Math.max(0, options.budgetMs - estimatedSpent);
      const fixed = schedule ? [] : [...rank(pool, options.forecast.probabilities(partial.features,
        Math.max(0, now() - partial.observedAtMs)), remainingBudget())];
      const funded = schedule ? pool : fixed.map(row => row.branch);
      // Bind the context before any await. An ASR revision can change a forecast, never a dependency version.
      const contexts = new Map(funded.map(b => [b.intent, { versions: capture(state, b.dependencies),
        context: contextOf(state, b.dependencies) }] as const));
      const available = new Set(funded.map(b => b.intent));
      function next(at: number) {
        if (!schedule) {
          const choice = fixed.shift();
          return choice && { branch: choice.branch, text: partial.text };
        }
        if (at >= schedule.cutoffMs || attempted.size >= 2) return;
        const latest = schedule.current(at);
        const candidates = pool.filter(b => available.has(b.intent)).map(b => ({ ...b, estimatedPreparationMs: schedule.estimatedMs(b) }));
        const choice = rank(candidates, latest.probabilities, Math.min(remainingBudget(), schedule.cutoffMs - at))[0];
        return choice && { branch: choice.branch, text: latest.text };
      }
      preparing = true;
      try {
        while (phase === 'open' && now() < expiresAtMs) {
          const job = next(now());
          if (!job) break;
          const branch = job.branch, bound = contexts.get(branch.intent)!;
          available.delete(branch.intent);
          if (!current(bound.versions, options.readState())) continue;
          const startedAt = now(), controller = new AbortController();
          let completed = false;
          attempted.add(branch.intent); estimatedSpent += branch.estimatedPreparationMs; metrics.attempts++;
          active = { controller, versions: bound.versions, expiresAtMs, branch, startedAt };
          try {
            const draft = await options.prepareDraft(copy({ requestId: options.requestId, targetKey: options.targetKey,
              partialInput: job.text, anticipatedInput: branch.anticipatedInput, intent: branch.intent, context: bound.context }),
            controller.signal);
            if (draft.workUnits === undefined || !Number.isFinite(draft.workUnits) || draft.workUnits < 0) preparationWork = null;
            else if (preparationWork !== null) preparationWork += draft.workUnits;
            if (draft.targetKey !== options.targetKey || !Array.isArray(draft.tokens) || draft.tokens.length === 0
              || draft.tokens.length > maxTokens || Array.from(draft.tokens).some(n => !Number.isSafeInteger(n) || n < 0))
              throw new Error('DRAFT');
            completed = true;
            metrics.generatedTokens += draft.tokens.length;
            if (phase === 'open' && !controller.signal.aborted && now() < expiresAtMs && current(bound.versions, options.readState()))
              proposals.set(branch.intent, copy({ version: 1, requestId: options.requestId, targetKey: options.targetKey,
                intent: branch.intent, anticipatedInput: branch.anticipatedInput, draftTokens: draft.tokens,
                dependencyVersions: bound.versions, createdAtMs: capturedAtMs, expiresAtMs }));
          } catch {
            if (!controller.signal.aborted) metrics.failedPreparations++;
            preparationWork = null;
          } finally {
            const elapsed = Math.max(0, now() - startedAt);
            metrics.preparationWallMs += elapsed; active = null;
            if (completed || controller.signal.aborted) schedule?.recordCost(branch.intent, elapsed, completed && !controller.signal.aborted);
          }
        }
      } finally { preparing = false; }
    },
    /** Transfer an already completed proposal to the original Host; never invokes a target. */
    take(input: FinalInput): Proposal | null {
      if (phase !== 'open') return null;
      phase = 'finalizing';
      try {
        const final = copy(input);
        abortActive(); refresh();
        if ((phase as string) !== 'finalizing') return null;
        const state = options.readState();
        capture(state, final.dependencies);
        const probabilities = options.forecast.probabilities(final.features);
        const winningIntent = options.forecast.labels.reduce((best, label) =>
          (probabilities[label] ?? 0) > (probabilities[best] ?? 0) ? label : best);
        const proposal = proposals.get(winningIntent) ?? null, at = now();
        return (phase as string) === 'finalizing' && proposal !== null
          && at >= proposal.createdAtMs && at < proposal.expiresAtMs
          && current(proposal.dependencyVersions, state) ? proposal : null;
      } catch { return null; }
      finally {
        // The Host owns subsequent target use and its source-specific accounting.
        metrics.acceptedDraftTokens = null; metrics.effectiveHits = null;
        proposals.clear(); phase = 'closed';
      }
    },
    async finalize<T>(input: FinalInput, verify: TargetVerifier<T>): Promise<FinalResult<T>> {
      if (phase !== 'open') return { status: 'unavailable', reason: 'already-finalized' };
      phase = 'finalizing'; abortActive(); refresh();
      if (typeof verify !== 'function') { phase = 'closed'; proposals.clear(); return { status: 'unavailable', reason: 'no-verifier' }; }
      const startedAt = now();
      try {
        const final = copy(input), state = options.readState(), versions = capture(state, final.dependencies);
        const probabilities = options.forecast.probabilities(final.features);
        const winningIntent = options.forecast.labels.reduce((best, label) =>
          (probabilities[label] ?? 0) > (probabilities[best] ?? 0) ? label : best);
        // A corrected final input can select an unprepared intent: use the ordinary target path.
        const proposal = proposals.get(winningIntent) ?? null;
        const result = await verify(copy({ requestId: options.requestId, targetKey: options.targetKey,
          input: final.text, context: contextOf(state, final.dependencies) }), proposal);
        if (result.acceptedDraftTokens !== null && (!Number.isInteger(result.acceptedDraftTokens) || result.acceptedDraftTokens < 0
          || result.acceptedDraftTokens > (proposal?.draftTokens.length ?? 0))) throw new Error('VERIFIER_ACCOUNTING');
        if (result.work !== undefined) {
          if (![result.work.baselineTarget, result.work.target].every(n => Number.isFinite(n) && n >= 0))
            throw new Error('VERIFIER_WORK');
          baselineWork = result.work.baselineTarget; targetWork = result.work.target;
        }
        if ((phase as string) !== 'finalizing') return { status: 'unavailable', reason: 'discarded' };
        if (!current(versions, options.readState())) return { status: 'unavailable', reason: 'state-changed' };
        metrics.acceptedDraftTokens = result.acceptedDraftTokens;
        metrics.effectiveHits = result.acceptedDraftTokens === null ? null : result.acceptedDraftTokens > 0 ? 1 : 0;
        return { status: 'validated', output: result.output };
      } catch { return { status: 'unavailable', reason: 'target-failed' }; }
      finally { metrics.verificationWallMs += Math.max(0, now() - startedAt); proposals.clear(); phase = 'closed'; }
    },
    discard(): void { phase = 'closed'; abortActive(); proposals.clear(); },
    statistics() {
      return copy({ ...metrics, wastedPreparedTokens: metrics.acceptedDraftTokens === null ? null : metrics.generatedTokens - metrics.acceptedDraftTokens,
        preparationInFlight: active !== null, preparationWorkUnits: preparationWork,
        baselineTargetWorkUnits: baselineWork, targetWorkUnits: targetWork,
        netWorkUnitsSaved: active !== null || baselineWork === null || targetWork === null || preparationWork === null
          ? null : baselineWork - targetWork - preparationWork });
    },
  };
}
