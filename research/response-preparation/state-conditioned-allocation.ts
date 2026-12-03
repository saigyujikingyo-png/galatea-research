/** Hierarchical finite-hypothesis allocation. Probabilities are forecasts, not authority.
 * This is an engineered research policy, not a biological law or trained benefit claim. */
export type BranchTreeMode = 'fixed' | 'uncertainty' | 'state';
export type BranchTreeState = Readonly<{
  sleepPressure: number | null; activityFatigue: number | null;
  sleeping: boolean | null; asOfMs: number | null;
  attention?: number | null; arousal?: number | null;
}>;
export type BranchTreeCandidate = Readonly<{
  intent: string; segments: readonly string[]; probability: number;
  estimatedPreparationMs: number; estimatedSavedMs: number;
}>;
export type BranchTreeBudget = Readonly<{
  maxBranches: number; maxDraftTokens: number; totalDraftTokens: number;
  preparationMs: number; computePrice: number;
}>;
export type HypothesisNode = Readonly<{
  prefix: readonly string[]; probability: number; entropy: number;
  intents: readonly string[]; children: readonly HypothesisNode[];
}>;
export type BranchTreeAllocation = Readonly<{
  intent: string; hypothesisPrefix: string; hypothesisDepth: number;
  maxDraftTokens: number; probability: number; estimatedPreparationMs: number;
}>;
export type BranchTreePlan = Readonly<{
  mode: BranchTreeMode; tree: HypothesisNode; allocations: readonly BranchTreeAllocation[];
  entropy: number; exploration: number; stateFields: readonly (keyof BranchTreeState)[];
  stateAsOfMs: number | null;
  estimatedPreparationMs: number; draftTokens: number; availableDraftTokens: number;
}>;
const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));
function finite(n: number, lo: number, hi: number): number {
  if (!Number.isFinite(n) || n < lo || n > hi) throw new Error('BRANCH_TREE_VALUE');
  return n;
}
function integer(n: number, lo: number, hi: number): number {
  if (!Number.isInteger(n)) throw new Error('BRANCH_TREE_INTEGER');
  return finite(n, lo, hi);
}
function entropy(masses: readonly number[]): number {
  const total = masses.reduce((a, b) => a + b, 0);
  if (total <= 0 || masses.length < 2) return 0;
  return masses.reduce((sum, value) => value <= 0 ? sum :
    sum - (value / total) * Math.log(value / total), 0) / Math.log(masses.length);
}
function capture(candidates: readonly BranchTreeCandidate[]): readonly BranchTreeCandidate[] {
  if (candidates.length > 32) throw new Error('BRANCH_TREE_CAPACITY');
  const ids = new Set<string>();
  const rows = candidates.map(c => {
    if (typeof c.intent !== 'string' || !c.intent || ids.has(c.intent)
      || !Array.isArray(c.segments) || c.segments.length < 1 || c.segments.length > 8
      || c.segments.some(s => typeof s !== 'string' || !s.length || s.length > 1024))
      throw new Error('BRANCH_TREE_CANDIDATE');
    ids.add(c.intent);
    return Object.freeze({ intent: c.intent, segments: Object.freeze([...c.segments]),
      probability: finite(c.probability, 0, 1),
      estimatedPreparationMs: finite(c.estimatedPreparationMs, 0, 1e9),
      estimatedSavedMs: finite(c.estimatedSavedMs, 0, 1e9) });
  });
  if (rows.reduce((sum, c) => sum + c.probability, 0) > 1 + 1e-9)
    throw new Error('BRANCH_TREE_PROBABILITY_MASS');
  return Object.freeze(rows);
}
function build(rows: readonly BranchTreeCandidate[], prefix: readonly string[]): HypothesisNode {
  const groups = new Map<string, BranchTreeCandidate[]>(), terminal: BranchTreeCandidate[] = [];
  for (const row of rows) {
    const segment = row.segments[prefix.length];
    if (segment === undefined) { terminal.push(row); continue; }
    const group = groups.get(segment) ?? [];
    group.push(row); groups.set(segment, group);
  }
  const children = [...groups].sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([segment, children]) => build(children, [...prefix, segment]));
  const mass = rows.reduce((sum, c) => sum + c.probability, 0);
  return Object.freeze({ prefix: Object.freeze([...prefix]), probability: mass,
    entropy: entropy([...children.map(c => c.probability), ...terminal.map(c => c.probability)]),
    intents: Object.freeze(rows.map(c => c.intent).sort()), children: Object.freeze(children) });
}
export function buildHypothesisTree(candidates: readonly BranchTreeCandidate[]): HypothesisNode {
  return build(capture(candidates), []);
}
function sharedPrefix(a: readonly string[], b: readonly string[]): number {
  let n = 0;
  while (n < Math.min(a.length, b.length) && a[n] === b[n]) n++;
  return n / Math.max(a.length, b.length);
}
/** No callbacks, clocks, model calls, persisted state or target-prompt edits. */
export function allocateBranchTree(input: Readonly<{
  candidates: readonly BranchTreeCandidate[]; budget: BranchTreeBudget;
  mode: BranchTreeMode; state?: BranchTreeState;
}>): BranchTreePlan {
  if (!['fixed', 'uncertainty', 'state'].includes(input.mode)) throw new Error('BRANCH_TREE_MODE');
  const rows = capture(input.candidates), tree = build(rows, []), b = input.budget;
  const maxBranches = integer(b.maxBranches, 1, 8), maxTokens = integer(b.maxDraftTokens, 1, 64);
  const totalTokens = integer(b.totalDraftTokens, 0, maxBranches * maxTokens);
  const budgetMs = finite(b.preparationMs, 0, 1e9), computePrice = finite(b.computePrice, 0, 1000);
  const state: Partial<Record<'attention' | 'arousal' | 'sleepPressure' | 'activityFatigue', number>> = {};
  const fields: (keyof BranchTreeState)[] = [];
  if (input.mode === 'state') for (const key of ['attention', 'arousal', 'sleepPressure', 'activityFatigue'] as const) {
    const value = input.state?.[key];
    if (value !== undefined && value !== null) { state[key] = finite(value, 0, 1); fields.push(key); }
  }
  const sleeping = input.mode === 'state' ? input.state?.sleeping ?? null : null;
  if (sleeping !== null && typeof sleeping !== 'boolean') throw new Error('BRANCH_TREE_SLEEP');
  if (sleeping !== null) fields.push('sleeping');
  const asOf = input.mode === 'state' ? input.state?.asOfMs ?? null : null;
  if (asOf !== null) finite(asOf, 0, Number.MAX_SAFE_INTEGER);
  const pressure = Math.max(state.sleepPressure ?? 0, state.activityFatigue ?? 0);
  // The residual controls allocation only. It does not replace/calibrate the forecast.
  const mass = rows.reduce((sum, c) => sum + c.probability, 0);
  const h = entropy([...rows.map(c => c.probability), ...(mass < 1 - 1e-9 ? [1 - mass] : [])]);
  const exploration = input.mode === 'fixed' ? 1 : clamp(h
    - .6 * ((state.attention ?? .5) - .5) + .3 * ((state.arousal ?? .5) - .5)
    - .35 * pressure, 0, 1);
  // Keep the same finite token envelope across active arms; no dummy work fills unused capacity.
  const available = sleeping === true ? 0 : totalTokens;
  const desiredWidth = input.mode === 'fixed' ? maxBranches :
    Math.min(maxBranches, 1 + Math.floor(exploration * (maxBranches - 1) + .25));
  const chosen: BranchTreeCandidate[] = [];
  let spent = 0;
  const value = (c: BranchTreeCandidate) =>
    c.probability * c.estimatedSavedMs - computePrice * c.estimatedPreparationMs;
  const remaining = rows.filter(c => c.probability > 0 && value(c) > 0);
  while (chosen.length < Math.min(desiredWidth, available) && remaining.length) {
    let best = -1, score = -Infinity;
    for (let i = 0; i < remaining.length; i++) {
      const c = remaining[i]!;
      if (spent + c.estimatedPreparationMs > budgetMs) continue;
      const novelty = chosen.length ? 1 - Math.max(...chosen.map(s => sharedPrefix(c.segments, s.segments))) : 0;
      const v = input.mode === 'fixed' ? -i :
        value(c) * (1 + .25 * exploration * novelty);
      if (v > score || (v === score && best >= 0 && c.intent < remaining[best]!.intent)) {
        best = i; score = v;
      }
    }
    if (best < 0) break;
    const c = remaining.splice(best, 1)[0]!;
    chosen.push(c); spent += c.estimatedPreparationMs;
  }
  const tokens = chosen.map(() => 1);
  const limit = Math.min(available, chosen.length * maxTokens);
  // Water-filling makes the finite token allocation explicit. Work is still an estimate:
  // each selected branch pays its complete configured preparation cost, even if shorter.
  for (let used = chosen.length; used < limit; used++) {
    let best = -1, score = -Infinity;
    for (let i = 0; i < chosen.length; i++) {
      if (tokens[i]! >= maxTokens) continue;
      const c = chosen[i]!, scale = 8 + 32 * (1 - exploration), n = tokens[i]!;
      const marginal = input.mode === 'fixed' ? -n :
        c.probability * c.estimatedSavedMs * (Math.exp(-n / scale) - Math.exp(-(n + 1) / scale));
      if (marginal > score) { best = i; score = marginal; }
    }
    if (best < 0) break;
    tokens[best] = tokens[best]! + 1;
  }
  const allocations = chosen.map((c, i) => {
    // Input-hypothesis horizon and response-draft length are deliberately distinct.
    const confidence = input.mode === 'fixed' ? 1 : clamp(1 - h
      + .5 * ((state.attention ?? .5) - .5), 0, 1);
    const depth = input.mode === 'fixed' ? c.segments.length :
      Math.min(c.segments.length, 1 + Math.floor(confidence * (1 - .5 * pressure) * (c.segments.length - 1)));
    return Object.freeze({ intent: c.intent, hypothesisPrefix: c.segments.slice(0, depth).join(''),
      hypothesisDepth: depth, maxDraftTokens: tokens[i]!, probability: c.probability,
      estimatedPreparationMs: c.estimatedPreparationMs });
  }).filter(c => c.maxDraftTokens > 0);
  return Object.freeze({ mode: input.mode, tree, allocations: Object.freeze(allocations),
    entropy: h, exploration, stateFields: Object.freeze(fields), stateAsOfMs: asOf,
    estimatedPreparationMs: spent, draftTokens: allocations.reduce((sum, c) => sum + c.maxDraftTokens, 0),
    availableDraftTokens: available });
}
