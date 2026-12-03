import { createHash } from 'node:crypto';
import { types } from 'node:util';
import type { SourceRef } from './contracts.ts';
import { canonical, frozenCopy } from './curation-types.ts';
import type { PrepareTrainingInput } from './train-adapter-lifecycle.ts';
import { trainingArtifactVersionDigest } from './training-artifact-version.ts';

export const REPLAY_FEATURES = ['predictionError', 'novelty', 'explicitImportance', 'affect'] as const;
export type ReplayFeature = typeof REPLAY_FEATURES[number];
export type ReplayFeatures = Readonly<{
  values: Readonly<Record<ReplayFeature, number>>;
  mask: Readonly<Record<ReplayFeature, boolean>>;
}>;
export type ReplaySalienceExample = Readonly<{ features: ReplayFeatures; target: number }>;
export type ReplayFitOptions = Readonly<{ steps: number; learningRate: number; l2: number }>;
export type ReplaySalienceModel = Readonly<{
  kind: 'DEV_FITTED_LOGISTIC_V1'; weights: readonly number[]; intercept: number;
  fit: ReplayFitOptions; exampleCount: number; developmentDigest: string;
  initialLoss: number; finalLoss: number;
}>;
export type ReplayKLRecipe = Readonly<{
  direction: 'PRE_SLEEP_TO_CANDIDATE'; referenceVersionDigest: string;
  temperature: number; coefficient: number;
}>;
/** Already approved, tokenized examples. These declarations grant no permission.
 * exampleDigest must cover the actual training row, including token IDs/loss mask.
 * tokenCost is that row's attended token count, not characters or estimated words. */
export type ReplayEpisode = Readonly<{
  sourceRefs: readonly Readonly<SourceRef>[]; timestamp: number; tokenCost: number;
  diversityKey: string; features: ReplayFeatures; exampleDigest: string;
}>;
export type ReplaySelectionOptions = Readonly<{
  asOf: number; recentSince: number; tokenBudget: number; maxSourceRefs: number; oldTokenFraction: number;
  diversityWeight: number; tokenizerDigest: string; kl: ReplayKLRecipe;
}>;
export type ReplayStrategy = 'SALIENCE_DIVERSITY' | 'UNIFORM' | 'RECENT_ONLY';
export type ReplayBudgetExclusion = Readonly<{
  sourceRefs: readonly Readonly<SourceRef>[]; tokenCost: number;
  reason: 'TOKEN_BUDGET' | 'SOURCE_REF_BUDGET' | 'TOKEN_AND_SOURCE_REF_BUDGET';
}>;
export type SleepReplayBatch = Readonly<{
  version: 1; strategy: ReplayStrategy; options: ReplaySelectionOptions;
  salienceModelDigest: string | null; uniformSeed: number | null;
  episodes: readonly ReplayEpisode[]; sourceRefs: readonly Readonly<SourceRef>[];
  eligibility: Readonly<{ inputCount: number; eligibleCount: number; duplicateCount: number;
    futureCount: number }>;
  usage: Readonly<{ tokens: number; oldTokens: number; newTokens: number;
    oldTokenFraction: number | null; unusedTokens: number; diversityKeys: number;
    uniqueSourceRefs: number; unusedSourceRefs: number }>;
  unselected: readonly ReplayBudgetExclusion[];
  datasetDigest: string; configDigest: string;
}>;

const LIMIT = 4096;
function fail(code: string): never { throw new Error('SLEEP_REPLAY_' + code); }
const hash = (value: unknown): string => createHash('sha256').update(canonical(value)).digest('hex');
const text = (v: string): void => { if (typeof v !== 'string' || v.length < 1 || v.length > 256 || !v.trim() || v.includes('\0')) fail('INPUT'); };
const digest = (v: string): void => { if (typeof v !== 'string' || !/^[a-f0-9]{64}$/.test(v)) fail('DIGEST'); };
const integer = (v: number, min = 0, max = Number.MAX_SAFE_INTEGER): void => {
  if (!Number.isSafeInteger(v) || v < min || v > max) fail('INPUT');
};
const finite = (v: number, min: number, max: number): void => {
  if (!Number.isFinite(v) || v < min || v > max) fail('INPUT');
};
function keys(value: object, expected: readonly string[]): void {
  if (value === null || typeof value !== 'object' || Array.isArray(value) ||
    Object.keys(value).length !== expected.length || Object.keys(value).some(k => !expected.includes(k))) fail('INPUT_KEYS');
}
/** Bounded data-only snapshot; unlike wf1-json, permits finite floating point.
 * Do not invoke caller getters, proxies or toJSON while binding a batch. */
function dataCopy<T>(raw: T): T {
  let nodes = 0;
  const visit = (value: unknown, depth: number): unknown => {
    if (++nodes > 500_000 || depth > 16) fail('LIMIT');
    if (value === null || typeof value === 'boolean') return value;
    if (typeof value === 'number') { if (!Number.isFinite(value)) fail('INPUT'); return value; }
    if (typeof value === 'string') { if (value.length > 4096) fail('LIMIT'); return value; }
    if (typeof value !== 'object' || types.isProxy(value)) fail('INPUT');
    const array = Array.isArray(value);
    if (!array && ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('INPUT');
    const descriptors = Object.getOwnPropertyDescriptors(value);
    const names = Reflect.ownKeys(descriptors);
    if (array) {
      const length = descriptors.length!.value as number;
      integer(length, 0, 65_536);
      if (names.length !== length + 1) fail('INPUT');
      return Array.from({ length }, (_, i) => {
        const d = descriptors[String(i)];
        if (!d || !('value' in d) || !d.enumerable) fail('INPUT');
        return visit(d.value, depth + 1);
      });
    }
    const result: Record<string, unknown> = Object.create(null);
    for (const name of names) {
      if (typeof name !== 'string') fail('INPUT');
      const d = descriptors[name]!;
      if (!('value' in d) || !d.enumerable) fail('INPUT');
      result[name] = visit(d.value, depth + 1);
    }
    return result;
  };
  return visit(raw, 0) as T;
}
function features(f: ReplayFeatures): ReplayFeatures {
  keys(f, ['values', 'mask']); keys(f.values, REPLAY_FEATURES); keys(f.mask, REPLAY_FEATURES);
  const values = {} as Record<ReplayFeature, number>;
  for (const name of REPLAY_FEATURES) {
    if (typeof f.mask[name] !== 'boolean') fail('MASK');
    if (f.mask[name]) finite(f.values[name], 0, 1);
    else if (typeof f.values[name] !== 'number') fail('MASK');
    values[name] = f.mask[name] ? f.values[name] : 0;
  }
  return { values, mask: { ...f.mask } };
}
const vector = (f: ReplayFeatures): number[] => [
  ...REPLAY_FEATURES.map(k => f.mask[k] ? f.values[k] : 0), ...REPLAY_FEATURES.map(k => Number(f.mask[k])),
];
const sigmoid = (z: number): number => z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
const dot = (a: readonly number[], b: readonly number[]): number => a.reduce((sum, x, i) => sum + x * b[i]!, 0);
const logit = (x: readonly number[], m: ReplaySalienceModel): number => m.intercept + dot(x, m.weights);
function fitOptions(o: ReplayFitOptions): void {
  keys(o, ['steps', 'learningRate', 'l2']); integer(o.steps, 1, 4000);
  finite(o.learningRate, 0.000001, 1); finite(o.l2, 0, 1);
}
function model(m: ReplaySalienceModel): void {
  keys(m, ['kind', 'weights', 'intercept', 'fit', 'exampleCount', 'developmentDigest', 'initialLoss', 'finalLoss']);
  if (m.kind !== 'DEV_FITTED_LOGISTIC_V1' || !Array.isArray(m.weights) || m.weights.length !== 8) fail('MODEL');
  for (const w of m.weights) finite(w, -1_000_000, 1_000_000);
  finite(m.intercept, -1_000_000, 1_000_000); fitOptions(m.fit); integer(m.exampleCount, 2, LIMIT);
  digest(m.developmentDigest); finite(m.initialLoss, 0, 1_000_000); finite(m.finalLoss, 0, 1_000_000);
}
/** Dev labels are allowed here only. Selectors have no target/gold/id input field.
 * Full-batch logistic cross-entropy + l2/2 * ||w||^2, zero initialization,
 * fixed step count; the intercept is not regularized. No eval-based early stopping. */
export function fitReplaySalience(raw: readonly ReplaySalienceExample[], options: ReplayFitOptions): ReplaySalienceModel {
  const examples = dataCopy(raw), fit = dataCopy(options); fitOptions(fit);
  if (!Array.isArray(examples) || examples.length < 2 || examples.length > LIMIT) fail('LIMIT');
  const rows = examples.map(e => {
    keys(e, ['features', 'target']); finite(e.target, 0, 1);
    return { features: features(e.features), target: e.target };
  });
  if (rows.every(e => e.target === rows[0]!.target)) fail('DEV_TARGET_VARIATION');
  const xs = rows.map(e => vector(e.features)), weights = Array<number>(8).fill(0);
  let intercept = 0;
  const loss = (): number => rows.reduce((sum, e, i) => {
    const z = intercept + dot(xs[i]!, weights);
    return sum + Math.max(z, 0) - e.target * z + Math.log1p(Math.exp(-Math.abs(z)));
  }, 0) / rows.length;
  const initialLoss = loss();
  for (let step = 0; step < fit.steps; step++) {
    const gradient = Array<number>(8).fill(0); let biasGradient = 0;
    for (let i = 0; i < rows.length; i++) {
      const error = sigmoid(intercept + dot(xs[i]!, weights)) - rows[i]!.target;
      biasGradient += error;
      for (let j = 0; j < 8; j++) gradient[j] = gradient[j]! + error * xs[i]![j]!;
    }
    for (let j = 0; j < 8; j++) weights[j] = weights[j]! - fit.learningRate * (gradient[j]! / rows.length + fit.l2 * weights[j]!);
    intercept -= fit.learningRate * biasGradient / rows.length;
  }
  const result: ReplaySalienceModel = { kind: 'DEV_FITTED_LOGISTIC_V1', weights, intercept, fit,
    exampleCount: rows.length, developmentDigest: hash(['sleep-replay-dev', 1, rows]), initialLoss, finalLoss: loss() };
  model(result); return frozenCopy(result);
}
export function scoreReplaySalience(raw: ReplayFeatures, rawModel: ReplaySalienceModel): number {
  const f = features(dataCopy(raw)), m = dataCopy(rawModel); model(m);
  return sigmoid(logit(vector(f), m));
}
function recipe(r: ReplayKLRecipe): void {
  keys(r, ['direction', 'referenceVersionDigest', 'temperature', 'coefficient']);
  if (r.direction !== 'PRE_SLEEP_TO_CANDIDATE') fail('KL_DIRECTION');
  digest(r.referenceVersionDigest); finite(r.temperature, 0.05, 100); finite(r.coefficient, 0, 100);
}
/** L = coefficient * T^2 * KL(softmax(preSleep/T) || softmax(candidate/T)).
 * Both vectors refer to the same token position/vocabulary. The reference is fixed.
 * Gradient wrt unscaled candidate logits is coefficient * T * (q - p). */
export function computeReplayKL(reference: Readonly<{ versionDigest: string; logits: readonly number[] }>,
  candidateLogits: readonly number[], rawRecipe: ReplayKLRecipe): Readonly<{ divergence: number; loss: number; candidateGradient: readonly number[] }> {
  const ref = dataCopy(reference), candidate = dataCopy(candidateLogits), r = dataCopy(rawRecipe); recipe(r);
  keys(ref, ['versionDigest', 'logits']); digest(ref.versionDigest);
  if (ref.versionDigest !== r.referenceVersionDigest) fail('KL_VERSION');
  if (!Array.isArray(ref.logits) || !Array.isArray(candidate) || ref.logits.length < 2 ||
    ref.logits.length > 65_536 || ref.logits.length !== candidate.length) fail('KL_SHAPE');
  const logSoftmax = (values: readonly number[]): number[] => {
    let max = -Infinity;
    for (const x of values) { finite(x, -1_000_000, 1_000_000); max = Math.max(max, x); }
    const scaled = values.map(x => (x - max) / r.temperature);
    const logSum = Math.log(scaled.reduce((s, x) => s + Math.exp(x), 0));
    return scaled.map(x => x - logSum);
  };
  const lp = logSoftmax(ref.logits), lq = logSoftmax(candidate);
  const divergence = Math.max(0, lp.reduce((sum, x, i) => sum + Math.exp(x) * (x - lq[i]!), 0));
  return frozenCopy({ divergence, loss: r.coefficient * r.temperature ** 2 * divergence,
    candidateGradient: lq.map((x, i) => r.coefficient * r.temperature * (Math.exp(x) - Math.exp(lp[i]!))) });
}

const compare = (a: string, b: string): number => a < b ? -1 : a > b ? 1 : 0;
function mergeRefs(into: Map<string, SourceRef>, values: readonly Readonly<SourceRef>[]): void {
  for (const r of values) {
    const prior = into.get(r.id);
    if (prior && prior.revision !== r.revision) fail('SOURCE_REVISION_CONFLICT');
    into.set(r.id, { id: r.id, revision: r.revision });
  }
}
const sortedRefs = (values: Map<string, SourceRef>): SourceRef[] => [...values.values()].sort((a, b) => compare(a.id, b.id));
function refs(raw: readonly Readonly<SourceRef>[]): SourceRef[] {
  if (!Array.isArray(raw) || raw.length < 1 || raw.length > 32) fail('SOURCES');
  for (const r of raw) {
    keys(r, ['id', 'revision']); text(r.id); if (r.id.length > 128) fail('SOURCES'); integer(r.revision, 1);
  }
  const byId = new Map<string, SourceRef>(); mergeRefs(byId, raw); return sortedRefs(byId);
}
function unionRefs(episodes: readonly ReplayEpisode[]): Map<string, SourceRef> {
  const union = new Map<string, SourceRef>();
  for (const e of episodes) mergeRefs(union, e.sourceRefs);
  return union; // Never flatten repeated source occurrences into an intermediate array.
}
function newRefs(union: ReadonlyMap<string, SourceRef>, values: readonly Readonly<SourceRef>[]): number {
  let added = 0;
  for (const r of values) {
    const prior = union.get(r.id);
    if (prior && prior.revision !== r.revision) fail('SOURCE_REVISION_CONFLICT');
    if (!prior) added++;
  }
  return added; // Values are already canonical unique exact refs.
}
const episodeKey = (e: Pick<ReplayEpisode, 'sourceRefs'>): string => canonical(e.sourceRefs);
function episode(raw: ReplayEpisode): ReplayEpisode {
  keys(raw, ['sourceRefs', 'timestamp', 'tokenCost', 'diversityKey', 'features', 'exampleDigest']);
  integer(raw.timestamp); integer(raw.tokenCost, 1, 1_000_000_000); text(raw.diversityKey); digest(raw.exampleDigest);
  return { sourceRefs: refs(raw.sourceRefs), timestamp: raw.timestamp, tokenCost: raw.tokenCost,
    diversityKey: raw.diversityKey, features: features(raw.features), exampleDigest: raw.exampleDigest };
}
function selectionOptions(o: ReplaySelectionOptions): void {
  keys(o, ['asOf', 'recentSince', 'tokenBudget', 'maxSourceRefs', 'oldTokenFraction', 'diversityWeight', 'tokenizerDigest', 'kl']);
  integer(o.asOf); integer(o.recentSince, 0, o.asOf); integer(o.tokenBudget, 0, 1_000_000_000);
  integer(o.maxSourceRefs, 1, 32);
  finite(o.oldTokenFraction, 0, 1); finite(o.diversityWeight, 0, 10); digest(o.tokenizerDigest); recipe(o.kl);
}
function pool(raw: readonly ReplayEpisode[], options: ReplaySelectionOptions) {
  const input = dataCopy(raw), o = dataCopy(options); selectionOptions(o);
  if (!Array.isArray(input) || input.length > LIMIT) fail('LIMIT');
  const unique = new Map<string, ReplayEpisode>(), revisions = new Map<string, SourceRef>();
  const eligibility = { inputCount: input.length, eligibleCount: 0, duplicateCount: 0, futureCount: 0 };
  for (const value of input) {
    const e = episode(value), key = episodeKey(e); mergeRefs(revisions, e.sourceRefs);
    const prior = unique.get(key);
    if (prior) {
      if (canonical(prior) !== canonical(e)) fail('DUPLICATE_CONFLICT');
      eligibility.duplicateCount++; continue;
    }
    unique.set(key, e);
  }
  const eligible = [...unique.values()].filter(e => {
    if (e.timestamp > o.asOf) { eligibility.futureCount++; return false; }
    return true; // Budget-blocked candidates stay in the eligibility/coverage denominator.
  }).sort((a, b) => compare(episodeKey(a), episodeKey(b)));
  eligibility.eligibleCount = eligible.length;
  return { eligible, eligibility, options: o };
}
function usage(episodes: readonly ReplayEpisode[], o: ReplaySelectionOptions): SleepReplayBatch['usage'] {
  const tokens = episodes.reduce((sum, e) => sum + e.tokenCost, 0), uniqueSourceRefs = unionRefs(episodes).size;
  const oldTokens = episodes.reduce((sum, e) => sum + (e.timestamp < o.recentSince ? e.tokenCost : 0), 0);
  return { tokens, oldTokens, newTokens: tokens - oldTokens, oldTokenFraction: tokens ? oldTokens / tokens : null,
    unusedTokens: o.tokenBudget - tokens, diversityKeys: new Set(episodes.map(e => e.diversityKey)).size,
    uniqueSourceRefs, unusedSourceRefs: o.maxSourceRefs - uniqueSourceRefs };
}
function budgetReason(e: Pick<ReplayEpisode, 'sourceRefs' | 'tokenCost'>, union: ReadonlyMap<string, SourceRef>,
  tokensLeft: number, refsLeft: number): ReplayBudgetExclusion['reason'] | null {
  const tokenBlocked = e.tokenCost > tokensLeft, refBlocked = newRefs(union, e.sourceRefs) > refsLeft;
  return tokenBlocked && refBlocked ? 'TOKEN_AND_SOURCE_REF_BUDGET' : tokenBlocked ? 'TOKEN_BUDGET' : refBlocked ? 'SOURCE_REF_BUDGET' : null;
}
function batchDigests(b: Pick<SleepReplayBatch, 'episodes' | 'options' | 'strategy' | 'salienceModelDigest' | 'uniformSeed' | 'eligibility' | 'unselected'>) {
  return { datasetDigest: hash(['sleep-replay-dataset', 1, b.options.tokenizerDigest, b.episodes]),
    configDigest: hash(['sleep-replay-config', 1, b.strategy, b.salienceModelDigest, b.uniformSeed, b.options, b.eligibility, b.unselected]) };
}
function makeBatch(p: ReturnType<typeof pool>, episodes: ReplayEpisode[], strategy: ReplayStrategy,
  salienceModelDigest: string | null, uniformSeed: number | null): SleepReplayBatch {
  const union = unionRefs(episodes), used = usage(episodes, p.options), selectedKeys = new Set(episodes.map(episodeKey));
  const unselected = p.eligible.filter(e => !selectedKeys.has(episodeKey(e))).map(e => {
    const reason = budgetReason(e, union, used.unusedTokens, used.unusedSourceRefs);
    if (!reason) fail('INCOMPLETE_PACKING');
    return { sourceRefs: e.sourceRefs, tokenCost: e.tokenCost, reason };
  });
  const base = { version: 1 as const, strategy, options: p.options, salienceModelDigest, uniformSeed, episodes,
    sourceRefs: sortedRefs(union), eligibility: p.eligibility, usage: used, unselected };
  return frozenCopy({ ...base, ...batchDigests(base) });
}
/** Whole-row greedy marginal utility/token under BOTH token and exact-source caps.
 * Utility = sum(salience) + diversityWeight * sum_group sqrt(sum_group salience).
 * Old and new reserve tokens AND newly introduced global refs, then borrow unused
 * capacity. A shared ref costs no extra slot, but every row pays its full tokens. */
export function selectSleepReplay(raw: readonly ReplayEpisode[], options: ReplaySelectionOptions,
  rawModel: ReplaySalienceModel): SleepReplayBatch {
  const p = pool(raw, options), m = dataCopy(rawModel); model(m);
  const remaining = new Map(p.eligible.map(e => [episodeKey(e), e]));
  const scores = new Map(p.eligible.map(e => [episodeKey(e), sigmoid(logit(vector(e.features), m))]));
  const groupQuality = new Map<string, number>(), union = new Map<string, SourceRef>(), selected: ReplayEpisode[] = [];
  const take = (allow: (e: ReplayEpisode) => boolean, tokenLimit: number, refLimit: number): number => {
    let tokens = 0, addedRefs = 0;
    while (true) {
      let best: ReplayEpisode | undefined, bestDensity = -Infinity;
      for (const [key, e] of remaining) {
        if (!allow(e) || budgetReason(e, union, tokenLimit - tokens, refLimit - addedRefs)) continue;
        const score = scores.get(key)!, q = groupQuality.get(e.diversityKey) ?? 0;
        const gain = score + p.options.diversityWeight * (Math.sqrt(q + score) - Math.sqrt(q));
        const density = gain / e.tokenCost;
        if (density > bestDensity) { best = e; bestDensity = density; }
      }
      if (!best) return tokens;
      const key = episodeKey(best); addedRefs += newRefs(union, best.sourceRefs); mergeRefs(union, best.sourceRefs);
      selected.push(best); remaining.delete(key); tokens += best.tokenCost;
      groupQuality.set(best.diversityKey, (groupQuality.get(best.diversityKey) ?? 0) + scores.get(key)!);
    }
  };
  const oldTokens = Math.floor(p.options.tokenBudget * p.options.oldTokenFraction);
  const oldRefs = Math.floor(p.options.maxSourceRefs * p.options.oldTokenFraction);
  const oldUsed = take(e => e.timestamp < p.options.recentSince, oldTokens, oldRefs);
  const newUsed = take(e => e.timestamp >= p.options.recentSince, p.options.tokenBudget - oldTokens, p.options.maxSourceRefs - oldRefs);
  take(() => true, p.options.tokenBudget - oldUsed - newUsed, p.options.maxSourceRefs - union.size);
  return makeBatch(p, selected, 'SALIENCE_DIVERSITY', hash(m), null);
}
function ranked(p: ReturnType<typeof pool>, order: ReplayEpisode[], strategy: 'UNIFORM' | 'RECENT_ONLY', seed: number | null): SleepReplayBatch {
  const selected: ReplayEpisode[] = [], union = new Map<string, SourceRef>(); let used = 0;
  for (const e of order) if (!budgetReason(e, union, p.options.tokenBudget - used, p.options.maxSourceRefs - union.size)) {
    selected.push(e); used += e.tokenCost; mergeRefs(union, e.sourceRefs);
  }
  return makeBatch(p, selected, strategy, null, seed);
}
/** Seeded uniform random ordering without replacement, then joint budget packing.
 * Exact native refs are part of the rank; a seed alone does not freeze native UUIDs. */
export function selectUniformReplay(raw: readonly ReplayEpisode[], options: ReplaySelectionOptions, seed: number): SleepReplayBatch {
  integer(seed, 0, 0xffff_ffff); const p = pool(raw, options);
  const ranks = new Map(p.eligible.map(e => [episodeKey(e), hash(['replay-uniform', seed, e.sourceRefs])]));
  const order = [...p.eligible].sort((a, b) => compare(ranks.get(episodeKey(a))!, ranks.get(episodeKey(b))!) ||
    compare(episodeKey(a), episodeKey(b)));
  return ranked(p, order, 'UNIFORM', seed);
}
/** Newest-first baseline; same eligibility and both budgets, without old/new quotas. */
export function selectRecentReplay(raw: readonly ReplayEpisode[], options: ReplaySelectionOptions): SleepReplayBatch {
  const p = pool(raw, options);
  return ranked(p, [...p.eligible].sort((a, b) => b.timestamp - a.timestamp || compare(episodeKey(a), episodeKey(b))), 'RECENT_ONLY', null);
}

/** Equality binding, NOT admission or a job constructor. Recount both budgets;
 * preserve the original Job/lease and ordered refs for native prepare/run checks. */
export function bindSleepReplayTraining(raw: SleepReplayBatch, input: PrepareTrainingInput): PrepareTrainingInput {
  const b = dataCopy(raw), context = dataCopy(input);
  keys(b, ['version', 'strategy', 'options', 'salienceModelDigest', 'uniformSeed', 'episodes', 'sourceRefs',
    'eligibility', 'usage', 'unselected', 'datasetDigest', 'configDigest']);
  if (b.version !== 1 || !['SALIENCE_DIVERSITY', 'UNIFORM', 'RECENT_ONLY'].includes(b.strategy)) fail('BATCH');
  selectionOptions(b.options);
  if (b.strategy === 'SALIENCE_DIVERSITY') { if (b.salienceModelDigest === null) fail('MODEL'); digest(b.salienceModelDigest); }
  else if (b.salienceModelDigest !== null) fail('MODEL');
  if (b.strategy === 'UNIFORM') { if (b.uniformSeed === null) fail('INPUT'); integer(b.uniformSeed, 0, 0xffff_ffff); }
  else if (b.uniformSeed !== null) fail('INPUT');
  const selected = pool(b.episodes, b.options);
  if (!b.episodes.length || selected.eligibility.eligibleCount !== b.episodes.length ||
    selected.eligibility.duplicateCount !== 0 || canonical(b.episodes.map(episode)) !== canonical(b.episodes)) fail('BATCH');
  const union = unionRefs(b.episodes), all = sortedRefs(union), counted = usage(b.episodes, b.options);
  if (union.size > b.options.maxSourceRefs) fail('SOURCE_BUDGET');
  if (canonical(all) !== canonical(b.sourceRefs)) fail('SOURCES');
  if (counted.tokens > b.options.tokenBudget || canonical(counted) !== canonical(b.usage)) fail('BUDGET');
  keys(b.eligibility, ['inputCount', 'eligibleCount', 'duplicateCount', 'futureCount']);
  for (const count of Object.values(b.eligibility)) integer(count, 0, LIMIT);
  if (!Array.isArray(b.unselected) || b.unselected.length > LIMIT) fail('BATCH');
  const identities = new Set(b.episodes.map(episodeKey)), revisions = new Map(union);
  for (const e of b.unselected) {
    keys(e, ['sourceRefs', 'tokenCost', 'reason']); integer(e.tokenCost, 1, 1_000_000_000);
    if (canonical(refs(e.sourceRefs)) !== canonical(e.sourceRefs)) fail('SOURCES');
    mergeRefs(revisions, e.sourceRefs);
    const key = episodeKey(e);
    if (identities.has(key) || !e.reason || e.reason !== budgetReason(e, union, counted.unusedTokens, counted.unusedSourceRefs)) fail('BATCH');
    identities.add(key);
  }
  const c = b.eligibility;
  if (c.eligibleCount !== identities.size || c.inputCount !== c.eligibleCount + c.duplicateCount + c.futureCount) fail('BATCH');
  const expected = batchDigests(b);
  if (expected.datasetDigest !== b.datasetDigest || expected.configDigest !== b.configDigest ||
    context.datasetDigest !== expected.datasetDigest || context.configDigest !== expected.configDigest ||
    context.tokenizerDigest !== b.options.tokenizerDigest) fail('TRAINING_DIGEST_BINDING');
  if (context.executionMode !== 'SYNTHETIC_FIXTURE' || context.inputVersion.operation !== 'ACTIVATE' ||
    trainingArtifactVersionDigest(context.inputVersion.target) !== b.options.kl.referenceVersionDigest) fail('KL_VERSION');
  const original = context.job.sourceRefs, canonicalJob = refs(original);
  if (original.length !== canonicalJob.length || canonical(canonicalJob) !== canonical(all)) fail('JOB_SOURCES');
  return frozenCopy(context) as PrepareTrainingInput;
}
