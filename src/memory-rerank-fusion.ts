/** Pure offline candidate-level fusion. Labels never enter feature extraction. */
export const FUSION_FEATURES = ['bias', 'rawZ', 'contextZ', 'denseZ', 'reciprocalLexical',
  'currentDelta', 'historicalDelta', 'negationDelta', 'crossLanguageDelta',
  'currentAge', 'currentFromKnown', 'currentToKnown', 'currentBeforeFrom', 'currentAfterTo',
  'historicalAge', 'historicalFromKnown', 'historicalToKnown', 'historicalBeforeFrom', 'historicalAfterTo'] as const;
export const FUSION_ABLATIONS = ['FULL', 'BASE_ONLY', 'NO_TIME', 'NO_RETRIEVAL'] as const;
export type FusionAblation = typeof FUSION_ABLATIONS[number];
export const FUSION_RECIPE = { epochs: 200, learningRate: 0.05, l2: 0.001, maxNegativesPerQuery: 32 } as const;
export const FUSION_THRESHOLDS = { minimumAnswerableCoverage: 0.85, minimumNoAnswerRejection: 0.9, maximumWrongTopRate: 0.1 } as const;
export type FusionCandidate = Readonly<{ memoryId: string; statement: string; language: string; createdAtMs: number;
  validFromDay: number | null; validToDay: number | null; rawLogit: number; contextLogit: number;
  denseScore: number; lexicalRank: number | null; rrf: number }>;
export type FusionQuery = Readonly<{ queryId: string; text: string; language: string; snapshotAsOfMs: number;
  referenceDay: number; candidates: readonly FusionCandidate[] }>;
export type FusionExample = FusionQuery & Readonly<{ familyId: string; partition: 'fit' | 'calibration'; relevantMemoryIds: readonly string[] }>;
export type FusionNormalization = Readonly<{ count: number; mean: readonly number[]; scale: readonly number[] }>;
export type FusionModel = Readonly<{ format: 'memory-rerank-fusion-head-v1'; scoreDomain: 'LINEAR_LOGIT';
  features: readonly string[]; ablation: FusionAblation; recipe: typeof FUSION_RECIPE;
  normalization: FusionNormalization; coefficients: readonly number[] }>;
export type FusionTrainingRow = Readonly<{ queryId: string; memoryId: string; ordinal: number; features: readonly number[]; target: 0 | 1; weight: number }>;
function check(value: unknown, code: string): asserts value { if (!value) throw new Error('MEMORY_FUSION_' + code); }
const finite = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n);
const normalize = (text: string) => text.normalize('NFKC').toLowerCase().replace(/[’‘]/gu, "'");
const current = /现在|目前|最近|最新|当前|今天|現在|今|\b(?:now|current|currently|latest|recent|recently|today)\b/u;
const historical = /当时|那次|之前|此前|后来|过去|当時|以前|その時|\b(?:before|after|was|were|previous|previously|formerly|historical)\b/u;
const negation = /不|没|未|无|沒有|没有|ない|ではない|ません|\b(?:no|not|never|without)\b|\b[a-z]+n't\b/u;
const knownLanguage = (s: string) => ['zh', 'en', 'ja'].includes(s);
export function fusionCues(query: Pick<FusionQuery, 'text' | 'language'>, candidate: Pick<FusionCandidate, 'statement' | 'language'>) {
  const text = normalize(query.text), statement = normalize(candidate.statement);
  return [Number(current.test(text)), Number(historical.test(text)), Number(negation.test(text) || negation.test(statement)),
    Number(knownLanguage(query.language) && knownLanguage(candidate.language) && query.language !== candidate.language)] as const;
}
export function fusionMask(ablation: FusionAblation): readonly boolean[] {
  check(FUSION_ABLATIONS.includes(ablation), 'ABLATION');
  return FUSION_FEATURES.map((_, i) => ablation === 'BASE_ONLY' ? i <= 4
    : ablation === 'NO_TIME' ? i < 9 : ablation === 'NO_RETRIEVAL' ? i !== 3 && i !== 4 : true);
}
function validateQuery(query: FusionQuery): void {
  check(typeof query.queryId === 'string' && typeof query.text === 'string' && typeof query.language === 'string'
    && finite(query.snapshotAsOfMs) && finite(query.referenceDay) && Array.isArray(query.candidates), 'QUERY');
  const seen = new Set<string>();
  for (const c of query.candidates) {
    check(typeof c.memoryId === 'string' && !seen.has(c.memoryId) && typeof c.statement === 'string' && typeof c.language === 'string'
      && [c.createdAtMs, c.rawLogit, c.contextLogit, c.denseScore, c.rrf].every(finite) && c.rrf >= 0
      && (c.lexicalRank === null || (Number.isSafeInteger(c.lexicalRank) && c.lexicalRank > 0))
      && (c.validFromDay === null || finite(c.validFromDay)) && (c.validToDay === null || finite(c.validToDay)), 'CANDIDATE');
    seen.add(c.memoryId);
  }
}
function validateExamples(examples: readonly FusionExample[]): void {
  const seen = new Set<string>(), families = new Map<string, string>();
  for (const row of examples) {
    validateQuery(row);
    check(!seen.has(row.queryId) && typeof row.familyId === 'string' && row.familyId.length > 0
      && ['fit', 'calibration'].includes(row.partition) && Array.isArray(row.relevantMemoryIds)
      && row.relevantMemoryIds.every(id => typeof id === 'string') && new Set(row.relevantMemoryIds).size === row.relevantMemoryIds.length, 'LABELS');
    check(!families.has(row.familyId) || families.get(row.familyId) === row.partition, 'FAMILY_LEAKAGE');
    families.set(row.familyId, row.partition); seen.add(row.queryId);
  }
}
const base = (candidate: FusionCandidate) => [candidate.rawLogit, candidate.contextLogit, candidate.denseScore];
/** Population moments over all training candidates BEFORE label-dependent sampling. */
export function fusionNormalization(examples: readonly FusionExample[]): FusionNormalization | null {
  const mean = [0, 0, 0], sumSquares = [0, 0, 0]; let count = 0;
  for (const row of examples.filter(row => row.partition === 'fit')) for (const candidate of row.candidates) {
    count++;
    base(candidate).forEach((value, i) => {
      const delta = value - mean[i]!; mean[i] = mean[i]! + delta / count;
      sumSquares[i] = sumSquares[i]! + delta * (value - mean[i]!);
    });
  }
  if (count === 0) return null;
  const scale = sumSquares.map(value => value === 0 ? 1 : Math.sqrt(Math.max(0, value / count)));
  check([...mean, ...scale].every(finite) && scale.every(value => value > 0), 'NORMALIZATION');
  return { count, mean, scale };
}
const distance = (days: number) => Math.log1p(Math.min(36525, Math.max(0, days))) / Math.log1p(36525);
export function fusionFeatures(query: FusionQuery, candidate: FusionCandidate, stats: FusionNormalization): readonly number[] {
  const [r, c, d] = base(candidate).map((value, i) => (value - stats.mean[i]!) / stats.scale[i]!);
  const [C, H, N, X] = fusionCues(query, candidate), delta = c! - r!;
  const t = [-distance((query.snapshotAsOfMs - candidate.createdAtMs) / 86400000),
    Number(candidate.validFromDay !== null), Number(candidate.validToDay !== null),
    candidate.validFromDay === null ? 0 : distance(candidate.validFromDay - query.referenceDay),
    candidate.validToDay === null ? 0 : distance(query.referenceDay - candidate.validToDay)];
  const features = [1, r!, c!, d!, candidate.lexicalRank === null ? 0 : 1 / (60 + candidate.lexicalRank),
    C * delta, H * delta, N * delta, X * delta, ...t.map(value => C * value), ...t.map(value => H * value)];
  check(features.length === FUSION_FEATURES.length && features.every(finite), 'FEATURES'); return features;
}
/** Query total weight is one, including single-class queries; empty queries stay in the denominator. */
export function fusionTrainingRows(examples: readonly FusionExample[], stats: FusionNormalization): readonly FusionTrainingRow[] {
  return examples.filter(row => row.partition === 'fit').flatMap(query => {
    const relevant = new Set(query.relevantMemoryIds);
    const candidates = query.candidates.map((candidate, ordinal) => ({ candidate, ordinal }));
    const positives = candidates.filter(row => relevant.has(row.candidate.memoryId));
    const negatives = candidates.filter(row => !relevant.has(row.candidate.memoryId)).sort((a, b) =>
      (b.candidate.rawLogit / 2 + b.candidate.contextLogit / 2) - (a.candidate.rawLogit / 2 + a.candidate.contextLogit / 2)
      || a.ordinal - b.ordinal).slice(0, FUSION_RECIPE.maxNegativesPerQuery);
    return [...positives, ...negatives].map(({ candidate, ordinal }): FusionTrainingRow => {
      const positive = relevant.has(candidate.memoryId), count = positive ? positives.length : negatives.length;
      return { queryId: query.queryId, memoryId: candidate.memoryId, ordinal,
        features: fusionFeatures(query, candidate, stats), target: positive ? 1 : 0,
        weight: (positives.length && negatives.length ? 0.5 : 1) / count };
    });
  });
}
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, value, i) => sum + value * b[i]!, 0);
/** Stable BCE, averaged over all fit queries, plus lambda*sum(non-bias w^2). */
export function fusionObjective(coefficients: readonly number[], training: readonly FusionTrainingRow[], queryCount: number, ablation: FusionAblation) {
  const mask = fusionMask(ablation), gradient = new Array<number>(FUSION_FEATURES.length).fill(0);
  check(coefficients.length === mask.length && coefficients.every(finite) && Number.isSafeInteger(queryCount) && queryCount > 0, 'OBJECTIVE');
  const active = coefficients.map((value, i) => mask[i] ? value : 0); let loss = 0;
  for (const row of training) {
    const score = dot(active, row.features), weight = row.weight / queryCount;
    const probability = score >= 0 ? 1 / (1 + Math.exp(-score)) : Math.exp(score) / (1 + Math.exp(score));
    loss += weight * (Math.max(score, 0) - score * row.target + Math.log1p(Math.exp(-Math.abs(score))));
    for (let i = 0; i < gradient.length; i++) if (mask[i]) gradient[i] = gradient[i]! + weight * (probability - row.target) * row.features[i]!;
  }
  for (let i = 1; i < active.length; i++) if (mask[i]) {
    loss += FUSION_RECIPE.l2 * active[i]! ** 2; gradient[i] = gradient[i]! + 2 * FUSION_RECIPE.l2 * active[i]!;
  }
  check(finite(loss) && gradient.every(finite), 'NUMERICS'); return { loss, gradient };
}
function fitHead(examples: readonly FusionExample[], ablation: FusionAblation) {
  const fit = examples.filter(row => row.partition === 'fit'), normalization = fusionNormalization(fit);
  const counts = { queries: fit.length, families: new Set(fit.map(row => row.familyId)).size,
    candidates: fit.reduce((n, row) => n + row.candidates.length, 0), emptyQueries: fit.filter(row => !row.candidates.length).length,
    answerable: fit.filter(row => row.relevantMemoryIds.length).length,
    missingRelevantCandidate: fit.filter(row => row.relevantMemoryIds.length && !row.candidates.some(c => row.relevantMemoryIds.includes(c.memoryId))).length };
  if (!normalization) return { model: null, report: { ...counts, status: 'INSUFFICIENT_FIT' as const, optimizerSteps: 0, sampledCandidates: 0, loss: null } };
  const training = fusionTrainingRows(fit, normalization), mask = fusionMask(ablation);
  let coefficients = new Array<number>(FUSION_FEATURES.length).fill(0);
  for (let step = 0; step < FUSION_RECIPE.epochs; step++) {
    const { gradient } = fusionObjective(coefficients, training, fit.length, ablation);
    coefficients = coefficients.map((value, i) => mask[i] ? value - FUSION_RECIPE.learningRate * gradient[i]! : 0);
  }
  const model: FusionModel = { format: 'memory-rerank-fusion-head-v1', scoreDomain: 'LINEAR_LOGIT',
    features: [...FUSION_FEATURES], ablation, recipe: { ...FUSION_RECIPE }, normalization, coefficients };
  return { model, report: { ...counts, status: 'FITTED' as const, optimizerSteps: FUSION_RECIPE.epochs,
    sampledCandidates: training.length, loss: fusionObjective(coefficients, training, fit.length, ablation).loss } };
}
function exact(value: unknown, keys: readonly string[]): Record<string, unknown> {
  check(value !== null && typeof value === 'object' && !Array.isArray(value)
    && Object.keys(value).length === keys.length && keys.every(key => Object.hasOwn(value, key)), 'MODEL_FIELDS');
  return value as Record<string, unknown>;
}
export function checkedFusionModel(raw: unknown): FusionModel {
  const value = exact(raw, ['format', 'scoreDomain', 'features', 'ablation', 'recipe', 'normalization', 'coefficients']);
  check(value.format === 'memory-rerank-fusion-head-v1' && value.scoreDomain === 'LINEAR_LOGIT'
    && JSON.stringify(value.features) === JSON.stringify(FUSION_FEATURES), 'MODEL_SCHEMA');
  const mask = fusionMask(value.ablation as FusionAblation), recipe = exact(value.recipe, Object.keys(FUSION_RECIPE));
  check(Object.entries(FUSION_RECIPE).every(([key, expected]) => recipe[key] === expected), 'MODEL_RECIPE');
  const stats = exact(value.normalization, ['count', 'mean', 'scale']);
  check(Number.isSafeInteger(stats.count) && (stats.count as number) > 0
    && Array.isArray(stats.mean) && stats.mean.length === 3 && stats.mean.every(finite)
    && Array.isArray(stats.scale) && stats.scale.length === 3 && stats.scale.every(n => finite(n) && n > 0), 'MODEL_NORMALIZATION');
  check(Array.isArray(value.coefficients) && value.coefficients.length === mask.length
    && value.coefficients.every((n, i) => finite(n) && (mask[i] || n === 0)), 'MODEL_COEFFICIENTS');
  return raw as FusionModel;
}
export function rankFusionQuery(query: FusionQuery, rawModel: FusionModel) {
  validateQuery(query); const model = checkedFusionModel(rawModel);
  const ordered = query.candidates.map((candidate, ordinal) => ({ memoryId: candidate.memoryId, ordinal, rrf: candidate.rrf,
    score: dot(model.coefficients, fusionFeatures(query, candidate, model.normalization)) }));
  check(ordered.every(row => finite(row.score)), 'NUMERICS');
  ordered.sort((a, b) => b.score - a.score || b.rrf - a.rrf || a.ordinal - b.ordinal);
  const gap = ordered.length > 1 ? ordered[0]!.score - ordered[1]!.score : 0; check(finite(gap), 'NUMERICS');
  return { queryId: query.queryId, candidateCount: query.candidates.length, top: ordered[0]?.score ?? null, gap, ordered };
}
export function fitMemoryRerankFusion(examples: readonly FusionExample[], ablation: FusionAblation) {
  fusionMask(ablation); validateExamples(examples);
  const fit = examples.filter(row => row.partition === 'fit'), full = fitHead(fit, ablation);
  const families = [...new Set(fit.map(row => row.familyId))].sort(), assignments = new Map(families.map((family, i) => [family, i % 3]));
  const folds = [0, 1, 2].map(fold => {
    const train = fit.filter(row => assignments.get(row.familyId) !== fold), held = fit.filter(row => assignments.get(row.familyId) === fold);
    const fitted = fitHead(train, ablation);
    const status = families.length < 3 ? 'INSUFFICIENT_FAMILIES' : held.length === 0 ? 'EMPTY_FOLD' : fitted.model === null ? 'INSUFFICIENT_FIT' : 'COMPLETE';
    return { fold, status, trainFamilies: [...new Set(train.map(row => row.familyId))].sort(),
      heldFamilies: [...new Set(held.map(row => row.familyId))].sort(), training: fitted.report,
      normalization: fitted.model?.normalization ?? null, model: fitted.model };
  });
  const rows = fit.map(row => {
    const fold = assignments.get(row.familyId)!, trained = folds[fold]!;
    // Insufficient family coverage is explicitly not reported as valid OOF.
    const ranking = trained.status === 'COMPLETE' && trained.model ? rankFusionQuery(row, trained.model) : null;
    return { queryId: row.queryId, familyId: row.familyId, fold, status: trained.status,
      answerable: row.relevantMemoryIds.length > 0, candidateCount: row.candidates.length,
      missingRelevantCandidate: row.relevantMemoryIds.length > 0 && !row.candidates.some(c => row.relevantMemoryIds.includes(c.memoryId)),
      top: ranking?.top ?? null, gap: ranking?.gap ?? 0, ordered: ranking?.ordered ?? [],
      correct: ranking !== null && ranking.ordered.length > 0 && row.relevantMemoryIds.includes(ranking.ordered[0]!.memoryId) };
  });
  return { ...full, oof: { status: folds.every(row => row.status === 'COMPLETE') ? 'COMPLETE' : 'INSUFFICIENT_OOF',
    folds: folds.map(({ model: _model, ...report }) => report), rows } };
}
