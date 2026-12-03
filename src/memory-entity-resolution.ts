import { createHash } from 'node:crypto';

export const FACT_EMBEDDING = Object.freeze({
  modelId: 'intfloat/multilingual-e5-small', revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', dimensions: 384,
});
export const SYNTHETIC_FACT_EMBEDDING = Object.freeze({ modelId: 'synthetic-concept-mechanism', revision: 'synthetic-v1' });
export type VectorMode = 'E5' | 'SYNTHETIC_TEST_ONLY';
export type PassageVector = Readonly<{
  id: string; kind: 'atom' | 'mention'; textSha256: string; modelId: string; modelRevision: string;
  provenance: 'NATIVE_E5' | 'CALLER_DECLARED_FRESH_E5' | 'SYNTHETIC_TEST_ONLY'; embedding384: readonly number[];
}>;
export const conceptTextHash = (text: string): string => createHash('sha256').update(text, 'utf8').digest('hex');
export function overlapCheck(condition: unknown, reason: string): asserts condition {
  if (!condition) throw new Error('FACT_CONCEPT_' + reason);
}
export function freezeOverlap<T>(value: T): T {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) freezeOverlap(child);
    Object.freeze(value);
  }
  return value;
}
export const normalizeEntityLabel = (text: string): string => text.normalize('NFKC').toLowerCase().trim();
export function capturePassageVector(input: PassageVector, id: string, kind: PassageVector['kind'],
  text: string, mode: VectorMode): PassageVector {
  const v = structuredClone(input);
  const expected = mode === 'E5' ? FACT_EMBEDDING : SYNTHETIC_FACT_EMBEDDING;
  overlapCheck(v.id === id && v.kind === kind && v.textSha256 === conceptTextHash(text)
    && v.modelId === expected.modelId && v.modelRevision === expected.revision
    && (mode === 'E5' ? ['NATIVE_E5', 'CALLER_DECLARED_FRESH_E5'].includes(v.provenance)
      : v.provenance === 'SYNTHETIC_TEST_ONLY'), 'VECTOR_BINDING');
  overlapCheck(Array.isArray(v.embedding384) && v.embedding384.length === 384
    && v.embedding384.every(n => typeof n === 'number' && Number.isFinite(n))
    && Math.abs(Math.hypot(...v.embedding384) - 1) <= 1e-5, 'VECTOR_INVALID');
  return freezeOverlap(v);
}

export type EntityMentionPoint = Readonly<{
  id: string; surface: string; context: string; start: number; end: number;
  kind: 'named' | 'description' | 'pronoun'; entityType: string; canonical: string | null;
  identity: Readonly<{ namespace: string; value: string; span: readonly [number, number] }> | null; unresolved: boolean; vector: PassageVector;
}>;
export const ENTITY_PAIR_FEATURES = Object.freeze([
  'contextCosine01', 'canonicalEqual', 'surfaceBigramJaccard', 'residualContextBigramJaccard', 'groundedIdentityEqual',
] as const);
export const ENTITY_LIMITS = Object.freeze({ mentions: 8192, neighbors: 8, edges: 65536,
  fitPairs: 4096, calibrationPairs: 4096, iterations: 400, learningRate: .1, l2: .01, precision: .98, minimumTp: 2 });
export type EntityTrainingPair = Readonly<{ family: string; left: EntityMentionPoint; right: EntityMentionPoint; sameEntity: boolean }>;
type LegacyEntityPairScorer = Readonly<{
  version: 1; mode: VectorMode; status: 'CALIBRATED' | 'LOCAL_UNCALIBRATED';
  features: typeof ENTITY_PAIR_FEATURES; coefficients: readonly number[]; threshold: number | null;
  fitDigest: string; calibrationDigest: string;
  counts: Readonly<{ fit: number; calibration: number; tp: number; fp: number; fn: number }>;
}>;
const issuedScorers = new WeakSet<object>();
function point(input: EntityMentionPoint, mode: VectorMode): EntityMentionPoint {
  const p = structuredClone(input);
  overlapCheck(typeof p.id === 'string' && p.id.length > 0
    && typeof p.context === 'string' && p.context.length <= 32768 && p.context.length > 0
    && typeof p.surface === 'string' && p.surface.length > 0
    && Number.isSafeInteger(p.start) && Number.isSafeInteger(p.end) && p.start >= 0 && p.end > p.start
    && p.end <= p.context.length && p.context.slice(p.start, p.end) === p.surface
    && ['named', 'description', 'pronoun'].includes(p.kind)
    && typeof p.entityType === 'string' && p.entityType.trim().length > 0
    && (p.canonical === null || typeof p.canonical === 'string') && typeof p.unresolved === 'boolean', 'ENTITY_POINT');
  if (p.identity !== null) overlapCheck(typeof p.identity.namespace === 'string' && p.identity.namespace.length > 0
    && typeof p.identity.value === 'string' && p.identity.value.length > 0
    && Array.isArray(p.identity.span) && p.identity.span.length === 2 && p.identity.span.every(Number.isSafeInteger)
    && p.identity.span[0] >= 0 && p.identity.span[1] > p.identity.span[0] && p.identity.span[1] <= p.context.length
    && normalizeEntityLabel(p.context.slice(...p.identity.span)).includes(normalizeEntityLabel(p.identity.value))
    && !['name', 'surface', 'canonical'].includes(normalizeEntityLabel(p.identity.namespace))
    && normalizeEntityLabel(p.identity.value) !== normalizeEntityLabel(p.surface)
    && normalizeEntityLabel(p.identity.value) !== normalizeEntityLabel(p.canonical ?? ''), 'ENTITY_IDENTITY');
  return freezeOverlap({ ...p, vector: capturePassageVector(p.vector, p.id, 'mention', p.context, mode) });
}
function cosine(a: readonly number[], b: readonly number[]): number {
  return Math.max(-1, Math.min(1, a.reduce((sum, x, i) => sum + x * b[i]!, 0)));
}
function bigrams(text: string): Set<string> {
  const chars = [...normalizeEntityLabel(text)];
  return new Set(chars.length < 2 ? chars : chars.slice(1).map((char, i) => chars[i]! + char));
}
function jaccard(a: string, b: string): number {
  const aa = bigrams(a), bb = bigrams(b), union = new Set([...aa, ...bb]);
  return union.size ? [...aa].filter(item => bb.has(item)).length / union.size : 0;
}
const residual = (p: EntityMentionPoint): string => normalizeEntityLabel(p.context.slice(0, p.start) + p.context.slice(p.end));
const sameKey = (a: EntityMentionPoint, b: EntityMentionPoint): boolean => a.identity !== null && b.identity !== null
  && normalizeEntityLabel(a.identity.namespace) === normalizeEntityLabel(b.identity.namespace)
  && normalizeEntityLabel(a.identity.value) === normalizeEntityLabel(b.identity.value);
function eligible(a: EntityMentionPoint, b: EntityMentionPoint): boolean {
  if (a.unresolved || b.unresolved || a.kind === 'pronoun' || b.kind === 'pronoun'
    || normalizeEntityLabel(a.entityType) !== normalizeEntityLabel(b.entityType)) return false;
  if (a.identity && b.identity && normalizeEntityLabel(a.identity.namespace) === normalizeEntityLabel(b.identity.namespace)
    && normalizeEntityLabel(a.identity.value) !== normalizeEntityLabel(b.identity.value)) return false;
  return sameKey(a, b) || (cosine(a.vector.embedding384, b.vector.embedding384) >= .75
    && [...residual(a)].length >= 2 && [...residual(b)].length >= 2);
}
function features(a: EntityMentionPoint, b: EntityMentionPoint): number[] {
  return [(1 + cosine(a.vector.embedding384, b.vector.embedding384)) / 2,
    a.canonical !== null && b.canonical !== null && normalizeEntityLabel(a.canonical).length > 0
      && normalizeEntityLabel(a.canonical) === normalizeEntityLabel(b.canonical) ? 1 : 0,
    jaccard(a.surface, b.surface), jaccard(residual(a), residual(b)), sameKey(a, b) ? 1 : 0];
}
const sigmoid = (n: number): number => 1 / (1 + Math.exp(-Math.max(-40, Math.min(40, n))));
const predict = (weights: readonly number[], values: readonly number[]): number =>
  sigmoid(weights[0]! + values.reduce((sum, n, i) => sum + n * weights[i + 1]!, 0));
function scorer(input: EntityPairScorer | null | undefined, mode: VectorMode): EntityPairScorer | null {
  if (!input) return null;
  overlapCheck(issuedScorers.has(input) && input.mode === mode, 'ENTITY_SCORER_BINDING');
  return input;
}

/** Explicit pair labels and disjoint development families. This is fitting, not quality acceptance. */
export function fitEntityPairScorer(input: Readonly<{
  mode: VectorMode; fit: readonly EntityTrainingPair[]; calibration: readonly EntityTrainingPair[];
  algorithm?: 'anchored-diagonal-v1'; metric?: 'fitted' | 'identity-ablation';
}>): EntityPairScorer {
  if (Object.hasOwn(input, 'algorithm')) {
    overlapCheck(input.algorithm === 'anchored-diagonal-v1', 'ENTITY_ALGORITHM');
    return fitAnchoredEntityScorer(input);
  }
  overlapCheck(!Object.hasOwn(input, 'metric'), 'ENTITY_ALGORITHM');
  const capture = (pairs: readonly EntityTrainingPair[], max: number) => {
    overlapCheck(Array.isArray(pairs) && pairs.length <= max, 'PAIR_CAP');
    return pairs.map(p => {
      overlapCheck(typeof p.family === 'string' && p.family.length > 0 && typeof p.sameEntity === 'boolean', 'PAIR_LABEL');
      const left = point(p.left, input.mode), right = point(p.right, input.mode);
      return { family: p.family, left, right, y: p.sameEntity ? 1 : 0, x: features(left, right), eligible: eligible(left, right) };
    });
  };
  const fit = capture(input.fit, ENTITY_LIMITS.fitPairs), cal = capture(input.calibration, ENTITY_LIMITS.calibrationPairs);
  overlapCheck(!cal.some(p => new Set(fit.map(q => q.family)).has(p.family)), 'FAMILY_LEAK');
  const w = Array<number>(6).fill(0), pos = fit.filter(p => p.y === 1).length, neg = fit.length - pos;
  const ready = pos > 0 && neg > 0 && cal.some(p => p.y === 1) && cal.some(p => p.y === 0);
  if (ready) for (let iteration = 0; iteration < ENTITY_LIMITS.iterations; iteration++) {
    const g = Array<number>(6).fill(0);
    for (const p of fit) {
      const error = (predict(w, p.x) - p.y) / (2 * (p.y ? pos : neg));
      g[0] = g[0]! + error;
      for (let i = 0; i < 5; i++) g[i + 1] = g[i + 1]! + error * p.x[i]!;
    }
    w[0] = w[0]! - ENTITY_LIMITS.learningRate * g[0]!;
    for (let i = 1; i < 6; i++) w[i] = Math.max(0,
      w[i]! - ENTITY_LIMITS.learningRate * (g[i]! + ENTITY_LIMITS.l2 * w[i]!));
  }
  let best: { threshold: number; tp: number; fp: number; fn: number; precision: number; recall: number } | null = null;
  const scored = cal.map(p => ({ ...p, score: predict(w, p.x) }));
  if (ready) for (const threshold of [...new Set(scored.filter(p => p.eligible).map(p => p.score))].sort((a, b) => b - a)) {
    let tp = 0, fp = 0, fn = 0;
    for (const p of scored) {
      const accepted = p.eligible && p.score >= threshold;
      if (accepted && p.y === 1) tp++;
      else { if (accepted) fp++; if (p.y === 1) fn++; }
    }
    const precision = tp / (tp + fp || 1), recall = tp / (tp + fn || 1);
    if (precision < ENTITY_LIMITS.precision || tp < ENTITY_LIMITS.minimumTp) continue;
    if (!best || recall > best.recall || (recall === best.recall && (precision > best.precision
      || (precision === best.precision && threshold > best.threshold)))) best = { threshold, tp, fp, fn, precision, recall };
  }
  const result: EntityPairScorer = freezeOverlap({ version: 1, mode: input.mode,
    status: best ? 'CALIBRATED' : 'LOCAL_UNCALIBRATED', features: ENTITY_PAIR_FEATURES, coefficients: w,
    threshold: best?.threshold ?? null, fitDigest: conceptTextHash(JSON.stringify(fit)),
    calibrationDigest: conceptTextHash(JSON.stringify(cal)), counts: { fit: fit.length, calibration: cal.length,
      tp: best?.tp ?? 0, fp: best?.fp ?? 0, fn: best?.fn ?? cal.filter(p => p.y === 1).length } });
  issuedScorers.add(result); return result;
}

export type EntityResolution = Readonly<{
  status: 'COMPLETE' | 'INCOMPLETE'; reason: string | null; semanticStatus: EntityPairScorer['status'];
  coverage: 'TOP8_COMPLETE_LINK_NOT_GLOBAL' | 'ANCHORED_MULTI_FRAGMENT'; candidateLimited: boolean; candidateEdges: number;
  assignments: readonly Readonly<{ mentionId: string; entityId: string; resolution: 'RESOLVED' | 'LOCAL' }>[];
}>;
/** Candidate-limited, conservative complete-link clustering. No source/root metadata is accepted. */
export function resolveMemoryEntities(input: Readonly<{
  mentions: readonly EntityMentionPoint[]; mode: VectorMode; scorer?: EntityPairScorer | null;
}>): EntityResolution {
  const policy = scorer(input.scorer, input.mode), points = input.mentions.map(p => point(p, input.mode))
    .sort((a, b) => a.id.localeCompare(b.id, 'en'));
  overlapCheck(new Set(points.map(p => p.id)).size === points.length, 'DUPLICATE_MENTION');
  if (policy?.version === 2) return resolveAnchoredEntities(points, policy);
  const local = (reason: string | null): EntityResolution => freezeOverlap({ status: reason ? 'INCOMPLETE' : 'COMPLETE',
    reason, semanticStatus: policy?.status ?? 'LOCAL_UNCALIBRATED', coverage: 'TOP8_COMPLETE_LINK_NOT_GLOBAL',
    candidateLimited: false, candidateEdges: 0, assignments: points.map(p => ({
      mentionId: p.id, entityId: 'entity:' + conceptTextHash(JSON.stringify([p.id])), resolution: 'LOCAL' })) });
  if (points.length > ENTITY_LIMITS.mentions) return local('MENTION_CAP');
  if (!policy || policy.threshold === null) return local(null);
  const near: { index: number; score: number }[][] = points.map(() => []);
  const insert = (a: number, b: number, score: number): void => {
    const list = near[a]!; list.push({ index: b, score });
    list.sort((x, y) => y.score - x.score || points[x.index]!.id.localeCompare(points[y.index]!.id, 'en'));
    if (list.length > ENTITY_LIMITS.neighbors) list.pop();
  };
  for (let a = 0; a < points.length; a++) for (let b = a + 1; b < points.length; b++) {
    const score = cosine(points[a]!.vector.embedding384, points[b]!.vector.embedding384);
    insert(a, b, score); insert(b, a, score);
  }
  const pairKey = (a: number, b: number): string => a < b ? a + ':' + b : b + ':' + a;
  const candidates = new Map<string, { a: number; b: number }>();
  near.forEach((list, a) => list.forEach(({ index: b }) => candidates.set(pairKey(a, b), { a: Math.min(a, b), b: Math.max(a, b) })));
  if (candidates.size > ENTITY_LIMITS.edges) return local('EDGE_CAP');
  const edges = [...candidates.values()].filter(({ a, b }) => eligible(points[a]!, points[b]!))
    .map(edge => ({ ...edge, score: predict(policy.coefficients, features(points[edge.a]!, points[edge.b]!)) }))
    .filter(e => e.score >= policy.threshold!)
    .sort((a, b) => b.score - a.score || a.a - b.a || a.b - b.b);
  const accepted = new Set(edges.map(e => pairKey(e.a, e.b)));
  const owner = points.map((_, i) => i), clusters = new Map(points.map((_, i) => [i, [i]]));
  for (const edge of edges) {
    const aa = owner[edge.a]!, bb = owner[edge.b]!;
    if (aa === bb) continue;
    const a = clusters.get(aa)!, b = clusters.get(bb)!;
    if (!a.every(i => b.every(j => accepted.has(pairKey(i, j))))) continue;
    const root = Math.min(aa, bb), other = Math.max(aa, bb), combined = [...a, ...b].sort((i, j) => i - j);
    clusters.set(root, combined); clusters.delete(other); combined.forEach(i => { owner[i] = root; });
  }
  const assignments = [...clusters.values()].flatMap(indices => {
    const entityId = 'entity:' + conceptTextHash(JSON.stringify(indices.map(i => points[i]!.id)));
    return indices.map(i => ({ mentionId: points[i]!.id, entityId,
      resolution: indices.length > 1 ? 'RESOLVED' as const : 'LOCAL' as const }));
  }).sort((a, b) => a.mentionId.localeCompare(b.mentionId, 'en'));
  return freezeOverlap({ status: 'COMPLETE', reason: null, semanticStatus: 'CALIBRATED',
    coverage: 'TOP8_COMPLETE_LINK_NOT_GLOBAL', candidateLimited: points.length > ENTITY_LIMITS.neighbors + 1,
    candidateEdges: candidates.size, assignments });
}

/** Frozen numerical protocol, not a new capture/receipt or persistence format. */
export const ANCHORED_ENTITY_PROTOCOL = Object.freeze({ algorithm: 'anchored-diagonal-v1' as const, dimensions: 384,
  steps: 400, learningRate: 0.1, l2: 0.01, initialization: 'ZERO' as const,
  collectionGridStep: 0.01, precision: 0.98, minimumTp: 2 });
type CollectionCalibration = Readonly<{ total: number; matched: number; unmatched: number; positive: number; negative: number;
  minMargin: number | null; tp: number; fp: number; fn: number; precision: number; recall: number }>;
export type AnchoredEntityPairScorer = Readonly<Omit<LegacyEntityPairScorer, 'version'> & {
  version: 2; algorithm: 'anchored-diagonal-v1'; metric: 'fitted' | 'identity-ablation'; logDiagonal: readonly number[];
  training: Readonly<{ steps: number; initialLoss: number | null; finalLoss: number | null }>;
  collectionCalibration: CollectionCalibration;
}>;
export type EntityPairScorer = LegacyEntityPairScorer | AnchoredEntityPairScorer;
function metricFinite(value: number): number {
  overlapCheck(Number.isFinite(value), 'METRIC_NONFINITE'); return value;
}
function metricArray(value: readonly number[], length: number): void {
  overlapCheck(Array.isArray(value) && value.length === length, 'METRIC_DIMENSION'); value.forEach(metricFinite);
}
function metricProjection(vector: readonly number[], weights: readonly number[]): number[] {
  // Scale in log space over nonzero coordinates. Positive exp(w) is never materialized at an overflowing scale.
  const logs = vector.map((x, i) => x === 0 ? null : metricFinite(Math.log(Math.abs(x)) + weights[i]!));
  const present = logs.filter((x): x is number => x !== null); overlapCheck(present.length > 0, 'METRIC_ZERO_VECTOR');
  const maximum = Math.max(...present);
  const scaled = logs.map((x, i) => x === null ? 0 : Math.sign(vector[i]!) * Math.exp(metricFinite(x - maximum)));
  const norm = metricFinite(Math.hypot(...scaled)); overlapCheck(norm > 0, 'METRIC_ZERO_VECTOR');
  return scaled.map(x => metricFinite(x / norm));
}
function metricCosine(left: readonly number[], right: readonly number[]): number {
  return Math.max(-1, Math.min(1, metricFinite(left.reduce((sum, x, i) => sum + x * right[i]!, 0))));
}
/** Pure numerical primitive; derivative is with respect to all 384 log-diagonal coordinates. */
export function entityDiagonalCosine(left: readonly number[], right: readonly number[], logDiagonal: readonly number[]) {
  metricArray(left, 384); metricArray(right, 384); metricArray(logDiagonal, 384);
  const a = metricProjection(left, logDiagonal), b = metricProjection(right, logDiagonal), c = metricCosine(a, b);
  return freezeOverlap({ cosine: c, gradient: a.map((x, i) => metricFinite(2 * x * b[i]! - c * (x * x + b[i]! * b[i]!))) });
}
function anchoredFeatures(a: EntityMentionPoint, b: EntityMentionPoint): number[] {
  const x = features(a, b);
  x[4] = a.identity !== null && b.identity !== null && a.entityType === b.entityType
    && a.identity.namespace === b.identity.namespace && a.identity.value === b.identity.value ? 1 : 0;
  return x;
}
type MetricPair = { family: string; left: EntityMentionPoint; right: EntityMentionPoint; y: number; x: number[] };
const orderedPair = (a: string, b: string): string => JSON.stringify(a < b ? [a, b] : [b, a]);
function metricPairs(pairs: readonly EntityTrainingPair[], mode: VectorMode, maximum: number): MetricPair[] {
  overlapCheck(Array.isArray(pairs) && pairs.length <= maximum, 'PAIR_CAP');
  const known = new Map<string, string>(), unique = new Set<string>();
  const rows = pairs.map(pair => {
    overlapCheck(typeof pair.family === 'string' && pair.family.length > 0 && typeof pair.sameEntity === 'boolean', 'PAIR_LABEL');
    const left = point(pair.left, mode), right = point(pair.right, mode);
    overlapCheck(left.id !== right.id, 'PAIR_SELF');
    for (const p of [left, right]) {
      const binding = JSON.stringify([pair.family, p]);
      overlapCheck(!known.has(p.id) || known.get(p.id) === binding, 'PAIR_POINT_CHANGED'); known.set(p.id, binding);
    }
    const key = orderedPair(left.id, right.id); overlapCheck(!unique.has(key), 'PAIR_DUPLICATE'); unique.add(key);
    return { family: pair.family, left, right, y: pair.sameEntity ? 1 : 0, x: anchoredFeatures(left, right) };
  });
  return rows.sort((a, b) => a.family.localeCompare(b.family, 'en') || orderedPair(a.left.id, a.right.id).localeCompare(orderedPair(b.left.id, b.right.id), 'en'));
}
const stableSigmoid = (x: number): number => x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
function metricObjective(pairs: readonly MetricPair[], logDiagonal: readonly number[], coefficients: readonly number[]) {
  metricArray(logDiagonal, 384); metricArray(coefficients, 6);
  const positive = pairs.filter(p => p.y === 1).length, negative = pairs.length - positive;
  overlapCheck(positive > 0 && negative > 0, 'METRIC_FIT_CLASSES');
  const vectors = new Map<string, number[]>();
  for (const p of pairs) for (const item of [p.left, p.right])
    if (!vectors.has(item.id)) vectors.set(item.id, metricProjection(item.vector.embedding384, logDiagonal));
  const diagonalGradient = Array<number>(384).fill(0), coefficientGradient = Array<number>(6).fill(0); let loss = 0;
  for (const p of pairs) {
    const a = vectors.get(p.left.id)!, b = vectors.get(p.right.id)!, c = metricCosine(a, b), x = [...p.x]; x[0] = (1 + c) / 2;
    const z = metricFinite(coefficients[0]! + x.reduce((sum, v, i) => sum + v * coefficients[i + 1]!, 0));
    const weight = 1 / (2 * (p.y ? positive : negative));
    loss += weight * (Math.max(z, 0) - p.y * z + Math.log1p(Math.exp(-Math.abs(z))));
    const error = (stableSigmoid(z) - p.y) * weight;
    coefficientGradient[0]! += error;
    for (let i = 0; i < 5; i++) coefficientGradient[i + 1]! += error * x[i]!;
    for (let i = 0; i < 384; i++) diagonalGradient[i]! += error * coefficients[1]! * 0.5
      * (2 * a[i]! * b[i]! - c * (a[i]! * a[i]! + b[i]! * b[i]!));
  }
  const lambda = ANCHORED_ENTITY_PROTOCOL.l2;
  for (let i = 0; i < 384; i++) { loss += 0.5 * lambda * logDiagonal[i]! ** 2; diagonalGradient[i]! += lambda * logDiagonal[i]!; }
  for (let i = 1; i < 6; i++) { loss += 0.5 * lambda * coefficients[i]! ** 2; coefficientGradient[i]! += lambda * coefficients[i]!; }
  metricFinite(loss); diagonalGradient.forEach(metricFinite); coefficientGradient.forEach(metricFinite);
  return { loss, diagonalGradient, coefficientGradient };
}
/** Exact full-batch objective used by fitting, exposed for independent numerical verification. */
export function entityMetricLossGradient(input: Readonly<{ mode: VectorMode; pairs: readonly EntityTrainingPair[];
  logDiagonal: readonly number[]; coefficients: readonly number[] }>) {
  return freezeOverlap(metricObjective(metricPairs(input.pairs, input.mode, ENTITY_LIMITS.fitPairs), input.logDiagonal, input.coefficients));
}


type EntityAnchor = { id: string; type: string; members: EntityMentionPoint[] };
function groundedAnchorId(p: EntityMentionPoint): string | null {
  if (p.identity === null || p.unresolved || p.kind === 'pronoun') return null;
  // Opaque identity fields have no case, Unicode normalization or whitespace folding contract.
  const tuple = [p.entityType, p.identity.namespace, p.identity.value];
  overlapCheck(tuple.every(x => x.trim().length > 0), 'ENTITY_ANCHOR_KEY');
  return 'entity:' + conceptTextHash(JSON.stringify(['grounded-entity-v1', ...tuple]));
}
function entityAnchors(points: readonly EntityMentionPoint[]): EntityAnchor[] {
  const groups = new Map<string, EntityAnchor>();
  for (const p of points) {
    const id = groundedAnchorId(p); if (id === null) continue;
    const group = groups.get(id) ?? { id, type: p.entityType, members: [] };
    group.members.push(p); groups.set(id, group);
  }
  return [...groups.values()].sort((a, b) => a.id.localeCompare(b.id, 'en'));
}
type AnchorScore = { id: string; score: number };
type ComparisonBudget = { count: number };
function anchorScores(query: EntityMentionPoint, anchors: readonly EntityAnchor[], coefficients: readonly number[],
  vectors: ReadonlyMap<string, readonly number[]>, budget: ComparisonBudget): AnchorScore[] | null {
  if (query.unresolved || query.kind === 'pronoun') return [];
  const scores: AnchorScore[] = [];
  for (const anchor of anchors) {
    if (query.entityType !== anchor.type) continue;
    const best: number[] = [];
    for (const member of anchor.members) {
      if (budget.count >= ENTITY_LIMITS.edges) return null;
      budget.count++;
      const x = anchoredFeatures(query, member); x[0] = (1 + metricCosine(vectors.get(query.id)!, vectors.get(member.id)!)) / 2;
      const z = metricFinite(coefficients[0]! + x.reduce((sum, v, i) => sum + v * coefficients[i + 1]!, 0));
      best.push(stableSigmoid(z)); best.sort((a, b) => b - a); if (best.length > 2) best.pop();
    }
    if (best.length) scores.push({ id: anchor.id, score: metricFinite(best.reduce((a, b) => a + b, 0) / best.length) });
  }
  return scores.sort((a, b) => b.score - a.score || a.id.localeCompare(b.id, 'en'));
}
function collectionChoice(scores: readonly AnchorScore[], threshold: number, margin: number): string | null {
  const first = scores[0]; if (!first) return null;
  const gap = first.score - (scores[1]?.score ?? 0);
  return first.score >= threshold && gap > 0 && gap >= margin ? first.id : null;
}
function calibrateEntityCollections(pairs: readonly MetricPair[], logDiagonal: readonly number[], coefficients: readonly number[], ready: boolean) {
  const families = new Map<string, MetricPair[]>();
  for (const p of pairs) { const group = families.get(p.family) ?? []; group.push(p); families.set(p.family, group); }
  const tasks: { expected: string | null; scores: AnchorScore[] }[] = []; let total = 0, unmatched = 0;
  const budget = { count: 0 };
  for (const group of families.values()) {
    const points = [...new Map(group.flatMap(p => [[p.left.id, p.left], [p.right.id, p.right]] as const)).values()]
      .sort((a, b) => a.id.localeCompare(b.id, 'en'));
    const anchors = entityAnchors(points), labels = new Map(group.map(p => [orderedPair(p.left.id, p.right.id), p.y]));
    const vectors = new Map(points.map(p => [p.id, metricProjection(p.vector.embedding384, logDiagonal)]));
    for (const query of points.filter(p => p.identity === null)) {
      total++; let complete = anchors.length > 0; const positives: string[] = [];
      for (const anchor of anchors) {
        const values = anchor.members.map(p => labels.get(orderedPair(query.id, p.id)));
        if (values.some(v => v === undefined) || new Set(values).size !== 1) complete = false;
        else if (values[0] === 1) positives.push(anchor.id);
      }
      if (!complete || positives.length > 1) { unmatched++; continue; }
      const scores = anchorScores(query, anchors, coefficients, vectors, budget);
      overlapCheck(scores !== null, 'ENTITY_CALIBRATION_CAP');
      tasks.push({ expected: positives[0] ?? null, scores });
    }
  }
  const positive = tasks.filter(t => t.expected !== null).length, negative = tasks.length - positive;
  let best: { threshold: number; margin: number; tp: number; fp: number; fn: number; precision: number; recall: number } | null = null;
  if (ready && positive >= ANCHORED_ENTITY_PROTOCOL.minimumTp && negative > 0) {
    for (let ti = 0; ti <= 100; ti++) for (let mi = 0; mi <= 100; mi++) {
      const threshold = ti / 100, margin = mi / 100; let tp = 0, fp = 0, fn = 0;
      for (const task of tasks) {
        const predicted = collectionChoice(task.scores, threshold, margin);
        if (predicted !== null && predicted === task.expected) tp++;
        else { if (predicted !== null) fp++; if (task.expected !== null) fn++; }
      }
      const precision = tp / (tp + fp || 1), recall = tp / (tp + fn || 1);
      if (precision < ANCHORED_ENTITY_PROTOCOL.precision || tp < ANCHORED_ENTITY_PROTOCOL.minimumTp) continue;
      if (!best || recall > best.recall || (recall === best.recall && (precision > best.precision
        || (precision === best.precision && (threshold > best.threshold || (threshold === best.threshold && margin > best.margin))))))
        best = { threshold, margin, tp, fp, fn, precision, recall };
    }
  }
  const collection: CollectionCalibration = { total, matched: tasks.length, unmatched, positive, negative,
    minMargin: best?.margin ?? null, tp: best?.tp ?? 0, fp: best?.fp ?? 0, fn: best?.fn ?? positive,
    precision: best?.precision ?? 0, recall: best?.recall ?? 0 };
  return { threshold: best?.threshold ?? null, collection };
}
function fitAnchoredEntityScorer(input: Readonly<{ mode: VectorMode; fit: readonly EntityTrainingPair[];
  calibration: readonly EntityTrainingPair[]; metric?: 'fitted' | 'identity-ablation' }>): AnchoredEntityPairScorer {
  overlapCheck(input.mode === 'E5' || input.mode === 'SYNTHETIC_TEST_ONLY', 'ENTITY_MODE');
  const metric = Object.hasOwn(input, 'metric') ? input.metric : 'fitted';
  overlapCheck(metric === 'fitted' || metric === 'identity-ablation', 'ENTITY_METRIC');
  const fit = metricPairs(input.fit, input.mode, ENTITY_LIMITS.fitPairs), calibration = metricPairs(input.calibration, input.mode, ENTITY_LIMITS.calibrationPairs);
  const fitFamilies = new Set(fit.map(p => p.family));
  overlapCheck(!calibration.some(p => fitFamilies.has(p.family)), 'FAMILY_LEAK');
  const fitIds = new Set(fit.flatMap(p => [p.left.id, p.right.id]));
  overlapCheck(!calibration.some(p => fitIds.has(p.left.id) || fitIds.has(p.right.id)), 'PAIR_SPLIT_LEAK');
  const logDiagonal = Array<number>(384).fill(0), coefficients = Array<number>(6).fill(0);
  const ready = fit.some(p => p.y === 1) && fit.some(p => p.y === 0);
  let initialLoss: number | null = null, finalLoss: number | null = null;
  if (ready) {
    for (let step = 0; step < ANCHORED_ENTITY_PROTOCOL.steps; step++) {
      const g = metricObjective(fit, logDiagonal, coefficients); initialLoss ??= g.loss;
      if (metric === 'fitted') for (let i = 0; i < 384; i++)
        logDiagonal[i] = metricFinite(logDiagonal[i]! - ANCHORED_ENTITY_PROTOCOL.learningRate * g.diagonalGradient[i]!);
      for (let i = 0; i < 6; i++) {
        const next = metricFinite(coefficients[i]! - ANCHORED_ENTITY_PROTOCOL.learningRate * g.coefficientGradient[i]!);
        coefficients[i] = i === 0 ? next : Math.max(0, next);
      }
    }
    finalLoss = metricObjective(fit, logDiagonal, coefficients).loss;
  }
  const calibrated = calibrateEntityCollections(calibration, logDiagonal, coefficients, ready);
  const result: AnchoredEntityPairScorer = freezeOverlap({ version: 2, mode: input.mode, algorithm: 'anchored-diagonal-v1', metric,
    status: calibrated.threshold === null ? 'LOCAL_UNCALIBRATED' : 'CALIBRATED', features: ENTITY_PAIR_FEATURES, coefficients,
    threshold: calibrated.threshold, fitDigest: conceptTextHash(JSON.stringify(fit)), calibrationDigest: conceptTextHash(JSON.stringify(calibration)),
    counts: { fit: fit.length, calibration: calibration.length, tp: calibrated.collection.tp, fp: calibrated.collection.fp, fn: calibrated.collection.fn },
    logDiagonal, training: { steps: ready ? ANCHORED_ENTITY_PROTOCOL.steps : 0, initialLoss, finalLoss }, collectionCalibration: calibrated.collection });
  issuedScorers.add(result); return result;
}
function resolveAnchoredEntities(points: readonly EntityMentionPoint[], policy: AnchoredEntityPairScorer): EntityResolution {
  const localId = (p: EntityMentionPoint) => 'entity:' + conceptTextHash(JSON.stringify([p.id]));
  const bases = points.map(p => ({ mentionId: p.id, entityId: localId(p), resolution: 'LOCAL' as 'LOCAL' | 'RESOLVED' }));
  const result = (assignments: typeof bases, reason: string | null, comparisons: number): EntityResolution => freezeOverlap({
    status: reason === null ? 'COMPLETE' : 'INCOMPLETE', reason, semanticStatus: policy.status,
    coverage: 'ANCHORED_MULTI_FRAGMENT', candidateLimited: reason !== null, candidateEdges: comparisons, assignments });
  if (points.length > ENTITY_LIMITS.mentions) return result(bases, 'MENTION_CAP', 0);
  const anchors = entityAnchors(points);
  points.forEach((p, i) => { const id = groundedAnchorId(p); if (id !== null) bases[i] = { mentionId: p.id, entityId: id, resolution: 'RESOLVED' }; });
  if (policy.threshold === null || policy.collectionCalibration.minMargin === null) return result(bases, null, 0);
  const vectors = new Map(points.map(p => [p.id, metricProjection(p.vector.embedding384, policy.logDiagonal)]));
  const assignments = [...bases], budget = { count: 0 };
  for (const [i, p] of points.entries()) {
    if (p.identity !== null) continue; // Unresolved explicit identities cannot become learned bridges either.
    const scores = anchorScores(p, anchors, policy.coefficients, vectors, budget);
    if (scores === null) return result(bases, 'EDGE_CAP', budget.count); // Keep anchors; discard partial learned assignments.
    const id = collectionChoice(scores, policy.threshold, policy.collectionCalibration.minMargin);
    if (id !== null) assignments[i] = { mentionId: p.id, entityId: id, resolution: 'RESOLVED' };
  }
  return result(assignments, null, budget.count);
}
