/** Pure numerical migration. Source declarations are not current authorization. */
import type { SourceRef } from './contracts.ts';
export type { SourceRef } from './contracts.ts';
export interface RepresentationSpace { readonly id: string; readonly dimension: number }
export interface Feature {
  readonly identity: string;
  readonly sourceRef: SourceRef;
  readonly spaceId: string;
  readonly values: readonly number[];
}
export interface Anchor { readonly familyId: string; readonly source: Feature; readonly target: Feature }
export interface TrainingIdentity {
  readonly familyId: string;
  readonly identity: string;
  readonly sourceRef: SourceRef;
}
export interface RepresentationMigrationModel {
  readonly format: 'representation-migration/v1';
  readonly sourceSpace: RepresentationSpace;
  readonly targetSpace: RepresentationSpace;
  readonly sourceMean: readonly number[];
  readonly targetMean: readonly number[];
  /** Source-coordinate rows, target-coordinate columns. */
  readonly weights: readonly (readonly number[])[];
  readonly lambda: number;
  readonly training: readonly TrainingIdentity[];
}
export interface ProjectedRepresentation extends Feature {
  readonly targetSpace: RepresentationSpace;
}
export type MigrationFailureCode =
  | 'INVALID_INPUT' | 'INVALID_SPACE' | 'INVALID_LAMBDA' | 'INSUFFICIENT_ANCHORS'
  | 'DIMENSION_MISMATCH' | 'SPACE_MISMATCH' | 'PAIR_IDENTITY_MISMATCH'
  | 'PAIR_SOURCE_REF_MISMATCH' | 'DUPLICATE_ANCHOR' | 'NON_FINITE_INPUT'
  | 'DEGENERATE_SOURCE' | 'DEGENERATE_TARGET' | 'NUMERICAL_INSTABILITY'
  | 'INVALID_MODEL' | 'INVALID_EVALUATION' | 'FAMILY_LEAKAGE'
  | 'IDENTITY_LEAKAGE' | 'SOURCE_LEAKAGE';
export interface MigrationFailure { readonly code: MigrationFailureCode; readonly message: string }
export class RepresentationMigrationError extends Error {
  readonly code: MigrationFailureCode;
  constructor(code: MigrationFailureCode, message: string) {
    super(message);
    this.name = 'RepresentationMigrationError';
    this.code = code;
  }
}
export interface FitDiagnostics {
  readonly anchorCount: number;
  readonly sourceCenteredRankEstimate: number;
  readonly sourceRankRelativeTolerance: number;
  readonly underdetermined: boolean;
  readonly sourceCenteredRms: number;
  readonly targetCenteredRms: number;
  readonly trainingResidualRmse: number;
  readonly regularizedObjective: number;
  /** An analytic upper bound on kappa_2 of the augmented system, not an estimate. */
  readonly augmentedCondition2UpperBound: number;
  readonly scaledAugmentedQrMinAbsDiagonal: number;
  readonly scaledAugmentedQrMaxAbsDiagonal: number;
  readonly relativeNormalEquationResidual: number;
}
export interface FitInput {
  readonly sourceSpace: RepresentationSpace;
  readonly targetSpace: RepresentationSpace;
  readonly anchors: readonly Anchor[];
  readonly lambda: number;
}
export type FitResult =
  | { readonly ok: true; readonly model: RepresentationMigrationModel; readonly diagnostics: FitDiagnostics }
  | { readonly ok: false; readonly error: MigrationFailure };
export interface FixedTaskReadout {
  readonly id: string;
  readonly targetSpaceId: string;
  /** Target-coordinate rows, readout-output columns; bias.length is outputDim. */
  readonly weights: readonly (readonly number[])[];
  readonly bias: readonly number[];
}
export interface EvaluationOptions {
  readonly neighborK: number;
  readonly randomSeed: number;
  readonly taskReadout: FixedTaskReadout;
}
export interface MigrationMetrics {
  readonly targetMse: number;
  readonly cosineNeighborTopKOverlap: number;
  readonly taskReadoutRmse: number;
  readonly taskArgmaxAgreement: number | null;
}
export interface EvaluationReport {
  readonly heldout: readonly TrainingIdentity[];
  readonly neighborK: number;
  readonly randomSeed: number;
  readonly taskReadout: FixedTaskReadout;
  readonly baselineDefinitions: {
    readonly UNMAPPED: 'SAME_DIMENSION_COORDINATES' | 'ZERO_PAD' | 'TRUNCATE';
    readonly SEEDED_RANDOM: 'MULBERRY32_UNCENTERED_UNIFORM_VARIANCE_1_OVER_SOURCE_DIM';
  };
  readonly metrics: {
    readonly learned: MigrationMetrics;
    readonly UNMAPPED: MigrationMetrics;
    readonly SEEDED_RANDOM: MigrationMetrics;
  };
}

type Matrix = number[][];
const FORMAT = 'representation-migration/v1' as const;
function demand(condition: unknown, code: MigrationFailureCode, message: string): asserts condition {
  if (!condition) throw new RepresentationMigrationError(code, message);
}
function object(value: unknown): Record<string, unknown> {
  demand(value !== null && typeof value === 'object' && !Array.isArray(value), 'INVALID_INPUT', 'Expected an object');
  return value as Record<string, unknown>;
}
function text(value: unknown): string {
  demand(typeof value === 'string' && value.trim().length > 0, 'INVALID_INPUT', 'Expected a nonempty identifier');
  return value;
}
function finite(value: unknown): number {
  demand(typeof value === 'number' && Number.isFinite(value), 'NON_FINITE_INPUT', 'Expected a finite number');
  return value === 0 ? 0 : value;
}
function numerical(value: number): number {
  demand(Number.isFinite(value), 'NUMERICAL_INSTABILITY', 'Nonfinite numerical intermediate or diagnostic');
  return value === 0 ? 0 : value;
}
function scaled(value: number, divisor: number): number {
  const result = numerical(value / divisor);
  demand(value === 0 || result !== 0, 'NUMERICAL_INSTABILITY', 'Rescaling lost a nonzero value');
  return result;
}
function vector(value: unknown, dimension: number): number[] {
  demand(Array.isArray(value) && value.length === dimension, 'DIMENSION_MISMATCH', 'Vector dimension mismatch');
  return Array.from({ length: dimension }, (_, i) => finite(value[i]));
}
function matrix(value: unknown, rows: number, columns: number): Matrix {
  demand(Array.isArray(value) && value.length === rows, 'DIMENSION_MISMATCH', 'Matrix row count mismatch');
  return Array.from({ length: rows }, (_, i) => vector(value[i], columns));
}
function space(value: unknown): RepresentationSpace {
  const v = object(value);
  demand(typeof v.dimension === 'number' && Number.isSafeInteger(v.dimension) && v.dimension > 0,
    'INVALID_SPACE', 'Space dimension must be a positive safe integer');
  return { id: text(v.id), dimension: v.dimension };
}
function spaces(source: unknown, target: unknown): [RepresentationSpace, RepresentationSpace] {
  const s = space(source), t = space(target);
  demand(s.id !== t.id, 'INVALID_SPACE', 'Source and target need distinct versioned space IDs');
  return [s, t];
}
function sourceRef(value: unknown): SourceRef {
  const v = object(value);
  demand(typeof v.revision === 'number' && Number.isSafeInteger(v.revision) && v.revision >= 1,
    'INVALID_INPUT', 'Source revision must be a positive safe integer');
  return { id: text(v.id), revision: v.revision };
}
function feature(value: unknown, expectedSpace: RepresentationSpace): Feature {
  const v = object(value);
  demand(v.spaceId === expectedSpace.id, 'SPACE_MISMATCH', 'Feature belongs to a different space');
  return { identity: text(v.identity), sourceRef: sourceRef(v.sourceRef), spaceId: expectedSpace.id,
    values: vector(v.values, expectedSpace.dimension) };
}
function regularization(value: unknown): number {
  demand(typeof value === 'number' && Number.isFinite(value) && value > 0,
    'INVALID_LAMBDA', 'Lambda must be finite and strictly positive');
  return value;
}
function compareText(a: string, b: string): number { return a < b ? -1 : a > b ? 1 : 0; }
function compareIdentity(a: TrainingIdentity, b: TrainingIdentity): number {
  return compareText(a.identity, b.identity) || compareText(a.sourceRef.id, b.sourceRef.id)
    || a.sourceRef.revision - b.sourceRef.revision || compareText(a.familyId, b.familyId);
}
function identity(anchor: Anchor): TrainingIdentity {
  return { familyId: anchor.familyId, identity: anchor.source.identity, sourceRef: { ...anchor.source.sourceRef } };
}
function unique(records: readonly TrainingIdentity[]): void {
  const ids = new Set<string>(), sources = new Set<string>();
  for (const r of records) {
    demand(!ids.has(r.identity) && !sources.has(r.sourceRef.id), 'DUPLICATE_ANCHOR',
      'A split must contain one record per identity and per source ID');
    ids.add(r.identity); sources.add(r.sourceRef.id);
  }
}
function anchors(value: unknown, s: RepresentationSpace, t: RepresentationSpace): Anchor[] {
  demand(Array.isArray(value) && value.length >= 2, 'INSUFFICIENT_ANCHORS', 'At least two paired anchors are required');
  const result = Array.from(value, raw => {
    const v = object(raw), source = feature(v.source, s), target = feature(v.target, t);
    demand(source.identity === target.identity, 'PAIR_IDENTITY_MISMATCH', 'Paired identities differ');
    demand(source.sourceRef.id === target.sourceRef.id && source.sourceRef.revision === target.sourceRef.revision,
      'PAIR_SOURCE_REF_MISMATCH', 'Paired source references differ');
    return { familyId: text(v.familyId), source, target };
  });
  unique(result.map(identity));
  return result.sort((a, b) => compareIdentity(identity(a), identity(b)));
}
function readModel(value: unknown): RepresentationMigrationModel {
  const v = object(value);
  demand(v.format === FORMAT, 'INVALID_MODEL', 'Unsupported migration model format');
  const [s, t] = spaces(v.sourceSpace, v.targetSpace);
  demand(Array.isArray(v.training) && v.training.length >= 2, 'INVALID_MODEL', 'Missing training declarations');
  const training = Array.from(v.training, raw => {
    const r = object(raw);
    return { familyId: text(r.familyId), identity: text(r.identity), sourceRef: sourceRef(r.sourceRef) };
  });
  unique(training); training.sort(compareIdentity);
  return { format: FORMAT, sourceSpace: s, targetSpace: t,
    sourceMean: vector(v.sourceMean, s.dimension), targetMean: vector(v.targetMean, t.dimension),
    weights: matrix(v.weights, s.dimension, t.dimension), lambda: regularization(v.lambda), training };
}

function sum(values: readonly number[]): number {
  let total = 0, correction = 0;
  for (const value of values) {
    const adjusted = numerical(value - correction);
    const next = numerical(total + adjusted);
    correction = numerical((next - total) - adjusted);
    total = next;
  }
  return total;
}
function norm(values: readonly number[]): number {
  let result = 0;
  for (const value of values) result = numerical(Math.hypot(result, value));
  return result;
}
function matrixNorm(rows: readonly (readonly number[])[]): number {
  return norm(rows.map(norm));
}
function zeros(rows: number, columns: number): Matrix {
  return Array.from({ length: rows }, () => Array<number>(columns).fill(0));
}
function mean(rows: readonly (readonly number[])[]): number[] {
  return rows[0]!.map((_, j) => sum(rows.map(row => scaled(row[j]!, rows.length))));
}
function linear(values: readonly number[], weights: readonly (readonly number[])[], bias: readonly number[]): number[] {
  return bias.map((b, j) => numerical(b + sum(values.map((x, i) => numerical(x * weights[i]![j]!)))));
}
function varying(rows: readonly (readonly number[])[]): boolean {
  return rows.some(row => row.some((x, j) => x !== rows[0]![j]));
}

/** Column pivoting; reflect both A and B without forming Q. Inputs are copied. */
function householderQr(input: Matrix, rhs: Matrix): {
  r: Matrix; qtB: Matrix; permutation: number[]; diagonal: number[];
} {
  const a = input.map(row => [...row]), b = rhs.map(row => [...row]);
  const m = a.length, p = a[0]!.length, q = b[0]!.length;
  const permutation = Array.from({ length: p }, (_, i) => i), diagonal: number[] = [];
  for (let k = 0; k < Math.min(m, p); k++) {
    let pivot = k, largest = -1;
    for (let j = k; j < p; j++) {
      const candidate = norm(a.slice(k).map(row => row[j]!));
      if (candidate > largest) { largest = candidate; pivot = j; }
    }
    if (pivot !== k) {
      for (const row of a) [row[k], row[pivot]] = [row[pivot]!, row[k]!];
      [permutation[k], permutation[pivot]] = [permutation[pivot]!, permutation[k]!];
    }
    const columnNorm = norm(a.slice(k).map(row => row[k]!));
    diagonal.push(columnNorm);
    if (columnNorm === 0) continue;
    const sign = a[k]![k]! >= 0 ? 1 : -1;
    const v = a.slice(k).map(row => scaled(row[k]!, columnNorm));
    v[0] = numerical(v[0]! + sign);
    const vNorm = norm(v);
    for (let i = 0; i < v.length; i++) v[i] = scaled(v[i]!, vNorm);
    const reflect = (rows: Matrix, j: number): void => {
      const inner = sum(v.map((x, i) => numerical(x * rows[k + i]![j]!)));
      for (let i = 0; i < v.length; i++) {
        rows[k + i]![j] = numerical(rows[k + i]![j]! - 2 * v[i]! * inner);
      }
    };
    for (let j = k + 1; j < p; j++) reflect(a, j);
    for (let j = 0; j < q; j++) reflect(b, j);
    a[k]![k] = -sign * columnNorm;
    for (let i = k + 1; i < m; i++) a[i]![k] = 0;
  }
  return { r: a, qtB: b, permutation, diagonal };
}
function solveRidge(a: Matrix, b: Matrix): { weights: Matrix; diagonal: number[] } {
  const { r, qtB, permutation, diagonal } = householderQr(a, b);
  const p = r[0]!.length, q = b[0]!.length;
  const tolerance = 64 * Number.EPSILON * Math.max(a.length, p) * matrixNorm(a);
  demand(diagonal.every(d => d > tolerance), 'NUMERICAL_INSTABILITY', 'Augmented QR pivot is numerically unresolved');
  const permuted = zeros(p, q);
  for (let i = p - 1; i >= 0; i--) {
    for (let j = 0; j < q; j++) {
      const tail = sum(r[i]!.slice(i + 1).map((x, offset) => numerical(x * permuted[i + 1 + offset]![j]!)));
      permuted[i]![j] = numerical((qtB[i]![j]! - tail) / r[i]![i]!);
    }
  }
  const weights = zeros(p, q);
  for (let i = 0; i < p; i++) weights[permutation[i]!] = permuted[i]!;
  return { weights, diagonal };
}
function normalResidual(a: Matrix, b: Matrix, weights: Matrix): number {
  const residual = a.map((row, i) => linear(row, weights, b[i]!.map(x => -x)));
  const gradient = weights.map((row, j) => row.map((_, k) =>
    sum(a.map((r, i) => numerical(r[j]! * residual[i]![k]!)))));
  const aNorm = matrixNorm(a);
  const denominator = numerical(aNorm * numerical(aNorm * matrixNorm(weights) + matrixNorm(b)));
  demand(denominator > 0, 'NUMERICAL_INSTABILITY', 'Unrepresentable stationarity normalization');
  return numerical(matrixNorm(gradient) / denominator);
}

export function fitRepresentationMigration(input: FitInput): FitResult {
  try {
    const v = object(input), [s, t] = spaces(v.sourceSpace, v.targetSpace);
    const lambda = regularization(v.lambda), data = anchors(v.anchors, s, t);
    const n = data.length, p = s.dimension, q = t.dimension;
    const source = data.map(a => a.source.values), target = data.map(a => a.target.values);
    demand(varying(source), 'DEGENERATE_SOURCE', 'All training source vectors are identical');
    demand(varying(target), 'DEGENERATE_TARGET', 'All training target vectors are identical');
    const sourceMean = mean(source), targetMean = mean(target), rootN = Math.sqrt(n);
    const x = source.map(row => row.map((value, j) => scaled(numerical(value - sourceMean[j]!), rootN)));
    const y = target.map(row => row.map((value, j) => scaled(numerical(value - targetMean[j]!), rootN)));
    const xNorm = matrixNorm(x), yNorm = matrixNorm(y), rootLambda = Math.sqrt(lambda);
    demand(xNorm > 0 && yNorm > 0, 'NUMERICAL_INSTABILITY', 'Centering lost all variation');
    const rankTolerance = 64 * Number.EPSILON * Math.max(n, p);
    const rankQr = householderQr(x.map(row => row.map(value => scaled(value, xNorm))), zeros(n, 0));
    const rank = rankQr.diagonal.filter(d => d > rankTolerance).length;
    const commonScale = Math.max(xNorm, rootLambda);
    const a = x.map(row => row.map(value => scaled(value, commonScale)));
    const b = y.map(row => row.map(value => scaled(value, commonScale)));
    const ridgeDiagonal = scaled(rootLambda, commonScale);
    for (let i = 0; i < p; i++) {
      const row = Array<number>(p).fill(0); row[i] = ridgeDiagonal;
      a.push(row); b.push(Array<number>(q).fill(0));
    }
    const { weights, diagonal } = solveRidge(a, b);
    const relativeResidual = normalResidual(a, b, weights);
    demand(relativeResidual <= 512 * Number.EPSILON * Math.max(n + p, p, q),
      'NUMERICAL_INSTABILITY', 'Ridge stationarity residual exceeds tolerance');
    const residualNorm = matrixNorm(x.map((row, i) => linear(row, weights, y[i]!.map(value => -value))));
    const penaltyNorm = matrixNorm(weights.map(row => row.map(value => numerical(rootLambda * value))));
    const objective = numerical(residualNorm * residualNorm + penaltyNorm * penaltyNorm);
    demand(objective > 0, 'NUMERICAL_INSTABILITY', 'Regularized objective underflowed');
    const model: RepresentationMigrationModel = { format: FORMAT, sourceSpace: s, targetSpace: t,
      sourceMean, targetMean, weights, lambda, training: data.map(identity) };
    return { ok: true, model, diagnostics: {
      anchorCount: n, sourceCenteredRankEstimate: rank, sourceRankRelativeTolerance: rankTolerance,
      underdetermined: n - 1 < p, sourceCenteredRms: scaled(xNorm, Math.sqrt(p)),
      targetCenteredRms: scaled(yNorm, Math.sqrt(q)), trainingResidualRmse: scaled(residualNorm, Math.sqrt(q)),
      regularizedObjective: objective, augmentedCondition2UpperBound: numerical(Math.hypot(1, xNorm / rootLambda)),
      scaledAugmentedQrMinAbsDiagonal: Math.min(...diagonal), scaledAugmentedQrMaxAbsDiagonal: Math.max(...diagonal),
      relativeNormalEquationResidual: relativeResidual,
    } };
  } catch (error) {
    if (error instanceof RepresentationMigrationError) return { ok: false, error: { code: error.code, message: error.message } };
    throw error;
  }
}
function projectValues(model: RepresentationMigrationModel, values: readonly number[]): number[] {
  return linear(values.map((value, i) => numerical(value - model.sourceMean[i]!)), model.weights, model.targetMean);
}
export function projectRepresentation(model: RepresentationMigrationModel, input: Feature): ProjectedRepresentation {
  const m = readModel(model), f = feature(input, m.sourceSpace);
  return { identity: f.identity, sourceRef: { ...f.sourceRef }, spaceId: m.targetSpace.id,
    values: projectValues(m, f.values), targetSpace: { ...m.targetSpace } };
}
export function exportRepresentationMigration(model: RepresentationMigrationModel): string {
  return JSON.stringify(readModel(model));
}
export function importRepresentationMigration(serialized: string): RepresentationMigrationModel {
  demand(typeof serialized === 'string', 'INVALID_MODEL', 'Serialized model must be JSON text');
  let parsed: unknown;
  try { parsed = JSON.parse(serialized) as unknown; }
  catch { throw new RepresentationMigrationError('INVALID_MODEL', 'Malformed model JSON'); }
  return readModel(parsed);
}

function readout(value: unknown, target: RepresentationSpace): FixedTaskReadout {
  const v = object(value);
  demand(v.targetSpaceId === target.id, 'SPACE_MISMATCH', 'Readout belongs to a different target space');
  demand(Array.isArray(v.bias) && v.bias.length > 0, 'INVALID_EVALUATION', 'Readout needs at least one output');
  const bias = vector(v.bias, v.bias.length), weights = matrix(v.weights, target.dimension, bias.length);
  demand(weights.some(row => row.some(x => x !== 0)), 'INVALID_EVALUATION', 'A constant readout is not a task probe');
  return { id: text(v.id), targetSpaceId: target.id, weights, bias };
}
function cosine(a: readonly number[], b: readonly number[]): number {
  const an = norm(a), bn = norm(b);
  if (an === 0 || bn === 0) return 0;
  const score = sum(a.map((x, i) => (x / an) * (b[i]! / bn)));
  return Math.max(-1, Math.min(1, score));
}
function neighbors(query: readonly number[], self: number, data: readonly Anchor[], k: number): number[] {
  return data.flatMap((a, i) => a.source.identity === data[self]!.source.identity ? [] :
    [{ i, score: cosine(query, a.target.values) }])
    .sort((a, b) => b.score - a.score || compareIdentity(identity(data[a.i]!), identity(data[b.i]!)))
    .slice(0, k).map(row => row.i);
}
function rmse(predictions: readonly (readonly number[])[], targets: readonly (readonly number[])[]): number {
  const residuals = predictions.map((row, i) => row.map((x, j) => numerical(x - targets[i]![j]!)));
  return scaled(matrixNorm(residuals), Math.sqrt(predictions.length * predictions[0]!.length));
}
function argmax(values: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i]! > values[best]!) best = i;
  return best;
}
function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function evaluateRepresentationMigration(
  model: RepresentationMigrationModel, heldout: readonly Anchor[], options: EvaluationOptions,
): EvaluationReport {
  const m = readModel(model), data = anchors(heldout, m.sourceSpace, m.targetSpace), opts = object(options);
  const families = new Set(m.training.map(a => a.familyId));
  const ids = new Set(m.training.map(a => a.identity)), sources = new Set(m.training.map(a => a.sourceRef.id));
  for (const a of data) {
    demand(!families.has(a.familyId), 'FAMILY_LEAKAGE', 'Heldout family was used for fitting');
    demand(!ids.has(a.source.identity), 'IDENTITY_LEAKAGE', 'Heldout identity was used for fitting');
    demand(!sources.has(a.source.sourceRef.id), 'SOURCE_LEAKAGE', 'Heldout source ID was used for fitting');
  }
  const k = opts.neighborK, seed = opts.randomSeed;
  demand(typeof k === 'number' && Number.isSafeInteger(k) && k >= 1 && k < data.length,
    'INVALID_EVALUATION', 'neighborK must be between 1 and heldout count minus 1');
  demand(typeof seed === 'number' && Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff,
    'INVALID_EVALUATION', 'randomSeed must be an unsigned 32-bit integer');
  const task = readout(opts.taskReadout, m.targetSpace);
  const p = m.sourceSpace.dimension, q = m.targetSpace.dimension;
  const random = seededRandom(seed), scale = Math.sqrt(3 / p);
  const randomWeights = Array.from({ length: p }, () => Array.from({ length: q }, () => (2 * random() - 1) * scale));
  const targets = data.map(a => a.target.values), truthOutputs = targets.map(y => linear(y, task.weights, task.bias));
  const truthNeighbors = targets.map((y, i) => neighbors(y, i, data, k));
  const measure = (predictions: Matrix): MigrationMetrics => {
    const targetRmse = rmse(predictions, targets), mse = numerical(targetRmse * targetRmse);
    demand(targetRmse === 0 || mse > 0, 'NUMERICAL_INSTABILITY', 'Target MSE underflowed');
    const outputs = predictions.map(y => linear(y, task.weights, task.bias));
    const overlaps = predictions.map((query, i) => {
      const found = new Set(neighbors(query, i, data, k));
      return truthNeighbors[i]!.filter(index => found.has(index)).length / k;
    });
    return { targetMse: mse, cosineNeighborTopKOverlap: sum(overlaps) / data.length,
      taskReadoutRmse: rmse(outputs, truthOutputs),
      taskArgmaxAgreement: task.bias.length < 2 ? null :
        outputs.filter((output, i) => argmax(output) === argmax(truthOutputs[i]!)).length / data.length };
  };
  return {
    heldout: data.map(identity), neighborK: k, randomSeed: seed, taskReadout: task,
    baselineDefinitions: {
      UNMAPPED: p === q ? 'SAME_DIMENSION_COORDINATES' : p < q ? 'ZERO_PAD' : 'TRUNCATE',
      SEEDED_RANDOM: 'MULBERRY32_UNCENTERED_UNIFORM_VARIANCE_1_OVER_SOURCE_DIM',
    },
    metrics: {
      learned: measure(data.map(a => projectValues(m, a.source.values))),
      UNMAPPED: measure(data.map(a => Array.from({ length: q }, (_, j) => a.source.values[j] ?? 0))),
      SEEDED_RANDOM: measure(data.map(a => linear(a.source.values, randomWeights, Array<number>(q).fill(0)))),
    },
  };
}
