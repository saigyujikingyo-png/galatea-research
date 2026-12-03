import type { SourceRef } from './contracts.ts';
import { parseLogprobReceipt, validateLogprobReceipt } from './logprob-contract.ts';
import type { PrepareTrainingInput, SyntheticTrainingPlan } from './train-adapter-lifecycle.ts';
import { inspectTrainingArtifactVersion } from './training-artifact-version.ts';
import {
  SLEEP_Q, sleepBytesHash, sleepCanonical, sleepClampQ, sleepCompare, sleepDataCopy, sleepDependencies,
  sleepDigestText, sleepFail, sleepFreeze, sleepHash, sleepInteger, sleepKeys, sleepRoundEven, sleepText, verifyFrozenSleepState,
} from './sleep-state-features.ts';
import type { FrozenSleepState, SleepDependency } from './sleep-state-features.ts';

export const STATE_REPLAY_FEATURES = ['excessLoss', 'm4Salience', 'absValence', 'explicitImportance', 'unfinished'] as const;
export const STATE_REPLAY_WEIGHTS_Q = Object.freeze([350_000, 250_000, 100_000, 200_000, 100_000]);
export const STATE_REPLAY_PACKING = Object.freeze({
  randomFractionQ: 250_000, oldTokenFractionQ: 500_000, regionCapQ: 500_000,
  phaseBorrowing: 'NO_CROSS_RANDOM_BORROW', captureMode: 'SELECTION_ONLY',
  factorAmplitudeQ: 300_000, captureAmplitudeQ: 150_000, finalLowerQ: 700_000, finalUpperQ: 1_300_000,
} as const);
export type StateReplayMode = 'RULE' | 'STATE_RULE' | 'UNIFORM';
export type StateReplayRegion = 'NEG_LOW' | 'NEG_HIGH' | 'ZERO_LOW' | 'ZERO_HIGH' | 'POS_LOW' | 'POS_HIGH' | 'UNKNOWN';
export const STATE_REPLAY_REGIONS: readonly StateReplayRegion[] = Object.freeze([
  'NEG_LOW', 'NEG_HIGH', 'ZERO_LOW', 'ZERO_HIGH', 'POS_LOW', 'POS_HIGH', 'UNKNOWN',
]);
export type SleepEventEvidence = Readonly<{
  provenance: 'SYNTHETIC'; sourceRefs: readonly Readonly<SourceRef>[]; timestampMs: number;
  producerVersion: string; dependencies: readonly SleepDependency[];
}>;
export type SleepEventSignal = Readonly<
  { mask: true; valueQ: number; evidence: SleepEventEvidence } |
  { mask: false; valueQ: null; reason: string }
>;
export type SleepUnfinished = Readonly<
  { status: 'UNFINISHED' | 'FINISHED'; priorityQ: number; evidence: SleepEventEvidence } |
  { status: 'MISSING'; priorityQ: null; reason: string }
>;
/** Full, unpadded causal row. Target at position i is tokenIds[i], NEVER an
 * independently supplied targetId. Context is tokens[0..i); mask[0] must be zero. */
export type SleepTrainingRow = Readonly<{
  schema: 'sleep-causal-row/v1'; tokenIds: readonly number[]; attentionMask: readonly number[]; lossMask: readonly number[];
  renderedUtf8: string; templateOptions: string; tokenizerDigest: string; tokenizerRevision: string;
  chatTemplateDigest: string; contextVersion: string;
}>;
export type SleepBoundNllReceipt = Readonly<{
  sourceRefs: readonly Readonly<SourceRef>[]; exampleDigest: string; versionDigest: string; receiptJson: string;
}>;
export type SleepNllEvidence = Readonly<
  { kind: 'MISSING'; reason: string } |
  { kind: 'SYNTHETIC_NUMERIC'; actualNumericProducer: 'causal-toy-softmax/v1';
    declaredProfile: 'CONTRACT_SYNTHETIC_NEMOTRON'; serverExecution: 'UNKNOWN';
    preSleep: SleepBoundNllReceipt; referenceLoss: SleepBoundNllReceipt }
>;
export type SleepReplayCandidate = Readonly<{
  sourceRefs: readonly Readonly<SourceRef>[]; timestampMs: number; tokenCost: number; exampleDigest: string;
  rowBytes: string; tags: Readonly<{ arousal: SleepEventSignal; uncertainty: SleepEventSignal }>;
  m4Salience: SleepEventSignal; valence: SleepEventSignal; explicitImportance: SleepEventSignal;
  unfinished: SleepUnfinished; nll: SleepNllEvidence;
}>;
export type SleepReplayLossRecipe = Readonly<{
  ceReduction: 'MEAN_ACTIVE_TOKENS'; updates: number; learningRateQ: number;
  kl: Readonly<{ direction: 'PRE_SLEEP_TO_CANDIDATE'; referenceVersionDigest: string; temperatureQ: number; coefficientQ: number }>;
}>;
export type StateReplayPolicy = Readonly<{
  asOfMs: number; recentSinceMs: number; tokenBudget: number; maxSourceRefs: number; seed: string;
  tokenizerDigest: string; weightsQ: readonly number[]; excessLossScaleQ: number;
  lossModels: Readonly<{
    preSleep: Readonly<{ versionDigest: string; weightsDigest: string }>;
    referenceLoss: Readonly<{ versionDigest: string; weightsDigest: string }>;
  }>;
  lossRecipe: SleepReplayLossRecipe;
}>;
type Feature = Readonly<{ valueQ: number | null; mask: boolean; reason: string | null }>;
export type SleepNllFeature = Feature & Readonly<{
  signedDeltaQ: number | null; activePositions: readonly number[];
  evidence: 'SYNTHETIC_ONLY' | 'MISSING'; actualNumericProducer: 'causal-toy-softmax/v1' | null;
  serverExecution: 'UNKNOWN'; preSleepBinding: string | null; referenceBinding: string | null;
}>;
export type StateReplayScore = Readonly<{
  rowKey: string; region: StateReplayRegion; features: readonly Feature[]; nll: SleepNllFeature;
  baseScoreQ: number; scoreQ: number; gQ: readonly number[]; factorsQ: readonly number[];
  hQ: number; captureQ: number; captureMode: 'SELECTION_ONLY'; missing: readonly string[];
  status: 'COMPLETE' | 'DEGRADED'; randomHash: string; uniformHash: string;
}>;
type PhaseName = 'RANDOM' | 'RULE';
type Selection = Readonly<{ rowKey: string; phase: PhaseName; cohort: 'OLD' | 'NEW'; region: StateReplayRegion;
  tokenCost: number; addedRefs: number }>;
type Fraction = Readonly<{ numerator: number; denominator: number; fractionQ: number | null }>;
type PhaseUsage = Readonly<{
  tokenBudget: number; refBudget: number; tokens: number; addedRefs: number; rows: number;
  oldTokens: number; newTokens: number; oldAddedRefs: number; newAddedRefs: number;
  unusedTokens: number; unusedRefs: number; tokenShare: Fraction; introducedRefShare: Fraction;
}>;
export type SleepStateRecipe = Readonly<{
  schema: 'sleep-state-recipe/v1'; executionMode: 'SYNTHETIC_FIXTURE'; assurance: 'NOT_AUTHENTICATED';
  mode: StateReplayMode; policy: StateReplayPolicy; packing: typeof STATE_REPLAY_PACKING;
  frozenState: FrozenSleepState; pool: readonly SleepReplayCandidate[];
  randomUniverseDigest: string; scores: readonly StateReplayScore[]; selected: readonly Selection[];
  sourceRefs: readonly Readonly<SourceRef>[];
  exclusions: readonly Readonly<{ rowKey: string; reason: string; random: readonly string[]; rule: readonly string[] }>[];
  eligibility: Readonly<{ inputCount: number; uniqueCount: number; eligibleCount: number; duplicateCount: number; futureCount: number }>;
  phases: Readonly<Record<PhaseName, PhaseUsage>>;
  usage: Readonly<{
    tokens: number; refs: number; rows: number; unusedTokens: number; unusedRefs: number;
    tokenUtilization: Fraction; refUtilization: Fraction; oldTokens: number; newTokens: number;
    oldShare: Fraction; newShare: Fraction; oldRefs: number; newRefs: number; oldRefShare: Fraction; newRefShare: Fraction;
    regions: Readonly<Record<StateReplayRegion, Readonly<{ tokens: number; refs: number; tokenShare: Fraction; refShare: Fraction }>>>;
  }>;
  readiness: 'READY_SYNTHETIC' | 'NOT_READY_EMPTY' | 'NOT_READY_REGION_SHARE';
  status: 'COMPLETE' | 'DEGRADED'; lossConfigHash: string; datasetDigest: string; configDigest: string;
}>;

const Q = BigInt(SLEEP_Q);
function refs(values: readonly Readonly<SourceRef>[]): SourceRef[] {
  if (!Array.isArray(values) || values.length < 1 || values.length > 32) sleepFail('SOURCES');
  const out = new Map<string, SourceRef>();
  for (const r of values) {
    sleepKeys(r, ['id', 'revision']); sleepText(r.id, 128); sleepInteger(r.revision, 1);
    const prior = out.get(r.id);
    if (prior && prior.revision !== r.revision) sleepFail('SOURCE_REVISION_CONFLICT');
    out.set(r.id, { id: r.id, revision: r.revision });
  }
  return [...out.values()].sort((a, b) => sleepCompare(a.id, b.id));
}
function mergeRefs(into: Map<string, SourceRef>, rs: readonly Readonly<SourceRef>[]): number {
  let count = 0;
  for (const r of rs) {
    const prev = into.get(r.id);
    if (prev && prev.revision !== r.revision) sleepFail('SOURCE_REVISION_CONFLICT');
    if (!prev) { count++; into.set(r.id, { ...r }); }
  }
  return count;
}
const addedRefs = (union: ReadonlyMap<string, SourceRef>, rs: readonly Readonly<SourceRef>[]): number =>
  rs.reduce((n, r) => n + Number(!union.has(r.id)), 0);
const same = (a: unknown, b: unknown): boolean => sleepCanonical(a) === sleepCanonical(b);
export const stateReplayRowKey = (e: Pick<SleepReplayCandidate, 'sourceRefs' | 'exampleDigest'>): string =>
  sleepHash(['sleep-state-row/v1', refs(e.sourceRefs), e.exampleDigest]);
export function readSleepTrainingRow(bytes: string): SleepTrainingRow {
  sleepText(bytes, 2 * 1024 * 1024);
  const r = sleepDataCopy(JSON.parse(bytes) as SleepTrainingRow);
  sleepKeys(r, ['schema', 'tokenIds', 'attentionMask', 'lossMask', 'renderedUtf8', 'templateOptions',
    'tokenizerDigest', 'tokenizerRevision', 'chatTemplateDigest', 'contextVersion']);
  if (r.schema !== 'sleep-causal-row/v1' || !Array.isArray(r.tokenIds) || r.tokenIds.length < 2 || r.tokenIds.length > 4096 ||
      !Array.isArray(r.attentionMask) || !Array.isArray(r.lossMask) ||
      r.attentionMask.length !== r.tokenIds.length || r.lossMask.length !== r.tokenIds.length) sleepFail('ROW_SHAPE');
  r.tokenIds.forEach(x => sleepInteger(x, 0, 2147483647));
  if (r.attentionMask.some(x => x !== 1) || r.lossMask.some(x => x !== 0 && x !== 1) ||
      r.lossMask[0] !== 0 || !r.lossMask.includes(1)) sleepFail('CAUSAL_MASK');
  sleepText(r.renderedUtf8, 65536); sleepText(r.templateOptions, 4096);
  sleepDigestText(r.tokenizerDigest); sleepDigestText(r.chatTemplateDigest); sleepDigestText(r.contextVersion);
  if (!/^[a-f0-9]{40}$/u.test(r.tokenizerRevision)) sleepFail('TOKENIZER_REVISION');
  if (sleepCanonical(r) !== bytes) sleepFail('ROW_BYTES_NOT_CANONICAL');
  return sleepFreeze(r);
}
export const stateReplayContextDigest = (row: SleepTrainingRow): string =>
  sleepHash(['sleep-causal-context/v1', row.contextVersion, row.tokenIds, row.renderedUtf8, row.templateOptions]);

function evidence(e: SleepEventEvidence, candidate: SleepReplayCandidate): void {
  sleepKeys(e, ['provenance', 'sourceRefs', 'timestampMs', 'producerVersion', 'dependencies']);
  if (e.provenance !== 'SYNTHETIC') sleepFail('SYNTHETIC_ONLY');
  sleepText(e.producerVersion); sleepDependencies(e.dependencies);
  sleepInteger(e.timestampMs);
  if (e.timestampMs !== candidate.timestampMs || !same(refs(e.sourceRefs), candidate.sourceRefs)) sleepFail('EVENT_BINDING');
}
function signal(s: SleepEventSignal, candidate: SleepReplayCandidate, signed: boolean): Feature {
  if (s.mask === false) {
    sleepKeys(s, ['mask', 'valueQ', 'reason']); sleepText(s.reason);
    if (s.valueQ !== null) sleepFail('MISSING_VALUE');
    return { valueQ: null, mask: false, reason: s.reason };
  }
  sleepKeys(s, ['mask', 'valueQ', 'evidence']);
  if (s.mask !== true) sleepFail('MASK');
  sleepInteger(s.valueQ, signed ? -SLEEP_Q : 0, SLEEP_Q); evidence(s.evidence, candidate);
  return { valueQ: s.valueQ, mask: true, reason: null };
}
function validatePolicy(p: StateReplayPolicy): void {
  sleepKeys(p, ['asOfMs', 'recentSinceMs', 'tokenBudget', 'maxSourceRefs', 'seed', 'tokenizerDigest',
    'weightsQ', 'excessLossScaleQ', 'lossModels', 'lossRecipe']);
  sleepInteger(p.asOfMs); sleepInteger(p.recentSinceMs, 0, p.asOfMs); sleepInteger(p.tokenBudget, 0, 1_000_000_000);
  sleepInteger(p.maxSourceRefs, 1, 32); sleepText(p.seed); sleepDigestText(p.tokenizerDigest);
  if (!Array.isArray(p.weightsQ) || p.weightsQ.length !== 5) sleepFail('WEIGHTS');
  p.weightsQ.forEach(x => sleepInteger(x, 0, SLEEP_Q));
  if (p.weightsQ.reduce((a, b) => a + b, 0) !== SLEEP_Q) sleepFail('WEIGHTS');
  sleepInteger(p.excessLossScaleQ, 1, 1_000_000_000);
  sleepKeys(p.lossModels, ['preSleep', 'referenceLoss']);
  for (const r of Object.values(p.lossModels)) {
    sleepKeys(r, ['versionDigest', 'weightsDigest']); sleepDigestText(r.versionDigest); sleepDigestText(r.weightsDigest);
  }
  const l = p.lossRecipe;
  sleepKeys(l, ['ceReduction', 'updates', 'learningRateQ', 'kl']);
  if (l.ceReduction !== 'MEAN_ACTIVE_TOKENS') sleepFail('LOSS_REDUCTION');
  sleepInteger(l.updates, 1, 16); sleepInteger(l.learningRateQ, 1, SLEEP_Q);
  sleepKeys(l.kl, ['direction', 'referenceVersionDigest', 'temperatureQ', 'coefficientQ']);
  if (l.kl.direction !== 'PRE_SLEEP_TO_CANDIDATE' || l.kl.referenceVersionDigest !== p.lossModels.preSleep.versionDigest)
    sleepFail('KL_ROLE_BINDING');
  sleepInteger(l.kl.temperatureQ, 50_000, 100 * SLEEP_Q); sleepInteger(l.kl.coefficientQ, 0, 100 * SLEEP_Q);
}
function candidate(raw: SleepReplayCandidate, p: StateReplayPolicy): SleepReplayCandidate {
  sleepKeys(raw, ['sourceRefs', 'timestampMs', 'tokenCost', 'exampleDigest', 'rowBytes', 'tags',
    'm4Salience', 'valence', 'explicitImportance', 'unfinished', 'nll']);
  const e = { ...raw, sourceRefs: refs(raw.sourceRefs) };
  sleepInteger(e.timestampMs); sleepInteger(e.tokenCost, 1, 4096); sleepDigestText(e.exampleDigest);
  const row = readSleepTrainingRow(e.rowBytes);
  if (e.exampleDigest !== sleepBytesHash(e.rowBytes) || e.tokenCost !== row.attentionMask.reduce((a, b) => a + b, 0) ||
      row.tokenizerDigest !== p.tokenizerDigest) sleepFail('EXAMPLE_BINDING');
  sleepKeys(e.tags, ['arousal', 'uncertainty']);
  signal(e.tags.arousal, e, true); signal(e.tags.uncertainty, e, true);
  signal(e.m4Salience, e, false); signal(e.valence, e, true); signal(e.explicitImportance, e, false);
  const u = e.unfinished;
  if (u.status === 'MISSING') {
    sleepKeys(u, ['status', 'priorityQ', 'reason']); sleepText(u.reason);
    if (u.priorityQ !== null) sleepFail('MISSING_VALUE');
  } else {
    sleepKeys(u, ['status', 'priorityQ', 'evidence']);
    if (u.status !== 'UNFINISHED' && u.status !== 'FINISHED') sleepFail('UNFINISHED');
    sleepInteger(u.priorityQ, 0, SLEEP_Q); evidence(u.evidence, e);
  }
  return e;
}

/** Decimal representation of the finite receipt value -> exact rational -> Q.
 * Quantize each active token's NLL before taking the signed integer mean. */
export function quantizeSleepNll(value: number): number {
  if (!Number.isFinite(value) || Math.abs(value) > 1_000_000) sleepFail('NLL_RANGE');
  const sign = value < 0 ? -1n : 1n, [mantissa, exponentText] = Math.abs(value).toString().split('e');
  const [whole, fraction = ''] = mantissa!.split('.'), exponent = Number(exponentText ?? '0') - fraction.length;
  let n = BigInt(whole! + fraction) * Q, d = 1n;
  if (exponent >= 0) n *= 10n ** BigInt(exponent); else d = 10n ** BigInt(-exponent);
  return Number(sleepRoundEven(sign * n, d));
}
function nllFeature(e: SleepReplayCandidate, p: StateReplayPolicy): SleepNllFeature {
  const missing = (reason: string): SleepNllFeature => ({ valueQ: null, mask: false, reason, signedDeltaQ: null,
    activePositions: [], evidence: 'MISSING', actualNumericProducer: null, serverExecution: 'UNKNOWN',
    preSleepBinding: null, referenceBinding: null });
  if (e.nll.kind === 'MISSING') {
    sleepKeys(e.nll, ['kind', 'reason']); sleepText(e.nll.reason); return missing(e.nll.reason);
  }
  try {
    const n = e.nll;
    sleepKeys(n, ['kind', 'actualNumericProducer', 'declaredProfile', 'serverExecution', 'preSleep', 'referenceLoss']);
    if (n.kind !== 'SYNTHETIC_NUMERIC' || n.actualNumericProducer !== 'causal-toy-softmax/v1' ||
        n.declaredProfile !== 'CONTRACT_SYNTHETIC_NEMOTRON' || n.serverExecution !== 'UNKNOWN') sleepFail('NLL_PROVENANCE');
    const row = readSleepTrainingRow(e.rowBytes), positions = row.lossMask.flatMap((v, i) => v ? [i] : []);
    const check = (binding: SleepBoundNllReceipt, role: StateReplayPolicy['lossModels']['preSleep']) => {
      sleepKeys(binding, ['sourceRefs', 'exampleDigest', 'versionDigest', 'receiptJson']);
      if (!same(refs(binding.sourceRefs), e.sourceRefs) || binding.exampleDigest !== e.exampleDigest ||
          binding.versionDigest !== role.versionDigest) sleepFail('NLL_SOURCE_EXAMPLE_VERSION_BINDING');
      const receipt = sleepDataCopy(parseLogprobReceipt(binding.receiptJson), true) as {
        profile: string; provenance: string; input: Record<string, unknown>; model: Record<string, unknown>; runtime: Record<string, unknown>;
      };
      const validated = validateLogprobReceipt(receipt);
      if (validated.status !== 'VALID') sleepFail('NLL_CONTRACT_' + validated.status + '_' + validated.reason);
      if (validated.provenance !== 'SYNTHETIC' || receipt.profile !== 'reference-forward-v1') sleepFail('NLL_SYNTHETIC_PROFILE');
      if (!same(receipt.input.promptTokenIds, row.tokenIds) || !same(validated.positions, positions) ||
          receipt.input.renderedUtf8Sha256 !== sleepBytesHash(row.renderedUtf8) ||
          receipt.input.templateOptionsSha256 !== sleepBytesHash(row.templateOptions) ||
          receipt.input.thinking !== 'disabled' || receipt.input.addGenerationPrompt !== false ||
          receipt.input.continueFinalMessage !== false || receipt.input.bosTokenId !== null ||
          receipt.input.eosTokenId !== 99 || receipt.input.eosIncluded !== false ||
          receipt.model.tokenizerArtifactsSha256 !== row.tokenizerDigest ||
          receipt.model.tokenizerRevision !== row.tokenizerRevision || receipt.model.chatTemplateSha256 !== row.chatTemplateDigest ||
          receipt.runtime.contextSha256 !== stateReplayContextDigest(row) || receipt.model.baseWeightsSha256 !== role.weightsDigest ||
          receipt.model.adapterSha256 !== null) sleepFail('NLL_TOKENS_MASK_CONTEXT_TEMPLATE_MODEL_BINDING');
      return validated;
    };
    const pre = check(n.preSleep, p.lossModels.preSleep), ref = check(n.referenceLoss, p.lossModels.referenceLoss);
    if (pre.attemptId === ref.attemptId) sleepFail('NLL_SAME_ATTEMPT');
    const total = pre.values.reduce((s, x, i) => s + BigInt(quantizeSleepNll(-x)) - BigInt(quantizeSleepNll(-ref.values[i]!)), 0n);
    const signedDeltaQ = Number(sleepRoundEven(total, BigInt(positions.length)));
    const valueQ = Math.max(0, Math.min(SLEEP_Q, Number(sleepRoundEven(BigInt(signedDeltaQ) * Q, BigInt(p.excessLossScaleQ)))));
    return { valueQ, mask: true, reason: null, signedDeltaQ, activePositions: positions, evidence: 'SYNTHETIC_ONLY',
      actualNumericProducer: 'causal-toy-softmax/v1', serverExecution: 'UNKNOWN',
      preSleepBinding: pre.bindingSha256, referenceBinding: ref.bindingSha256 };
  } catch (error) {
    return missing(error instanceof Error && error.message.startsWith('SLEEP_STATE_') ? error.message : 'NLL_INVALID_RECEIPT');
  }
}


function region(e: SleepReplayCandidate): StateReplayRegion {
  if (!e.valence.mask || !e.tags.arousal.mask) return 'UNKNOWN';
  const v = e.valence.valueQ < 0 ? 'NEG' : e.valence.valueQ > 0 ? 'POS' : 'ZERO';
  return (v + (e.tags.arousal.valueQ > 0 ? '_HIGH' : '_LOW')) as StateReplayRegion;
}
function score(e: SleepReplayCandidate, state: FrozenSleepState, p: StateReplayPolicy,
  mode: StateReplayMode, universe: string): StateReplayScore {
  const nll = nllFeature(e, p), salience = signal(e.m4Salience, e, false), valence = signal(e.valence, e, true);
  const explicit = signal(e.explicitImportance, e, false);
  const unfinished: Feature = e.unfinished.status === 'MISSING'
    ? { valueQ: null, mask: false, reason: e.unfinished.reason }
    : { valueQ: e.unfinished.status === 'FINISHED' ? 0 : e.unfinished.priorityQ, mask: true, reason: null };
  const features: Feature[] = [nll, salience, { ...valence, valueQ: valence.valueQ === null ? null : Math.abs(valence.valueQ) }, explicit, unfinished];
  const missing = features.flatMap((f, i) => f.mask ? [] : [STATE_REPLAY_FEATURES[i]! + ':' + f.reason]);
  const x = features.map(f => f.mask ? f.valueQ! : 0);
  const baseScoreQ = Number(sleepRoundEven(x.reduce((s, v, i) => s + BigInt(v) * BigInt(p.weightsQ[i]!), 0n), Q));
  let gQ = [0, 0, 0, 0, 0], hQ = 0;
  if (mode === 'STATE_RULE') {
    const read = (channel: 'fatigue' | 'load' | 'arousal' | 'uncertainty', part: 'fast' | 'delta' | 'fastVol'): number => {
      const f = state.channels[channel][part];
      if (!f.mask) { missing.push('state.' + channel + '.' + part + ':' + f.reason); return 0; }
      return 'meanQ' in f ? f.meanQ! : f.valueQ!;
    };
    const fatigue = read('fatigue', 'fast'), load = read('load', 'fast');
    const arousalDelta = read('arousal', 'delta'), arousalVol = read('arousal', 'fastVol');
    const uncertaintyDelta = read('uncertainty', 'delta');
    const half = (n: number): number => Number(sleepRoundEven(BigInt(n), 2n));
    gQ = [half(-fatigue - load), half(arousalDelta + arousalVol), 0, 0, half(uncertaintyDelta - load)].map(sleepClampQ);
    const tag = (name: 'arousal' | 'uncertainty'): number => {
      const f = e.tags[name];
      if (!f.mask) { missing.push('tag.' + name + ':' + f.reason); return 0; }
      return f.valueQ;
    };
    hQ = sleepClampQ(Number(sleepRoundEven(BigInt(tag('arousal')) * BigInt(arousalDelta) +
      BigInt(tag('uncertainty')) * BigInt(uncertaintyDelta), 2n * Q)));
  }
  const factorsQ = gQ.map(g => SLEEP_Q + Number(sleepRoundEven(300_000n * BigInt(g), Q)));
  const captureQ = Math.max(850_000, Math.min(1_150_000, SLEEP_Q + Number(sleepRoundEven(150_000n * BigInt(hQ), Q))));
  const modulated = sleepRoundEven(x.reduce((s, v, i) => s + BigInt(v) * BigInt(p.weightsQ[i]!) * BigInt(factorsQ[i]!), 0n), Q * Q);
  const captured = Number(sleepRoundEven(modulated * BigInt(captureQ), Q));
  // Ceil lower / floor upper enforce exact real-valued bounds even for baseScore=1.
  const low = Number((BigInt(baseScoreQ) * 7n + 9n) / 10n), high = Number(BigInt(baseScoreQ) * 13n / 10n);
  const scoreQ = baseScoreQ === 0 ? 0 : Math.max(low, Math.min(high, captured));
  const rowKey = stateReplayRowKey(e);
  return { rowKey, region: region(e), features, nll, baseScoreQ, scoreQ, gQ, factorsQ, hQ, captureQ,
    captureMode: 'SELECTION_ONLY', missing: [...new Set(missing)].sort(sleepCompare),
    status: missing.length ? 'DEGRADED' : 'COMPLETE',
    randomHash: sleepHash(['sleep-state-random/v1', p.seed, universe, rowKey]),
    uniformHash: sleepHash(['sleep-state-uniform/v1', p.seed, universe, rowKey]) };
}
const fraction = (numerator: number, denominator: number): Fraction => ({
  numerator, denominator, fractionQ: denominator ? Number(sleepRoundEven(BigInt(numerator) * Q, BigInt(denominator))) : null,
});

/** All arms use exactly this random-first, two-phase packer. No row-count cap.
 * Greedy whole-row density for RULE; fixed hashes for RANDOM and UNIFORM.
 * Inside each phase: old reservation, new reservation, then shared leftovers. */
export function planStateReplay(rawPool: readonly SleepReplayCandidate[], rawState: FrozenSleepState,
  rawPolicy: StateReplayPolicy, mode: StateReplayMode): SleepStateRecipe {
  const input = sleepDataCopy(rawPool), policy = sleepDataCopy(rawPolicy);
  validatePolicy(policy);
  if (!['RULE', 'STATE_RULE', 'UNIFORM'].includes(mode)) sleepFail('MODE');
  if (!Array.isArray(input) || input.length > 4096) sleepFail('POOL_LIMIT');
  const frozenState = verifyFrozenSleepState(rawState);
  if (frozenState.policy.asOfMs !== policy.asOfMs) sleepFail('ASOF_BINDING');
  const revisions = new Map<string, SourceRef>(), unique = new Map<string, SleepReplayCandidate>();
  let duplicateCount = 0;
  const pool = input.map(raw => {
    const e = candidate(raw, policy), key = stateReplayRowKey(e); mergeRefs(revisions, e.sourceRefs);
    const prior = unique.get(key);
    if (prior) {
      if (!same(prior, e)) sleepFail('DUPLICATE_CONFLICT');
      duplicateCount++;
    } else unique.set(key, e);
    return e;
  }).sort((a, b) => sleepCompare(stateReplayRowKey(a), stateReplayRowKey(b)));
  const all = [...unique.values()].sort((a, b) => sleepCompare(stateReplayRowKey(a), stateReplayRowKey(b)));
  const eligible = all.filter(e => e.timestampMs <= policy.asOfMs);
  // Deliberately excludes state, scores, weights, mode, NLL and raw signal magnitudes.
  const randomUniverseDigest = sleepHash(['sleep-state-random-universe/v1', eligible.map(e => ({
    rowKey: stateReplayRowKey(e), exampleDigest: e.exampleDigest, sourceRefs: e.sourceRefs, tokenCost: e.tokenCost, region: region(e),
  }))]);
  const scores = eligible.map(e => score(e, frozenState, policy, mode, randomUniverseDigest));
  const byScore = new Map(scores.map(s => [s.rowKey, s]));
  const remaining = new Map(eligible.map(e => [stateReplayRowKey(e), e]));
  const union = new Map<string, SourceRef>(), selected: Selection[] = [];
  const regionTokens = Object.fromEntries(STATE_REPLAY_REGIONS.map(r => [r, 0])) as Record<StateReplayRegion, number>;
  const regionCap = Math.floor(policy.tokenBudget / 2);
  const randomTokens = Math.floor(policy.tokenBudget / 4), randomRefs = Math.floor(policy.maxSourceRefs / 4);
  type MutablePhase = { tokenBudget: number; refBudget: number; tokens: number; addedRefs: number; rows: number;
    oldTokens: number; newTokens: number; oldAddedRefs: number; newAddedRefs: number };
  const phases: Record<PhaseName, MutablePhase> = {
    RANDOM: { tokenBudget: randomTokens, refBudget: randomRefs, tokens: 0, addedRefs: 0, rows: 0,
      oldTokens: 0, newTokens: 0, oldAddedRefs: 0, newAddedRefs: 0 },
    RULE: { tokenBudget: policy.tokenBudget - randomTokens, refBudget: policy.maxSourceRefs - randomRefs,
      tokens: 0, addedRefs: 0, rows: 0, oldTokens: 0, newTokens: 0, oldAddedRefs: 0, newAddedRefs: 0 },
  };
  const order = (phase: PhaseName): SleepReplayCandidate[] => [...eligible].sort((a, b) => {
    const ak = stateReplayRowKey(a), bk = stateReplayRowKey(b), sa = byScore.get(ak)!, sb = byScore.get(bk)!;
    if (phase === 'RANDOM' || mode === 'UNIFORM')
      return sleepCompare(phase === 'RANDOM' ? sa.randomHash : sa.uniformHash, phase === 'RANDOM' ? sb.randomHash : sb.uniformHash) || sleepCompare(ak, bk);
    const left = BigInt(sa.scoreQ) * BigInt(b.tokenCost), right = BigInt(sb.scoreQ) * BigInt(a.tokenCost);
    return left > right ? -1 : left < right ? 1 : sleepCompare(ak, bk);
  });
  for (const phase of ['RANDOM', 'RULE'] as const) {
    const used = phases[phase], ranked = order(phase);
    const take = (cohort: 'OLD' | 'NEW' | 'ANY', tokenLimit: number, refLimit: number): void => {
      let tokens = 0, refsUsed = 0, changed = true;
      while (changed) {
        changed = false;
        for (const e of ranked) {
          const key = stateReplayRowKey(e);
          if (!remaining.has(key)) continue;
          const old = e.timestampMs < policy.recentSinceMs;
          if ((cohort === 'OLD' && !old) || (cohort === 'NEW' && old)) continue;
          const nr = addedRefs(union, e.sourceRefs), reg = region(e);
          if (e.tokenCost > tokenLimit - tokens || nr > refLimit - refsUsed || e.tokenCost > regionCap - regionTokens[reg]) continue;
          mergeRefs(union, e.sourceRefs); remaining.delete(key); tokens += e.tokenCost; refsUsed += nr;
          used.tokens += e.tokenCost; used.addedRefs += nr; used.rows++;
          if (old) { used.oldTokens += e.tokenCost; used.oldAddedRefs += nr; }
          else { used.newTokens += e.tokenCost; used.newAddedRefs += nr; }
          regionTokens[reg] += e.tokenCost;
          selected.push({ rowKey: key, phase, cohort: old ? 'OLD' : 'NEW', region: reg, tokenCost: e.tokenCost, addedRefs: nr });
          changed = true;
        }
      }
    };
    const oldTokens = Math.floor(used.tokenBudget / 2), oldRefs = Math.floor(used.refBudget / 2);
    take('OLD', oldTokens, oldRefs);
    take('NEW', used.tokenBudget - oldTokens, used.refBudget - oldRefs);
    take('ANY', used.tokenBudget - used.tokens, used.refBudget - used.addedRefs);
  }
  const byKey = new Map(eligible.map(e => [stateReplayRowKey(e), e]));
  const tokens = selected.reduce((n, s) => n + s.tokenCost, 0);
  const rsFor = (match: (s: Selection) => boolean): number => {
    const rs = new Map<string, SourceRef>();
    for (const s of selected) if (match(s)) mergeRefs(rs, byKey.get(s.rowKey)!.sourceRefs);
    return rs.size;
  };
  const oldTokens = selected.reduce((n, s) => n + (s.cohort === 'OLD' ? s.tokenCost : 0), 0);
  const oldRefs = rsFor(s => s.cohort === 'OLD'), newRefs = rsFor(s => s.cohort === 'NEW');
  const regions = Object.fromEntries(STATE_REPLAY_REGIONS.map(r => {
    const refCount = rsFor(s => s.region === r);
    return [r, { tokens: regionTokens[r], refs: refCount, tokenShare: fraction(regionTokens[r], tokens), refShare: fraction(refCount, union.size) }];
  })) as SleepStateRecipe['usage']['regions'];
  const phaseUsage = Object.fromEntries((['RANDOM', 'RULE'] as const).map(name => {
    const v = phases[name];
    return [name, { ...v, unusedTokens: v.tokenBudget - v.tokens, unusedRefs: v.refBudget - v.addedRefs,
      tokenShare: fraction(v.tokens, tokens), introducedRefShare: fraction(v.addedRefs, union.size) }];
  })) as Record<PhaseName, PhaseUsage>;
  const reasons = (e: SleepReplayCandidate, phase: PhaseName): string[] => {
    const v = phases[phase], out: string[] = [];
    if (e.tokenCost > v.tokenBudget - v.tokens) out.push('PHASE_TOKEN_BUDGET');
    if (addedRefs(union, e.sourceRefs) > v.refBudget - v.addedRefs) out.push('PHASE_SOURCE_REF_BUDGET');
    if (e.tokenCost > regionCap - regionTokens[region(e)]) out.push('REGION_BUDGET_CAP');
    return out;
  };
  const exclusions: Array<{ rowKey: string; reason: string; random: readonly string[]; rule: readonly string[] }> =
    all.filter(e => e.timestampMs > policy.asOfMs).map(e => ({ rowKey: stateReplayRowKey(e), reason: 'FUTURE', random: [], rule: [] }));
  for (const e of remaining.values()) {
    const random = reasons(e, 'RANDOM'), rule = reasons(e, 'RULE');
    // RANDOM was closed before RULE introduced any additional shared refs.
    exclusions.push({ rowKey: stateReplayRowKey(e), reason: 'UNSELECTED', random: random.length ? random : ['RANDOM_PHASE_CLOSED'], rule });
    if (!rule.length) sleepFail('INCOMPLETE_PACKING');
  }
  exclusions.sort((a, b) => sleepCompare(a.rowKey, b.rowKey));
  const readiness = !tokens ? 'NOT_READY_EMPTY' as const
    : STATE_REPLAY_REGIONS.some(r => regionTokens[r] * 2 > tokens) ? 'NOT_READY_REGION_SHARE' as const : 'READY_SYNTHETIC' as const;
  const body = {
    schema: 'sleep-state-recipe/v1' as const, executionMode: 'SYNTHETIC_FIXTURE' as const, assurance: 'NOT_AUTHENTICATED' as const,
    mode, policy, packing: STATE_REPLAY_PACKING, frozenState, pool, randomUniverseDigest, scores, selected,
    sourceRefs: [...union.values()].sort((a, b) => sleepCompare(a.id, b.id)), exclusions,
    eligibility: { inputCount: input.length, uniqueCount: all.length, eligibleCount: eligible.length,
      duplicateCount, futureCount: all.length - eligible.length },
    phases: phaseUsage,
    usage: { tokens, refs: union.size, rows: selected.length, unusedTokens: policy.tokenBudget - tokens,
      unusedRefs: policy.maxSourceRefs - union.size, tokenUtilization: fraction(tokens, policy.tokenBudget),
      refUtilization: fraction(union.size, policy.maxSourceRefs), oldTokens, newTokens: tokens - oldTokens,
      oldShare: fraction(oldTokens, tokens), newShare: fraction(tokens - oldTokens, tokens),
      oldRefs, newRefs, oldRefShare: fraction(oldRefs, union.size), newRefShare: fraction(newRefs, union.size), regions },
    readiness, status: scores.some(s => s.status === 'DEGRADED') ? 'DEGRADED' as const : 'COMPLETE' as const,
    lossConfigHash: sleepHash(['sleep-state-original-loss/v1', policy.lossRecipe]),
  };
  const datasetDigest = sleepHash(['sleep-state-dataset/v1', policy.tokenizerDigest, selected.map(s => {
    const e = byKey.get(s.rowKey)!;
    return { rowKey: s.rowKey, sourceRefs: e.sourceRefs, exampleDigest: e.exampleDigest, rowBytes: e.rowBytes };
  })]);
  return sleepFreeze({ ...body, datasetDigest, configDigest: sleepHash(['sleep-state-config/v1', body, datasetDigest]) });
}

function checkedRecipe(raw: SleepStateRecipe): SleepStateRecipe {
  const r = sleepDataCopy(raw), recomputed = planStateReplay(r.pool, r.frozenState, r.policy, r.mode);
  if (!same(r, recomputed)) sleepFail('RECIPE_BINDING');
  if (r.readiness !== 'READY_SYNTHETIC') sleepFail(r.readiness);
  return recomputed;
}
const PLAN_KEYS = ['executionMode', 'runId', 'attemptId', 'runnerId', 'job', 'datasetDigest', 'splitDigest',
  'tokenizerDigest', 'configDigest', 'evaluationPolicyDigest', 'plannedSteps', 'inputVersion', 'outputKind'] as const;
function planBinding(r: SleepStateRecipe, plan: SyntheticTrainingPlan): void {
  if (plan.executionMode !== 'SYNTHETIC_FIXTURE' || plan.datasetDigest !== r.datasetDigest ||
      plan.configDigest !== r.configDigest || plan.tokenizerDigest !== r.policy.tokenizerDigest ||
      plan.plannedSteps !== String(r.policy.lossRecipe.updates)) sleepFail('TRAINING_DIGEST_BINDING');
  const version = plan.inputVersion, inspected = inspectTrainingArtifactVersion(version);
  if (version.operation !== 'ACTIVATE' || inspected.review !== 'REVIEWABLE_DECLARATIONS' ||
      inspected.versionDigest !== r.policy.lossModels.preSleep.versionDigest) sleepFail('KL_VERSION');
  // The current NLL profile explicitly binds adapterSha256=null. A composed
  // adapter target cannot be represented by that base-only receipt.
  if (version.target.adapterDigest !== null) sleepFail('KL_ADAPTER_UNSUPPORTED');
  const snapshot = version.snapshots.find(s => s.digest === version.target.plasticSnapshotDigest);
  if (!snapshot || snapshot.weightsDigest !== r.policy.lossModels.preSleep.weightsDigest) sleepFail('KL_WEIGHTS_BINDING');
  const ordered = plan.job.sourceRefs, sorted = refs(ordered);
  if (ordered.length !== sorted.length || !same(sorted, r.sourceRefs)) sleepFail('JOB_SOURCES');
}
/** Equality binding only. Preserve original native Job id/epoch/source order/lease.
 * Call the existing Store-backed SyntheticTrainAdapter.prepare/run afterwards. */
export function bindStateReplayTraining(recipe: SleepStateRecipe, originalInput: PrepareTrainingInput): PrepareTrainingInput {
  const r = checkedRecipe(recipe), input = sleepDataCopy(originalInput);
  sleepKeys(input, [...PLAN_KEYS, 'leaseToken']); planBinding(r, input);
  return sleepFreeze(structuredClone(input));
}
export type StateReplayActualRow = Readonly<{ sourceRefs: readonly Readonly<SourceRef>[]; rowBytes: string }>;
/** Called inside the original trainer.submit, BEFORE numeric consumption. All
 * selected rows, order, bytes, token costs and native sources must agree. This is
 * not a replacement for Store's final currentness/lease/revocation check. */
export function verifyStateReplayConsumption(recipe: SleepStateRecipe, rawRows: readonly StateReplayActualRow[],
  receivedPlan: SyntheticTrainingPlan) {
  const r = checkedRecipe(recipe), actualRows = sleepDataCopy(rawRows), plan = sleepDataCopy(receivedPlan);
  sleepKeys(plan, PLAN_KEYS); planBinding(r, plan);
  if (!Array.isArray(actualRows) || actualRows.length !== r.selected.length) sleepFail('CONSUMPTION_ROW_COUNT');
  const byKey = new Map(r.pool.map(e => [stateReplayRowKey(e), e]));
  let inputTokens = 0, lossTokens = 0;
  const rows = actualRows.map((actual, i) => {
    sleepKeys(actual, ['sourceRefs', 'rowBytes']);
    const selected = r.selected[i]!, expected = byKey.get(selected.rowKey)!;
    const row = readSleepTrainingRow(actual.rowBytes);
    if (!same(refs(actual.sourceRefs), expected.sourceRefs) || actual.rowBytes !== expected.rowBytes ||
        sleepBytesHash(actual.rowBytes) !== expected.exampleDigest) sleepFail('CONSUMPTION_ROW_BINDING');
    inputTokens += row.attentionMask.reduce((a, b) => a + b, 0);
    lossTokens += row.lossMask.reduce((a, b) => a + b, 0);
    return { rowKey: selected.rowKey, sourceRefs: expected.sourceRefs, row };
  });
  if (inputTokens !== r.usage.tokens) sleepFail('CONSUMPTION_TOKEN_COST');
  return sleepFreeze({ evidence: 'SYNTHETIC_ONLY' as const, serverExecution: 'UNKNOWN' as const,
    actualNumericProducer: 'causal-toy-softmax/v1' as const, inputTokens, lossTokens, rows,
    datasetDigest: r.datasetDigest, configDigest: r.configDigest, lossRecipe: r.policy.lossRecipe });
}
