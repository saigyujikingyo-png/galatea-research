import type { SourceRef } from './contracts.ts';
import type { InboxUtf8Range } from './text-instance-inbox-journal.ts';
import { fail, refs, text } from './validation.ts';

/** NLI order is entailment, neutral, contradiction. These are model estimates, not source truth. */
export type ClaimLabel = 'support' | 'uncertain' | 'contradiction';
export type NliLogits = readonly [number, number, number];
export type ClaimProbabilities = Readonly<{ support: number; uncertain: number; contradiction: number }>;
export type ClaimCitation = Readonly<{ sourceRef: Readonly<SourceRef>; range: InboxUtf8Range; exactText: string }>;
export type ClaimEvidence = ClaimCitation & Readonly<{
  sourceText: string;
  nliLogits: NliLogits | null;
  claimEmbedding: readonly number[] | null;
  evidenceEmbedding: readonly number[] | null;
  missing: Readonly<{ nli: boolean; embedding: boolean }>;
  /** Bind externally computed scores to the exact, untranslated ordered pair. */
  scoreBinding: Readonly<{ claimText: string; evidenceText: string; nliModelKey: string | null }>;
}>;
export type ClaimCandidate = Readonly<{ id: string; text: string; language: string; evidence: readonly ClaimEvidence[] }>;
export type ClaimCalibration = Readonly<{ modelKey: string; temperature: number }>;
export type ClaimPolicy = Readonly<{ supportThreshold: number; contradictionThreshold: number; conflictThreshold: number }>;
export const DEFAULT_CLAIM_POLICY: ClaimPolicy = Object.freeze({ supportThreshold: 0.9, contradictionThreshold: 0.8, conflictThreshold: 0.5 });
export type ClaimEvidenceAssessment = Readonly<{
  citation: ClaimCitation; probabilities: ClaimProbabilities | null; cosine: number | null;
  entropy: number | null; missingNli: boolean;
}>;
export type ClaimAssessment = Readonly<{
  id: string; text: string; language: string; classification: ClaimLabel;
  action: 'select' | 'lookup' | 'retain-uncertain';
  reason: 'supported' | 'contradicted' | 'conflicting-evidence' | 'missing-nli' | 'low-confidence' | 'no-evidence';
  /** Max witness scores, NOT a probability distribution across documents. No independence assumption. */
  supportScore: number | null; contradictionScore: number | null;
  /** 1 - decisive witness probability; unresolved claims have risk 1. Not a calibrated global error bound. */
  risk: number; observedNli: number; missingNli: number;
  citations: readonly ClaimCitation[]; conflictRefs: readonly Readonly<SourceRef>[];
  recheckRefs: readonly Readonly<SourceRef>[]; evidence: readonly ClaimEvidenceAssessment[];
}>;
export type ClaimCalibrationSample = Readonly<{
  id: string; family: string; split: 'dev' | 'holdout'; modelKey: string; logits: NliLogits; expected: ClaimLabel;
}>;
export type ClaimThresholdSample = Omit<ClaimCalibrationSample, 'logits'> & Readonly<{ logits: NliLogits | null }>;
const LABELS: readonly ClaimLabel[] = ['support', 'uncertain', 'contradiction'];

function finite(value: number): void { if (!Number.isFinite(value)) fail('INVALID_CLAIM_SCORE'); }
function logits(value: NliLogits): void {
  if (!Array.isArray(value) || value.length !== 3 || [0, 1, 2].some(i => !Number.isFinite(value[i]) || Math.abs(value[i]!) > 1e6)) fail('INVALID_CLAIM_LOGITS');
}
function calibration(value: ClaimCalibration): void {
  text(value.modelKey, 512);
  if (!Number.isFinite(value.temperature) || value.temperature < 0.05 || value.temperature > 20) fail('INVALID_CLAIM_TEMPERATURE');
}
function policy(value: ClaimPolicy): void {
  for (const threshold of [value.supportThreshold, value.contradictionThreshold]) {
    if (!Number.isFinite(threshold) || threshold < 0.5 || threshold > 1) fail('INVALID_CLAIM_THRESHOLD');
  }
  if (!Number.isFinite(value.conflictThreshold) || value.conflictThreshold < 0.5
    || value.conflictThreshold > Math.min(value.supportThreshold, value.contradictionThreshold)) fail('INVALID_CLAIM_THRESHOLD');
}
function cleanText(value: string, max = 32768): void {
  text(value, max);
  if (value.trim().length === 0 || Buffer.from(value, 'utf8').toString('utf8') !== value) fail('INVALID_CLAIM_TEXT');
}
function citation(e: ClaimEvidence): ClaimCitation {
  refs([{ ...e.sourceRef }]); cleanText(e.sourceText); cleanText(e.exactText);
  const r = e.range, bytes = Buffer.from(e.sourceText, 'utf8');
  if (r.unit !== 'UTF8_BYTES' || !Number.isSafeInteger(r.startInclusive) || !Number.isSafeInteger(r.endExclusive)
    || r.startInclusive < 0 || r.endExclusive <= r.startInclusive || r.endExclusive > bytes.length
    || !bytes.subarray(r.startInclusive, r.endExclusive).equals(Buffer.from(e.exactText, 'utf8'))) fail('CLAIM_CITATION_MISMATCH');
  return Object.freeze({ sourceRef: Object.freeze({ id: e.sourceRef.id, revision: e.sourceRef.revision }),
    range: Object.freeze({ unit: 'UTF8_BYTES' as const, startInclusive: r.startInclusive, endExclusive: r.endExclusive }), exactText: e.exactText });
}

export function calibratedClaimProbabilities(value: NliLogits, temperature = 1): ClaimProbabilities {
  logits(value); calibration({ modelKey: 'numeric-input', temperature });
  const max = Math.max(...value), exp = value.map(v => Math.exp((v - max) / temperature));
  const sum = exp[0]! + exp[1]! + exp[2]!;
  return Object.freeze({ support: exp[0]! / sum, uncertain: exp[1]! / sum, contradiction: exp[2]! / sum });
}

/** Stable cosine; zero norms are missing information, not dissimilarity. */
export function claimCosine(a: readonly number[], b: readonly number[]): number | null {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length === 0 || a.length !== b.length || a.length > 16384) fail('INVALID_CLAIM_EMBEDDING');
  for (let i = 0; i < a.length; i++) { finite(a[i]!); finite(b[i]!); }
  const ma = Math.max(...a.map(Math.abs)), mb = Math.max(...b.map(Math.abs));
  if (ma === 0 || mb === 0) return null;
  let dot = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i]! / ma, y = b[i]! / mb; dot += x * y; aa += x * x; bb += y * y; }
  return Math.max(-1, Math.min(1, dot / Math.sqrt(aa * bb)));
}

function assessEvidence(claim: ClaimCandidate, e: ClaimEvidence, c: ClaimCalibration): ClaimEvidenceAssessment {
  const bound = citation(e);
  if (typeof e.missing.nli !== 'boolean' || typeof e.missing.embedding !== 'boolean'
    || e.missing.nli !== (e.nliLogits === null)
    || (e.missing.embedding ? e.claimEmbedding !== null || e.evidenceEmbedding !== null : e.claimEmbedding === null || e.evidenceEmbedding === null)) fail('CLAIM_MASK_MISMATCH');
  if (e.scoreBinding.claimText !== claim.text || e.scoreBinding.evidenceText !== e.exactText) fail('CLAIM_SCORE_BINDING_MISMATCH');
  if (!e.missing.nli && e.scoreBinding.nliModelKey !== c.modelKey) fail('CLAIM_MODEL_MISMATCH');
  const probabilities = e.nliLogits === null ? null : calibratedClaimProbabilities(e.nliLogits, c.temperature);
  const cosine = e.missing.embedding ? null : claimCosine(e.claimEmbedding!, e.evidenceEmbedding!);
  const entropy = probabilities === null ? null : -LABELS.reduce((sum, label) => {
    const p = probabilities[label]; return sum + (p === 0 ? 0 : p * Math.log(p));
  }, 0) / Math.log(3);
  return Object.freeze({ citation: bound, probabilities, cosine, entropy, missingNli: e.missing.nli });
}
function uniqueRefs(input: readonly Readonly<SourceRef>[]): readonly Readonly<SourceRef>[] {
  const result = new Map<string, Readonly<SourceRef>>();
  for (const ref of input) result.set(JSON.stringify([ref.id, ref.revision]), ref);
  return Object.freeze([...result.values()]);
}

/** Pure numerical consumer of already authorized source text. It neither reads nor changes Store authority. */
export function assessClaims(input: Readonly<{
  claims: readonly ClaimCandidate[]; calibration: ClaimCalibration; policy?: ClaimPolicy;
}>): readonly ClaimAssessment[] {
  calibration(input.calibration); const thresholds = input.policy ?? DEFAULT_CLAIM_POLICY; policy(thresholds);
  if (!Array.isArray(input.claims) || input.claims.length > 128) fail('INVALID_CLAIM_BATCH');
  const ids = new Set<string>();
  return Object.freeze(input.claims.map(claim => {
    text(claim.id, 256); cleanText(claim.text, 4096); text(claim.language, 32);
    if (ids.has(claim.id)) fail('DUPLICATE_CLAIM_ID'); ids.add(claim.id);
    if (!Array.isArray(claim.evidence) || claim.evidence.length > 128) fail('INVALID_CLAIM_EVIDENCE');
    const unique = new Map<string, ClaimEvidenceAssessment>(), sourceBodies = new Map<string, string>();
    for (const raw of claim.evidence) {
      const e = assessEvidence(claim, raw, input.calibration), c = e.citation;
      const sourceKey = JSON.stringify([c.sourceRef.id, c.sourceRef.revision]);
      if (sourceBodies.has(sourceKey) && sourceBodies.get(sourceKey) !== raw.sourceText) fail('CLAIM_SOURCE_BODY_MISMATCH');
      sourceBodies.set(sourceKey, raw.sourceText);
      const key = JSON.stringify([sourceKey, c.range.startInclusive, c.range.endExclusive]);
      if (unique.has(key) && JSON.stringify(unique.get(key)) !== JSON.stringify(e)) fail('CONFLICTING_DUPLICATE_CLAIM_SCORE');
      unique.set(key, e);
    }
    const evidence = [...unique.values()];
    const observed = evidence.filter(e => e.probabilities !== null), missing = evidence.length - observed.length;
    const supportScore = Math.max(0, ...observed.map(e => e.probabilities!.support));
    const contradictionScore = Math.max(0, ...observed.map(e => e.probabilities!.contradiction));
    const conflicting = supportScore >= thresholds.conflictThreshold && contradictionScore >= thresholds.conflictThreshold;
    let classification: ClaimLabel = 'uncertain', reason: ClaimAssessment['reason'] = 'low-confidence';
    if (evidence.length === 0) reason = 'no-evidence';
    else if (conflicting) reason = 'conflicting-evidence';
    else if (missing > 0) reason = 'missing-nli';
    else if (supportScore >= thresholds.supportThreshold) { classification = 'support'; reason = 'supported'; }
    else if (contradictionScore >= thresholds.contradictionThreshold) { classification = 'contradiction'; reason = 'contradicted'; }
    const selected = classification === 'uncertain' ? [] : observed.filter(e => e.probabilities![classification] >= thresholds[classification === 'support' ? 'supportThreshold' : 'contradictionThreshold']);
    const conflictRefs = uniqueRefs(observed.filter(e => e.probabilities!.contradiction >= thresholds.conflictThreshold).map(e => e.citation.sourceRef));
    const recheck = classification === 'support' ? [] : [...evidence].sort((a, b) => {
      const priority = (v: ClaimEvidenceAssessment): number => v.missingNli ? 3 : v.probabilities!.contradiction >= thresholds.conflictThreshold ? 2 : 1;
      return priority(b) - priority(a) || (b.cosine ?? -2) - (a.cosine ?? -2);
    }).map(e => e.citation);
    return Object.freeze({ id: claim.id, text: claim.text, language: claim.language, classification,
      action: classification === 'support' ? 'select' : evidence.length > 0 ? 'lookup' : 'retain-uncertain', reason,
      supportScore: observed.length === 0 ? null : supportScore, contradictionScore: observed.length === 0 ? null : contradictionScore,
      risk: classification === 'support' ? 1 - supportScore : classification === 'contradiction' ? 1 - contradictionScore : 1,
      observedNli: observed.length, missingNli: missing, citations: Object.freeze(selected.map(e => e.citation)),
      conflictRefs, recheckRefs: uniqueRefs(recheck.map(c => c.sourceRef)), evidence: Object.freeze(evidence) });
  }));
}

/** Selection and conflict worklists only; caller retains existing output/source/TTL/once checks. */
export function selectClaimCandidates(results: readonly ClaimAssessment[]): Readonly<{
  selected: readonly ClaimAssessment[]; uncertain: readonly ClaimAssessment[];
  conflicts: readonly ClaimAssessment[]; recheckRefs: readonly Readonly<SourceRef>[];
}> {
  return Object.freeze({ selected: Object.freeze(results.filter(r => r.classification === 'support').sort((a, b) => a.risk - b.risk || a.id.localeCompare(b.id))),
    uncertain: Object.freeze(results.filter(r => r.classification === 'uncertain')),
    conflicts: Object.freeze(results.filter(r => r.conflictRefs.length > 0)),
    recheckRefs: uniqueRefs(results.flatMap(r => r.recheckRefs)) });
}

function development(samples: readonly ClaimThresholdSample[], modelKey: string, allowMissing = false): void {
  text(modelKey, 512);
  if (!Array.isArray(samples) || samples.length < 3 || samples.length > 100000) fail('INVALID_CLAIM_CALIBRATION_SET');
  const ids = new Set<string>(), families = new Set<string>(), labels = new Set<ClaimLabel>();
  for (const row of samples) {
    text(row.id, 256); text(row.family, 256);
    if (row.logits === null) { if (!allowMissing) fail('INVALID_CLAIM_CALIBRATION_SET'); } else logits(row.logits);
    if (row.split !== 'dev') fail('CLAIM_HOLDOUT_NOT_FOR_FITTING');
    if (row.modelKey !== modelKey || ids.has(row.id) || !LABELS.includes(row.expected)) fail('INVALID_CLAIM_CALIBRATION_SET');
    ids.add(row.id); families.add(row.family); labels.add(row.expected);
  }
  if (families.size < 2 || labels.size !== 3) fail('INSUFFICIENT_CLAIM_CALIBRATION_COVERAGE');
}
function meanNll(samples: readonly ClaimCalibrationSample[], temperature: number): number {
  return samples.reduce((sum, row) => {
    const max = Math.max(...row.logits), shifted = row.logits.map(v => (v - max) / temperature);
    return sum + Math.log(shifted.reduce((s, v) => s + Math.exp(v), 0)) - shifted[LABELS.indexOf(row.expected)]!;
  }, 0) / samples.length;
}

/** Scalar inverse-temperature NLL is convex. Bisection solves its derivative on [0.05,20]. */
export function fitClaimCalibration(samples: readonly ClaimCalibrationSample[], modelKey: string): ClaimCalibration & Readonly<{
  families: readonly string[]; sampleCount: number; nllBefore: number; nllAfter: number;
}> {
  development(samples, modelKey);
  const derivative = (beta: number): number => samples.reduce((sum, row) => {
    const max = Math.max(...row.logits), z = row.logits.map(v => v - max);
    const p = calibratedClaimProbabilities(row.logits, 1 / beta);
    return sum + z.reduce((s, v, i) => s + v * p[LABELS[i]!], 0) - z[LABELS.indexOf(row.expected)]!;
  }, 0) / samples.length;
  let low = 0.05, high = 20;
  if (derivative(low) >= 0) high = low;
  else if (derivative(high) <= 0) low = high;
  else for (let i = 0; i < 72; i++) {
    const mid = (low + high) / 2;
    if (derivative(mid) < 0) low = mid; else high = mid;
  }
  const temperature = 1 / ((low + high) / 2), nllBefore = meanNll(samples, 1), nllAfter = meanNll(samples, temperature);
  return Object.freeze({ modelKey, temperature, families: Object.freeze([...new Set(samples.map(s => s.family))].sort()),
    sampleCount: samples.length, nllBefore, nllAfter });
}

type OperatingRates = Readonly<{ falsePositiveRate: number; detectionRate: number; truePositive: number; falsePositive: number;
  positiveDenominator: number; negativeDenominator: number }>;
export type ClaimThresholdFit = Readonly<{ policy: ClaimPolicy; support: OperatingRates;
  contradiction: OperatingRates; missingScores: number; meetsDevelopmentTargets: boolean }>;

/** Dev-only operating point. Empirical FPR is a selection criterion, never a population guarantee. */
export function fitClaimThresholds(samples: readonly ClaimThresholdSample[], c: ClaimCalibration,
  maxFalsePositiveRate = 0.1, minDetectionRate = 0.8): ClaimThresholdFit {
  calibration(c); development(samples, c.modelKey, true);
  for (const value of [maxFalsePositiveRate, minDetectionRate]) if (!Number.isFinite(value) || value < 0 || value > 1) fail('INVALID_CLAIM_TARGET');
  const scored = samples.map(row => ({ expected: row.expected, p: row.logits === null ? null : calibratedClaimProbabilities(row.logits, c.temperature) }));
  const fit = (label: 'support' | 'contradiction') => {
    const positives = scored.filter(row => row.expected === label).length, negatives = scored.length - positives;
    let best = { threshold: 1, falsePositiveRate: 0, detectionRate: -1, truePositive: 0, falsePositive: 0,
      positiveDenominator: positives, negativeDenominator: negatives };
    // Sweep sorted breakpoints in O(n log n); missing rows stay in both original denominators.
    const other = label === 'support' ? 'contradiction' : 'support';
    const eligible = scored.flatMap(row => row.p !== null && row.p[label] >= 0.5 && row.p[other] < 0.5
      ? [{ score: row.p[label], positive: row.expected === label }] : []).sort((a, b) => b.score - a.score);
    const grid = [...new Set([0.5, 1, ...eligible.map(row => row.score)])].sort((a, b) => b - a);
    let cursor = 0, tp = 0, fp = 0;
    for (const threshold of grid) {
      while (cursor < eligible.length && eligible[cursor]!.score >= threshold) {
        if (eligible[cursor]!.positive) tp++; else fp++; cursor++;
      }
      const falsePositiveRate = fp / negatives, detectionRate = tp / positives;
      if (falsePositiveRate <= maxFalsePositiveRate && (detectionRate > best.detectionRate
        || (detectionRate === best.detectionRate && falsePositiveRate < best.falsePositiveRate))) best = { threshold, falsePositiveRate, detectionRate,
          truePositive: tp, falsePositive: fp, positiveDenominator: positives, negativeDenominator: negatives };
    }
    // No feasible threshold (including saturated wrong probabilities) must remain a recorded failed fit.
    if (best.detectionRate < 0) {
      const atOne = scored.filter(row => row.p !== null && row.p[label] >= 1), tp = atOne.filter(row => row.expected === label).length;
      return { threshold: 1, falsePositiveRate: (atOne.length - tp) / negatives, detectionRate: tp / positives,
        truePositive: tp, falsePositive: atOne.length - tp, positiveDenominator: positives, negativeDenominator: negatives };
    }
    return best;
  };
  const support = fit('support'), contradiction = fit('contradiction');
  return Object.freeze({ policy: Object.freeze({ supportThreshold: support.threshold, contradictionThreshold: contradiction.threshold, conflictThreshold: 0.5 }),
    support: Object.freeze({ falsePositiveRate: support.falsePositiveRate, detectionRate: support.detectionRate, truePositive: support.truePositive,
      falsePositive: support.falsePositive, positiveDenominator: support.positiveDenominator, negativeDenominator: support.negativeDenominator }),
    contradiction: Object.freeze({ falsePositiveRate: contradiction.falsePositiveRate, detectionRate: contradiction.detectionRate, truePositive: contradiction.truePositive,
      falsePositive: contradiction.falsePositive, positiveDenominator: contradiction.positiveDenominator, negativeDenominator: contradiction.negativeDenominator }),
    missingScores: scored.filter(row => row.p === null).length,
    meetsDevelopmentTargets: [support, contradiction].every(v => v.falsePositiveRate <= maxFalsePositiveRate && v.detectionRate >= minDetectionRate) });
}
