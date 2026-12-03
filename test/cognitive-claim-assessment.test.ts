import assert from 'node:assert/strict';
import test from 'node:test';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, existsSync, realpathSync, mkdtempSync, mkdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { assessClaims, calibratedClaimProbabilities, claimCosine, DEFAULT_CLAIM_POLICY,
  fitClaimCalibration, fitClaimThresholds, selectClaimCandidates } from '../src/cognitive-claim-assessment.ts';
import type { ClaimCalibrationSample, ClaimCandidate, ClaimEvidence, ClaimLabel, ClaimPolicy,
  ClaimProbabilities, ClaimThresholdFit, ClaimThresholdSample, NliLogits } from '../src/cognitive-claim-assessment.ts';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const protocolPath = resolve(root, 'research/core-claims/PROTOCOL.md');
const labels: readonly ClaimLabel[] = ['support', 'uncertain', 'contradiction'];
const modelKey = 'synthetic-arithmetic-only';
const sha = (bytes: string | Buffer): string => createHash('sha256').update(bytes).digest('hex');
type Pair = { id: string; family: string; split: 'dev' | 'holdout'; language: string; claim: string; evidence: string; truth: ClaimLabel };
type Score = { id: string; claimText: string; evidenceText: string; logits: NliLogits | null;
  claimEmbedding: number[] | null; evidenceEmbedding: number[] | null };
type ScoreFile = { version: 1; corpusSha256: string; nliModelKey: string; embeddingModelKey: string; rows: Score[] };
type CosineFit = { means: number[]; variances: number[]; priors: number[] };
type FrozenFit = { version: 1; corpusSha256: string; kernelSha256: string; evaluatorSha256: string; devScoresSha256: string;
  nliModelKey: string; embeddingModelKey: string; devFamilies: string[];
  calibrated: { temperature: number; thresholds: ClaimThresholdFit; nllBefore: number; nllAfter: number } | null;
  uncalibrated: { thresholds: ClaimThresholdFit } | null;
  cosine: { fit: CosineFit; thresholds: ClaimThresholdFit } | null };

function corpus(): Pair[] {
  const source = readFileSync(protocolPath, 'utf8'), marker = '```json\n', start = source.indexOf(marker);
  assert.ok(start >= 0);
  const data = JSON.parse(source.slice(start + marker.length, source.indexOf('\n```', start))) as {
    version: number; families: { id: string; split: 'dev' | 'holdout'; languages: { language: string; claim: string;
      support: string; contradiction: string; uncertain: string }[] }[] };
  assert.equal(data.version, 1);
  return data.families.flatMap(f => f.languages.flatMap(l => labels.map(truth => ({ id: f.id + '.' + l.language + '.' + truth,
    family: f.id, split: f.split, language: l.language, claim: l.claim, evidence: l[truth], truth }))));
}
function evidence(claimText: string, value: NliLogits | null, id = 'source-A', exactText = 'Synthetic evidence.'): ClaimEvidence {
  return { sourceRef: { id, revision: 1 }, sourceText: exactText,
    range: { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(exactText) }, exactText,
    nliLogits: value, claimEmbedding: null, evidenceEmbedding: null, missing: { nli: value === null, embedding: true },
    scoreBinding: { claimText, evidenceText: exactText, nliModelKey: value === null ? null : modelKey } };
}
function candidate(value: NliLogits | null, id = 'claim-A'): ClaimCandidate {
  const text = 'An original claim.';
  return { id, text, language: 'en', evidence: [evidence(text, value)] };
}
function assess(claims: readonly ClaimCandidate[], p: ClaimPolicy = DEFAULT_CLAIM_POLICY) {
  return assessClaims({ claims, calibration: { modelKey, temperature: 1 }, policy: p });
}
function sample(id: string, value: NliLogits, expected: ClaimLabel, family = 'family-' + id): ClaimCalibrationSample {
  return { id, family, split: 'dev', modelKey, logits: value, expected };
}
function observedSamples(pairs: Pair[], scores: ScoreFile): ClaimCalibrationSample[] {
  const byId = new Map(scores.rows.map(row => [row.id, row]));
  return pairs.flatMap(pair => {
    const row = byId.get(pair.id)!;
    return row.logits === null ? [] : [{ id: pair.id, family: pair.family, split: pair.split, modelKey: scores.nliModelKey,
      logits: row.logits, expected: pair.truth }];
  });
}
function loadScores(path: string, split: 'dev' | 'holdout'): { data: ScoreFile; pairs: Pair[]; digest: string } {
  const bytes = readFileSync(path), data = JSON.parse(bytes.toString('utf8')) as ScoreFile;
  assert.equal(data.version, 1); assert.equal(data.corpusSha256, sha(readFileSync(protocolPath)));
  assert.ok(typeof data.nliModelKey === 'string' && data.nliModelKey.length > 0);
  assert.ok(typeof data.embeddingModelKey === 'string' && data.embeddingModelKey.length > 0);
  const pairs = corpus().filter(pair => pair.split === split), byId = new Map(pairs.map(pair => [pair.id, pair]));
  assert.equal(data.rows.length, pairs.length, 'Every expected row, including missing scores, must be retained');
  const seen = new Set<string>();
  for (const row of data.rows) {
    assert.deepEqual(Object.keys(row).sort(), ['claimEmbedding', 'claimText', 'evidenceEmbedding', 'evidenceText', 'id', 'logits']);
    assert.ok(!seen.has(row.id), 'Duplicate score row'); seen.add(row.id);
    const pair = byId.get(row.id); assert.ok(pair, 'Unexpected split or row');
    assert.equal(row.claimText, pair.claim); assert.equal(row.evidenceText, pair.evidence);
    assert.equal(row.claimEmbedding === null, row.evidenceEmbedding === null);
    if (row.logits !== null) calibratedClaimProbabilities(row.logits);
    if (row.claimEmbedding !== null) claimCosine(row.claimEmbedding, row.evidenceEmbedding!);
  }
  return { data, pairs, digest: sha(bytes) };
}
function cosineFit(pairs: Pair[], rows: Score[]): CosineFit | null {
  const byId = new Map(rows.map(r => [r.id, r]));
  const groups = labels.map(label => pairs.filter(p => p.truth === label).flatMap(p => {
    const r = byId.get(p.id)!, cosine = r.claimEmbedding === null ? null : claimCosine(r.claimEmbedding, r.evidenceEmbedding!);
    return cosine === null ? [] : [cosine];
  }));
  if (groups.some(g => g.length === 0)) return null;
  const total = groups.reduce((n, g) => n + g.length, 0), means = groups.map(g => g.reduce((a, b) => a + b, 0) / g.length);
  return { means, variances: groups.map((g, i) => Math.max(1e-4, g.reduce((s, v) => s + (v - means[i]!) ** 2, 0) / g.length)),
    priors: groups.map(g => g.length / total) };
}
function cosineLogits(row: Score, fit: CosineFit): NliLogits | null {
  const value = row.claimEmbedding === null ? null : claimCosine(row.claimEmbedding, row.evidenceEmbedding!);
  return value === null ? null : labels.map((_, i) => Math.log(fit.priors[i]!) - 0.5 * Math.log(fit.variances[i]!)
    - (value - fit.means[i]!) ** 2 / (2 * fit.variances[i]!)) as unknown as NliLogits;
}
function fitAll(data: ScoreFile, pairs: Pair[], digest: string): FrozenFit {
  const samples = observedSamples(pairs, data), enough = new Set(samples.map(s => s.expected)).size === 3
    && new Set(samples.map(s => s.family)).size >= 2;
  const c = enough ? fitClaimCalibration(samples, data.nliModelKey) : null;
  const cosine = cosineFit(pairs, data.rows), byId = new Map(data.rows.map(r => [r.id, r]));
  const thresholdSamples: ClaimThresholdSample[] = pairs.map(pair => ({ id: pair.id, family: pair.family, split: pair.split,
    modelKey: data.nliModelKey, expected: pair.truth, logits: byId.get(pair.id)!.logits }));
  const cosineSamples: ClaimThresholdSample[] = cosine === null ? [] : pairs.map(pair => {
    const value = cosineLogits(byId.get(pair.id)!, cosine);
    return { id: pair.id, family: pair.family, split: pair.split, expected: pair.truth, logits: value, modelKey: data.embeddingModelKey };
  });
  return { version: 1, corpusSha256: sha(readFileSync(protocolPath)), kernelSha256: sha(readFileSync(resolve(root, 'src/cognitive-claim-assessment.ts'))),
    evaluatorSha256: sha(readFileSync(fileURLToPath(import.meta.url))), devScoresSha256: digest,
    nliModelKey: data.nliModelKey, embeddingModelKey: data.embeddingModelKey,
    devFamilies: [...new Set(pairs.map(p => p.family))].sort(),
    calibrated: c === null ? null : { temperature: c.temperature, thresholds: fitClaimThresholds(thresholdSamples, c), nllBefore: c.nllBefore, nllAfter: c.nllAfter },
    uncalibrated: samples.length > 0 ? { thresholds: fitClaimThresholds(thresholdSamples, { modelKey: data.nliModelKey, temperature: 1 }) } : null,
    cosine: cosine !== null && new Set(cosineSamples.map(s => s.family)).size >= 2
      ? { fit: cosine, thresholds: fitClaimThresholds(cosineSamples, { modelKey: data.embeddingModelKey, temperature: 1 }) } : null };
}
function classifyCosineBaseline(p: ClaimProbabilities | null, thresholds: ClaimPolicy): ClaimLabel {
  if (p === null || (p.support >= thresholds.conflictThreshold && p.contradiction >= thresholds.conflictThreshold)) return 'uncertain';
  return p.support >= thresholds.supportThreshold ? 'support' : p.contradiction >= thresholds.contradictionThreshold ? 'contradiction' : 'uncertain';
}
function wilson(success: number, n: number): readonly [number, number] | null {
  if (n === 0) return null;
  const z = 1.959963984540054, rate = success / n, d = 1 + z * z / n;
  const center = (rate + z * z / (2 * n)) / d, margin = z * Math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / d;
  return [Math.max(0, center - margin), Math.min(1, center + margin)];
}
function logLoss(value: NliLogits, truth: ClaimLabel, temperature: number): number {
  const max = Math.max(...value), centered = value.map(v => (v - max) / temperature);
  return Math.log(centered.reduce((sum, v) => sum + Math.exp(v), 0)) - centered[labels.indexOf(truth)]!;
}
function metrics(rows: { truth: ClaimLabel; prediction: ClaimLabel; p: ClaimProbabilities | null; logLoss: number | null }[]) {
  const confusion = labels.map(truth => labels.map(prediction => rows.filter(r => r.truth === truth && r.prediction === prediction).length));
  const rates = (label: ClaimLabel) => {
    const positives = rows.filter(r => r.truth === label).length, negatives = rows.length - positives;
    const tp = rows.filter(r => r.truth === label && r.prediction === label).length;
    const fp = rows.filter(r => r.truth !== label && r.prediction === label).length;
    return { truePositive: tp, falsePositive: fp, positiveDenominator: positives, negativeDenominator: negatives,
      detection: positives === 0 ? null : tp / positives, falsePositiveRate: negatives === 0 ? null : fp / negatives,
      detection95: wilson(tp, positives), falsePositive95: wilson(fp, negatives) };
  };
  const observed = rows.filter(r => r.p !== null), bins = Array.from({ length: 10 }, () => ({ n: 0, correct: 0, confidence: 0 }));
  let nll = 0, brier = 0;
  for (const row of observed) {
    const p = row.p!, best = [...labels].sort((a, b) => p[b] - p[a])[0]!, confidence = p[best];
    assert.ok(row.logLoss !== null && Number.isFinite(row.logLoss)); nll += row.logLoss;
    brier += labels.reduce((s, l) => s + (p[l] - Number(l === row.truth)) ** 2, 0);
    const bin = bins[Math.min(9, Math.floor(confidence * 10))]!;
    bin.n++; bin.correct += Number(best === row.truth); bin.confidence += confidence;
  }
  const support = rates('support'), contradiction = rates('contradiction');
  const unknown = rows.filter(r => r.truth === 'uncertain');
  return { total: rows.length, confusionOrder: labels, confusion, support, contradiction,
    decisionCoverage: rows.length === 0 ? null : rows.filter(r => r.prediction !== 'uncertain').length / rows.length,
    observedScoreCount: observed.length, observedScoreCoverage: rows.length === 0 ? null : observed.length / rows.length,
    assertedOnUnknown: { count: unknown.filter(r => r.prediction !== 'uncertain').length, denominator: unknown.length },
    calibration: { denominator: observed.length, nll: observed.length === 0 ? null : nll / observed.length,
      brier: observed.length === 0 ? null : brier / observed.length,
      ece10: observed.length === 0 ? null : bins.reduce((s, b) => s + Math.abs(b.correct - b.confidence), 0) / observed.length },
    sampleTargetsPass: [support, contradiction].every(r => r.detection !== null && r.detection >= 0.8 && r.falsePositiveRate !== null && r.falsePositiveRate <= 0.1) };
}

function evaluateArms(data: ScoreFile, pairs: Pair[], fit: FrozenFit) {
  const byId = new Map(data.rows.map(r => [r.id, r]));
  return (['calibrated', 'uncalibrated', 'cosine'] as const).map(name => {
    const arm = fit[name];
    if (arm === null) return { name, status: 'NOT_RUN', reason: 'insufficient-development-scores' };
    const temperature = name === 'calibrated' ? fit.calibrated!.temperature : 1;
    const scored = pairs.map(pair => {
      const row = byId.get(pair.id)!, value = name === 'cosine' ? cosineLogits(row, fit.cosine!.fit) : row.logits;
      let p: ClaimProbabilities | null, prediction: ClaimLabel;
      if (name === 'cosine') {
        p = value === null ? null : calibratedClaimProbabilities(value, 1); prediction = classifyCosineBaseline(p, arm.thresholds.policy);
      } else {
        // Evaluate the actual exported kernel, including masks and exact citation/score binding.
        const result = assessClaims({ claims: [{ id: pair.id, text: pair.claim, language: pair.language, evidence: [{
          sourceRef: { id: pair.id, revision: 1 }, sourceText: pair.evidence, exactText: pair.evidence,
          range: { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(pair.evidence) },
          nliLogits: row.logits, claimEmbedding: row.claimEmbedding, evidenceEmbedding: row.evidenceEmbedding,
          missing: { nli: row.logits === null, embedding: row.claimEmbedding === null },
          scoreBinding: { claimText: row.claimText, evidenceText: row.evidenceText, nliModelKey: data.nliModelKey },
        }] }], calibration: { modelKey: data.nliModelKey, temperature }, policy: arm.thresholds.policy })[0]!;
        p = result.evidence[0]!.probabilities; prediction = result.classification;
      }
      return { id: pair.id, language: pair.language, truth: pair.truth, prediction,
        p, logLoss: value === null ? null : logLoss(value, pair.truth, temperature) };
    });
    const pooled = metrics(scored), byLanguage = ['en', 'zh', 'ja'].map(language => ({ language, ...metrics(scored.filter(r => r.language === language)) }));
    return { name, status: pooled.observedScoreCount === 0 ? 'NOT_RUN' : 'SCORES_EVALUATED', pooled, byLanguage,
      sampleTargetsPass: pooled.sampleTargetsPass && byLanguage.every(r => r.sampleTargetsPass),
      missingNli: data.rows.filter(r => r.logits === null).length,
      missingEmbedding: data.rows.filter(r => r.claimEmbedding === null || claimCosine(r.claimEmbedding, r.evidenceEmbedding!) === null).length,
      outcomes: scored.map(({ p, logLoss: loss, ...row }) => ({ ...row, probabilities: p, logLoss: loss })) };
  });
}
function pairedComparisons(arms: ReturnType<typeof evaluateArms>) {
  const candidateArm = arms.find(a => a.name === 'calibrated');
  return arms.filter(a => a.name !== 'calibrated').map(baseline => {
    if (!candidateArm?.outcomes || !baseline.outcomes) return { baseline: baseline.name, status: 'NOT_RUN' };
    let candidateOnlyCorrect = 0, baselineOnlyCorrect = 0, samePrediction = 0;
    const index = new Map(baseline.outcomes.map(r => [r.id, r]));
    for (const row of candidateArm.outcomes) {
      const other = index.get(row.id)!; assert.ok(other && other.truth === row.truth);
      const a = row.prediction === row.truth, b = other.prediction === other.truth;
      candidateOnlyCorrect += Number(a && !b); baselineOnlyCorrect += Number(b && !a);
      samePrediction += Number(row.prediction === other.prediction);
    }
    return { baseline: baseline.name, status: 'PAIRED_NUMERICAL_COMPARISON', denominator: candidateArm.outcomes.length,
      candidateOnlyCorrect, baselineOnlyCorrect, samePrediction,
      accuracyDifference: (candidateOnlyCorrect - baselineOnlyCorrect) / candidateArm.outcomes.length };
  });
}
function outputPath(directory: string, name: string): string {
  assert.ok(isAbsolute(directory), 'Explicit external evidence directory required');
  const actual = realpathSync(directory), fromRoot = relative(realpathSync(root), actual);
  assert.ok(fromRoot.startsWith('..') || isAbsolute(fromRoot), 'Evidence must be outside source tree');
  assert.ok(existsSync(resolve(actual, 'INDEX')), 'Create INDEX before running');
  const path = resolve(actual, name); assert.ok(!existsSync(path), 'Preserve previous artifacts'); return path;
}
function cli(args: string[]): void {
  if (args[0] === '--fit') {
    assert.equal(args.length, 3); const destination = outputPath(args[2]!, 'fit.json');
    const { data, pairs, digest } = loadScores(args[1]!, 'dev'), fitted = fitAll(data, pairs, digest);
    const result = { ...fitted, developmentMetrics: evaluateArms(data, pairs, fitted),
      acceptance: 'NUMERICAL_ONLY_MODEL_PROVENANCE_REQUIRES_ROOT_RECEIPT' };
    writeFileSync(destination, JSON.stringify(result, null, 2) + '\n', { flag: 'wx' });
    process.stdout.write(JSON.stringify({ artifact: destination, sha256: sha(readFileSync(destination)), holdout: 'NOT_RUN' }) + '\n');
  } else {
    assert.equal(args[0], '--evaluate'); assert.equal(args.length, 4);
    const destination = outputPath(args[3]!, 'evaluation.json'), bytes = readFileSync(args[2]!);
    const fit = JSON.parse(bytes.toString('utf8')) as FrozenFit;
    assert.equal(fit.version, 1); assert.equal(fit.corpusSha256, sha(readFileSync(protocolPath)));
    assert.equal(fit.kernelSha256, sha(readFileSync(resolve(root, 'src/cognitive-claim-assessment.ts'))));
    assert.equal(fit.evaluatorSha256, sha(readFileSync(fileURLToPath(import.meta.url))));
    assert.deepEqual(fit.devFamilies, [...new Set(corpus().filter(p => p.split === 'dev').map(p => p.family))].sort());
    const { data, pairs, digest } = loadScores(args[1]!, 'holdout');
    assert.equal(data.nliModelKey, fit.nliModelKey); assert.equal(data.embeddingModelKey, fit.embeddingModelKey);
    assert.ok(pairs.every(p => !fit.devFamilies.includes(p.family)));
    const arms = evaluateArms(data, pairs, fit);
    const result = { version: 1, fitSha256: sha(bytes), holdoutScoresSha256: digest, corpusSha256: fit.corpusSha256,
      kernelSha256: fit.kernelSha256, evaluatorSha256: fit.evaluatorSha256,
      acceptance: 'NUMERICAL_ONLY_MODEL_PROVENANCE_REQUIRES_ROOT_RECEIPT', arms, comparisons: pairedComparisons(arms) };
    writeFileSync(destination, JSON.stringify(result, null, 2) + '\n', { flag: 'wx' });
    process.stdout.write(JSON.stringify({ artifact: destination, sha256: sha(readFileSync(destination)) }) + '\n');
  }
}

if (process.argv[2] === '--fit' || process.argv[2] === '--evaluate') cli(process.argv.slice(2));
else {
  test('stable softmax matches an analytical distribution and ignores additive offsets', () => {
    const p = calibratedClaimProbabilities([Math.log(2), Math.log(3), Math.log(5)]);
    assert.ok(Math.abs(p.support - 0.2) < 1e-14); assert.ok(Math.abs(p.uncertain - 0.3) < 1e-14);
    assert.ok(Math.abs(p.contradiction - 0.5) < 1e-14);
    assert.deepEqual(calibratedClaimProbabilities([1000000, 999999, 999998]), calibratedClaimProbabilities([2, 1, 0]));
    assert.ok(calibratedClaimProbabilities([5, 0, -2], 2).support < calibratedClaimProbabilities([5, 0, -2], 1).support);
  });
  test('temperature fitting improves overconfident dev NLL and matches a separate grid oracle', () => {
    const rows = [sample('a', [8, 0, 0], 'support'), sample('b', [8, 0, 0], 'contradiction'),
      sample('c', [0, 8, 0], 'uncertain'), sample('d', [0, 0, 8], 'contradiction'), sample('e', [0, 0, 8], 'support')];
    const fit = fitClaimCalibration(rows, modelKey);
    assert.ok(fit.temperature > 1 && fit.nllAfter < fit.nllBefore);
    let gridMinimum = Infinity;
    for (let i = 0; i <= 2000; i++) {
      const temperature = 0.05 + 19.95 * i / 2000;
      const loss = rows.reduce((sum, row) => sum + logLoss(row.logits, row.expected, temperature), 0) / rows.length;
      gridMinimum = Math.min(gridMinimum, loss);
    }
    assert.ok(fit.nllAfter <= gridMinimum + 1e-12);
    assert.throws(() => fitClaimCalibration([{ ...rows[0]!, split: 'holdout' }, ...rows.slice(1)], modelKey), /CLAIM_HOLDOUT_NOT_FOR_FITTING/);
    assert.throws(() => fitClaimCalibration([{ ...rows[0]!, modelKey: 'different' }, ...rows.slice(1)], modelKey), /INVALID_CLAIM_CALIBRATION_SET/);
  });
  test('dev operating points expose an infeasible saturated-error target', () => {
    const rows = [sample('a', [1000, 0, 0], 'support'), sample('b', [1000, 0, 0], 'contradiction'), sample('c', [0, 1000, 0], 'uncertain')];
    const fit = fitClaimThresholds(rows, { modelKey, temperature: 1 });
    assert.equal(fit.meetsDevelopmentTargets, false); assert.equal(fit.support.falsePositiveRate, 0.5);
  });
  test('cosine handles scale and zero norms without making a semantic decision', () => {
    assert.ok(Math.abs(claimCosine([1e300, 0], [1e300, 1e300])! - Math.SQRT1_2) < 1e-14);
    assert.equal(claimCosine([0, 0], [1, 1]), null);
    const c = candidate([0, 0, 8]), e = c.evidence[0]!;
    const result = assess([{ ...c, evidence: [{ ...e, claimEmbedding: [1, 2], evidenceEmbedding: [1, 2], missing: { nli: false, embedding: false } }] }])[0]!;
    assert.equal(result.evidence[0]!.cosine, 1); assert.equal(result.classification, 'contradiction');
  });
  test('strong opposing witnesses preserve conflict instead of averaging or taking a majority', () => {
    const c = candidate([9, 0, 0]);
    const result = assess([{ ...c, evidence: [...c.evidence, evidence(c.text, [0, 0, 9], 'source-B')] }])[0]!;
    assert.equal(result.classification, 'uncertain'); assert.equal(result.reason, 'conflicting-evidence');
    assert.equal(result.risk, 1); assert.equal(result.action, 'lookup');
    assert.deepEqual(result.conflictRefs, [{ id: 'source-B', revision: 1 }]); assert.equal(result.citations.length, 0);
  });
  test('duplicate citations cannot increase confidence or hide contradictory score reuse', () => {
    const c = candidate([3, 1, 0]), one = assess([c])[0]!;
    const many = assess([{ ...c, evidence: Array.from({ length: 40 }, () => c.evidence[0]!) }])[0]!;
    assert.deepEqual(many, one);
    assert.throws(() => assess([{ ...c, evidence: [...c.evidence, { ...c.evidence[0]!, nliLogits: [0, 0, 3] }] }]), /CONFLICTING_DUPLICATE_CLAIM_SCORE/);
    const e = c.evidence[0]!;
    assert.throws(() => assess([{ ...c, evidence: [e, { ...e, sourceText: e.sourceText + ' changed suffix' }] }]), /CLAIM_SOURCE_BODY_MISMATCH/);
  });
  test('missing NLI remains uncertain even with a strong known witness or cosine 1', () => {
    const c = candidate([9, 0, 0]), missing = evidence(c.text, null, 'source-B');
    const result = assess([{ ...c, evidence: [...c.evidence, missing] }])[0]!;
    assert.equal(result.classification, 'uncertain'); assert.equal(result.missingNli, 1); assert.equal(result.observedNli, 1);
    assert.equal(result.recheckRefs[0]!.id, 'source-B');
    const only = assess([{ ...c, evidence: [{ ...missing, claimEmbedding: [1], evidenceEmbedding: [1], missing: { nli: true, embedding: false } }] }])[0]!;
    assert.equal(only.classification, 'uncertain'); assert.equal(only.evidence[0]!.probabilities, null);
    assert.equal(only.supportScore, null); assert.equal(only.contradictionScore, null);
    assert.equal(assess([{ ...c, evidence: [] }])[0]!.action, 'retain-uncertain');
  });
  test('UTF-8 citation binding keeps multilingual exact spans and rejects split codepoints', () => {
    const c = candidate([8, 0, 0]), exactText = '猫🐈は青くない。', prefix = '序文：', sourceText = prefix + exactText + ' 後記';
    const e = { ...evidence(c.text, [8, 0, 0], 'source-C', exactText), sourceText,
      range: { unit: 'UTF8_BYTES' as const, startInclusive: Buffer.byteLength(prefix), endExclusive: Buffer.byteLength(prefix + exactText) } };
    const result = assess([{ ...c, evidence: [e] }])[0]!; assert.equal(result.citations[0]!.exactText, exactText);
    assert.throws(() => assess([{ ...c, evidence: [{ ...e, range: { ...e.range, startInclusive: e.range.startInclusive + 1 } }] }]), /CLAIM_CITATION_MISMATCH/);
    assert.throws(() => assess([{ ...c, text: 'Different claim.', evidence: [e] }]), /CLAIM_SCORE_BINDING_MISMATCH/);
    assert.throws(() => assess([{ ...c, evidence: [{ ...e, scoreBinding: { ...e.scoreBinding, nliModelKey: 'another-model' } }] }]), /CLAIM_MODEL_MISMATCH/);
  });
  test('mask consistency and malformed numbers cannot become fabricated certainty', () => {
    const c = candidate([0, 0, 0]); assert.equal(assess([c])[0]!.classification, 'uncertain');
    assert.throws(() => calibratedClaimProbabilities([NaN, 0, 1]), /INVALID_CLAIM_LOGITS/);
    const sparse: number[] = [1, 2, 3]; delete sparse[1];
    assert.throws(() => calibratedClaimProbabilities(sparse as unknown as NliLogits), /INVALID_CLAIM_LOGITS/);
    assert.throws(() => claimCosine(sparse, [1, 2, 3]), /INVALID_CLAIM_SCORE/);
    assert.throws(() => claimCosine([1], [1, 2]), /INVALID_CLAIM_EMBEDDING/);
    assert.throws(() => assess([{ ...c, evidence: [{ ...c.evidence[0]!, missing: { nli: true, embedding: true } }] }]), /CLAIM_MASK_MISMATCH/);
  });
  test('candidate selection produces usable citations and a separate memory conflict worklist', () => {
    const results = assess([candidate([8, 0, 0], 'supported'), candidate([0, 0, 8], 'refuted'), candidate(null, 'unknown')]);
    const selected = selectClaimCandidates(results);
    assert.deepEqual(selected.selected.map(r => r.id), ['supported']); assert.equal(selected.selected[0]!.citations.length, 1);
    assert.deepEqual(selected.conflicts.map(r => r.id), ['refuted']); assert.deepEqual(selected.uncertain.map(r => r.id), ['unknown']);
    assert.equal(selected.recheckRefs.length, 1); assert.ok(Object.isFrozen(results[0]!.citations[0]!.sourceRef));
  });
  test('the frozen corpus has 108 exact pairs and no family or translated sibling leakage', () => {
    const pairs = corpus(); assert.equal(pairs.length, 108); assert.equal(new Set(pairs.map(p => p.id)).size, 108);
    const dev = pairs.filter(p => p.split === 'dev'), holdout = pairs.filter(p => p.split === 'holdout');
    assert.equal(dev.length, 54); assert.equal(holdout.length, 54);
    const families = new Set(dev.map(p => p.family)); assert.ok(holdout.every(p => !families.has(p.family)));
    for (const split of [dev, holdout]) for (const language of ['en', 'zh', 'ja']) for (const truth of labels) {
      assert.equal(split.filter(p => p.language === language && p.truth === truth).length, 6);
    }
    assert.ok(pairs.every(p => p.claim.length > 0 && p.evidence.length > 0));
  });
  test('missing and abstained positives stay in detection denominators', () => {
    const rows = labels.map(truth => ({ truth, prediction: 'uncertain' as const, p: null, logLoss: null }));
    const m = metrics(rows); assert.equal(m.contradiction.detection, 0); assert.equal(m.support.detection, 0);
    assert.equal(m.contradiction.negativeDenominator, 2); assert.equal(m.observedScoreCount, 0);
    assert.equal(m.calibration.nll, null); assert.equal(m.sampleTargetsPass, false);
    const p = calibratedClaimProbabilities([1000, 0, 0]);
    const extreme = metrics([{ truth: 'contradiction', prediction: 'support', p, logLoss: logLoss([1000, 0, 0], 'contradiction', 1) }]);
    assert.equal(extreme.calibration.nll, 1000);
  });
  test('threshold fitting counts missing dev positives and agrees with conflict abstention', () => {
    const rows: ClaimThresholdSample[] = [sample('a', [8, 0, 0], 'support'), sample('b', [0, 0, 8], 'contradiction'),
      sample('c', [0, 8, 0], 'uncertain'), { ...sample('d', [0, 0, 0], 'support'), logits: null },
      sample('e', [1000, 0, 1000], 'support')];
    const fitted = fitClaimThresholds(rows, { modelKey, temperature: 1 });
    assert.equal(fitted.support.positiveDenominator, 3); assert.equal(fitted.support.detectionRate, 1 / 3);
    assert.equal(fitted.missingScores, 1); assert.equal(fitted.meetsDevelopmentTargets, false);
    const ambiguous = assess([candidate([1000, 0, 1000])], fitted.policy)[0]!;
    assert.equal(ambiguous.classification, 'uncertain');
  });
  test('CLI fits dev, evaluates separately, preserves artifacts, and refuses missing or rebound rows', () => {
    const dir = mkdtempSync(resolve(tmpdir(), 'claims-cli-'));
    writeFileSync(resolve(dir, 'INDEX'), 'Synthetic numerical CLI exercise only. Random scores independent of truth. No model inference. Preserve all files.\n', { flag: 'wx' });
    const newOutput = (name: string): string => {
      const path = resolve(dir, name); mkdirSync(path); writeFileSync(resolve(path, 'INDEX'), name + '\n', { flag: 'wx' }); return path;
    };
    let state = 918273;
    const random = (): number => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296; };
    const makeScores = (split: 'dev' | 'holdout'): ScoreFile => ({ version: 1, corpusSha256: sha(readFileSync(protocolPath)),
      nliModelKey: 'SYNTHETIC_RANDOM_NUMBERS_NOT_A_MODEL', embeddingModelKey: 'SYNTHETIC_RANDOM_VECTORS_NOT_A_MODEL',
      rows: corpus().filter(p => p.split === split).map((p, i) => ({ id: p.id, claimText: p.claim, evidenceText: p.evidence,
        logits: i === 7 ? null : [random() * 6 - 3, random() * 6 - 3, random() * 6 - 3],
        claimEmbedding: i === 11 ? null : [random(), random(), random()], evidenceEmbedding: i === 11 ? null : [random(), random(), random()] })) });
    const dev = makeScores('dev'), holdout = makeScores('holdout');
    const devPath = resolve(dir, 'synthetic-dev-scores.json'), holdoutPath = resolve(dir, 'synthetic-holdout-scores.json');
    writeFileSync(devPath, JSON.stringify(dev), { flag: 'wx' }); writeFileSync(holdoutPath, JSON.stringify(holdout), { flag: 'wx' });
    const invoke = (name: string, args: string[]) => {
      const result = spawnSync(process.execPath, ['--max-old-space-size=256', fileURLToPath(import.meta.url), ...args],
        { cwd: root, encoding: 'utf8', timeout: 15000 });
      writeFileSync(resolve(dir, name + '.log'), result.stdout + result.stderr + (result.error?.message ?? ''), { flag: 'wx' }); return result;
    };
    const fitDir = newOutput('fit'), evalDir = newOutput('evaluation');
    const fitting = invoke('fit', ['--fit', devPath, fitDir]); assert.equal(fitting.status, 0, fitting.stderr);
    const fitPath = resolve(fitDir, 'fit.json'), before = sha(readFileSync(fitPath));
    const evaluated = invoke('evaluate', ['--evaluate', holdoutPath, fitPath, evalDir]); assert.equal(evaluated.status, 0, evaluated.stderr);
    const result = JSON.parse(readFileSync(resolve(evalDir, 'evaluation.json'), 'utf8'));
    assert.equal(result.fitSha256, before); assert.equal(result.arms.length, 3);
    assert.equal(result.comparisons.length, 2); assert.ok(result.comparisons.every((c: { denominator: number }) => c.denominator === 54));
    for (const arm of result.arms) { assert.equal(arm.pooled.total, 54); assert.equal(arm.pooled.support.positiveDenominator, 18);
      assert.equal(arm.pooled.support.negativeDenominator, 36); assert.equal(arm.missingNli, 1); assert.equal(arm.missingEmbedding, 1); }
    const repeat = invoke('overwrite-refused', ['--fit', devPath, fitDir]); assert.notEqual(repeat.status, 0);
    assert.equal(sha(readFileSync(fitPath)), before);
    const shortPath = resolve(dir, 'missing-row.json'); writeFileSync(shortPath, JSON.stringify({ ...holdout, rows: holdout.rows.slice(1) }), { flag: 'wx' });
    const missing = invoke('missing-row-refused', ['--evaluate', shortPath, fitPath, newOutput('missing-row')]); assert.notEqual(missing.status, 0);
    const badPath = resolve(dir, 'rebound-pair.json'); writeFileSync(badPath, JSON.stringify({ ...holdout,
      rows: [{ ...holdout.rows[0], claimText: 'Another claim.' }, ...holdout.rows.slice(1)] }), { flag: 'wx' });
    const rebound = invoke('rebound-refused', ['--evaluate', badPath, fitPath, newOutput('rebound')]); assert.notEqual(rebound.status, 0);
  });
}
