import { createHash } from 'node:crypto';
import { readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { exportSpeechForwardModel, fitSpeechForwardModel, importSpeechForwardModel,
  predictSpeechForward, speechForwardTeachingError } from '../src/speech-forward-model.ts';
import type { SpeechForwardInputs, SpeechForwardRow, SpeechForwardTargets } from '../src/speech-forward-model.ts';

const seeds = Object.freeze({ train: 0x51ee1001, heldout: 0x51ee2001, negative: 0x51ee3001 });
const targetNames = ['durationMs', 'readyDelayMs', 'arrivalDelayMs'] as const;
const cohorts = ['in-domain', 'unseen-length', 'unseen-rate', 'joint'] as const;
type Cohort = typeof cohorts[number];
type Example = { cohort: string; rowSeed: number; row: SpeechForwardRow;
  events: { unitsCompleted: number; readyDelayMs: number; arrivalDelayMs: number }[] };
function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 0x1_0000_0000; };
}
function choose<T>(rng: () => number, values: readonly T[]): T { return values[Math.floor(rng() * values.length)]!; }

/** Independent numeric event simulation, not X*beta or synthesized audio. Parameters are frozen before scoring. */
function simulate(sampleId: string, language: SpeechForwardInputs['language'], unitCount: number,
  physicalRate: number, contention: number, queueAheadMs: number, pauseScale: number, rng: () => number) {
  const base = { zh: 92, ja: 76, en: 104 }[language];
  const units: { audioMs: number; phonemes: number; pauseMs: number }[] = [];
  let pauseCount = 0, previousCoda = 0;
  for (let index = 0; index < unitCount; index++) {
    const onset = Math.floor(rng() * 3), vowel = 0.7 + 0.6 * rng(), coda = +(rng() < 0.35);
    const phonemes = 1 + onset + coda;
    const coarticulation = previousCoda && onset ? 8 + 6 * rng() : 0;
    const audioMs = (base + 9 * onset + 24 * vowel + 12 * coda - coarticulation) / physicalRate ** 0.86;
    const terminal = index === unitCount - 1, phrase = !terminal && rng() < 0.14;
    const pauseMs = terminal ? 260 + 80 * rng() : phrase ? 90 + 100 * rng() : 0;
    if (pauseMs > 0) pauseCount++;
    units.push({ audioMs, phonemes, pauseMs: pauseMs * pauseScale / physicalRate ** 0.15 });
    previousCoda = coda;
  }
  // Scheduling starts after the supplied queue. Work and contention stalls accumulate unit by unit.
  let serviceAt = queueAheadMs + 12 + 4 * rng() + { zh: 8, ja: 13, en: 19 }[language]
    + contention * (20 + 20 * rng());
  let durationMs = 0;
  const events: Example['events'] = [];
  for (let index = 0; index < units.length; index++) {
    const unit = units[index]!;
    durationMs += unit.audioMs + unit.pauseMs;
    serviceAt += 9 + 1.8 * unit.phonemes + 0.05 * unit.audioMs + 2 * rng();
    if (rng() < contention) serviceAt += 12 + 16 * rng();
    if ((index + 1) % 4 === 0 || index === units.length - 1) {
      const arrivalDelayMs = serviceAt + 4 + 6 * rng() + contention * 8 * rng();
      events.push({ unitsCompleted: index + 1, readyDelayMs: serviceAt, arrivalDelayMs });
    }
  }
  const inputs: SpeechForwardInputs = { sampleId, language, unitCount, physicalRate, contention, queueAheadMs, pauseScale, pauseCount };
  const values = { durationMs, readyDelayMs: events[0]!.readyDelayMs,
    arrivalDelayMs: Math.max(...events.map(event => event.arrivalDelayMs)) };
  return { row: { inputs, label: { kind: 'complete' as const, sampleId, targets: values } }, events };
}

export function makeSpeechForwardSyntheticData() {
  const train: Example[] = [], heldout: Example[] = [], negative: Example[] = [];
  const languages = ['zh', 'ja', 'en'] as const, lengths = [8, 12, 18, 24, 32, 40, 48];
  const trainStream = random(seeds.train), heldoutStream = random(seeds.heldout), negativeStream = random(seeds.negative);
  for (let index = 0; index < 384; index++) {
    const rowSeed = Math.floor(trainStream() * 0x1_0000_0000), rng = random(rowSeed);
    const sample = simulate(`train-${index}`, languages[index % 3]!, choose(rng, lengths), choose(rng, [0.9, 1, 1.1]),
      choose(rng, [0, 0.25, 0.75]), choose(rng, [0, 40, 120]), choose(rng, [0.8, 1, 1.2]), rng);
    train.push({ cohort: 'train', rowSeed, ...sample });
  }
  for (const cohort of cohorts) for (let index = 0; index < 48; index++) {
    const rowSeed = Math.floor(heldoutStream() * 0x1_0000_0000), rng = random(rowSeed);
    const length = choose(rng, cohort === 'joint' || cohort === 'unseen-length' ? [64, 80, 96]
      : cohort === 'in-domain' ? [20, 28, 36] : lengths);
    const rate = choose(rng, cohort === 'joint' || cohort === 'unseen-rate' ? [0.85, 1.15] : [0.9, 1, 1.1]);
    const sample = simulate(`${cohort}-${index}`, languages[index % 3]!, length, rate,
      choose(rng, cohort === 'joint' ? [0.5, 1] : [0, 0.25, 0.75]),
      choose(rng, cohort === 'joint' ? [40, 120, 240] : [0, 40, 120]), choose(rng, [0.8, 1, 1.2]), rng);
    heldout.push({ cohort, rowSeed, ...sample });
  }
  for (let index = 0; index < 12; index++) {
    const rowSeed = Math.floor(negativeStream() * 0x1_0000_0000), rng = random(rowSeed), sampleId = `negative-${index}`;
    const inputs: SpeechForwardInputs = { sampleId, language: languages[index % 3]!, unitCount: choose(rng, lengths),
      physicalRate: choose(rng, [0.9, 1, 1.1]), contention: choose(rng, [0, 0.25, 0.75]),
      queueAheadMs: choose(rng, [0, 40, 120]), pauseScale: 1, pauseCount: 1 + Math.floor(rng() * 4) };
    const label = index % 2 === 0
      ? { kind: 'censored' as const, sampleId, observedUntilMs: 100 + 400 * rng(), reason: 'synthetic-cutoff' }
      : { kind: 'missing' as const, sampleId, reason: 'synthetic-missing-label' };
    negative.push({ cohort: 'negative', rowSeed, row: { inputs, label }, events: [] });
  }
  return { train, heldout, negative };
}
function truth(example: Example): SpeechForwardTargets {
  if (example.row.label.kind !== 'complete') throw new Error('COMPLETE_LABEL_REQUIRED');
  return example.row.label.targets;
}
function labelCounts(examples: Example[]) {
  const result = { complete: 0, censored: 0, missing: 0 };
  for (const example of examples) result[example.row.label.kind]++;
  return result;
}
function fitBaseline(train: Example[]) {
  let denominator = 0, durationNumerator = 0, arrivalNumerator = 0, readySum = 0;
  for (const example of train) {
    const input = example.row.inputs, value = truth(example), lengthRate = input.unitCount / input.physicalRate;
    denominator += lengthRate ** 2;
    durationNumerator += lengthRate * value.durationMs;
    arrivalNumerator += lengthRate * (value.arrivalDelayMs - input.queueAheadMs);
    readySum += value.readyDelayMs - input.queueAheadMs;
  }
  const parameters = { durationScale: durationNumerator / denominator, arrivalScale: arrivalNumerator / denominator,
    readyResidualMean: readySum / train.length };
  return { parameters, predict: (input: SpeechForwardInputs): SpeechForwardTargets => ({
    durationMs: parameters.durationScale * input.unitCount / input.physicalRate,
    readyDelayMs: parameters.readyResidualMean + input.queueAheadMs,
    arrivalDelayMs: parameters.arrivalScale * input.unitCount / input.physicalRate + input.queueAheadMs,
  }) };
}
const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
function quantile(values: number[], p: number) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.max(0, Math.ceil(p * sorted.length) - 1)]!;
}
function median(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b), half = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[half]! : (sorted[half - 1]! + sorted[half]!) / 2;
}
const accuracy = (absoluteErrors: number[]) => ({ mae: mean(absoluteErrors), p95: quantile(absoluteErrors, 0.95) });
const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');

/** Explicit pre-existing absolute directory; each write is exclusive, and no artifact goes into this source tree. */
export function runSpeechForwardCheck(outputDirectory: string) {
  const started = performance.now();
  if (!isAbsolute(outputDirectory)) throw new Error('ABSOLUTE_OUTPUT_DIRECTORY_REQUIRED');
  const out = realpathSync(outputDirectory), repository = realpathSync(resolve(dirname(fileURLToPath(import.meta.url)), '..'));
  const fromRepository = relative(repository, out);
  if (!statSync(out).isDirectory() || fromRepository === '' || (!fromRepository.startsWith(`..${process.platform === 'win32' ? '\\' : '/'}`)
    && fromRepository !== '..' && !isAbsolute(fromRepository))) throw new Error('OUTPUT_MUST_BE_EXISTING_DIRECTORY_OUTSIDE_SOURCE_TREE');
  const write = (name: string, value: unknown) => writeFileSync(join(out, name), `${JSON.stringify(value, null, 2)}\n`, { flag: 'wx' });
  const data = makeSpeechForwardSyntheticData();
  const fitted = fitSpeechForwardModel(data.train.map(example => example.row), 1); // Exactly one fit; never select against heldout.
  const encoded = exportSpeechForwardModel(fitted.model), modelPath = join(out, 'model.json');
  writeFileSync(modelPath, `${encoded}\n`, { flag: 'wx' });
  const diskPayload = readFileSync(modelPath, 'utf8'), reloaded = importSpeechForwardModel(diskPayload);
  let roundtripExact = exportSpeechForwardModel(reloaded) === encoded;
  const baseline = fitBaseline(data.train);
  const paired = data.heldout.map(example => {
    // PCM MUST NOT enter this learned-prediction score: exact known duration is tested separately.
    const prediction = predictSpeechForward(reloaded, example.row.inputs);
    const beforeReload = predictSpeechForward(fitted.model, example.row.inputs);
    if (prediction.kind !== 'estimate' || beforeReload.kind !== 'estimate') throw new Error('UNEXPECTED_UNKNOWN_PREDICTION');
    roundtripExact &&= JSON.stringify(prediction) === JSON.stringify(beforeReload);
    const expected = truth(example), naive = baseline.predict(example.row.inputs);
    const errors = Object.fromEntries(targetNames.map(target => {
      const modelAbsolute = Math.abs(prediction.values[target] - expected[target]);
      const rawAbsolute = Math.abs(prediction.raw[target] - expected[target]), baselineAbsolute = Math.abs(naive[target] - expected[target]);
      return [target, { expected: expected[target], predicted: prediction.values[target], raw: prediction.raw[target], baseline: naive[target],
        modelAbsolute, rawAbsolute, baselineAbsolute, pairedDelta: modelAbsolute - baselineAbsolute }];
    })) as Record<typeof targetNames[number], { expected: number; predicted: number; raw: number; baseline: number;
      modelAbsolute: number; rawAbsolute: number; baselineAbsolute: number; pairedDelta: number }>;
    return { sampleId: example.row.inputs.sampleId, cohort: example.cohort, durationBasis: prediction.durationBasis,
      constrained: prediction.constrained, errors };
  });
  function metrics(rows: typeof paired, target: typeof targetNames[number]) {
    const errors = rows.map(row => row.errors[target]), deltas = errors.map(error => error.pairedDelta);
    return { count: rows.length, model: accuracy(errors.map(error => error.modelAbsolute)),
      rawRegression: accuracy(errors.map(error => error.rawAbsolute)), baseline: accuracy(errors.map(error => error.baselineAbsolute)),
      constraintCount: rows.filter(row => row.constrained.includes(target)).length,
      paired: { mean: mean(deltas), median: median(deltas), p95: quantile(deltas, 0.95),
        winFraction: deltas.filter(value => value < 0).length / deltas.length } };
  }
  const byTarget = Object.fromEntries(targetNames.map(target => {
    const overall = metrics(paired, target);
    const byCohort = Object.fromEntries(cohorts.map(cohort => [cohort, metrics(paired.filter(row => row.cohort === cohort), target)]));
    const acceptance = { maeImprovesAtLeast15Percent: overall.model.mae <= 0.85 * overall.baseline.mae,
      p95DoesNotRegress: overall.model.p95 <= overall.baseline.p95,
      eachCohortMaeWithin10Percent: Object.values(byCohort).every(value => value.model.mae <= 1.1 * value.baseline.mae) };
    return [target, { labelCounts: { train: labelCounts(data.train), heldout: labelCounts(data.heldout), negative: labelCounts(data.negative) },
      overall, cohorts: byCohort, acceptance, pass: Object.values(acceptance).every(Boolean) }];
  }));
  const negativeResults = data.negative.map(example => ({ sampleId: example.row.inputs.sampleId, label: example.row.label,
    result: speechForwardTeachingError(predictSpeechForward(reloaded, example.row.inputs), example.row) }));
  const missingInputUnknown = predictSpeechForward(reloaded, { ...data.train[0]!.row.inputs, unitCount: null }).kind === 'UNKNOWN';
  let nonfiniteRejected = false;
  try { predictSpeechForward(reloaded, { ...data.train[0]!.row.inputs, contention: NaN }); } catch { nonfiniteRejected = true; }
  const negativePass = negativeResults.every(value => value.result.kind === 'UNKNOWN') && missingInputUnknown && nonfiniteRejected;
  const status = roundtripExact && negativePass && Object.values(byTarget).every(value => value.pass) ? 'PASS' : 'FAIL';
  write('dataset.json', data);
  write('paired-errors.json', paired);
  write('manifest.json', { scope: 'SYNTHETIC_NUMERIC_EVENTS_NO_AUDIO', realProducer: 'MISSING', seeds, lambda: 1,
    objective: 'SSE + lambda * non-intercept standardized weight norm squared', trainCount: 384, heldoutCount: 192,
    cohortCounts: Object.fromEntries(cohorts.map(cohort => [cohort, 48])), negativeCount: 12,
    fitCalls: 1, featureOnlyLearnedScoring: true, normalization: 'complete training rows only; population standard deviation; constant scale=1',
    modelSha256: hash(diskPayload), sourceSha256: {
      module: hash(readFileSync(new URL('../src/speech-forward-model.ts', import.meta.url))),
      check: hash(readFileSync(fileURLToPath(import.meta.url))),
    }, thresholds: { minimumOverallMaeReduction: 0.15, maximumOverallP95Ratio: 1, maximumCohortMaeRatio: 1.1 },
    quantiles: 'nearest rank; descriptive samples only, no independence or confidence claim',
    constraints: 'duration/ready/arrival in [0,86400000] ms, then arrival>=ready; raw output reported separately',
    baseline: { fitData: 'complete training rows only', ...baseline.parameters,
      duration: 'single zero-intercept least-squares scale * units/rate',
      ready: 'mean(train ready - queue) + known queue', arrival: 'single zero-intercept scale * units/rate + known queue' } });
  const report = { status, scope: 'SYNTHETIC_ONLY', realProducer: 'MISSING', modelValidation: { exactSerializationAndPredictions: roundtripExact },
    fitCounts: fitted.counts, targets: byTarget, negativeChecks: { pass: negativePass, missingInputUnknown, nonfiniteRejected, results: negativeResults },
    elapsedMs: performance.now() - started, peakResidentBytes: process.resourceUsage().maxRSS * 1024,
    targetSpark: 'NOT_RUN', actualModelAudio: 'NOT_RUN', playedOrHeard: 'NOT_ESTABLISHED' };
  write('report.json', report);
  return report;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try {
    const args = process.argv.slice(2);
    if (args.length !== 2 || args[0] !== '--out') throw new Error('USAGE: node --max-old-space-size=256 scripts/speech-forward-model-check.ts --out <existing-absolute-directory>');
    const report = runSpeechForwardCheck(args[1]!);
    process.stdout.write(`${JSON.stringify({ status: report.status, elapsedMs: report.elapsedMs, peakResidentBytes: report.peakResidentBytes })}\n`);
    if (report.status !== 'PASS') process.exitCode = 1;
  } catch (error) {
    process.stderr.write(`${error instanceof Error ? error.message : 'SPEECH_FORWARD_CHECK_FAILED'}\n`);
    process.exitCode = 1;
  }
}
