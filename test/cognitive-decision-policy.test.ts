import assert from 'node:assert/strict';
import { test } from 'node:test';
import { decodeDecisionV4, DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionVector } from '../src/cognitive-decision-codec.ts';
import { DECISION_POLICY_LIMITS, FIXED_DECISION_POLICY, MODEL_ONLY_DECISION_POLICY, fitDecisionPolicy,
  selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionModulation, DecisionPolicyParameters, DecisionPolicySample,
  SelectDecisionInput } from '../src/cognitive-decision-policy.ts';

// Mechanism fixtures invented here, never the experimenter's formal dev/sealed corpus.
const numbers = (value: number) => Object.fromEntries(DECISION_OPTIONS.map(o => [o, value])) as Record<DecisionOption, number>;
const mask = (...enabled: DecisionOption[]): DecisionMask => Object.fromEntries(DECISION_OPTIONS.map(o => [o, enabled.includes(o)])) as DecisionMask;
const all = mask(...DECISION_OPTIONS);
const neutral: DecisionModulation = { explorationTemperature: 0.5, proactiveThreshold: 0.5,
  restBias: 0.5, verbosity: 0.5, riskAversion: 0.5 };
const payloads = { THINK: { note: 'Synthetic note.' }, RECALL: { query: 'Synthetic query' },
  SPEAK: { text: '合成表达。' }, ASK: { text: 'どの合成予定ですか？', purpose: 'clarify_input' },
  ACT: { action: 'READ_MAIL', selectedId: 'synthetic-id' } };
function decision(scores: Partial<DecisionVector> = {}, entries: unknown = payloads) {
  const d = decodeDecisionV4(JSON.stringify({ version: 4, z: { ...numbers(0), ...scores }, payloads: entries }));
  assert(d); return d;
}
function input(overrides: Partial<SelectDecisionInput> = {}): SelectDecisionInput {
  return { decision: decision(), mask: all, modulation: neutral, initiative: false, seed: 42, ...overrides };
}
function dev(overrides: Partial<DecisionPolicySample> = {}): DecisionPolicySample {
  return { decision: decision(), mask: all, modulation: neutral, initiative: false, acceptable: ['REST'], ...overrides };
}
function near(actual: number, expected: number, tolerance = 1e-12) {
  assert(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`);
}

test('model-only is raw masked softmax at tau=1 when guardian utility is omitted', () => {
  const selected = selectDecision(input({ decision: decision({ REST: 2, SILENT: -1 }), mask: mask('REST', 'SILENT'),
    modulation: { explorationTemperature: 1, proactiveThreshold: 1, restBias: 1, verbosity: 1, riskAversion: 1 },
    parameters: MODEL_ONLY_DECISION_POLICY }));
  near(selected.probabilities.REST, 1 / (1 + Math.exp(-3)));
  near(selected.probabilities.SILENT, 1 / (1 + Math.exp(3)));
  assert.equal(selected.temperature, 1);
  for (const option of DECISION_OPTIONS) assert.equal(selected.biases[option], 0);
  near(Object.values(selected.probabilities).reduce((sum, p) => sum + p, 0), 1);
});

test('fixed-W exactly implements the frozen engineered bias and monotone exploration baseline', () => {
  const m = { explorationTemperature: 1, proactiveThreshold: 0.8, restBias: 0.9, verbosity: 0.2, riskAversion: 0.7 };
  const result = selectDecision(input({ modulation: m, initiative: true, parameters: FIXED_DECISION_POLICY }));
  const r = m.restBias - 0.5, v = m.verbosity - 0.5, k = m.riskAversion - 0.5, p = m.proactiveThreshold - 0.5;
  const expected = [0, 0.25 * k, 0.5 * v - 0.5 * k - 0.5 * p - 0.25 * r,
    0.25 * v - 0.25 * k - 0.25 * r, -0.5 * k - 0.5 * r, r, 0.5 * r + 0.5 * p];
  DECISION_OPTIONS.forEach((o, i) => near(result.biases[o], Math.max(-0.5, Math.min(0.5, expected[i]!))));
  near(result.temperature, 1.3);
  near(selectDecision(input({ modulation: { ...neutral, explorationTemperature: 0 }, parameters: FIXED_DECISION_POLICY })).temperature, 0.7);
  const low = selectDecision(input({ modulation: { ...neutral, proactiveThreshold: 0 }, parameters: FIXED_DECISION_POLICY }));
  const high = selectDecision(input({ modulation: { ...neutral, proactiveThreshold: 1 }, parameters: FIXED_DECISION_POLICY }));
  assert.deepEqual(low, high); // trusted initiative=false zeros this feature for every policy.
});

test('mask and payload eligibility intersect; no selection is explicit and never a silent fallback', () => {
  const missing = decision({ THINK: 4, RECALL: 4, SPEAK: 4, ASK: 4, ACT: 4 }, {});
  const result = selectDecision(input({ decision: missing, mask: mask('THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT') }));
  assert.equal(result.status, 'NO_SELECTION'); assert.equal(result.selected, null); assert.equal(result.draw, null);
  assert.deepEqual(result.probabilities, numbers(0));
  assert.deepEqual(result.effectiveMask, mask());
  for (const option of DECISION_OPTIONS) {
    const single = selectDecision(input({ mask: mask(option) }));
    assert.equal(single.status, 'SELECTED'); assert.equal(single.selected?.option, option);
    assert.equal(single.probabilities[option], 1);
    if (single.selected?.option === 'ASK') assert.equal(single.selected.payload.purpose, 'clarify_input');
    if (single.selected?.option === 'RECALL') assert.deepEqual(single.selected.payload, payloads.RECALL);
  }
  assert.equal(selectDecision(input({ mask: mask() })).status, 'NO_SELECTION');
});

test('trusted guardian utilities affect probabilities but cannot enable an unavailable option', () => {
  const utilities = { ...numbers(0), ACT: 1, REST: 1, SILENT: -1 };
  const result = selectDecision(input({ mask: mask('REST', 'SILENT'), opportunityUtilities: utilities }));
  near(result.probabilities.REST, 1 / (1 + Math.exp(-0.5)));
  assert.equal(result.probabilities.ACT, 0); assert.equal(result.effectiveMask.ACT, false);
  near(result.biases.ACT, 0.25);
  const absent = selectDecision(input({ decision: decision({}, {}), mask: mask('ACT'), opportunityUtilities: utilities }));
  assert.equal(absent.status, 'NO_SELECTION');
});

test('seeded selection is deterministic, uses canonical intervals and returns frozen consumer payloads', () => {
  const first = selectDecision(input());
  assert.deepEqual(first, selectDecision(input()));
  assert(Object.isFrozen(first)); assert(Object.isFrozen(first.probabilities)); assert(Object.isFrozen(first.effectiveMask));
  assert(first.status === 'SELECTED'); assert(Object.isFrozen(first.selected));
  assert(first.selection !== 'TOP'); // Narrow the legacy sample branch without changing its numerical oracle.
  if (first.selected.payload !== null) assert(Object.isFrozen(first.selected.payload));
  assert(first.draw >= 0 && first.draw < 1);
  near(first.draw, 0.6011037519201636); // Frozen Mulberry32 seed=42 one-step oracle.
  assert.equal(first.selected.option, 'ACT');
  const zero = selectDecision(input({ seed: 0 })), max = selectDecision(input({ seed: 0xffffffff }));
  assert.equal(zero.status, 'SELECTED'); assert.equal(max.status, 'SELECTED');
  assert.notEqual(zero.draw, max.draw);
});

test('one optimizer step matches an independent analytic gradient including both temperature parameters', () => {
  const s = dev({ decision: decision({ REST: 0.8, SILENT: -0.2 }), mask: mask('REST', 'SILENT'),
    modulation: { ...neutral, explorationTemperature: 1, restBias: 1 }, acceptable: ['SILENT'] });
  const fitted = fitDecisionPolicy([s], { epochs: 1, learningRate: 0.1 });
  const pr = 1 / (1 + Math.exp(-1));
  near(fitted.parameters.weights.REST[0], -0.05 * pr);
  near(fitted.parameters.weights.SILENT[0], 0.05 * pr);
  near(fitted.parameters.weights.REST[2], -0.05 * pr);
  near(fitted.parameters.weights.SILENT[2], 0.05 * pr);
  near(fitted.parameters.temperatureBase, 1 + 0.1 * pr);
  near(fitted.parameters.temperatureSlope, 0.05 * pr);
  assert(fitted.diagnostics.afterLoss < fitted.diagnostics.beforeLoss);
});

test('set-valued gradient matches finite differences and does not invent a single winning label', () => {
  const s = dev({ decision: decision({ THINK: 0.2, REST: 0.7, SILENT: -0.3 }), mask: mask('THINK', 'REST', 'SILENT'),
    modulation: { ...neutral, explorationTemperature: 0.8, restBias: 0.9 }, acceptable: ['THINK', 'SILENT'] });
  const epsilon = 1e-6, rate = 0.1;
  const shifted = (delta: number): DecisionPolicyParameters => ({ ...MODEL_ONLY_DECISION_POLICY,
    weights: { ...MODEL_ONLY_DECISION_POLICY.weights, REST: [0, 0, delta, 0, 0] } });
  // Keep the selection input closed: labels belong solely to the optimizer.
  const baseInput = { decision: s.decision, mask: s.mask, modulation: s.modulation, initiative: s.initiative, seed: 1 };
  const objective = (p: DecisionPolicyParameters) => {
    const probabilities = selectDecision({ ...baseInput, parameters: p }).probabilities;
    return -Math.log(probabilities.THINK + probabilities.SILENT);
  };
  const finiteDifference = (objective(shifted(epsilon)) - objective(shifted(-epsilon))) / (2 * epsilon);
  const fitted = fitDecisionPolicy([s], { epochs: 1, learningRate: rate });
  near(fitted.parameters.weights.REST[2], -rate * finiteDifference, 1e-9);
  assert(fitted.parameters.weights.THINK[2] > 0); assert(fitted.parameters.weights.SILENT[2] > 0);
});

test('deterministic fitting actually learns bounded W and temperature, and selection consumes the returned parameters', () => {
  const samples = [dev({ decision: decision({ REST: 0.8, SILENT: -0.2 }), mask: mask('REST', 'SILENT'),
    modulation: { ...neutral, explorationTemperature: 1, restBias: 1 }, acceptable: ['SILENT'], family: 'synthetic-a', language: 'zh' }),
  dev({ decision: decision({ REST: 0.6, SILENT: -0.4 }), mask: mask('REST', 'SILENT'),
    modulation: { ...neutral, explorationTemperature: 0.9, restBias: 0.9 }, acceptable: ['SILENT'], family: 'synthetic-b', language: 'ja' })];
  const fit = fitDecisionPolicy(samples), again = fitDecisionPolicy(samples);
  assert.deepEqual(fit, again); assert(fit.diagnostics.weightL2Delta > 0);
  assert(fit.diagnostics.temperatureBaseDelta > 0); assert(fit.diagnostics.temperatureSlopeDelta > 0);
  assert(fit.diagnostics.afterLoss < fit.diagnostics.beforeLoss);
  assert(fit.diagnostics.afterObjective < fit.diagnostics.beforeObjective);
  const s = samples[0]!, context = input({ decision: s.decision, mask: s.mask, modulation: s.modulation });
  const before = selectDecision(context), after = selectDecision({ ...context, parameters: fit.parameters });
  assert(after.probabilities.SILENT > before.probabilities.SILENT);
  assert.equal(before.draw, after.draw);
  assert.equal(before.selected?.option, 'REST'); assert.equal(after.selected?.option, 'SILENT');
  for (const row of Object.values(fit.parameters.weights)) for (const weight of row) assert(Math.abs(weight) <= 1);
  assert(fit.parameters.temperatureBase >= 0.7 && fit.parameters.temperatureBase <= 1.3);
  assert(fit.parameters.temperatureSlope >= 0 && fit.parameters.temperatureSlope <= 0.6);
  assert(Object.isFrozen(fit.parameters)); assert(Object.isFrozen(fit.diagnostics));
});

test('family weighting prevents duplicated members of one family from changing its total contribution', () => {
  const a = dev({ modulation: { ...neutral, restBias: 1 }, acceptable: ['REST'], family: 'synthetic-a', language: 'zh' });
  const b = dev({ modulation: { ...neutral, restBias: 0 }, acceptable: ['SILENT'], family: 'synthetic-b', language: 'en' });
  const balanced = fitDecisionPolicy([a, b], { epochs: 1 });
  const duplicated = fitDecisionPolicy([a, { ...a, language: 'ja' }, b], { epochs: 1 });
  for (const option of DECISION_OPTIONS) for (let j = 0; j < 5; j++)
    near(balanced.parameters.weights[option][j]!, duplicated.parameters.weights[option][j]!);
  near(balanced.diagnostics.beforeLoss, duplicated.diagnostics.beforeLoss);
  assert.equal(duplicated.diagnostics.families, 2);
});

test('clip saturation has zero data gradient and every returned bias/temperature obeys its cap', () => {
  const extreme = Object.fromEntries(DECISION_OPTIONS.map(o => [o, [1, 1, 1, 1, 1]])) as unknown as DecisionPolicyParameters['weights'];
  const initial = { weights: extreme, temperatureBase: 1.3, temperatureSlope: 0.6 };
  const m = { explorationTemperature: 1, proactiveThreshold: 1, restBias: 1, verbosity: 1, riskAversion: 1 };
  const result = selectDecision(input({ parameters: initial, modulation: m, initiative: true, opportunityUtilities: numbers(1) }));
  assert.equal(result.temperature, 1.3);
  for (const b of Object.values(result.biases)) assert.equal(b, 0.5);
  const fitted = fitDecisionPolicy([dev({ modulation: m, initiative: true })], { initialParameters: initial, epochs: 1, learningRate: 0.1 });
  // Only the specified L2 shrinkage remains; no data gradient is fabricated through saturation.
  near(fitted.parameters.weights.REST[2], 1 - 0.1 * DECISION_POLICY_LIMITS.l2);
  near(fitted.parameters.temperatureBase, 1.3 - 0.1 * DECISION_POLICY_LIMITS.l2 * 0.3);
  near(fitted.parameters.temperatureSlope, 0.6 - 0.1 * DECISION_POLICY_LIMITS.l2 * 0.6);
  const boundaryInitial = { ...MODEL_ONLY_DECISION_POLICY, temperatureBase: 0.7,
    weights: { ...MODEL_ONLY_DECISION_POLICY.weights, REST: [0, 0, 1, 0, 0] as const } };
  const boundary = fitDecisionPolicy([dev({ modulation: { ...neutral, restBias: 1 },
    mask: mask('REST', 'SILENT') })], { initialParameters: boundaryInitial, epochs: 1, learningRate: 0.1 });
  near(boundary.parameters.weights.REST[2], 1 - 0.1 * DECISION_POLICY_LIMITS.l2);
  near(boundary.parameters.temperatureBase, 0.7 + 0.1 * DECISION_POLICY_LIMITS.l2 * 0.3);
});

test('all acceptable eligible options produce zero set loss and no learning from neutral initial parameters', () => {
  const fitted = fitDecisionPolicy([dev({ acceptable: [...DECISION_OPTIONS] })], { epochs: 2 });
  near(fitted.diagnostics.beforeLoss, 0); near(fitted.diagnostics.afterLoss, 0);
  near(fitted.diagnostics.weightL2Delta, 0); near(fitted.diagnostics.temperatureBaseDelta, 0);
});

test('fit rejects invalid labels, all-masked/no-acceptable data and nonformal language metadata', () => {
  for (const changes of [{ acceptable: [] }, { acceptable: ['REST', 'REST'] }, { acceptable: ['ENTER'] },
    { mask: mask() }, { mask: mask('ACT'), decision: decision({}, {}) },
    { mask: mask('SILENT'), acceptable: ['REST'] }, { family: 'a' }, { language: 'zh' },
    { family: 'a', language: 'es' }])
    assert.throws(() => fitDecisionPolicy([dev(changes as Partial<DecisionPolicySample>)]), /DECISION_POLICY_/);
  assert.throws(() => fitDecisionPolicy([dev(), dev({ family: 'a', language: 'en' })]), /DECISION_POLICY_/);
  assert.throws(() => fitDecisionPolicy([]), /DECISION_POLICY_/);
  assert.throws(() => fitDecisionPolicy(Array.from({ length: 2049 }, () => dev())), /DECISION_POLICY_/);
  for (const options of [{ epochs: 0 }, { epochs: 513 }, { epochs: 1.5 }, { learningRate: 0 },
    { learningRate: 0.251 }, { learningRate: NaN }, { learningRate: Infinity }])
    assert.throws(() => fitDecisionPolicy([dev()], options), /DECISION_POLICY_/);
});

test('invalid numeric inputs and parameters are refused, not coerced or repaired', () => {
  for (const seed of [-1, 0x100000000, 0.5, NaN, Infinity]) assert.throws(() => selectDecision(input({ seed })), /DECISION_POLICY_/);
  for (const value of [-0.001, 1.001, NaN, Infinity, '0.5'])
    assert.throws(() => selectDecision(input({ modulation: { ...neutral, riskAversion: value } as DecisionModulation })), /DECISION_POLICY_/);
  for (const value of [-1.001, 1.001, NaN, Infinity])
    assert.throws(() => selectDecision(input({ opportunityUtilities: { ...numbers(0), REST: value } })), /DECISION_POLICY_/);
  for (const patch of [{ temperatureBase: 0.69 }, { temperatureBase: 1.31 }, { temperatureSlope: -0.01 },
    { temperatureSlope: 0.61 }, { weights: { ...MODEL_ONLY_DECISION_POLICY.weights, REST: [0, 0, 1.01, 0, 0] } }])
    assert.throws(() => selectDecision(input({ parameters: { ...MODEL_ONLY_DECISION_POLICY, ...patch } as DecisionPolicyParameters })), /DECISION_POLICY_/);
  for (const selection of ['best', null, undefined])
    assert.throws(() => selectDecision(input({ parameters: { ...MODEL_ONLY_DECISION_POLICY, selection } as unknown as DecisionPolicyParameters })), /DECISION_POLICY_INVALID_INPUT/);
  assert.throws(() => selectDecision(input({ mask: { ...all, REST: 1 } as unknown as DecisionMask })), /DECISION_POLICY_/);
});

test('selection and fitting do not invoke caller getters or mutate supplied arrays', () => {
  let touched = 0;
  const touch = (): never => { touched++; throw new Error('FOREIGN_READ'); };
  const proxy = new Proxy({}, { get: touch, ownKeys: touch, getPrototypeOf: touch });
  assert.throws(() => selectDecision(proxy as SelectDecisionInput), /DECISION_POLICY_/);
  assert.throws(() => selectDecision({ ...input(), get modulation() { return touch(); } }), /DECISION_POLICY_/);
  assert.throws(() => selectDecision(input({ parameters: { ...MODEL_ONLY_DECISION_POLICY,
    get selection() { return touch(); } } })), /DECISION_POLICY_/);
  const row = [0, 0, 0, 0, 0]; Object.defineProperty(row, '2', { get: touch, enumerable: true });
  assert.throws(() => selectDecision(input({ parameters: { ...MODEL_ONLY_DECISION_POLICY,
    weights: { ...MODEL_ONLY_DECISION_POLICY.weights, REST: row } } as unknown as DecisionPolicyParameters })), /DECISION_POLICY_/);
  const sample = Object.freeze(dev()), samples = Object.freeze([sample]);
  fitDecisionPolicy(samples, { epochs: 1 }); assert.equal(samples[0], sample);
  assert.equal(touched, 0);
});

function top(overrides: Partial<SelectDecisionInput> = {}) {
  const result = selectDecision(input({ ...overrides,
    parameters: { ...(overrides.parameters ?? MODEL_ONLY_DECISION_POLICY), selection: 'top' } }));
  assert(result.selection === 'TOP');
  return result;
}

test('B1: explicit sample preserves the default return fields, values and serialization', () => {
  for (const suppliedMask of [all, mask()]) {
    const original = selectDecision(input({ mask: suppliedMask }));
    const explicit = selectDecision(input({ mask: suppliedMask, parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'sample' } }));
    assert.deepEqual(explicit, original);
    assert.equal(JSON.stringify(explicit), JSON.stringify(original));
    assert.deepEqual(Object.keys(original), ['probabilities', 'effectiveMask', 'biases', 'temperature', 'status', 'selected', 'draw']);
    assert.equal(Object.hasOwn(original, 'selection'), false);
    assert.equal(Object.hasOwn(original, 'tied'), false);
  }
  assert.deepEqual(Object.keys(MODEL_ONLY_DECISION_POLICY), ['weights', 'temperatureBase', 'temperatureSlope']);
  assert.deepEqual(Object.keys(FIXED_DECISION_POLICY), ['weights', 'temperatureBase', 'temperatureSlope']);
});

test('B2: unique top selects SPEAK across seeds without a draw and retains the original distribution', () => {
  const d = decision({ SPEAK: 4, THINK: 1 });
  const reference = selectDecision(input({ decision: d }));
  for (const seed of [0, 1, 0xffffffff]) {
    const result = top({ decision: d, seed });
    assert.equal(result.status, 'SELECTED'); assert.equal(result.selected?.option, 'SPEAK');
    assert.deepEqual(result.tied, ['SPEAK']); assert.equal(result.draw, null);
    assert.deepEqual(result.probabilities, reference.probabilities);
    assert.deepEqual(result.effectiveMask, reference.effectiveMask);
    assert.deepEqual(result.biases, reference.biases); assert.equal(result.temperature, reference.temperature);
    assert(Object.isFrozen(result.tied)); assert(Object.isFrozen(result.selected));
  }
});

test('B3: an exact two-way top tie uses one original seeded draw within canonical options', () => {
  const d = decision({ SPEAK: 4, THINK: 4 });
  for (const [seed, draw, option] of [[0, 0.26642920868471265, 'THINK'], [1, 0.6270739405881613, 'SPEAK']] as const) {
    const result = top({ decision: d, seed });
    assert.deepEqual(result.tied, ['THINK', 'SPEAK']); assert.equal(result.draw, draw);
    assert.equal(result.selected?.option, option);
    assert.deepEqual(result, top({ decision: d, seed }));
  }
});

test('B4: 1000 fixed seeds stay inside the two tied maxima without a fixed winner', t => {
  const counts = { THINK: 0, SPEAK: 0 };
  const d = decision({ SPEAK: 4, THINK: 4 });
  for (let seed = 0; seed < 1000; seed++) {
    const result = top({ decision: d, seed });
    assert(result.selected?.option === 'THINK' || result.selected?.option === 'SPEAK');
    counts[result.selected.option]++;
  }
  assert(counts.THINK >= 450 && counts.THINK <= 550);
  assert(counts.SPEAK >= 450 && counts.SPEAK <= 550);
  t.diagnostic(JSON.stringify({ syntheticSeeds: '0..999', counts }));
});

test('B5: a three-way tie preserves canonical THINK/SPEAK/ASK order and equal intervals', () => {
  const d = decision({ THINK: 3, SPEAK: 3, ASK: 3 });
  for (const [seed, option] of [[0, 'THINK'], [1, 'SPEAK'], [2, 'ASK']] as const) {
    const result = top({ decision: d, seed });
    assert.deepEqual(result.tied, ['THINK', 'SPEAK', 'ASK']);
    assert(result.draw !== null);
    assert.equal(result.selected?.option, option);
    assert.equal(result.selected?.option, result.tied[Math.floor(result.draw * 3)]);
  }
});

test('B6: THINK can be the unique maximum; close but unequal values are not ties', () => {
  for (const d of [decision({ THINK: 3, SPEAK: 2.2 }), decision({ THINK: 1 + Number.EPSILON, SPEAK: 1 })]) {
    const result = top({ decision: d });
    assert.equal(result.selected?.option, 'THINK'); assert.deepEqual(result.tied, ['THINK']);
    assert.equal(result.draw, null);
  }
});

test('B7: missing SPEAK payload removes its high score before top selection', () => {
  const result = top({ decision: decision({ SPEAK: 4, SILENT: 1 }, {}) });
  assert.equal(result.effectiveMask.SPEAK, false); assert.equal(result.probabilities.SPEAK, 0);
  assert.equal(result.selected?.option, 'SILENT'); assert.deepEqual(result.tied, ['SILENT']); assert.equal(result.draw, null);
});

test('B8: the original hard mask excludes a higher-scored SPEAK', () => {
  const result = top({ decision: decision({ SPEAK: 4, ASK: 3 }), mask: { ...all, SPEAK: false } });
  assert.equal(result.effectiveMask.SPEAK, false); assert.equal(result.probabilities.SPEAK, 0);
  assert.equal(result.selected?.option, 'ASK'); assert.deepEqual(result.tied, ['ASK']); assert.equal(result.draw, null);
});

test('B9: payload-free equal scores tie REST/SILENT without a quiet-option priority', () => {
  for (const [seed, option] of [[0, 'REST'], [1, 'SILENT']] as const) {
    const result = top({ decision: decision({}, {}), seed });
    assert.deepEqual(result.tied, ['REST', 'SILENT']); assert.equal(result.selected?.option, option);
    assert(result.draw !== null);
  }
});

test('B10: top includes the original FIXED rest bias rather than comparing raw model scores', () => {
  const result = top({ decision: decision({ SPEAK: 4, REST: 3.6 }), parameters: FIXED_DECISION_POLICY,
    modulation: { ...neutral, restBias: 1 }, initiative: false });
  assert.equal(result.biases.SPEAK, -.125); assert.equal(result.biases.REST, .5);
  assert.equal(result.selected?.option, 'REST'); assert.deepEqual(result.tied, ['REST']); assert.equal(result.draw, null);
});

test('B11: raw-score ties need not remain tied after the original FIXED bias', () => {
  const result = top({ decision: decision({ SPEAK: 4, THINK: 4 }), parameters: FIXED_DECISION_POLICY,
    modulation: { ...neutral, restBias: 1 }, initiative: false });
  assert.equal(result.biases.SPEAK, -.125); assert.equal(result.biases.THINK, 0);
  assert.equal(result.selected?.option, 'THINK'); assert.deepEqual(result.tied, ['THINK']); assert.equal(result.draw, null);
});

test('TOP with no eligible option is explicit, with no draw or fallback', () => {
  const result = top({ mask: mask() });
  assert.equal(result.status, 'NO_SELECTION'); assert.equal(result.selected, null); assert.equal(result.draw, null);
  assert.deepEqual(result.tied, []); assert.deepEqual(result.probabilities, numbers(0)); assert(Object.isFrozen(result.tied));
});

test('fit retains the explicit non-learning selection flag without changing its probability objective', () => {
  const samples = [dev({ modulation: { ...neutral, restBias: 1 } })];
  const baseline = fitDecisionPolicy(samples, { epochs: 1 });
  assert.equal(Object.hasOwn(baseline.parameters, 'selection'), false);
  for (const selection of ['sample', 'top'] as const) {
    const fitted = fitDecisionPolicy(samples, { epochs: 1, initialParameters: { ...MODEL_ONLY_DECISION_POLICY, selection } });
    const { selection: preserved, ...numerical } = fitted.parameters;
    assert.equal(preserved, selection); assert.deepEqual(numerical, baseline.parameters);
    assert.deepEqual(fitted.diagnostics, baseline.diagnostics);
  }
});
