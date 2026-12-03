import assert from 'node:assert/strict';
import test from 'node:test';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { decodeDecisionV5, projectDecisionV5 } from '../src/cognitive-effector-decision.ts';

// Invented mechanism examples, not the owner's captured requests or a quality test.
// Retain the original temperature-only candidate and its numerical evidence. The
// current CP1 example explicitly selects TOP and has separate acceptance cases.
const CP1_DECISION_POLICY = Object.freeze({ ...MODEL_ONLY_DECISION_POLICY, temperatureBase: 0.7 });
const vector = value => Object.fromEntries(DECISION_OPTIONS.map(option => [option, value]));
const mask = Object.fromEntries(DECISION_OPTIONS.map(option => [option, ['SPEAK', 'REST', 'SILENT'].includes(option)]));
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
function choose(scores, payloads, parameters = CP1_DECISION_POLICY, enabled = mask) {
  const wire = decodeDecisionV5(JSON.stringify({ version: 5, z: { ...vector(0), ...scores }, payloads }));
  assert(wire);
  return selectDecision({ decision: projectDecisionV5(wire), parameters, mask: enabled, modulation, initiative: false, seed: 42 });
}
const spoken = { SPEAK: { mode: 'SAY', say: 'Synthetic reply.' } };
const near = (actual, expected) => assert(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);

test('CP1 candidate preserves a higher spoken preference for the same draw without forcing speech', () => {
  const baseline = choose({ SPEAK: 1 }, spoken, MODEL_ONLY_DECISION_POLICY);
  const candidate = choose({ SPEAK: 1 }, spoken);
  assert.equal(baseline.selected?.option, 'REST');
  assert.equal(candidate.selected?.option, 'SPEAK');
  near(candidate.draw, 0.6011037519201636); // Independent, frozen seed=42 one-step oracle.
  assert.equal(candidate.draw, baseline.draw);
  // Three eligible options with scores (1, 0, 0): logistic(score / T - log(2)).
  near(candidate.probabilities.SPEAK, 1 / (1 + 2 * Math.exp(-10 / 7)));
  assert(candidate.probabilities.REST > 0 && candidate.probabilities.SILENT > 0);
  for (const option of DECISION_OPTIONS) assert.equal(candidate.biases[option], 0);
  assert.equal(candidate.temperature, .7);
  assert.equal(baseline.temperature, 1);
  assert.equal(MODEL_ONLY_DECISION_POLICY.temperatureBase, 1);
});

test('the same candidate sharpens a quiet preference and preserves missing or denied payloads', () => {
  const quiet = choose({ REST: 1 }, spoken);
  near(quiet.probabilities.REST, 1 / (1 + 2 * Math.exp(-10 / 7)));
  assert.equal(quiet.selected?.option, 'REST');
  for (const result of [choose({ SPEAK: 4 }, {}), choose({ SPEAK: 4 }, spoken, CP1_DECISION_POLICY, { ...mask, SPEAK: false })]) {
    assert.equal(result.effectiveMask.SPEAK, false);
    assert.equal(result.probabilities.SPEAK, 0);
    near(result.probabilities.REST, .5);
    near(result.probabilities.SILENT, .5);
    assert(['REST', 'SILENT'].includes(result.selected?.option));
  }
  assert.deepEqual(choose({}, {}), { ...choose({}, {}, MODEL_ONLY_DECISION_POLICY), temperature: .7 });
});

test('temperature preserves the selected written text without substituting spoken text', () => {
  const payloads = { SPEAK: { mode: 'WRITE', write: 'Synthetic written reply.' } };
  const result = choose({ SPEAK: 1 }, payloads);
  assert.equal(result.selected?.option, 'SPEAK');
  // The policy projection carries text; V5 mode handling belongs to the existing
  // effector/native tests, not this selector-level check.
  assert.deepEqual(result.selected.payload, { text: 'Synthetic written reply.' });
});
