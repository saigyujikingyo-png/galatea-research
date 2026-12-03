import assert from 'node:assert/strict';
import test from 'node:test';
import { CP1_DECISION_POLICY, CP1_NETWORK_DECISION_POLICY } from '../examples/cp1-local-config.mjs';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, FIXED_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import { decodeDecisionV5, projectDecisionV5 } from '../src/cognitive-effector-decision.ts';

// Pure policy acceptance using the actual exported CP1 recipes and V5 decoder.
// These invented modulation values are controlled inputs, not learned weights or
// evidence that createBindings, a native network, the Host or a device executed.
const vector = value => Object.fromEntries(DECISION_OPTIONS.map(option => [option, value]));
const neutral = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5,
  restBias: .5, verbosity: .5, riskAversion: .5 });
const mask = Object.freeze({ ...vector(true), ACT: false, RECALL: false });
const near = (actual, expected) => assert(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
function input(scores = {}, enabled = mask, utilities) {
  const decoded = decodeDecisionV5(JSON.stringify({ version: 5,
    z: { ...vector(-4), SPEAK: .02, SILENT: 0, ACT: 4, RECALL: 3, ASK: 3.5, ...scores },
    payloads: { SPEAK: { mode: 'SAY', say: 'Synthetic policy reply.' },
      ACT: { action: 'READ', item: 't999' }, RECALL: { query: 'Synthetic unavailable recall.' } } }));
  assert(decoded, 'synthetic V5 must pass the production decoder');
  return { decision: projectDecisionV5(decoded), mask: enabled, initiative: false, seed: 11,
    ...(utilities === undefined ? {} : { opportunityUtilities: utilities }) };
}
function choose(common, modulation, parameters = CP1_NETWORK_DECISION_POLICY) {
  return selectDecision({ ...common, modulation, parameters });
}

test('the network recipe changes a unique TOP winner for the same logits, seed and mask', () => {
  // Pressure=.5 gives verbosity=.4. The fixed SPEAK coefficient .5 makes its
  // adjustment -.05: .02 -> -.03, while SILENT stays 0. Neither choice is tied.
  const pressure = { ...neutral, verbosity: .4 };
  for (const seed of [0, 11, 0xffffffff]) {
    const common = { ...input(), seed };
    const paired = choose(common, neutral), active = choose(common, pressure);
    assert.equal(paired.status, 'SELECTED'); assert.equal(active.status, 'SELECTED');
    assert.equal(paired.selected.option, 'SPEAK'); assert.equal(active.selected.option, 'SILENT');
    near(paired.biases.SPEAK, 0); near(active.biases.SPEAK, -.05);
    near(common.decision.z.SPEAK + active.biases.SPEAK, -.03);
    near(common.decision.z.SILENT + active.biases.SILENT, 0);
    assert.deepEqual(paired.tied, ['SPEAK']); assert.deepEqual(active.tied, ['SILENT']);
    assert.equal(paired.draw, null); assert.equal(active.draw, null);
    assert.equal(paired.temperature, .7); assert.equal(active.temperature, .7);
    assert.deepEqual(paired.effectiveMask, active.effectiveMask);
    for (const result of [paired, active]) for (const option of ['ACT', 'RECALL', 'ASK']) {
      // ACT/RECALL are denied despite larger scores; ASK lacks its payload.
      assert.equal(result.effectiveMask[option], false); assert.equal(result.probabilities[option], 0);
    }
  }
});

test('neutral retains the original CP1 full selection, including utilities, ties and no eligible option', () => {
  assert.deepEqual(CP1_NETWORK_DECISION_POLICY.weights, FIXED_DECISION_POLICY.weights);
  assert.equal(CP1_NETWORK_DECISION_POLICY.selection, 'top');
  assert.equal(CP1_NETWORK_DECISION_POLICY.temperatureBase, .7);
  assert.equal(CP1_NETWORK_DECISION_POLICY.temperatureSlope, 0);
  assert.deepEqual(CP1_DECISION_POLICY, { ...MODEL_ONLY_DECISION_POLICY, temperatureBase: .7, selection: 'top' });
  assert.equal(MODEL_ONLY_DECISION_POLICY.selection, undefined);
  assert.equal(MODEL_ONLY_DECISION_POLICY.temperatureBase, 1);
  assert.equal(MODEL_ONLY_DECISION_POLICY.temperatureSlope, 0);
  assert(Object.values(MODEL_ONLY_DECISION_POLICY.weights).flat().every(value => value === 0));

  const cases = [input(), input({ SPEAK: 0 }),
    input({}, mask, { ...vector(0), SPEAK: -.2, SILENT: .1 }), input({}, vector(false))];
  for (const common of cases) for (const seed of [0, 42, 0xffffffff]) {
    const paired = { ...common, seed };
    assert.deepEqual(choose(paired, neutral), choose(paired, neutral, CP1_DECISION_POLICY));
  }
  assert.deepEqual(choose(cases[1], neutral).tied, ['SPEAK', 'SILENT']);
  assert.equal(choose(cases[2], neutral).selected.option, 'SILENT');
  const absent = choose(cases[3], neutral);
  assert.equal(absent.status, 'NO_SELECTION'); assert.equal(absent.selected, null);
  assert.deepEqual(absent.tied, []); assert.equal(absent.draw, null);
});

test('fixed weights preserve the three-axis directions and zero weights remain an explicit inert comparator', () => {
  // Independent arithmetic for excess (arousal, pressure, doubt)=(.25,.5,.75).
  // Neither explorationTemperature nor proactiveThreshold moves in this kernel.
  const modulation = { ...neutral, restBias: .45, verbosity: .4, riskAversion: .65 };
  const expected = { THINK: 0, RECALL: .0375, SPEAK: -.1125, ASK: -.05, ACT: -.05, REST: -.05, SILENT: -.025 };
  const common = input(), active = choose(common, modulation);
  for (const option of DECISION_OPTIONS) near(active.biases[option], expected[option]);
  const zeroActive = choose(common, modulation, CP1_DECISION_POLICY);
  assert.deepEqual(zeroActive, choose(common, neutral, CP1_DECISION_POLICY));
  assert.equal(zeroActive.selected.option, 'SPEAK');

  const denied = choose(input({}, { ...mask, SPEAK: false, REST: false, SILENT: false }), modulation);
  assert.equal(denied.status, 'NO_SELECTION');
  assert(Object.values(denied.effectiveMask).every(value => value === false));
  assert(Object.values(denied.probabilities).every(value => value === 0));
});
