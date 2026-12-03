import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { FIXED_DECISION_POLICY, MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';

// Execute the real example with only its private-input and final factory seams
// replaced. No endpoint, custody, Store or physical device is opened by this check.
test('CP1 example assembles both learned formats with the same nonzero policy and keeps off unchanged', async () => {
  const original = readFileSync(new URL('../examples/cp1-local-config.mjs', import.meta.url), 'utf8');
  for (const mode of [undefined, 'off', 'network', 'network-n2']) {
    const input = { perception: {}, affect: mode === undefined ? undefined : { mode },
      callBudgetProfile: undefined, requestRecipe: {}, identity: {}, contact: {} };
    let source = original.replace("import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';",
      'const createCp1LocalBindings = (config) => config;');
    source = source.replace("'../src/cognitive-decision-policy.ts'",
      JSON.stringify(new URL('../src/cognitive-decision-policy.ts', import.meta.url).href));
    source = source.replace("throw new Error('CP1_PRIVATE_INPUTS_REQUIRED');", 'return ' + JSON.stringify(input) + ';');
    const module = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
    const config = await module.createBindings({ send: () => { throw new Error('MUST_NOT_SEND'); } });
    const expected = mode === 'network' || mode === 'network-n2'
      ? { ...FIXED_DECISION_POLICY, temperatureBase: .7, temperatureSlope: 0, selection: 'top' }
      : { ...MODEL_ONLY_DECISION_POLICY, temperatureBase: .7, selection: 'top' };
    assert.deepEqual(config.decision.parameters, expected);
    assert.deepEqual(config.decision.affect, input.affect);
    assert.equal(config.observationVersion, 'V2');
  }
});
