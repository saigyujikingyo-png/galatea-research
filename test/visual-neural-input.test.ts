import assert from 'node:assert/strict';
import test from 'node:test';
import { captureVisualNeuralSample, visualObservationForN2, VISUAL_NEURAL_FIELDS,
  VISUAL_NEURAL_PROFILE, VISUAL_NEURAL_SOURCE_VERSION } from '../src/visual-neural-input.ts';

function sample() {
  return { sourceVersion: VISUAL_NEURAL_SOURCE_VERSION, sourceEpoch: 'synthetic-camera-capture', sampleSeq: 17,
    values: [.5, 0, .2, 0, .5, .3, .1, -.5, .5, -.25, .25, .125],
    known: [true, false, true, false, true, true, true, true, true, true, true, true] };
}

test('V12 captures one nonidentity sample, retaining unknown light and detail without filling them', () => {
  const input = sample(), captured = captureVisualNeuralSample(input);
  assert.equal(VISUAL_NEURAL_PROFILE, 'V12-frame-v1'); assert.equal(VISUAL_NEURAL_FIELDS.length, 12);
  assert.deepEqual(captured.values, input.values); assert.deepEqual(captured.known, input.known);
  input.values[0] = .9; input.known[1] = true; input.sampleSeq = 18;
  assert.equal(captured.values[0], .5); assert.equal(captured.known[1], false); assert.equal(captured.sampleSeq, 17);
  assert.ok(Object.isFrozen(captured) && Object.isFrozen(captured.values) && Object.isFrozen(captured.known));
});

test('projection preserves the original capture identity and mapped age without making a quiet reset', () => {
  const captured = captureVisualNeuralSample(sample());
  for (const ageMs of [null, 0, 5000]) {
    const e = visualObservationForN2(captured, { arrivalMs: 100, ageMs });
    assert.equal(e.externalStimulus, false); assert.equal(e.arrivalMs, 100);
    assert.equal(e.groups.V12!.ageMs, ageMs);
    assert.deepEqual(e.groups.V12!.measurement, { sourceEpoch: captured.sourceEpoch, sampleSeq: 17 });
    assert.deepEqual(e.groups.V12!.values, captured.values); assert.equal(Object.keys(e.groups).join(','), 'V12');
  }
});

test('malformed, nonfinite, out of range and noncanonical unknown values are refused', () => {
  const base = sample();
  const bad = [ { ...base, sourceVersion: 'other' }, { ...base, sampleSeq: 1.5 }, { ...base, sourceEpoch: '\ud800' },
    { ...base, values: base.values.slice(1) }, { ...base, known: base.known.slice(1) },
    { ...base, values: base.values.map((v, i) => i === 0 ? -1 : v) },
    { ...base, values: base.values.map((v, i) => i === 7 ? 1.1 : v) },
    { ...base, values: base.values.map((v, i) => i === 1 ? .1 : v) },
    { ...base, values: base.values.map((v, i) => i === 1 ? NaN : v) } ];
  for (const input of bad) assert.throws(() => captureVisualNeuralSample(input), /VISUAL_NEURAL_INPUT/);
  for (const ageMs of [-1, Infinity]) assert.throws(() => visualObservationForN2(captureVisualNeuralSample(base), { arrivalMs: 10, ageMs }));
  assert.throws(() => visualObservationForN2(captureVisualNeuralSample(base), { arrivalMs: NaN, ageMs: null }));
});

test('the boundary rejects executable or extra properties without invoking getters', () => {
  let invoked = 0;
  const getter = { ...sample(), get frameBytes() { invoked++; return 'not-an-image'; } };
  assert.throws(() => captureVisualNeuralSample(getter)); assert.equal(invoked, 0);
  assert.throws(() => captureVisualNeuralSample(new Proxy(sample(), {})));
  assert.throws(() => captureVisualNeuralSample({ ...sample(), privateText: 'synthetic-extra' }));
});
