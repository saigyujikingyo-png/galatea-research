import assert from 'node:assert/strict';
import test from 'node:test';
import { CoreError } from '../src/validation.ts';
import { AFFECT_FEATURE_NAMES, AFFECT_FEATURE_SCHEMA, affectNormalizedAge, copyAffectFeatureEvent } from '../src/affect-feature-contract.ts';

function frame() {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[2] = 0.75; mask[2] = true;
  return { schema: AFFECT_FEATURE_SCHEMA, channel: 'interaction' as const, origin: 'external' as const, private: false,
    refs: [{ id: 'synthetic-source', revision: 1 }], observedAtWallMs: 100_000, values, mask };
}
const rejected = (error: unknown) => error instanceof CoreError && error.code === 'AFFECT_FEATURE_INVALID';

test('fixed feature order, signed slots, masks and age transform match the network contract', () => {
  assert.equal(AFFECT_FEATURE_NAMES.length, 16);
  assert.equal(AFFECT_FEATURE_NAMES[5], 'memory.valence'); assert.equal(AFFECT_FEATURE_NAMES[11], 'reasoning.valence');
  assert.equal(affectNormalizedAge(0), 0); assert.equal(affectNormalizedAge(3_600_000), 1);
  assert.equal(affectNormalizedAge(7_200_000), 1); assert.throws(() => affectNormalizedAge(-1), rejected);
  const event = frame(), value = copyAffectFeatureEvent(event);
  event.values[2] = 0; event.refs[0]!.revision = 2;
  assert.equal(value.values[2], 0.75); assert.equal(value.refs[0]!.revision, 1);
  assert(Object.isFrozen(value) && Object.isFrozen(value.values) && Object.isFrozen(value.mask) && Object.isFrozen(value.refs[0]));
  assert.equal(Object.isFrozen(event), false);
});

test('all descriptors are captured without evaluating accessors, proxy traps, holes or extra fields', () => {
  let touched = 0;
  const cases: unknown[] = [
    { ...frame(), get values() { touched++; return []; } },
    new Proxy(frame(), { ownKeys() { touched++; return []; } }),
    { ...frame(), extra: true },
    { ...frame(), values: Array(16) },
    { ...frame(), refs: [{ get id() { touched++; return 'synthetic'; }, revision: 1 }] },
    { ...frame(), values: new Proxy(Array<number>(16).fill(0), { get() { touched++; return 0; } }) },
  ];
  for (const value of cases) assert.throws(() => copyAffectFeatureEvent(value), rejected);
  assert.equal(touched, 0);
});

test('channel restrictions prevent body injection, origin laundering and unmasked storage', () => {
  for (const slot of [0, 1, 5, 11, 14]) {
    const e = frame(); e.values[slot] = 0.3; e.mask[slot] = true;
    assert.throws(() => copyAffectFeatureEvent(e), rejected);
  }
  const hidden = frame(); hidden.values[4] = 0.2;
  assert.throws(() => copyAffectFeatureEvent(hidden), rejected);
  assert.throws(() => copyAffectFeatureEvent({ ...frame(), origin: 'self-generated', private: true }), rejected);
  for (const value of [NaN, Infinity, -0.1, 1.1]) {
    const e = frame(); e.values[2] = value; assert.throws(() => copyAffectFeatureEvent(e), rejected);
  }
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[11] = -0.8; mask[11] = true;
  const reasoning = { ...frame(), channel: 'reasoning', origin: 'self-generated', private: true, values, mask };
  assert.equal(copyAffectFeatureEvent(reasoning).values[11], -0.8);
  assert.throws(() => copyAffectFeatureEvent({ ...reasoning, origin: 'external' }), rejected);
  assert.throws(() => copyAffectFeatureEvent({ ...reasoning, private: false }), rejected);
  assert.throws(() => copyAffectFeatureEvent({ ...reasoning, refs: [] }), rejected);
});
