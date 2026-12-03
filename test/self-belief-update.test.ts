import assert from 'node:assert/strict';
import { test } from 'node:test';
import { evaluateSelfAttributeBelief } from '../src/self-belief-update.ts';
import type { SelfBeliefInput, SelfBeliefObservation, SelfBeliefRoot, SelfBeliefValue } from '../src/self-belief-update.ts';

const A = { kind: 'text', text: 'A' } as const, B = { kind: 'text', text: 'B' } as const;
const H = 1000, T = 100_000;
const ref = (id: string, revision = 1) => ({ id, revision });
const root = (id: string, occurredAt: number | null = T, recordedAt = occurredAt ?? T): SelfBeliefRoot =>
  ({ ref: ref(id), occurredAt, recordedAt });
const row = (id: string, roots: string[], value: SelfBeliefObservation['value'] = A,
  validFrom: number | null = null, validTo: number | null = null): SelfBeliefObservation =>
  ({ memoryRef: ref(id), rootEventRefs: roots.map(id => ref(id)), supportingRootEventRefs: roots.map(id => ref(id)),
    value, validFrom, validTo });
const input = (roots: SelfBeliefRoot[] = [], observations: SelfBeliefObservation[] = [],
  patch: Partial<SelfBeliefInput> = {}): SelfBeliefInput => ({
  coreId: 'synthetic-self', attributeRef: { namespace: 'synthetic', id: 'empirical-property', revision: 1 },
  domain: [{ ...A }, { ...B }], asOf: T, halfLifeMs: H, roots, observations, ...patch,
});
const close = (actual: number, expected: number) => assert(Math.abs(actual - expected) <= 1e-14, `${actual} != ${expected}`);

test('no usable evidence stays UNKNOWN despite the uniform prior; unknown/out-of-domain are not countervotes', () => {
  for (const rows of [[], [row('m', ['r'], { kind: 'unknown', reason: 'withheld' })],
    [row('m', ['r'], { kind: 'text', text: 'outside' })]]) {
    const result = evaluateSelfAttributeBelief(input([root('r')], rows));
    assert.equal(result.status, 'UNKNOWN'); assert.equal(result.effectiveMass, 0); assert.equal(result.conflict, null);
    assert.deepEqual(result.candidates.map(c => c.probability), [.5, .5]);
  }
});

test('two independent fresh reports have analytic posterior 5/6, support 2, conflict 0', () => {
  const result = evaluateSelfAttributeBelief(input([root('a'), root('b')], [row('m1', ['a']), row('m2', ['b'])]));
  assert.equal(result.status, 'SUPPORTED'); assert.equal(result.effectiveMass, 2); assert.equal(result.conflict, 0);
  close(result.candidates[0]!.probability, 5 / 6); close(result.candidates[1]!.probability, 1 / 6);
  assert.equal(result.candidates[0]!.alpha, 2.5);
});

test('100 duplicate summaries of the same root do not multiply support', () => {
  const single = evaluateSelfAttributeBelief(input([root('a')], [row('m', ['a'])]));
  const repeated = evaluateSelfAttributeBelief(input([root('a')], Array.from({ length: 100 }, (_, i) => row('m' + i, ['a']))));
  assert.deepEqual(repeated.candidates, single.candidates); assert.equal(repeated.effectiveMass, 1);
  assert.equal(repeated.groups.length, 1); assert.equal(repeated.groups[0]!.memoryRefs.length, 100);
});

test('source overlap closes transitively and splits one family equally among distinct values', () => {
  const result = evaluateSelfAttributeBelief(input([root('a'), root('b'), root('c')], [
    row('m1', ['a']), row('m2', ['a', 'b']), row('m3', ['b', 'c'], B), row('m4', ['c'], A),
  ]));
  assert.equal(result.groups.length, 1); assert.equal(result.effectiveMass, 1);
  assert.deepEqual(result.candidates.map(c => c.support), [.5, .5]);
  assert.deepEqual(result.candidates.map(c => c.probability), [.5, .5]);
  assert.equal(result.conflict, 1); assert.equal(result.status, 'CONFLICT');
});

test('full lineage correlates summaries while only their actual claim roots determine age', () => {
  const result = evaluateSelfAttributeBelief(input([root('old1', T - 4 * H), root('old2', T - 4 * H), root('fresh')], [
    { ...row('m1', ['old1', 'fresh']), supportingRootEventRefs: [ref('old1')] },
    { ...row('m2', ['old2', 'fresh']), supportingRootEventRefs: [ref('old2')] },
  ]));
  assert.equal(result.groups.length, 1, 'the full shared lineage must still de-duplicate the family');
  assert.equal(result.effectiveMass, 1 / 16); assert.equal(result.candidates[0]!.probability, 9 / 17);
  assert.equal(result.groups[0]!.eventAt, T - 4 * H);
  assert.deepEqual(result.groups[0]!.contributions[0]!.roots.map(root => root.ref.id).sort(), ['old1', 'old2']);
  assert(result.groups[0]!.roots.some(root => root.ref.id === 'fresh'), 'unrelated provenance remains visible, but has no time weight');
});

test('a new opposing claim in the same family does not rejuvenate an old value', () => {
  const result = evaluateSelfAttributeBelief(input([root('old', T - 4 * H), root('fresh')], [
    { ...row('ma', ['old', 'fresh']), supportingRootEventRefs: [ref('old')] },
    { ...row('mb', ['old', 'fresh'], B), supportingRootEventRefs: [ref('fresh')] },
  ]));
  assert.equal(result.groups.length, 1); assert.equal(result.effectiveMass, 17 / 32);
  assert.deepEqual(result.candidates.map(c => c.support), [1 / 32, 1 / 2]);
  assert.equal(result.candidates[1]!.probability, 32 / 49); close(result.conflict!, 64 / 289);
  assert.deepEqual(result.groups[0]!.contributions.map(c => c.eventAt), [T - 4 * H, T]);
});

test('supporting roots must be an explicit nonempty subset of the original memory lineage', () => {
  const roots = [root('a'), root('b')];
  for (const support of [[], [ref('b')]])
    assert.throws(() => evaluateSelfAttributeBelief(input(roots,
      [{ ...row('m', ['a']), supportingRootEventRefs: support }])), /SELF_BELIEF_SUPPORTING_ROOTS/);
});

test('independent opposing observations retain maximal normalized conflict', () => {
  const result = evaluateSelfAttributeBelief(input([root('a'), root('b')], [row('ma', ['a']), row('mb', ['b'], B)]));
  assert.equal(result.effectiveMass, 2); assert.equal(result.conflict, 1); assert.equal(result.status, 'CONFLICT');
  assert.deepEqual(result.candidates.map(c => c.probability), [.5, .5]);
});

test('two new counterreports after four half-lives give p(B)=.8 without hiding older opposition', () => {
  const result = evaluateSelfAttributeBelief(input([root('a1'), root('a2'), root('b1', T + 4 * H), root('b2', T + 4 * H)], [
    row('ma1', ['a1']), row('ma2', ['a2']), row('mb1', ['b1'], B), row('mb2', ['b2'], B),
  ], { asOf: T + 4 * H }));
  close(result.effectiveMass, 17 / 8); close(result.candidates[0]!.support, 1 / 8);
  close(result.candidates[1]!.probability, .8); close(result.conflict!, 64 / 289);
  assert.equal(result.status, 'SUPPORTED'); assert.equal(result.groups.length, 4);
  assert(result.sourceRefs.some(r => r.id === 'a1')); assert(result.sourceRefs.some(r => r.id === 'ma2'));
});

test('original event time overrides recent recording; only a missing event time uses the original recordedAt', () => {
  const result = evaluateSelfAttributeBelief(input([root('old', T - 4 * H, T), root('fallback', null, T - H)], [
    row('fresh-summary', ['old']), row('fallback-summary', ['fallback'], B),
  ]));
  close(result.candidates[0]!.support, 1 / 16); close(result.candidates[1]!.support, .5);
  assert.equal(result.groups.find(g => g.roots[0]!.ref.id === 'old')!.roots[0]!.timeBasis, 'occurredAt');
  assert.equal(result.groups.find(g => g.roots[0]!.ref.id === 'fallback')!.roots[0]!.timeBasis, 'recordedAt');
});

test('SUPPORTED keeps a very small opposing contribution numerically visible', () => {
  const result = evaluateSelfAttributeBelief(input([root('a1'), root('a2'), root('old', T - 80 * H)], [
    row('ma1', ['a1']), row('ma2', ['a2']), row('old-memory', ['old'], B),
  ]));
  assert.equal(result.status, 'SUPPORTED'); assert.equal(result.candidates[1]!.support, 2 ** -80);
  assert(result.conflict! > 0); assert.equal(result.conflict, 2 ** -79);
  assert(result.sourceRefs.some(source => source.id === 'old'));
});

test('half-open adjacent intervals do not conflict; an actual overlap does', () => {
  const roots = [root('a'), root('b')], observations = [row('ma', ['a'], A, null, T + H), row('mb', ['b'], B, T + H, null)];
  const before = evaluateSelfAttributeBelief(input(roots, observations, { asOf: T + H - 1 }));
  const boundary = evaluateSelfAttributeBelief(input(roots, observations, { asOf: T + H }));
  assert.equal(before.conflict, 0); assert.equal(before.candidates[1]!.support, 0);
  assert.equal(boundary.conflict, 0); assert.equal(boundary.candidates[0]!.support, 0);
  const overlapping = evaluateSelfAttributeBelief(input(roots, [row('ma', ['a'], A, null, T + H + 1), observations[1]!], { asOf: T + H }));
  assert.equal(overlapping.conflict, 1);
});

test('future event or original recording is excluded, and fully decayed evidence remains UNKNOWN', () => {
  const result = evaluateSelfAttributeBelief(input([root('future', T + 1), root('later-recording', T, T + 1)],
    [row('m1', ['future']), row('m2', ['later-recording'], B)]));
  assert.equal(result.status, 'UNKNOWN');
  const underflow = evaluateSelfAttributeBelief(input([root('old', 0)], [row('m', ['old'])], { halfLifeMs: Number.MIN_VALUE }));
  assert.equal(underflow.status, 'UNKNOWN'); assert(underflow.candidates.every(c => Number.isFinite(c.probability)));
});

test('new exact revision/current-set recomputation removes stale support without a retained posterior', () => {
  const initial = input([root('a'), root('b')], [row('ma', ['a']), row('mb', ['b'], B)]);
  const revision = { ...root('a'), ref: ref('a', 2) };
  const corrected = evaluateSelfAttributeBelief(input([revision], [{ ...row('ma2', ['a'], B),
    rootEventRefs: [revision.ref], supportingRootEventRefs: [revision.ref] }]));
  assert.equal(evaluateSelfAttributeBelief(initial).status, 'CONFLICT');
  assert.deepEqual(corrected.candidates.map(c => c.support), [0, 1]); assert.equal(corrected.conflict, 0);
  assert.equal(evaluateSelfAttributeBelief(input()).status, 'UNKNOWN');
  assert.throws(() => evaluateSelfAttributeBelief(input([root('a'), revision], [])), /REVISION_CONFLICT/);
  assert.throws(() => evaluateSelfAttributeBelief(input([revision], [row('ma', ['a'])])), /REVISION_CONFLICT/);
  assert.throws(() => evaluateSelfAttributeBelief(input([], [row('ma', ['missing'])])), /MISSING_ROOT/);
});

test('permutations are deterministic, inputs unchanged and the result is detached and recursively frozen', () => {
  const data = input([root('z'), root('a')], [row('mz', ['z'], B), row('ma', ['a'])]), copy = structuredClone(data);
  const result = evaluateSelfAttributeBelief(data);
  assert.deepEqual(evaluateSelfAttributeBelief({ ...data, roots: [...data.roots].reverse(),
    observations: [...data.observations].reverse(), domain: [...data.domain].reverse() }), result);
  assert.deepEqual(data, copy); assert(Object.isFrozen(result)); assert(Object.isFrozen(result.groups[0]!.roots[0]!.ref));
  (data.domain[0] as { kind: 'text'; text: string }).text = 'changed';
  assert.equal((result.candidates[0]!.value as typeof A).text, 'A');
});

test('finite 2..8 domains preserve exact units and concept revisions and reject invalid numerical parameters', () => {
  const domain: SelfBeliefValue[] = [{ kind: 'number', number: 1, unit: 'cm' }, { kind: 'number', number: 1, unit: 'm' },
    { kind: 'concept', conceptRef: { namespace: 's', id: 'v', revision: 1 } },
    { kind: 'concept', conceptRef: { namespace: 's', id: 'v', revision: 2 } }];
  const result = evaluateSelfAttributeBelief(input([root('r')], [row('m', ['r'], domain[0]!)], { domain }));
  assert.equal(result.candidates.filter(c => c.support === 1).length, 1);
  assert.deepEqual(result.candidates.find(c => c.support === 1)!.value, domain[0]);
  for (const patch of [{ domain: [A] }, { domain: [A, A] }, { domain: Array.from({ length: 9 }, (_, i) => ({ kind: 'text' as const, text: String(i) })) },
    { halfLifeMs: 0 }, { halfLifeMs: NaN }, { halfLifeMs: Infinity }, { asOf: -1 }])
    assert.throws(() => evaluateSelfAttributeBelief(input([], [], patch)), /SELF_BELIEF_/);
  const eight = Array.from({ length: 8 }, (_, i) => ({ kind: 'text' as const, text: String(i) }));
  assert.equal(evaluateSelfAttributeBelief(input([], [], { domain: eight })).candidates.length, 8);
});
