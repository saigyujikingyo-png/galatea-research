import assert from 'node:assert/strict';
import test from 'node:test';
import { allocate, choose, coneShares, privateBudgets, propose, randomStream } from './allocation.ts';
import { WakingHypotheses } from '../response-preparation/waking-hypotheses.ts';

test('a directionless cone preserves an unequal prior; symmetry also needs equal values', () => {
  const p = [.7, .2, .1];
  const flat = coneShares(p, [1, 0, -1], 0);
  for (const [i, value] of flat.entries()) assert.ok(Math.abs(value-p[i]!) < 1e-12);
  assert.deepEqual(coneShares([1,1,1], null, 1), [1/3,1/3,1/3]);
  const valued = coneShares(p,null,.8,[1,1,12]);
  assert.ok(valued[2]! > valued[0]!); assert.deepEqual(p,[.7,.2,.1]);
});
test('a narrowing cone converges to supported axial branches, with ties and zero mass preserved', () => {
  const p=[.4,.3,.3], angles=[1,0,-1];
  assert.ok(coneShares(p,angles,.7)[0]! > coneShares(p,angles,.2)[0]!);
  assert.deepEqual(coneShares(p,angles,1),[1,0,0]);
  assert.deepEqual(coneShares([0,.75,.25],[1,.3,.3],1),[0,.75,.25]);
  assert.ok(coneShares(p,angles,1-Number.EPSILON).every(Number.isFinite));
  assert.throws(() => coneShares([.4,.6],[0,2],.5));
  assert.throws(() => coneShares([.4,.6],null,0,[0,0]));
});
test('all arms conserve the exact number of visits and never sample an impossible alternative', () => {
  const p=[0,.6,.35,.05], rng=randomStream(89);
  for(const budget of [0,1,6,12,29]) for(const arm of ['quota','iid','residual','top'] as const) {
    const v=allocate(p,budget,arm,rng);
    assert.equal(v[0],0); assert.equal(v.reduce((a,b)=>a+b,0),budget);
  }
  assert.equal(choose([0,.5,.5],0),1); assert.equal(choose([.5,0,.5],.5),2);
});
test('a correct low-mass branch survives across seeds; a deterministic integer quota can miss it every time', () => {
  const p=[.75,.20,.05];
  assert.equal(allocate(p,6,'quota',randomStream(0))[2],0);
  let tail=0;
  for(let seed=0;seed<3000;seed++) tail+=allocate(p,6,'residual',randomStream(seed))[2]!;
  assert.ok(Math.abs(tail / 3000 - .30) < .025, String(tail));
});
test('finite visits can stay entirely nonverbal; repeated visits can extend one strong private branch', () => {
  const p=Array<number>(8).fill(1/8);
  assert.deepEqual(privateBudgets(p,[3,0,0,0,1,1,1,0],0),Array(8).fill(0));
  assert.deepEqual(privateBudgets([.8,.2],[6,0],0),[20,0]);
  assert.deepEqual(privateBudgets([.4,.32,.28],[3,3,2],0),[8,8,0]);
});
test('an internal resample adds no posterior evidence; a proposal requires a new, matching observation', () => {
  const h=new WakingHypotheses({ forward:.5, turn:.5 });
  h.observe('visual',1,100,[{intent:'forward',mass:.8},{intent:'turn',mass:.2}]);
  const snapshot=h.probabilities(100);
  const p=[snapshot.forward!,snapshot.turn!], visits=allocate([1,0],12,'iid',randomStream(109));
  assert.deepEqual(h.probabilities(100),snapshot);
  assert.equal(propose(p,visits,null,0,100),null);
  assert.equal(propose(p,visits,{branch:1,atMs:100},0,100),null);
  assert.equal(propose(p,visits,{branch:0,atMs:99},0,100),null);
  assert.deepEqual(propose(p,visits,{branch:0,atMs:100},0,100),{branch:0,origin:'rehearsal',observedAtMs:100});
  assert.equal(h.observe('visual',1,100,[{intent:'turn',mass:1}]),false);
  assert.ok(h.observe('visual',2,400,[{intent:'forward',mass:.05},{intent:'turn',mass:.95}]));
  const fresh=h.probabilities(400);
  assert.deepEqual(propose([fresh.forward!,fresh.turn!],[0,6],{branch:1,atMs:400},0,400)?.branch,1);
});
