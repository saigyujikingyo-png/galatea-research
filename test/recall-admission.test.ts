import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { interpretRecallComparison } from '../research/recall-admission/interpret.ts';
import type { RecallComparisonObservation, RecallComparisonPlan } from '../research/recall-admission/interpret.ts';
import { compareSyntheticQuery } from '../research/retrieval-baseline/driver.ts';
import { createSyntheticFixture, publishSynthetic, syntheticEvidence } from '../research/retrieval-baseline/fixture.ts';
import type { SyntheticFixture } from '../research/retrieval-baseline/fixture.ts';
import { CoreError } from '../src/validation.ts';

const plan:RecallComparisonPlan={comparisonId:'mechanism-only',armIds:['ar0','bm25'],selectedCount:2,
  topK:2,relevantOrdinals:[0,1],expectation:{kind:'RETURN'}};
const refusalPlan:RecallComparisonPlan={...plan,expectation:{kind:'REFUSE',codes:['STALE_SOURCE']}};
const returned=(ar0:readonly number[],bm25:readonly number[]):RecallComparisonObservation=>
  ({status:'RETURNED',arms:[{id:'ar0',ordinals:ar0},{id:'bm25',ordinals:bm25}]});

function sourceFixture(context:TestContext):SyntheticFixture {
  const fixture=createSyntheticFixture([]);
  context.after(()=>fixture.close());
  for(const [ordinal,namespace] of ['admission-a','admission-b'].entries()) {
    const root=fixture.store.acceptEvent(fixture.scope,{source:namespace,eventKey:'shared-1',
      evidence:syntheticEvidence(namespace)});
    fixture.roots.set(ordinal,root);
    fixture.refs.push(publishSynthetic(fixture.store,fixture.scope,[root],'SYNTHETIC cobalt marker'));
  }
  fixture.store.applyConsumers([fixture.handle]);
  return fixture;
}

function observe(fixture:SyntheticFixture,query:string,afterRanking?:()=>void):RecallComparisonObservation {
  try {
    const result=compareSyntheticQuery(fixture,query,afterRanking);
    return returned(result.ar0.map(hit=>hit.ordinal),result.bm25.map(hit=>hit.ordinal));
  } catch(error) {
    assert.ok(error instanceof CoreError);
    return {status:'REFUSED',code:error.code};
  }
}

test('unexecuted and unknown comparisons preserve their state and never become empty successes',()=>{
  for(const status of ['NOT_RUN','UNKNOWN'] as const) {
    for(const expected of [plan,refusalPlan]) {
      const result=interpretRecallComparison(expected,{status});
      assert.equal(result.status,status);
      assert.equal(result.boundary,'NOT_EVALUATED');
      assert.equal(result.metrics,null);
      assert.equal(result.evidence,'CALLER_RECORDED_ONLY');
    }
  }
});

test('expected source refusal is an infrastructure assertion with no quality score',()=>{
  const result=interpretRecallComparison(refusalPlan,{status:'REFUSED',code:'STALE_SOURCE'});
  assert.equal(result.status,'EXPECTED_REFUSAL');
  assert.equal(result.boundary,'SATISFIED');
  assert.equal(result.refusalCode,'STALE_SOURCE');
  assert.equal(result.metrics,null);
  const mismatch=interpretRecallComparison(refusalPlan,{status:'REFUSED',code:'INVALID_INPUT'});
  assert.equal(mismatch.status,'REJECTED');
  assert.equal(mismatch.reason,'UNEXPECTED_REFUSAL');
  assert.equal(mismatch.refusalCode,'INVALID_INPUT');
  assert.equal(mismatch.metrics,null);
});

test('an unexpected refusal or even empty return fails the whole comparison',()=>{
  const refused=interpretRecallComparison(plan,{status:'REFUSED',code:'STALE_SOURCE'});
  assert.equal(refused.reason,'UNEXPECTED_REFUSAL');
  assert.equal(refused.metrics,null);
  for(const observation of [returned([],[]),returned([0],[1])]) {
    const result=interpretRecallComparison(refusalPlan,observation);
    assert.equal(result.status,'REJECTED');
    assert.equal(result.boundary,'FAILED');
    assert.equal(result.reason,'UNEXPECTED_RETURN');
    assert.equal(result.metrics,null);
  }
});

test('gold denominators survive top-k and supported empty results remain misses',()=>{
  const result=interpretRecallComparison({...plan,topK:1},returned([0],[]));
  assert.equal(result.status,'COMPARABLE');
  assert.deepEqual(result.metrics,[
    {id:'ar0',returnedCount:1,relevantHitCount:1,goldCount:2,hitAtK:true,recallAtK:0.5,fullSupportAtK:false,unknownNonempty:null},
    {id:'bm25',returnedCount:0,relevantHitCount:0,goldCount:2,hitAtK:false,recallAtK:0,fullSupportAtK:false,unknownNonempty:null},
  ]);
  assert.equal(interpretRecallComparison(plan,returned([0,1],[1])).metrics![0]!.fullSupportAtK,true);
});

test('unknown queries have no supported denominator and retain nonempty false-positive observations',()=>{
  const result=interpretRecallComparison({...plan,relevantOrdinals:[]},returned([],[0]));
  assert.deepEqual(result.metrics,[
    {id:'ar0',returnedCount:0,relevantHitCount:0,goldCount:0,hitAtK:null,recallAtK:null,fullSupportAtK:null,unknownNonempty:false},
    {id:'bm25',returnedCount:1,relevantHitCount:0,goldCount:0,hitAtK:null,recallAtK:null,fullSupportAtK:null,unknownNonempty:true},
  ]);
  const emptyPool=interpretRecallComparison({...plan,selectedCount:0,relevantOrdinals:[]},returned([],[]));
  assert.equal(emptyPool.status,'COMPARABLE');
  assert.equal(emptyPool.metrics![0]!.unknownNonempty,false);
});

test('missing, duplicate or foreign arms cannot leave the other arm eligible for scoring',()=>{
  for(const arms of [
    [{id:'ar0',ordinals:[0]}],
    [{id:'ar0',ordinals:[0]},{id:'ar0',ordinals:[1]}],
    [{id:'ar0',ordinals:[0]},{id:'other',ordinals:[]}],
    [{id:'ar0',ordinals:[0]},{id:'bm25',ordinals:[]},{id:'other',ordinals:[]}],
  ]) {
    const result=interpretRecallComparison(plan,{status:'RETURNED',arms});
    assert.equal(result.reason,'INVALID_ARM_SET');
    assert.equal(result.metrics,null);
  }
});

test('rankings reject invalid ordinals without trimming or silently deduplicating',()=>{
  for(const ranking of [[0,0],[2],[-1],[0.5],[Number.NaN],[Number.POSITIVE_INFINITY],new Array<number>(1),[0,1,0]]) {
    const result=interpretRecallComparison(plan,returned([0],ranking));
    assert.equal(result.status,'REJECTED');
    assert.equal(result.reason,'INVALID_RANKING');
    assert.equal(result.metrics,null);
  }
  assert.equal(interpretRecallComparison({...plan,topK:1},returned([0],[0,1])).reason,'INVALID_RANKING');
  assert.equal(interpretRecallComparison({...plan,selectedCount:0,relevantOrdinals:[]},returned([],[0])).reason,'INVALID_RANKING');
});

test('inconsistent plans fail before interpreting any declared execution outcome',()=>{
  const variants:RecallComparisonPlan[]=[
    {...plan,armIds:['ar0','ar0']}, {...plan,armIds:['ar0']},
    {...plan,armIds:['a','b','c','d','e']}, {...plan,comparisonId:''},
    {...plan,selectedCount:33}, {...plan,selectedCount:-1}, {...plan,selectedCount:0.5},
    {...plan,topK:0}, {...plan,topK:33}, {...plan,relevantOrdinals:[0,0]},
    {...plan,relevantOrdinals:[2]}, {...plan,relevantOrdinals:new Array<number>(1)},
    {...plan,expectation:{kind:'REFUSE',codes:[]}},
    {...plan,expectation:{kind:'REFUSE',codes:['STALE_SOURCE','STALE_SOURCE']}},
  ];
  for(const invalid of variants)assert.throws(()=>interpretRecallComparison(invalid,{status:'NOT_RUN'}),/INVALID_RECALL_COMPARISON_PLAN/);
});

test('contradictory states and error prose are not accepted as completed or expected-refusal evidence',()=>{
  for(const observation of [
    {status:'NOT_RUN',arms:[]}, {status:'UNKNOWN',code:'STALE_SOURCE'},
    {status:'REFUSED',code:'STALE_SOURCE',arms:[]}, {status:'REFUSED',code:'Error: STALE_SOURCE'},
    {status:'RETURNED'}, {status:'OTHER'},
  ]) {
    const result=interpretRecallComparison(plan,observation as RecallComparisonObservation);
    assert.equal(result.reason,'INVALID_OBSERVATION');
    assert.equal(result.metrics,null);
  }
});

test('interpretation is detached, immutable and ordered by the frozen arm declaration',()=>{
  const ordinals=[0];
  const observation:RecallComparisonObservation={status:'RETURNED',arms:[{id:'bm25',ordinals:[]},{id:'ar0',ordinals}]};
  const result=interpretRecallComparison(plan,observation);
  ordinals.push(1);
  assert.deepEqual(result.metrics!.map(row=>row.id),['ar0','bm25']);
  assert.equal(result.metrics![0]!.recallAtK,0.5);
  assert.ok(Object.isFrozen(result)&&Object.isFrozen(result.metrics)&&Object.isFrozen(result.metrics![0]));
  assert.equal(Object.isFrozen(plan),false);
  assert.equal(Object.isFrozen(ordinals),false);
});

test('caller hooks are not executed while parsing an observation',()=>{
  let calls=0;
  const getter={get status(){calls++;return 'RETURNED';},arms:[]};
  const proxy=new Proxy({status:'RETURNED',arms:[]},{get(){calls++;return undefined;}});
  for(const observation of [getter,proxy]) {
    assert.equal(interpretRecallComparison(plan,observation as RecallComparisonObservation).reason,'INVALID_OBSERVATION');
  }
  assert.equal(calls,0);
});

test('actual shared-scope cross-namespace recall is comparable without treating namespaces as separate scopes',context=>{
  const fixture=sourceFixture(context);
  assert.notEqual(fixture.roots.get(0)!.id,fixture.roots.get(1)!.id);
  assert.equal(fixture.scope.learningAllowed,false);
  const result=interpretRecallComparison(plan,observe(fixture,'cobalt'));
  assert.equal(result.status,'COMPARABLE');
  for(const metric of result.metrics!) {
    assert.equal(metric.returnedCount,2);
    assert.equal(metric.recallAtK,1);
  }
});

test('actual valid zero hits remain comparable; no missing outcome is substituted',context=>{
  const fixture=sourceFixture(context);
  const result=interpretRecallComparison({...plan,relevantOrdinals:[]},observe(fixture,'absent'));
  assert.equal(result.status,'COMPARABLE');
  for(const metric of result.metrics!) {
    assert.equal(metric.returnedCount,0);
    assert.equal(metric.recallAtK,null);
    assert.equal(metric.unknownNonempty,false);
  }
});

test('actual correction after a zero-hit ranking is interpreted as refusal, never a successful abstention',context=>{
  const fixture=sourceFixture(context);
  const observation=observe(fixture,'absent',()=>{
    fixture.store.reviseEvent(fixture.scope,fixture.roots.get(0)!,syntheticEvidence('corrected'));
  });
  assert.deepEqual(observation,{status:'REFUSED',code:'STALE_SOURCE'});
  const result=interpretRecallComparison({...refusalPlan,relevantOrdinals:[]},observation);
  assert.equal(result.status,'EXPECTED_REFUSAL');
  assert.equal(result.metrics,null);
});

test('actual revoked hit cannot be retained as a metric or relabeled as an empty ranking',context=>{
  const fixture=sourceFixture(context);
  const observation=observe(fixture,'cobalt',()=>fixture.store.revoke(fixture.scope,fixture.roots.get(0)!));
  assert.deepEqual(observation,{status:'REFUSED',code:'STALE_SOURCE'});
  const result=interpretRecallComparison(refusalPlan,observation);
  assert.equal(result.status,'EXPECTED_REFUSAL');
  assert.equal(result.metrics,null);
  assert.equal(interpretRecallComparison(plan,observation).status,'REJECTED');
});
