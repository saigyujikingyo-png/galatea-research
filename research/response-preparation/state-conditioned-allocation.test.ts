import test from 'node:test';
import { runBranchTreeStudy } from './state-conditioned-study.ts';
import assert from 'node:assert/strict';
import { allocateBranchTree, buildHypothesisTree } from './state-conditioned-allocation.ts';
import type { BranchTreeCandidate, BranchTreeState, BranchTreeMode } from './state-conditioned-allocation.ts';
import { createPreparationTurn, createSelfProjection, IntentForecast } from './response-preparation.ts';

const candidates: readonly BranchTreeCandidate[] = [
  { intent:'explain-a', segments:['Explain ', 'the object ', 'in detail.'], probability:.25, estimatedPreparationMs:1, estimatedSavedMs:100 },
  { intent:'explain-b', segments:['Explain ', 'the sound ', 'in detail.'], probability:.25, estimatedPreparationMs:1, estimatedSavedMs:100 },
  { intent:'share-a', segments:['I noticed ', 'the object ', 'today.'], probability:.25, estimatedPreparationMs:1, estimatedSavedMs:100 },
  { intent:'share-b', segments:['I noticed ', 'the sound ', 'today.'], probability:.25, estimatedPreparationMs:1, estimatedSavedMs:100 },
];
const budget={maxBranches:2,maxDraftTokens:64,totalDraftTokens:64,preparationMs:8,computePrice:0};
const state=(patch:Partial<BranchTreeState>={}):BranchTreeState=>({
  sleepPressure:null,activityFatigue:null,sleeping:null,asOfMs:null,...patch});
const plan=(mode:BranchTreeMode='uncertainty', s?:BranchTreeState, rows=candidates)=>
  allocateBranchTree({candidates:rows,budget,mode,...(s===undefined?{}:{state:s})});

test('shared prediction prefixes preserve forecast mass and individual alternatives',()=>{
  const tree=buildHypothesisTree(candidates);
  assert.equal(tree.probability,1);assert.equal(tree.children.length,2);
  assert.deepEqual(tree.children.map(n=>n.probability),[.5,.5]);
  assert.equal(tree.children[0]!.children.length,2);
  assert.equal(tree.children[0]!.children[0]!.children[0]!.intents.length,1);
  assert(Object.isFrozen(tree.children[0]!.prefix));
});
test('uncertainty changes breadth while hypothesis horizon and draft depth remain separate',()=>{
  const wide=plan();
  const sharp=plan('uncertainty',undefined,candidates.map((c,i)=>({...c,probability:i===0?.97:.01})));
  assert.equal(wide.allocations.length,2);assert.equal(sharp.allocations.length,1);
  assert.equal(wide.draftTokens,64);assert.equal(sharp.draftTokens,64);
  assert(sharp.allocations[0]!.hypothesisDepth>wide.allocations[0]!.hypothesisDepth);
  assert.equal(sharp.allocations[0]!.maxDraftTokens,64);
});
test('real fatigue/pressure modulate allocation without changing probabilities or adding compute',()=>{
  const ordinary=plan('state',state({sleepPressure:0,activityFatigue:0,asOfMs:100}));
  const tired=plan('state',state({sleepPressure:1,activityFatigue:1,asOfMs:100}));
  assert.equal(ordinary.allocations.length,2);assert.equal(tired.allocations.length,1);
  assert.equal(ordinary.draftTokens,tired.draftTokens);
  assert.deepEqual(ordinary.tree,tired.tree);
  assert.deepEqual(tired.stateFields,['sleepPressure','activityFatigue']);
});
test('all unknown state is exactly the uncertainty allocator for actual work and predictions',()=>{
  const u=plan(),s=plan('state',state());
  assert.deepEqual(u.allocations,s.allocations);assert.deepEqual(u.tree,s.tree);
  assert.equal(u.exploration,s.exploration);assert.equal(u.draftTokens,s.draftTokens);
  assert.deepEqual(s.stateFields,[]);
});
test('sleeping suppresses preparation and does not spend a notional budget',()=>{
  const p=plan('state',state({sleeping:true}));
  assert.deepEqual(p.allocations,[]);assert.equal(p.estimatedPreparationMs,0);assert.equal(p.draftTokens,0);
});
test('offline tree handles 32 leaves and 8-wide allocation under finite total budget',()=>{
  const rows=Array.from({length:32},(_,i)=>({intent:'i'+i,segments:['group'+(i%4),'leaf'+i],
    probability:1/32,estimatedPreparationMs:1,estimatedSavedMs:100}));
  const p=allocateBranchTree({candidates:rows,mode:'uncertainty',
    budget:{...budget,maxBranches:8,totalDraftTokens:64}});
  assert.equal(p.allocations.length,8);assert.equal(p.tree.children.length,4);
  assert.equal(p.draftTokens,64);assert.equal(p.estimatedPreparationMs,8);
  assert(p.allocations.every(a=>a.maxDraftTokens>0&&a.maxDraftTokens<=64));
});
test('physical preparation budget is charged in full even for shorter drafts',()=>{
  const p=allocateBranchTree({candidates,mode:'uncertainty',budget:{...budget,preparationMs:1}});
  assert.equal(p.allocations.length,1);assert.equal(p.estimatedPreparationMs,1);
  const none=allocateBranchTree({candidates,mode:'uncertainty',budget:{...budget,preparationMs:.9}});
  assert.equal(none.allocations.length,0);
});
test('unprofitable or zero-mass candidates cannot manufacture work',()=>{
  const noValue=allocateBranchTree({candidates,mode:'state',state:state({arousal:1}),
    budget:{...budget,computePrice:1000}});
  assert.equal(noValue.draftTokens,0);
  assert.equal(plan('fixed',undefined,candidates.map(c=>({...c,probability:0}))).allocations.length,0);
});
test('adaptive tie order is independent of candidate input order',()=>{
  assert.deepEqual(plan().allocations,plan('uncertainty',undefined,[...candidates].reverse()).allocations);
});
test('invalid mass, duplicate leaves and invalid state do not create a partial plan',()=>{
  assert.throws(()=>plan('state',state({activityFatigue:NaN})));
  assert.throws(()=>plan('state',state({sleepPressure:1.1})));
  assert.throws(()=>plan('uncertainty',undefined,[candidates[0]!,candidates[0]!]));
  assert.throws(()=>plan('uncertainty',undefined,candidates.map(c=>({...c,probability:.5}))));
});

function turnFixture(){
  const projection=createSelfProjection();projection.setExternal('topic','v0',{topic:'original'});
  const forecast=new IntentForecast(['a','b']);
  forecast.learn('a',['alpha']);forecast.learn('b',['beta']);
  const prepared:string[]=[];let clock=0;
  const turn=createPreparationTurn({requestId:'synthetic-tree',targetKey:'synthetic-target',forecast,
    readState:projection.read,budgetMs:10,computePrice:0,ttlMs:1000,now:()=>clock,
    prepareDraft:async request=>{prepared.push(request.intent);return {targetKey:'synthetic-target',tokens:[request.intent==='a'?1:2],workUnits:1};}});
  const branches=[{intent:'a',anticipatedInput:'alpha',dependencies:['topic'],estimatedPreparationMs:1,estimatedSavedMs:100},
    {intent:'b',anticipatedInput:'beta',dependencies:['topic'],estimatedPreparationMs:1,estimatedSavedMs:100}];
  return {turn,projection,prepared,branches,setClock:(value:number)=>{clock=value;}};
}
test('wrong predicted leaf uses the unchanged final target once, not the prepared answer',async()=>{
  const f=turnFixture();
  await f.turn.prepare({text:'alpha',features:['alpha'],observedAtMs:0},[f.branches[0]!]);
  let calls=0;
  const out=await f.turn.finalize({text:'beta corrected',features:['beta'],dependencies:['topic']},
    async(request,proposal)=>{calls++;assert.equal(request.input,'beta corrected');assert.equal(proposal,null);
      return {output:'target independently answers beta',acceptedDraftTokens:0};});
  assert.deepEqual(out,{status:'validated',output:'target independently answers beta'});assert.equal(calls,1);
});
test('declared dependency changes invalidate the old branch while unrelated changes preserve it',async()=>{
  for(const related of [true,false]){
    const f=turnFixture();await f.turn.prepare({text:'alpha',features:['alpha'],observedAtMs:0},f.branches);
    f.projection.setExternal(related?'topic':'unrelated','v1',{topic:'changed'});
    let seen=false;
    await f.turn.finalize({text:'alpha',features:['alpha'],dependencies:['topic']},
      async(_request,proposal)=>{seen=true;assert.equal(proposal===null,related);return {output:'fresh target',acceptedDraftTokens:0};});
    assert(seen);
  }
});
test('a change during verification suppresses stale commit; finite coverage is not a statistical guarantee',async()=>{
  let staleCommits=0;
  for(let i=0;i<24;i++){
    const f=turnFixture();await f.turn.prepare({text:'alpha',features:['alpha'],observedAtMs:0},f.branches);
    const result=await f.turn.finalize({text:'alpha',features:['alpha'],dependencies:['topic']},
      async()=>{f.projection.setExternal('topic','v'+(i+1),{topic:'changed'});return {output:'old',acceptedDraftTokens:0};});
    if(result.status==='validated')staleCommits++;
    assert.deepEqual(result,{status:'unavailable',reason:'state-changed'});
  }
  assert.equal(staleCommits,0);
});
test('original expiry cannot be extended by a new state allocation',async()=>{
  const f=turnFixture();await f.turn.prepare({text:'alpha',features:['alpha'],observedAtMs:0},f.branches);
  f.setClock(1000);plan('state',state({activityFatigue:0,asOfMs:1000}));
  assert.equal(f.turn.take({text:'alpha',features:['alpha'],dependencies:['topic']}),null);
});

test('four-arm mechanism study uses equal allocated tokens and reports all outcomes without claiming GPU equality',()=>{
  const report=runBranchTreeStudy();
  assert.equal(report.rows.length,192);assert.equal(report.equalAllocatedDraftTokens,true);
  assert.equal(report.equalActualGpuCompute,'NOT_MEASURED');assert.equal(report.realQuality,'NOT_MEASURED');
  assert.equal(new Set(report.summary.map(s=>s.allocatedDraftTokens)).size,1);
  assert(report.summary.every(s=>s.episodes===48));
  assert(report.rows.filter(r=>r.arm==='shuffled-state').every(r=>r.donor!==null));
  assert.deepEqual(runBranchTreeStudy(),report);
});
