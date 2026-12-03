import assert from 'node:assert/strict';
import test from 'node:test';
import { planReturn } from './reinspection.ts';
import type { CheckFeature, ReturnQuery } from './reinspection.ts';
import { PendingEpisodes } from './resume.ts';
import { replayCase } from './reinspection-replay.ts';
import type { ClaimPointer } from './resume.ts';

const a:ClaimPointer={ref:{id:'A',revision:1},itemId:0,sourceKey:'a'};
const b:ClaimPointer={ref:{id:'B',revision:1},itemId:1,sourceKey:'b'};
const neutral=[0,0,1], towardA=[1,0,0], towardB=[0,1,0];
function feature(id:string, yesA:number, yesB:number, noMatchPositive=.12): CheckFeature {
  return {id,positive:[{pointer:a,probability:yesA},{pointer:b,probability:yesB}],noMatchPositive};
}
function setup(): {memory:PendingEpisodes; query:ReturnQuery} {
  const memory=new PendingEpisodes();
  memory.mark({key:'a',order:1,at:1,cues:[1,1,0],pointer:a},towardA);
  memory.mark({key:'b',order:1,at:10,cues:[1,0,1],pointer:b},towardB);
  const query={id:'return-1',at:2700000,cues:[1,0,0],situation:neutral,offered:[a,b],
    features:[feature('ambient',.5,.5,.5),feature('surface',.98,.02)]};
  return {memory,query};
}
function check(memory:PendingEpisodes, query:ReturnQuery, mode:'information'|'fixed'='information') {
  const q=planReturn(memory,query,mode);
  assert.equal(q.kind,'inspect');
  return q;
}

test('both arms have the same one-check budget; only the informative question separates the two activities',()=>{
  const {memory,query}=setup(), now=query.at+200;
  const passive=planReturn(memory,query,'passive');
  assert.deepEqual(passive,{kind:'ready',pointer:null});
  const fixed=check(memory,query,'fixed'), selected=check(memory,query);
  assert.equal(fixed.feature,'ambient'); assert.equal(selected.feature,'surface');
  const feedback=(id:string)=>({request:query.id,feature:id,positive:true,measuredAt:now-60,receivedAt:now});
  assert.deepEqual(fixed.finish(now,query.offered,feedback('ambient')),{pointer:null,usedReading:true});
  assert.deepEqual(selected.finish(now,query.offered,feedback('surface')),{pointer:a,usedReading:true});
  assert.deepEqual(selected.finish(now,query.offered,feedback('surface')),{pointer:null,usedReading:false});
});

test('lost, delayed, previously seen and unrelated measurements supply no new information',()=>{
  const {memory,query}=setup(), t=query.at;
  const base={request:query.id,feature:'surface',measuredAt:t+5,receivedAt:t+10,positive:true};
  for(const [now,answer] of [[t+800,null],[t+1200,base],[t+20,{...base,measuredAt:t-1}],
    [t+15,{...base,receivedAt:t+16}],[t+15,{...base,feature:'ambient'}],
    [t+15,{...base,request:'another-occasion'}]] as const) {
    assert.deepEqual(check(memory,query).finish(now,query.offered,answer),{pointer:null,usedReading:false});
  }
});

test('a reliable direct cue remains available when the environment points elsewhere and the check times out',()=>{
  const {memory,query}=setup();
  const conflicting={...query,cues:[1,.33,0],situation:towardB};
  assert.deepEqual(planReturn(memory,conflicting,'passive'),{kind:'ready',pointer:a});
  const plan=check(memory,conflicting);
  assert.deepEqual(plan.finish(plan.deadline,query.offered,null),{pointer:a,usedReading:false});
});

test('a correction or an activity closing during the look cannot transfer evidence to a different source',()=>{
  for(const correction of [false,true]){
    const {memory,query}=setup(), plan=check(memory,query), now=query.at+100;
    const next={...a,ref:{...a.ref,revision:2}};
    if(correction) assert(memory.mark({key:'a',order:2,at:now-20,cues:[1,1,0],pointer:next,replaces:a},towardA));
    else assert(memory.close('a',2,a));
    const reading={request:query.id,feature:plan.feature,measuredAt:now-10,receivedAt:now,positive:true};
    assert.deepEqual(plan.finish(now,[b,next],reading),{pointer:null,usedReading:false});
  }
});

test('recall honors both the page originally available and what is actually available when an answer arrives',()=>{
  const {memory,query}=setup(), offered=[b];
  const plan=check(memory,{...query,offered}), now=query.at+200;
  offered.push(a);
  const yes={request:query.id,feature:plan.feature,measuredAt:now-20,receivedAt:now,positive:true};
  assert.deepEqual(plan.finish(now,offered,yes),{pointer:null,usedReading:true});
  assert.deepEqual(check(memory,query).finish(now,[b],yes),{pointer:null,usedReading:true});
});

test('both check policies spend nothing on an empty or aliased source page while a real unoffered rival is retained',()=>{
  const {memory,query}=setup(), alias={...a,sourceKey:'other-journal-record'};
  for(const arm of ['fixed','information'] as const) {
    assert.deepEqual(planReturn(memory,{...query,offered:[]},arm),{kind:'ready',pointer:null});
    assert.deepEqual(planReturn(memory,{...query,offered:[alias]},arm),{kind:'ready',pointer:null});
    const inquiry=planReturn(memory,{...query,offered:[b]},arm);
    assert.equal(inquiry.kind,'inspect');
  }
});

test('truly indistinguishable detectors trigger no futile check; a measurement favouring absence can abstain',()=>{
  const {memory,query}=setup();
  assert.deepEqual(planReturn(memory,{...query,features:[feature('same',.5,.5,.5)]}),{kind:'ready',pointer:null});
  const q=check(memory,{...query,features:[feature('empty',.002,.002,.99)]}), now=query.at+350;
  assert.deepEqual(q.finish(now,query.offered,{request:query.id,feature:'empty',measuredAt:now-10,receivedAt:now,positive:true}),
    {pointer:null,usedReading:true});
});

test('repeating an anchor for the same day claim cannot dilute a different source posterior',()=>{
  const {memory,query}=setup();
  for(let i=0;i<5;i++) memory.mark({key:'another-task-'+i,order:1,at:20+i,cues:[1,1,0],pointer:a},towardA);
  const plan=check(memory,query), now=query.at+150;
  const answer={request:query.id,feature:plan.feature,measuredAt:now-20,receivedAt:now,positive:false};
  assert.deepEqual(plan.finish(now,query.offered,answer),{pointer:b,usedReading:true});
});

test('a stalled caller cannot revive an unanswered continuation after the check opportunity elapsed',()=>{
  const {memory,query}=setup();
  const plan=check(memory,{...query,cues:[1,.33,0],situation:towardB});
  assert.deepEqual(plan.finish(plan.deadline+60000,query.offered,null),{pointer:null,usedReading:false});
});

test('the replay honors a revision already received before query, and future corrections cannot grant a substitute',()=>{
  const {query}=setup(), t=500;
  const initial={key:'task',order:1,at:1,cues:[1,0],pointer:a};
  const revision={key:'task',order:2,at:30,prior:a,replacement:{...initial,pointer:b,replaces:a,order:2,at:30}};
  const view={id:'stream',topics:2,at:t,cues:[1,0],offered:[a],features:query.features,marks:[initial],
    samples:[{sequence:1,measuredAt:90,receivedAt:100,support:[1,0,0]}]};
  const before=replayCase(view,{id:view.id,responses:[],revisions:[revision]});
  assert.deepEqual(before.arms.information.pointer,b);
  const later={...revision,at:t+30,replacement:{...revision.replacement,at:t+30}};
  assert.equal(replayCase(view,{id:view.id,responses:[],revisions:[later]}).arms.cue.pointer,null);
});

test('replaying old sensor reports cannot shorten the simulated check or create negative waiting time',()=>{
  const {query}=setup(), t=query.at;
  const marks=[{key:'a',order:1,at:1,cues:[1,1,0],pointer:a},{key:'b',order:1,at:10,cues:[1,0,1],pointer:b}];
  const view={id:query.id,topics:2,marks,samples:[],at:t,cues:[1,0,0],offered:[a,b],features:[...query.features]};
  const old={feature:'surface',positive:true,measuredAt:t-10,receivedAt:t-9};
  const row=replayCase(view,{id:view.id,responses:[old],revisions:[]}).arms.information;
  assert.equal(row.usedReading,false); assert.equal(row.waitMs,1200);
  const valid={...old,measuredAt:t+10,receivedAt:t+200};
  const next=replayCase(view,{id:view.id,responses:[old,valid],revisions:[]}).arms.information;
  assert.deepEqual(next.pointer,a); assert.equal(next.waitMs,200);
});

test('causal correction matching compares full source identities and cue-only retrieval has no context-dimension dependency',()=>{
  const {memory}=setup();
  assert.deepEqual(memory.select([1,1,0],[],100,'cue'),a);
  assert.equal(memory.mark({key:'a',order:2,at:20,cues:[1,1,0],pointer:b,replaces:{...a,itemId:1}},towardB),false);
  const rows=memory.candidateEvidence([1,1,0],towardA,100);
  assert.deepEqual(rows[0]!.pointer,a);
});
