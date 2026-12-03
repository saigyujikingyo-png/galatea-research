import test from 'node:test';
import assert from 'node:assert/strict';
import { buildIndex,rank } from './rank.ts';
import { pack } from './output.ts';
import { createFixture,createEngines,compareArm } from './fixture.ts';
import { evaluate,summarize } from './evaluate.ts';
import { byteSize,METHODS } from './types.ts';
import type { Config,Panel,Visible,ArmResult,Gold } from './types.ts';

// Independent tiny invented fixtures. No formal cohort/gold/config import.
const config:Config={version:3,executionRoot:'UNUSED_IN_MEMORY_TEST',poolSize:32,visibleBytes:1024,visibleItems:8,ngrams:[2,3],
  maxStatementCodeUnits:4096,maxNormalizedCodePoints:8192,maxQueryCodeUnits:256,maxIndexBytes:262144,
  oldSpaceMiB:128,maxRssBytes:268435456,deadlineMs:60000,minAdditionalFullSupport:3,
  expectedPanels:4,expectedSupported:36,expectedUnsupported:12};
const small:Panel={id:'mechanism-only',title:'Synthetic mechanism fixture',
  episodes:[{key:'one',statements:['tamarind spool rests here','an unrelated brass button']},
    {key:'two',statements:['tamarind crate is elsewhere']}],
  corrected:{episode:0,oldStatement:'retired ochre token'},withdrawn:{statement:'withdrawn cerulean badge'},queries:[]};

test('TF-IDF has independently calculated cosine, correct ties, normalization and OOV norm',()=>{
  const index=buildIndex(['ab','ac'],config),idf=Math.log(3/2)+1;
  assert.ok(Math.abs(index.vocabulary.find(([term])=>term==='2:ab')![1]-idf)<1e-12);
  assert.deepEqual(rank(index,'ab',config),[{ordinal:0,score:1}]);
  assert.deepEqual(rank(index,'abzz',config),[{ordinal:0,score:1}]); // OOV grams do not dilute norm.
  assert.deepEqual(rank(buildIndex(['ab','ab'],config),'ＡＢ',config),[{ordinal:0,score:1},{ordinal:1,score:1}]);
  const both=rank(index,'ab ac',config);
  assert.equal(both.length,2);assert.ok(Math.abs(both[0]!.score!-1/Math.sqrt(2))<1e-12);
  assert.equal(both[0]!.ordinal,0);assert.equal(both[1]!.ordinal,1);
  assert.deepEqual(rank(index,'a',config),[]);assert.deepEqual(rank(index,'zz',config),[]);
  assert.ok(buildIndex(['🪴a🪴'],config).vocabulary.some(([term])=>term==='2:🪴a'));
});

test('input and index bounds fail, rather than truncate',()=>{
  assert.throws(()=>buildIndex(Array(33).fill('ab'),config),/INDEX_POOL_LIMIT/);
  assert.throws(()=>buildIndex(['a'.repeat(4097)],config),/INDEX_INPUT/);
  assert.throws(()=>buildIndex(['ab'],{...config,maxIndexBytes:1}),/INDEX_BYTE_LIMIT/);
  assert.throws(()=>buildIndex(['abcd'],{...config,maxNormalizedCodePoints:3}),/INDEX_INPUT_LIMIT/);
  const index=buildIndex(['ab'],config);
  assert.throws(()=>rank(index,' ',config),/QUERY_INPUT/);
  assert.throws(()=>rank(index,'x'.repeat(257),config),/QUERY_INPUT/);
  assert.throws(()=>rank(index,'x\0',config),/QUERY_INPUT/);
});

const visible=(statement:string,id='x'):Visible=>({ref:{id,revision:1},statement,rootEventRefs:[{id:'r',revision:1}]});
test('common packing counts exact UTF-8 array framing and stops at first overflow',()=>{
  const items=[visible('雪'),visible('b','y')],first=byteSize([items[0]]);
  assert.equal(pack(items,[{ordinal:0}],{...config,visibleBytes:first}).visibleBytes,first);
  assert.equal(pack(items,[{ordinal:0}],{...config,visibleBytes:first-1}).state,'BUDGET_BLOCKED');
  assert.deepEqual(pack([visible('long'.repeat(100)),visible('z')],[{ordinal:0},{ordinal:1}],
    {...config,visibleBytes:first}).delivered,[]);
  assert.equal(pack(items,[],config).state,'RETURNED_EMPTY');
  assert.throws(()=>pack(items,[{ordinal:0},{ordinal:0}],config),/RANK_INVALID/);
  assert.throws(()=>pack(items,[{ordinal:2}],config),/RANK_INVALID/);
});

test('real Store APIs create common current pool, correct old sources and maintain deterministic ordering',t=>{
  const f=createFixture(small);t.after(f.close);const e=createEngines(f,config);
  for(const method of METHODS){
    const result=compareArm(f,e,method,'tamarind',config);
    assert.equal(result.state,'RETURNED_NONEMPTY');
    assert.ok(result.delivered.includes(0)&&result.delivered.includes(2));
    assert.ok(result.visible.every(item=>!f.retired.some(ref=>ref.id===item.ref.id)));
  }
  assert.deepEqual(compareArm(f,e,'fts','tamarind',config).ranked.map(r=>r.ordinal),[0,2]);
  assert.deepEqual(compareArm(f,e,'ar0','tamarind',config).ranked.map(r=>r.ordinal),[0,2,1]);
  assert.deepEqual(f.store.search(f.scope,'retired ochre token',100),[]);
  assert.deepEqual(f.store.search(f.scope,'withdrawn cerulean badge',100),[]);
  assert.throws(()=>f.store.retrievalSnapshot(f.scope,[f.retired[0]!]));
});

for(const method of METHODS)for(const query of ['tamarind','qxjv'])test(method+' refuses revoked complete pool after '+query+' ranking',t=>{
  const f=createFixture(small);t.after(f.close);const e=createEngines(f,config);
  const result=compareArm(f,e,method,query,config,()=>f.store.revoke(f.scope,f.roots[0]!));
  assert.equal(result.state,'AUTHORITY_REFUSED');
  assert.deepEqual(result.visible,[]);assert.deepEqual(result.delivered,[]);
});

for(const operation of ['correct','consent','new-memory','clock'] as const)test('final gate rejects '+operation,t=>{
  const f=createFixture(small);t.after(f.close);const e=createEngines(f,config);
  const result=compareArm(f,e,'tfidf','tamarind',config,()=>{
    if(operation==='correct')f.store.reviseEvent(f.scope,f.roots[0]!,{speakerId:'invented-subject',
      speakerRole:'subject',mode:'self_report',selectedText:'newly corrected miniature',occurredAt:null});
    else if(operation==='consent')f.store.setLearningConsent(f.scope,true);
    else if(operation==='clock')f.setWall(f.wall()-1);
    else {
      const job=f.store.beginJob(f.scope,[f.roots[0]!]),lease=f.store.claimLease(f.scope,job.id);
      f.store.propose(f.scope,job.id,lease.token,{kind:'claim',statement:'new tamarind fact',
        basis:'self_report',validFrom:null,validTo:null});f.store.publish(f.scope,job.id,lease.token);
    }
  });
  assert.equal(result.state,'AUTHORITY_REFUSED');assert.deepEqual(result.visible,[]);
});

test('explicit foreign selection and duplicates cannot become current pool',t=>{
  const f=createFixture(small),other=createFixture({...small,id:'other-scope'});t.after(f.close);t.after(other.close);
  f.refs[0]=other.refs[0]!;
  const e={...createEngines(other,config)};
  assert.equal(compareArm(f,e,'tfidf','tamarind',config).state,'AUTHORITY_REFUSED');
});

test('full support alternatives, related recall, precision and root dedup are separate',()=>{
  const g:Gold={id:'micro',panel:'micro',category:'tiny',relevant:[0,1,2,3],sufficientSets:[[0,1],[2]],rationale:'test'};
  const arm=(delivered:number[],state:ArmResult['state']='RETURNED_NONEMPTY'):ArmResult=>({
    method:'tfidf',state,ranked:delivered.map(ordinal=>({ordinal})),delivered,visible:[],visibleBytes:2,candidateBytes:2,budgetStopped:false,
    milliseconds:{preGate:0,rankingApi:0,nativeResolve:0,postGate:0,pack:0,total:0}});
  assert.equal(evaluate(arm([0]),g,['r','r','s']).fullSupport,false);
  assert.equal(evaluate(arm([2]),g,['r','r','s']).fullSupport,true);
  assert.deepEqual(evaluate(arm([0,1]),g,['r','r','s']).distinctSupportingRoots,['r']);
  assert.equal(evaluate(arm([0,3]),g,['r','r','s','t']).supportPrecision.value,0.5);
  assert.equal(evaluate(arm([0,3]),g,['r','r','s','t']).recall.numerator,2);
  const unknown={...g,relevant:[],sufficientSets:[]};
  assert.equal(evaluate(arm([],'RETURNED_EMPTY'),unknown,[]).correctEmpty,true);
  assert.equal(evaluate(arm([],'BUDGET_BLOCKED'),unknown,[]).correctEmpty,null);
  assert.equal(evaluate(arm([],'AUTHORITY_REFUSED'),unknown,[]).correctEmpty,null);
  assert.equal(evaluate(arm([],'RETURNED_EMPTY'),unknown,[]).supportPrecision.value,null);
  const x=evaluate(arm([0]),g,['r']);
  assert.equal(summarize([{id:'tiny',panel:'tiny',category:'tiny',arms:{fts:x,ar0:x,tfidf:x}}],config).decision,'INCOMPLETE');
  const incomplete=summarize([{id:'tiny',panel:'tiny',category:'tiny',arms:{fts:x,ar0:{...x,pairedEligible:false},tfidf:x}}],
    {...config,expectedSupported:1,expectedUnsupported:0});
  assert.equal(incomplete.paired.fts!.fullSupport.denominator,0);
  assert.equal(incomplete.paired.fts!.unpaired,1);
});

test('first arm hits, second refuses, third not run: quality is null and whole question unpaired',()=>{
  const gold:Gold={id:'partial',panel:'tiny',category:'positive',relevant:[0],sufficientSets:[[0]],rationale:'micro only'};
  const arm=(method:ArmResult['method'],state:ArmResult['state']):ArmResult=>({
    method,state,ranked:state==='RETURNED_NONEMPTY'?[{ordinal:0}]:[],
    delivered:state==='RETURNED_NONEMPTY'?[0]:[],visible:[],visibleBytes:2,candidateBytes:2,budgetStopped:false,
    milliseconds:{preGate:0,rankingApi:0,nativeResolve:0,postGate:0,pack:0,total:0}});
  const fts=evaluate(arm('fts','RETURNED_NONEMPTY'),gold,['r']);
  const ar0=evaluate(arm('ar0','AUTHORITY_REFUSED'),gold,['r']);
  const tfidf=evaluate(arm('tfidf','NOT_RUN'),gold,['r']);
  assert.equal(fts.fullSupport,true);
  for(const result of [ar0,tfidf]){
    assert.equal(result.hitAny,null);assert.equal(result.fullSupport,null);
    assert.deepEqual(result.recall,{numerator:null,denominator:null,value:null});
    assert.deepEqual(result.supportPrecision,{numerator:null,denominator:null,value:null});
    assert.equal(result.distinctSupportingRoots,null);
  }
  const report=summarize([{id:'partial',panel:'tiny',category:'positive',arms:{fts,ar0,tfidf}}],
    {...config,expectedSupported:1,expectedUnsupported:0});
  assert.equal(report.complete,false);assert.equal(report.decision,'INCOMPLETE');
  assert.equal(report.fullSupportGain,null);assert.equal(report.noExtraUnknown,null);
  assert.equal(report.aggregate.fts.planned.supported,1);
  assert.equal(report.aggregate.fts.observed.supported,1);assert.equal(report.aggregate.fts.observed.fullSupport,1);
  assert.equal(report.aggregate.ar0.observed.supported,0);assert.equal(report.aggregate.ar0.observed.fullSupportRate,null);
  assert.equal(report.aggregate.tfidf.observed.supported,0);assert.equal(report.aggregate.tfidf.observed.fullSupportRate,null);
  for(const method of METHODS){assert.equal(report.aggregate[method].paired.queries,0);assert.equal(report.aggregate[method].unpaired.queries,1);}
  assert.equal(report.paired.fts!.fullSupport.denominator,0);
  assert.equal(report.paired.ar0!.fullSupport.denominator,0);
});