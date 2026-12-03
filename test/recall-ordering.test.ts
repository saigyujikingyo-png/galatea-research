import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync, spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { compareRecallQuery, createOrderingFixture, measureRecallSelection, summarizeRecallMetrics } from '../research/recall-ordering/compare.ts';
import type { OrderingFixture } from '../research/recall-ordering/compare.ts';
import { RECALL_COHORT, RECALL_PROTOCOL } from '../research/recall-ordering/fixtures.ts';
import type { RecallDocument, RecallFamily, RecallQuery } from '../research/recall-ordering/fixtures.ts';
import { publishSynthetic, syntheticEvidence } from '../research/retrieval-baseline/fixture.ts';

function fixture(context:TestContext,documents:readonly RecallDocument[]) {
  const created=createOrderingFixture(documents);context.after(()=>created.close());return created;
}
const documents=(count:number):RecallDocument[]=>Array.from({length:count},(_,ordinal)=>({root:ordinal,
  recordedAt:100_100+ordinal*100,statement:`SYNTHETIC pumice note ${ordinal}`}));
const request={text:'pumice',currentSourceOrdinals:[]};
const allSelections=(result:ReturnType<typeof compareRecallQuery>)=>RECALL_PROTOCOL.arms.map(arm=>result.arms[arm]);
function appendDerived(created:OrderingFixture,parents:readonly number[],statement:string) {
  created.setWall(created.now()+1);
  const ref=publishSynthetic(created.store,created.scope,parents.map(ordinal=>created.refs[ordinal]!),statement);
  created.refs.push(ref);return created.refs.length-1;
}

test('one actual budget-six pool and top-three are shared; newest beyond budget cannot enter',context=>{
  const created=fixture(context,documents(8));
  let searches=0;
  const originalSearch=created.store.search.bind(created.store);
  created.store.search=(...args)=>{searches++;return originalSearch(...args);};
  const result=compareRecallQuery(created,request);
  assert.equal(searches,1);assert.deepEqual(result.candidateOrdinals,[0,1,2,3,4,5]);
  assert.deepEqual(result.arms.original.ordinals,[0,1,2]);
  assert.deepEqual(result.arms.recent.ordinals,[5,4,3]);
  assert.deepEqual(result.arms.recentExcludingCurrent,result.arms.recent);
  for(const selection of allSelections(result))assert.ok(selection.ordinals.length<=3&&!selection.ordinals.includes(7));
});

test('equal publication times preserve actual native candidate order rather than reversing UUID ties',context=>{
  const created=fixture(context,documents(5).map(document=>({...document,recordedAt:100_100})));
  const result=compareRecallQuery(created,request);
  assert.deepEqual(result.arms.recent.ordinals,result.candidateOrdinals.slice(0,3));
});

test('same event source is excluded, while identical text from an independent event is retained',context=>{
  const created=fixture(context,[
    {root:0,recordedAt:100_100,statement:'SYNTHETIC pumice identical'},
    {root:1,recordedAt:100_200,statement:'SYNTHETIC pumice identical'},
    {root:0,recordedAt:100_300,statement:'SYNTHETIC current source without the search needle'},
  ]);
  const result=compareRecallQuery(created,{...request,currentSourceOrdinals:[2]});
  assert.deepEqual(result.excludedOrdinals,[0]);
  assert.deepEqual(result.arms.recentExcludingCurrent.ordinals,[1]);
});

test('current-source exclusion follows transitive multi-parent event ancestry, not immediate memory ids',context=>{
  const created=fixture(context,documents(3));
  const derived=appendDerived(created,[0,1],'SYNTHETIC derived current context');
  const current=appendDerived(created,[derived],'SYNTHETIC deeper current context');
  const result=compareRecallQuery(created,{...request,currentSourceOrdinals:[current]});
  assert.deepEqual(result.excludedOrdinals,[1,0]);
  assert.deepEqual(result.arms.recentExcludingCurrent.ordinals,[2]);
});

test('duplicate-source metric counts each unordered document pair once even with two shared roots',context=>{
  const created=fixture(context,documents(2));
  appendDerived(created,[0,1],'SYNTHETIC pumice derived one');
  appendDerived(created,[0,1],'SYNTHETIC pumice derived two');
  const selection=compareRecallQuery(created,request).arms.recent;
  assert.deepEqual(selection.ordinals,[3,2,1]);
  assert.equal(selection.duplicateSourcePairs,3);assert.equal(selection.sourcePairs,3);
});

test('exclusion may return nothing and does not refill with the seventh candidate',context=>{
  const created=fixture(context,documents(7).map((document,ordinal)=>({...document,root:ordinal<6?0:1})));
  const result=compareRecallQuery(created,{...request,currentSourceOrdinals:[0]});
  assert.equal(result.candidateOrdinals.length,6);assert.deepEqual(result.arms.recentExcludingCurrent.ordinals,[]);
  assert.equal(result.arms.recentExcludingCurrent.sourcePairs,0);
});

for(const action of ['revoke','revise','expire'] as const)test(`cached candidate is freshly rejected after ${action}, without refilling`,context=>{
  const created=fixture(context,documents(7).map((document,ordinal)=>ordinal===0?{...document,validTo:200_010}:document));
  const result=compareRecallQuery(created,request,()=>{
    if(action==='revoke')created.store.revoke(created.scope,created.roots.get(0)!);
    if(action==='revise')created.store.reviseEvent(created.scope,created.roots.get(0)!,syntheticEvidence('replacement'));
    if(action==='expire')created.setWall(200_010);
  });
  assert.deepEqual(result.candidateOrdinals,[0,1,2,3,4,5]);assert.deepEqual(result.rejectedOrdinals,[0]);
  for(const selection of allSelections(result))assert.ok(!selection.ordinals.includes(0)&&!selection.ordinals.includes(6));
  assert.equal(created.store.read(created.scope,created.refs[0]!),null);
  assert.throws(()=>created.store.publishedEventSources(created.scope,[created.refs[0]!]),/SOURCE_NOT_PUBLISHED/);
});

test('expiry of a memory ancestor invalidates its cached derived candidate at the exact boundary',context=>{
  const created=fixture(context,[{root:0,recordedAt:100_100,statement:'SYNTHETIC parent',validTo:200_010}]);
  const derived=appendDerived(created,[0],'SYNTHETIC pumice descendant');
  const result=compareRecallQuery(created,request,()=>created.setWall(200_010));
  assert.deepEqual(result.candidateOrdinals,[derived]);assert.deepEqual(result.rejectedOrdinals,[derived]);
  for(const selection of allSelections(result))assert.deepEqual(selection.ordinals,[]);
});

for(const action of ['revoke','expire'] as const)test(`unavailable current context after ${action} fails closed, not an unfiltered fallback`,context=>{
  const created=fixture(context,[...documents(1),{root:1,recordedAt:100_200,statement:'SYNTHETIC context',validTo:200_010}]);
  assert.throws(()=>compareRecallQuery(created,{...request,currentSourceOrdinals:[1]},()=>{
    if(action==='revoke')created.store.revoke(created.scope,created.roots.get(1)!);
    else created.setWall(200_010);
  }),/RECALL_CURRENT_SOURCE_UNAVAILABLE/);
});

for(const change of ['consent','purge','clock'] as const)test(`zero-candidate comparisons still reject ${change} invalidation`,context=>{
  const created=fixture(context,[]);
  assert.throws(()=>compareRecallQuery(created,request,()=>{
    if(change==='consent')created.store.setLearningConsent(created.scope,true);
    if(change==='purge')created.store.purge(created.scope);
    if(change==='clock')created.setWall(199_999);
  }),/RECALL_SCOPE_CHANGED|RECALL_CLOCK_ROLLBACK/);
});

test('current context ordinal validation and nonmonotonic publication clock fail explicitly',context=>{
  const created=fixture(context,documents(2));
  for(const currentSourceOrdinals of [[-1],[2],[0,0],[Number.NaN]])
    assert.throws(()=>compareRecallQuery(created,{...request,currentSourceOrdinals}),/INVALID_CURRENT_SOURCE_ORDINAL/);
  assert.throws(()=>createOrderingFixture([...documents(2)].reverse()),/INVALID_RECALL_DOCUMENT/);
  assert.throws(()=>createOrderingFixture(documents(1),100_000),/INVALID_RECALL_CLOCK/);
});

test('gold and question labels cannot influence ordering; outputs contain only ordinals and metrics',context=>{
  const created=fixture(context,documents(4));
  const first={...request,question:'first question',relevantOrdinals:[0],exactLiteral:'one'};
  const second={...request,question:'different question',relevantOrdinals:[3],exactLiteral:'other'};
  assert.deepEqual(compareRecallQuery(created,first),compareRecallQuery(created,second));
  const serialized=JSON.stringify(compareRecallQuery(created,request));
  for(const ref of created.refs)assert.ok(!serialized.includes(ref.id));
});

test('metric denominators keep excluded relevance and separate unknowns, exact literals and source pairs',()=>{
  const family:RecallFamily={id:'metric-only',documents:[{root:0,recordedAt:100_100,statement:'SYNTHETIC rare RLT564'}],queries:[]};
  const supported:RecallQuery={id:'supported',text:'rare',question:'rare detail',status:'supported',relevantOrdinals:[0],exactLiteral:'RLT564',currentSourceOrdinals:[0]};
  const unknown:RecallQuery={id:'unknown',text:'rare',question:'missing detail',status:'unknown',relevantOrdinals:[],currentSourceOrdinals:[]};
  const empty={ordinals:[],duplicateSourcePairs:0,sourcePairs:0};
  const miss=measureRecallSelection(family,supported,empty);
  assert.equal(miss.hitAt3,false);assert.equal(miss.recallAt3,0);assert.equal(miss.rareLiteralAt3,false);
  const falsePositive=measureRecallSelection(family,unknown,{...empty,ordinals:[0]});
  const summary=summarizeRecallMetrics([miss,falsePositive]);
  assert.deepEqual(summary.hitAt3,{numerator:0,denominator:1});
  assert.deepEqual(summary.unknownNonempty,{numerator:1,denominator:1});
  assert.deepEqual(summary.rareLiteralAt3,{numerator:0,denominator:1});
  assert.deepEqual(summarizeRecallMetrics([]).recallAt3,{mean:null,denominator:0});
});

test('new static cohort has fixed counts and valid gold/current ordinals without executing it',()=>{
  assert.equal(RECALL_COHORT.length,6);
  assert.equal(RECALL_COHORT.reduce((total,family)=>total+family.documents.length,0),34);
  const queries=RECALL_COHORT.flatMap(family=>family.queries);
  assert.equal(queries.length,12);assert.equal(queries.filter(query=>query.status==='supported').length,8);
  assert.equal(queries.filter(query=>query.status==='unknown').length,4);
  assert.equal(queries.filter(query=>query.exactLiteral!==undefined).length,3);
  for(const family of RECALL_COHORT)for(const query of family.queries) {
    assert.ok([...query.relevantOrdinals,...query.currentSourceOrdinals].every(ordinal=>ordinal>=0&&ordinal<family.documents.length));
    if(query.exactLiteral!==undefined)assert.ok(family.documents.some(document=>document.statement.includes(query.exactLiteral!)));
  }
});

test('CLI describe and import do not execute the cohort; missing or mismatched hash refuses a run',()=>{
  const script=new URL('../research/recall-ordering/compare.ts',import.meta.url);
  const description=JSON.parse(execFileSync(process.execPath,[fileURLToPath(script),'--describe'],{encoding:'utf8',stdio:['ignore','pipe','pipe']}));
  assert.equal(description.queries,12);assert.equal(description.rows,undefined);
  const fixtureBytes=readFileSync(new URL('../research/recall-ordering/fixtures.ts',import.meta.url));
  assert.equal(description.fixtureSha256,createHash('sha256').update(fixtureBytes).digest('hex'));
  const imported=execFileSync(process.execPath,['--input-type=module','-e',`await import(${JSON.stringify(script.href)})`],{encoding:'utf8',stdio:['ignore','pipe','pipe']});
  assert.equal(imported,'');
  for(const args of [[],['--run'],['--run','--fixture-sha256=wrong']]) {
    const refused=spawnSync(process.execPath,[fileURLToPath(script),...args],{encoding:'utf8'});
    assert.notEqual(refused.status,0);assert.equal(refused.stdout,'');
    assert.match(refused.stderr,/RECALL_RUN_REQUIRES_EXPLICIT_RUN_AND_FROZEN_FIXTURE_HASH/);
  }
});
