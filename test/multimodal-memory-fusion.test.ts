import test from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { fitFusion, maskedCosine, matchSceneObjects, rankFusion, scoreFusion, scoreFusionBaseline,
  toHybridSignals, uniformFusionModel, type FusionFeature, type FusionItem, type FusionModel,
  type FusionModality, type FusionTriplet } from '../src/multimodal-memory-fusion.ts';
import type { ScenePacket } from '../src/scene.ts';

const languages=['en','zh','ja'] as const;
const labels={en:'The red cup beside the ringing bell',zh:'铃铛旁的红色杯子',ja:'鳴るベルの隣の赤いカップ'};
const root={id:'synthetic-media',revision:1};
const current=()=>true;
function scene(id:string):ScenePacket {
  return {version:2,ref:{id,revision:1},scopeRef:'synthetic',epoch:{generation:0,consentRevision:0},
    occurredAt:null,recordedAt:10,applicability:{from:null,to:null},sourceRefs:[root],tracks:[],
    objects:[],claims:[],relations:[],anchors:[],geometry:{kind:'unknown'},residuals:[]};
}
function feature(modality:FusionModality,values:readonly number[],quality=1,missingMask=values.map(()=>false)):FusionFeature {
  return {modality,spaceId:'synthetic-aligned-v1',values,quality,missingMask,
    provenance:{mediaSourceRef:root,encoderId:'synthetic-'+modality,encoderRevision:'1',kind:'synthetic'}};
}
function item(id:string,features:readonly FusionFeature[]):FusionItem {
  return {id,scene:scene(id),features,objects:[]};
}
function rng(seed:number):()=>number {let state=seed>>>0;return ()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296;};}
const dot=(a:readonly number[],b:readonly number[])=>a.reduce((n,x,i)=>n+x*b[i]!,0);
const normalize=(v:readonly number[])=>{const norm=Math.sqrt(dot(v,v));return v.map(x=>x/norm);};
function directions(family:number) {
  const random=rng(family+117),q=normalize(Array.from({length:8},()=>2*random()-1));
  const r=Array.from({length:8},()=>2*random()-1),projection=dot(r,q);
  const orth=normalize(r.map((v,i)=>v-projection*q[i]!));
  return {q,random,at:(cos:number)=>q.map((v,i)=>cos*v+Math.sqrt(1-cos*cos)*orth[i]!)};
}
function triple(family:number,language:typeof languages[number]):FusionTriplet {
  const {q,random,at}=directions(family),modality=(['text','image','audio'] as const)[family%3]!;
  const name=`family-${family}-${language}-${labels[language]}`;
  const mediaSourceRef={id:'family-source-'+family,revision:1};
  const make=(id:string,features:readonly FusionFeature[]):FusionItem=>({id,scene:{...scene(id),sourceRefs:[mediaSourceRef]},
    features:features.map(f=>({...f,provenance:{...f.provenance,mediaSourceRef}})),objects:[]});
  return {family:'family-'+family,query:make(name+'-query',[feature(modality,q)]),
    positive:make(name+'-positive',[feature('text',at(-0.75+0.15*random())),
      feature('image',at(0.8+0.15*random()),0.95),feature('audio',at(-0.65+0.1*random()),0.2)]),
    negative:make(name+'-negative',[feature('text',at(0.8+0.1*random())),
      feature('image',at(-0.1+0.2*random()),0.95),feature('audio',at(0.7+0.1*random()),0.2)])};
}
const partition=(start:number,count:number)=>Array.from({length:count},(_,i)=>languages.map(l=>triple(start+i,l))).flat();
const training=partition(0,12),development=partition(100,6);
let cachedFit:ReturnType<typeof fitFusion>|undefined;
const fitted=()=>cachedFit??=fitFusion(training,development);
const plain=uniformFusionModel();

test('masked cosine distinguishes absent coordinates, observed zero and incompatible aligned spaces',()=>{
  const a=feature('text',[1,1]),missing=feature('image',[1,NaN],1,[false,true]);
  assert.deepEqual(maskedCosine(a,missing),{cosine:1,coverage:0.5});
  assert(Math.abs(maskedCosine(a,feature('image',[1,0]))!.cosine-Math.SQRT1_2)<1e-12);
  assert.equal(maskedCosine(a,feature('audio',[NaN,NaN],1,[true,true])),null);
  assert.equal(maskedCosine(a,feature('image',[0,0])),null);
  assert.equal(maskedCosine(a,{...missing,spaceId:'different-encoder-alignment'}),null);
  assert.equal(maskedCosine(a,{...missing,provenance:{...missing.provenance,kind:'embedding'}}),null);
  assert.equal(maskedCosine(a,feature('image',[1,1],0)),null);
  assert.throws(()=>maskedCosine(a,feature('image',[1,NaN])),/observed value/);
  const extreme=feature('image',[1e308,-1e308]);
  assert.equal(maskedCosine(extreme,extreme)!.cosine,1);
});

test('late fusion renormalizes missing modalities, attenuates low quality and exposes contradictory support',()=>{
  const q=item('q',[feature('text',[1,0])]),good=item('good',[feature('image',[1,0])]);
  assert.equal(scoreFusion(q,good,plain).score,1);
  assert.equal(scoreFusion(q,{...good,features:[feature('image',[1,0],0.04)]},plain).score,0.2);
  const partial=item('partial',[feature('image',[1,NaN],1,[false,true])]);
  assert.equal(scoreFusion(q,partial,plain).score,0.5);
  const conflict=item('conflict',[feature('image',[1,0]),feature('audio',[-1,0])]);
  const result=scoreFusion(q,conflict,plain);
  assert.equal(result.semantic,-0.2);assert.equal(result.disagreement,1);
  assert.equal(result.components.length,2);assert.equal(result.components[1]!.cosine,-1);
  const unknown=scoreFusion(q,item('unknown',[]),plain);assert.equal(unknown.score,null);
  assert.equal(toHybridSignals([{id:'unknown',...unknown}])[0]!.multimodalScore,null);
  assert.throws(()=>scoreFusion(q,{...good,features:[feature('image',[1,0]),feature('image',[0,1])]},plain),/duplicate modality/);
  assert.throws(()=>scoreFusion(q,{...good,features:[{...good.features[0]!,
    provenance:{...good.features[0]!.provenance,mediaSourceRef:{id:'unbound',revision:1}}}]},plain),/media source/);
});

test('train updates nine coefficients, development is separate, and deterministic fitting does not mutate examples',()=>{
  const fit=fitted();
  const before=JSON.stringify(training),repeated=fitFusion(training,development);
  assert.deepEqual(fit,repeated);assert.equal(JSON.stringify(training),before);
  assert(fit.devLoss<fit.initialDevLoss*0.3);
  for(const modality of ['text','image','audio'] as const)
    assert(fit.model.weights[`${modality}:image`]>fit.model.weights[`${modality}:text`]*3);
  assert(Object.isFrozen(fit.model.weights));
  assert.throws(()=>fitFusion(training,training),/family overlap/);
  assert.throws(()=>fitFusion([],development),/fit size/);
});

function objects(id:string,vectors:readonly (readonly number[])[],modality:FusionModality):FusionItem {
  const packet=scene(id);
  packet.objects=vectors.map((_,i)=>({id:'object-'+i,typeClaim:{id:'type-'+i,revision:1},
    trackRef:null,identityClaim:null,attributeClaims:[]}));
  packet.claims=vectors.map((_,i)=>({id:'type-'+i,revision:1,kind:'classification',subject:'object-'+i,
    predicate:null,value:{kind:'unknown',reason:'not_observed'},origin:'observation',
    verification:'not_verified',sourceRefs:[root],occurredAt:null}));
  return {id,scene:packet,features:[],objects:vectors.map((v,i)=>({objectId:'object-'+i,features:[feature(modality,v)]}))};
}

for(const missing of ['empty features','all coordinates masked','zero quality'] as const) {
  test('object missingness is invariant for '+missing,()=>{
    const qAll=objects('query',[[1,0],[0,1]],'text'),cAll=objects('match',[[1,0],[0,1]],'image');
    const q:FusionItem={...qAll,features:[feature('text',[1,0])],objects:[qAll.objects[0]!]};
    const c:FusionItem={...cAll,features:[feature('image',[1,0])],objects:[cAll.objects[0]!]};
    const distractor=item('distractor',[feature('image',[0.9,Math.sqrt(0.19)])]);
    const unavailable=(original:FusionItem,whole:FusionItem):FusionItem=>{
      const second=whole.objects[1]!,f=second.features[0]!;
      const features=missing==='empty features'?[]:missing==='all coordinates masked'?
        [{...f,values:[NaN,NaN],missingMask:[true,true]}]:[{...f,quality:0}];
      return {...original,objects:[...original.objects,{...second,features}]};
    };
    assert.equal(matchSceneObjects(q,c,plain).score,1);
    assert.equal(scoreFusion(q,c,plain).score,1);
    for(const side of ['query','candidate','both'] as const) {
      const query=side==='candidate'?q:unavailable(q,qAll),candidate=side==='query'?c:unavailable(c,cAll);
      // Same ScenePackets: only the feature list changes. Missing support must not alter scores or rank.
      assert.equal(query.scene,q.scene);assert.equal(candidate.scene,c.scene);
      assert.deepEqual({objectScore:matchSceneObjects(query,candidate,plain).score,
        totalScore:scoreFusion(query,candidate,plain).score,
        ranking:rankFusion(query,[distractor,candidate],plain,current).map(h=>h.id)},
        {objectScore:1,totalScore:1,ranking:['match','distractor']},missing+' on '+side);
    }
  });
}

test('object normalization still penalizes genuinely comparable unmatched objects',()=>{
  for(const extra of [[0,1],[-1,0]])for(const side of ['query','candidate'] as const) {
    const qAll=objects('query',[[1,0],extra],'text'),cAll=objects('match',[[1,0],extra],'image');
    const q:FusionItem={...qAll,features:[feature('text',[1,0])],objects:side==='query'?qAll.objects:[qAll.objects[0]!]};
    const c:FusionItem={...cAll,features:[feature('image',[1,0])],objects:side==='candidate'?cAll.objects:[cAll.objects[0]!]};
    const result=matchSceneObjects(q,c,plain);
    assert.equal(result.comparedPairs,2);assert.equal(result.matches.length,1);
    assert.equal(result.score,0,'observed zero/negative similarity remains comparable and unmatched');
    assert.equal(scoreFusion(q,c,plain).score,0.8);
  }
});

test('one-to-one optimum beats greedy matching and does not duplicate a candidate object',()=>{
  const q=objects('q',[[1,0,0],[0,1,0]],'text');
  const c=objects('c',[[0.7,0.7,Math.sqrt(0.02)],[0.65,0.1,Math.sqrt(0.5675)]],'image');
  const result=matchSceneObjects(q,c,plain);
  assert.deepEqual(result.matches.map(m=>[m.queryObjectId,m.candidateObjectId]),[
    ['object-0','object-1'],['object-1','object-0']]);
  assert(Math.abs(result.score!-0.35)<1e-12);
  const duplicate=objects('q2',[[1,0],[1,0]],'text'),single=objects('one',[[1,0]],'image');
  assert.equal(matchSceneObjects(duplicate,single,plain).matches.length,1);
  assert.equal(matchSceneObjects(duplicate,single,plain).score,0);
});

test('Hungarian result agrees with an independent exhaustive oracle on rectangular positive/negative matrices',()=>{
  const random=rng(991);
  for(let trial=0;trial<20;trial++){
    const n=1+trial%4,m=1+Math.floor(trial/4)%4;
    const left=Array.from({length:n},()=>normalize(Array.from({length:4},()=>2*random()-1)));
    const right=Array.from({length:m},()=>normalize(Array.from({length:4},()=>2*random()-1)));
    const matrix=left.map(a=>right.map(b=>Math.max(0,dot(a,b))));
    function search(i:number,used:Set<number>):number {
      if(i===n)return 0;
      let best=search(i+1,used);
      for(let j=0;j<m;j++)if(!used.has(j)) {used.add(j);best=Math.max(best,matrix[i]![j]!+search(i+1,used));used.delete(j);}
      return best;
    }
    const actual=matchSceneObjects(objects('q',left,'audio'),objects('c',right,'image'),plain);
    assert(Math.abs(actual.score!-(2*search(0,new Set())/Math.max(n,m)-1))<1e-10);
    assert.equal(new Set(actual.matches.map(x=>x.candidateObjectId)).size,actual.matches.length);
  }
});
function geometry(item:FusionItem,x:number,time:number|null):FusionItem {
  const packet=structuredClone(item.scene) as ScenePacket;
  packet.occurredAt=time;packet.geometry={kind:'pixel2D',frameRef:root,width:100,height:100,
    units:'pixel',origin:'top_left',xAxis:'right',yAxis:'down'};
  packet.objects[0]!.attributeClaims.push({id:'box',revision:1});
  packet.claims.push({id:'box',revision:1,kind:'attribute',subject:'object-0',
    predicate:{namespace:'synthetic',id:'bounds',revision:1},value:{kind:'pixel2D',x,y:0,width:10,height:10},
    origin:'observation',verification:'not_verified',sourceRefs:[root],occurredAt:time});
  return {...item,scene:packet};
}
test('matching uses shared-frame geometry and occurredAt, while missing frame/time remains missing',()=>{
  const q=geometry(objects('q',[[1,0]],'text'),0,0),near=geometry(objects('near',[[1,0]],'image'),0,0);
  assert.equal(matchSceneObjects(q,near,plain).score,1);
  const far=geometry(objects('far',[[1,0]],'image'),50,30_000),match=matchSceneObjects(q,far,plain);
  assert.equal(match.matches[0]!.spatial,0);
  assert(Math.abs(match.matches[0]!.temporal!-Math.exp(-1))<1e-12);
  assert(Math.abs(match.score!-(2*0.65*Math.exp(-1)-1))<1e-12);
  const unknown=objects('unknown',[[1,0]],'image');
  const omitted=matchSceneObjects(q,unknown,plain);assert.equal(omitted.score,1);
  assert.equal(omitted.matches[0]!.spatial,null);assert.equal(omitted.matches[0]!.temporal,null);
  const different=structuredClone(near);
  (different.scene as ScenePacket).geometry={...(near.scene.geometry as Extract<ScenePacket['geometry'],{kind:'pixel2D'}>),
    frameRef:{id:'other-frame',revision:1}};
  assert.equal(matchSceneObjects(q,different,plain).matches[0]!.spatial,null);
  assert.equal(scoreFusion(q,near,plain).score,1);
});

test('existing caller current-source/TTL predicate removes revoked and expired candidates on a fresh rank',()=>{
  const q=item('q',[feature('text',[1,0])]),a=item('a',[feature('image',[1,0])]);
  const b=item('b',[feature('audio',[1,0])]),unknown=item('no-evidence',[]);
  let now=10;const revoked=new Set<string>();
  const eligible=(x:FusionItem)=>!revoked.has(x.id)&&(x.id!=='b'||now<20);
  assert.deepEqual(rankFusion(q,[b,unknown,a],plain,eligible).map(x=>x.id),['a','b','no-evidence']);
  revoked.add('a');now=20;
  assert.deepEqual(rankFusion(q,[a,b,unknown],plain,eligible).map(x=>x.id),['no-evidence']);
  revoked.add('q');assert.deepEqual(rankFusion(q,[a,b],plain,eligible),[]);
  assert.throws(()=>rankFusion(q,[a,a],plain,current),/candidates/);
});

type Scenario='image-only'|'conflict'|'no-audio'|'no-image';
function variant(row:FusionTriplet,scenario:Scenario):FusionTriplet {
  const filter=(x:FusionItem,modality:FusionModality)=>({...x,features:x.features.filter(f=>f.modality!==modality)});
  if(scenario==='conflict')return row;
  if(scenario==='no-audio'||scenario==='no-image')return {...row,
    positive:filter(row.positive,scenario==='no-audio'?'audio':'image'),
    negative:filter(row.negative,scenario==='no-audio'?'audio':'image')};
  const family=Number(row.family.slice(7)),{at}=directions(family);
  const bound=(cos:number):FusionFeature=>{const f=feature('image',at(cos));return {...f,
    provenance:{...f.provenance,mediaSourceRef:row.query.scene.sourceRefs[0]!}};};
  return {...row,positive:{...row.positive,features:[bound(0.9)]},
    negative:{...row.negative,features:[bound(0.1)]}};
}
function measure(row:FusionTriplet,arm:'fusion'|'text-only'|'naive-average',model:FusionModel) {
  const candidates=[row.negative,row.positive].filter(current);
  const hits=(arm==='fusion'?rankFusion(row.query,candidates,model,current):
    candidates.map(c=>({id:c.id,...scoreFusionBaseline(row.query,c,arm)}))
      .sort((a,b)=>(b.score??-Infinity)-(a.score??-Infinity)||(a.id<b.id?-1:1)))
    .filter(h=>h.score!==null);
  const rank=hits.findIndex(h=>h.id===row.positive.id)+1;
  return {rr:rank?1/rank:0,hit:rank===1?1:0};
}
test('frozen local test families compare learned fusion with two baselines, including the declared failure stress',t=>{
  const fit=fitted();
  const started=performance.now();
  const rows=partition(200,12),arms=['text-only','naive-average','fusion'] as const;
  assert(rows.every(r=>!fit.trainFamilies.includes(r.family)&&!fit.devFamilies.includes(r.family)));
  const report:Record<string,Record<string,{count:number;mrr:number;recall1:number}>>={};
  for(const arm of arms) {
    report[arm]={};
    for(const lang of ['all',...languages]) {
      const selected=rows.filter(r=>lang==='all'||r.query.id.includes('-'+lang+'-'));
      const metrics=selected.flatMap(r=>(['image-only','conflict','no-audio'] as const).map(s=>measure(variant(r,s),arm,fit.model)));
      report[arm]![lang]={count:metrics.length,mrr:metrics.reduce((s,m)=>s+m.rr,0)/metrics.length,
        recall1:metrics.reduce((s,m)=>s+m.hit,0)/metrics.length};
    }
  }
  assert(report.fusion!.all!.mrr>=report['text-only']!.all!.mrr+0.15);
  assert(report.fusion!.all!.mrr>=report['naive-average']!.all!.mrr+0.15);
  assert(report.fusion!.all!.recall1>=0.9);
  for(const arm of arms)assert.equal(report[arm]!.en!.mrr,report[arm]!.ja!.mrr);
  const stress=rows.map(r=>measure(variant(r,'no-image'),'fusion',fit.model));
  t.diagnostic(JSON.stringify({protocol:'development-v1',formalSealed:'NOT_RUN',report,
    noImageStress:{mrr:stress.reduce((s,m)=>s+m.rr,0)/stress.length,
      recall1:stress.reduce((s,m)=>s+m.hit,0)/stress.length},
    model:fit.model,trainLoss:fit.trainLoss,devLoss:fit.devLoss,initialDevLoss:fit.initialDevLoss,
    elapsedMs:performance.now()-started,rssBytes:process.memoryUsage().rss}));
});
