import type { SourceRef } from './contracts.ts';
import type { Frozen } from './curation-types.ts';
import type { ScenePacket } from './scene.ts';

export const FUSION_MODALITIES = ['text', 'image', 'audio'] as const;
export type FusionModality = typeof FUSION_MODALITIES[number];
export type FusionPair = `${FusionModality}:${FusionModality}`;
const PAIRS = FUSION_MODALITIES.flatMap(a => FUSION_MODALITIES.map(b => `${a}:${b}` as FusionPair));
export type FusionFeature = Readonly<{
  modality:FusionModality;
  /** Full aligned-space identity, including model/alignment revision. Dimensions alone do not align encoders. */
  spaceId:string;
  values:readonly number[];
  /** true = unobserved; the corresponding value is never used. An absent modality is an absent feature. */
  missingMask:readonly boolean[];
  quality:number;
  provenance:Readonly<{mediaSourceRef:SourceRef; encoderId:string; encoderRevision:string; kind:'synthetic'|'embedding'}>;
}>;
export type FusionItem = Readonly<{
  id:string; scene:Frozen<ScenePacket>; features:readonly FusionFeature[];
  objects:readonly Readonly<{objectId:string; features:readonly FusionFeature[]}>[];
}>;
export type FusionModel = Readonly<{
  weights:Readonly<Record<FusionPair,number>>;
  conflictPenalty:number; objectWeight:number; spatialWeight:number; timeScaleMs:number;
}>;
export type FusionComponent = Readonly<{
  pair:FusionPair; cosine:number; coverage:number; reliability:number; value:number;
}>;
export type FusionScore = Readonly<{
  score:number|null; semantic:number|null; objectScore:number|null;
  coverage:number; disagreement:number; components:readonly FusionComponent[];
}>;
export type FusionHit = FusionScore & Readonly<{id:string}>;
export type FusionCurrent = (item:FusionItem) => boolean;
export type FusionTriplet = Readonly<{family:string; query:FusionItem; positive:FusionItem; negative:FusionItem}>;

const invalid = (message:string):never => { throw new Error('FUSION_INVALID: '+message); };
const finite = (n:number):boolean => typeof n === 'number' && Number.isFinite(n);
const unit = (n:number):boolean => finite(n) && n >= 0 && n <= 1;
const refKey = (r:Readonly<SourceRef>):string => JSON.stringify([r.id,r.revision]);
const clip = (n:number):number => Math.max(-1,Math.min(1,n));
const mean = (xs:readonly number[]):number => xs.reduce((a,b)=>a+b,0)/xs.length;
const freezeModel = (model:FusionModel):FusionModel =>
  Object.freeze({...model,weights:Object.freeze({...model.weights})});

export function uniformFusionModel():FusionModel {
  return freezeModel({weights:Object.fromEntries(PAIRS.map(p=>[p,1/9])) as Record<FusionPair,number>,
    conflictPenalty:0.2,objectWeight:0.25,spatialWeight:0.35,timeScaleMs:30_000});
}
function checkModel(model:FusionModel):void {
  if (PAIRS.some(p=>!finite(model.weights[p]) || model.weights[p]<=0) ||
      Math.abs(PAIRS.reduce((sum,p)=>sum+model.weights[p],0)-1)>1e-9 ||
      !unit(model.conflictPenalty) || !unit(model.objectWeight) || !unit(model.spatialWeight) ||
      !finite(model.timeScaleMs) || model.timeScaleMs<=0) invalid('model');
}
function checkFeature(f:FusionFeature):void {
  if (!FUSION_MODALITIES.includes(f.modality) || !f.spaceId || !f.provenance.encoderId ||
      !f.provenance.encoderRevision || !['synthetic','embedding'].includes(f.provenance.kind) ||
      !unit(f.quality) || f.values.length<1 || f.values.length>4096 ||
      f.values.length!==f.missingMask.length) invalid('feature');
  for (let i=0;i<f.values.length;i++)
    if (typeof f.missingMask[i]!=='boolean' || (!f.missingMask[i] && !finite(f.values[i]!))) invalid('observed value');
}
function checkFeatures(features:readonly FusionFeature[],roots:Set<string>):void {
  if(features.length>3 || new Set(features.map(f=>f.modality)).size!==features.length) invalid('duplicate modality');
  for(const f of features) {checkFeature(f);if(!roots.has(refKey(f.provenance.mediaSourceRef)))invalid('media source');}
}
function checkItem(item:FusionItem):void {
  if(!item.id || item.objects.length>32)invalid('item');
  const roots=new Set(item.scene.sourceRefs.map(refKey));
  checkFeatures(item.features,roots);
  const objects=new Set(item.scene.objects.map(o=>o.id));
  if(new Set(item.objects.map(o=>o.objectId)).size!==item.objects.length)invalid('duplicate object');
  for(const o of item.objects) {
    if(!objects.has(o.objectId))invalid('object binding');
    checkFeatures(o.features,roots);
  }
}

/** Stable cosine on the intersection of observed coordinates. No intersection/zero norm is missing evidence. */
export function maskedCosine(a:FusionFeature,b:FusionFeature):Readonly<{cosine:number;coverage:number}>|null {
  checkFeature(a);checkFeature(b);
  if(a.spaceId!==b.spaceId || a.provenance.kind!==b.provenance.kind || a.values.length!==b.values.length ||
     a.quality===0 || b.quality===0)return null;
  let count=0,scaleA=0,scaleB=0;
  for(let i=0;i<a.values.length;i++)if(!a.missingMask[i]&&!b.missingMask[i]) {
    count++;scaleA=Math.max(scaleA,Math.abs(a.values[i]!));scaleB=Math.max(scaleB,Math.abs(b.values[i]!));
  }
  if(count===0||scaleA===0||scaleB===0)return null;
  let aa=0,bb=0,ab=0;
  for(let i=0;i<a.values.length;i++)if(!a.missingMask[i]&&!b.missingMask[i]) {
    const x=a.values[i]!/scaleA,y=b.values[i]!/scaleB;aa+=x*x;bb+=y*y;ab+=x*y;
  }
  return Object.freeze({cosine:clip(ab/Math.sqrt(aa*bb)),coverage:count/a.values.length});
}
function components(a:readonly FusionFeature[],b:readonly FusionFeature[]):FusionComponent[] {
  const out:FusionComponent[]=[];
  for(const qa of a)for(const cb of b) {
    const compared=maskedCosine(qa,cb);if(!compared)continue;
    const reliability=Math.sqrt(qa.quality*cb.quality);
    out.push(Object.freeze({pair:`${qa.modality}:${cb.modality}` as FusionPair,...compared,reliability,
      value:compared.cosine*compared.coverage*reliability}));
  }
  return out.sort((x,y)=>PAIRS.indexOf(x.pair)-PAIRS.indexOf(y.pair));
}
function aggregate(cs:readonly FusionComponent[],model:FusionModel) {
  if(!cs.length)return {semantic:null,coverage:0,disagreement:0};
  const denom=cs.reduce((n,c)=>n+model.weights[c.pair],0);
  const semantic=cs.reduce((n,c)=>n+model.weights[c.pair]*c.value,0)/denom;
  const coverage=cs.reduce((n,c)=>n+model.weights[c.pair]*c.coverage,0)/denom;
  // Range retains contradictory support instead of silently declaring the highest-similarity channel true.
  const disagreement=(Math.max(...cs.map(c=>c.value))-Math.min(...cs.map(c=>c.value)))/2;
  return {semantic,coverage,disagreement};
}

type Box = Readonly<{x:number;y:number;width:number;height:number}>;
function box(item:FusionItem,id:string):Box|null {
  if(item.scene.geometry.kind!=='pixel2D')return null;
  const object=item.scene.objects.find(o=>o.id===id);
  const claims=new Set(object?.attributeClaims.map(refKey));
  const values=item.scene.claims.filter(c=>c.subject===id&&claims.has(refKey(c))&&c.value.kind==='pixel2D');
  // Multiple boxes are ambiguous; the SceneContract owns packet validity.
  if(values.length!==1)return null;
  const value=values[0]!.value;
  return value.kind==='pixel2D'?value:null;
}
function iou(a:Box,b:Box):number {
  const intersection=Math.max(0,Math.min(a.x+a.width,b.x+b.width)-Math.max(a.x,b.x)) *
    Math.max(0,Math.min(a.y+a.height,b.y+b.height)-Math.max(a.y,b.y));
  const union=a.width*a.height+b.width*b.height-intersection;
  return union>0?intersection/union:0;
}

/** Rectangular Hungarian assignment with a private dummy column per row (unmatched has weight zero). */
function assignment(matrix:readonly (readonly number[])[]):number[] {
  const n=matrix.length,m=matrix[0]?.length??0,cols=m+n;
  const u=Array<number>(n+1).fill(0),v=Array<number>(cols+1).fill(0),p=Array<number>(cols+1).fill(0);
  const way=Array<number>(cols+1).fill(0);
  for(let i=1;i<=n;i++) {
    p[0]=i;let j0=0;
    const minv=Array<number>(cols+1).fill(Infinity),used=Array<boolean>(cols+1).fill(false);
    do {
      used[j0]=true;const i0=p[j0]!;let delta=Infinity,j1=0;
      for(let j=1;j<=cols;j++)if(!used[j]) {
        const cost=-(j<=m?matrix[i0-1]![j-1]!:0)-u[i0]!-v[j]!;
        if(cost<minv[j]!) {minv[j]=cost;way[j]=j0;}
        if(minv[j]!<delta) {delta=minv[j]!;j1=j;}
      }
      for(let j=0;j<=cols;j++)if(used[j]) {u[p[j]!]=u[p[j]!]!+delta;v[j]=v[j]!-delta;}
      else minv[j]=minv[j]!-delta;
      j0=j1;
    }while(p[j0]!==0);
    do {const j1=way[j0]!;p[j0]=p[j1]!;j0=j1;}while(j0!==0);
  }
  const out=Array<number>(n).fill(-1);
  for(let j=1;j<=m;j++)if(p[j]!==0&&matrix[p[j]!-1]![j-1]!>0)out[p[j]!-1]=j-1;
  return out;
}
export type FusionObjectMatch = Readonly<{
  score:number|null; comparedPairs:number;
  matches:readonly Readonly<{queryObjectId:string;candidateObjectId:string;score:number;semantic:number;spatial:number|null;temporal:number|null}>[];
}>;
export function matchSceneObjects(query:FusionItem,candidate:FusionItem,model:FusionModel):FusionObjectMatch {
  checkItem(query);checkItem(candidate);checkModel(model);
  const q=query.objects,c=candidate.objects;
  const sameFrame=query.scene.geometry.kind==='pixel2D'&&candidate.scene.geometry.kind==='pixel2D'&&
    refKey(query.scene.geometry.frameRef)===refKey(candidate.scene.geometry.frameRef)&&
    query.scene.geometry.width===candidate.scene.geometry.width&&query.scene.geometry.height===candidate.scene.geometry.height;
  const qt=query.scene.occurredAt,ct=candidate.scene.occurredAt;
  const temporal=qt===null||ct===null?null:Math.exp(-Math.abs(qt-ct)/model.timeScaleMs);
  let comparedPairs=0;
  const comparableQuery=new Set<number>(),comparableCandidate=new Set<number>();
  const details=q.map((a,i)=>c.map((b,j)=>{
    const agg=aggregate(components(a.features,b.features),model),ab=box(query,a.objectId),bb=box(candidate,b.objectId);
    const spatial=sameFrame&&ab&&bb?iou(ab,bb):null;
    if(agg.semantic===null)return {semantic:0,spatial,temporal,score:0};
    comparedPairs++;comparableQuery.add(i);comparableCandidate.add(j);
    const semantic=clip(agg.semantic-model.conflictPenalty*agg.disagreement);
    return {semantic,spatial,temporal,score:Math.max(0,semantic)*(temporal??1)*
      (spatial===null?1:1-model.spatialWeight+model.spatialWeight*spatial)};
  }));
  const picked=assignment(details.map(row=>row.map(x=>x.score)));
  const matches=picked.flatMap((j,i)=>j<0?[]:[Object.freeze({queryObjectId:q[i]!.objectId,
    candidateObjectId:c[j]!.objectId,...details[i]![j]!})]);
  // Objects with no comparable semantic edge are missing, not unmatched negative evidence.
  // Observed zero/negative similarities still count, even when their assignment weight is zero.
  const count=Math.max(comparableQuery.size,comparableCandidate.size);
  return Object.freeze({score:comparedPairs?clip(2*matches.reduce((n,x)=>n+x.score,0)/count-1):null,
    comparedPairs,matches:Object.freeze(matches)});
}
export function scoreFusion(query:FusionItem,candidate:FusionItem,model:FusionModel):FusionScore {
  checkItem(query);checkItem(candidate);checkModel(model);
  const cs=components(query.features,candidate.features),agg=aggregate(cs,model);
  const objectScore=model.objectWeight>0?matchSceneObjects(query,candidate,model).score:null;
  const semantic=agg.semantic===null?null:clip(agg.semantic-model.conflictPenalty*agg.disagreement);
  const score=semantic===null?objectScore:objectScore===null?semantic:
    (semantic+model.objectWeight*objectScore)/(1+model.objectWeight);
  return Object.freeze({score,semantic,objectScore,coverage:agg.coverage,disagreement:agg.disagreement,
    components:Object.freeze(cs)});
}

/** Numeric hints only. The caller supplies its existing current source/TTL check and rechecks before consumption. */
export function rankFusion(query:FusionItem,candidates:readonly FusionItem[],model:FusionModel,current:FusionCurrent):readonly FusionHit[] {
  if(candidates.length>512||new Set(candidates.map(c=>c.id)).size!==candidates.length)invalid('candidates');
  checkItem(query);checkModel(model);
  if(current(query)!==true)return Object.freeze([]);
  const hits:FusionHit[]=[];
  for(const candidate of candidates)if(current(candidate)===true)
    hits.push(Object.freeze({id:candidate.id,...scoreFusion(query,candidate,model)}));
  return Object.freeze(hits.sort((a,b)=>{
    if(a.score===null&&b.score!==null)return 1;if(b.score===null&&a.score!==null)return -1;
    return (b.score??0)-(a.score??0)||(a.id<b.id?-1:a.id>b.id?1:0);
  }));
}
export type FusionHybridSignal = Readonly<{id:string;multimodalScore:number|null;coverage:number;disagreement:number}>;
/** Q adapter: score in [0,1], null stays absent. This does not create a memory reference or a grant. */
export function toHybridSignals(hits:readonly FusionHit[]):readonly FusionHybridSignal[] {
  return Object.freeze(hits.map(h=>Object.freeze({id:h.id,multimodalScore:h.score===null?null:(h.score+1)/2,
    coverage:h.coverage,disagreement:h.disagreement})));
}

export function scoreFusionBaseline(query:FusionItem,candidate:FusionItem,mode:'text-only'|'naive-average'):FusionScore {
  checkItem(query);checkItem(candidate);
  const cs=components(query.features,candidate.features).filter(c=>mode==='naive-average'||c.pair==='text:text');
  const semantic=cs.length?mean(cs.map(c=>c.cosine)):null;
  return Object.freeze({score:semantic,semantic,objectScore:null,
    coverage:cs.length?mean(cs.map(c=>c.coverage)):0,
    disagreement:cs.length?(Math.max(...cs.map(c=>c.cosine))-Math.min(...cs.map(c=>c.cosine)))/2:0,
    components:Object.freeze(cs)});
}
type PreparedTriplet = {positive:FusionComponent[];negative:FusionComponent[]};
function prepare(examples:readonly FusionTriplet[]):PreparedTriplet[] {
  return examples.map(e=>{
    if(!e.family)invalid('family');checkItem(e.query);checkItem(e.positive);checkItem(e.negative);
    const positive=components(e.query.features,e.positive.features),negative=components(e.query.features,e.negative.features);
    if(!positive.length||!negative.length)invalid('training comparison has no evidence');
    return {positive,negative};
  });
}
const softplus=(x:number):number=>Math.max(0,x)+Math.log1p(Math.exp(-Math.abs(x)));
function loss(rows:readonly PreparedTriplet[],model:FusionModel):number {
  return mean(rows.map(r=>{
    const p=aggregate(r.positive,model),n=aggregate(r.negative,model);
    const delta=clip(p.semantic!-model.conflictPenalty*p.disagreement)-clip(n.semantic!-model.conflictPenalty*n.disagreement);
    return softplus(-delta/0.25);
  }));
}
function fromLogits(logits:readonly number[],penalty=0):FusionModel {
  const max=Math.max(...logits),exp=logits.map(x=>Math.exp(x-max)),sum=exp.reduce((a,b)=>a+b,0);
  return freezeModel({...uniformFusionModel(),conflictPenalty:penalty,
    weights:Object.fromEntries(PAIRS.map((p,i)=>[p,exp[i]!/sum])) as Record<FusionPair,number>});
}
function derivative(cs:readonly FusionComponent[],model:FusionModel):number[] {
  const a=aggregate(cs,model),denom=cs.reduce((n,c)=>n+model.weights[c.pair],0);
  const out=Array<number>(9).fill(0);
  for(const c of cs)out[PAIRS.indexOf(c.pair)]=model.weights[c.pair]*(c.value-a.semantic!)/denom;
  return out;
}
export type FusionFit = Readonly<{
  model:FusionModel;trainLoss:number;devLoss:number;initialDevLoss:number;ridge:number;epochs:number;
  trainFamilies:readonly string[];devFamilies:readonly string[];
}>;
/**
 * CPU pairwise logistic fitting of nine late-fusion coefficients. Train updates coefficients; dev selects
 * a fixed ridge/contradiction grid. Object/time terms are fixed, not represented as trained neural encoders.
 * This consumes only the explicitly supplied development features; no hidden test split or IO.
 */
export function fitFusion(train:readonly FusionTriplet[],dev:readonly FusionTriplet[],epochs=200):FusionFit {
  if(!train.length||!dev.length||train.length>512||dev.length>512||
     !Number.isInteger(epochs)||epochs<1||epochs>1000)invalid('fit size');
  const trainFamilies=[...new Set(train.map(e=>e.family))].sort(),devFamilies=[...new Set(dev.map(e=>e.family))].sort();
  if(devFamilies.some(f=>trainFamilies.includes(f)))invalid('train/dev family overlap');
  const training=prepare(train),development=prepare(dev);
  let best:{model:FusionModel;devLoss:number;ridge:number}|null=null;
  for(const ridge of [0.001,0.02]) {
    const logits=Array<number>(9).fill(0);
    for(let step=0;step<epochs;step++) {
      const model=fromLogits(logits),gradient=logits.map(x=>ridge*x/9);
      for(const row of training) {
        const p=aggregate(row.positive,model).semantic!,n=aggregate(row.negative,model).semantic!;
        const factor=-1/(0.25*(1+Math.exp((p-n)/0.25)))/training.length;
        const dp=derivative(row.positive,model),dn=derivative(row.negative,model);
        for(let k=0;k<9;k++)gradient[k]=gradient[k]!+factor*(dp[k]!-dn[k]!);
      }
      for(let k=0;k<9;k++)logits[k]=Math.max(-8,Math.min(8,logits[k]!-0.3*gradient[k]!));
    }
    for(const penalty of [0,0.2,0.4]) {
      const model=fromLogits(logits,penalty),devLoss=loss(development,model);
      if(best===null||devLoss<best.devLoss-1e-12)best={model,devLoss,ridge};
    }
  }
  return Object.freeze({model:best!.model,trainLoss:loss(training,best!.model),devLoss:best!.devLoss,
    initialDevLoss:loss(development,fromLogits(Array<number>(9).fill(0))),ridge:best!.ridge,epochs,
    trainFamilies:Object.freeze(trainFamilies),devFamilies:Object.freeze(devFamilies)});
}
