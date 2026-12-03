import { types } from 'node:util';
import { frozenCopy } from '../../src/curation-types.ts';
import type { Frozen } from '../../src/curation-types.ts';
import { RETRIEVAL_LIMITS } from '../../src/retrieval-types.ts';

export type RecallComparisonPlan = Readonly<{
  comparisonId:string;
  armIds:readonly string[];
  selectedCount:number;
  topK:number;
  relevantOrdinals:readonly number[];
  expectation:Readonly<{kind:'RETURN'}|{kind:'REFUSE';codes:readonly string[]}>;
}>;

export type RecallComparisonObservation =
  | Readonly<{status:'NOT_RUN'|'UNKNOWN'}>
  | Readonly<{status:'REFUSED';code:string}>
  | Readonly<{status:'RETURNED';arms:readonly Readonly<{id:string;ordinals:readonly number[]}>[]}>;

export type RecallArmMetrics = Readonly<{
  id:string;
  returnedCount:number;
  relevantHitCount:number;
  goldCount:number;
  hitAtK:boolean|null;
  recallAtK:number|null;
  fullSupportAtK:boolean|null;
  unknownNonempty:boolean|null;
}>;

export type RecallInterpretation = Frozen<{
  comparisonId:string;
  evidence:'CALLER_RECORDED_ONLY';
  status:'NOT_RUN'|'UNKNOWN'|'EXPECTED_REFUSAL'|'REJECTED'|'COMPARABLE';
  boundary:'NOT_EVALUATED'|'SATISFIED'|'FAILED';
  reason:'INVALID_OBSERVATION'|'UNEXPECTED_REFUSAL'|'UNEXPECTED_RETURN'|'INVALID_ARM_SET'|'INVALID_RANKING'|null;
  refusalCode:string|null;
  metrics:RecallArmMetrics[]|null;
}>;

function record(value:unknown, keys:readonly string[]):Record<string,unknown>|null {
  if(value===null||typeof value!=='object'||types.isProxy(value)||
    ![Object.prototype,null].includes(Object.getPrototypeOf(value)))return null;
  const descriptors=Object.getOwnPropertyDescriptors(value);
  if(Reflect.ownKeys(descriptors).length!==keys.length)return null;
  const copied:Record<string,unknown>={};
  for(const key of keys) {
    const descriptor=descriptors[key];
    if(!descriptor||!Object.hasOwn(descriptor,'value'))return null;
    copied[key]=descriptor.value;
  }
  return copied;
}

function array(value:unknown, maximum:number):unknown[]|null {
  if(types.isProxy(value)||!Array.isArray(value)||Object.getPrototypeOf(value)!==Array.prototype)return null;
  const length=Object.getOwnPropertyDescriptor(value,'length')!.value as number;
  if(length>maximum)return null;
  const descriptors=Object.getOwnPropertyDescriptors(value);
  if(Reflect.ownKeys(descriptors).length!==length+1)return null;
  const copied:unknown[]=[];
  for(let index=0;index<length;index++) {
    const descriptor=descriptors[String(index)];
    if(!descriptor||!Object.hasOwn(descriptor,'value'))return null;
    copied.push(descriptor.value);
  }
  return copied;
}

const identifier=(value:unknown):value is string=>typeof value==='string'&&/^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$/.test(value);
const refusalCode=(value:unknown):value is string=>typeof value==='string'&&/^[A-Z][A-Z0-9_]{0,95}$/.test(value);
const integer=(value:unknown,minimum:number,maximum:number):value is number=>
  typeof value==='number'&&Number.isSafeInteger(value)&&value>=minimum&&value<=maximum;

function ordinals(value:unknown,selectedCount:number,maximum:number):number[]|null {
  const copied=array(value,maximum);
  if(!copied||!copied.every(item=>integer(item,0,selectedCount-1))||new Set(copied).size!==copied.length)return null;
  return copied as number[];
}

function planInput(value:RecallComparisonPlan):RecallComparisonPlan {
  const invalid=():never=>{throw new Error('INVALID_RECALL_COMPARISON_PLAN');};
  const input=record(value,['comparisonId','armIds','selectedCount','topK','relevantOrdinals','expectation']);
  if(!input||!identifier(input.comparisonId)||!integer(input.selectedCount,0,RETRIEVAL_LIMITS.selected)||
    !integer(input.topK,1,RETRIEVAL_LIMITS.selected))return invalid();
  const armIds=array(input.armIds,4),gold=ordinals(input.relevantOrdinals,input.selectedCount,RETRIEVAL_LIMITS.selected);
  if(!armIds||armIds.length<2||!armIds.every(identifier)||new Set(armIds).size!==armIds.length||!gold)return invalid();
  let expectation:RecallComparisonPlan['expectation'];
  const returned=record(input.expectation,['kind']),refused=record(input.expectation,['kind','codes']);
  if(returned?.kind==='RETURN')expectation={kind:'RETURN'};
  else if(refused?.kind==='REFUSE') {
    const codes=array(refused.codes,8);
    if(!codes||codes.length===0||!codes.every(refusalCode)||new Set(codes).size!==codes.length)return invalid();
    expectation={kind:'REFUSE',codes};
  } else return invalid();
  return {comparisonId:input.comparisonId,armIds,selectedCount:input.selectedCount,
    topK:input.topK,relevantOrdinals:gold,expectation};
}

export function interpretRecallComparison(plan:RecallComparisonPlan, observation:RecallComparisonObservation):RecallInterpretation {
  const frozenPlan=planInput(plan);
  const result=(status:RecallInterpretation['status'],boundary:RecallInterpretation['boundary'],
    reason:RecallInterpretation['reason']=null,code:string|null=null,metrics:RecallArmMetrics[]|null=null):RecallInterpretation=>
    frozenCopy({comparisonId:frozenPlan.comparisonId,evidence:'CALLER_RECORDED_ONLY' as const,
      status,boundary,reason,refusalCode:code,metrics});
  const pending=record(observation,['status']);
  if(pending?.status==='NOT_RUN'||pending?.status==='UNKNOWN')return result(pending.status,'NOT_EVALUATED');
  const refused=record(observation,['status','code']);
  if(refused?.status==='REFUSED'&&refusalCode(refused.code)) {
    if(frozenPlan.expectation.kind==='REFUSE'&&frozenPlan.expectation.codes.includes(refused.code))
      return result('EXPECTED_REFUSAL','SATISFIED',null,refused.code);
    return result('REJECTED','FAILED','UNEXPECTED_REFUSAL',refused.code);
  }
  const returned=record(observation,['status','arms']);
  if(returned?.status!=='RETURNED')return result('REJECTED','FAILED','INVALID_OBSERVATION');
  if(frozenPlan.expectation.kind==='REFUSE')return result('REJECTED','FAILED','UNEXPECTED_RETURN');
  const rawArms=array(returned.arms,frozenPlan.armIds.length);
  if(!rawArms||rawArms.length!==frozenPlan.armIds.length)return result('REJECTED','FAILED','INVALID_ARM_SET');
  const rankings=new Map<string,number[]>();
  for(const rawArm of rawArms) {
    const arm=record(rawArm,['id','ordinals']);
    if(!arm||!identifier(arm.id)||!frozenPlan.armIds.includes(arm.id)||rankings.has(arm.id))
      return result('REJECTED','FAILED','INVALID_ARM_SET');
    const ranking=ordinals(arm.ordinals,frozenPlan.selectedCount,frozenPlan.topK);
    if(!ranking)return result('REJECTED','FAILED','INVALID_RANKING');
    rankings.set(arm.id,ranking);
  }
  const gold=frozenPlan.relevantOrdinals;
  const metrics=frozenPlan.armIds.map(id=>{
    const ranking=rankings.get(id)!,hits=gold.filter(ordinal=>ranking.includes(ordinal)).length;
    return {id,returnedCount:ranking.length,relevantHitCount:hits,goldCount:gold.length,
      hitAtK:gold.length?hits>0:null,recallAtK:gold.length?hits/gold.length:null,
      fullSupportAtK:gold.length?hits===gold.length:null,unknownNonempty:gold.length?null:ranking.length>0};
  });
  return result('COMPARABLE','SATISFIED',null,null,metrics);
}
