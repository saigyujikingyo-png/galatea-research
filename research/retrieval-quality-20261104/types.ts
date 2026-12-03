import type { SourceRef } from '../../src/contracts.ts';

export type Config = {
  version:number; executionRoot:string; poolSize:number; visibleBytes:number; visibleItems:number; ngrams:number[];
  maxStatementCodeUnits:number; maxNormalizedCodePoints:number; maxQueryCodeUnits:number; maxIndexBytes:number;
  oldSpaceMiB:number; maxRssBytes:number; deadlineMs:number; minAdditionalFullSupport:number;
  expectedPanels:number; expectedSupported:number; expectedUnsupported:number;
};
export type Panel = {
  id:string; title:string; episodes:{key:string;statements:string[]}[];
  corrected:{episode:number;oldStatement:string}; withdrawn:{statement:string};
  queries:{id:string;text:string}[];
};
export type Cohort = {version:number;synthetic:true;authoredFor:string;panels:Panel[]};
export type Gold = {id:string;panel:string;category:string;relevant:number[];sufficientSets:number[][];rationale:string};
export type GoldFile = {version:number;queries:Gold[]};
export type Visible = {ref:SourceRef;statement:string;rootEventRefs:SourceRef[]};
export type Ranked = {ordinal:number;score?:number;kind?:string};
export type Method = 'fts'|'ar0'|'tfidf';
export const METHODS:readonly Method[] = ['fts','ar0','tfidf'];
export type State = 'RETURNED_EMPTY'|'RETURNED_NONEMPTY'|'BUDGET_BLOCKED'|
  'INPUT_OR_ALGORITHM_ERROR'|'AUTHORITY_REFUSED'|'NOT_RUN'|'UNKNOWN';
export type ArmResult = {
  method:Method;state:State;ranked:Ranked[];delivered:number[];visible:Visible[];
  visibleBytes:number;candidateBytes:number;budgetStopped:boolean;error?:string;
  milliseconds:{preGate:number;rankingApi:number;nativeResolve:number;postGate:number;pack:number;total:number};
};
export const byteSize = (value:unknown):number => Buffer.byteLength(JSON.stringify(value),'utf8');
export function check(condition:unknown, message:string):asserts condition {
  if(!condition)throw new Error(message);
}