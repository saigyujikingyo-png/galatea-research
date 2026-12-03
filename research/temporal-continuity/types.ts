import type { AttentionPolicy, Exposure } from './flow.ts';
import type { ClaimPointer, Mark, RecallPolicy } from './resume.ts';

export const attentionArms: readonly AttentionPolicy[] = ['instant','fast','slow','layered'];
export const recallArms: readonly RecallPolicy[] = ['recent','cue','context','misaligned'];
export type FlowInput = { id:string; type:'focus'; topics:number; exposures:Exposure[]; times:number[] };
export type Probe = { t:number; orient:number[]; situation:number[]; quiet:boolean; interrupt:boolean };
export type ResponseWindow = { layer:'orient'|'situation'; target:number; start:number; end:number };
export type FlowExpectation = {id:string; type:'focus'; family:string; probes:Probe[]; windows:ResponseWindow[]};
export type MemoryEvent = { type:'sense'; input:Exposure } | {type:'mark'; input:Mark}
  | {type:'close'; key:string; order:number; at:number; expected:ClaimPointer};
export type MemoryInput = {id:string; type:'recall'; topics:number; events:MemoryEvent[];
  at:number; query:number[]; offered:ClaimPointer[]};
export type MemoryExpectation = { id:string; type:'recall'; family:string; gapMs:number; target:ClaimPointer|null };
export type StudyInput = FlowInput | MemoryInput;
export type Expectation = FlowExpectation | MemoryExpectation;
export type Prediction = {id:string; type:'focus'; arms:Record<string,number[][][]>}
  | {id:string; type:'recall'; arms:Record<string,ClaimPointer|null>};
export const SCALE=10000;

/** One available choice. A low-confidence or undirected readout can abstain. */
export function active(shares:readonly number[]):number|null {
  let high=-1, first=-1, second=-1;
  for (const [i,n] of shares.entries()) {
    if (n>first) {second=first; first=n; high=i;}
    else if (n>second) second=n;
  }
  return high===shares.length-1 || first<.48 || first-second<.08 ? null : high;
}
