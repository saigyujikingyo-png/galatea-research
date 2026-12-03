import type { Exposure } from './flow.ts';
import type { CheckFeature } from './reinspection.ts';
import type { ClaimPointer, Mark } from './resume.ts';

export type View = {
  id: string; topics?: number; marks: Mark[]; samples: Exposure[]; at: number;
  cues: number[]; offered: ClaimPointer[]; features: readonly CheckFeature[];
};
export type Revision = {at:number; key:string; order:number; prior:ClaimPointer; replacement:Mark|null};
export type Feedback = {
  id:string; responses:{feature:string; positive:boolean; measuredAt:number; receivedAt:number}[];
  revisions:Revision[];
};
export type Answer = {id:string; family:string; gapMs:number; target:ClaimPointer|null};
export const arms = ['cue','context','passive','fixed','information'] as const;
export type Arm = typeof arms[number];
export type Decision = {pointer:ClaimPointer|null; feature:string|null; usedReading:boolean; waitMs:number};
export type CaseDecisions = {id:string; arms:Record<Arm,Decision>};
