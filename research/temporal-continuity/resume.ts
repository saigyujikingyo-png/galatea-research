/** The owner supplies episode links and accepted claims. These traces rank a possible return to unfinished work. */
import type { SourceRef } from '../../src/contracts.ts';
import { canonical } from '../../src/wf1-json.ts';
import { captureToolRecordRef } from '../../src/memory-trace.ts';
import type { WakingMemoryCandidate, WakingMemoryOptions } from '../../examples/cp1-waking-memory-profile.ts';
import { openWakingMemory } from '../../examples/cp1-waking-memory-profile.ts';
import type { Cp1LocalBindings } from '../../src/cp1-local-bindings.ts';

export type ClaimPointer = Readonly<{ ref: Readonly<SourceRef>; itemId: number; sourceKey: string }>;
export type Mark = Readonly<{ key: string; order: number; at: number; cues: readonly number[]; pointer: ClaimPointer; replaces?: ClaimPointer }>;
type Pending = Readonly<{ mark: Mark; situation: readonly number[] }>;
export type RecallPolicy = 'recent' | 'cue' | 'context' | 'misaligned';
const CUE_FLOOR = .45;
export const TIE_MARGIN = .075;

export type CandidateEvidence = Readonly<{
  pointer: ClaimPointer; markedAt: number; cue: number; situation: number; recency: number;
}>;

export function pointerFor(item: WakingMemoryCandidate): ClaimPointer {
  return {ref: {...item.ref}, itemId: item.itemId, sourceKey: canonical(captureToolRecordRef(item.record))};
}
export function samePointer(a: ClaimPointer, b: ClaimPointer): boolean {
  return a.ref.id === b.ref.id && a.ref.revision === b.ref.revision && a.itemId === b.itemId && a.sourceKey === b.sourceKey;
}
function copyPointer(p: ClaimPointer): ClaimPointer {
  return {ref:{...p.ref}, itemId:p.itemId, sourceKey:p.sourceKey};
}
function normalizeCue(values:readonly number[]): number[] {
  if (values.some(v=>!Number.isFinite(v) || v<0 || v>1)) throw Error('invalid cue feature');
  const norm = Math.hypot(...values);
  return norm === 0 ? values.map(()=>0) : values.map(v => v / norm);
}
function dot(a:readonly number[], b:readonly number[]): number {
  if (a.length !== b.length) throw Error('feature dimensions differ');
  return a.reduce((total,v,i)=>total + v*b[i]!,0);
}

export class PendingEpisodes {
  private readonly active = new Map<string,Pending>();
  private readonly latest = new Map<string,number>();

  /** Explicit replacement takes effect at once. Interpolating a claim could revive a superseded fact. */
  mark(input:Mark, situation:readonly number[]):boolean {
    if (input.order <= (this.latest.get(input.key) ?? -1)) return false;
    const previous = this.active.get(input.key);
    if (previous) {
      if (!input.replaces || !samePointer(input.replaces, previous.mark.pointer)) return false;
    } else if (input.replaces || this.latest.has(input.key)) return false;
    const mark = {...input, cues: normalizeCue(input.cues), pointer:copyPointer(input.pointer)};
    this.active.set(input.key,{mark,situation:situation.slice(0,-1)});
    this.latest.set(input.key,input.order);
    return true;
  }

  close(key: string, order: number, expected: ClaimPointer): boolean {
    const previous = this.active.get(key);
    if (!previous || order <= previous.mark.order || !samePointer(expected, previous.mark.pointer)) return false;
    this.latest.set(key, order);
    return this.active.delete(key);
  }

  /** Read the already-eligible source sketches. Repeated inspection adds no observation. */
  candidateEvidence(cues: readonly number[], situation: readonly number[], now: number, withSituation = true): CandidateEvidence[] {
    const query = normalizeCue(cues);
    const current = situation.slice(0,-1);
    const candidates: CandidateEvidence[] = [];
    for (const entry of this.active.values()) {
      const {mark} = entry;
      if (mark.at > now) continue;
      const cue = dot(query, mark.cues);
      if (cue < CUE_FLOOR) continue;
      candidates.push({pointer: copyPointer(mark.pointer), markedAt: mark.at, cue,
        situation: withSituation ? dot(current, entry.situation) : 0, recency: 1 / (1 + (now - mark.at) / 3_600_000)});
    }
    return candidates;
  }

  select(cues: readonly number[], situation: readonly number[], now: number, policy: RecallPolicy='context'): ClaimPointer|null {
    let measured = situation;
    if (policy === 'misaligned' && situation.length > 2) {
      measured = [...situation.slice(1,-1), situation[0]!, situation.at(-1)!];
    }
    const contextual = policy === 'context' || policy === 'misaligned';
    const ranked = this.candidateEvidence(cues, measured, now, contextual).map(item => {
      const context = .25 * item.situation;
      const score = policy === 'recent' ? item.markedAt : item.cue + context + .015 * item.recency;
      return {pointer: item.pointer, score};
    }).sort((a,b) => b.score-a.score);
    const [first, second] = ranked;
    if (!first || (second && first.score-second.score <= (policy === 'recent' ? 0 : TIE_MARGIN))) return null;
    return first.pointer;
  }
}

/** A decision across the available traces must match the actual offered day record, claim revision and item. */
export function chooseDayClaim(pointer:ClaimPointer|null):WakingMemoryOptions['choose'] {
  const wanted=pointer && copyPointer(pointer);
  return candidates=>{
    if (!wanted) return null;
    const match=candidates.find(c=>samePointer(wanted,pointerFor(c)));
    return match ? {record:match.record,itemId:match.itemId,role:'openQuestion'} : null;
  };
}

/** One optional memory-driven opportunity. A miss leaves unrelated work and the owner's previous grant alone. */
export async function considerDayResumption(
  bindings: Pick<Cp1LocalBindings, 'perceptualMemory' | 'host'>,
  input: {day: WakingMemoryOptions['day']; pointer: ClaimPointer | null; requestId: string}
) {
  const {carry} = openWakingMemory(bindings, {day: input.day, choose: chooseDayClaim(input.pointer)});
  if (carry.status !== 'BOUND') return {carry, result: null};
  const host = bindings.host;
  const selection = host.select({goal: null, adoptedConclusion: null, openQuestion: carry.ref, nextStep: null});
  const result = await host.considerCognitive({requestId: input.requestId, selection});
  return {carry, result};
}
