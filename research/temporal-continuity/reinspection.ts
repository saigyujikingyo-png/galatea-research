import { proposeInspection } from '../attention-cone/inspection.ts';
import { samePointer, TIE_MARGIN } from './resume.ts';
import type { CandidateEvidence, ClaimPointer, PendingEpisodes } from './resume.ts';

export type CheckPolicy = 'passive' | 'fixed' | 'information';
export type CheckFeature = Readonly<{
  id: string;
  positive: readonly Readonly<{pointer: ClaimPointer; probability: number}>[];
  noMatchPositive: number;
}>;
export type ReturnQuery = Readonly<{
  id: string; at: number; cues: readonly number[]; situation: readonly number[];
  offered: readonly ClaimPointer[]; features: readonly CheckFeature[];
}>;
export type CheckReading = Readonly<{
  request: string; feature: string; measuredAt: number; receivedAt: number; positive: boolean;
}>;
export type CheckedReturn = Readonly<{pointer: ClaimPointer|null; usedReading: boolean}>;
type CheckPlan = Readonly<{kind: 'inspect'; request: string; feature: string; deadline: number;
  finish(now: number, offeredNow: readonly ClaimPointer[], reading: CheckReading|null): CheckedReturn;
}>;
export type ReturnPlan = Readonly<{kind: 'ready'; pointer: ClaimPointer|null}> | CheckPlan;

const CHECK_SPAN_MS = 1200;
const MIN_BITS = .04;
const MISSING_PRIOR = .12;

function visible(pointer: ClaimPointer|null, offered: readonly ClaimPointer[]): ClaimPointer|null {
  if (!pointer || !offered.some(p => samePointer(p, pointer))) return null;
  return {ref: {...pointer.ref}, itemId: pointer.itemId, sourceKey: pointer.sourceKey};
}
function leader(candidates: readonly CandidateEvidence[], measure: (e: CandidateEvidence) => number, gap: number) {
  const sorted = candidates.map(item => ({pointer: item.pointer, score: measure(item)})).sort((a,b) => b.score-a.score);
  const [first, second] = sorted;
  return first && (!second || first.score-second.score > gap) ? first.pointer : null;
}
// Two unfinished activities can point to the same journal claim. Its repeated appearance provides no independent evidence.
function uniqueSources(items: CandidateEvidence[]): CandidateEvidence[] {
  const sources: CandidateEvidence[] = [];
  for (const item of items) {
    const index = sources.findIndex(source => samePointer(source.pointer,item.pointer));
    const previous = sources[index];
    if (!previous) sources.push(item);
    else if (item.cue > previous.cue || (item.cue === previous.cue && item.markedAt > previous.markedAt))
      sources[index] = item;
  }
  return sources;
}

function featureRows(features: readonly CheckFeature[], candidates: readonly CandidateEvidence[]) {
  const rows: {id: string; rates: number[]}[] = [];
  const ids = new Set<string>();
  for (const feature of features) {
    if (!feature.id || ids.has(feature.id)) throw Error('feature identity must be unique');
    ids.add(feature.id);
    const rates: number[] = [];
    for (const candidate of candidates) {
      const matching = feature.positive.filter(entry => samePointer(entry.pointer, candidate.pointer));
      if (matching.length !== 1) break;
      rates.push(matching[0]!.probability);
    }
    if (rates.length !== candidates.length) continue;
    rates.push(feature.noMatchPositive);
    if (!rates.every(p => Number.isFinite(p) && p >= 0 && p <= 1)) throw Error('invalid observation likelihood');
    rows.push({id: feature.id, rates});
  }
  return rows;
}

/** The source owner supplies the detector's calibrated operating point or a declared research assumption.
 * Proposing a check spends no evidence. Only its new, in-window answer can update the original alternatives. */
export function planReturn(memory: PendingEpisodes, query: ReturnQuery, policy: CheckPolicy = 'information'): ReturnPlan {
  if (!Number.isFinite(query.at) || !query.id) throw Error('invalid query clock or identity');
  const {id, at} = query;
  const cues = [...query.cues], situation = [...query.situation];
  const candidates = uniqueSources(memory.candidateEvidence(cues, situation, at));
  const direct = leader(candidates, e => e.cue+.015*e.recency, TIE_MARGIN);
  const weakDirect = leader(candidates, e => e.cue, 1e-9);
  const scene = leader(candidates, e => .25*e.situation, TIE_MARGIN);
  const contextual = leader(candidates, e => e.cue+.25*e.situation+.015*e.recency, TIE_MARGIN);
  const supported = weakDirect && contextual && samePointer(weakDirect, contextual) ? contextual : null;
  const initiallyOffered = candidates.filter(item => query.offered.some(p => samePointer(p,item.pointer))).map(item => item.pointer);
  const fallback = visible(direct ?? supported, initiallyOffered);
  const ready: ReturnPlan = {kind:'ready', pointer:fallback};
  const conflict = direct !== null && scene !== null && !samePointer(direct,scene);
  if (policy === 'passive' || initiallyOffered.length === 0 || (direct && !conflict)) return ready;

  const rows = featureRows(query.features, candidates);
  const scaled = candidates.map(e => Math.exp(4 * e.cue));
  const sum = scaled.reduce((a,b) => a+b, 0);
  const prior = [...scaled.map(value => (1-MISSING_PRIOR)*value/sum), MISSING_PRIOR];
  const question = proposeInspection(prior, rows.map(row => row.rates), MIN_BITS);
  if (!question) return ready;
  const feature = rows[policy === 'fixed' ? 0 : question.action]!;
  const deadline = at + CHECK_SPAN_MS;
  let settled = false;
  return {kind:'inspect', request:id, feature:feature.id, deadline,
    finish(now, offeredNow, reading) {
      if (settled) return {pointer:null, usedReading:false};
      settled = true;
      if (!Number.isFinite(now) || now < at || now > deadline) return {pointer:null, usedReading:false};
      const current = uniqueSources(memory.candidateEvidence(cues, situation, now));
      // A correction/closure while looking cannot lend an old measurement to a different source.
      if (current.length !== candidates.length || !candidates.every(previous =>
        current.some(item => samePointer(item.pointer,previous.pointer) && item.markedAt === previous.markedAt)))
        return {pointer:null, usedReading:false};
      const backed = visible(fallback, offeredNow);
      if (!reading || reading.request !== id || reading.feature !== feature.id ||
          !Number.isFinite(reading.measuredAt) || !Number.isFinite(reading.receivedAt) ||
          reading.measuredAt < at || reading.measuredAt > reading.receivedAt ||
          reading.receivedAt > now || now >= deadline || typeof reading.positive !== 'boolean')
        return {pointer:backed, usedReading:false};
      const mass = prior.map((value,i) => value * (reading.positive ? feature.rates[i]! : 1-feature.rates[i]!));
      const total = mass.reduce((a,b) => a+b, 0);
      if (total === 0) return {pointer:null, usedReading:true};
      const ranked = mass.map((value,index) => ({index,p:value/total})).sort((a,b) => b.p-a.p);
      const best = ranked[0]!, runnerUp = ranked[1]!;
      const picked = candidates[best.index]?.pointer ?? null;
      if (best.p >= .75 && best.p-runnerUp.p >= .20) {
        return {pointer:visible(visible(picked, initiallyOffered), offeredNow), usedReading:true};
      }
      // A weak reading may corroborate the direct choice; it cannot silently promote the runner-up.
      return {pointer:backed && picked && samePointer(picked,backed) ? backed : null, usedReading:true};
    }
  };
}
