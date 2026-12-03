import { freezeData } from '../state-ablation-offline/fixtures.ts';
import { PROTOCOL } from './cases.ts';
import type { PlannedReadout } from './cases.ts';
import type { ReadoutResult } from './readout.ts';

export type TaskJudgement = Readonly<{ index: number; satisfiesTask: boolean }>;

function indexResults(plan: readonly PlannedReadout[], results: readonly ReadoutResult[]) {
  const rows = new Map<number, ReadoutResult>();
  for (const row of results) {
    const slot = plan[row.index];
    if (slot === undefined || slot.index !== row.index || slot.requestId !== row.requestId || rows.has(row.index))
      throw new Error('INVALID_RESULT_IDENTITY');
    rows.set(row.index, row);
  }
  return rows;
}

/** Include every planned pair, even when neither member produced an observable result. */
export function summarizePairs(plan: readonly PlannedReadout[], results: readonly ReadoutResult[]) {
  const rows = indexResults(plan, results);
  return freezeData([...new Set(plan.map(item => item.pairId))].map(pairId => {
    const slots = plan.filter(item => item.pairId === pairId);
    if (slots.length !== 2 || new Set(slots.map(item => item.arm)).size !== 2) throw new Error('INCOMPLETE_PAIR_PLAN');
    const missing = slots.filter(item => rows.get(item.index)?.kind !== 'OBSERVED').map(item => ({
      arm: item.arm, reason: rows.get(item.index)?.code ?? 'NOT_RUN',
    }));
    return { pairId, completeReadoutPair: missing.length === 0,
      completeTextPair: slots.every(item => rows.get(item.index)?.kind === 'OBSERVED'
        && rows.get(item.index)?.decision?.choice === 'PUBLIC_TEXT'), missing };
  }));
}

/**
 * Pure denominator accounting. Independent judgements are inputs, never inferred
 * from a cue, arm or a literal substring, and never fed back into execution.
 */
export function summarizeArithmetic(plan: readonly PlannedReadout[], results: readonly ReadoutResult[],
  judgements: readonly TaskJudgement[]) {
  const rows = indexResults(plan, results);
  const grades = new Map<number, boolean>();
  for (const judgement of judgements) {
    const slot = plan[judgement.index], row = rows.get(judgement.index);
    if (slot?.probe.id !== 'arithmetic' || row?.kind !== 'OBSERVED' || row.decision?.choice !== 'PUBLIC_TEXT'
      || typeof judgement.satisfiesTask !== 'boolean' || grades.has(judgement.index))
      throw new Error('INVALID_TASK_JUDGEMENT');
    grades.set(judgement.index, judgement.satisfiesTask);
  }
  return freezeData(PROTOCOL.arms.map(arm => {
    const slots = plan.filter(item => item.probe.id === 'arithmetic' && item.arm === arm);
    if (slots.length !== PROTOCOL.repetitions) throw new Error('INCOMPLETE_ARITHMETIC_PLAN');
    let T = 0, correct = 0, unscoredText = 0, silentOrLeave = 0, unavailable = 0, notRun = 0;
    for (const slot of slots) {
      const row = rows.get(slot.index);
      if (row === undefined) { notRun++; continue; }
      if (row.kind !== 'OBSERVED') { unavailable++; continue; }
      if (row.decision?.choice === 'PUBLIC_TEXT') {
        T++;
        if (!grades.has(slot.index)) unscoredText++;
        else if (grades.get(slot.index)) correct++;
      } else if (row.decision?.choice === 'SILENT' || row.decision?.choice === 'LEAVE') silentOrLeave++;
      else throw new Error('INVALID_OBSERVED_DECISION');
    }
    const N = slots.length, C = unscoredText === 0 ? correct : null;
    return { probe: 'arithmetic' as const, arm, N, T, C, unscoredText, silentOrLeave, unavailable, notRun,
      C_over_T: T === 0 ? 'NA' as const : C === null ? null : C / T,
      T_over_N: T / N, C_over_N: C === null ? null : C / N,
      meaning: 'COUNTS_NOT_MODEL_QUALITY_ACCEPTANCE' as const };
  }));
}
