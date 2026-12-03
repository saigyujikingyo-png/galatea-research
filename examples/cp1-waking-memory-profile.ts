/** Trusted local operator composition for createSubjectBindings. Keep this module out of edge messages. */
import type { Cp1LocalBindings, Cp1LocalBindingsConfig, Cp1PerceptualMemory } from '../src/cp1-local-bindings.ts';
import type { PerceptualDayMemory } from '../src/perceptual-day-memory.ts';
import type { PerceptualMemoryCandidate } from '../src/perceptual-memory-formation.ts';
import { captureToolRecordRef } from '../src/memory-trace.ts';
import type { ToolRecordRef } from '../src/memory-trace.ts';
import type { SourceRef } from '../src/contracts.ts';
import type { WorkingStateRole } from '../src/private-working-state.ts';
import { canonical, copyJson, fields, integer, oneOf } from '../src/wf1-json.ts';

type Claim = ReturnType<PerceptualDayMemory['page']>['entries'][number]['claims'][number];
export type WakingMemoryCandidate = Readonly<Pick<Claim, 'ref' | 'itemId' | 'statement' | 'basis' | 'qualification'> & { record: ToolRecordRef }>;
export type WakingMemorySelection = Readonly<{ record: ToolRecordRef; itemId: number; role: WorkingStateRole }>;
export type WakingMemoryOptions = Readonly<{ day: 'today' | 'yesterday'; maxPages?: number;
  choose(candidates: readonly WakingMemoryCandidate[]): WakingMemorySelection | null }>;
type Observation = Readonly<{ utcDay: string; pages: number; inspected: number; citedCandidatesSeen: number;
  hostUse: 'NOT_OBSERVED' }>;
export type WakingMemoryCarry = Observation & (Readonly<{ status: 'EMPTY' | 'NOT_SELECTED' | 'PAGE_LIMIT' }>
  | Readonly<{ status: 'BOUND'; ref: Readonly<SourceRef>; itemId: number; role: WorkingStateRole }>);
type Approval = Omit<Parameters<Cp1PerceptualMemory['approve']>[0], 'candidateSha256'>;
type Review = (candidate: PerceptualMemoryCandidate) => Approval | null | Promise<Approval | null>;

function refuse(code: string): never { throw new Error('WAKING_MEMORY_' + code); }

function captureWakingSelection(value: unknown): WakingMemorySelection {
  const data = fields(copyJson(value), ['record', 'itemId', 'role']);
  return Object.freeze({ record: captureToolRecordRef(data.record), itemId: integer(data.itemId, 0, 15),
    role: oneOf(data.role, ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const) });
}

/** Match a previously chosen journal item against each freshly offered page at startup. */
export function chooseWakingMemoryItem(selection: WakingMemorySelection): WakingMemoryOptions['choose'] {
  const chosen = captureWakingSelection(selection), key = canonical(chosen.record);
  return candidates => candidates.some(item => item.itemId === chosen.itemId && canonical(item.record) === key) ? chosen : null;
}

/** Set the profile before constructing the ordinary Host. All authorizations, ports and configured demand survive. */
export function withWakingMemory<T extends Cp1LocalBindingsConfig>(config: T) {
  const memory = config.perceptualMemory;
  if (!memory || memory.permissions.recall !== true) refuse('RECALL_GRANT_REQUIRED');
  const feeling = config.cognition?.memoryFeeling ?? { mode: 'categorical' as const, demand: 0 };
  return { ...config, perceptualMemory: { ...memory, dayRecall: memory.dayRecall ?? {} },
    cognition: { ...config.cognition, memoryFeeling: { ...feeling, sourceMonitoring: true as const } } };
}

/** After CP1 opens, offer cited items to the local policy in journal order, up to eight records per page.
 * Returning null continues to the next page. Only the original Host can select RECALL and use a result. */
export function openWakingMemory(bindings: Pick<Cp1LocalBindings, 'perceptualMemory'>, options: WakingMemoryOptions) {
  const capability = bindings.perceptualMemory, day = capability?.dayRecall;
  if (!capability || !day) refuse('DAY_PORT_REQUIRED');
  const config = fields(options, ['day', 'choose'], ['maxPages']);
  const requestedDay = oneOf(config.day, ['today', 'yesterday'] as const), maxPages = integer(config.maxPages === undefined ? 8 : config.maxPages, 1, 32);
  if (typeof config.choose !== 'function') refuse('LOCAL_CHOICE_REQUIRED');
  const choose = config.choose as WakingMemoryOptions['choose'];

  function selectDay(): WakingMemoryCarry {
    let utcDay: string = requestedDay, inspected = 0, citedCandidatesSeen = 0;
    let cursor: ReturnType<PerceptualDayMemory['page']>['next'] = null;
    for (let pages = 1; ; pages++) {
      const page = day!.page({ day: utcDay, limit: 8, ...(cursor === null ? {} : { cursor }) });
      utcDay = page.utcDay; inspected += page.inspected;
      const candidates: WakingMemoryCandidate[] = [];
      for (const entry of page.entries) for (const claim of entry.claims) {
        if (claim.sourceUse === 'CITED_TURN') candidates.push(Object.freeze({ record: entry.record, ref: claim.ref,
          itemId: claim.itemId, statement: claim.statement, basis: claim.basis, qualification: claim.qualification }));
      }
      citedCandidatesSeen += candidates.length;
      const observation = { utcDay, pages, inspected, citedCandidatesSeen, hostUse: 'NOT_OBSERVED' as const };
      const selected = candidates.length === 0 ? null : choose(Object.freeze(candidates));
      if (selected !== null) {
        const { record, itemId, role } = captureWakingSelection(selected);
        if (!candidates.some(item => item.itemId === itemId && canonical(item.record) === canonical(record))) refuse('NOT_OFFERED');
        const bound = day!.bind({ record, itemId, role });
        return Object.freeze({ ...observation, status: 'BOUND', ref: bound.slots[role]!, itemId, role });
      }
      cursor = page.next;
      if (cursor === null) return Object.freeze({ ...observation, status: citedCandidatesSeen === 0 ? 'EMPTY' : 'NOT_SELECTED' });
      if (pages === maxPages) return Object.freeze({ ...observation, status: 'PAGE_LIMIT' });
    }
  }

  async function formAndApprove(input: Parameters<Cp1PerceptualMemory['form']>[0], review: Review) {
    if (typeof review !== 'function') refuse('LOCAL_APPROVAL_REQUIRED');
    const candidate = await capability!.form(input);
    if (candidate.status === 'INCOMPLETE') return candidate;
    const { candidateSha256 } = candidate;
    try {
      const decision = await review(candidate);
      if (decision === null) {
        capability!.discard({ candidateSha256 });
        return Object.freeze({ status: 'DECLINED' as const, candidateSha256 });
      }
      const approval = fields(copyJson(decision), ['itemIds', 'invalidations']);
      const receipt = capability!.approve({ candidateSha256, itemIds: approval.itemIds as Approval['itemIds'],
        invalidations: approval.invalidations as Approval['invalidations'] });
      return 'status' in receipt ? receipt : Object.freeze({ status: 'APPLIED' as const, receipt });
    } catch (error) {
      // Release only this candidate's RAM slot. Native approve may already have consumed it. Never repeat it.
      try { capability!.discard({ candidateSha256 }); } catch { /* original error and original once outcome stand */ }
      throw error;
    }
  }
  return Object.freeze({ carry: selectDay(), formAndApprove });
}
