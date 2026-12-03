/** Trusted CP1 daytime formation from distinct sources covered by completed native opportunities. */
import type { Cp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { CognitiveCycleResult, CognitiveOpportunityV2 } from '../src/live-choice-host.ts';
import type { FormationLanguage } from '../src/memory-formation.ts';
import { captureToolRecordRef } from '../src/memory-trace.ts';
import type { ToolRecordRef } from '../src/memory-trace.ts';
import { readNativePerceptualCommit, readPerceptualDaySources } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualDriverObservation } from '../src/perceptual-driver.ts';
import type { PerceptualMemoryCandidate } from '../src/perceptual-memory-formation.ts';
import type { WorkingStateRole } from '../src/private-working-state.ts';
import { canonical, copyJson, fields, integer, oneOf } from '../src/wf1-json.ts';
import { openWakingMemory } from './cp1-waking-memory-profile.ts';

export type WakingTurnMemoryPolicy = Readonly<{
  /** Maximum explicitly selected sources for this session, including declined and failed attempts. Default one. */
  maxFormations?: number;
  choose(sources: readonly ToolRecordRef[]): Readonly<{ record: ToolRecordRef; language: FormationLanguage }> | null;
  review(candidate: PerceptualMemoryCandidate): Readonly<{ itemId: number; role?: WorkingStateRole }> | null
    | Promise<Readonly<{ itemId: number; role?: WorkingStateRole }> | null>;
}>;
const installed = new WeakSet<PerceptualCycle>();
type Phase = 'ARMED' | 'FORMING' | 'DECLINED' | 'INCOMPLETE' | 'NO_CHANGE' | 'APPLIED' | 'UNKNOWN' | 'UNAVAILABLE' | 'CLOSED_BEFORE_APPROVAL' | 'REVIEW_FAILED';
export type WakingTurnMemoryStatus = Readonly<{ phase: Phase; closed: boolean; historyIndex: number | null;
  itemId: number | null; binding: 'NONE' | 'BOUND' | 'UNAVAILABLE'; skippedUncertain: number; skippedOverCapacity: number;
  attemptedFormations: number; appliedFormations: number; skippedBusy: number }>;

function refuse(code: string): never { throw new Error('WAKING_TURN_MEMORY_' + code); }

/** Pass the returned bindings to createPerceptualDriver. Real Host commits and journal ordinals identify
 * coverage. Only the local policy can select a source or raise the one-source default. */
export function withWakingTurnMemory(bindings: Cp1LocalBindings, policy: WakingTurnMemoryPolicy) {
  if (bindings.observationVersion !== 'V2') refuse('NATIVE_COVERS_REQUIRED');
  const callbacks = fields(policy, ['choose', 'review'], ['maxFormations']);
  const maxFormations = integer(callbacks.maxFormations === undefined ? 1 : callbacks.maxFormations, 1);
  if (typeof callbacks.choose !== 'function' || typeof callbacks.review !== 'function') refuse('LOCAL_POLICY_REQUIRED');
  const choose = policy.choose, review = policy.review, cycle = bindings.perception;
  if (installed.has(cycle)) refuse('ALREADY_INSTALLED');
  const { formAndApprove } = openWakingMemory(bindings, { day: 'today', maxPages: 1, choose: () => null });
  const day = bindings.perceptualMemory!.dayRecall!;
  const controller = new AbortController();
  let phase: Phase = 'ARMED', closed = false, selecting = false, historyIndex: number | null = null, itemId: number | null = null;
  let binding: WakingTurnMemoryStatus['binding'] = 'NONE', skippedUncertain = 0, skippedOverCapacity = 0;
  let attemptedFormations = 0, appliedFormations = 0, skippedBusy = 0;
  let work = Promise.resolve();
  // An empty time interval captures the current append watermark without enumerating prior history.
  const tail = () => readPerceptualDaySources(cycle, { fromMs: 0, untilMs: 0, afterSequence: 0, throughSequence: null, limit: 1 }).throughSequence;
  let afterSequence = tail(), coveredHistoryEnd = 0;

  function cover(result: CognitiveCycleResult, root: string, call: CognitiveOpportunityV2['call']) {
    const diagnostic = result.observation?.diagnostic, opportunity = diagnostic?.opportunity;
    if (result.kind !== 'SELECTED' || result.observation?.execution.status === 'UNKNOWN' || diagnostic?.status !== 'AVAILABLE'
      || diagnostic.rawBinding !== 'BOUND' || diagnostic.raw?.settlement !== 'OBSERVED' || diagnostic.physicalPendingAtHostReturn !== false
      || !opportunity?.covers || opportunity.root !== root || opportunity.call !== call || opportunity.request !== diagnostic.requestId
      || (call === 'ROOT' && opportunity.request !== root)) return null;
    const native = readNativePerceptualCommit(cycle.port, opportunity.request);
    return native && native.cycle === opportunity.cycle && canonical(native.covers) === canonical(opportunity.covers)
      ? native.covers.history : null;
  }

  async function form(requestId: string, source: ToolRecordRef, language: FormationLanguage) {
    if (closed) { phase = 'CLOSED_BEFORE_APPROVAL'; return; }
    let selectedRole: WorkingStateRole | undefined, reviewed = false, approvalRequested = false;
    try {
      const result = await formAndApprove({ historyIndex: source.historyIndex, requestId: requestId + '-memory', language,
        date: new Date(source.receivedAtMs).toISOString().slice(0, 10), targetSourceRefs: [], signal: controller.signal }, async candidate => {
        reviewed = true;
        if (closed || canonical(candidate.record) !== canonical(source)) return null;
        const decision = await review(candidate);
        if (decision === null || closed) return null;
        const choice = fields(copyJson(decision), ['itemId'], ['role']), id = integer(choice.itemId, 0, 15);
        if (!candidate.memories.some(item => item.itemId === id && item.eligibility === 'ELIGIBLE')) refuse('ITEM_NOT_ELIGIBLE');
        selectedRole = choice.role === undefined ? undefined : oneOf(choice.role, ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const);
        itemId = id; approvalRequested = true;
        return { itemIds: [id], invalidations: [] };
      });
      if (result.status === 'APPLIED') {
        appliedFormations++;
        if (selectedRole !== undefined && itemId !== null) {
          binding = 'UNAVAILABLE';
          // Publication already committed. A failed role binding cannot erase or reissue it.
          if (!closed) {
            try { day.bind({ record: source, itemId, role: selectedRole }); binding = 'BOUND'; }
            catch { /* The published item is durable even if its role is unavailable. */ }
          }
        }
      }
      phase = result.status === 'DECLINED' && closed ? 'CLOSED_BEFORE_APPROVAL' : result.status;
    } catch {
      phase = reviewed && !approvalRequested ? (closed ? 'CLOSED_BEFORE_APPROVAL' : 'REVIEW_FAILED') : 'UNKNOWN';
    }
  }

  function completed(event: Extract<PerceptualDriverObservation, { phase: 'HOST_RETURN' }>, busy: boolean) {
    const first = cover(event.result, event.requestId, 'ROOT'), read = event.result.readContinuation, think = event.result.thinkContinuation;
    const child = read?.result ?? think?.result;
    const second = child ? cover(child, event.requestId, read?.result ? 'READ' : 'THINK') : null;
    if (!first || (read && ['UNKNOWN', 'INTERRUPTED'].includes(read.status))
      || (child && (!second || first[1] !== second[0]))) {
      skippedUncertain++; afterSequence = tail(); return;
    }
    const end = second?.[1] ?? first[1], start = Math.max(first[0], coveredHistoryEnd);
    if (end <= start) return;
    // A repeated or overlapping native cut cannot offer another page, including after a busy or over-capacity cut.
    coveredHistoryEnd = end;
    const range = { fromMs: 0, untilMs: Number.MAX_SAFE_INTEGER };
    const page = readPerceptualDaySources(cycle, { ...range, afterSequence, throughSequence: null, limit: 9 });
    const covered = page.rows.filter(row => row.historyIndex < end);
    if (covered.length > 8) {
      skippedOverCapacity++;
      let last = covered[8]!;
      // Advance through this rejected native cut only. A later hearing may already be in the same journal snapshot.
      while (last.historyIndex + 1 < end) {
        const more = readPerceptualDaySources(cycle, { ...range, afterSequence: last.sequence,
          throughSequence: page.throughSequence, limit: Math.min(9, end - last.historyIndex - 1) });
        const next = more.rows.filter(row => row.historyIndex < end).at(-1);
        if (!next) break;
        last = next;
      }
      afterSequence = last.sequence;
      return;
    }
    // Records admitted during a still-running Host call can already be in this journal. Leave them for their own cut.
    afterSequence = covered.length === page.rows.length ? page.throughSequence : covered.at(-1)?.sequence ?? afterSequence;
    const now = Date.now(), sources = covered.flatMap(row => {
      const source = row.record;
      if (!source || row.historyIndex < start || (source.percept !== 'heard' && source.percept !== 'read')
        || row.outcome === 'reported_late' || source.receivedAtMs > now || (source.observedAtMs !== null && source.observedAtMs > now)) return [];
      return [source];
    });
    if (sources.length === 0) return;
    // The covered journal cursor has already advanced. An opportunity missed while occupied is never queued.
    if (busy) { skippedBusy++; return; }
    const decision = choose(Object.freeze(sources));
    if (decision === null || closed) return;
    const selected = fields(copyJson(decision), ['record', 'language']), source = captureToolRecordRef(selected.record);
    const language = oneOf(selected.language, ['zh', 'en', 'ja', 'mixed'] as const);
    if (!sources.some(offered => canonical(offered) === canonical(source))) refuse('SOURCE_NOT_OFFERED');
    attemptedFormations++;
    historyIndex = source.historyIndex; itemId = null; binding = 'NONE'; phase = 'FORMING';
    // Publish the idle handle before a native port or review can synchronously call back or close this session.
    work = Promise.resolve().then(() => form(event.requestId, source, language));
  }
  function observe(event: PerceptualDriverObservation) {
    try { bindings.observe?.(event); } finally {
      const settled = phase === 'ARMED' || phase === 'APPLIED' || phase === 'DECLINED' || phase === 'NO_CHANGE';
      if (!closed && attemptedFormations < maxFormations && (settled || phase === 'FORMING')
        && (event.phase === 'HOST_RETURN' || event.phase === 'DRIVER_ERROR')) {
        const alreadySelecting = selecting, busy = alreadySelecting || phase === 'FORMING';
        selecting = true;
        try {
          if (event.phase === 'DRIVER_ERROR') { skippedUncertain++; afterSequence = tail(); }
          else completed(event, busy);
        } catch {
          if (busy) skippedUncertain++;
          else { phase = 'UNAVAILABLE'; historyIndex = null; itemId = null; binding = 'NONE'; }
        } finally { selecting = alreadySelecting; }
      }
    }
  }
  function close() { if (!closed) { closed = true; controller.abort(); } return bindings.close(); }
  // Preserve live Host/sleep getters and the original perception capability. Only the observer and close are wrapped.
  const decorated: Cp1LocalBindings = Object.freeze(Object.create(Object.getPrototypeOf(bindings), {
    ...Object.getOwnPropertyDescriptors(bindings), observe: { value: observe, enumerable: true }, close: { value: close, enumerable: true },
  }));
  installed.add(cycle);
  return Object.freeze({ bindings: decorated, idle: () => work,
    status: (): WakingTurnMemoryStatus => Object.freeze({ phase, closed, historyIndex, itemId, binding, skippedUncertain, skippedOverCapacity,
      attemptedFormations, appliedFormations, skippedBusy }) });
}
