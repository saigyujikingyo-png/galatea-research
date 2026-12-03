/** Original V5 input wiring, with an explicit opt-in subject sleep opportunity timer. */
import { bindConditionalFirstClause } from './conditional-first-clause.ts';
import type { ConditionalFirstClause } from './conditional-first-clause.ts';
import { randomUUID } from 'node:crypto';
import type { SubjectSleep } from './sleep-autonomy.ts';
import type { LinkProbe } from './edge-percept-contract.ts';
import { bindVisualRootPublication } from './live-choice-host.ts';
import type { CognitiveCycleResult, CognitiveOpportunityV2, HostMonotonicInterval, VisualRootPublication } from './live-choice-host.ts';
import { processClock } from './passive-time.ts';
import type { PerceptualCycle } from './perceptual-cycle.ts';
import { PublishedMemoryLiveChoiceHostError } from './published-memory-live-choice-host.ts';
import type { WorkingStateSelection } from './private-working-state.ts';
import { readDirectedHearing } from './sensory-ingress.ts';
import type { IngressResult } from './sensory-ingress.ts';
import type { TextInstance } from './text-instance-launcher.ts';

/** Constructed by the trusted local composition, never decoded from an edge message.
 * The same perception.port must already be bound to host.cognitiveCycle.perception.
 * close stops the original Host/launcher and its locally owned resources; it must not
 * wait for an uncooperative model's physical settlement or release its held resources. */
export type PerceptualDriverBindings = Readonly<Pick<PerceptualCycle, 'observeTaskFeedback' | 'currentTaskGoal'> & {
  perception: PerceptualCycle;
  host: Pick<TextInstance, 'considerCognitive'>;
  /** Same trusted assembly's successor after confirmed native run activation. */
  currentHost?(): Pick<TextInstance, 'considerCognitive'>;
  sleep?: SubjectSleep;
  afterSleepTick?(): void;
  select(): WorkingStateSelection;
  close(): void | Promise<unknown>;
  observationVersion?: 'V2';
  /** Trusted post-ingress Body integration; runs after the original journal transaction. */
  afterReceive?(result: IngressResult): void;
  /** Disposable advisory computation. Never a second sensory ingress or action owner. */
  auditoryPreparation?: Readonly<{
    advisory(record: unknown, beginConditional?: (turn: ConditionalFirstClause) => boolean): void;
    afterReceive(result: IngressResult, record: unknown): void;
    readonly firstReply?: true;
    interrupt(requestId?: string, triggers?: readonly NonNullable<IngressResult['trigger']>[]): void;
    close(): void;
  }>;
  /** Trusted local engineering observer, not an edge capability or another result owner.
   * The native result may contain private diagnostics; consumers must project explicit fields. */
  observe?(event: PerceptualDriverObservation): void;
}>;
export type PerceptualDriverError = Readonly<{
  requestId: string | null;
  code: 'SELECTION_FAILED' | 'CONSIDER_FAILED' | 'RESULT_FAILED' | 'RECEIVE_FAILED' | 'CLOSE_FAILED';
}>;
export type PerceptualOpportunityV2 = CognitiveOpportunityV2 & Readonly<{
  triggers: readonly NonNullable<IngressResult['trigger']>[];
}>;
export type PerceptualDriverTimingV2 = Readonly<{ clock: 'PROCESS_MONOTONIC_MS';
  startedAtMs: number; returnedAtMs: number; select: HostMonotonicInterval | null }>;
type DriverObservationV2 = Readonly<{ opportunity?: PerceptualOpportunityV2; timing?: PerceptualDriverTimingV2 }>;
export type PerceptualDriverObservation = (Readonly<{ phase: 'BEFORE_SELECT' | 'BEFORE_CONSIDER' | 'SELECTION_BUSY'; requestId: string }>
  | Readonly<{ phase: 'HOST_RETURN'; requestId: string; result: CognitiveCycleResult }>
  | Readonly<{ phase: 'DRIVER_ERROR'; requestId: string | null; code: PerceptualDriverError['code'] }>) & DriverObservationV2;
export type PerceptualDriverOptions = Readonly<{
  onResult?(requestId: string, result: CognitiveCycleResult): void;
  onError?(error: PerceptualDriverError): void;
}>;
export type PerceptualDriver = Readonly<Pick<PerceptualCycle, 'observeTaskFeedback' | 'currentTaskGoal'> & {
  receive(record: unknown): IngressResult;
  advisory(record: unknown): void;
  probe(): LinkProbe;
  /** Waits for scheduled and active Host calls to return. This is not physical model settlement. */
  idle(): Promise<void>;
  /** Immediately fences new calls and drops the RAM follow-up bit. Does not await idle(). */
  close(): Promise<void>;
}>;

export function createPerceptualDriver(bindings: PerceptualDriverBindings,
  options: PerceptualDriverOptions = {}): PerceptualDriver {
  if (bindings.observationVersion !== undefined && bindings.observationVersion !== 'V2') throw new Error('DRIVER_OBSERVATION_VERSION');
  const version2 = bindings.observationVersion === 'V2';
  const perception = bindings.perception, host = bindings.host;
  const receive = perception.receive.bind(perception), probe = perception.probe.bind(perception);
  const closePerception = perception.close.bind(perception), originalConsider = host.considerCognitive.bind(host);
  const currentHost = bindings.currentHost?.bind(bindings), sleep = bindings.sleep;
  const consider: typeof originalConsider = input => currentHost === undefined ? originalConsider(input) : currentHost().considerCognitive(input);
  const select = bindings.select.bind(bindings), closeBindings = bindings.close.bind(bindings);
  const observer = bindings.observe?.bind(bindings);
  const selectionBusy = Symbol('selection busy');
  const observeTaskFeedback = bindings.observeTaskFeedback?.bind(bindings), currentTaskGoal = bindings.currentTaskGoal?.bind(bindings);
  if ((observeTaskFeedback === undefined) !== (currentTaskGoal === undefined)) throw new Error('DRIVER_TASK_FEEDBACK_CONFIG');
  const afterSleepTick = bindings.afterSleepTick?.bind(bindings);
  const sleeping = () => { const view = sleep?.snapshot();
    return view !== undefined && (view.v2 === undefined ? view.night !== null : view.v2.episode !== null); };
  const onResult = options.onResult, onError = options.onError;
  let closed = false, busy = false, scheduled = false, pending = false;
  type Trigger = { trace: NonNullable<IngressResult['trigger']>; retainOnBusy: boolean };
  let pendingTriggers: Trigger[] = [], heldHearing: Trigger[] = [];
  let pendingVisualOnly = true, pendingHearingOnly = true;
  let activeVisual: VisualRootPublication | null = null, unsettledVisual: VisualRootPublication | null = null;
  let unsubscribeRelease: (() => void) | null = null;
  let early: ConditionalFirstClause | null = null;
  let closing: Promise<void> | null = null;
  const idleWaiters = new Set<() => void>();
  const sleepTimer = sleep === undefined ? undefined : setInterval(() => {
    if (closed) return;
    try { if (sleep.tick()) { pending = true; pendingVisualOnly = false; pendingHearingOnly = false; } afterSleepTick?.(); schedule(); }
    catch { report('CONSIDER_FAILED', null); void close(); }
  }, sleep.intervalMs);
  sleepTimer?.unref();

  function observe(event: PerceptualDriverObservation): void {
    try { observer?.(Object.freeze(event)); } catch { /* Logging cannot retry, replace a Promise or change a result. */ }
  }

  function advisoryCall(action: (owner: NonNullable<PerceptualDriverBindings['auditoryPreparation']>) => void): void {
    const owner = bindings.auditoryPreparation;
    if (owner === undefined) return;
    try { action(owner); } catch { try { owner.close(); } catch { /* Optional preparation cannot replace formal ingress. */ } }
  }

  function notifyIdle(): void {
    if (busy || scheduled || pending) return;
    for (const resolve of idleWaiters) resolve();
    idleWaiters.clear();
  }
  function report(code: PerceptualDriverError['code'], requestId: string | null, details: DriverObservationV2 = {}): void {
    observe({ phase: 'DRIVER_ERROR', requestId, code, ...details });
    // An observer cannot cause another model request or undo a consumed request.
    try { onError?.(Object.freeze({ requestId, code })); } catch { /* fixed local error only */ }
  }
  function close(): Promise<void> {
    if (closing !== null) return closing;
    closed = true; early?.cancel(); pending = false; pendingTriggers = []; heldHearing = []; unsettledVisual = null;
    unsubscribeRelease?.(); unsubscribeRelease = null;
    if (sleepTimer !== undefined) clearInterval(sleepTimer);
    // Set the promise before invoking local close callbacks, which may re-enter close.
    let resolveClose!: () => void;
    closing = new Promise<void>(resolve => { resolveClose = resolve; });
    advisoryCall(owner => owner.close());
    // The original no-sleep path resolves READ as UNKNOWN immediately. An active
    // Night must retain its measured Body owner until settlement/wake; the CP1
    // close then closes that same perception with the other local resources.
    if (sleep === undefined) try { closePerception(); } catch { report('CLOSE_FAILED', null); }
    try {
      void Promise.resolve(closeBindings()).then(() => {
        if (sleep !== undefined) try { closePerception(); } catch { report('CLOSE_FAILED', null); }
        resolveClose();
      }, () => { report('CLOSE_FAILED', null); resolveClose(); });
    } catch { report('CLOSE_FAILED', null); resolveClose(); }
    notifyIdle();
    return closing;
  }
  function schedule(): void {
    if (closed || busy || scheduled || !pending || sleeping()) return;
    scheduled = true;
    queueMicrotask(() => {
      scheduled = false;
      if (closed || !pending) { notifyIdle(); return; }
      pending = false; busy = true;
      // A fresh admission or the exact released visual permit can make retained hearing runnable.
      const batch = heldHearing.concat(pendingTriggers);
      const pureVisual = pendingVisualOnly && heldHearing.length === 0;
      const hearingOnly = pendingHearingOnly;
      heldHearing = []; pendingTriggers = []; pendingVisualOnly = true; pendingHearingOnly = true;
      void run(batch, pureVisual, hearingOnly);
    });
  }
  async function run(batch: readonly Trigger[], pureVisual: boolean, hearingOnly: boolean, conditional?: ConditionalFirstClause): Promise<void> {
    const requestId = randomUUID();
    activeVisual = pureVisual ? { root: requestId, state: 'OPEN' } : null;
    let unbind: (() => void) | undefined;
    const triggers = Object.freeze(batch.map(entry => entry.trace));
    const holdIfBusy = () => {
      if (closed) return;
      heldHearing = batch.filter(entry => entry.retainOnBusy);
      const original = unsettledVisual;
      if (!heldHearing.length || unsubscribeRelease !== null || original?.afterLocalRawRelease === undefined) return;
      unsubscribeRelease = original.afterLocalRawRelease(localIdle => {
        unsubscribeRelease = null;
        if (closed || unsettledVisual !== original) return;
        unsettledVisual = null;
        if (localIdle && heldHearing.length) {
          pending = true; pendingVisualOnly = false;
          try { schedule(); } catch { report('CONSIDER_FAILED', null); void close(); }
        }
      });
    };
    const startedAtMs = version2 ? processClock() : null;
    let selected: HostMonotonicInterval | null = null;
    const opportunity: PerceptualOpportunityV2 = Object.freeze({ root: requestId, call: 'ROOT', request: requestId,
      cycle: null, covers: null, triggers });
    const details = (): DriverObservationV2 => startedAtMs === null ? {} : {
      opportunity, timing: Object.freeze({ clock: 'PROCESS_MONOTONIC_MS', startedAtMs,
        returnedAtMs: processClock(), select: selected }) };
    let stage: PerceptualDriverError['code'] = 'SELECTION_FAILED';
    try {
      if (!conditional) advisoryCall(owner => owner.interrupt(requestId, hearingOnly ? triggers : undefined));
      observe({ phase: 'BEFORE_SELECT', requestId, ...(version2 ? { opportunity } : {}) });
      if (closed) return;
      const selectStart = version2 ? processClock() : null;
      let selection: WorkingStateSelection | typeof selectionBusy;
      try { selection = select(); }
      catch (error) {
        if (!(error instanceof PublishedMemoryLiveChoiceHostError) || error.code !== 'BUSY') throw error;
        selection = selectionBusy;
      } finally {
        if (selectStart !== null) selected = Object.freeze({ startMs: selectStart, endMs: processClock() });
      }
      if (closed) return;
      if (selection === selectionBusy) {
        // The previous logical decision can finish while its original raw work still holds a permit.
        // Keep listening. This new opportunity has no selection, Host call or durable request.
        holdIfBusy();
        stage = 'RESULT_FAILED';
        observe({ phase: 'SELECTION_BUSY', requestId, ...details() });
        if (!closed) onResult?.(requestId, Object.freeze({ kind: 'NOT_STARTED', code: 'BUSY' }));
        return;
      }
      if (conditional && (!conditional.current() || !bindConditionalFirstClause(selection,requestId,conditional))) return;
      if (activeVisual !== null) unbind = bindVisualRootPublication(selection, activeVisual);
      stage = 'CONSIDER_FAILED';
      observe({ phase: 'BEFORE_CONSIDER', requestId, ...(version2 ? { opportunity } : {}) });
      if (closed) return;
      // The native V5 Host refuses even an explicit deferInput:false or inbox property.
      // Selection is a fresh original local capability, never supplied by the edge.
      const result = await consider(Object.freeze({ requestId, selection }));
      if (result.kind === 'NOT_STARTED' && result.code === 'BUSY') holdIfBusy();
      stage = 'RESULT_FAILED';
      const returned = details(), committed = version2 ? result.observation?.diagnostic?.opportunity : undefined;
      observe({ phase: 'HOST_RETURN', requestId, result, ...returned,
        ...(version2 ? { opportunity: Object.freeze({ ...opportunity,
          cycle: committed?.cycle ?? null, covers: committed?.covers ?? null,
          ...(conditional?.heard() && {triggers: Object.freeze([conditional.heard()!])}) }) } : {}) });
      if (!closed) { sleep?.afterResult(result); afterSleepTick?.(); onResult?.(requestId, result); }
    } catch {
      report(stage, requestId, details());
      void close();
    } finally {
      if (conditional) {
        conditional.cancel();
        await conditional.rawRelease(); // A redirected turn cannot start over a still-unsettled original raw operation.
        if (early===conditional) early=null;
      }
      if (!closed && activeVisual?.state !== 'COMMITTED' && activeVisual?.holdsLocalRaw?.()) unsettledVisual = activeVisual;
      unbind?.(); activeVisual = null; busy = false;
      // A permit release wakes already admitted hearing. READ/results never create a new
      // opportunity or replay an UNKNOWN request.
      schedule(); notifyIdle();
    }
  }
  return Object.freeze({
    ...(observeTaskFeedback === undefined ? {} : {
      // A trusted local observer supplies semantic outcomes. Observation alone never
      // creates an opportunity; the original next sensory/sleep opportunity consumes it.
      observeTaskFeedback(input: unknown) { if (closed) throw new Error('DRIVER_CLOSED'); return observeTaskFeedback(input); },
      currentTaskGoal() { if (closed) throw new Error('DRIVER_CLOSED'); return currentTaskGoal!(); },
    }),
    receive(record: unknown): IngressResult {
      if (closed) return Object.freeze({ outcome: 'REFUSED', code: 'DRIVER_CLOSED', salient: null });
      const hadPending = pending;
      let result: IngressResult, opportunity = false;
      try {
        result = receive(record);
        if (result.outcome === 'ADMITTED') {
          const hearing = readDirectedHearing(result);
          if (hearing !== undefined && unsettledVisual !== null && unsubscribeRelease === null && !unsettledVisual.holdsLocalRaw?.())
            unsettledVisual = null;
          const visual = activeVisual ?? unsettledVisual;
          if (hearing !== undefined && visual?.state === 'OPEN') visual.state = 'WITHDRAWN';
          if (result.salient === 'heard' || result.salient === 'arrival' || result.salient === 'visual') {
            opportunity = true; pending = true;
            if (result.salient !== 'visual') pendingVisualOnly = false;
            const handoff = hearing !== undefined && hearing !== 'partial' && (visual?.state === 'WITHDRAWN' || heldHearing.length > 0);
            // Mixed input has no single hearing owner even when V1 omits diagnostic refs.
            const directedFinal = hearing === 'partial' ? undefined : hearing;
            if (directedFinal === undefined) pendingHearingOnly = false;
            const trace = (version2 ? result.trigger : undefined) ?? directedFinal;
            if (trace !== undefined) pendingTriggers.push({ trace, retainOnBusy: handoff });
          }
          bindings.afterReceive?.(result);
        }
        sleep?.onInput(result); afterSleepTick?.();
      }
      catch {
        report('RECEIVE_FAILED', null); void close();
        return Object.freeze({ outcome: 'REFUSED', code: 'DRIVER_RECEIVE_FAILED', salient: null });
      }
      advisoryCall(owner => owner.afterReceive(result, record));
      if (early && opportunity) {
        const directed=readDirectedHearing(result);
        if (!hadPending && pendingTriggers.length===1 && directed && directed!=='partial' && early.accept(result)) {
          pending=false;pendingTriggers=[];pendingHearingOnly=true;pendingVisualOnly=true;opportunity=false;
        } else if (!early.published()) early.cancel();
      }
      if (opportunity) schedule();
      return result;
    },
    advisory(record: unknown): void {
      if (!closed) advisoryCall(owner => owner.advisory(record, turn => {
        if (closed || busy || pending || scheduled || sleeping() || !turn.current()) return false;
        early=turn; busy=true;
        void run([],false,true,turn);return true;
      }));
    },
    probe(): LinkProbe {
      if (closed) throw new Error('DRIVER_CLOSED');
      return probe();
    },
    idle(): Promise<void> {
      if (!busy && !scheduled && !pending) return Promise.resolve();
      return new Promise(resolve => { idleWaiters.add(resolve); });
    },
    close,
  });
}
