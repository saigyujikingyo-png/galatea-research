import { isProxy } from 'node:util/types';
import { RawOperationPermit, RequestBudget } from './interaction.ts';
import type { NativeCallBudgetCounts } from './interaction.ts';
import { CoreError } from './validation.ts';
import { readLiveChoiceBudgetView, currentLiveChoiceBudgetView } from './live-choice-host.ts';

export const NATIVE_BUDGET_VIEW_MAX_AGE_MS = 1000;
declare const nativeBudgetSourceBrand: unique symbol;
/** Native RAM identity, issued only by the original host. Never reconstructed from JSON. */
export type NativeBudgetViewSource = Readonly<{ [nativeBudgetSourceBrand]: true }>;
export type NativeBudgetObservation = Readonly<{
  version: 1; semantics: 'NATIVE_CALLS_ONLY_AS_OF_NOT_ADMISSION';
  asOfBudgetClockMs: number; validUntilBudgetClockMs: number;
  calls: NativeCallBudgetCounts;
  tokens: Readonly<{ status: 'UNAVAILABLE'; reason: 'NO_NATIVE_TOKEN_QUOTA' }>;
  physical: Readonly<{ calls: boolean; transport: boolean; neural: boolean }>;
  hostState: 'AWAY' | 'PARTICIPATING'; logicalPending: boolean;
  lastCycleResult: 'DECIDED' | 'UNKNOWN' | 'SELECTED' | 'REFUSED' | null;
  lastDeliveryState: 'UNKNOWN' | 'NOT_SENT' | 'CLIENT_REPORTED_RECEIVED' | 'CONFLICT' | null;
}>;
export type NativeBudgetUnavailableReason = 'INVALID_SOURCE' | 'CLOSED' | 'PAUSED' | 'STALE_SOURCE' | 'REENTRANT'
  | 'AUTHORITY_UNAVAILABLE' | 'CLOCK_INVALID' | 'RESERVATION_IN_PROGRESS' | 'RESERVATION_UNCERTAIN' | 'CHANGED_DURING_READ';
export type NativeBudgetViewResult = Readonly<{ kind: 'OBSERVED'; observation: NativeBudgetObservation }>
  | Readonly<{ kind: 'UNAVAILABLE'; reason: NativeBudgetUnavailableReason }>;
/** Provenance is checked before touching any caller-supplied property. */
export function readNativeBudgetView(source: unknown): NativeBudgetViewResult { return readLiveChoiceBudgetView(source); }
export function isCurrentNativeBudgetView(source: unknown, observation: unknown): boolean {
  return currentLiveChoiceBudgetView(source, observation);
}

/** Internal reader input, supplied by the original engine. A reader cannot issue a native source. */
export type BudgetRuntimeObservation = Readonly<{
  fence: number; generation: object; state: 'AWAY' | 'PARTICIPATING' | 'PAUSED' | 'CLOSED';
  cycle: object | null; lastCycle: object | null;
  lastCycleResult: NativeBudgetObservation['lastCycleResult']; lastDeliveryState: NativeBudgetObservation['lastDeliveryState'];
}>;
export type NativeBudgetReader = Readonly<{ read(): NativeBudgetViewResult; current(observation: unknown): boolean }>;
export function createNativeBudgetReader(config: Readonly<{
  budget: RequestBudget; permits: readonly [RawOperationPermit, RawOperationPermit, RawOperationPermit];
  runtime(): BudgetRuntimeObservation; authority(): boolean; enter(): boolean;
  external<T>(operation: () => T): T;
}>): NativeBudgetReader {
  const initial = config.runtime(), observe = RequestBudget.prototype.observe;
  const budgetVersion = Object.getOwnPropertyDescriptor(RequestBudget.prototype, 'observationVersion')!.get!;
  const permitVersion = Object.getOwnPropertyDescriptor(RawOperationPermit.prototype, 'observationVersion')!.get!;
  const active = Object.getOwnPropertyDescriptor(RawOperationPermit.prototype, 'active')!.get!;
  const versions = () => [Reflect.apply(budgetVersion, config.budget, []),
    ...config.permits.map(permit => Reflect.apply(permitVersion, permit, []))] as object[];
  const sameVersions = (before: readonly object[], after: readonly object[]) => before.every((value, index) => value === after[index]);
  const sameRuntime = (a: BudgetRuntimeObservation, b: BudgetRuntimeObservation) => a.fence === b.fence && a.generation === b.generation
    && a.state === b.state && a.cycle === b.cycle && a.lastCycle === b.lastCycle;
  let busy = false;
  let latest: { observation: NativeBudgetObservation; runtime: BudgetRuntimeObservation; versions: readonly object[] } | null = null;
  const unavailable = (reason: NativeBudgetUnavailableReason): NativeBudgetViewResult => { latest = null; return Object.freeze({ kind: 'UNAVAILABLE', reason }); };
  const sample = () => {
    if (!config.enter() || busy) return { reason: 'REENTRANT' as const };
    busy = true;
    try {
      const before = config.runtime();
      if (before.state === 'CLOSED') return { reason: 'CLOSED' as const };
      if (before.state === 'PAUSED') return { reason: 'PAUSED' as const };
      if (before.fence !== initial.fence || before.generation !== initial.generation) return { reason: 'STALE_SOURCE' as const };
      const originalVersions = versions();
      if (!config.authority()) return { reason: 'AUTHORITY_UNAVAILABLE' as const };
      const quota = config.external(() => Reflect.apply(observe, config.budget, []) as ReturnType<RequestBudget['observe']>);
      // The budget clock is a caller callback. Recheck original authority after it,
      // then finish with callback-free native state and version checks. No retry loop.
      if (!config.authority()) return { reason: 'AUTHORITY_UNAVAILABLE' as const };
      const after = config.runtime(), finalVersions = versions();
      if (!sameRuntime(before, after) || !sameVersions(originalVersions, finalVersions) || quota.version !== finalVersions[0])
        return { reason: 'CHANGED_DURING_READ' as const };
      const physical = Object.freeze({ calls: Reflect.apply(active, config.permits[0], []) as boolean,
        transport: Reflect.apply(active, config.permits[1], []) as boolean, neural: Reflect.apply(active, config.permits[2], []) as boolean });
      return { quota, runtime: after, versions: finalVersions, physical };
    } catch (error) {
      const d = error !== null && typeof error === 'object' && !isProxy(error) && Object.getPrototypeOf(error) === CoreError.prototype
        ? Object.getOwnPropertyDescriptor(error, 'code') : undefined;
      const code: unknown = d && Object.hasOwn(d, 'value') ? d.value : undefined;
      const reason: NativeBudgetUnavailableReason = code === 'BUDGET_CLOCK_INVALID' ? 'CLOCK_INVALID'
        : code === 'BUDGET_RESERVATION_IN_PROGRESS' ? 'RESERVATION_IN_PROGRESS'
          : code === 'BUDGET_RESERVATION_UNCERTAIN' ? 'RESERVATION_UNCERTAIN' : 'CHANGED_DURING_READ';
      return { reason };
    } finally { busy = false; }
  };
  return Object.freeze({
    read(): NativeBudgetViewResult {
      const read = sample();
      if ('reason' in read) return unavailable(read.reason);
      const { quota, runtime, physical } = read;
      const expires = [quota.asOf + NATIVE_BUDGET_VIEW_MAX_AGE_MS, quota.calls.hour.nextExpiryAtMs, quota.calls.day.nextExpiryAtMs]
        .filter((at): at is number => at !== null);
      const observation: NativeBudgetObservation = Object.freeze({ version: 1, semantics: 'NATIVE_CALLS_ONLY_AS_OF_NOT_ADMISSION',
        asOfBudgetClockMs: quota.asOf, validUntilBudgetClockMs: Math.min(...expires), calls: quota.calls,
        tokens: Object.freeze({ status: 'UNAVAILABLE', reason: 'NO_NATIVE_TOKEN_QUOTA' }), physical,
        hostState: runtime.state as NativeBudgetObservation['hostState'], logicalPending: runtime.cycle !== null,
        lastCycleResult: runtime.lastCycleResult, lastDeliveryState: runtime.lastDeliveryState });
      latest = { observation, runtime, versions: read.versions }; return Object.freeze({ kind: 'OBSERVED', observation });
    },
    current(observation: unknown): boolean {
      const pinned = latest;
      if (pinned === null || pinned.observation !== observation) return false;
      const read = sample();
      if ('reason' in read || latest !== pinned || !sameRuntime(pinned.runtime, read.runtime)
        || !sameVersions(pinned.versions, read.versions) || read.quota.asOf < pinned.observation.asOfBudgetClockMs
        || read.quota.asOf >= pinned.observation.validUntilBudgetClockMs) { latest = null; return false; }
      return true;
    },
  });
}
