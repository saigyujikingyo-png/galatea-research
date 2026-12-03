import { isProxy } from 'node:util/types';
import { AnchoredVault } from './anchored-vault.ts';
import { MemoryStore } from './store.ts';
import type { Epoch, RunTicket, ScopeIdentity, SourceRef } from './contracts.ts';
import type { WorkingStateRole, WorkingStateSlots } from './private-working-state.ts';
import { fail } from './validation.ts';

/** Intent only. No runtime ticket, permission, plaintext or opaque selection is persisted. */
export type WorkingStateContinuationRecord = Readonly<{
  version: 1; scope: Readonly<Epoch & ScopeIdentity>; slots: WorkingStateSlots;
}>;
export type WorkingStateContinuationContext = Readonly<{
  run: RunTicket; identity: ScopeIdentity; grantedRefs: readonly SourceRef[];
}>;
export type WorkingStateContinuationRetainInput = WorkingStateContinuationContext & Readonly<{ slots: WorkingStateSlots }>;
export type WorkingStateContinuationClearInput = Readonly<{ run: RunTicket; identity: ScopeIdentity }>;
export type WorkingStateContinuationRetained = Readonly<{ status: 'RETAINED' | 'UNCHANGED'; asOf: number }>;
export type WorkingStateContinuationCleared = Readonly<{ status: 'CLEARED' | 'ABSENT'; asOf: number }>;
export type WorkingStateContinuationIssue = Readonly<{
  role: WorkingStateRole; reason: 'NOT_GRANTED' | 'SOURCE_UNAVAILABLE';
}>;
export type WorkingStateContinuationInspection =
  | Readonly<{ status: 'ABSENT'; asOf: number }>
  | Readonly<{ status: 'REFUSED'; asOf: number;
    reason: 'RUN_UNAVAILABLE' | 'IDENTITY_MISMATCH' | 'SCOPE_MISMATCH' | 'RETAINED_AUTHORITY_CHANGED' | 'INVALID_RECORD' }>
  | Readonly<{ status: 'RESELECTABLE'; asOf: number; slots: WorkingStateSlots }>
  | Readonly<{ status: 'NEEDS_RESELECT'; asOf: number; roles: readonly WorkingStateContinuationIssue[] }>;

/** A fresh trusted-caller declaration for this request, not proof of authentication or a
 * deserializable permission. Communication/disclosure fields are deliberately absent. */
export type WorkingStateContinuationGrant = Readonly<{
  purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE'; refs: readonly SourceRef[]; read: true; choiceUse: true;
}>;
export type WorkingStateContinuationConfig = Readonly<{
  vault: AnchoredVault; run: RunTicket; identity: ScopeIdentity; contextGrant: WorkingStateContinuationGrant;
}>;

function data(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('INVALID_INPUT');
  const descriptors = Object.getOwnPropertyDescriptors(value), result: Record<string, unknown> = Object.create(null);
  if (Reflect.ownKeys(descriptors).length !== keys.length) fail('INVALID_INPUT');
  for (const key of keys) {
    const descriptor = Object.hasOwn(descriptors, key) ? descriptors[key] : undefined;
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail('INVALID_INPUT');
    result[key] = descriptor.value;
  }
  return result;
}
function storeOf(vault: unknown): MemoryStore {
  if (vault === null || typeof vault !== 'object' || isProxy(vault)
    || Object.getPrototypeOf(vault) !== AnchoredVault.prototype) fail('INVALID_INPUT');
  return Reflect.apply(Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!.get!, vault, []) as MemoryStore;
}
function context(config: Record<string, unknown>): WorkingStateContinuationContext {
  const grant = data(config.contextGrant, ['purpose', 'refs', 'read', 'choiceUse']);
  if (grant.purpose !== 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' || grant.read !== true || grant.choiceUse !== true)
    fail('INVALID_INPUT');
  return { run: config.run as RunTicket, identity: config.identity as ScopeIdentity, grantedRefs: grant.refs as readonly SourceRef[] };
}

/** Explicitly retain a nonempty subset of roles. No PWS read/select or automatic save. */
export function retainWorkingStateContinuation(config: WorkingStateContinuationConfig & Readonly<{ slots: WorkingStateSlots }>): WorkingStateContinuationRetained {
  const c = data(config, ['vault', 'run', 'identity', 'contextGrant', 'slots']), current = context(c);
  return MemoryStore.prototype.retainWorkingStateContinuation.call(storeOf(c.vault), { ...current, slots: c.slots as WorkingStateSlots });
}
/** Cold inspection is data-only, as-of, and never selects, enters, calls a model or replays.
 * The caller must provide its new run and explicit current grant, then separately select
 * on a new host starting AWAY. beginRun alone does not create new permission. */
export function inspectWorkingStateContinuation(config: WorkingStateContinuationConfig): WorkingStateContinuationInspection {
  const c = data(config, ['vault', 'run', 'identity', 'contextGrant']), current = context(c);
  return MemoryStore.prototype.inspectWorkingStateContinuation.call(storeOf(c.vault), current);
}
/** Explicitly forget the retained intent, including validly encoded stale roles. */
export function clearWorkingStateContinuation(config: Readonly<{ vault: AnchoredVault; run: RunTicket; identity: ScopeIdentity }>): WorkingStateContinuationCleared {
  const c = data(config, ['vault', 'run', 'identity']);
  return MemoryStore.prototype.clearWorkingStateContinuation.call(storeOf(c.vault), { run: c.run as RunTicket, identity: c.identity as ScopeIdentity });
}
