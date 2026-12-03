import { isPromise, isProxy } from 'node:util/types';
import type { Epoch, RunTicket, ScopeIdentity, SourceRef } from './contracts.ts';
import { canonical, frozenCopy } from './curation-types.ts';
import type { Frozen } from './curation-types.ts';
import type { RetrievalSnapshot } from './retrieval-types.ts';
import { MemoryStore } from './store.ts';
import { fail, text } from './validation.ts';

export type WorkingStateRole = 'goal' | 'adoptedConclusion' | 'openQuestion' | 'nextStep';
/** Runtime-frozen role pointers to published memories; null leaves a role empty. No free text. */
export type WorkingStateSlots = Frozen<Record<WorkingStateRole, SourceRef | null>>;
/** Opaque and owner-local: only identity with this owner's current selection is honoured. */
export type WorkingStateSelection = Readonly<{ version: 1 }>;
/** Runtime-frozen request passed to the host read-policy hook; slots are null on bind. */
export type WorkingStateContext = Frozen<{
  purpose: 'private-working-state'; phase: 'bind' | 'select' | 'read';
  epoch: Epoch; identity: ScopeIdentity; slots: WorkingStateSlots | null;
}>;
/** Runtime-frozen as-of copy of the original records and roots. Grants no future use. */
export type WorkingStateView = Frozen<{
  asOf: number; authority: RetrievalSnapshot['authority'];
  slots: Record<WorkingStateRole, RetrievalSnapshot['selected'][number] | null>;
}>;
/** select retires the prior handle; pause retires it but permits a fresh select under the
 * original authority; any gate failure fences permanently; close is permanent. */
export type PrivateWorkingState = Readonly<{
  select(slots: WorkingStateSlots): WorkingStateSelection;
  read(selection: WorkingStateSelection): WorkingStateView;
  /** Pure owner-local retirement. A fenced or closed owner cannot be revived by a new grant. */
  retireSelection(): void;
  pause(): void; close(): void;
}>;

type Phase = WorkingStateContext['phase'];
type Chosen = Readonly<{ slots: WorkingStateSlots; refs: readonly Readonly<SourceRef>[];
  index: Readonly<Record<WorkingStateRole, number | null>> }>;
type Current = Chosen & Readonly<{ handle: WorkingStateSelection }>;

const ROLES = Object.freeze(['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const);
const IDENTITY = Object.freeze(['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const);
const promiseThen = Promise.prototype.then;

/** Closed data copy: own enumerable data properties only. No getter, trap or symbol is used. */
function closed(input: unknown, keys: readonly string[]): Record<string, unknown> {
  if (input === null || typeof input !== 'object' || isProxy(input)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(input))) fail('INVALID_INPUT');
  const descriptors = Object.getOwnPropertyDescriptors(input);
  if (Reflect.ownKeys(descriptors).length !== keys.length) fail('INVALID_INPUT');
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    const descriptor = Object.hasOwn(descriptors, key) ? descriptors[key] : undefined;
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail('INVALID_INPUT');
    copy[key] = descriptor.value;
  }
  return copy;
}
function sourceRef(input: unknown): Readonly<SourceRef> {
  const r = closed(input, ['id', 'revision']), id = r.id, revision = r.revision;
  text(id, 128);
  if (!Number.isSafeInteger(revision) || (revision as number) < 1) fail('INVALID_INPUT');
  return Object.freeze({ id, revision: revision as number });
}
function epochOf(input: unknown): Readonly<Epoch> {
  const r = closed(input, ['id', 'generation', 'consentRevision']), id = r.id;
  text(id, 128);
  for (const key of ['generation', 'consentRevision'] as const)
    if (!Number.isSafeInteger(r[key]) || (r[key] as number) < 0) fail('INVALID_INPUT');
  return Object.freeze({ id, generation: r.generation as number, consentRevision: r.consentRevision as number });
}
function identityOf(input: unknown): Readonly<ScopeIdentity> {
  const r = closed(input, IDENTITY);
  for (const key of IDENTITY) text(r[key], 128);
  return Object.freeze({ tenantId: r.tenantId as string, subjectId: r.subjectId as string,
    personaId: r.personaId as string, relationshipId: r.relationshipId as string });
}
function runOf(input: unknown): Readonly<RunTicket> {
  const r = closed(input, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
  const epoch = epochOf({ id: r.id, generation: r.generation, consentRevision: r.consentRevision });
  if (!Number.isSafeInteger(r.runtimeEpoch) || (r.runtimeEpoch as number) < 0) fail('INVALID_INPUT');
  if (r.artifactId !== null) text(r.artifactId, 128);
  return Object.freeze({ ...epoch, runtimeEpoch: r.runtimeEpoch as number, artifactId: r.artifactId as string | null });
}
/** Dedupes up to four refs; each role keeps the index of its original record. */
function slotsOf(input: unknown): Chosen {
  const r = closed(input, ROLES), refs: Readonly<SourceRef>[] = [], seen = new Map<string, number>();
  const slots = {} as Record<WorkingStateRole, SourceRef | null>, index = {} as Record<WorkingStateRole, number | null>;
  for (const role of ROLES) {
    const value = r[role];
    if (value === null) { slots[role] = null; index[role] = null; continue; }
    const ref = sourceRef(value);
    let at = seen.get(ref.id);
    if (at === undefined) { at = refs.length; seen.set(ref.id, at); refs.push(ref); }
    else if (refs[at]!.revision !== ref.revision) fail('INVALID_INPUT');
    slots[role] = ref; index[role] = at;
  }
  return Object.freeze({ slots: Object.freeze(slots), refs: Object.freeze(refs), index: Object.freeze(index) });
}
/** Observes only an unmodified native Promise, so its rejection is never unhandled. Any other
 * value, including an arbitrary thenable, is never read: no `then` or `constructor` getter runs. */
function observeRejection(value: unknown): void {
  try {
    if (isPromise(value) && Object.getPrototypeOf(value) === Promise.prototype && !Object.hasOwn(value, 'constructor'))
      void promiseThen.call(value, undefined, () => undefined);
  } catch { /* A refused value never becomes authorization or an exposed error. */ }
}

/** Private RAM-only working-state pointers for one fixed scope and runtime authority.
 * The host policy gates every bind/select/read before any Store access. The Store then validates,
 * the host is consulted again, and the final Store snapshot validates the full source closure. Only refs,
 * the bound authority and the current opaque handle are retained; bodies are never cached.
 * Malformed input or a non-current handle is rejected before any Store read and does not fence.
 * `validateCurrent` is trusted host read policy (synchronous literal `true` only), not a
 * permission implementation. A view is historical as-is plaintext: it grants no future use,
 * and later Store revocation cannot physically recall copies already returned. There is no
 * free text, provider reasoning, send, log, training, ledger or persistence path here. */
export function createPrivateWorkingState(options: {
  store: MemoryStore; epoch: Epoch; identity: ScopeIdentity;
  validateCurrent(context: WorkingStateContext): unknown;
}): PrivateWorkingState {
  return createWorkingState(options, null);
}

/** The run-bound composition keeps the same opaque selection protocol, and validates active-artifact
 * sources and selected memory at one asOf. The original factory's closed input shape stays unchanged. */
export function createPrivateWorkingStateForRun(options: {
  store: MemoryStore; run: RunTicket; identity: ScopeIdentity;
  validateCurrent(context: WorkingStateContext): unknown;
}): PrivateWorkingState {
  const o = closed(options, ['store', 'run', 'identity', 'validateCurrent']), run = runOf(o.run);
  return createWorkingState({ store: o.store as MemoryStore,
    epoch: { id: run.id, generation: run.generation, consentRevision: run.consentRevision },
    identity: o.identity as ScopeIdentity, validateCurrent: o.validateCurrent as (context: WorkingStateContext) => unknown }, run);
}

function createWorkingState(options: {
  store: MemoryStore; epoch: Epoch; identity: ScopeIdentity;
  validateCurrent(context: WorkingStateContext): unknown;
}, run: Readonly<RunTicket> | null): PrivateWorkingState {
  const o = closed(options, ['store', 'epoch', 'identity', 'validateCurrent']);
  const store = o.store as MemoryStore, validate = o.validateCurrent as (context: WorkingStateContext) => unknown;
  if (isProxy(store) || !(store instanceof MemoryStore) || typeof validate !== 'function') fail('INVALID_INPUT');
  const epoch = epochOf(o.epoch), identity = identityOf(o.identity);
  let status: 'open' | 'fenced' | 'closed' = 'open', generation = 0, busy = false, lastAsOf = 0;
  let authority: string | null = null, current: Current | null = null;

  function invalidate(): void {
    current = null;
    if (generation < Number.MAX_SAFE_INTEGER) generation++; else status = 'closed';
  }
  /** Permanent: no later select resurrects a failed owner. */
  function fence(): void { if (status === 'open') status = 'fenced'; invalidate(); }
  function refuse(code: string): never { fence(); return fail(code); }
  /** After every callback and Store call, and before returning: pause, close and fence win. */
  function check(gen: number): void {
    if (status === 'closed') fail('WORKING_STATE_CLOSED');
    if (status === 'fenced') fail('WORKING_STATE_FENCED');
    if (generation !== gen) fail('WORKING_STATE_PAUSED');
  }
  function storeCall<T>(gen: number, call: () => T): T {
    let result: T;
    try { result = call(); } catch (error) { fence(); throw error; }
    check(gen);
    return result;
  }
  /** One Store pass: fixed scope and identity, ALL authority fields, full closure, nondecreasing asOf. */
  function observe(refs: readonly Readonly<SourceRef>[], gen: number): RetrievalSnapshot {
    const scope = storeCall(gen, () => store.scope(epoch.id));
    const snapshot = storeCall(gen, () => run === null
      ? store.retrievalSnapshot({ id: epoch.id, generation: epoch.generation, consentRevision: epoch.consentRevision },
        refs.map(ref => ({ id: ref.id, revision: ref.revision })))
      : store.retrievalSnapshotForRun(run, refs.map(ref => ({ id: ref.id, revision: ref.revision }))));
    const a = snapshot.authority;
    // The first (bind) read fixes the runtime authority for this owner's whole lifetime.
    if (authority === null && Number.isSafeInteger(a.runtimeEpoch) && a.runtimeEpoch >= 0)
      authority = canonical({ id: epoch.id, generation: epoch.generation, consentRevision: epoch.consentRevision,
        runtimeEpoch: a.runtimeEpoch });
    if (canonical(a) !== authority || scope.id !== a.id || scope.generation !== a.generation
      || scope.consentRevision !== a.consentRevision || scope.runtimeEpoch !== a.runtimeEpoch)
      refuse('WORKING_STATE_AUTHORITY_CHANGED');
    if (IDENTITY.some(key => scope[key] !== identity[key])) refuse('WORKING_STATE_IDENTITY_MISMATCH');
    if (!Number.isSafeInteger(snapshot.asOf) || snapshot.asOf < lastAsOf) refuse('WORKING_STATE_CLOCK_ROLLBACK');
    if (snapshot.selected.length !== refs.length || refs.some((ref, i) => {
      const { memory, rootEventRefs } = snapshot.selected[i]!;
      return memory.id !== ref.id || memory.revision !== ref.revision || memory.scopeId !== epoch.id || !rootEventRefs.length;
    })) refuse('WORKING_STATE_SOURCE_CHANGED');
    lastAsOf = snapshot.asOf;
    return snapshot;
  }
  function consult(phase: Phase, slots: WorkingStateSlots | null, gen: number): void {
    let verdict: unknown;
    try { verdict = validate(Object.freeze({ purpose: 'private-working-state' as const, phase, epoch, identity, slots })); }
    catch { refuse('WORKING_STATE_DENIED'); }
    if (verdict !== true) { observeRejection(verdict); refuse('WORKING_STATE_DENIED'); }
    check(gen);
  }
  /** Authorize before Store access, then validate again after the last policy callback.
   * No additional Store call may follow the final as-of source snapshot. */
  function gate(phase: Phase, chosen: Chosen | null, gen: number): RetrievalSnapshot {
    consult(phase, chosen?.slots ?? null, gen);
    const refs = chosen?.refs ?? [], before = observe(refs, gen);
    consult(phase, chosen?.slots ?? null, gen);
    const after = observe(refs, gen);
    if (canonical(after.selected) !== canonical(before.selected)) refuse('WORKING_STATE_SOURCE_CHANGED');
    return after;
  }
  /** Any other failure inside a gate is permanent too; a pause that interrupted it is not. */
  function guarded<T>(gen: number, body: () => T): T {
    try { return body(); } catch (error) { if (status === 'open' && generation === gen) fence(); throw error; }
  }
  function operate<T>(body: () => T): T {
    // Fence before throwing, so a callback that swallows this still fails its caller.
    if (busy) refuse('WORKING_STATE_REENTRY');
    if (status !== 'open') fail(status === 'closed' ? 'WORKING_STATE_CLOSED' : 'WORKING_STATE_FENCED');
    busy = true;
    try { return body(); } finally { busy = false; }
  }

  gate('bind', null, generation);
  return Object.freeze({
    select: (slots: WorkingStateSlots) => operate(() => {
      current = null; // Retire the previous handle first, even if this select then fails.
      const chosen = slotsOf(slots), gen = generation;
      return guarded(gen, () => {
        gate('select', chosen, gen);
        const handle: WorkingStateSelection = Object.freeze({ version: 1 as const });
        check(gen);
        current = Object.freeze({ ...chosen, handle });
        return handle;
      });
    }),
    read: (selection: WorkingStateSelection) => operate(() => {
      const chosen = current, gen = generation;
      // Identity only: copied, foreign or pre-restart handles never match and are never inspected.
      if (chosen === null || selection !== chosen.handle) fail('WORKING_STATE_SELECTION_INVALID');
      return guarded(gen, () => {
        const snapshot = gate('read', chosen, gen);
        const pick = (role: WorkingStateRole) => { const at = chosen.index[role]; return at === null ? null : snapshot.selected[at]!; };
        const view: WorkingStateView = frozenCopy({ asOf: snapshot.asOf, authority: snapshot.authority, slots: {
          goal: pick('goal'), adoptedConclusion: pick('adoptedConclusion'),
          openQuestion: pick('openQuestion'), nextStep: pick('nextStep') } });
        check(gen);
        return view;
      });
    }),
    retireSelection: () => operate(() => invalidate()),
    pause: () => invalidate(),
    close: () => { status = 'closed'; invalidate(); },
  });
}
