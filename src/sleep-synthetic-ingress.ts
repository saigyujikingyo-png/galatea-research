import { isPromise, isProxy } from 'node:util/types';
import { AnchoredVault } from './anchored-vault.ts';
import type { RunTicket, ScopeIdentity, SourceRef } from './contracts.ts';
import { frozenCopy } from './curation-types.ts';
import type { Frozen } from './curation-types.ts';
import { MemoryStore } from './store.ts';
import { validateSleepTaskContract } from './sleep-task-contract.ts';
import type { SleepTaskContract, SleepTaskDestination, SleepTaskDisclosure } from './sleep-task-contract.ts';
import { fail } from './validation.ts';
import { digest, id, integer, text } from './wf1-json.ts';

export type SleepSyntheticBinding = Frozen<{
  purpose:'sleep-synthetic-ingress';
  run:RunTicket;
  identity:ScopeIdentity;
  instance:{ id:string; vaultInstanceId:string; ownerEpoch:number };
  task:{ id:string; digest:string; sampleId:string; source:SourceRef };
}>;
export type SleepSyntheticPermit = Readonly<{
  binding:SleepSyntheticBinding;
  probeAllowed:true;
  signal:AbortSignal;
  expiresAt:number;
}>;
// Trusted host composition only. These fields pin a choice; their strings and hashes do not authenticate it.
export type SleepSyntheticIngressConfig = Readonly<{
  vault:AnchoredVault;
  run:RunTicket;
  identity:ScopeIdentity;
  instance:SleepSyntheticBinding['instance'];
  task:SleepSyntheticBinding['task'];
  /** Synchronous host decision. Withdrawal must synchronously abort every outstanding grant's signal. */
  readCurrent:(binding:SleepSyntheticBinding) => unknown;
}>;
type State = 'OPEN'|'PAUSED'|'FENCED'|'CLOSED';
type RefusalCode = Exclude<State, 'OPEN'>|'BUSY'|'INVALID_DESTINATION'|'FACT_MEMORY_FORBIDDEN'
  |'INVALID_DECLARATION'|'BINDING_MISMATCH'|'AUTHORITY_DENIED'|'SOURCE_UNAVAILABLE'|'CLOCK_UNAVAILABLE'|'EXPIRED';
export type SleepSyntheticData = Frozen<{
  contract:SleepTaskContract; disclosure:SleepTaskDisclosure; source:SourceRef;
}>;
export type SleepSyntheticIngressResult = Readonly<{
  kind:'PROBE_ACCEPTED'; ordinal:number; destination:'dream-replay'; memory_write:'forbidden';
  assurance:'NOT_AUTHENTICATED'; disclosureDelivery:'NOT_VERIFIED'; permissions:'UNKNOWN';
  execution:'NOT_AUTHORIZED'; learningEffect:'NOT_EVALUATED'; factAuthority:'NONE';
  /** Historical RAM receipt data only; it cannot authorize another use or a fact-memory write. */
  data:SleepSyntheticData;
}> | Readonly<{ kind:'REFUSED'; code:RefusalCode }>;
export type SleepSyntheticIngress = Readonly<{
  receive(rawTask:string, rawDisclosure:string, destination:SleepTaskDestination):SleepSyntheticIngressResult;
  snapshot():Readonly<{ state:State; accepted:number }>;
  pause():void;
  close():void;
}>;

const identityKeys = ['tenantId','subjectId','personaId','relationshipId'] as const;
const getStore = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!.get!;
const getHead = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'head')!.get!;
const getWall = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'receiptWallTime')!.get!;
const readScope = MemoryStore.prototype.scope;
const readSnapshot = MemoryStore.prototype.retrievalSnapshotForRun;
const readWindow = MemoryStore.prototype.receiptSourceWindow;
const nativeAborted = Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!;

class GateFailure extends Error {
  readonly code:RefusalCode;
  constructor(code:RefusalCode) { super(code); this.code = code; }
}
function deny(code:RefusalCode):never { throw new GateFailure(code); }
function refused(code:RefusalCode):SleepSyntheticIngressResult { return Object.freeze({ kind:'REFUSED', code }); }
function record(value:unknown, keys:readonly string[]):Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('SLEEP_INGRESS_CONFIG');
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(descriptors).length !== keys.length) fail('SLEEP_INGRESS_CONFIG');
  const copy:Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    const field = descriptors[key];
    if (!field || !Object.hasOwn(field, 'value') || !field.enumerable) fail('SLEEP_INGRESS_CONFIG');
    copy[key] = field.value;
  }
  return copy;
}
function observeRejected(value:unknown):void {
  if (isPromise(value) && Object.getPrototypeOf(value) === Promise.prototype
    && !Object.hasOwn(value, 'constructor') && !Object.hasOwn(value, 'then')) {
    void Promise.prototype.then.call(value, undefined, () => undefined);
  }
}
function signalOf(value:unknown):AbortSignal {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || Object.getPrototypeOf(value) !== AbortSignal.prototype
    || Object.hasOwn(value, 'aborted') || Object.hasOwn(value, 'reason')) deny('AUTHORITY_DENIED');
  if (Reflect.apply(nativeAborted, value, []) !== false) deny('AUTHORITY_DENIED');
  return value as AbortSignal;
}

export function createSleepSyntheticIngress(config:SleepSyntheticIngressConfig):SleepSyntheticIngress {
  let vault:AnchoredVault, store:MemoryStore, wall:() => number;
  let binding:SleepSyntheticBinding, origin:AnchoredVault['head'];
  let readCurrent:SleepSyntheticIngressConfig['readCurrent'], initialWall:number;
  try {
    const input = record(config, ['vault','run','identity','instance','task','readCurrent']);
    if (input.vault === null || typeof input.vault !== 'object' || isProxy(input.vault)
      || Object.getPrototypeOf(input.vault) !== AnchoredVault.prototype) fail('SLEEP_INGRESS_CONFIG');
    vault = input.vault as AnchoredVault;
    store = Reflect.apply(getStore, vault, []) as MemoryStore;
    if (isProxy(store) || Object.getPrototypeOf(store) !== MemoryStore.prototype) fail('SLEEP_INGRESS_CONFIG');
    const passive = Reflect.apply(getWall, vault, []) as AnchoredVault['receiptWallTime'];
    if (passive === null) fail('SLEEP_INGRESS_CONFIG');
    wall = passive;
    origin = Reflect.apply(getHead, vault, []) as AnchoredVault['head'];
    const run = record(input.run, ['id','generation','consentRevision','runtimeEpoch','artifactId']);
    const identity = record(input.identity, identityKeys);
    const instance = record(input.instance, ['id','vaultInstanceId','ownerEpoch']);
    const task = record(input.task, ['id','digest','sampleId','source']);
    const source = record(task.source, ['id','revision']);
    const mappedInstance = { id:id(instance.id), vaultInstanceId:id(instance.vaultInstanceId), ownerEpoch:integer(instance.ownerEpoch, 1) };
    if (mappedInstance.vaultInstanceId !== origin.instanceId || mappedInstance.ownerEpoch !== origin.ownerEpoch
      || typeof input.readCurrent !== 'function' || isProxy(input.readCurrent)) fail('SLEEP_INGRESS_CONFIG');
    readCurrent = input.readCurrent as SleepSyntheticIngressConfig['readCurrent'];
    binding = frozenCopy({ purpose:'sleep-synthetic-ingress',
      run:{ id:text(run.id, 128), generation:integer(run.generation), consentRevision:integer(run.consentRevision),
        runtimeEpoch:integer(run.runtimeEpoch), artifactId:run.artifactId === null ? null : text(run.artifactId, 128) },
      identity:{ tenantId:text(identity.tenantId, 128), subjectId:text(identity.subjectId, 128),
        personaId:text(identity.personaId, 128), relationshipId:text(identity.relationshipId, 128) },
      instance:mappedInstance,
      task:{ id:id(task.id), digest:digest(task.digest), sampleId:id(task.sampleId),
        source:{ id:text(source.id, 128), revision:integer(source.revision, 1) } },
    });
    initialWall = integer(wall());
  } catch { return fail('SLEEP_INGRESS_CONFIG'); }

  let state:State = 'OPEN', busy = false, accepted = 0, lastWall = initialWall;
  const assertOpen = ():void => { if (state !== 'OPEN') deny(state); };
  const fence = (code:RefusalCode):SleepSyntheticIngressResult => {
    if (state === 'OPEN') state = 'FENCED';
    return refused(code);
  };
  const ingress:SleepSyntheticIngress = Object.freeze({
    receive(rawTask:string, rawDisclosure:string, destination:SleepTaskDestination):SleepSyntheticIngressResult {
      if (this !== ingress) return refused('BINDING_MISMATCH');
      if (destination === 'external-factual-memory') return refused('FACT_MEMORY_FORBIDDEN');
      if (destination !== 'dream-replay') return refused('INVALID_DESTINATION');
      if (state !== 'OPEN') return refused(state);
      if (busy) return fence('BUSY');
      busy = true;
      try {
        let declaration:ReturnType<typeof validateSleepTaskContract>;
        try { declaration = validateSleepTaskContract(rawTask, rawDisclosure, destination); }
        catch { return refused('INVALID_DECLARATION'); }
        const task = declaration.contract, sample = task.samples[0];
        if (task.taskId !== binding.task.id || task.taskDigest !== binding.task.digest
          || task.instanceId !== binding.instance.id || task.samples.length !== 1 || sample?.id !== binding.task.sampleId)
          return refused('BINDING_MISMATCH');

        let permission:SleepSyntheticPermit;
        try {
          const value:unknown = Reflect.apply(readCurrent, undefined, [binding]);
          observeRejected(value);
          const grant = record(value, ['binding','probeAllowed','signal','expiresAt']);
          if (grant.binding !== binding || grant.probeAllowed !== true) deny('AUTHORITY_DENIED');
          permission = Object.freeze({ binding, probeAllowed:true, signal:signalOf(grant.signal), expiresAt:integer(grant.expiresAt, 1) });
        } catch { return fence('AUTHORITY_DENIED'); }
        const current = ():number => {
          assertOpen();
          if (Reflect.apply(nativeAborted, permission.signal, []) !== false) deny('AUTHORITY_DENIED');
          let now:number;
          try { now = wall(); } catch { return deny('CLOCK_UNAVAILABLE'); }
          if (!Number.isSafeInteger(now) || now < lastWall) deny('CLOCK_UNAVAILABLE');
          lastWall = now;
          if (now >= permission.expiresAt) deny('EXPIRED');
          return now;
        };
        current();
        const scope = readScope.call(store, binding.run.id);
        current();
        if (identityKeys.some(key => scope[key] !== binding.identity[key])) deny('BINDING_MISMATCH');
        // Both reads use the original run and source; the snapshot proves published/run closure,
        // while the window includes the earliest TTL of every selected and active-artifact ancestor.
        const snapshot = readSnapshot.call(store, binding.run, [binding.task.source]);
        current();
        const window = readWindow.call(store, binding.run, [binding.task.source]);
        current();
        const head = Reflect.apply(getHead, vault, []) as AnchoredVault['head'];
        if (head.authorityId !== origin.authorityId || head.vaultId !== origin.vaultId
          || head.instanceId !== origin.instanceId || head.ownerEpoch !== origin.ownerEpoch) deny('BINDING_MISMATCH');
        if (accepted === Number.MAX_SAFE_INTEGER) deny('FENCED');
        const data:SleepSyntheticData = Object.freeze({ contract:declaration.contract,
          disclosure:declaration.disclosure, source:binding.task.source });
        const result = Object.freeze({ kind:'PROBE_ACCEPTED' as const, ordinal:accepted + 1,
          destination:'dream-replay' as const, memory_write:'forbidden' as const,
          assurance:'NOT_AUTHENTICATED' as const, disclosureDelivery:'NOT_VERIFIED' as const, permissions:'UNKNOWN' as const,
          execution:'NOT_AUTHORIZED' as const, learningEffect:'NOT_EVALUATED' as const, factAuthority:'NONE' as const, data });
        // No authority I/O, ordinary clock sample or host callback after this passive terminal gate.
        const now = current();
        if (now < snapshot.asOf || now < window.asOf) deny('CLOCK_UNAVAILABLE');
        if (window.expiresAt !== null && now >= window.expiresAt) deny('EXPIRED');
        accepted++;
        return result;
      } catch (error) { return fence(error instanceof GateFailure ? error.code : 'SOURCE_UNAVAILABLE'); }
      finally { busy = false; }
    },
    snapshot() {
      if (this !== ingress) fail('SLEEP_INGRESS_BINDING');
      return Object.freeze({ state, accepted });
    },
    pause() {
      if (this !== ingress) fail('SLEEP_INGRESS_BINDING');
      if (state === 'OPEN') state = 'PAUSED';
    },
    close() {
      if (this !== ingress) fail('SLEEP_INGRESS_BINDING');
      state = 'CLOSED';
    },
  });
  return ingress;
}
