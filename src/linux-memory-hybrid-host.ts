import { types } from 'node:util';
import type { Epoch, Evidence, InferenceAdapter, Proposal, Receipt, Scope, SourceRef } from './contracts.ts';
import { createLinuxMemoryAdmission } from './linux-memory-admission.ts';
import type { LinuxMemoryAdmissionConfig, LinuxMemoryAdmissionReason, LinuxMemoryAdmissionSnapshot } from './linux-memory-admission.ts';
import { extractMemoryJob } from './pipeline.ts';
import type { MemoryJobCurrentnessContext } from './pipeline.ts';
import { createRawTextHttpPort } from './raw-text-http.ts';
import type { RawTextHttpConfig } from './raw-text-http.ts';
import { createHybridHttpBackend } from './hybrid-http.ts';
import type { HybridHttpOptions } from './hybrid-http.ts';
import { HybridBackendLane, HybridInferenceSession } from './hybrid-inference.ts';
import type { HybridFenceReceipt, HybridPhase, HybridStatus, HybridValidator } from './hybrid-inference.ts';
import { HYBRID_PROTOCOL, hybridFields, hybridId, hybridInteger, profileDigest, validateHybridBinding, validateHybridProfile } from './hybrid-profile.ts';
import type { HybridBinding, HybridProfile } from './hybrid-profile.ts';
import { MemoryStore } from './store.ts';
import { fail } from './validation.ts';

export type LinuxMemoryHybridHostConfig = Readonly<{
  http:RawTextHttpConfig; profile:HybridProfile; binding:HybridBinding; memory:LinuxMemoryAdmissionConfig;
  pollIntervalMs:number; timeoutMs?:number; validateCurrent:HybridValidator;
  validateBeforeSend:HybridHttpOptions['validateBeforeSend'];
}>;
type HostReason = LinuxMemoryAdmissionReason | 'CURRENTNESS_DENIED';
export type LinuxMemoryHybridHostSnapshot = Readonly<{
  semantics:'OBSERVATION_ONLY_NOT_PERMISSION_OR_RESERVATION'; state:'ACTIVE' | 'TRIPPED' | 'CLOSED';
  reason:HostReason | null; memory:LinuxMemoryAdmissionSnapshot; pollIntervalMs:number; timerArmed:boolean;
  fenceState:'NOT_REQUESTED' | 'PENDING' | 'FENCED' | 'FAILED';
  fenceReceipt:HybridFenceReceipt | null; fenceFailure:'MEMORY_HOST_FENCE_FAILED' | null;
}>;
export type LinuxMemoryHybridHost = Readonly<{
  propose(input:Parameters<HybridInferenceSession['propose']>[0]):ReturnType<HybridInferenceSession['propose']>;
  /** Trusted in-process API for exactly the current binding's single event. */
  extractSelected(input:Readonly<{ store:MemoryStore; epoch:Epoch; sourceRef:SourceRef; signal?:AbortSignal }>):Promise<Receipt>;
  /** Trusted in-process: replaces only a construction-time single source ref. REBOUND does not
   * call the ref valid; extractSelected's native Store still proves its source and lease. */
  rebindSource(input:Readonly<{ sourceRef:SourceRef }>):'REBOUND' | 'UNCHANGED';
  status(requestId:string):HybridStatus | null;
  snapshot():LinuxMemoryHybridHostSnapshot;
  close():void;
}>;
// Trusted in-process synthetic seams only. Timers, admission, lane and session
// cannot be replaced. Production uses the existing fixed /proc reader and fetch.
type Dependencies = Readonly<{
  platform?:NodeJS.Platform; readMeminfo?:() => string; clock?:() => number; apiKey?:string; fetch?:typeof fetch;
}>;
// The active selected extraction: synchronous dispatch window and its in-flight
// request only. Not a queue, ledger or settlement record.
type Selected = { jobId:string; ctx:MemoryJobCurrentnessContext | null; guards:number; dispatching:boolean; inFlight:boolean };

function signalValue(value:unknown):AbortSignal | undefined {
  if (value === undefined) return undefined;
  if (typeof value !== 'object' || value === null || types.isProxy(value) || Object.getPrototypeOf(value) !== AbortSignal.prototype) fail('HYBRID_WIRE_SHAPE');
  try { Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!.call(value); }
  catch { fail('HYBRID_WIRE_SHAPE'); }
  return value as AbortSignal;
}
function aborted(signal:AbortSignal):boolean {
  return Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!.call(signal) === true;
}
// Ordinary native Promise only, through the intrinsic handler; never a foreign then/accessor.
function consumeDenied(value:unknown):void {
  if (!types.isPromise(value) || Object.getPrototypeOf(value) !== Promise.prototype ||
      Object.getOwnPropertyDescriptor(value, 'constructor') !== undefined) return;
  try { void Promise.prototype.then.call(value, undefined, () => undefined); } catch { /* still denied */ }
}

/** One owner per actual local worker; constructing a new owner is not authority
 * to replay consumed work. Profile identity remains a declaration of assets. */
export function createLinuxMemoryHybridHost(config:LinuxMemoryHybridHostConfig, dependencies:Dependencies = {}):LinuxMemoryHybridHost {
  const c = hybridFields(config, ['http','profile','binding','memory','pollIntervalMs','validateCurrent','validateBeforeSend'], ['timeoutMs']);
  const d = hybridFields(dependencies, [], ['platform','readMeminfo','clock','apiKey','fetch']) as Dependencies;
  const http = Object.freeze(hybridFields(c.http, ['endpoint','model','protocol'], ['responseProfile','maxRequestBytes','maxResponseBytes','maxFinalBytes','maxTokens'])) as RawTextHttpConfig;
  let endpoint:URL;
  if (typeof http.endpoint !== 'string') fail('MEMORY_HOST_ENDPOINT');
  try { endpoint = new URL(http.endpoint); } catch { fail('MEMORY_HOST_ENDPOINT'); }
  if (!['127.0.0.1','[::1]'].includes(endpoint.hostname)) fail('MEMORY_HOST_ENDPOINT');
  const pollIntervalMs = c.pollIntervalMs;
  if (typeof pollIntervalMs !== 'number' || !Number.isInteger(pollIntervalMs) || pollIntervalMs < 1 || pollIntervalMs > 2_147_483_647)
    fail('MEMORY_HOST_POLL_INTERVAL');
  if (typeof c.validateCurrent !== 'function' || types.isProxy(c.validateCurrent) ||
      typeof c.validateBeforeSend !== 'function' || types.isProxy(c.validateBeforeSend)) fail('MEMORY_HOST_VALIDATOR');
  const profile = validateHybridProfile(c.profile), binding = validateHybridBinding(c.binding);
  const digest = profileDigest(profile);
  const validateCurrent = c.validateCurrent as HybridValidator, validateBeforeSend = c.validateBeforeSend as HybridHttpOptions['validateBeforeSend'];
  const admission = createLinuxMemoryAdmission(c.memory as LinuxMemoryAdmissionConfig, {
    ...(d.platform === undefined ? {} : { platform:d.platform }),
    ...(d.readMeminfo === undefined ? {} : { readMeminfo:d.readMeminfo }),
    ...(d.clock === undefined ? {} : { clock:d.clock }),
  });
  const rawText = createRawTextHttpPort(http, {
    ...(d.apiKey === undefined ? {} : { apiKey:d.apiKey }), ...(d.fetch === undefined ? {} : { fetch:d.fetch }),
  });
  let state:LinuxMemoryHybridHostSnapshot['state'] = 'ACTIVE', reason:HostReason | null = null;
  let timer:ReturnType<typeof setTimeout> | undefined, timerToken = {};
  let inCheck = false, inOperation = false;
  let fenceState:LinuxMemoryHybridHostSnapshot['fenceState'] = 'NOT_REQUESTED';
  let fenceReceipt:HybridFenceReceipt | null = null, fenceFailure:LinuxMemoryHybridHostSnapshot['fenceFailure'] = null;
  let selected:Selected | null = null;
  // Only the single source ref ever differs from the construction-time binding.
  let current = binding;
  // The last actual dispatch record of either path: one ID, not a Map, ledger or queue.
  let last:string | null = null;
  const extractionStop = new AbortController();
  const active = ():boolean => state === 'ACTIVE';
  const stop = (why:HostReason):void => {
    if (!active()) return;
    state = why === 'CLOSED' ? 'CLOSED' : 'TRIPPED'; reason = why;
    timerToken = {}; // Invalidates a callback already queued by the old timer.
    if (timer !== undefined) { clearTimeout(timer); timer = undefined; }
    fenceState = 'PENDING';
    // No close inside any dispatch/send/deliver/replay callback or denied-thenable
    // observer. That includes delivery callbacks after propose has returned.
    queueMicrotask(() => {
      try { fenceReceipt = session.close(); fenceState = 'FENCED'; }
      catch { fenceFailure = 'MEMORY_HOST_FENCE_FAILED'; fenceState = 'FAILED'; }
    });
    // Store callbacks can stop this owner after a Host guard has returned true.
    // Fence the pipeline synchronously; physical settlement remains session-owned.
    extractionStop.abort();
  };
  const noReentry = ():void => {
    if (inCheck || inOperation) { stop('REENTRY'); fail('MEMORY_HOST_REENTRY'); }
  };
  const check = (validate:() => unknown):unknown => {
    if (!active()) return false;
    if (inCheck) { stop('REENTRY'); return false; }
    inCheck = true;
    let result:unknown;
    try { result = admission.check(validate); }
    finally { inCheck = false; }
    const memory = admission.snapshot();
    if (memory.state !== 'ACTIVE') stop(memory.reason!);
    else if (result !== true) stop('CURRENTNESS_DENIED');
    // Preserve the exact denied value even after a callback closes/reenters or
    // trips the clock. Existing Raw/Hybrid gates own its rejection observation.
    return result !== true ? result : active();
  };
  // The Store proves namespace, scope, generation, consent, runtime, sources and the
  // original lease. It cannot prove external permissionEpoch; the trusted hooks own it.
  const bound = (scope:Readonly<Scope>):boolean => scope.id === current.scopeId && scope.generation === current.generation &&
    scope.consentRevision === current.consentRevision && scope.runtimeEpoch === current.runtimeEpoch &&
    scope.tenantId === current.namespace.tenantId && scope.subjectId === current.namespace.subjectId &&
    scope.personaId === current.namespace.personaId && scope.relationshipId === current.namespace.relationshipId;
  const storeCurrent = (run:Selected):boolean => {
    if (run.ctx === null) return false;
    try { return bound(run.ctx.assertCurrent()); } catch { return false; }
  };
  // The original trusted hook first; only its literal true is followed by the Store recheck.
  const recheck = (run:Selected | null, validate:() => unknown):unknown => check(() => {
    const result = validate();
    return result === true && run !== null ? storeCurrent(run) : result;
  });
  const backend = createHybridHttpBackend({ rawText, profile, validateBeforeSend:context =>
    recheck(selected !== null && selected.jobId === context.requestId ? selected : null, () => validateBeforeSend(context)) });
  const lane = new HybridBackendLane(backend);
  const session = new HybridInferenceSession({ lane, profile, binding, validateCurrent:context => {
    // Selected work is only the private adapter's synchronous propose call and that
    // request's single delivery gate. Direct proposals and replays never touch the run.
    const run = selected !== null && (selected.dispatching || (selected.inFlight && context.phase === 'deliver')) ? selected : null;
    if (run !== null && !run.dispatching) run.inFlight = false;
    return recheck(run, () => validateCurrent(context));
  }, ...(c.timeoutMs === undefined ? {} : { timeoutMs:c.timeoutMs as number }) });
  const permit = (phase:HybridPhase, candidate:HybridBinding = current):void => {
    const result = check(() => validateCurrent(Object.freeze({ profileDigest:digest, binding:candidate, phase })));
    if (result !== true) { consumeDenied(result); fail('HYBRID_CURRENTNESS_DENIED'); }
  };
  const requireActive = (signal:AbortSignal | undefined):void => {
    if (!active()) fail('HYBRID_CLOSED');
    if (signal !== undefined && aborted(signal)) fail('HYBRID_ABORTED');
  };
  const validId = (value:unknown):string | null => { try { return hybridId(value); } catch { return null; } };
  // An own data value only: no getter, trap or coercion. The session still validates the input.
  const requestIdOf = (input:unknown):string | null => {
    if (typeof input !== 'object' || input === null || types.isProxy(input)) return null;
    const descriptor = Object.getOwnPropertyDescriptor(input, 'requestId');
    return descriptor !== undefined && Object.hasOwn(descriptor, 'value') ? validId(descriptor.value) : null;
  };
  // Public propose and the private adapter: only an ID with no record before the call and an
  // actual record after it, even after a synchronous throw, is a dispatch. An invalid ID, a
  // pre-dispatch failure or a replay never replaces last.
  const track = <T>(requestId:string | null, call:() => T):T => {
    if (requestId === null || session.status(requestId) !== null) return call();
    try { return call(); } finally { if (session.status(requestId) !== null) last = requestId; }
  };
  // The selected pipeline until its publish/terminal release, or the last actual dispatch until
  // its real transport settlement: an UNKNOWN record stays busy until then.
  const busy = ():boolean => {
    if (selected !== null) return true;
    if (last === null) return false;
    const status = session.status(last);
    return status === null || !status.transportSettled;
  };
  const capabilities:InferenceAdapter['capabilities'] = { providerId:HYBRID_PROTOCOL, modelVersion:`${profile.profileId}@${digest}`,
    input:['text'], structuredOutput:'validated', cancellation:'local_drop_only' };
  Object.freeze(capabilities.input); Object.freeze(capabilities);
  // Private adapter: same session and lane, the frozen job ID and Store-produced evidence.
  const adapter = (run:Selected):InferenceAdapter => Object.freeze({ capabilities,
    proposeMemory(input:{ selectedEvidence:Evidence[]; signal:AbortSignal }):Promise<Proposal> {
      const ctx = run.ctx;
      if (ctx === null || selected !== run || run.dispatching || run.inFlight) fail('MEMORY_HOST_EXTRACTION_STATE');
      run.dispatching = true;
      let result:Promise<Proposal>;
      try {
        result = track(validId(ctx.jobId), () =>
          session.propose({ requestId:ctx.jobId, selectedEvidence:input.selectedEvidence, signal:input.signal }));
      } finally { run.dispatching = false; }
      run.inFlight = true;
      const settled = ():void => { run.inFlight = false; };
      void Promise.prototype.then.call(result, settled, settled);
      return result;
    } });
  // The pipeline's three guards: the same permission/memory gate plus Store recheck.
  const guard = (run:Selected) => (context:MemoryJobCurrentnessContext):unknown => {
    if (selected !== run) return false;
    if (run.ctx === null) {
      if (context.jobId !== run.jobId) return false;
      run.ctx = context;
    } else if (run.ctx !== context) return false;
    const phase:HybridPhase = run.guards++ === 0 ? 'dispatch' : 'deliver';
    return recheck(run, () => validateCurrent(Object.freeze({ profileDigest:digest, binding:current, phase })));
  };
  const extract = (value:unknown):Promise<Receipt> => {
    const i = hybridFields(value, ['store','epoch','sourceRef'], ['signal']);
    if (typeof i.store !== 'object' || i.store === null || types.isProxy(i.store) ||
        Object.getPrototypeOf(i.store) !== MemoryStore.prototype || Reflect.ownKeys(i.store).length !== 0) fail('MEMORY_HOST_STORE');
    const store = i.store as MemoryStore;
    // Core callers may pass a full Scope or an acceptEvent receipt; copy only the identity.
    const e = hybridFields(i.epoch, ['id','generation','consentRevision'],
      ['tenantId','subjectId','personaId','relationshipId','learningAllowed','runtimeEpoch']);
    const r = hybridFields(i.sourceRef, ['id','revision'], ['currentStatus']);
    const epoch:Epoch = Object.freeze({ id:hybridId(e.id), generation:hybridInteger(e.generation), consentRevision:hybridInteger(e.consentRevision) });
    const ref:SourceRef = Object.freeze({ id:hybridId(r.id), revision:hybridInteger(r.revision, 1) });
    const signal = signalValue(i.signal);
    // Exactly the current single bound event; a multi-source binding is never selected.
    if (current.sourceRefs.length !== 1 || epoch.id !== current.scopeId || epoch.generation !== current.generation ||
        epoch.consentRevision !== current.consentRevision || ref.id !== current.sourceRefs[0]!.id ||
        ref.revision !== current.sourceRefs[0]!.revision) fail('MEMORY_HOST_BINDING_MISMATCH');
    if (signal !== undefined && aborted(signal)) fail('HYBRID_ABORTED');
    if (selected !== null) fail('EXTRACTION_IN_PROGRESS');
    if (!active()) fail('HYBRID_CLOSED');
    permit('dispatch'); // Existing permission and an actual memory sample before any Store access.
    requireActive(signal);
    const scope = store.scope(epoch.id);
    requireActive(signal); // A Store access callback may have closed or cancelled this operation.
    if (!bound(scope)) fail('MEMORY_HOST_BINDING_MISMATCH');
    const begun = store.beginSelectedExtraction(epoch, ref);
    if ('receipt' in begun) {
      // Idempotent receipt: permission and runtime are rechecked; no HTTP request is sent.
      permit('replay');
      requireActive(signal);
      const currentScope = store.scope(epoch.id);
      requireActive(signal);
      if (!bound(currentScope)) fail('MEMORY_HOST_BINDING_MISMATCH');
      return Promise.resolve(begun.receipt);
    }
    const run:Selected = { jobId:begun.job.id, ctx:null, guards:0, dispatching:false, inFlight:false };
    selected = run;
    const operationSignal = signal === undefined ? extractionStop.signal : AbortSignal.any([extractionStop.signal, signal]);
    const result = extractMemoryJob(store, begun.job, adapter(run), operationSignal, { validateCurrent:guard(run) });
    // Logical return ends only this binding. The session keeps the physical lane and UNKNOWN.
    const release = ():void => { if (selected === run) selected = null; };
    void Promise.prototype.then.call(result, release, release);
    return result;
  };
  // Zero Store, network or persistent write; the candidate ref is not called valid here.
  const rebind = (value:unknown):'REBOUND' | 'UNCHANGED' => {
    const r = hybridFields(hybridFields(value, ['sourceRef']).sourceRef, ['id','revision']);
    const ref = { id:hybridId(r.id), revision:hybridInteger(r.revision, 1) };
    if (binding.sourceRefs.length !== 1) fail('MEMORY_HOST_BINDING_MISMATCH'); // Never multi-to-single.
    // The profile, namespace, scope, session, purpose, evaluation group and four epochs stay fixed.
    const next = validateHybridBinding({ ...binding, sourceRefs:[ref] });
    if (!active()) fail('HYBRID_CLOSED');
    if (busy()) fail('SOURCE_BUSY'); // The same ref too, before any hook, sample, Store or HTTP.
    permit('dispatch', next); // The original trusted hook over next and an actual memory sample.
    if (!active()) fail('HYBRID_CLOSED'); // A callback close or reentry has already tripped the Host.
    const held = current.sourceRefs[0]!;
    if (ref.id === held.id && ref.revision === held.revision) return 'UNCHANGED'; // Keeps the lease.
    session.rebind({ profile, binding:next });
    current = next;
    return 'REBOUND';
  };
  const arm = ():void => {
    if (!active()) return;
    const token = timerToken;
    timer = setTimeout(() => {
      if (!active() || token !== timerToken) return;
      timer = undefined;
      // Pressure supervision only. This literal true never authorizes inference;
      // each actual gate samples again with its original synchronous validator.
      check(() => true);
      arm();
    }, pollIntervalMs);
  };
  check(() => true); // An actual initial sample before any timer or public handle.
  arm();
  return Object.freeze({
    propose(input:Parameters<HybridInferenceSession['propose']>[0]):ReturnType<HybridInferenceSession['propose']> {
      noReentry(); inOperation = true;
      try { return track(requestIdOf(input), () => session.propose(input)); } finally { inOperation = false; }
    },
    extractSelected(input:Parameters<LinuxMemoryHybridHost['extractSelected']>[0]):Promise<Receipt> {
      try { noReentry(); } catch (error) { return Promise.reject(error); }
      inOperation = true;
      try { return extract(input); } catch (error) { return Promise.reject(error); } finally { inOperation = false; }
    },
    rebindSource(input:Parameters<LinuxMemoryHybridHost['rebindSource']>[0]):'REBOUND' | 'UNCHANGED' {
      noReentry(); inOperation = true;
      try { return rebind(input); } finally { inOperation = false; }
    },
    status(requestId:string):HybridStatus | null { noReentry(); return session.status(requestId); },
    snapshot():LinuxMemoryHybridHostSnapshot {
      return Object.freeze({ semantics:'OBSERVATION_ONLY_NOT_PERMISSION_OR_RESERVATION', state, reason,
        memory:admission.snapshot(), pollIntervalMs, timerArmed:timer !== undefined, fenceState, fenceReceipt, fenceFailure });
    },
    close():void { stop('CLOSED'); },
  });
}
