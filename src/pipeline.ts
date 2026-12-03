import { types } from 'node:util';
import type { Epoch, InferenceAdapter, Job, Receipt, Scope, SourceRef } from './contracts.ts';
import { MemoryStore } from './store.ts';
import { bounded, timeoutMs } from './runtime.ts';
import { fail, refs as validRefs } from './validation.ts';

/** Synchronous trusted currentness port for one frozen job. assertCurrent rechecks the
 * actual Store lease, source closure and initial runtime; the lease token stays private. */
export type MemoryJobCurrentnessContext = Readonly<{ jobId: string; assertCurrent(): Readonly<Scope> }>;

/** Provider-neutral extraction. The authority freezes sources before the async call. */
export async function extractMemory(store: MemoryStore, epoch: Epoch, refs: SourceRef[], provider: InferenceAdapter,
  signal = new AbortController().signal, options: { timeoutMs?: number } = {}): Promise<Receipt> {
  const duration = timeoutMs(options.timeoutMs ?? 30_000);
  signal.throwIfAborted();
  const job = store.beginJob(epoch, refs);
  return extractMemoryJob(store, job, provider, signal, { timeoutMs:duration });
}

// Observe only an ordinary native Promise through the intrinsic handler. Other values
// are denied without invoking a foreign then or accessor; this is not a JS sandbox.
function consumeDenied(value: unknown): void {
  if (!types.isPromise(value) || Object.getPrototypeOf(value) !== Promise.prototype ||
    Object.getOwnPropertyDescriptor(value, 'constructor') !== undefined) return;
  try { void Promise.prototype.then.call(value, undefined, () => undefined); } catch { /* still denied */ }
}
/** Minimal copy, so later caller mutation cannot relabel the epoch or refs. Exact refs
 * are only required with a currentness hook; older callers keep their structural input. */
function frozenJob(job: Job, exact: boolean): Job {
  const epoch = Object.freeze({ id:job.epoch.id, generation:job.epoch.generation, consentRevision:job.epoch.consentRevision });
  const sourceRefs = exact ? Object.freeze(validRefs(job.sourceRefs).map(ref => Object.freeze(ref))) : job.sourceRefs;
  return Object.freeze({ id:job.id, epoch, sourceRefs }) as Job;
}
function currentness(store: MemoryStore, job: Job, token: string,
  validate: (context: MemoryJobCurrentnessContext) => unknown): () => void {
  const runtimeEpoch = store.validateMemoryJobLease(job, token).runtimeEpoch;
  const context: MemoryJobCurrentnessContext = Object.freeze({ jobId:job.id, assertCurrent:(): Readonly<Scope> => {
    const scope = store.validateMemoryJobLease(job, token);
    if (scope.runtimeEpoch !== runtimeEpoch) fail('STALE_RUN');
    return scope;
  } });
  return () => {
    let result: unknown;
    try { result = Reflect.apply(validate, undefined, [context]); } catch { fail('MEMORY_JOB_CURRENTNESS_DENIED'); }
    if (result !== true) { consumeDenied(result); fail('MEMORY_JOB_CURRENTNESS_DENIED'); }
    // The hook may have revoked a source or reclaimed the lease before returning true.
    context.assertCurrent();
  };
}

export async function extractMemoryJob(store: MemoryStore, job: Job, provider: InferenceAdapter,
  signal = new AbortController().signal,
  options: { timeoutMs?: number; validateCurrent?: (context: MemoryJobCurrentnessContext) => unknown } = {}): Promise<Receipt> {
  let frozen = job;
  let token: string | undefined;
  try {
    const duration = timeoutMs(options.timeoutMs ?? 30_000);
    const validate = options.validateCurrent;
    if (validate !== undefined && (typeof validate !== 'function' || types.isProxy(validate))) fail('INVALID_INPUT');
    frozen = frozenJob(job, validate !== undefined);
    const epoch = frozen.epoch;
    signal.throwIfAborted();
    const lease = store.claimLease(epoch, frozen.id, Math.min(duration + 1000, 300_000));
    token = lease.token;
    // Same synchronous hook before evidence, before propose and before publish.
    const guard = validate === undefined ? undefined : currentness(store, frozen, token, validate);
    guard?.();
    signal.throwIfAborted();
    const selectedEvidence = store.jobEvidence(epoch, frozen.id, token);
    const proposal = await bounded(signal, duration, inner => provider.proposeMemory({ selectedEvidence, signal:inner }));
    signal.throwIfAborted();
    guard?.();
    signal.throwIfAborted();
    store.propose(epoch, frozen.id, token, proposal);
    guard?.();
    signal.throwIfAborted();
    const receipt = store.publish(epoch, frozen.id, token);
    // An entered Store transaction may commit despite cancellation in its callback.
    // Keep that durable receipt, but do not deliver it to the cancelled operation.
    signal.throwIfAborted();
    return receipt;
  } catch (error) {
    store.abandonJob(frozen, token);
    throw error;
  }
}
