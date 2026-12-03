/** Exact CP1 counts: original local text tokenizer, plus an explicit same-N
 * preprocessing-only image path. Neither path generates an answer. The synchronous port is unchanged. */
import { createHash } from 'node:crypto';
import { Worker } from 'node:worker_threads';
import { types } from 'node:util';
import { summarizeRawImageMessages, RAW_IMAGE_LIMITS } from './raw-image-content.ts';
import type { TokenizerConfig } from '../scripts/cognitive-eval.ts';
import { TEACHER_TOKENIZER_ASSETS } from './corpus-teacher-tokenizer.ts';
import type { RawTextMessage } from './raw-text-http.ts';

// Production counter limits are independent of the evaluation/Host assembly import graph.
export const CP1_EXACT_COUNTER_LIMITS = Object.freeze({ counterMs:15000, counterCalls:192 });
export type ImageTokenizationOptions = Readonly<{
  /** Same pinned N service as generation. No client template or estimated image charge. */
  endpoint:string; model:string; maxModelLen:16384; timeoutMs:number;
}>;
export type ExactImageTokenization = Readonly<{ endpoint:string; model:string; maxModelLen:16384; thinking:'off'|'medium'|'high' }>;
const imageProvenance = new WeakMap<Function, ExactImageTokenization>();
/** Original counter identity only. No request, image, mutable routing or worker start. */
export function readExactImageTokenization(countMessages: (messages:readonly RawTextMessage[]) => number):ExactImageTokenization|null {
  return imageProvenance.get(countMessages) ?? null;
}
/** Only explicit null removes the miss-count gate; transport and count integrity remain bounded. */
export type PersistentExactCounterOptions = Readonly<{ maxMissAttempts?: number | null; imageTokenization?:ImageTokenizationOptions }>;
const UNLIMITED_CACHE_ENTRIES = 192;
function captureImageTokenization(value:unknown):ImageTokenizationOptions {
  if (typeof value !== 'object' || value === null || types.isProxy(value) ||
      ![Object.prototype,null].includes(Object.getPrototypeOf(value))) throw new Error('TOKENIZER_CONFIG');
  const keys = ['endpoint','model','maxModelLen','timeoutMs'], captured:Record<string,unknown> = Object.create(null);
  if (Reflect.ownKeys(value).length !== keys.length) throw new Error('TOKENIZER_CONFIG');
  for (const key of keys) {
    const descriptor = Object.getOwnPropertyDescriptor(value,key);
    if (!descriptor || !Object.hasOwn(descriptor,'value') || !descriptor.enumerable) throw new Error('TOKENIZER_CONFIG');
    captured[key] = descriptor.value;
  }
  const { endpoint, model, maxModelLen, timeoutMs } = captured;
  if (typeof endpoint !== 'string' || endpoint.length > 4096 || /[\u0000-\u0020\u007f]/u.test(endpoint) ||
      typeof model !== 'string' || model.length === 0 || /[\ud800-\udfff\u0000]/u.test(model) || Buffer.byteLength(model,'utf8') > 128 ||
      maxModelLen !== 16384 || typeof timeoutMs !== 'number' || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > CP1_EXACT_COUNTER_LIMITS.counterMs)
    throw new Error('TOKENIZER_CONFIG');
  let url:URL; try { url = new URL(endpoint); } catch { throw new Error('TOKENIZER_CONFIG'); }
  if (url.username || url.password || endpoint.includes('?') || endpoint.includes('#') || url.pathname !== '/tokenize' ||
      (url.protocol !== 'https:' && !(url.protocol === 'http:' && ['127.0.0.1','[::1]'].includes(url.hostname)))) throw new Error('TOKENIZER_CONFIG');
  return Object.freeze({ endpoint:url.href, model, maxModelLen, timeoutMs });
}
export type PersistentExactCounter = Readonly<{
  countMessages(messages: readonly RawTextMessage[]): number;
  /** Passive cumulative entries to the miss gate, including its rejected limit/size attempt. */
  missAttempts(): number;
  close(): Promise<void>;
}>;

export function createPersistentExactCounter(config: TokenizerConfig, thinking: 'off' | 'medium' | 'high',
  options: PersistentExactCounterOptions = {}): PersistentExactCounter {
  const requestedMaxMissAttempts = options.maxMissAttempts;
  const maxMissAttempts = requestedMaxMissAttempts === undefined ? CP1_EXACT_COUNTER_LIMITS.counterCalls : requestedMaxMissAttempts;
  if (maxMissAttempts !== null && (!Number.isSafeInteger(maxMissAttempts) || maxMissAttempts < 1 || maxMissAttempts > 4096))
    throw new Error('TOKENIZER_LIMIT');
  const captured = structuredClone(config), cache = new Map<string, number>();
  const imageTokenization = Object.hasOwn(options,'imageTokenization') ? captureImageTokenization(options.imageTokenization) : undefined;
  const imageControl = new Int32Array(new SharedArrayBuffer(16));
  let imageWorker:Worker | null = null, imageExit:Promise<void> | null = null;
  const control = new Int32Array(new SharedArrayBuffer(16));
  let worker: Worker | null = null, calls = 0, requestId = 0, closed = false, failed = false;
  let exit: Promise<void> | null = null;
  function stopWorkers():void { worker?.postMessage({ kind:'close' }); imageWorker?.postMessage({ kind:'close' }); }
  function unavailable(): never { failed = true; stopWorkers(); throw new Error('TOKENIZER_UNAVAILABLE'); }
  function start(): Worker {
    if (worker !== null) return worker;
    let next: Worker;
    try {
      next = new Worker(new URL('../workers/cp1/token-counter.mjs', import.meta.url), {
        workerData: { config: captured, thinking, assets: TEACHER_TOKENIZER_ASSETS,
          timeoutMs: CP1_EXACT_COUNTER_LIMITS.counterMs, maxMissAttempts, control: control.buffer },
      });
    } catch { return unavailable(); }
    next.on('error', () => { failed = true; });
    exit = new Promise<void>(resolve => next.once('exit', () => { failed = true; resolve(); }));
    next.unref(); worker = next; return next;
  }
  function startImage():Worker {
    if (imageWorker !== null) return imageWorker;
    if (imageTokenization === undefined) return unavailable();
    let next:Worker;
    try {
      next = new Worker(new URL('../workers/cp1/image-token-counter.mjs', import.meta.url), {
        workerData:{ config:{ pythonPath:captured.pythonPath,
          tokenization:{ ...imageTokenization, pythonVersion:captured.runtime.python } }, thinking,
          timeoutMs:imageTokenization.timeoutMs, maxMissAttempts, control:imageControl.buffer },
      });
    } catch { return unavailable(); }
    next.on('error', () => { failed = true; });
    imageExit = new Promise<void>(resolve => next.once('exit', () => { failed = true; resolve(); }));
    next.unref(); imageWorker = next; return next;
  }
  function countMessages(messages: readonly RawTextMessage[]): number {
    if (closed || failed) return unavailable();
    const withImages = messages.some(message => typeof message.content !== 'string');
    if (withImages) {
      if (imageTokenization === undefined) return unavailable();
      try { if (summarizeRawImageMessages(messages) === null) return unavailable(); }
      catch { return unavailable(); }
    }
    const encoded = JSON.stringify(messages), key = createHash('sha256').update(encoded, 'utf8').digest('hex');
    const known = cache.get(key); if (known !== undefined) return known;
    if (!Number.isSafeInteger(calls + 1)) return unavailable();
    calls++;
    if ((maxMissAttempts !== null && calls > maxMissAttempts) || Buffer.byteLength(encoded) > (withImages ? RAW_IMAGE_LIMITS.requestBytes : 524288)) {
      failed = true; stopWorkers(); throw new Error('TOKENIZER_LIMIT');
    }
    const current = withImages ? startImage() : start();
    const state = withImages ? imageControl : control;
    const timeoutMs = withImages ? imageTokenization!.timeoutMs : CP1_EXACT_COUNTER_LIMITS.counterMs;
    Atomics.store(state, 0, 0);
    // One synchronous request is outstanding: its positive Int32 IPC id may wrap, the cumulative count may not.
    requestId = requestId === 0x7fffffff ? 1 : requestId + 1;
    current.postMessage({ kind: 'count', id: requestId, encoded, messagesSha256: key });
    // A dedicated worker services Python while this original synchronous port waits.
    // No application callback or extra model opportunity runs inside the count.
    const until = performance.now() + timeoutMs;
    while (Atomics.load(state, 0) === 0) {
      const remaining = until - performance.now();
      if (remaining <= 0) return unavailable();
      Atomics.wait(state, 0, 0, remaining);
    }
    const count = Atomics.load(state, 1);
    if (Atomics.load(state, 0) !== 1 || Atomics.load(state, 2) !== requestId
      || count < 1 || count > (withImages ? 16384 : 1048576)) return unavailable();
    if (maxMissAttempts === null && cache.size >= UNLIMITED_CACHE_ENTRIES) {
      const oldest = cache.keys().next();
      if (!oldest.done) cache.delete(oldest.value);
    }
    cache.set(key, count); return count;
  }
  async function close(): Promise<void> {
    if (!closed) {
      closed = true; cache.clear();
      if (worker !== null) { worker.ref(); worker.postMessage({ kind: 'close' }); }
      if (imageWorker !== null) { imageWorker.ref(); imageWorker.postMessage({ kind:'close' }); }
    }
    if (exit !== null) await exit;
    if (imageExit !== null) await imageExit;
  }
  if (imageTokenization !== undefined) imageProvenance.set(countMessages, Object.freeze({
    endpoint:imageTokenization.endpoint, model:imageTokenization.model, maxModelLen:imageTokenization.maxModelLen, thinking }));
  return Object.freeze({ countMessages, missAttempts: () => calls, close });
}
