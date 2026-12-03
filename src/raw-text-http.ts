import { createHash } from 'node:crypto';
import { types } from 'node:util';
import { processClock } from './passive-time.ts';
import { captureRawImageContent, summarizeRawImageMessages, RAW_IMAGE_INPUT_PROFILE, RAW_IMAGE_LIMITS } from './raw-image-content.ts';
import type { RawTextContentPart } from './raw-image-content.ts';
export type { RawTextContentPart } from './raw-image-content.ts';
import { enrollRawTextWorker, RAW_TEXT_WORKER_RECEIPT_HEADER } from './raw-text-worker-receipt.ts';
import type { RawTextWorkerEnrollment } from './raw-text-worker-receipt.ts';
import { CoreError, fail } from './validation.ts';
import { createRawTextDiagnosticState, observeRawTextJson, rawTextDiagnosticFailure,
  RAW_TEXT_VLLM_ENVELOPE_FIELDS, RAW_TEXT_VLLM_CHOICE_FIELDS } from './raw-text-diagnostics.ts';
import type { RawTextDiagnosticState, RawTextHttpDiagnostic } from './raw-text-diagnostics.ts';
import type { RawTextRequestObservation } from './native-seven-observation-types.ts';
export { RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES } from './raw-text-diagnostics.ts';
export type { RawTextHttpDiagnostic } from './raw-text-diagnostics.ts';

export type RawTextMessage = Readonly<{ role:'system' | 'user'; content:string | readonly RawTextContentPart[] }>;
export type RawTextJsonValue = null | boolean | number | string | readonly RawTextJsonValue[] | RawTextJsonObject;
export type RawTextJsonObject = Readonly<{ [key:string]:RawTextJsonValue }>;
export type RawTextJsonSchemaFormat = Readonly<{
  type:'json_schema';
  json_schema:Readonly<{ name:string; strict:true; schema:RawTextJsonObject }>;
}>;
/** Request-parameter attenuation only; never admission, an extra call or an execution receipt. */
export type RawTextCallEffort = Readonly<{
  maxTokens:number;
  /** Requires the original recipe; may not exceed its off < medium < high ceiling. */
  thinking?:RawTextRequestRecipe['thinking'];
}>;
export type RawTextStream = Readonly<{ kind:'first-clause-v1'; onContent(delta:string):void;
  /** Stop uncommitted continuation immediately; this is not physical HTTP settlement. */
  onFailure?():void }>;
/** Effective, captured foreground request; supplied only to the trusted synchronous RAM selector. */
export type RawTextPreparationTarget = Readonly<{ requestId:string; model:string; messages:readonly RawTextMessage[];
  maxTokens:number; requestRecipe?:RawTextRequestRecipe; responseFormat?:RawTextJsonSchemaFormat; stream?:'first-clause-v1' }>;
/** Local expiry is the original processClock/performance.now deadline, never a wire TTL. */
export type RawTextPreparedCandidate = Readonly<{ version:1; targetKey:string; tokens:readonly number[];
  vocabularySize:number; expiresAtProcessMs:number }>;
export type RawTextPreparationSelector = (target:RawTextPreparationTarget) => RawTextPreparedCandidate | null;
export interface RawTextPort {
  generate(input:Readonly<{ requestId:string; messages:readonly RawTextMessage[]; signal:AbortSignal;
    validateBeforeSend:() => unknown; effort?:RawTextCallEffort; responseFormat?:RawTextJsonSchemaFormat; stream?:RawTextStream;
    responsePreparation?:RawTextPreparationSelector }>): Promise<string>;
}
export type RawTextHttpDiagnosticHandle = Readonly<{ port:RawTextPort; snapshot:() => RawTextHttpDiagnostic | null }>;
export type RawTextResponseProfile = 'strict-openai-final-v1' | 'vllm-0.31-final-v1';
export type RawTextRequestRecipe = Readonly<{
  kind: 'nemotron-3.5-vllm-text-v1';
  thinking: 'off' | 'medium' | 'high';
  temperature: number;
  topP: number;
}>;
export type RawTextHttpConfig = Readonly<{ endpoint:string; model:string; protocol:'openai-chat-completions';
  responseProfile?:RawTextResponseProfile; requestRecipe?:RawTextRequestRecipe;
  /** Raises only actual image requests; the original maxRequestBytes still bounds text-only calls. */
  imageInputProfile?:typeof RAW_IMAGE_INPUT_PROFILE;
  maxRequestBytes?:number; maxResponseBytes?:number; maxFinalBytes?:number; maxTokens?:number }>;
export const RAW_TEXT_HTTP_LIMITS = Object.freeze({ requestBytes:131072, responseBytes:65536, finalBytes:16384, messages:64 });
/** Explicit larger outputs for structured formation; omitted config keeps the original defaults above. */
export const RAW_TEXT_HTTP_MAX_OUTPUT = Object.freeze({ responseBytes:131072, finalBytes:32768, tokens:8192 });
// First-clause wire allowance, separate from both final content and legacy JSON response limits:
// F=16,384; 6F for worst-case JSON escaping, 512F for up to one nonempty event per
// content byte, plus 64 KiB for role/usage/stop/DONE. This fixed 8,552,448-byte total
// does not promise unlimited metadata, empty events or heartbeats. No output/token budget is raised.
const FIRST_CLAUSE_SSE_WIRE_BYTES = RAW_TEXT_HTTP_LIMITS.finalBytes * (6 + 512) + RAW_TEXT_HTTP_LIMITS.responseBytes;
// The public S3 fixture records null for these vendor fields. Only absent/null
// is admitted; native acceptance of this exact port remains separate.
const vllmEnvelopeFields = RAW_TEXT_VLLM_ENVELOPE_FIELDS;
const vllmChoiceFields = RAW_TEXT_VLLM_CHOICE_FIELDS;

type RawRequestObservationState = {
  value: { -readonly [K in keyof RawTextRequestObservation]: RawTextRequestObservation[K] };
  signal: AbortSignal | undefined;
};
type FirstClauseTimingState = {
  requestId:string;
  rawCallAtMs:number;
  postInvokedAtMs:number | null;
  firstSseContentAtMs:number | null;
  sseDoneAtMs:number | null;
  responseEofAtMs:number | null;
};
export type RawTextFirstClauseTiming = Readonly<FirstClauseTimingState>;
type RawCallObservations = { observation:RawRequestObservationState | undefined; timing:FirstClauseTimingState | undefined };
// Numeric stream timing and opt-in body diagnostics share the original port/Promise identity.
const originalCalls = new WeakMap<RawTextPort, WeakMap<Promise<string>, RawCallObservations>>();
export function readRawTextFirstClauseTiming(port:RawTextPort, originalPromise:Promise<string>):RawTextFirstClauseTiming | null {
  const timing = originalCalls.get(port)?.get(originalPromise)?.timing;
  return timing === undefined ? null : Object.freeze({ ...timing });
}
/** Read only the explicitly opted-in factory pair; wrappers/default factories remain unavailable. */
export function readRawTextRequestObservation(port:RawTextPort, originalPromise:Promise<string>):RawTextRequestObservation | null {
  const state = originalCalls.get(port)?.get(originalPromise)?.observation;
  if (!state) return null;
  const diagnostic = state.value.diagnostic;
  return Object.freeze({ ...state.value, diagnostic:diagnostic === null ? null : Object.freeze({ ...diagnostic,
    abortObserved:diagnostic.abortObserved || (!diagnostic.settled && state.signal !== undefined && aborted(state.signal)),
  }) });
}
function createRequestObservation():RawRequestObservationState {
  return { signal:undefined, value:{ requestId:null, actualBodyUtf8:null, actualBodyUtf8Sha256:null,
    actualBodyUtf8Bytes:null, actualMaxTokens:null, responseBodySha256:null, responseBodyBytes:null,
    returnedContentUtf8Sha256:null, returnedContentUtf8Bytes:null, sendGate:'NOT_REACHED',
    postInvocationCount:0, settlement:'NOT_OBSERVED', diagnostic:null } };
}
// NUL is valid UTF-8 text. A lone surrogate has no exact UTF-8 representation;
// do not hash a replacement character or impose a separate JSON/text policy.
function exactUtf8Digest(text:string):{ sha256:string; bytes:number } | null {
  if (/[\ud800-\udfff]/u.test(text)) return null;
  try { return { sha256:createHash('sha256').update(text, 'utf8').digest('hex'), bytes:Buffer.byteLength(text, 'utf8') }; }
  catch { return null; } // Optional observation never changes original acceptance or settlement.
}
function observeFullResponse(state:RawRequestObservationState, chunks:readonly Uint8Array[], length:number):void {
  try {
    // These are the original reader's bounded, owned copies. No tee, second read,
    // provider string retention, or saturated diagnostic counter supplies this hash.
    if (!Number.isSafeInteger(length) || length < 0 || chunks.reduce((total, chunk) => total + chunk.byteLength, 0) !== length) return;
    const hash = createHash('sha256');
    for (const chunk of chunks) hash.update(chunk);
    state.value.responseBodySha256 = hash.digest('hex');
    state.value.responseBodyBytes = length;
  } catch { /* Observation failure must not replace the original response/error. */ }
}

// Dependencies and JavaScript intrinsics are trusted in-process code. No environment,
// endpoint discovery, logger, retry, tools or physical-stop claim. Explicit first-clause streaming keeps the original terminal Promise.
function record(value:unknown, required:readonly string[], optional:readonly string[] = []): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || types.isProxy(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('RAW_TEXT_SHAPE');
  const keys = Reflect.ownKeys(value);
  if (keys.length > required.length + optional.length || required.some(key => !Object.hasOwn(value, key))) fail('RAW_TEXT_SHAPE');
  const out:Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    if (typeof key !== 'string' || ![...required, ...optional].includes(key)) fail('RAW_TEXT_SHAPE');
    const d = Object.getOwnPropertyDescriptor(value, key)!;
    if (!Object.hasOwn(d, 'value') || !d.enumerable) fail('RAW_TEXT_SHAPE');
    out[key] = d.value as unknown;
  }
  return out;
}
function string(value:unknown, max:number): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > max ||
      /[\ud800-\udfff\u0000]/u.test(value) || Buffer.byteLength(value, 'utf8') > max) fail('RAW_TEXT_STRING');
  return value;
}
function limit(value:unknown, hard:number): number {
  if (value === undefined) return hard;
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1 || value > hard) fail('RAW_TEXT_LIMIT');
  return value;
}
function responseProfileValue(value:unknown): RawTextResponseProfile {
  if (value === undefined || value === 'strict-openai-final-v1') return 'strict-openai-final-v1';
  if (value === 'vllm-0.31-final-v1') return 'vllm-0.31-final-v1';
  return fail('RAW_TEXT_RESPONSE_PROFILE');
}
function imageProfileValue(value:unknown):typeof RAW_IMAGE_INPUT_PROFILE {
  if (value !== RAW_IMAGE_INPUT_PROFILE) fail('RAW_IMAGE_PROFILE');
  return value;
}
function requestRecipeValue(value:unknown): RawTextRequestRecipe {
  const r = record(value, ['kind','thinking','temperature','topP']);
  if (r.kind !== 'nemotron-3.5-vllm-text-v1' ||
      (r.thinking !== 'off' && r.thinking !== 'medium' && r.thinking !== 'high') ||
      typeof r.temperature !== 'number' || !Number.isFinite(r.temperature) || r.temperature < 0 || r.temperature > 2 ||
      typeof r.topP !== 'number' || !Number.isFinite(r.topP) || r.topP <= 0 || r.topP > 1) fail('RAW_TEXT_REQUEST_RECIPE');
  return Object.freeze({ kind:r.kind, thinking:r.thinking, temperature:r.temperature, topP:r.topP });
}
function callEffortValue(value:unknown, maxTokens:number, recipe:RawTextRequestRecipe | undefined):RawTextCallEffort {
  const e = record(value, ['maxTokens'], ['thinking']);
  // Unlike the optional config limit, an explicitly undefined call cap has no default.
  if (typeof e.maxTokens !== 'number' || !Number.isSafeInteger(e.maxTokens) ||
      e.maxTokens < 1 || e.maxTokens > maxTokens) fail('RAW_TEXT_LIMIT');
  if (!Object.hasOwn(e, 'thinking')) return Object.freeze({ maxTokens:e.maxTokens });
  if ((e.thinking !== 'off' && e.thinking !== 'medium' && e.thinking !== 'high') || recipe === undefined ||
      (recipe.thinking === 'off' && e.thinking !== 'off') ||
      (recipe.thinking === 'medium' && e.thinking === 'high')) fail('RAW_TEXT_REQUEST_RECIPE');
  return Object.freeze({ maxTokens:e.maxTokens, thinking:e.thinking });
}
/** Capture JSON data, not executable objects. Schema keywords are left to the server.
 * Bounds: 32 container levels, 16,384 values, and the original request byte ceiling. */
export function captureRawTextJsonSchemaFormat(value:unknown):RawTextJsonSchemaFormat {
  const format = record(value, ['type','json_schema']), definition = record(format.json_schema, ['name','strict','schema']);
  if (format.type !== 'json_schema' || definition.strict !== true) fail('RAW_TEXT_RESPONSE_FORMAT');
  const name = string(definition.name, 128);
  if (typeof definition.schema !== 'object' || definition.schema === null || types.isProxy(definition.schema) ||
      Array.isArray(definition.schema)) fail('RAW_TEXT_RESPONSE_FORMAT');
  let nodes = 0, bytes = 0;
  const active = new WeakSet<object>();
  const charge = (amount:number):void => { bytes += amount; if (bytes > RAW_TEXT_HTTP_LIMITS.requestBytes) fail('RAW_TEXT_REQUEST_TOO_LARGE'); };
  const jsonString = (text:string):void => {
    if (text.length > RAW_TEXT_HTTP_LIMITS.requestBytes) fail('RAW_TEXT_REQUEST_TOO_LARGE');
    if (/[\ud800-\udfff]/u.test(text)) fail('RAW_TEXT_RESPONSE_FORMAT');
    charge(Buffer.byteLength(JSON.stringify(text), 'utf8'));
  };
  const copy = (item:unknown, depth:number):RawTextJsonValue => {
    if (++nodes > 16384) fail('RAW_TEXT_RESPONSE_FORMAT');
    if (item === null || typeof item === 'boolean') { charge(item === null ? 4 : item ? 4 : 5); return item; }
    if (typeof item === 'string') { jsonString(item); return item; }
    if (typeof item === 'number') {
      if (!Number.isFinite(item)) fail('RAW_TEXT_RESPONSE_FORMAT');
      charge(JSON.stringify(item).length); return item;
    }
    if (typeof item !== 'object' || types.isProxy(item) || depth >= 32 || active.has(item)) fail('RAW_TEXT_RESPONSE_FORMAT');
    active.add(item);
    const array = Array.isArray(item), prototype = Object.getPrototypeOf(item), keys = Reflect.ownKeys(item);
    if (array ? prototype !== Array.prototype : ![Object.prototype,null].includes(prototype)) fail('RAW_TEXT_RESPONSE_FORMAT');
    if (keys.length > 16384) fail('RAW_TEXT_RESPONSE_FORMAT');
    charge(2);
    if (array) {
      if (keys.length !== item.length + 1) fail('RAW_TEXT_RESPONSE_FORMAT');
      const result:RawTextJsonValue[] = [];
      for (let index = 0; index < item.length; index++) {
        const descriptor = Object.getOwnPropertyDescriptor(item, String(index));
        if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail('RAW_TEXT_RESPONSE_FORMAT');
        if (index !== 0) charge(1);
        result.push(copy(descriptor.value, depth + 1));
      }
      active.delete(item); return Object.freeze(result);
    }
    const result:Record<string,RawTextJsonValue> = Object.create(null);
    for (const [index,key] of keys.entries()) {
      if (typeof key !== 'string') fail('RAW_TEXT_RESPONSE_FORMAT');
      const descriptor = Object.getOwnPropertyDescriptor(item, key)!;
      if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail('RAW_TEXT_RESPONSE_FORMAT');
      if (index !== 0) charge(1);
      jsonString(key); charge(1); result[key] = copy(descriptor.value, depth + 1);
    }
    active.delete(item); return Object.freeze(result);
  };
  const schema = copy(definition.schema, 0) as RawTextJsonObject;
  const captured = Object.freeze({ type:'json_schema' as const, json_schema:Object.freeze({ name, strict:true as const, schema }) });
  if (Buffer.byteLength(JSON.stringify(captured), 'utf8') > RAW_TEXT_HTTP_LIMITS.requestBytes) fail('RAW_TEXT_REQUEST_TOO_LARGE');
  return captured;
}

function preparedCandidate(value:unknown):RawTextPreparedCandidate {
  const c = record(value, ['version','targetKey','tokens','vocabularySize','expiresAtProcessMs']);
  if (c.version !== 1 || typeof c.vocabularySize !== 'number' || !Number.isSafeInteger(c.vocabularySize)
    || c.vocabularySize < 1 || typeof c.expiresAtProcessMs !== 'number' || !Number.isFinite(c.expiresAtProcessMs)
    || c.expiresAtProcessMs < 0 || c.expiresAtProcessMs > Number.MAX_SAFE_INTEGER) fail('RAW_TEXT_PREPARATION');
  const targetKey = string(c.targetKey, 512);
  if (/[\u0000-\u001f\u007f-\u009f]/u.test(targetKey)) fail('RAW_TEXT_PREPARATION');
  const tokens = c.tokens;
  if (!Array.isArray(tokens) || types.isProxy(tokens) || Object.getPrototypeOf(tokens) !== Array.prototype
    || tokens.length < 1 || tokens.length > 64 || Reflect.ownKeys(tokens).length !== tokens.length + 1) fail('RAW_TEXT_PREPARATION');
  const captured:number[] = [];
  for (let index = 0; index < tokens.length; index++) {
    const d = Object.getOwnPropertyDescriptor(tokens, String(index));
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable || typeof d.value !== 'number'
      || !Number.isSafeInteger(d.value) || d.value < 0 || d.value >= c.vocabularySize) fail('RAW_TEXT_PREPARATION');
    captured.push(d.value as number);
  }
  return Object.freeze({ version:1, targetKey, tokens:Object.freeze(captured), vocabularySize:c.vocabularySize,
    expiresAtProcessMs:c.expiresAtProcessMs });
}
type RawTextSerializationInput = Readonly<{ model:string; messages:readonly RawTextMessage[]; maxTokens:number;
  requestRecipe?:RawTextRequestRecipe; responseFormat?:RawTextJsonSchemaFormat; imageInputProfile?:typeof RAW_IMAGE_INPUT_PROFILE; stream?:'first-clause-v1'; responsePreparation?:RawTextPreparedCandidate }>;
function serializeCapturedRawTextRequest(input:RawTextSerializationInput, requestBytes:number = RAW_TEXT_HTTP_LIMITS.requestBytes):string {
  const { model, messages, maxTokens, requestRecipe, responseFormat } = input;
  const body = JSON.stringify({ model, stream:input.stream === 'first-clause-v1', max_tokens:maxTokens, messages,
    ...(input.stream === undefined ? {} : { stream_options:{ include_usage:true } }),
    ...(requestRecipe === undefined ? {} : { temperature:requestRecipe.temperature, top_p:requestRecipe.topP,
      chat_template_kwargs:{ enable_thinking:requestRecipe.thinking !== 'off', medium_effort:requestRecipe.thinking === 'medium' } }),
    ...(responseFormat === undefined ? {} : { response_format:responseFormat }),
    ...(input.responsePreparation === undefined ? {} : { vllm_xargs:{ response_preparation_version:1,
      response_preparation_tokens:input.responsePreparation.tokens, response_preparation_target_key:input.responsePreparation.targetKey } }) });
  if (Buffer.byteLength(body, 'utf8') > requestBytes) fail('RAW_TEXT_REQUEST_TOO_LARGE');
  return body;
}

/** Pure wire preparation only; no transport, authority or per-port effort admission. */
export function serializeRawTextRequest(input:RawTextSerializationInput):string {
  const r = record(input, ['model','messages','maxTokens'], ['requestRecipe','responseFormat','imageInputProfile','stream','responsePreparation']);
  if (Object.hasOwn(r,'stream') && r.stream !== 'first-clause-v1') fail('RAW_TEXT_SHAPE');
  const imageInputProfile = Object.hasOwn(r,'imageInputProfile') ? imageProfileValue(r.imageInputProfile) : undefined;
  const model = string(r.model, 128);
  if (typeof r.maxTokens !== 'number') fail('RAW_TEXT_LIMIT');
  const maxTokens = limit(r.maxTokens, RAW_TEXT_HTTP_MAX_OUTPUT.tokens), capturedMessages = messages(r.messages, RAW_TEXT_HTTP_LIMITS.requestBytes, imageInputProfile);
  const withImages = capturedMessages.some(message => typeof message.content !== 'string');
  const requestRecipe = Object.hasOwn(r, 'requestRecipe') ? requestRecipeValue(r.requestRecipe) : undefined;
  const responseFormat = Object.hasOwn(r, 'responseFormat') ? captureRawTextJsonSchemaFormat(r.responseFormat) : undefined;
  return serializeCapturedRawTextRequest({ model, messages:capturedMessages, maxTokens,
    ...(requestRecipe === undefined ? {} : { requestRecipe }), ...(responseFormat === undefined ? {} : { responseFormat }),
    ...(r.stream === undefined ? {} : { stream:'first-clause-v1' as const }),
    ...(Object.hasOwn(r, 'responsePreparation') ? { responsePreparation:preparedCandidate(r.responsePreparation) } : {}) },
    withImages ? RAW_IMAGE_LIMITS.requestBytes : RAW_TEXT_HTTP_LIMITS.requestBytes);
}
const nativeAborted = Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!;
const ownDescriptor = Object.getOwnPropertyDescriptor, hasOwn = Object.hasOwn;
function ownedAbortReader():(signal:AbortSignal) => boolean {
  const live = new AbortController().signal, retired = AbortSignal.abort(null);
  const slots = Object.getOwnPropertySymbols(live).filter(slot => slot.description === 'kAborted' &&
    ownDescriptor(live, slot)?.value === false && ownDescriptor(retired, slot)?.value === true);
  const slot = slots[0];
  if (slots.length !== 1 || slot === undefined) return fail('RAW_TEXT_SIGNAL');
  return signal => {
    const state = ownDescriptor(signal, slot);
    if (!state || !hasOwn(state, 'value') || typeof state.value !== 'boolean') return fail('RAW_TEXT_SIGNAL');
    return state.value;
  };
}
function signalValue(value:unknown): AbortSignal {
  if (typeof value !== 'object' || value === null || types.isProxy(value) ||
      Object.getPrototypeOf(value) !== AbortSignal.prototype) fail('RAW_TEXT_SIGNAL');
  try { Reflect.apply(nativeAborted, value, []); }
  catch { fail('RAW_TEXT_SIGNAL'); }
  return value as AbortSignal;
}
function aborted(signal:AbortSignal): boolean {
  try { return Reflect.apply(nativeAborted, signal, []) === true; } catch { return fail('RAW_TEXT_SIGNAL'); }
}
function requireActive(signal:AbortSignal): void { if (aborted(signal)) fail('RAW_TEXT_ABORTED'); }
function plainPromise(value:unknown): value is Promise<unknown> {
  return types.isPromise(value) && Object.getPrototypeOf(value) === Promise.prototype &&
    !Object.hasOwn(value, 'then') && !Object.hasOwn(value, 'constructor');
}
const ignore = ():void => {};
const nativePromiseSpecies = Object.getOwnPropertyDescriptor(Promise, Symbol.species)!.get!;
// A foreign realm has distinct intrinsics. Native source comparison is only for attaching a
// rejection observer, never for authorization or accepting a transport settlement witness.
function sameIntrinsic(value:unknown, local:Function):boolean {
  return value === local || (typeof value === 'function' && !types.isProxy(value) &&
    Function.prototype.toString.call(value) === Function.prototype.toString.call(local));
}
function descriptorInChain(value:object, key:PropertyKey):PropertyDescriptor | null | undefined {
  for (let o:object | null = value; o !== null; o = Object.getPrototypeOf(o) as object | null) {
    if (types.isProxy(o)) return null;
    const d = Object.getOwnPropertyDescriptor(o, key); if (d) return d;
  }
}
// Never adopt an invalid witness. Native then ignores a shadowed `then` but normally runs
// species construction. Shadow that lookup synchronously for exotic, shadowable instances;
// the original descriptor is restored before returning to either caller.
function observeNative(value:unknown): boolean {
  if (!types.isPromise(value)) return false;
  const own = Object.getOwnPropertyDescriptor(value, 'constructor');
  if ((own || Object.getPrototypeOf(value) !== Promise.prototype) &&
      (own ? own.configurable || own.writable : Object.isExtensible(value))) {
    Object.defineProperty(value, 'constructor', own ? { value:undefined } : { value:undefined, configurable:true });
    try { void Promise.prototype.then.call(value, ignore, ignore); }
    finally { if (own) Object.defineProperty(value, 'constructor', own); else Reflect.deleteProperty(value, 'constructor'); }
    return true;
  }
  const ctor = descriptorInChain(value, 'constructor');
  if (ctor === null || (ctor && !Object.hasOwn(ctor, 'value'))) return true;
  const c = ctor?.value as unknown;
  if (c !== undefined) {
    if ((typeof c !== 'function' && (typeof c !== 'object' || c === null)) || types.isProxy(c)) return true;
    const species = descriptorInChain(c, Symbol.species);
    if (species === null || (species && (Object.hasOwn(species, 'value') ?
      !(species.value == null || sameIntrinsic(species.value, Promise)) :
      !(sameIntrinsic(species.get, nativePromiseSpecies) && sameIntrinsic(c, Promise))))) return true;
  }
  void Promise.prototype.then.call(value, ignore, ignore);
  return true;
}
function consumeDenied(value:unknown): void {
  if (observeNative(value) || value === null || (typeof value !== 'object' && typeof value !== 'function') || types.isProxy(value)) return;
  // Observe ordinary rejected thenables without granting a denied result a getter/proxy callback.
  const then = Object.getOwnPropertyDescriptor(value, 'then')?.value as unknown;
  if (typeof then === 'function' && !types.isProxy(then)) observeNative(Reflect.apply(then, value, [ignore, ignore]));
}
function gate(validate:() => unknown): void {
  let allowed = false;
  try { const result = validate(); allowed = result === true; if (!allowed) consumeDenied(result); }
  catch { allowed = false; }
  if (!allowed) fail('RAW_TEXT_SEND_DENIED');
}
function messages(value:unknown, maxBytes:number, imageInputProfile?:typeof RAW_IMAGE_INPUT_PROFILE): RawTextMessage[] {
  if (!Array.isArray(value) || types.isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype ||
      value.length < 1 || value.length > RAW_TEXT_HTTP_LIMITS.messages || Reflect.ownKeys(value).length !== value.length + 1) fail('RAW_TEXT_SHAPE');
  const result:RawTextMessage[] = [];
  let imagePairs = 0;
  for (let index = 0; index < value.length; index++) {
    const descriptor = Object.getOwnPropertyDescriptor(value, String(index));
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail('RAW_TEXT_SHAPE');
    const item = record(descriptor.value, ['role','content']);
    if (item.role !== 'system' && item.role !== 'user') fail('RAW_TEXT_SHAPE');
    if (typeof item.content === 'string' || imageInputProfile === undefined) {
      result.push({ role:item.role, content:string(item.content, maxBytes) });
    } else {
      if (item.role !== 'user' || ++imagePairs > 1) fail('RAW_IMAGE_SHAPE');
      result.push(Object.freeze({ role:'user', content:captureRawImageContent(item.content) }));
    }
  }
  return result;
}
function finalText(raw:string, maxBytes:number, responseProfile:RawTextResponseProfile, diagnostic?:RawTextDiagnosticState): string {
  let parsed:unknown;
  if (diagnostic) diagnostic.stage = 'JSON';
  try { parsed = JSON.parse(raw) as unknown; }
  catch { if (diagnostic) diagnostic.json = 'INVALID'; fail('RAW_TEXT_RESPONSE_INVALID'); }
  if (diagnostic) { diagnostic.json = 'PARSED'; observeRawTextJson(diagnostic, parsed); diagnostic.stage = 'ENVELOPE'; }
  const vendorEnvelope = responseProfile === 'vllm-0.31-final-v1' ? vllmEnvelopeFields : [];
  const vendorChoice = responseProfile === 'vllm-0.31-final-v1' ? vllmChoiceFields : [];
  const envelope = record(parsed, ['choices'], ['id','object','created','model','usage','system_fingerprint','service_tier', ...vendorEnvelope]);
  for (const name of vendorEnvelope) if (Object.hasOwn(envelope, name) && envelope[name] !== null) fail('RAW_TEXT_RESPONSE_INVALID');
  if (diagnostic) diagnostic.stage = 'CHOICES';
  if (!Array.isArray(envelope.choices) || envelope.choices.length !== 1) fail('RAW_TEXT_RESPONSE_INVALID');
  if (diagnostic) diagnostic.stage = 'CHOICE';
  const choice = record(envelope.choices[0], ['index','message','finish_reason'], ['logprobs', ...vendorChoice]);
  for (const name of vendorChoice) if (Object.hasOwn(choice, name) && choice[name] !== null) fail('RAW_TEXT_RESPONSE_INVALID');
  if (diagnostic) diagnostic.stage = 'FINISH_REASON';
  if (choice.index !== 0 || choice.finish_reason !== 'stop') fail('RAW_TEXT_RESPONSE_INVALID');
  if (diagnostic) diagnostic.stage = 'MESSAGE';
  const message = record(choice.message, ['role','content'],
    ['refusal','annotations','tool_calls','function_call','audio','reasoning','reasoning_content']);
  if (diagnostic) diagnostic.stage = 'MESSAGE_POLICY';
  if (message.role !== 'assistant' ||
      (message.refusal !== undefined && message.refusal !== null) ||
      (message.function_call !== undefined && message.function_call !== null) ||
      (message.audio !== undefined && message.audio !== null) ||
      (message.tool_calls !== undefined && message.tool_calls !== null && (!Array.isArray(message.tool_calls) || message.tool_calls.length !== 0)) ||
      (message.annotations !== undefined && !(responseProfile === 'vllm-0.31-final-v1' && message.annotations === null) &&
        (!Array.isArray(message.annotations) || message.annotations.length !== 0))) fail('RAW_TEXT_RESPONSE_INVALID');
  if (diagnostic) diagnostic.stage = 'REASONING';
  for (const name of ['reasoning','reasoning_content']) {
    if (message[name] !== undefined && message[name] !== null && typeof message[name] !== 'string') fail('RAW_TEXT_RESPONSE_INVALID');
  }
  // Provider metadata is not final text, authority or loaded-asset evidence.
  // Opt-in structural diagnostics only expose finite categories and unverified
  // numeric usage; private reasoning is never returned.
  if (diagnostic) diagnostic.stage = 'FINAL_TEXT';
  return string(message.content, maxBytes);
}

/** Bounded SSE transport content only. Complete cognitive-frame admission belongs to its separate codec. */
function firstClauseStream(value:unknown):RawTextStream {
  const s = record(value, ['kind','onContent'], ['onFailure']);
  if (s.kind !== 'first-clause-v1' || typeof s.onContent !== 'function' || types.isProxy(s.onContent)
    || types.isAsyncFunction(s.onContent)) fail('RAW_TEXT_SHAPE');
  if (s.onFailure !== undefined && (typeof s.onFailure !== 'function' || types.isProxy(s.onFailure)
    || types.isAsyncFunction(s.onFailure))) fail('RAW_TEXT_SHAPE');
  return Object.freeze({ kind:s.kind, onContent:s.onContent as RawTextStream['onContent'],
    ...(s.onFailure === undefined ? {} : { onFailure:s.onFailure as () => void }) });
}
function sseContent(stream:RawTextStream, maxBytes:number, profile:RawTextResponseProfile,
  diagnostic:RawTextDiagnosticState | undefined, timing:FirstClauseTimingState | undefined,
  checkLive:(failure:'RAW_TEXT_NETWORK') => void) {
  let pending = '', data:string[] = [], content = '', done = false, stopped = false;
  let usage:unknown = undefined, id:unknown = undefined, model:unknown = undefined;
  const vendorEnvelope = profile === 'vllm-0.31-final-v1' ? vllmEnvelopeFields : [];
  const vendorChoice = profile === 'vllm-0.31-final-v1' ? vllmChoiceFields : [];
  const event = (raw:string) => {
    if (done) fail('RAW_TEXT_RESPONSE_INVALID');
    if (raw === '[DONE]') {
      if (!stopped) fail('RAW_TEXT_RESPONSE_INVALID');
      done = true;
      if (timing) timing.sseDoneAtMs = processClock();
      return;
    }
    let parsed:unknown;
    try { parsed = JSON.parse(raw) as unknown; }
    catch { if (diagnostic) diagnostic.json = 'INVALID'; fail('RAW_TEXT_RESPONSE_INVALID'); }
    const e = record(parsed, ['choices'], ['id','object','created','model','usage','system_fingerprint','service_tier', ...vendorEnvelope]);
    for (const k of vendorEnvelope) if (Object.hasOwn(e,k) && e[k] !== null) fail('RAW_TEXT_RESPONSE_INVALID');
    if (e.object !== undefined && e.object !== 'chat.completion.chunk') fail('RAW_TEXT_RESPONSE_INVALID');
    if (e.id !== undefined) { if (typeof e.id !== 'string' || (id !== undefined && id !== e.id)) fail('RAW_TEXT_RESPONSE_INVALID'); id = e.id; }
    if (e.model !== undefined) { if (typeof e.model !== 'string' || (model !== undefined && model !== e.model)) fail('RAW_TEXT_RESPONSE_INVALID'); model = e.model; }
    if (!Array.isArray(e.choices) || e.choices.length > 1) fail('RAW_TEXT_RESPONSE_INVALID');
    if (e.usage !== undefined && e.usage !== null) {
      if (usage !== undefined) fail('RAW_TEXT_RESPONSE_INVALID');
      usage = e.usage;
    }
    if (diagnostic) {
      diagnostic.json = 'PARSED';
      // These are actual parsed event fields; missing usage remains unobserved/null, never a fabricated zero.
      const previous = { usageKind:diagnostic.usageKind, promptTokens:diagnostic.promptTokens,
        completionTokens:diagnostic.completionTokens, totalTokens:diagnostic.totalTokens };
      observeRawTextJson(diagnostic, parsed);
      if (e.usage == null && usage !== undefined) Object.assign(diagnostic, previous);
      if (stopped) diagnostic.finishReason = 'STOP';
    }
    if (e.choices.length === 0) { if (!stopped || e.usage == null) fail('RAW_TEXT_RESPONSE_INVALID'); return; }
    if (stopped) fail('RAW_TEXT_RESPONSE_INVALID');
    const c = record(e.choices[0], ['index','delta','finish_reason'], ['logprobs', ...vendorChoice]);
    if (c.index !== 0 || (c.finish_reason !== null && c.finish_reason !== 'stop')) fail('RAW_TEXT_RESPONSE_INVALID');
    for (const k of vendorChoice) if (Object.hasOwn(c,k) && c[k] !== null) fail('RAW_TEXT_RESPONSE_INVALID');
    const d = record(c.delta, [], ['role','content','refusal','annotations','tool_calls','function_call','audio','reasoning','reasoning_content']);
    if (d.role !== undefined && d.role !== 'assistant') fail('RAW_TEXT_RESPONSE_INVALID');
    for (const k of ['refusal','function_call','audio']) if (d[k] !== undefined && d[k] !== null) fail('RAW_TEXT_RESPONSE_INVALID');
    for (const k of ['annotations','tool_calls']) if (d[k] !== undefined && d[k] !== null
      && (!Array.isArray(d[k]) || d[k].length !== 0)) fail('RAW_TEXT_RESPONSE_INVALID');
    for (const k of ['reasoning','reasoning_content']) if (d[k] !== undefined && d[k] !== null && typeof d[k] !== 'string') fail('RAW_TEXT_RESPONSE_INVALID');
    if (d.content !== undefined && d.content !== null) {
      if (typeof d.content !== 'string') fail('RAW_TEXT_RESPONSE_INVALID');
      content += d.content;
      if (Buffer.byteLength(content,'utf8') > maxBytes) fail('RAW_TEXT_RESPONSE_TOO_LARGE');
      if (d.content !== '') {
        if (timing && timing.firstSseContentAtMs === null) timing.firstSseContentAtMs = processClock();
        stream.onContent(d.content);
        // The callback can revoke this request while later events are still buffered in the same chunk.
        checkLive('RAW_TEXT_NETWORK');
      }
    }
    if (c.finish_reason === 'stop') { stopped = true; if (diagnostic) diagnostic.finishReason = 'STOP'; }
  };
  return {
    push(chunk:string):void {
      pending += chunk;
      while (true) {
        const end = pending.indexOf('\n'); if (end === -1) break;
        let line = pending.slice(0,end); pending = pending.slice(end+1);
        if (line.endsWith('\r')) line = line.slice(0,-1);
        if (line === '') { if (data.length) { const frame = data.join('\n'); data = []; event(frame); } }
        else if (line.startsWith(':')) continue;
        else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /u,''));
        else fail('RAW_TEXT_RESPONSE_INVALID');
      }
    },
    finish():string {
      if (pending.trim() !== '' || data.length !== 0 || !done || !stopped) fail('RAW_TEXT_RESPONSE_INVALID');
      if (diagnostic) diagnostic.stage = 'FINAL_TEXT';
      return string(content,maxBytes);
    },
  };
}

export function createRawTextHttpPort(config:RawTextHttpConfig,
  dependencies:{ apiKey?:string; fetch?:typeof fetch } = {}): RawTextPort {
  return buildRawTextHttpPort(config, dependencies, false).port;
}

/** The trusted writer must start the one POST on its already verified connection at entry. */
export type OwnedRawTextPost = (call:Readonly<{ requestId:string; endpoint:string; bodyUtf8:string;
  headers:Readonly<Record<string,string>>; signal:AbortSignal }>) => Promise<Response>;
export type OwnedRawTextTransport = Readonly<{
  generation:AbortSignal;
  prepare:(route:Readonly<{ requestId:string; endpoint:string; signal:AbortSignal }>) => Promise<OwnedRawTextPost | null>;
}>;
export function createOwnedRawTextHttpPort(config:RawTextHttpConfig, transport:OwnedRawTextTransport):RawTextPort {
  const { generation, prepare } = record(transport, ['generation','prepare']);
  if (typeof prepare !== 'function' || types.isProxy(prepare)) fail('RAW_TEXT_DEPENDENCY');
  return buildRawTextHttpPort(config, {}, false, Object.freeze({ generation:signalValue(generation), prepare:prepare as OwnedRawTextTransport['prepare'] })).port;
}

/** Explicit peer contract: require a request- and response-bound statement from
 * an independently enrolled worker-start key. No fallback or retransmission. */
export function createWorkerReceiptedRawTextHttpPort(config:RawTextHttpConfig, transport:OwnedRawTextTransport,
  workerPublicKeySpki:string):RawTextPort {
  const { generation, prepare } = record(transport, ['generation','prepare']);
  if (typeof prepare !== 'function' || types.isProxy(prepare)) fail('RAW_TEXT_DEPENDENCY');
  const owned = Object.freeze({ generation:signalValue(generation), prepare:prepare as OwnedRawTextTransport['prepare'] });
  return buildRawTextHttpPort(config, {}, false, owned, enrollRawTextWorker(workerPublicKeySpki)).port;
}

/** Explicit local observation only. The returned port preserves the original
 * closed shape; the separate snapshot is never a model or delivery receipt.
 * This opt-in also enables bounded request-body retention in the RAM-only request reader. */
export function createRawTextHttpPortWithDiagnostics(config:RawTextHttpConfig,
  dependencies:{ apiKey?:string; fetch?:typeof fetch } = {}):RawTextHttpDiagnosticHandle {
  return buildRawTextHttpPort(config, dependencies, true);
}

export function resolveRawTextHttpConfig(config:RawTextHttpConfig):Readonly<Required<Omit<RawTextHttpConfig, 'requestRecipe' | 'imageInputProfile'>> &
  Pick<RawTextHttpConfig, 'requestRecipe' | 'imageInputProfile'>> {
  const c = record(config, ['endpoint','model','protocol'], ['responseProfile','requestRecipe','imageInputProfile','maxRequestBytes','maxResponseBytes','maxFinalBytes','maxTokens']);
  const endpointText = string(c.endpoint, 4096);
  let endpoint:URL;
  try { endpoint = new URL(endpointText); } catch { fail('RAW_TEXT_ENDPOINT'); }
  if (endpoint.username || endpoint.password || endpointText.includes('?') || endpointText.includes('#') ||
      (endpoint.protocol !== 'https:' && !(endpoint.protocol === 'http:' && ['127.0.0.1','[::1]'].includes(endpoint.hostname)))) fail('RAW_TEXT_ENDPOINT');
  if (c.protocol !== 'openai-chat-completions') fail('RAW_TEXT_PROTOCOL');
  const responseProfile = responseProfileValue(c.responseProfile);
  const imageInputProfile = Object.hasOwn(c,'imageInputProfile') ? imageProfileValue(c.imageInputProfile) : undefined;
  const requestRecipe = Object.hasOwn(c, 'requestRecipe') ? requestRecipeValue(c.requestRecipe) : undefined;
  const model = string(c.model, 128), requestLimit = limit(c.maxRequestBytes, RAW_TEXT_HTTP_LIMITS.requestBytes),
    responseLimit = c.maxResponseBytes === undefined ? RAW_TEXT_HTTP_LIMITS.responseBytes : limit(c.maxResponseBytes, RAW_TEXT_HTTP_MAX_OUTPUT.responseBytes),
    finalLimit = c.maxFinalBytes === undefined ? RAW_TEXT_HTTP_LIMITS.finalBytes : limit(c.maxFinalBytes, RAW_TEXT_HTTP_MAX_OUTPUT.finalBytes),
    maxTokens = c.maxTokens === undefined ? 1024 : limit(c.maxTokens, RAW_TEXT_HTTP_MAX_OUTPUT.tokens);
  return Object.freeze({ endpoint:endpoint.href, model, protocol:'openai-chat-completions', responseProfile,
    ...(requestRecipe === undefined ? {} : { requestRecipe }), maxRequestBytes:requestLimit, maxResponseBytes:responseLimit,
    maxFinalBytes:finalLimit, maxTokens, ...(imageInputProfile === undefined ? {} : { imageInputProfile }) });
}

function buildRawTextHttpPort(config:RawTextHttpConfig,
  dependencies:{ apiKey?:string; fetch?:typeof fetch }, diagnosticsEnabled:boolean, owned:OwnedRawTextTransport | null = null,
  worker:RawTextWorkerEnrollment | null = null):RawTextHttpDiagnosticHandle {
  const c = resolveRawTextHttpConfig(config), d = record(dependencies, [], ['apiKey','fetch']);
  const endpoint = c.endpoint, model = c.model, responseProfile = c.responseProfile, requestRecipe = c.requestRecipe,
    requestLimit = c.maxRequestBytes, responseLimit = c.maxResponseBytes, finalLimit = c.maxFinalBytes, maxTokens = c.maxTokens;
  if (owned !== null && new URL(endpoint).protocol !== 'https:') fail('RAW_TEXT_ENDPOINT');
  const fetcher = owned === null ? (d.fetch === undefined ? fetch : d.fetch) : null;
  if (owned === null && (typeof fetcher !== 'function' || types.isProxy(fetcher))) fail('RAW_TEXT_DEPENDENCY');
  const headers:Record<string, string> = { 'content-type':'application/json', accept:'application/json', 'accept-encoding':'identity' };
  if (d.apiKey !== undefined) {
    const key = string(d.apiKey, 4096);
    if (!/^[\x21-\x7e]+$/u.test(key)) fail('RAW_TEXT_API_KEY');
    headers.authorization = `Bearer ${key}`;
  }
  const claimed = owned === null ? null : new WeakSet<OwnedRawTextPost>();
  const readOwnedAbort = owned === null ? null : ownedAbortReader();
  let busy = false, unwitnessedWrite = false;
  let currentDiagnostic:RawTextDiagnosticState | undefined, diagnosticSignal:AbortSignal | undefined;
  const calls = new WeakMap<Promise<string>, RawCallObservations>();
  async function request(input:Parameters<RawTextPort['generate']>[0], tracked:RawCallObservations, rawCallAtMs:number): Promise<string> {
    const { observation } = tracked;
    if (busy) fail('RAW_TEXT_BUSY');
    busy = true;
    const diagnostic = diagnosticsEnabled ? createRawTextDiagnosticState() : undefined;
    if (observation && diagnostic) observation.value.diagnostic = diagnostic;
    let endPreparation:(() => void) | undefined;
    currentDiagnostic = diagnostic;
    diagnosticSignal = undefined;
    try {
      const i = record(input, ['requestId','messages','signal','validateBeforeSend'], ['effort','responseFormat','stream','responsePreparation']);
      const selector = Object.hasOwn(i, 'responsePreparation') ? i.responsePreparation : undefined;
      if (Object.hasOwn(i, 'responsePreparation') && (typeof selector !== 'function' || types.isProxy(selector)
        || types.isAsyncFunction(selector))) fail('RAW_TEXT_PREPARATION');
      const stream = Object.hasOwn(i,'stream') ? firstClauseStream(i.stream) : undefined;
      const wireLimit = stream === undefined ? responseLimit : FIRST_CLAUSE_SSE_WIRE_BYTES;
      // The enrolled worker proves the complete response bytes; it cannot authenticate an early prefix.
      if (stream !== undefined && worker !== null) fail('RAW_TEXT_STREAM_WORKER_UNSUPPORTED');
      const requestId = string(i.requestId, 128);
      if (/[\u0000-\u001f\u007f-\u009f]/u.test(requestId)) fail('RAW_TEXT_STRING');
      if (observation) observation.value.requestId = requestId;
      if (stream !== undefined) {
        tracked.timing = { requestId, rawCallAtMs, postInvokedAtMs:null, firstSseContentAtMs:null,
          sseDoneAtMs:null, responseEofAtMs:null };
      }
      const timing = tracked.timing;
      const signal = signalValue(i.signal);
      if (observation) observation.signal = signal;
      if (diagnostic) diagnosticSignal = signal;
      if (typeof i.validateBeforeSend !== 'function' || types.isProxy(i.validateBeforeSend)) fail('RAW_TEXT_SHAPE');
      const effort = Object.hasOwn(i, 'effort') ? callEffortValue(i.effort, maxTokens, requestRecipe) : undefined;
      const effectiveMaxTokens = effort?.maxTokens ?? maxTokens;
      const capturedMessages = messages(i.messages, requestLimit, c.imageInputProfile);
      const imageInput = capturedMessages.some(message => typeof message.content !== 'string') ? summarizeRawImageMessages(capturedMessages) : null;
      const effectiveRequestLimit = imageInput === null ? requestLimit : RAW_IMAGE_LIMITS.requestBytes;
      const responseFormat = Object.hasOwn(i, 'responseFormat') ? captureRawTextJsonSchemaFormat(i.responseFormat) : undefined;
      const effectiveRecipe = requestRecipe === undefined ? undefined : { ...requestRecipe, thinking:effort?.thinking ?? requestRecipe.thinking };
      const body = serializeCapturedRawTextRequest({ model, messages:capturedMessages, maxTokens:effectiveMaxTokens,
        ...(effectiveRecipe === undefined ? {} : { requestRecipe:effectiveRecipe }),
        ...(responseFormat === undefined ? {} : { responseFormat }),
        ...(stream === undefined ? {} : { stream:stream.kind }) }, effectiveRequestLimit);
      const bodyBytes = Buffer.byteLength(body, 'utf8');
      if (bodyBytes > effectiveRequestLimit) fail('RAW_TEXT_REQUEST_TOO_LARGE');
      if (observation) {
        observation.value.actualBodyUtf8 = imageInput === null ? body : null;
        if (imageInput !== null) {
          observation.value.imageInput = imageInput;
          observation.value.actualRequestRecipe = Object.freeze({ model, stream:stream !== undefined, maxTokens:effectiveMaxTokens,
            ...(effectiveRecipe === undefined ? {} : { requestRecipe:Object.freeze({ ...effectiveRecipe }) }) });
        }
        observation.value.actualBodyUtf8Sha256 = exactUtf8Digest(body)?.sha256 ?? null;
        observation.value.actualBodyUtf8Bytes = bodyBytes;
        observation.value.actualMaxTokens = effectiveMaxTokens;
      }
      const actualHeaders = stream === undefined ? headers : { ...headers, accept:'text/event-stream' };
      let init:RequestInit = { method:'POST', headers:{ ...actualHeaders }, body, signal, redirect:'error' };
      let proof = worker?.(requestId, endpoint, body) ?? null;
      let call = owned === null ? null : Object.freeze({ requestId, endpoint, bodyUtf8:body,
        headers:Object.freeze({ ...actualHeaders, ...proof?.headers }), signal });
      let post:OwnedRawTextPost | null = null;
      let invalidated = false, callerRetired = false, cancelResponse:(() => void) | undefined;
      let callerAborted = ():boolean => aborted(signal), generationAborted = ():boolean => false;
      const checkLive = (failure:'RAW_TEXT_SEND_DENIED' | 'RAW_TEXT_NETWORK'):void => {
        if (callerAborted()) fail('RAW_TEXT_ABORTED');
        if (invalidated || generationAborted()) fail(failure);
      };
      if (owned === null) requireActive(signal);
      else {
        if (unwitnessedWrite) fail('RAW_TEXT_SEND_DENIED');
        // Private dependent signals follow real aborts despite stopped propagation or synthetic events.
        for (const source of [signal, owned.generation]) {
          if (Object.getPrototypeOf(source) !== AbortSignal.prototype || Object.hasOwn(source, 'aborted') || Object.hasOwn(source, 'reason')) fail('RAW_TEXT_SIGNAL');
        }
        const attempt = new AbortController(), detach:(() => void)[] = [];
        const stop = ():void => { if (!invalidated) { invalidated = true; attempt.abort(); cancelResponse?.(); } };
        const watch = (source:AbortSignal, notify:() => void):(() => boolean) => {
          const dependent = AbortSignal.any([source]);
          EventTarget.prototype.addEventListener.call(dependent, 'abort', notify, { once:true });
          detach.push(() => EventTarget.prototype.removeEventListener.call(dependent, 'abort', notify));
          if (aborted(dependent)) notify();
          return () => readOwnedAbort!(source) || readOwnedAbort!(dependent);
        };
        endPreparation = () => { for (const release of detach) release(); attempt.abort(); };
        try {
          const readCaller = watch(signal, () => { callerRetired = true; stop(); });
          callerAborted = () => callerRetired || readCaller();
          generationAborted = watch(owned.generation, stop);
        }
        catch { fail('RAW_TEXT_SIGNAL'); }
        checkLive('RAW_TEXT_SEND_DENIED');
        try {
          const { prepare } = owned;
          const pending = prepare(Object.freeze({ requestId, endpoint, signal:attempt.signal }));
          if (!plainPromise(pending)) { observeNative(pending); fail('RAW_TEXT_SEND_DENIED'); }
          post = await pending;
        } catch { fail(callerAborted() ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_SEND_DENIED'); }
        checkLive('RAW_TEXT_SEND_DENIED');
        if (typeof post !== 'function' || types.isProxy(post) || claimed!.has(post)) fail('RAW_TEXT_SEND_DENIED');
        claimed!.add(post); // Consume this writer even if the final gate denies or its receipt is lost.
      }
      // A selector sees only the final effective request and runs after body-free transport preparation.
      // All caller code, copying, serialization and worker proof creation precede the original once gate.
      let prepared:Readonly<{ candidate:RawTextPreparedCandidate; body:string; bytes:number; sha256:string | null;
        proof:typeof proof; call:typeof call; init:RequestInit }> | null = null;
      if (selector !== undefined) {
        const target:RawTextPreparationTarget = Object.freeze({ requestId, model,
          messages:Object.freeze(capturedMessages.map(message => Object.freeze(message))), maxTokens:effectiveMaxTokens,
          ...(effectiveRecipe === undefined ? {} : { requestRecipe:Object.freeze({ ...effectiveRecipe }) }),
          ...(responseFormat === undefined ? {} : { responseFormat }), ...(stream === undefined ? {} : { stream:stream.kind }) });
        const result:unknown = Reflect.apply(selector as RawTextPreparationSelector, undefined, [target]);
        if (plainPromise(result)) { observeNative(result); fail('RAW_TEXT_PREPARATION'); }
        if (result !== null) {
          const candidate = preparedCandidate(result);
          if (processClock() < candidate.expiresAtProcessMs) {
            let candidateBody:string | null = null;
            try { candidateBody = serializeCapturedRawTextRequest({ ...target, responsePreparation:candidate }, effectiveRequestLimit); }
            catch (error) { if (!(error instanceof CoreError) || error.code !== 'RAW_TEXT_REQUEST_TOO_LARGE') throw error; }
            // Metadata never reduces the original counted prompt or creates a second request.
            if (candidateBody !== null) {
              const candidateProof = worker?.(requestId, endpoint, candidateBody) ?? null;
              prepared = Object.freeze({ candidate, body:candidateBody, bytes:Buffer.byteLength(candidateBody, 'utf8'),
                sha256:exactUtf8Digest(candidateBody)?.sha256 ?? null, proof:candidateProof,
                init:{ ...init, body:candidateBody }, call:owned === null ? null : Object.freeze({ requestId, endpoint,
                  bodyUtf8:candidateBody, headers:Object.freeze({ ...actualHeaders, ...candidateProof?.headers }), signal }) });
            }
          }
        }
        checkLive('RAW_TEXT_SEND_DENIED');
      }
      if (diagnostic) diagnostic.stage = 'SEND_GATE';
      try { gate(i.validateBeforeSend as () => unknown); if (observation) observation.value.sendGate = 'PASSED'; }
      catch (error) { if (observation) observation.value.sendGate = 'REJECTED'; throw error; }
      checkLive('RAW_TEXT_SEND_DENIED');
      // No callback after the Host's last source checks. Keep the owner's absolute deadline;
      // a slow gate can only remove a proposal, never renew it or retry the foreground call.
      if (prepared !== null && processClock() < prepared.candidate.expiresAtProcessMs) {
        init = prepared.init; call = prepared.call; proof = prepared.proof;
        if (observation) {
          observation.value.actualBodyUtf8 = imageInput === null ? prepared.body : null;
          observation.value.actualBodyUtf8Sha256 = prepared.sha256;
          observation.value.actualBodyUtf8Bytes = prepared.bytes;
        }
      }
      let response:Response;
      if (diagnostic) { diagnostic.stage = 'FETCH'; diagnostic.fetchStarted = true; }
      try {
        if (post !== null) {
          unwitnessedWrite = true; // A throwing writer or counterfeit settlement cannot safely release this transport.
          if (observation) observation.value.postInvocationCount = 1;
          if (timing) timing.postInvokedAtMs = processClock();
          const pending = post(call!);
          if (!plainPromise(pending)) { observeNative(pending); fail('RAW_TEXT_NETWORK'); }
          unwitnessedWrite = false;
          response = await pending;
        } else {
          if (observation) observation.value.postInvocationCount = 1;
          if (timing) timing.postInvokedAtMs = processClock();
          response = await (fetcher as typeof fetch)(endpoint, init);
        }
      } catch { fail(callerAborted() ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_NETWORK'); }
      let reader:ReadableStreamDefaultReader<Uint8Array> | undefined;
      let cleanup:Promise<void> | undefined;
      let cancelRequested = false;
      const cancel = ():Promise<void> => cleanup ??= (async () => {
        cancelRequested = true;
        if (diagnostic) diagnostic.cancelState = 'PENDING';
        try {
          if (reader) await reader.cancel(); else await response.body?.cancel();
          if (diagnostic) diagnostic.cancelState = 'FULFILLED';
        } catch { if (diagnostic) diagnostic.cancelState = 'REJECTED'; /* observed settlement */ }
      })();
      const onAbort = ():void => { if (aborted(signal)) void cancel(); };
      if (owned === null) EventTarget.prototype.addEventListener.call(signal, 'abort', onAbort);
      else cancelResponse = () => { void cancel(); };
      try {
        if (diagnostic) diagnostic.stage = 'HEADERS';
        checkLive('RAW_TEXT_NETWORK');
        const status = response.status;
        if (diagnostic && Number.isInteger(status) && status >= 0 && status <= 599) diagnostic.httpStatus = status;
        if (status !== 200 || response.redirected) fail('RAW_TEXT_HTTP_STATUS');
        const expectedType = stream === undefined ? /^application\/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?\s*$/iu
          : /^text\/event-stream(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?\s*$/iu;
        if (!expectedType.test(response.headers.get('content-type') ?? '')) fail('RAW_TEXT_CONTENT_TYPE');
        const encoding = response.headers.get('content-encoding');
        if (encoding !== null && encoding.toLowerCase() !== 'identity') fail('RAW_TEXT_CONTENT_ENCODING');
        const declared = response.headers.get('content-length');
        if (declared !== null && (!/^(?:0|[1-9][0-9]*)$/u.test(declared) || !Number.isSafeInteger(Number(declared)))) fail('RAW_TEXT_CONTENT_LENGTH');
        if (declared !== null && Number(declared) > wireLimit) fail('RAW_TEXT_RESPONSE_TOO_LARGE');
        if (!response.body) fail('RAW_TEXT_RESPONSE_INVALID');
        reader = response.body.getReader();
        const chunks:Uint8Array[] = [];
        const streamText = stream === undefined ? null : sseContent(stream,finalLimit,responseProfile,diagnostic,timing,checkLive);
        const decoder = streamText === null ? null : new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
        let length = 0;
        if (diagnostic) diagnostic.stage = 'READ';
        while (true) {
          const part = await reader.read();
          if (diagnostic && !part.done) {
            const observedLength = length + part.value.byteLength;
            if (Number.isSafeInteger(observedLength) && observedLength >= 0) {
              // Keep the original diagnostic saturation range; EOF observation separately hashes/counts actual wire bytes.
              diagnostic.bytesRead = Math.min(observedLength, responseLimit + 1);
              diagnostic.bytesSaturated = observedLength > responseLimit + 1;
            }
          }
          checkLive('RAW_TEXT_NETWORK');
          if (part.done) {
            if (cancelRequested) fail('RAW_TEXT_RESPONSE_INVALID');
            if (timing) timing.responseEofAtMs = processClock();
            if (diagnostic && !cancelRequested) diagnostic.eofObserved = true;
            break;
          }
          length += part.value.byteLength;
          if (length > wireLimit) fail('RAW_TEXT_RESPONSE_TOO_LARGE');
          chunks.push(new Uint8Array(part.value));
          if (streamText !== null) { streamText.push(decoder!.decode(part.value,{stream:true})); checkLive('RAW_TEXT_NETWORK'); }
        }
        if (observation) observeFullResponse(observation, chunks, length);
        if (declared !== null && Number(declared) !== length) fail('RAW_TEXT_CONTENT_LENGTH');
        if (streamText !== null) {
          streamText.push(decoder!.decode()); checkLive('RAW_TEXT_NETWORK');
          return streamText.finish();
        }
        if (diagnostic) diagnostic.stage = 'UTF8';
        const responseBytes = Buffer.concat(chunks, length);
        if (proof !== null && !proof.accepts(response.headers.get(RAW_TEXT_WORKER_RECEIPT_HEADER), responseBytes)) fail('RAW_TEXT_WORKER_RECEIPT_UNKNOWN');
        const decoded = new TextDecoder('utf-8', { fatal:true, ignoreBOM:true }).decode(responseBytes);
        checkLive('RAW_TEXT_NETWORK');
        return finalText(decoded, finalLimit, responseProfile, diagnostic);
      } catch (error) {
        // The reader may take time to cancel. Stop future tail work when failure is known,
        // while the original terminal Promise continues to own physical cleanup.
        try { stream?.onFailure?.(); } catch { /* cleanup still belongs to this request */ }
        rawTextDiagnosticFailure(diagnostic);
        await cancel();
        checkLive('RAW_TEXT_NETWORK');
        // No provider body, injected rejection, abort reason or credential enters errors.
        if (error instanceof CoreError && ['RAW_TEXT_HTTP_STATUS','RAW_TEXT_CONTENT_TYPE','RAW_TEXT_CONTENT_ENCODING',
          'RAW_TEXT_CONTENT_LENGTH','RAW_TEXT_RESPONSE_TOO_LARGE','RAW_TEXT_RESPONSE_INVALID','RAW_TEXT_SHAPE','RAW_TEXT_STRING',
          'RAW_TEXT_WORKER_RECEIPT_UNKNOWN'].includes(error.code)) throw new CoreError(error.code);
        throw new CoreError('RAW_TEXT_RESPONSE_INVALID');
      } finally {
        if (diagnostic) diagnostic.stage = 'CLEANUP';
        if (cleanup) await cleanup;
        if (owned === null) EventTarget.prototype.removeEventListener.call(signal, 'abort', onAbort);
        else cancelResponse = undefined;
        reader?.releaseLock();
      }
    } catch (error) {
      rawTextDiagnosticFailure(diagnostic);
      throw error;
    } finally {
      if (diagnostic) {
        diagnostic.abortObserved = diagnosticSignal !== undefined && aborted(diagnosticSignal);
        diagnostic.settled = true;
        if (diagnostic.outcome === 'PENDING') diagnostic.outcome = 'ACCEPTED';
      }
      endPreparation?.(); // Includes denial; synchronous cleanup reentry still sees BUSY.
      diagnosticSignal = undefined;
      busy = false;
    }
  }
  const port:RawTextPort = Object.freeze({ generate(input:Parameters<RawTextPort['generate']>[0]):Promise<string> {
    const rawCallAtMs = processClock();
    const observation = diagnosticsEnabled ? createRequestObservation() : undefined;
    const tracked:RawCallObservations = { observation, timing:undefined };
    const raw = request(input, tracked, rawCallAtMs);
    // The validated stream and request ID are bound before request's first await.
    if (observation || tracked.timing) calls.set(raw, tracked);
    // Freeze before exposing; own the rejection observer even if the consumer
    // abandons its public timeout. No race/bounded wrapper may release this slot.
    Object.freeze(raw);
    const settled = ():void => { if (observation) { observation.value.settlement = 'OBSERVED'; observation.signal = undefined; } };
    void Promise.prototype.then.call(raw, (text:string) => {
      settled();
      if (observation) {
        const digest = exactUtf8Digest(text);
        observation.value.returnedContentUtf8Sha256 = digest?.sha256 ?? null;
        observation.value.returnedContentUtf8Bytes = digest?.bytes ?? null;
      }
    }, settled);
    return raw;
  } });
  originalCalls.set(port, calls);
  return Object.freeze({ port, snapshot():RawTextHttpDiagnostic | null {
    if (!currentDiagnostic) return null;
    const abortObserved = currentDiagnostic.abortObserved ||
      (!currentDiagnostic.settled && diagnosticSignal !== undefined && aborted(diagnosticSignal));
    return Object.freeze({ ...currentDiagnostic, abortObserved });
  } });
}
