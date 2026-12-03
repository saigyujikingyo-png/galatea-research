/** Completed IF-14 finite-attribute declarations selected by a trusted constructor.
 * Pure byte validation and native source binding: no process, model, fit, grant or fact publication.
 */
import { createHash } from 'node:crypto';
import { isProxy, isUint8Array } from 'node:util/types';
import { TextDecoder } from 'node:util';
import { BASE_SCHEMA, QUERY_FORMAT, QUERY_SCHEMA_FINGERPRINT, SOURCE_DIMENSION,
  canonicalJson, parseVisibleQueries } from '../scripts/reconstruction-projection-provider.ts';
import type { VisibleQuery } from '../scripts/reconstruction-projection-provider.ts';
import type { SourceRef } from './contracts.ts';
import type { RetrievalSnapshot } from './retrieval-types.ts';

/** Exact e95316fbf96f52f19f3d10940a88bc9f2d2b8452 producer, not an older cold receipt. */
export const COGNITIVE_RECONSTRUCTION_SOURCE_PINS = Object.freeze({
  'reconstruct.py': 'a105580631de225ed511353a41653455b3ee856103b6fffad7787f9d92b81057',
  'conditional_diffusion.py': '380d7edc3ad227f93b0f51bbfeab468ee6b1d40e9d737042dbba7259181a28d2',
  'conditional_diffusion_experiment.py': 'fd7eb31ce098433fa106150a1afd9583cf2728dd999960c15f071bfeefe74d3d',
  'test_conditional_diffusion.py': '827ca4c3b14788566748e261120dc3675270c82a8f67a531091fd3bdc47d895b',
  'DIFFUSION-PROTOCOL.md': '9637793cc2399f730925eb8e4a8e6107f4397b8705a9db4f9d0cc8e8bd92459c',
});
const SAMPLER = Object.freeze({ steps: 16, chains: 8, hidden: 368, time_width: 16,
  cosine_offset: .008, auxiliary_ce: 1, sampler_seed: 20261106 });
const LIMITS = Object.freeze({ requestBytes: 65536, resultBytes: 65536, receiptBytes: 8192, refs: 4 });
const SHA = /^[0-9a-f]{64}$/;
const MODEL = /^categorical-diffusion:[0-9a-f]{64}$/;
const hash = (bytes: string | Uint8Array): string => createHash('sha256').update(bytes).digest('hex');
const refKey = (ref: Readonly<SourceRef>): string => JSON.stringify([ref.id, ref.revision]);
const FIELD_KEYS = BASE_SCHEMA.fields.map(field => field.key);
const CUE_KEYS = BASE_SCHEMA.cues.map(cue => cue.key);
const RECEIPT_KEYS = ['worker_pid', 'parent_pid', 'optimizer_calls', 'checkpoint_sha256', 'output_sha256',
  'request_sha256', 'source_pins', 'state', 'model_id', 'profile_id', 'elapsed_seconds', 'peak_rss_bytes'] as const;
const PIN_KEYS = ['requestSha256', 'resultSha256', 'processReceiptSha256', 'checkpointSha256',
  'modelId', 'profileId', 'workerPid', 'parentPid'] as const;
const REQUEST_KEYS = ['format', 'query_id', 'observed_values', 'observed_mask', 'cue_values', 'evidence_refs',
  'expected_model_id', 'expected_profile_id'] as const;
const RESULT_KEYS = ['kind', 'fields', 'source_refs', 'conditioning_projection_ref', 'model_id', 'schema_id',
  'schema_fingerprint', 'profile_id', 'calibration_state', 'nearest_match_count', 'readiness', 'format', 'query_id',
  'semantics', 'visible_query_key', 'sampler', 'source_authorization', 'uncertainty_semantics'] as const;
const FIELD_RESULT_KEYS = ['field', 'value', 'probabilities', 'normalized_entropy', 'status', 'basis', 'reason',
  'predictor_supported', 'chain_variance'] as const;

export type CognitiveReconstructionExpectedPins = Readonly<{
  requestSha256: string; resultSha256: string; processReceiptSha256: string; checkpointSha256: string;
  modelId: string; profileId: string; workerPid: number; parentPid: number;
}>;
export type CognitiveReconstructionSourceBinding = Readonly<{ ref: Readonly<SourceRef>; statementSha256: string }>;
export type CognitiveReconstructionCapture = Readonly<{
  requestBytes: Uint8Array; resultBytes: Uint8Array; processReceiptBytes: Uint8Array;
  expectedPins: CognitiveReconstructionExpectedPins;
  sourceBindings: readonly CognitiveReconstructionSourceBinding[]; forCycleId: string;
}>;
/** Owned wire strings retain original byte pins across setup copies; none is appended to the model context. */
export type CognitiveReconstructionInput = Readonly<{
  requestJson: string; resultJson: string; processReceiptJson: string;
  expectedPins: CognitiveReconstructionExpectedPins;
  sourceBindings: readonly CognitiveReconstructionSourceBinding[]; forCycleId: string;
}>;
export type CognitiveReconstructionField = Readonly<{
  field: string; value: string | null; probabilities: Readonly<Record<string, number>>;
  normalized_entropy: number; status: 'unknown' | 'reconstructed'; basis: 'observed' | 'inference';
  reason: string | null; predictor_supported: boolean; chain_variance: Readonly<Record<string, number>> | null;
}>;
export type CognitiveReconstructionContext = Readonly<{
  semantics: 'FINITE_SCHEMA_ATTRIBUTES_NOT_TEXT_EXTRACTION_NOT_MEMORY_FACT';
  processSemantics: 'HASH_BOUND_PRODUCER_DECLARATIONS_NOT_SOURCE_AUTHENTICATION_OR_PROCESS_SETTLEMENT';
  forCycleId: string; visibleInput: VisibleQuery;
  sourceBindings: readonly CognitiveReconstructionSourceBinding[];
  bytePins: CognitiveReconstructionExpectedPins; processReceipt: Readonly<Record<string, unknown>>;
  candidate: Readonly<Record<string, unknown>> & Readonly<{ fields: readonly CognitiveReconstructionField[] }>;
}>;
type NativeSources = Readonly<{ refs: readonly Readonly<SourceRef>[]; dependencyRefs: readonly Readonly<SourceRef>[];
  memories: readonly RetrievalSnapshot['selected'][number]['memory'][]; current(): boolean; timeCurrent(): boolean }>;

function fail(): never { throw new Error('COGNITIVE_RECONSTRUCTION_UNAVAILABLE'); }
function demand(value: unknown): asserts value { if (!value) fail(); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail();
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (required.some(key => !Object.hasOwn(descriptors, key)) || keys.some(key => typeof key !== 'string'
    || (!required.includes(key) && !optional.includes(key)))
    || Object.values(descriptors).some(d => !d.enumerable || !Object.hasOwn(d, 'value'))) fail();
  return Object.fromEntries(keys.map(key => [key, descriptors[key as string]!.value]));
}
function list(value: unknown, maximum: number): readonly unknown[] {
  if (!Array.isArray(value) || isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype) fail();
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value), length = descriptors.length!.value as number;
  if (length > maximum || Reflect.ownKeys(descriptors).length !== length + 1) fail();
  return Array.from({ length }, (_, i) => {
    const d = descriptors[String(i)]; if (!d || !d.enumerable || !Object.hasOwn(d, 'value')) fail();
    return d.value;
  });
}
function text(value: unknown, maximum = 1024): string {
  if (typeof value !== 'string' || !value || value.includes('\0') || Buffer.byteLength(value, 'utf8') > maximum
    || Buffer.from(value, 'utf8').toString('utf8') !== value) fail();
  return value;
}
function sha(value: unknown): string { if (typeof value !== 'string' || !SHA.test(value)) fail(); return value; }
function pid(value: unknown): number { if (!Number.isSafeInteger(value) || Number(value) < 1) fail(); return Number(value); }
function refs(value: unknown): readonly Readonly<SourceRef>[] {
  const result = list(value, LIMITS.refs).map(item => {
    const r = record(item, ['id', 'revision']);
    if (!Number.isSafeInteger(r.revision) || Number(r.revision) < 1) fail();
    return Object.freeze({ id: text(r.id), revision: Number(r.revision) });
  });
  if (new Set(result.map(ref => ref.id)).size !== result.length) fail();
  return Object.freeze(result);
}
function freezeJson<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const item of Object.values(value)) freezeJson(item);
    Object.freeze(value);
  }
  return value;
}
/** JSON.parse supplies grammar; token membership rejects duplicate keys at every object level. */
function parseJson(json: string): unknown {
  let value: unknown;
  try { value = JSON.parse(json); } catch { return fail(); }
  const tokens = json.match(/"(?:[^"\\]|\\[\s\S])*"|[{}\[\]:,]/g) ?? [];
  const stack: (Set<string> | null)[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const token = tokens[i]!;
    if (token === '{') stack.push(new Set());
    else if (token === '[') stack.push(null);
    else if (token === '}' || token === ']') stack.pop();
    else if (token.startsWith('"') && tokens[i + 1] === ':') {
      const keys = stack.at(-1), key = JSON.parse(token) as string;
      if (!(keys instanceof Set) || keys.has(key)) fail(); keys.add(key);
    }
  }
  return value;
}
function wire(value: unknown, maximum: number): string {
  if (!isUint8Array(value) || isProxy(value)) fail();
  // Native getters/copy avoid caller getters and subclass species; retain no caller buffer.
  const length = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Uint8Array.prototype), 'byteLength')!.get!.call(value) as number;
  if (length === 0 || length > maximum) fail();
  const bytes = new Uint8Array(length); Uint8Array.prototype.set.call(bytes, value);
  let json: string;
  try { json = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes); } catch { return fail(); }
  if (json.startsWith('\uFEFF') || Buffer.from(json, 'utf8').compare(Buffer.from(bytes)) !== 0) fail();
  return json;
}
function wireString(value: unknown, maximum: number): string {
  if (typeof value !== 'string' || value.length === 0 || value.startsWith('\uFEFF')
    || Buffer.byteLength(value, 'utf8') > maximum || Buffer.from(value, 'utf8').toString('utf8') !== value) fail();
  return value;
}
function pins(value: unknown): CognitiveReconstructionExpectedPins {
  const p = record(value, PIN_KEYS);
  const modelId = text(p.modelId); if (!MODEL.test(modelId)) fail();
  const workerPid = pid(p.workerPid), parentPid = pid(p.parentPid); if (workerPid === parentPid) fail();
  return Object.freeze({ requestSha256: sha(p.requestSha256), resultSha256: sha(p.resultSha256),
    processReceiptSha256: sha(p.processReceiptSha256), checkpointSha256: sha(p.checkpointSha256),
    modelId, profileId: sha(p.profileId), workerPid, parentPid });
}
function bindings(value: unknown): readonly CognitiveReconstructionSourceBinding[] {
  const result = list(value, LIMITS.refs).map(item => {
    const b = record(item, ['ref', 'statementSha256']);
    return Object.freeze({ ref: refs([b.ref])[0]!, statementSha256: sha(b.statementSha256) });
  });
  if (new Set(result.map(item => item.ref.id)).size !== result.length) fail();
  return Object.freeze(result);
}
/** Python _visible: false-mask payload is ignored, and null cues are absent.
 * Only the resulting six attributes/five cues create the existing 55 binary slots.
 */
function visible(request: Record<string, unknown>): VisibleQuery {
  demand(hash(canonicalJson(BASE_SCHEMA)) === QUERY_SCHEMA_FINGERPRINT);
  const mask = record(request.observed_mask, FIELD_KEYS), values = record(request.observed_values, [], FIELD_KEYS);
  const suppliedCues = record(request.cue_values, [], CUE_KEYS);
  const observed: Record<string, string> = {}, cues: Record<string, string> = {}, encoding: number[] = [];
  for (const field of BASE_SCHEMA.fields) {
    const present = mask[field.key]; if (typeof present !== 'boolean') fail();
    if (present) {
      const value = values[field.key];
      if (typeof value !== 'string' || !field.categories.some(category => category === value)) fail();
      observed[field.key] = value;
    }
    encoding.push(...field.categories.map(category => present && observed[field.key] === category ? 1 : 0), present ? 1 : 0);
  }
  for (const cue of BASE_SCHEMA.cues) {
    const value = suppliedCues[cue.key];
    if (value !== undefined && value !== null) {
      if (typeof value !== 'string' || !cue.categories.some(category => category === value)) fail();
      cues[cue.key] = value;
    }
    encoding.push(...cue.categories.map(category => cues[cue.key] === category ? 1 : 0), Object.hasOwn(cues, cue.key) ? 1 : 0);
  }
  demand(encoding.length === SOURCE_DIMENSION);
  const payload = { format: QUERY_FORMAT, query_schema_fingerprint: QUERY_SCHEMA_FINGERPRINT,
    observed_values: observed, observed_mask: mask, cue_values: cues };
  const bytes = Buffer.from(canonicalJson({ ...payload, query_key: hash(canonicalJson(payload)), base_encoding: encoding }) + '\n');
  const parsed = parseVisibleQueries(bytes, hash(bytes)); demand(parsed.length === 1);
  return freezeJson(parsed[0]!);
}
function distribution(value: unknown, categories: readonly string[], variance = false): Readonly<Record<string, number>> {
  const result = record(value, categories);
  for (const probability of Object.values(result)) {
    if (typeof probability !== 'number' || !Number.isFinite(probability) || probability < 0
      || probability > (variance ? .25 + 1e-6 : 1)) fail();
  }
  if (!variance && Math.abs(Object.values(result).reduce((sum: number, p) => sum + Number(p), 0) - 1) > 1e-6) fail();
  return Object.freeze(result) as Readonly<Record<string, number>>;
}
function validate(input: CognitiveReconstructionInput): CognitiveReconstructionContext {
  const expected = input.expectedPins;
  demand(hash(input.requestJson) === expected.requestSha256 && hash(input.resultJson) === expected.resultSha256
    && hash(input.processReceiptJson) === expected.processReceiptSha256);
  const request = record(parseJson(input.requestJson), REQUEST_KEYS);
  demand(request.format === 'if14-reconstruction-request/v1' && request.expected_model_id === expected.modelId
    && request.expected_profile_id === expected.profileId);
  const queryId = text(request.query_id); demand([...queryId].length <= 256);
  const evidence = refs(request.evidence_refs), query = visible(request);
  demand(evidence.length === input.sourceBindings.length && evidence.every((ref, i) => refKey(ref) === refKey(input.sourceBindings[i]!.ref)));
  const receipt = record(parseJson(input.processReceiptJson), RECEIPT_KEYS);
  demand(receipt.state === 'INFERENCE_COMPLETE_NOT_SOURCE_AUTHENTICATION' && receipt.optimizer_calls === 0
    && receipt.worker_pid === expected.workerPid && receipt.parent_pid === expected.parentPid
    && receipt.checkpoint_sha256 === expected.checkpointSha256 && receipt.output_sha256 === expected.resultSha256
    && receipt.request_sha256 === expected.requestSha256 && receipt.model_id === expected.modelId && receipt.profile_id === expected.profileId);
  const sourcePins = record(receipt.source_pins, Object.keys(COGNITIVE_RECONSTRUCTION_SOURCE_PINS));
  demand(Object.entries(COGNITIVE_RECONSTRUCTION_SOURCE_PINS).every(([name, value]) => sourcePins[name] === value));
  demand(typeof receipt.elapsed_seconds === 'number' && Number.isFinite(receipt.elapsed_seconds) && receipt.elapsed_seconds >= 0
    && Number.isSafeInteger(receipt.peak_rss_bytes) && Number(receipt.peak_rss_bytes) >= 0);
  const result = record(parseJson(input.resultJson), RESULT_KEYS);
  demand(result.format === 'if14-conditional-reconstruction/v1' && result.kind === 'reconstructed'
    && result.query_id === queryId && result.visible_query_key === query.query_key
    && result.semantics === 'CONDITIONAL_INFERENCE_NOT_FACT'
    && result.source_authorization === 'CALLER_MUST_REVALIDATE_CURRENT_SOURCES'
    && result.uncertainty_semantics === 'FINITE_CHAIN_DISAGREEMENT_NOT_CALIBRATED_ERROR_BOUND'
    && result.model_id === expected.modelId && result.profile_id === expected.profileId
    && result.schema_id === BASE_SCHEMA.schema_id && result.schema_fingerprint === QUERY_SCHEMA_FINGERPRINT
    && result.conditioning_projection_ref === null && result.nearest_match_count === null);
  demand(canonicalJson(record(result.sampler, Object.keys(SAMPLER))) === canonicalJson(SAMPLER));
  const resultRefs = refs(result.source_refs);
  demand(canonicalJson(resultRefs) === canonicalJson(evidence));
  demand(typeof result.calibration_state === 'string'
    && ['DEV_SELECTED', 'NOT_CALIBRATED', 'NO_ELIGIBLE_PROFILE'].includes(result.calibration_state)
    && result.readiness === (result.calibration_state === 'DEV_SELECTED' ? 'DEV_CANDIDATE' : 'NOT_USABLE'));
  const observed = Object.keys(query.observed_values).length > 0, active = observed && evidence.length > 0;
  const fields = list(result.fields, FIELD_KEYS.length); demand(fields.length === FIELD_KEYS.length);
  const checkedFields = fields.map((item, index): CognitiveReconstructionField => {
    const field = record(item, FIELD_RESULT_KEYS), schema = BASE_SCHEMA.fields[index]!;
    demand(field.field === schema.key && typeof field.predictor_supported === 'boolean');
    const probabilities = distribution(field.probabilities, schema.categories);
    const entropy = -Object.values(probabilities).reduce((sum, p) => sum + p * Math.log(Math.max(p, 1e-12)), 0) / Math.log(schema.categories.length);
    demand(typeof field.normalized_entropy === 'number' && Number.isFinite(field.normalized_entropy)
      && field.normalized_entropy >= -1e-6 && field.normalized_entropy <= 1 + 1e-6
      && Math.abs(field.normalized_entropy - entropy) <= 1e-6);
    if (query.observed_mask[schema.key]) {
      demand(field.basis === 'observed' && field.status === 'reconstructed' && field.reason === null
        && field.value === query.observed_values[schema.key] && field.chain_variance === null
        && schema.categories.every(category => probabilities[category] === (category === field.value ? 1 : 0)));
    } else {
      demand(field.basis === 'inference');
      if (field.status === 'reconstructed') {
        const maximum = Math.max(...Object.values(probabilities));
        // Same unique-maximum gate as producer _can_emit (rtol=0, atol=1e-8).
        demand(active && result.calibration_state === 'DEV_SELECTED' && field.predictor_supported === true
          && Object.values(probabilities).filter(p => Math.abs(p - maximum) <= 1e-8).length === 1
          && field.reason === null && field.value === schema.categories.find(category => probabilities[category] === maximum));
      } else {
        demand(field.status === 'unknown' && field.value === null
          && typeof field.reason === 'string'
          && ['no_original_observations', 'no_evidence_refs', 'not_calibrated', 'unsupported', 'uncertain'].includes(field.reason));
      }
      if (!active) demand(field.status === 'unknown' && field.predictor_supported === false && field.chain_variance === null
        && field.reason === (!observed ? 'no_original_observations' : 'no_evidence_refs')
        && Object.values(probabilities).every(p => Math.abs(p - 1 / schema.categories.length) <= 1e-6));
      else {
        // Variance is from the untempered chain probabilities; never derive it from this distribution.
        distribution(field.chain_variance, schema.categories, true);
        if (result.calibration_state !== 'DEV_SELECTED') demand(field.status === 'unknown' && field.value === null && field.reason === 'not_calibrated');
        else if (field.status === 'unknown') demand(field.reason === (field.predictor_supported ? 'uncertain' : 'unsupported'));
      }
    }
    if (!active) demand(field.predictor_supported === false);
    return freezeJson({ ...field, probabilities }) as CognitiveReconstructionField;
  });
  return freezeJson({ semantics: 'FINITE_SCHEMA_ATTRIBUTES_NOT_TEXT_EXTRACTION_NOT_MEMORY_FACT',
    processSemantics: 'HASH_BOUND_PRODUCER_DECLARATIONS_NOT_SOURCE_AUTHENTICATION_OR_PROCESS_SETTLEMENT',
    forCycleId: input.forCycleId, visibleInput: query, sourceBindings: input.sourceBindings,
    bytePins: expected, processReceipt: receipt, candidate: { ...result, fields: checkedFields } });
}

export function captureCognitiveReconstructionInput(value: CognitiveReconstructionCapture): CognitiveReconstructionInput {
  const c = record(value, ['requestBytes', 'resultBytes', 'processReceiptBytes', 'expectedPins', 'sourceBindings', 'forCycleId']);
  return copyCognitiveReconstructionInput({ requestJson: wire(c.requestBytes, LIMITS.requestBytes),
    resultJson: wire(c.resultBytes, LIMITS.resultBytes), processReceiptJson: wire(c.processReceiptBytes, LIMITS.receiptBytes),
    expectedPins: c.expectedPins, sourceBindings: c.sourceBindings, forCycleId: c.forCycleId });
}
/** Closed and detached again at setup/runtime capture, before callbacks can mutate caller state. */
export function copyCognitiveReconstructionInput(value: unknown): CognitiveReconstructionInput {
  const c = record(value, ['requestJson', 'resultJson', 'processReceiptJson', 'expectedPins', 'sourceBindings', 'forCycleId']);
  const result = Object.freeze({ requestJson: wireString(c.requestJson, LIMITS.requestBytes), resultJson: wireString(c.resultJson, LIMITS.resultBytes),
    processReceiptJson: wireString(c.processReceiptJson, LIMITS.receiptBytes), expectedPins: pins(c.expectedPins),
    sourceBindings: bindings(c.sourceBindings), forCycleId: text(c.forCycleId) });
  validate(result);
  return result;
}
/** The original native sources still own all final-send current/timeCurrent fences. */
export function prepareCognitiveReconstructionContext(input: CognitiveReconstructionInput, forCycleId: string,
  sources: NativeSources): CognitiveReconstructionContext {
  const captured = copyCognitiveReconstructionInput(input);
  demand(captured.forCycleId === forCycleId && sources.current() && sources.timeCurrent() && sources.memories.length <= 4);
  for (const binding of captured.sourceBindings) {
    const memory = sources.memories.find(item => refKey(item) === refKey(binding.ref));
    demand(memory && typeof memory.statement === 'string' && hash(memory.statement) === binding.statementSha256
      && sources.refs.some(ref => refKey(ref) === refKey(binding.ref))
      && sources.dependencyRefs.some(ref => refKey(ref) === refKey(binding.ref))
      && memory.sourceRefs.every(ref => sources.dependencyRefs.some(allowed => refKey(ref) === refKey(allowed))));
  }
  demand(sources.current() && sources.timeCurrent());
  return validate(captured);
}
