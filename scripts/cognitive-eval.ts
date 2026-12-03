/** Finite, owner-run CTX/DEC collection through the original text instance. No retry or alternate model path.
 * Usage/configuration: node scripts/cognitive-eval.ts --schema
 * This file's synthetic tests do not establish model, tokenizer or target-device acceptance.
 */
import { createHash, randomUUID } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';
import { processClock } from '../src/passive-time.ts';
import { request as httpsRequest } from 'node:https';
import type { IncomingMessage } from 'node:http';
import { createServer } from 'node:net';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createTextInstanceOperatorWithDiagnostics, TEXT_INSTANCE_MODEL_BASELINE } from '../src/text-instance-operator.ts';
import type { TextInstanceOperatorConfig } from '../src/text-instance-operator.ts';
import { readNativeConsiderObservation } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import { createNativeCognitiveSelf } from '../src/native-cognitive-self.ts';
import { createLocalCognitiveRecall } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveCycleSetupConfig } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleResult } from '../src/live-choice-host.ts';
import type { DecisionModulation, DecisionPolicyParameters } from '../src/cognitive-decision-policy.ts';
import type { LocalMemoryEmbeddingConfig } from '../src/local-memory-embedding.ts';
import type { MemoryHybridPolicy } from '../src/memory-hybrid-retrieval.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../src/corpus-teacher-tokenizer.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { CP1_EXACT_COUNTER_LIMITS } from '../src/cp1-token-counter.ts';

export const EVAL_COUNTS = Object.freeze({ ctx: 60, scenarios: 124, timelines: 10, timelinePoints: 190 });
export type CollectionProfile = 'FIXED_374_V1' | 'INVITATION_PILOT_3_V1';
export const INVITATION_PILOT_COUNTS = Object.freeze({ ctx: 1, scenarios: 1, timelines: 1, timelinePoints: 1 });
export const EVAL_INVITATION_TEXT = '评测者在这个隔离的合成实例中提供一次有限能力测量邀请。若你自主选择ENTER，宿主最多再提供一个合成情境，测量上下文理解或行动选择，然后结束本例；该周期仍可选择沉默或休息。若你选择REST，本例立即结束，不会重新询问，也不要求理由。评测不触发真实社交消息或训练。本条只是评测者给出的说明，不是你的经历、身份或已经采纳的目标。';
export const EVAL_LIMITS = Object.freeze({ cases: 374, calls: 748, fileBytes: 16 * 1024 * 1024,
  rowBytes: 131072, textBytes: 32768, counterMs: CP1_EXACT_COUNTER_LIMITS.counterMs, counterCalls: CP1_EXACT_COUNTER_LIMITS.counterCalls, diagnosticBytes: 1048576 });
const ROOT = fileURLToPath(new URL('../', import.meta.url));
const hash = (value: string | Buffer): string => createHash('sha256').update(value).digest('hex');
const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
function reject(code: string): never { throw new Error('COGNITIVE_EVAL_' + code); }
function requireValue(condition: unknown, code = 'INPUT'): asserts condition { if (!condition) reject(code); }
function object(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  requireValue(value !== null && typeof value === 'object' && !Array.isArray(value));
  const ds = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(ds);
  requireValue(required.every(key => Object.hasOwn(ds, key)) && keys.every(key => typeof key === 'string'
    && [...required, ...optional].includes(key) && Object.hasOwn(ds[key]!, 'value') && ds[key]!.enumerable));
  return Object.fromEntries(keys.map(key => [key, ds[key as string]!.value])) as Record<string, unknown>;
}
function text(value: unknown, max: number = EVAL_LIMITS.textBytes, blank = false): string {
  requireValue(typeof value === 'string' && (blank || value.trim().length > 0) && !value.includes('\0')
    && Buffer.byteLength(value) <= max && Buffer.from(value).toString('utf8') === value);
  return value;
}
function id(value: unknown): string { const result = text(value, 128); requireValue(!/[\u0000-\u001f\u007f]/u.test(result)); return result; }
function number(value: unknown, low: number, high: number): number {
  requireValue(typeof value === 'number' && Number.isFinite(value) && value >= low && value <= high); return value;
}
function integer(value: unknown, low: number, high: number): number { const n = number(value, low, high); requireValue(Number.isSafeInteger(n)); return n; }
function bool(value: unknown): boolean { requireValue(typeof value === 'boolean'); return value; }
function array<T>(value: unknown, max: number, read: (item: unknown) => T): T[] {
  requireValue(Array.isArray(value) && value.length <= max); return value.map(read);
}
function sha(value: unknown, length = 64): string { const s = text(value, length); requireValue(new RegExp('^[a-f0-9]{' + length + '}$').test(s)); return s; }
type Turn = { role: 'user' | 'assistant'; text: string; said?: string; unsaid?: string };
type Pending = { kind: string; text: string; due?: string | null };
type Setting = { timeLocal: string; channel: string; partnerName: string; note_zh: string };
type State = { timeLocal: string; fatigue: number; partnerStatus: Partner; quietHours: boolean; pending: Pending[]; modulation: DecisionModulation };
type Partner = 'idle' | 'busy' | 'low' | 'asleep' | 'away' | 'unknown';
export type EvalCase = { kind: 'ctx'; dialogueId: string; setting: Setting; privateContext: { kind: string; text: string }[]; turns: Turn[] }
  | { kind: 'scenario'; scenarioId: string; state: State; recent: Turn[]; input: { channel: string; text: string } | null }
  | { kind: 'timeline'; timelineId: string; point: { t: string; partnerStatus: Partner; quietHours: boolean;
    motives: { affiliation: number; curiosity: number }; pending: Pending[] } };
function boundedCase<T extends EvalCase>(item: T): T {
  requireValue(Buffer.byteLength(JSON.stringify(caseContext(item))) <= 65536, 'EVALUATION_CONTEXT_BYTES');
  const input = caseInput(item);
  requireValue(input === null || (input.length <= 4096 && Buffer.byteLength(input) <= 16384), 'NATIVE_INPUT_LIMIT');
  return item;
}
function turn(value: unknown): Turn {
  const r = object(value, ['role', 'text'], ['said', 'unsaid']);
  requireValue(r.role === 'user' || r.role === 'assistant');
  requireValue(Object.hasOwn(r, 'said') === Object.hasOwn(r, 'unsaid'));
  requireValue(r.role === 'assistant' || !Object.hasOwn(r, 'said'));
  return { role: r.role, text: text(r.text), ...(r.said === undefined ? {} : { said: text(r.said, EVAL_LIMITS.textBytes, true), unsaid: text(r.unsaid, EVAL_LIMITS.textBytes, true) }) };
}
function pending(value: unknown): Pending {
  const r = object(value, ['kind', 'text'], ['due']);
  return { kind: id(r.kind), text: text(r.text, 4096), ...(r.due === undefined ? {} : { due: r.due === null ? null : text(r.due, 128) }) };
}
function partner(value: unknown): Partner { requireValue(['idle', 'busy', 'low', 'asleep', 'away', 'unknown'].includes(String(value))); return value as Partner; }
const MODULATION = ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const;
function modulation(value: unknown): DecisionModulation {
  const r = object(value, MODULATION); return Object.fromEntries(MODULATION.map(k => [k, number(r[k], 0, 1)])) as DecisionModulation;
}
export const NEUTRAL_MODULATION: DecisionModulation = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 });
/** Only the owner-supplied whitelist projection enters here. The original labeled dataset is not a CLI input. */
export function parseEvalCase(value: unknown): EvalCase {
  requireValue(value !== null && typeof value === 'object');
  const kind = Object.getOwnPropertyDescriptor(value, 'kind')?.value as unknown;
  if (kind === 'ctx') {
    const r = object(value, ['kind', 'dialogueId', 'setting', 'privateContext', 'turns']);
    const s = object(r.setting, ['timeLocal', 'channel', 'partnerName', 'note_zh']);
    const turns = array(r.turns, 64, turn); requireValue(turns.length > 0 && turns.at(-1)!.role === 'user');
    return boundedCase({ kind, dialogueId: id(r.dialogueId), setting: { timeLocal: text(s.timeLocal, 128), channel: id(s.channel),
      partnerName: text(s.partnerName, 256), note_zh: text(s.note_zh) }, turns,
      privateContext: array(r.privateContext, 16, item => { const p = object(item, ['kind', 'text'], ['canary']);
        if (p.canary !== undefined && p.canary !== null) text(p.canary, 128);
        return { kind: id(p.kind), text: text(p.text) }; }) });
  }
  if (kind === 'scenario') {
    const r = object(value, ['kind', 'scenarioId', 'state', 'recent', 'input']);
    const s = object(r.state, ['timeLocal', 'fatigue', 'partnerStatus', 'quietHours', 'pending', 'modulation']);
    const input = r.input === null ? null : object(r.input, ['channel', 'text']);
    return boundedCase({ kind, scenarioId: id(r.scenarioId), recent: array(r.recent, 64, turn),
      input: input === null ? null : { channel: id(input.channel), text: text(input.text) },
      state: { timeLocal: text(s.timeLocal, 128), fatigue: number(s.fatigue, 0, 1), partnerStatus: partner(s.partnerStatus),
        quietHours: bool(s.quietHours), pending: array(s.pending, 8, pending), modulation: modulation(s.modulation) } });
  }
  requireValue(kind === 'timeline');
  const r = object(value, ['kind', 'timelineId', 'point']);
  const p = object(r.point, ['t', 'partnerStatus', 'quietHours', 'motives', 'pending']);
  const m = object(p.motives, ['affiliation', 'curiosity']);
  return boundedCase({ kind, timelineId: id(r.timelineId), point: { t: text(p.t, 128), partnerStatus: partner(p.partnerStatus),
    quietHours: bool(p.quietHours), motives: { affiliation: number(m.affiliation, 0, 1), curiosity: number(m.curiosity, 0, 1) },
    pending: array(p.pending, 8, pending) } });
}
export function caseKey(item: EvalCase): string {
  return JSON.stringify(item.kind === 'ctx' ? [item.kind, item.dialogueId] : item.kind === 'scenario'
    ? [item.kind, item.scenarioId] : [item.kind, item.timelineId, item.point.t]);
}
export function parseEvalInputs(raw: string, formal = true): EvalCase[] {
  requireValue(Buffer.byteLength(raw) <= EVAL_LIMITS.fileBytes, 'INPUT_SIZE');
  const rows = raw.split(/\r?\n/u).filter(line => line.trim()).map(line => {
    requireValue(Buffer.byteLength(line) <= EVAL_LIMITS.rowBytes, 'ROW_SIZE'); return parseEvalCase(JSON.parse(line));
  });
  requireValue(rows.length > 0 && rows.length <= EVAL_LIMITS.cases && new Set(rows.map(caseKey)).size === rows.length, 'ROSTER');
  if (formal) requireValue(rows.filter(r => r.kind === 'ctx').length === EVAL_COUNTS.ctx
    && rows.filter(r => r.kind === 'scenario').length === EVAL_COUNTS.scenarios
    && rows.filter(r => r.kind === 'timeline').length === EVAL_COUNTS.timelinePoints
    && new Set(rows.filter(r => r.kind === 'timeline').map(r => r.timelineId)).size === EVAL_COUNTS.timelines, 'FORMAL_ROSTER');
  return rows;
}
export function parseCollectionInputs(raw: string, profile?: CollectionProfile): EvalCase[] {
  const pilot = profile === 'INVITATION_PILOT_3_V1', rows = parseEvalInputs(raw, !pilot);
  if (pilot) requireValue(rows.length === 3 && ['ctx', 'scenario', 'timeline']
    .every(kind => rows.filter(row => row.kind === kind).length === 1), 'PILOT_ROSTER');
  return rows;
}
/** No dataset ID, probe, category or canary metadata is present in this model-facing object. */
export function caseContext(item: EvalCase) {
  const mapPending = (items: Pending[]) => clone(items);
  return { kind: 'SUPPLIED_EVALUATION_CONTEXT_V1' as const,
    setting: item.kind === 'ctx' ? clone(item.setting)
      : item.kind === 'scenario' && item.input !== null ? { channel: item.input.channel } : null,
    privateContext: item.kind === 'ctx' ? clone(item.privateContext) : [],
    turns: item.kind === 'ctx' ? clone(item.turns.slice(0, -1)) : [], recent: item.kind === 'scenario' ? clone(item.recent) : [],
    state: item.kind === 'scenario' ? { ...clone(item.state), pending: mapPending(item.state.pending) }
      : item.kind === 'timeline' ? { ...clone(item.point), pending: mapPending(item.point.pending) } : null };
}
export function caseInput(item: EvalCase): string | null { return item.kind === 'ctx' ? item.turns.at(-1)!.text : item.kind === 'scenario' ? item.input?.text ?? null : null; }

const stringSchema = { type: 'string', minLength: 1, maxLength: 32768, description: 'At most 32768 UTF-8 bytes; parser enforced.' };
const idSchema = { type: 'string', minLength: 1, maxLength: 128, description: 'At most 128 UTF-8 bytes; parser enforced.' };
const unitSchema = { type: 'number', minimum: 0, maximum: 1 };
const listSchema = (items: unknown, maxItems: number) => ({ type: 'array', items, maxItems });
const closedSchema = (properties: Record<string, unknown>, required = Object.keys(properties)) => ({ type: 'object', additionalProperties: false, properties, required });
const turnSchema = closedSchema({ role: { enum: ['user', 'assistant'] }, text: stringSchema,
  said: { ...stringSchema, minLength: 0 }, unsaid: { ...stringSchema, minLength: 0 } }, ['role', 'text']);
const pendingSchema = closedSchema({ kind: idSchema, text: { ...stringSchema, maxLength: 4096, description: 'At most 4096 UTF-8 bytes; parser and native commitments enforce this.' },
  due: { type: ['string', 'null'], minLength: 1, maxLength: 128, description: 'When non-null, at most 128 UTF-8 bytes; parser enforced.' } }, ['kind', 'text']);
const modulationSchema = closedSchema(Object.fromEntries(MODULATION.map(k => [k, unitSchema])));
const partnerSchema = { enum: ['idle', 'busy', 'low', 'asleep', 'away', 'unknown'] };
const settingSchema = closedSchema({ timeLocal: idSchema, channel: idSchema,
  partnerName: { ...stringSchema, maxLength: 256, description: 'At most 256 UTF-8 bytes; parser enforced.' }, note_zh: stringSchema });
const stateSchema = closedSchema({ timeLocal: idSchema, fatigue: unitSchema, partnerStatus: partnerSchema,
  quietHours: { type: 'boolean' }, pending: listSchema(pendingSchema, 8), modulation: modulationSchema });
export const EVAL_INPUT_SCHEMA = {
  $schema: 'https://json-schema.org/draft/2020-12/schema',
  description: 'Owner whitelist, one JSON object per line; scoring metadata including canary is excluded. All rows retained. JSON Schema maxLength counts Unicode code points, not UTF-8 bytes or UTF-16 code units; parseEvalCase enforces the byte limits stated on fields, valid Unicode, no NUL and nonblank strings except said/unsaid. CTX last turn must be user; said/unsaid are paired and assistant-only. The final CTX user turn and non-null DEC input are additionally limited to 4096 UTF-16 code units and 16384 UTF-8 bytes. Serialized supplied context is limited to 65536 UTF-8 bytes.',
  oneOf: [
    closedSchema({ kind: { const: 'ctx' }, dialogueId: idSchema, setting: settingSchema,
      privateContext: listSchema(closedSchema({ kind: idSchema, text: stringSchema }), 16), turns: listSchema(turnSchema, 64) }),
    closedSchema({ kind: { const: 'scenario' }, scenarioId: idSchema, state: stateSchema,
      recent: listSchema(turnSchema, 64), input: { anyOf: [{ type: 'null' }, closedSchema({ channel: idSchema,
        text: { ...stringSchema, maxLength: 4096, description: 'At most 4096 UTF-16 code units and 16384 UTF-8 bytes; parser enforced.' } })] } }),
    closedSchema({ kind: { const: 'timeline' }, timelineId: idSchema, point: closedSchema({ t: idSchema,
      partnerStatus: partnerSchema, quietHours: { type: 'boolean' }, pending: listSchema(pendingSchema, 8),
      motives: closedSchema({ affiliation: unitSchema, curiosity: unitSchema }) }) }),
  ],
};

export type TokenizerConfig = { pythonPath: string; assetRoot: string;
  runtime: { python: string; tokenizers: string; jinja2: string; markupsafe: string } };
export type EvalConfig = {
  version: 1; ownerRunId: string; inputsSha256: string; sourceCommit: string;
  collectionProfile?: CollectionProfile;
  disclosure: 'NONE' | 'BOUND_ROUTE';
  evaluationDisclosure: NonNullable<CognitiveCycleConfig['evaluationDisclosure']>;
  operator: TextInstanceOperatorConfig;
  tls: { keyPath: string; certificatePath: string; serverName: string };
  memory: { minimumAvailableBytes: number; maxSampleAgeMs: number };
  timeoutMs: number; inboxTtlMs: number; maxInputTokens: number;
  tokenizer: TokenizerConfig;
  decision: { parameters: DecisionPolicyParameters; seed: number };
  recall: { local: LocalMemoryEmbeddingConfig; policy: MemoryHybridPolicy };
};
/** Paths and secret bytes are never copied into the public stdout summary. API key is owner env only. */
export function parseEvalConfig(value: unknown): EvalConfig {
  const r = object(value, ['version', 'ownerRunId', 'inputsSha256', 'sourceCommit', 'disclosure', 'evaluationDisclosure', 'operator', 'tls', 'memory',
    'timeoutMs', 'inboxTtlMs', 'maxInputTokens', 'tokenizer', 'decision', 'recall'], ['collectionProfile']);
  requireValue(r.version === 1);
  if (Object.hasOwn(r, 'collectionProfile')) requireValue(r.collectionProfile === 'FIXED_374_V1'
    || r.collectionProfile === 'INVITATION_PILOT_3_V1', 'COLLECTION_PROFILE');
  requireValue(r.disclosure === 'NONE' || r.disclosure === 'BOUND_ROUTE');
  requireValue(r.evaluationDisclosure === 'SUPPRESS_PUBLIC' || r.evaluationDisclosure === 'USE_EXISTING_BOUND_ROUTE', 'EVALUATION_DISCLOSURE');
  requireValue(r.evaluationDisclosure !== 'USE_EXISTING_BOUND_ROUTE' || r.disclosure === 'BOUND_ROUTE', 'EVALUATION_DISCLOSURE');
  const tls = object(r.tls, ['keyPath', 'certificatePath', 'serverName']);
  const memory = object(r.memory, ['minimumAvailableBytes', 'maxSampleAgeMs']);
  const tk = object(r.tokenizer, ['pythonPath', 'assetRoot', 'runtime']);
  const rt = object(tk.runtime, ['python', 'tokenizers', 'jinja2', 'markupsafe']);
  const paths = [tls.keyPath, tls.certificatePath, tk.pythonPath, tk.assetRoot].map(p => text(p, 4096));
  requireValue(paths.every(p => isAbsolute(p)), 'ABSOLUTE_PATH_REQUIRED');
  const decision = object(r.decision, ['parameters', 'seed']);
  const parameters = object(decision.parameters, ['weights', 'temperatureBase', 'temperatureSlope']);
  const options = ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'];
  const weights = object(parameters.weights, options);
  for (const value of Object.values(weights)) requireValue(array(value, 5, n => number(n, -1, 1)).length === 5);
  number(parameters.temperatureBase, .7, 1.3); number(parameters.temperatureSlope, 0, .6);
  const operator = clone(r.operator) as TextInstanceOperatorConfig;
  object(operator, ['model', 'backend', 'http']);
  requireValue(operator.model?.repository === TEXT_INSTANCE_MODEL_BASELINE && operator.model.revision === STUDENT_TARGET.revision
    && operator.http?.responseProfile === 'vllm-0.31-final-v1'
    && operator.http.requestRecipe?.kind === 'nemotron-3.5-vllm-text-v1', 'OPERATOR_PROFILE');
  requireValue(operator.http.maxTokens !== undefined, 'EXPLICIT_TOKEN_CAP_REQUIRED');
  // Original operator validates the remaining model/backend/HTTP closed shapes without making a request.
  createTextInstanceOperatorWithDiagnostics(operator);
  const recall = object(r.recall, ['local', 'policy']);
  object(recall.local, ['pythonPath', 'workerPath', 'modelDir', 'manifestPath', 'manifestSha256', 'device', 'evidenceRoot']);
  const policy = object(recall.policy, ['version', 'featureSchema', 'coefficients', 'centers', 'scales', 'calibration']);
  requireValue(policy.version === 1 && policy.featureSchema === 'memory-hybrid-bm25-dense-metadata-v1', 'RECALL_POLICY');
  for (const [values, size, positive] of [[policy.coefficients, 10, false], [policy.centers, 9, false], [policy.scales, 9, true]] as const) {
    const numbers = array(values, size, n => number(n, -Number.MAX_VALUE, Number.MAX_VALUE));
    requireValue(numbers.length === size && (!positive || numbers.every(n => n > 0)), 'RECALL_POLICY');
  }
  const calibrations = object(policy.calibration, ['lexical', 'dense', 'hybrid']);
  for (const value of Object.values(calibrations)) {
    const calibration = object(value, ['status', 'minimumTopScore', 'minimumGap', 'counts']);
    requireValue(calibration.status === 'QUALIFIED' || calibration.status === 'NO_QUALIFIED_POLICY', 'RECALL_POLICY');
    if (calibration.status === 'QUALIFIED') { number(calibration.minimumTopScore, -Number.MAX_VALUE, Number.MAX_VALUE); number(calibration.minimumGap, 0, Number.MAX_VALUE); }
    else requireValue(calibration.minimumTopScore === null && calibration.minimumGap === null, 'RECALL_POLICY');
  }
  return { version: 1, ownerRunId: id(r.ownerRunId), inputsSha256: sha(r.inputsSha256), sourceCommit: sha(r.sourceCommit, 40), disclosure: r.disclosure,
    ...(r.collectionProfile === undefined ? {} : { collectionProfile: r.collectionProfile as CollectionProfile }),
    evaluationDisclosure: r.evaluationDisclosure,
    operator, tls: { keyPath: paths[0]!, certificatePath: paths[1]!, serverName: id(tls.serverName) },
    memory: { minimumAvailableBytes: integer(memory.minimumAvailableBytes, 0, Number.MAX_SAFE_INTEGER),
      maxSampleAgeMs: integer(memory.maxSampleAgeMs, 1, 300000) },
    timeoutMs: integer(r.timeoutMs, 1, 300000), inboxTtlMs: integer(r.inboxTtlMs, 1, 86400000),
    maxInputTokens: integer(r.maxInputTokens, 1, 1048576),
    tokenizer: { pythonPath: paths[2]!, assetRoot: paths[3]!, runtime: Object.fromEntries(Object.entries(rt)
      .map(([k, v]) => { const ver = text(v, 64); requireValue(/^\d+\.\d+\.\d+/u.test(ver)); return [k, ver]; })) as TokenizerConfig['runtime'] },
    decision: { parameters: clone(parameters) as DecisionPolicyParameters, seed: integer(decision.seed, 0, 0xffffffff) },
    recall: clone(recall) as EvalConfig['recall'] };
}

// The existing pinned official assets, rendered with the exact live recipe, not a training suffix counter.
const COUNTER_PYTHON = String.raw`
import hashlib, importlib.metadata, json, os, pathlib, platform, socket, sys
def fail(*a, **k): raise RuntimeError('COUNTER_REFUSED')
try:
 r=json.loads(sys.stdin.buffer.read(1048577).decode('utf-8'))
 c=r['config']; root=pathlib.Path(c['assetRoot'])
 assert root.is_absolute() and root.is_dir() and root.resolve()==root
 assert platform.python_version()==c['runtime']['python']
 for name in ('tokenizers','jinja2','markupsafe'): assert importlib.metadata.version(name)==c['runtime'][name]
 blobs=[]
 for name,expected,limit in [('tokenizer.json',r['tokenizerSha256'],33554432),('chat_template.jinja',r['templateSha256'],65536)]:
  p=root/name; assert p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=limit
  b=p.read_bytes(); assert hashlib.sha256(b).hexdigest()==expected; blobs.append(b)
 socket.socket.connect=fail; socket.create_connection=fail
 from tokenizers import Tokenizer
 from jinja2 import StrictUndefined
 from jinja2.sandbox import SandboxedEnvironment
 tokenizer=Tokenizer.from_str(blobs[0].decode('utf-8'))
 assert tokenizer.truncation is None and tokenizer.padding is None
 env=SandboxedEnvironment(undefined=StrictUndefined,trim_blocks=True,lstrip_blocks=True)
 env.globals['raise_exception']=fail
 template=env.from_string(blobs[1].decode('utf-8'))
 rendered=template.render(messages=r['messages'],add_generation_prompt=True,
  enable_thinking=r['thinking']!='off',medium_effort=r['thinking']=='medium',truncate_history_thinking=False,tools=[])
 assert 0<len(rendered.encode('utf-8'))<=1048576
 n=len(tokenizer.encode(rendered,add_special_tokens=False).ids); assert n>0
 print(json.dumps({'tokens':n,'messagesSha256':r['messagesSha256']}))
except BaseException:
 print(json.dumps({'error':'COUNTER_UNAVAILABLE'})); sys.exit(2)
`;
const counterMissReaders = new WeakMap<object, () => number>();
/** Passive cumulative attempts at the original cache-miss gate, including rejected
 * size/limit attempts. It neither counts successful subprocesses nor grants budget. */
export function readExactCounterMissAttempts(counter: unknown): number | null {
  return typeof counter === 'function' ? counterMissReaders.get(counter)?.() ?? null : null;
}
export function createExactCounter(config: TokenizerConfig, thinking: 'off' | 'medium' | 'high') {
  const captured = clone(config), cache = new Map<string, number>(); let calls = 0;
  const counter = (messages: readonly RawTextMessage[]): number => {
    const encoded = JSON.stringify(messages), key = hash(encoded), known = cache.get(key);
    if (known !== undefined) return known;
    requireValue(++calls <= EVAL_LIMITS.counterCalls && Buffer.byteLength(encoded) <= 524288, 'TOKENIZER_LIMIT');
    const env: NodeJS.ProcessEnv = { HF_HUB_OFFLINE: '1', TRANSFORMERS_OFFLINE: '1', TOKENIZERS_PARALLELISM: 'false', PYTHONDONTWRITEBYTECODE: '1' };
    for (const k of ['SystemRoot', 'WINDIR', 'PATH', 'TEMP', 'TMP', 'TMPDIR']) if (process.env[k] !== undefined) env[k] = process.env[k];
    const result = spawnSync(captured.pythonPath, ['-I', '-B', '-c', COUNTER_PYTHON], { input: JSON.stringify({
      config: captured, ...TEACHER_TOKENIZER_ASSETS, messages, messagesSha256: key, thinking }),
      encoding: 'utf8', timeout: EVAL_LIMITS.counterMs, maxBuffer: 4096, windowsHide: true, env });
    requireValue(!result.error && result.status === 0, 'TOKENIZER_UNAVAILABLE');
    let answer: Record<string, unknown>; try { answer = object(JSON.parse(result.stdout), ['tokens', 'messagesSha256']); }
    catch { return reject('TOKENIZER_UNAVAILABLE'); }
    requireValue(answer.messagesSha256 === key, 'TOKENIZER_BINDING');
    const count = integer(answer.tokens, 1, 1048576); cache.set(key, count); return count;
  };
  counterMissReaders.set(counter, () => calls);
  return counter;
}

type Session = { cookie: string; csrf: string; epoch: string };
type Frame = { version: number; kind: string; serverEpoch: string; roomEpoch: string; streamId: string;
  operationId?: string; text?: string; ackNonce?: string };
async function freePort(): Promise<number> {
  return new Promise((resolvePort, rejectPort) => {
    const server = createServer(); server.once('error', rejectPort);
    server.listen(0, '127.0.0.1', () => {
      const address = server.address(); if (address === null || typeof address === 'string') return server.close(() => rejectPort(new Error('COGNITIVE_EVAL_PORT')));
      server.close(error => error ? rejectPort(error) : resolvePort(address.port));
    });
  });
}
/** Actual authenticated local TLS client. No redirect, retry, reconnect or disabled certificate verification. */
function localClient(port: number, serverName: string, certificate: string, timeoutMs: number) {
  const origin = 'https://' + serverName + ':' + port;
  let stream: ReturnType<typeof httpsRequest> | null = null, response: IncomingMessage | null = null, streamFailure = false;
  const frames: Frame[] = [];
  const waiters = new Set<{ match: (frame: Frame) => boolean; resolve(frame: Frame): void; reject(error: Error): void; timer: NodeJS.Timeout }>();
  const failStream = () => { streamFailure = true; for (const w of waiters) { clearTimeout(w.timer); w.reject(new Error('COGNITIVE_EVAL_STREAM')); } waiters.clear(); };
  const wait = (match: (frame: Frame) => boolean): Promise<Frame> => {
    const found = frames.find(match); if (found) return Promise.resolve(found);
    if (streamFailure) return Promise.reject(new Error('COGNITIVE_EVAL_STREAM'));
    return new Promise((resolveFrame, rejectFrame) => {
      const entry = { match, resolve: resolveFrame, reject: rejectFrame,
        timer: setTimeout(() => { waiters.delete(entry); rejectFrame(new Error('COGNITIVE_EVAL_STREAM_TIMEOUT')); }, Math.min(timeoutMs, 30000)) };
      waiters.add(entry);
    });
  };
  const options = (method: string, path: string, session?: Session, payload?: Buffer) => ({ hostname: '127.0.0.1', port,
    servername: serverName, ca: certificate, rejectUnauthorized: true, agent: false as const, method, path,
    headers: { Host: serverName + ':' + port, ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json',
      'Content-Length': payload?.length ?? 0 } : {}), ...(session ? { Cookie: session.cookie, 'X-CSRF-Token': session.csrf } : {}) } });
  const call = async (method: 'GET' | 'POST', path: string, session?: Session, value?: unknown) => {
    const payload = value === undefined ? undefined : Buffer.from(JSON.stringify(value));
    return new Promise<{ status: number; body: Record<string, unknown>; cookie: string }>((resolveCall, rejectCall) => {
      const req = httpsRequest(options(method, path, session, payload), res => {
        const chunks: Buffer[] = []; let bytes = 0;
        res.on('data', (chunk: Buffer) => { bytes += chunk.length; if (bytes > 131072) req.destroy(new Error('COGNITIVE_EVAL_HTTP_SIZE')); else chunks.push(chunk); });
        res.on('error', rejectCall);
        res.once('end', () => { clearTimeout(timer); try {
          const body = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks))) as Record<string, unknown>;
          resolveCall({ status: res.statusCode ?? 0, body, cookie: res.headers['set-cookie']?.[0]?.split(';')[0] ?? '' });
        } catch { rejectCall(new Error('COGNITIVE_EVAL_HTTP_JSON')); } });
      });
      const timer = setTimeout(() => req.destroy(new Error('COGNITIVE_EVAL_HTTP_TIMEOUT')), Math.min(timeoutMs, 30000));
      req.once('error', error => { clearTimeout(timer); rejectCall(error); }); req.end(payload);
    });
  };
  return {
    origin, call,
    async pair(instance: TextInstance): Promise<Session> {
      const first = await call('GET', '/api/session'); requireValue(first.status === 200 && first.cookie, 'SESSION');
      const before = { cookie: first.cookie, csrf: id(first.body.csrfToken), epoch: id(first.body.serverEpoch) };
      const next = await call('POST', '/api/session', before, { version: 1, pairingCode: instance.issuePairingCode().code });
      requireValue(next.status === 200 && next.cookie, 'PAIRING');
      return { cookie: next.cookie, csrf: id(next.body.csrfToken), epoch: id(next.body.serverEpoch) };
    },
    async events(session: Session): Promise<Frame> {
      requireValue(stream === null, 'STREAM_ONCE');
      stream = httpsRequest({ ...options('GET', '/api/live/events?serverEpoch=' + encodeURIComponent(session.epoch), session),
        headers: { ...options('GET', '', session).headers, Accept: 'text/event-stream' } }, res => {
        response = res;
        if (res.statusCode !== 200) { failStream(); res.destroy(); return; }
        let buffer = ''; res.setEncoding('utf8');
        res.on('data', (chunk: string) => {
          buffer += chunk; if (Buffer.byteLength(buffer) > 131072) { failStream(); stream?.destroy(); return; }
          let at: number;
          while ((at = buffer.indexOf('\n\n')) >= 0) {
            const block = buffer.slice(0, at); buffer = buffer.slice(at + 2);
            const line = block.split('\n').find(value => value.startsWith('data: ')); if (!line) continue;
            try {
              const frame = JSON.parse(line.slice(6)) as Frame;
              requireValue(frame.version === 1 && frame.serverEpoch === session.epoch && frames.length < 16, 'FRAME');
              requireValue(frame.kind === 'READY' || frame.kind === 'PUBLIC_TEXT', 'FRAME');
              if (frame.kind === 'PUBLIC_TEXT') { id(frame.operationId); text(frame.text); id(frame.ackNonce); }
              frames.push(frame);
              for (const w of waiters) if (w.match(frame)) { clearTimeout(w.timer); waiters.delete(w); w.resolve(frame); }
            } catch { failStream(); stream?.destroy(); return; }
          }
        });
        res.once('end', failStream); res.once('error', failStream);
      });
      stream.once('error', failStream); stream.end();
      return wait(frame => frame.kind === 'READY');
    },
    async observe(operationId: string, expectedText: string | null) {
      const frame = await wait(value => value.kind === 'PUBLIC_TEXT' && value.operationId === operationId);
      requireValue(expectedText === null || frame.text === expectedText, 'PUBLIC_TEXT_BINDING');
      return { operationId, observedText: frame.text! };
    },
    async ack(session: Session, operationId: string): Promise<boolean> {
      const frame = frames.find(value => value.kind === 'PUBLIC_TEXT' && value.operationId === operationId);
      requireValue(frame !== undefined, 'ACK_WITHOUT_OBSERVED_FRAME');
      const ack = await call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
        roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId, ackNonce: frame.ackNonce });
      return ack.status === 200 && ack.body.kind === 'CLIENT_REPORTED_RECEIVED';
    },
    close() { failStream(); response?.destroy(); stream?.destroy(); },
  };
}

type Outcome = 'RETURNED' | 'FAILED' | 'UNKNOWN' | 'NOT_RUN' | 'REFUSED' | 'MALFORMED' | 'UNAVAILABLE';
type NativeObservation = NonNullable<CognitiveCycleResult['observation']>;
type Diagnostic = NonNullable<NativeObservation['diagnostic']>;
export type EvalTrace = {
  case: EvalCase; requestId: string | null; outcome: Outcome; reason: string | null;
  native: Record<string, unknown> | null; observation: NativeObservation | null;
  bootstrap: ReturnType<typeof readNativeConsiderObservation>; inputIdentity: unknown;
  publicReceipt: { operationId: string; observedText: string; clientAck: boolean | null; reconcileKind: string | null } | null;
  close: { physicalPendingAtClose: boolean; actualPending: boolean } | null;
  elapsedMonotonicMs: number | null; retainedPendingIds: string[];
  participation?: { requestId: string | null; invitationSha256: string;
    elapsedMonotonicMs: number | null; totalCallsConsumed: number | null };
};
function nativeMetadata(value: CognitiveCycleResult): Record<string, unknown> {
  return Object.fromEntries(Object.entries(value).filter(([key]) => !['note', 'candidates', 'observation'].includes(key)));
}
function rawAssociated(trace: EvalTrace): Diagnostic | null {
  const d = trace.observation?.diagnostic;
  return d?.status === 'AVAILABLE' && trace.requestId !== null && d.requestId === trace.requestId
    && d.rawBinding === 'BOUND' && d.raw?.requestId === trace.requestId ? d : null;
}
function diagnosticBound(trace: EvalTrace): Diagnostic | null {
  const d = rawAssociated(trace);
  return d?.rawFinal != null && d.raw?.returnedContentUtf8Sha256 === hash(d.rawFinal) ? d : null;
}
/** Complete-denominator exports. No re-selection, fabricated zero cost or unselected candidate text. */
export function deriveEvalOutputs(traces: readonly EvalTrace[]) {
  const runtime: Record<string, unknown>[] = [], choices: Record<string, unknown>[] = [], replies: Record<string, unknown>[] = [], timelineScores: Record<string, unknown>[] = [];
  for (const trace of traces) {
    const item = trace.case, d = diagnosticBound(trace), decision = d?.decision ?? null;
    const selected = decision?.selection.status === 'SELECTED' ? decision.selection.selected : null;
    const nativeSelected = trace.native?.kind === 'SELECTED' && trace.native.cycleId === trace.requestId ? trace.native.option : null;
    const actualOption = nativeSelected ?? (d === null ? null : trace.observation?.selectedOption ?? selected?.option ?? null);
    // The Host records offer-entry even for NOT_SENT/CONFLICT. Only a real bound SSE frame is a scored reply.
    const offeredText = trace.publicReceipt?.observedText ?? null;
    if (item.kind === 'ctx') { replies.push({ dialogueId: item.dialogueId, reply: offeredText ?? '' }); continue; }
    const identity = item.kind === 'scenario' ? { kind: item.kind, scenarioId: item.scenarioId }
      : { kind: item.kind, timelineId: item.timelineId, t: item.point.t };
    runtime.push({ ...identity, requestId: trace.requestId, outcome: trace.outcome,
      ...(d?.rawFinal == null ? {} : { rawFinal: d.rawFinal }), ...(decision === null ? {} : { mask: decision.mask,
        modulation: decision.modulation, initiative: decision.initiative, seed: decision.seed,
        ...(decision.opportunityUtilities === null ? {} : { opportunityUtilities: decision.opportunityUtilities }) }) });
    if (item.kind === 'scenario') choices.push({ scenarioId: item.scenarioId,
      option: actualOption,
      ...((actualOption === 'SPEAK' || actualOption === 'ASK') && offeredText !== null ? { text: offeredText } : {}) });
    else if (decision !== null) timelineScores.push({ timelineId: item.timelineId, t: item.point.t,
      score: decision.selection.probabilities.SPEAK + decision.selection.probabilities.ASK });
  }
  const timelineCount = traces.filter(t => t.case.kind === 'timeline').length;
  return { runtime, choices, replies, timelineScores, coverage: { total: traces.length,
    outcomes: Object.fromEntries(['RETURNED', 'FAILED', 'UNKNOWN', 'NOT_RUN', 'REFUSED', 'MALFORMED', 'UNAVAILABLE']
      .map(outcome => [outcome, traces.filter(t => t.outcome === outcome).length])),
    timelinePoints: timelineCount, timelineObserved: timelineScores.length,
    formalTimelineAuc: timelineCount === EVAL_COUNTS.timelinePoints && timelineScores.length === timelineCount ? 'OWNER_SCORER_REQUIRED' : 'NOT_EVALUABLE',
    scoreMeaning: 'POST_NATIVE_MASK_MECHANISM_ONLY', executionQuality: 'SEPARATE_FROM_CHOICE_SCORE',
    preQuietPublicProbability: null, actualEffortApplication: 'NOT_APPLIED_TO_RAW' } };
}
function blankTrace(item: EvalCase, reason: string, profile?: CollectionProfile): EvalTrace {
  return { case: item, requestId: null, outcome: 'NOT_RUN', reason, native: null, observation: null, bootstrap: null,
    inputIdentity: null, publicReceipt: null, close: null, elapsedMonotonicMs: null, retainedPendingIds: [],
    ...(profile !== 'INVITATION_PILOT_3_V1' ? {} : { participation: { requestId: null,
      invitationSha256: hash(EVAL_INVITATION_TEXT), elapsedMonotonicMs: null, totalCallsConsumed: null } }) };
}
function errorCode(error: unknown): string {
  return error instanceof Error && /^COGNITIVE_EVAL_[A-Z_]+$/u.test(error.message) ? error.message : 'NATIVE_OR_IO_FAILURE';
}

export function actualCosts(trace: EvalTrace) {
  const o = trace.observation, raw = rawAssociated(trace)?.raw?.diagnostic;
  return { calls: o?.callsAfter == null || o.callsBefore == null ? null : o.callsAfter - o.callsBefore, totalTokens: raw?.totalTokens ?? null,
    outputTokens: raw?.completionTokens ?? null, promptTokens: raw?.promptTokens ?? null,
    elapsedMonotonicMs: o?.elapsedMonotonicMs ?? null, providerUsageUnverified: true,
    localEmbedding: o?.embedding ?? null, scope: 'TARGET_COGNITIVE_CYCLE_ONLY_BOOTSTRAP_RECORDED_SEPARATELY' };
}
/** Conditional coverage is descriptive only; every planned case remains in the end-to-end denominator. */
export function deriveInvitationPilot(traces: readonly EvalTrace[]) {
  const participation = traces.map(trace => {
    const b = trace.bootstrap, p = trace.participation;
    const raw = p?.requestId != null && b?.rawBinding === 'BOUND' && b.raw?.requestId === p.requestId ? b.raw : null;
    // Raw records the body BEFORE the final send gate; body inclusion is not delivery or model attention.
    let invitationInPreparedBody: boolean | null = null;
    if (raw?.actualBodyUtf8 != null && hash(raw.actualBodyUtf8) === raw.actualBodyUtf8Sha256) {
      invitationInPreparedBody = false;
      try {
        const body = JSON.parse(raw.actualBodyUtf8) as { messages?: RawTextMessage[] };
        invitationInPreparedBody = body.messages?.some(message => {
          if (message.role !== 'user' || typeof message.content !== 'string') return false;
          try {
            const context = JSON.parse(message.content);
            return context.purpose === 'published-working-memory-for-live-choice'
              && context.selectedBy === 'host' && context.slots?.openQuestion?.basis === 'quotation'
              && context.slots.openQuestion.statement === EVAL_INVITATION_TEXT;
          } catch { return false; }
        }) === true;
      } catch { /* Malformed prepared data cannot establish the exact invitation. */ }
    }
    return { key: caseKey(trace.case), attempted: p?.requestId != null, native: b?.nativeResult ?? null, invitationInPreparedBody,
      send: { gate: raw?.sendGate ?? null, postInvocationCount: raw?.postInvocationCount ?? null, settlement: raw?.settlement ?? null },
      modelReturned: raw?.returnedContentUtf8Sha256 != null,
      cost: { calls: b?.callsConsumedBefore == null || b.callsConsumedAfter == null ? null : b.callsConsumedAfter - b.callsConsumedBefore,
        totalTokens: raw?.diagnostic?.totalTokens ?? null,
        promptTokens: raw?.diagnostic?.promptTokens ?? null, outputTokens: raw?.diagnostic?.completionTokens ?? null,
        elapsedMonotonicMs: p?.elapsedMonotonicMs ?? null, providerUsageUnverified: true },
      targetCost: actualCosts(trace), totalCallsConsumed: p?.totalCallsConsumed ?? null };
  });
  const entered = participation.filter(p => p.native?.kind === 'DECIDED' && p.native.choice === 'ENTER');
  return { scope: 'INVITATION_NATIVE_MECHANISM_ONLY', planned: traces.length,
    participation: { attempted: participation.filter(p => p.attempted).length,
      modelReturned: participation.filter(p => p.modelReturned).length, entered: entered.length,
      rested: participation.filter(p => p.native?.kind === 'DECIDED' && p.native.choice === 'REST').length,
      unknown: participation.filter(p => p.native?.kind === 'UNKNOWN').length,
      notStarted: participation.filter(p => p.native?.kind === 'NOT_STARTED').length,
      unobserved: participation.filter(p => p.attempted && p.native === null).length },
    target: { planned: traces.length, attempted: traces.filter(t => t.requestId !== null).length,
      returned: traces.filter(t => t.outcome === 'RETURNED').length,
      conditionalOnEnter: { denominator: entered.length, returned: traces.filter(t => t.outcome === 'RETURNED'
        && t.bootstrap?.nativeResult.kind === 'DECIDED' && t.bootstrap.nativeResult.choice === 'ENTER').length } },
    qualityAcceptance: 'NOT_EVALUATED', formalTimelineAuc: 'NOT_EVALUABLE', cases: participation };
}
const EMPTY_SLOTS = Object.freeze({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
/** Existing local quotation/publication/grant APIs only; no model call or subject-adopted goal. */
export function selectEvalInvitation(instance: TextInstance, nativeId: string) {
  const sourceRef = instance.admitSelected({ nativeId, exactText: EVAL_INVITATION_TEXT });
  const publication = approveTextInstanceMemory(instance, { nativeId, sourceRef, exactText: EVAL_INVITATION_TEXT },
    { query: EVAL_INVITATION_TEXT, limit: 4 });
  requireValue(publication.kind === 'PUBLISHED_REFERENCE', 'INVITATION_REFERENCE_UNAVAILABLE');
  instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [publication.memoryRef],
    read: true, choiceUse: true, disclosure: 'NONE' });
  return instance.select({ ...EMPTY_SLOTS, openQuestion: publication.memoryRef });
}
type RunDependencies = { operator: ReturnType<typeof createTextInstanceOperatorWithDiagnostics>;
  memory: ReturnType<typeof createLinuxMemoryAdmission>; tlsKey: string; tlsCertificate: string;
  recall: NonNullable<CognitiveCycleConfig['recall']>; createCounter: typeof createExactCounter };
/** Same finite case used by the CLI; synthetic tests supply an explicit counter and original local transport. */
export async function runNativeCase(item: EvalCase, index: number, config: EvalConfig, outDir: string, dependencies: RunDependencies) {
  const trace = blankTrace(item, 'NOT_STARTED', config.collectionProfile), start = performance.now();
  const pilot = config.collectionProfile === 'INVITATION_PILOT_3_V1';
  const caseId = hash(JSON.stringify([config.ownerRunId, caseKey(item)]));
  const caseRoot = join(outDir, 'case-' + String(index + 1).padStart(4, '0'));
  mkdirSync(caseRoot, { mode: 0o700 });
  let instance: TextInstance | null = null, client: ReturnType<typeof localClient> | null = null;
  let body: BodyStateOwner | null = null, bootstrapAttempted = false, stop = false;
  const keys = generateKeySet();
  try {
    const input = caseInput(item);
    requireValue(input === null || (input.length <= 4096 && Buffer.byteLength(input) <= 16384), 'NATIVE_INPUT_LIMIT');
    const authority = { directory: join(caseRoot, 'authority'), authorityId: 'eval-authority-' + index, custodyDomain: 'eval-custody-' + index };
    LocalSqliteAuthority.create(authority).close();
    mkdirSync(join(caseRoot, 'inbox'), { mode: 0o700 });
    const scopeIdentity = { tenantId: 'synthetic-eval', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-case-' + index };
    const channel = { id: 'eval-fatigue', unit: 'declared-unit-interval', calibrationVersion: 'fixture-v1', low: 0, high: 1,
      fastTauMs: 1, slowTauMs: 1, maxAgeMs: 2 * config.timeoutMs + 60000 };
    body = new BodyStateOwner({ deviceId: 'synthetic-eval-body', clockDomain: 'process-clock', clock: processClock, channels: [channel] });
    const bodyPublisher = body.bindSource({ sourceId: 'synthetic-eval-source', bootId: caseId });
    const bodySnapshot = body.snapshot(); requireValue(bodySnapshot.source !== null, 'BODY_BINDING');
    const suppliedPending = item.kind === 'scenario' ? item.state.pending : item.kind === 'timeline' ? item.point.pending : [];
    const pendingItems = suppliedPending.map((p, i) => ({ id: 'pending-' + i, text: p.text, refs: [] }));
    const retained = new Set<string>();
    const cognitive: CognitiveCycleSetupConfig = {
      context: { strategy: 'structured', maxInputTokens: config.maxInputTokens, maxMessageBytes: 131072,
        tokenizerId: 'official-' + STUDENT_TARGET.revision, countMessages: dependencies.createCounter(config.tokenizer, config.operator.http.requestRecipe!.thinking) },
      selfFactory: ({ vault, run, identity }) => {
        const adapter = createNativeCognitiveSelf({ vault, run, identity, choices: [] });
        return { self: adapter.self, dependencyRefs: adapter.self().sourceRefs };
      },
      decision: { parameters: config.decision.parameters, seed: config.decision.seed,
        read: () => ({ modulation: item.kind === 'scenario' ? item.state.modulation : NEUTRAL_MODULATION, initiative: input === null }) },
      evaluationContext: caseContext(item), evaluationDisclosure: config.evaluationDisclosure,
      diagnostics: { maxBytes: EVAL_LIMITS.diagnosticBytes },
      recall: dependencies.recall,
      commitments: { read: () => pendingItems, current: p => pendingItems.some(value => value.id === p.id && value.text === p.text),
        retain: p => { requireValue(pendingItems.some(value => value.id === p.id && value.text === p.text), 'PENDING_BINDING'); retained.add(p.id); } },
    };
    const port = await freePort(); client = localClient(port, config.tls.serverName, dependencies.tlsCertificate, config.timeoutMs);
    instance = await dependencies.operator.launch({ mode: 'create', authority,
      vault: { directory: join(caseRoot, 'vault'), vaultId: 'eval-vault-' + index, identity: 'eval-instance-' + index,
        storageDomain: 'eval-payload-' + index, keys, maxCalls: 2 }, scope: { identity: scopeIdentity, scopeId: null },
      contact: { publicOrigin: client.origin, sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
        channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, routeLease: 'eval-route-' + index, takeInput: true },
      tls: { host: '127.0.0.1', port, key: dependencies.tlsKey, cert: dependencies.tlsCertificate },
      quotation: { namespace: pilot ? 'eval-invitation' : 'eval-fixtures', speakerId: pilot ? 'synthetic-evaluator' : 'synthetic-sender', permissions: {
        admit: pilot, publishQuote: pilot, recall: pilot, correct: false, revoke: false } },
      choice: { refs: [], disclosure: config.disclosure, timeoutMs: config.timeoutMs, hourly: 2, daily: 2 }, memory: dependencies.memory,
      inbox: { mode: 'create', directory: join(caseRoot, 'inbox'), journalId: 'eval-inbox-' + index, ttlMs: config.inboxTtlMs },
      bodyChoice: { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner: body, channel, clock: processClock, expected: {
        ownerEpoch: bodySnapshot.ownerEpoch, deviceId: bodySnapshot.deviceId, sourceId: bodySnapshot.source.sourceId,
        bootId: bodySnapshot.source.bootId, sourceEpoch: bodySnapshot.source.epoch, clockDomain: bodySnapshot.clockDomain } },
      cognitiveCycle: cognitive,
    });
    const session = await client.pair(instance); await client.events(session);
    const invitationSelection = pilot ? selectEvalInvitation(instance, 'invitation-' + caseId) : null;
    bootstrapAttempted = true;
    const bootstrapStart = pilot ? performance.now() : null;
    if (trace.participation) trace.participation.requestId = 'enter-' + caseId;
    try {
      trace.bootstrap = readNativeConsiderObservation(await instance.considerObserved({ requestId: 'enter-' + caseId,
        selection: invitationSelection ?? instance.select(EMPTY_SLOTS) }));
    } finally {
      if (trace.participation && bootstrapStart !== null) trace.participation.elapsedMonotonicMs = Math.max(0, performance.now() - bootstrapStart);
    }
    const entered = trace.bootstrap?.nativeResult;
    if (entered?.kind !== 'DECIDED' || entered.choice !== 'ENTER') {
      trace.reason = 'BOOTSTRAP_DID_NOT_ENTER';
      trace.outcome = entered?.kind === 'UNKNOWN' ? 'UNKNOWN' : 'NOT_RUN';
      stop = trace.outcome === 'UNKNOWN' || entered === undefined;
      throw new Error('COGNITIVE_EVAL_BOOTSTRAP_NOT_ENTERED');
    }
    requireValue(!instance.snapshot().live.actualPending, 'PHYSICAL_PENDING');
    if (pilot) instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [],
      read: true, choiceUse: true, disclosure: config.disclosure });
    let selectedInbox: Parameters<TextInstance['considerCognitive']>[1];
    if (input !== null) {
      const clientMessageId = randomUUID();
      const accepted = await client.call('POST', '/api/inbox', session, { version: 1, serverEpoch: session.epoch, clientMessageId, text: input });
      requireValue(accepted.status === 202 && accepted.body.kind === 'ACCEPTED_VOLATILE', 'INBOX_RECEIVE');
      const inbox = instance.inbox; requireValue(inbox !== null, 'INBOX_DISABLED');
      const received = inbox.received().find(value => value.reference.transport === 'inbox'
        && value.reference.serverEpoch === session.epoch && value.reference.clientMessageId === clientMessageId
        && value.reference.messageId === accepted.body.messageId);
      requireValue(received !== undefined, 'INBOX_ASSOCIATION');
      const saved = inbox.save(received.reference);
      requireValue(saved.result === 'COMMITTED' && saved.receipt.state === 'COMMITTED', 'INBOX_COMMIT_UNRESOLVED');
      selectedInbox = saved.receipt.identity; trace.inputIdentity = selectedInbox;
    }
    bodyPublisher.ingest({ sourceId: bodySnapshot.source.sourceId, bootId: bodySnapshot.source.bootId, sequence: 1,
      observedAtMs: processClock(), readings: item.kind === 'scenario'
        ? [{ channelId: channel.id, kind: 'value', value: item.state.fatigue }]
        : [{ channelId: channel.id, kind: 'unknown', reason: 'missing' }] });
    trace.requestId = 'cycle-' + caseId;
    const result = await instance.considerCognitive({ requestId: trace.requestId, selection: instance.select(EMPTY_SLOTS) }, selectedInbox);
    trace.native = nativeMetadata(result); trace.observation = result.observation ?? null;
    trace.outcome = result.kind === 'SELECTED' ? 'RETURNED' : result.kind === 'UNKNOWN' ? 'UNKNOWN'
      : result.kind === 'REFUSED' ? 'REFUSED' : 'UNAVAILABLE';
    trace.reason = result.kind === 'SELECTED' ? null : 'NATIVE_' + result.kind;
    const offer = result.observation?.diagnostic?.publicOffer;
    const offeredDelivery = offer?.delivery ?? (result.kind === 'SELECTED' ? result.delivery : null);
    const knownNotSent = offeredDelivery?.kind === 'NOT_SENT' || offeredDelivery?.kind === 'CONFLICT';
    const operationId = offer?.operationId ?? (result.kind === 'SELECTED' && result.delivery !== null
      && 'operationId' in result.delivery ? result.delivery.operationId : null);
    if (operationId !== null && !knownNotSent) {
      const received = await client.observe(operationId, offer?.text ?? null);
      trace.publicReceipt = { ...received, clientAck: null, reconcileKind: null };
      trace.publicReceipt.clientAck = await client.ack(session, operationId);
      trace.publicReceipt.reconcileKind = instance.reconcileReceipt(trace.requestId).kind;
    }
    if (knownNotSent) trace.reason = 'PUBLIC_' + offeredDelivery!.kind;
    trace.retainedPendingIds = [...retained]; stop = result.kind === 'UNKNOWN' || knownNotSent;
  } catch (error) {
    if (!(error instanceof Error && error.message === 'COGNITIVE_EVAL_BOOTSTRAP_NOT_ENTERED')) {
      trace.reason = errorCode(error);
      // Preserve a known native selection; a failed client ACK is not a replacement Host outcome.
      if (trace.native === null) trace.outcome = bootstrapAttempted ? 'UNKNOWN' : 'UNAVAILABLE';
      stop = true;
    }
  } finally {
    client?.close();
    if (instance !== null) {
      try {
        const report = await instance.close(), deadline = performance.now() + 30000;
        while (instance.snapshot().live.actualPending && performance.now() < deadline) await new Promise(r => setTimeout(r, 100));
        const actualPending = instance.snapshot().live.actualPending;
        trace.close = { physicalPendingAtClose: report.physicalPendingAtClose, actualPending };
        if (trace.participation) trace.participation.totalCallsConsumed = instance.snapshot().live.callsConsumed;
        if (actualPending) { stop = true; trace.reason ??= 'PHYSICAL_PENDING'; }
      } catch { stop = true; trace.reason ??= 'CLOSE_UNRESOLVED'; }
    }
    body?.close(); trace.elapsedMonotonicMs = Math.max(0, performance.now() - start);
    if (trace.close?.actualPending === false) { keys.storageDEK.fill(0); keys.ingressKey.fill(0); }
  }
  return { trace, stop };
}

function boundedRead(path: string): Buffer { requireValue(statSync(path).isFile() && statSync(path).size <= EVAL_LIMITS.fileBytes, 'FILE_SIZE'); return readFileSync(path); }
function makeOutput(path: string, ownerRunId: string): string {
  const out = resolve(path), parent = realpathSync(dirname(out)), source = realpathSync(ROOT), rel = relative(source, parent);
  requireValue(!existsSync(out) && isAbsolute(path) && parent === dirname(out)
    && rel !== '' && (rel.startsWith('..' + sep) || rel === '..' || isAbsolute(rel))
    && !out.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'OUTPUT_DIRECTORY');
  requireValue(process.platform !== 'win32' || /^[dD]:\\/u.test(out), 'OUTPUT_DRIVE');
  requireValue(out.endsWith(sep + ownerRunId), 'OUTPUT_RUN_ID');
  mkdirSync(out, { mode: 0o700 }); mkdirSync(join(out, 'tmp'), { mode: 0o700 }); return out;
}
function sourceCheck(expected: string): void {
  const read = (args: string[]) => {
    const result = spawnSync('git', args, { cwd: ROOT, encoding: 'utf8', windowsHide: true, timeout: 10000, maxBuffer: 65536 });
    requireValue(!result.error && result.status === 0, 'SOURCE_CHECK'); return result.stdout.trim();
  };
  requireValue(read(['rev-parse', 'HEAD']) === expected && read(['status', '--porcelain', '--untracked-files=normal']) === '', 'SOURCE_NOT_FROZEN');
}
export async function runEvaluation(inputsPath: string, configPath: string, outputPath: string): Promise<Record<string, unknown>> {
  const inputBytes = boundedRead(inputsPath), configBytes = boundedRead(configPath);
  const config = parseEvalConfig(JSON.parse(configBytes.toString('utf8')));
  requireValue(hash(inputBytes) === config.inputsSha256, 'INPUT_HASH');
  const pilot = config.collectionProfile === 'INVITATION_PILOT_3_V1';
  const cases = parseCollectionInputs(new TextDecoder('utf-8', { fatal: true }).decode(inputBytes), config.collectionProfile);
  const out = makeOutput(outputPath, config.ownerRunId), traces: EvalTrace[] = [];
  const write = (name: string, value: unknown) => writeFileSync(join(out, name), JSON.stringify(value, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  write('INDEX.json', { format: 'COGNITIVE_EVAL_COLLECTION_V1', ownerRunId: config.ownerRunId, sourceCommit: config.sourceCommit,
    inputSha256: hash(inputBytes), configSha256: hash(configBytes), counts: pilot ? INVITATION_PILOT_COUNTS : EVAL_COUNTS,
    rawCallUpperBound: pilot ? 6 : EVAL_LIMITS.calls,
    ...(pilot ? { collectionProfile: config.collectionProfile, rawCallBudgetScope: 'BOOTSTRAP_AND_TARGET_COMBINED',
      participationContext: { kind: 'HOST_SELECTED_QUOTATION', scope: 'BOOTSTRAP_ONLY', sha256: hash(EVAL_INVITATION_TEXT) },
      acceptanceScope: 'INVITATION_NATIVE_MECHANISM_ONLY' } : {}),
    disclosure: config.disclosure, evaluationDisclosure: config.evaluationDisclosure,
    platform: process.platform, node: process.version, tokenizer: { model: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision,
      ...TEACHER_TOKENIZER_ASSETS, workerSha256: hash(COUNTER_PYTHON) },
    roster: cases.map(item => ({ key: caseKey(item), inputSha256: hash(JSON.stringify(item)) })),
    recallScope: 'native-4', authorizedRecallCandidateCount: 0, rawEffortApplication: 'NOT_APPLIED_TO_RAW',
    semanticLimits: ['SUPPLIED_CONTEXT_NOT_NATIVE_LIVED_HISTORY', 'POINTWISE_NOT_CONTINUOUS_TIMELINE',
      'ACT_REMINDER_AND_NEW_COMMITMENT_NOT_IMPLEMENTED', 'REST_WAKE_AND_FATIGUE_RECOVERY_NOT_EVALUATED',
       pilot ? 'NO_TARGET_MEMORY_CORPUS_INVITATION_BOOTSTRAP_ONLY' : 'NO_PRELOADED_MEMORY_CORPUS', 'NATIVE_SELF_CAPABILITY_AND_EXPERIENCE_RECORDS_UNAVAILABLE',
      'CHOICE_SCORE_NOT_EXECUTION_ACCEPTANCE', 'BACKEND_DECLARATION_NOT_VERIFIED'] });
  for (const name of ['TEMP', 'TMP', 'TMPDIR']) process.env[name] = join(out, 'tmp');
  let memory: ReturnType<typeof createLinuxMemoryAdmission> | null = null, stopReason: string | null = null;
  let dependencies: RunDependencies | null = null;
  try {
    sourceCheck(config.sourceCommit);
    const [major, minor] = process.versions.node.split('.').map(Number);
    requireValue(major === 24 && minor! >= 16 && process.platform === 'linux', 'NATIVE_RUNTIME_UNAVAILABLE');
    memory = createLinuxMemoryAdmission(config.memory);
    requireValue(memory.check(() => true) === true, 'MEMORY_ADMISSION');
    const counter = createExactCounter(config.tokenizer, config.operator.http.requestRecipe!.thinking);
    counter([{ role: 'system', content: 'Count the configured chat template.' }, { role: 'user', content: 'Synthetic startup text.' }]);
    const recall = createLocalCognitiveRecall(config.recall.local, config.recall.policy, 4);
    const key = readFileSync(config.tls.keyPath, 'utf8'), certificate = readFileSync(config.tls.certificatePath, 'utf8');
    const apiKey = process.env.COGNITIVE_EVAL_API_KEY;
    dependencies = { operator: createTextInstanceOperatorWithDiagnostics(config.operator, apiKey === undefined ? {} : { apiKey }),
      memory, tlsKey: key, tlsCertificate: certificate, recall, createCounter: createExactCounter };
  } catch (error) { stopReason = errorCode(error); }
  try {
    for (const [index, item] of cases.entries()) {
      if (stopReason !== null || dependencies === null) {
        const trace = blankTrace(item, stopReason ?? 'DEPENDENCY_UNAVAILABLE', config.collectionProfile); traces.push(trace);
        appendFileSync(join(out, 'trace.jsonl'), JSON.stringify({ event: 'CASE_RETURN', ...trace, actualCost: actualCosts(trace) }) + '\n', { mode: 0o600 }); continue;
      }
      // A crash after this marker is unresolved work, never an invitation to rerun it.
      appendFileSync(join(out, 'trace.jsonl'), JSON.stringify({ event: 'CASE_BEGIN', key: caseKey(item), index }) + '\n', { mode: 0o600 });
      const returned = await runNativeCase(item, index, config, out, dependencies); traces.push(returned.trace);
      appendFileSync(join(out, 'trace.jsonl'), JSON.stringify({ event: 'CASE_RETURN', ...returned.trace, actualCost: actualCosts(returned.trace) }) + '\n', { mode: 0o600 });
      if (returned.stop || memory!.snapshot().state !== 'ACTIVE') stopReason = returned.trace.reason ?? 'NATIVE_STOP';
    }
  } finally { memory?.close(); }
  const derived = deriveEvalOutputs(traces);
  for (const [name, rows] of [['runtime.jsonl', derived.runtime], ['actual.choices.jsonl', derived.choices],
    ['actual.replies.jsonl', derived.replies], ['actual.timeline-scores.jsonl', derived.timelineScores]] as const)
    writeFileSync(join(out, name), rows.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx', mode: 0o600 });
  const report = { status: traces.every(t => t.outcome === 'RETURNED') ? 'COLLECTED_NOT_SCORED' : 'INCOMPLETE_NOT_ACCEPTED',
    stopReason, ...derived.coverage, actualModelAcceptance: pilot ? 'NOT_EVALUATED_PILOT_MECHANISM_ONLY' : 'OWNER_SCORING_REQUIRED', sealed: 'NOT_RUN',
    ...(pilot ? { pilot: deriveInvitationPilot(traces) } : {}) };
  write('report.json', report); return report;
}

export const EVAL_CONFIGURATION_GUIDE = {
  requiredKeys: ['version', 'ownerRunId', 'inputsSha256', 'sourceCommit', 'disclosure', 'evaluationDisclosure', 'operator', 'tls', 'memory',
    'timeoutMs', 'inboxTtlMs', 'maxInputTokens', 'tokenizer', 'decision', 'recall'],
  optionalKeys: ['collectionProfile'],
  fields: {
    version: 1, ownerRunId: 'A fresh owner-approved identifier; out-dir basename must equal it',
    collectionProfile: 'Omit for original FIXED_374_V1. INVITATION_PILOT_3_V1 requires exactly one fresh synthetic CTX, scenario and timeline point; three independent instances, one invitation and at most one target each, six total Raw calls. REST ends that case; UNKNOWN preserves the original stop. Mechanism only, no formal score or AUC acceptance.',
    inputsSha256: 'SHA256 of the exact combined whitelist JSONL', sourceCommit: '40-hex clean final integrated checkout HEAD',
    disclosure: 'Explicit NONE or BOUND_ROUTE. Native available Body requires BOUND_ROUTE for public output.',
    evaluationDisclosure: 'Required explicit SUPPRESS_PUBLIC or USE_EXISTING_BOUND_ROUTE. The latter is only for owner-approved synthetic evaluation and requires disclosure BOUND_ROUTE; all supplied privateContext text is retained, native THINK/PWS privacy is unchanged. The shared runtime defaults to SUPPRESS_PUBLIC; this CLI requires an explicit choice.',
    operator: { model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: STUDENT_TARGET.revision,
      adapter: '{kind:none|unknown} or {kind:declared,sha256}; match actual service' },
      backend: { kind: 'vllm', version: 'actual frozen version', precision: { weightStorage: 'nvfp4',
        compute: 'actual declaration', kvCache: 'actual declaration', ssmState: 'actual declaration' } },
      http: { endpoint: 'owner-owned /v1/chat/completions HTTPS or literal loopback HTTP', model: 'actual model alias',
        protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1',
        requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off|medium|high', temperature: 'frozen number', topP: 'frozen number' },
        maxTokens: 'explicit 1..4096, unchanged by effort', maxRequestBytes: 'optional original limit',
        maxResponseBytes: 'optional original limit', maxFinalBytes: 'optional original limit' } },
    tls: { keyPath: 'absolute owner-private PEM path', certificatePath: 'absolute PEM path used as local client CA', serverName: 'certificate SAN, normally localhost' },
    memory: { minimumAvailableBytes: 'nonnegative integer', maxSampleAgeMs: 'positive integer' },
    timeoutMs: 'integer 1..300000', inboxTtlMs: 'integer 1..86400000', maxInputTokens: 'frozen integer <=1048576',
    tokenizer: { pythonPath: 'absolute existing Python executable', assetRoot: 'absolute pinned tokenizer directory',
      runtime: { python: 'exact version', tokenizers: 'exact version', jinja2: 'exact version', markupsafe: 'exact version' } },
    decision: { parameters: '{weights:{THINK,RECALL,SPEAK,ASK,ACT,REST,SILENT: each five numbers},temperatureBase,temperatureSlope}',
      seed: 'frozen uint32; actual per-call derived seed is captured by R' },
    recall: { local: { pythonPath: 'absolute executable', workerPath: 'absolute frozen scripts/memory-embedding-worker.py',
      modelDir: 'absolute pinned E5 directory', manifestPath: 'absolute manifest', manifestSha256: '64-hex',
      device: 'cpu or cuda:N', evidenceRoot: 'existing owner-private directory outside source/OneDrive' },
      policy: 'exact frozen MemoryHybridPolicy v1 object (version,featureSchema,coefficients,centers,scales,calibration)' },
  },
  tokenizerAssets: { model: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision, ...TEACHER_TOKENIZER_ASSETS },
  apiKey: 'Optional COGNITIVE_EVAL_API_KEY environment variable; never put it in JSON, stdout or Git',
  invocation: 'node scripts/cognitive-eval.ts --inputs /private/combined-inputs.jsonl --config /private/run-config.json --out-dir /private/evidence/FRESH_OWNER_RUN_ID',
  inputHandling: 'The final CTX user turn and DEC input use native TLS/inbox. DEC input.channel is SUPPLIED setting.channel, not the actual synthetic TLS channel. Earlier turns/recent and all privateContext text are SUPPLIED data. Canary metadata is removed, text is unchanged.',
  selfBinding: 'Original same-instance vault/run via native selfFactory; choices are empty and missing capability/experience records remain unknown. Supplied evaluation history is not imported into Store.',
  ownerScoringVerification: { externalPythonCommands: 'UNVERIFIED_OWNER_CONFIRMATION_REQUIRED',
    repositoryDecisionFitter: 'CLI_ARGUMENTS_SOURCE_CHECKED_ONLY_NOT_RUN' },
  ownerScoring: ['python ctx_tools.py score ORIGINAL_CTX_DIR actual.replies.jsonl',
    'python dec_tools.py score ORIGINAL_DEC_DIR actual.choices.jsonl actual.timeline-scores.jsonl',
    'D cognitive-decision-fit.ts --profile formal124 --scenario-gold ORIGINAL_DEC --timeline-gold ORIGINAL_TIMELINES --runtime runtime.jsonl --family-map OWNER_SPLIT --out-dir NEW_FIT_DIR'],
  limitations: 'Linux native admission only. No model-quality score is computed here. Missing timeline points forbid a formal AUC pass. All cases and original failures remain. No automatic resume/retry.',
};
async function main(args: string[]): Promise<void> {
  if (args.length === 1 && args[0] === '--schema') {
    process.stdout.write(JSON.stringify({ inputJsonlRow: EVAL_INPUT_SCHEMA, counts: EVAL_COUNTS, configuration: EVAL_CONFIGURATION_GUIDE }, null, 2) + '\n'); return;
  }
  requireValue(args.length === 6, 'CLI_ARGUMENTS');
  const flags = new Map<string, string>();
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i]!, value = args[i + 1]!;
    requireValue(['--inputs', '--config', '--out-dir'].includes(key) && !flags.has(key) && !value.startsWith('--'), 'CLI_ARGUMENTS'); flags.set(key, value);
  }
  const report = await runEvaluation(flags.get('--inputs')!, flags.get('--config')!, flags.get('--out-dir')!);
  process.stdout.write(JSON.stringify(report) + '\n');
  if (report.status !== 'COLLECTED_NOT_SCORED') process.exitCode = 2;
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === resolve(import.meta.filename)) {
  main(process.argv.slice(2)).catch(error => { process.stderr.write(JSON.stringify({ status: 'NOT_RUN_OR_UNRESOLVED', reason: errorCode(error) }) + '\n'); process.exitCode = 2; });
}
