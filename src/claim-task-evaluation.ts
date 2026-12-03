import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { assessClaims, calibratedClaimProbabilities } from './cognitive-claim-assessment.ts';
import type { ClaimAssessment, NliLogits } from './cognitive-claim-assessment.ts';
import type { ClaimClassLabel } from './claim-classification-metrics.ts';

/** Fixed before the first real prediction. This auxiliary NLI model is not the Student. */
export const CLAIM_TASK_POLICY = Object.freeze({
  version: 'CLAIM_TASK_TIMELINE/1', modelId: 'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli',
  revision: '8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c',
  assetsSha256: '7f4e6f0fc0d034077ad09c4fc3a1d6b3eed3be2380037d20f49b2ae72798ad46',
  temperature: 1, dtype: 'float32', maxLength: 512, maxItems: 217,
  semantics: 'JOINT_DATED_CONTEXT_NLI_NOT_WORLD_TRUTH',
} as const);
export const CLAIM_TASK_TEMPORAL_RELATION_POLICY = Object.freeze({
  ...CLAIM_TASK_POLICY, version: 'CLAIM_TASK_TEMPORAL_RELATION/1',
} as const);
export type ClaimTaskPolicy = typeof CLAIM_TASK_POLICY | typeof CLAIM_TASK_TEMPORAL_RELATION_POLICY;
export function claimTaskPolicyForVersion(version: unknown = CLAIM_TASK_POLICY.version): ClaimTaskPolicy {
  if (version === CLAIM_TASK_POLICY.version) return CLAIM_TASK_POLICY;
  if (version === CLAIM_TASK_TEMPORAL_RELATION_POLICY.version) return CLAIM_TASK_TEMPORAL_RELATION_POLICY;
  return invalid('UNSUPPORTED_POLICY');
}
export const CLAIM_TASK_TEMPLATES = Object.freeze({
  zh: Object.freeze({ head: '基准日期：', afterDate: '。\n按记录日期列出的证据：\n', recorded: '记录日期：' }),
  en: Object.freeze({ head: 'As of ', afterDate: '.\nEvidence in recorded-date order:\n', recorded: 'Recorded: ' }),
  ja: Object.freeze({ head: '基準日：', afterDate: '。\n記録日順の証拠：\n', recorded: '記録日：' }),
});
export type ClaimTaskEvidence = Readonly<{ memoryId: string; recorded: string; statement: string }>;
export type ClaimTaskInput = Readonly<{ itemId: string; lang: 'zh' | 'en' | 'ja'; claim: string;
  asOf: string; evidence: readonly ClaimTaskEvidence[] }>;
export type ClaimNliRequest = Readonly<{ id: string; premise: string; hypothesis: string }>;
export type ClaimTaskBinding = Readonly<{ itemId: string; requestId: string; inputSha256: string;
  claimSha256: string; contextSha256: string; pairSha256: string;
  members: readonly Readonly<{ memoryId: string; recorded: string; statementSha256: string;
    startInclusive: number; endExclusive: number }>[] }>;
export type PreparedClaimNliTasks = Readonly<{ policy: ClaimTaskPolicy;
  items: readonly ClaimTaskInput[]; requests: readonly ClaimNliRequest[]; bindings: readonly ClaimTaskBinding[] }>;
export type ClaimTaskUnavailableReason = 'MISSING_SCORE' | 'WORKER_FAILED' | 'TRUNCATED_NOT_SCORED'
  | 'INVALID_LOGITS' | 'TIED_MAXIMUM';
export type ClaimTaskItemResult = Readonly<{ itemId: string; binding: ClaimTaskBinding;
  kernelAdvice: ClaimAssessment | null }> & (
  Readonly<{ status: 'SCORED'; label: ClaimClassLabel; reason: null }>
  | Readonly<{ status: 'UNAVAILABLE'; label: null; reason: ClaimTaskUnavailableReason }>);
export type ClaimTaskConsumption = Readonly<{ status: 'COMPLETE' | 'PARTIAL' | 'WORKER_FAILED';
  policy: ClaimTaskPolicy; modelKey: string | null; items: readonly ClaimTaskItemResult[];
  prediction: readonly Readonly<{ itemId: string; label: ClaimClassLabel }>[] }>;

function invalid(code: string): never { throw new Error('CLAIM_TASK_' + code); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid('INVALID_INPUT');
  const descriptors = Object.getOwnPropertyDescriptors(value), names = Reflect.ownKeys(descriptors);
  if (names.some(name => typeof name !== 'string' || (!required.includes(name) && !optional.includes(name)))) invalid('INVALID_FIELDS');
  const result: Record<string, unknown> = Object.create(null);
  for (const name of names) {
    const descriptor = descriptors[name as string]!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid('INVALID_INPUT');
    result[name as string] = descriptor.value;
  }
  if (!required.every(key => Object.hasOwn(result, key))) invalid('MISSING_FIELDS');
  return result;
}
function array(value: unknown, maximum: number): unknown[] {
  if (!Array.isArray(value) || isProxy(value)) invalid('INVALID_INPUT');
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value);
  const length: unknown = descriptors.length?.value;
  if (typeof length !== 'number' || length > maximum || length < 0
    || Reflect.ownKeys(descriptors).length !== length + 1) invalid('LIMIT');
  return Array.from({ length }, (_, index) => {
    const descriptor = descriptors[String(index)];
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid('INVALID_INPUT');
    return descriptor.value;
  });
}
function text(value: unknown, maximum: number): string {
  if (typeof value !== 'string' || !value.trim() || value.length > maximum || value.includes('\0')
    || Buffer.from(value, 'utf8').toString('utf8') !== value) invalid('INVALID_TEXT');
  return value;
}
function date(value: unknown): string {
  const result = text(value, 10);
  if (!/^\d{4}-\d{2}-\d{2}$/.test(result)) invalid('INVALID_DATE');
  const parsed = Date.parse(result + 'T00:00:00.000Z');
  if (!Number.isFinite(parsed) || new Date(parsed).toISOString().slice(0, 10) !== result) invalid('INVALID_DATE');
  return result;
}
function integer(value: unknown, maximum = Number.MAX_SAFE_INTEGER): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || Object.is(value, -0) || value > maximum) invalid('INVALID_COUNT');
  return value;
}
export function claimTaskSha256(value: string): string { return createHash('sha256').update(value, 'utf8').digest('hex'); }
function order(a: string, b: string): number {
  const left = Array.from(a, char => char.codePointAt(0)!), right = Array.from(b, char => char.codePointAt(0)!);
  for (let index = 0; index < Math.min(left.length, right.length); index++) {
    if (left[index] !== right[index]) return left[index]! < right[index]! ? -1 : 1;
  }
  return left.length - right.length;
}

export type ClaimTaskTargetMonth = Readonly<{ month: string; mode: 'IN' | 'BY' | 'ASOF'; granularity: 'MONTH' }>
  | Readonly<{ month: null; mode: 'UNSPECIFIED'; granularity: 'UNSPECIFIED' }>;
const UNSPECIFIED_TARGET: ClaimTaskTargetMonth = Object.freeze({ month: null, mode: 'UNSPECIFIED', granularity: 'UNSPECIFIED' });
const MONTH_NAMES = Object.freeze(['january', 'february', 'march', 'april', 'may', 'june',
  'july', 'august', 'september', 'october', 'november', 'december']);
const ENGLISH_TIME_FRONT = new RegExp('^(In|By|As[ \\t]+of)[ \\t]+(' + MONTH_NAMES.join('|') + ')[ \\t]+([0-9]{4}),[ \\t]*', 'i');
const ENGLISH_DATE_START = new RegExp('^(?:(?:In|By|As[ \\t]+of)[ \\t]+)?(?:' + MONTH_NAMES.join('|') + ')\\b', 'i');

/** Frozen literal-prefix grammar, independent of item IDs, labels and task families.
 * Offset 0 only; no trimming/quote removal/Unicode normalization. Year 0001..9999, month 1..12.
 * English: In/By/As of FULL_MONTH YYYY, (case-insensitive, ASCII spaces/tabs).
 * Chinese/Japanese: [到|截至]YYYY年M月[の時点で|時点で|までに][,，、].
 * Bare => IN, 到/までに => BY, 截至/時点で => ASOF; prefix+suffix modes are ambiguous.
 * Require nonblank body. Unsupported dates, day/range syntax, and an immediate second or
 * coordinated date clause yield UNSPECIFIED. Body quotations are never searched for a target.
 * This is a bounded syntax parser, not arbitrary natural-language temporal interpretation. */
export function parseClaimTaskTargetMonth(claim: unknown): ClaimTaskTargetMonth {
  if (typeof claim !== 'string' || claim.length > 4096) return UNSPECIFIED_TARGET;
  const english = ENGLISH_TIME_FRONT.exec(claim);
  const east = english ? null : /^(到|截至)?([0-9]{4})年([0-9]{1,2})月(の時点で|時点で|までに)?[,，、][ \t]*/.exec(claim);
  if (!english && !east) return UNSPECIFIED_TARGET;
  let year: string, month: number, mode: 'IN' | 'BY' | 'ASOF', prefixLength: number;
  if (english) {
    year = english[3]!; month = MONTH_NAMES.indexOf(english[2]!.toLowerCase()) + 1;
    const operator = english[1]!.toLowerCase();
    mode = operator === 'in' ? 'IN' : operator === 'by' ? 'BY' : 'ASOF';
    prefixLength = english[0].length;
  } else {
    if (east![1] && east![4]) return UNSPECIFIED_TARGET;
    year = east![2]!; month = Number(east![3]); prefixLength = east![0].length;
    mode = east![1] === '到' || east![4] === 'までに' ? 'BY' : east![1] || east![4] ? 'ASOF' : 'IN';
  }
  if (year === '0000' || month < 1 || month > 12) return UNSPECIFIED_TARGET;
  const body = claim.slice(prefixLength).trimStart();
  if (!body) return UNSPECIFIED_TARGET;
  const next = body.replace(/^(?:(?:and|or|to|through|until|not)\b|或者|或|和|及|至|到|または|あるいは|及び|と)[ \t]*/i, '');
  if (/^(?:到|截至)?[0-9]{4}年[0-9]{1,2}月/.test(next) || /^[0-9]{1,2}月/.test(next)
    || /^[0-9]{4}[-/][0-9]{1,2}\b/.test(next) || ENGLISH_DATE_START.test(next)) return UNSPECIFIED_TARGET;
  return Object.freeze({ month: year + '-' + String(month).padStart(2, '0'), mode, granularity: 'MONTH' });
}

const TEMPORAL_TEMPLATES = Object.freeze({
  zh: Object.freeze({ cutoff: '资料截止日期：', target: '主张月份：', mode: '时间语义：', granularity: '时间粒度：',
    note: '记录日期仅表示记录时间，不表示事实有效期。', relation: '与主张月份的关系：',
    IN: 'IN（月内）', BY: 'BY（到该月为止）', ASOF: 'ASOF（该月时点）', UNSPECIFIED: 'UNSPECIFIED（未明确）',
    BEFORE: 'BEFORE（早于该月）', WITHIN: 'WITHIN（该月内）', AFTER: 'AFTER（晚于该月）' }),
  en: Object.freeze({ cutoff: 'Knowledge cutoff: ', target: 'Claim month: ', mode: 'Time meaning: ', granularity: 'Time granularity: ',
    note: 'Recorded dates are recording times, not fact-validity intervals.', relation: 'Recording time relative to claim month: ',
    IN: 'IN (during the month)', BY: 'BY (by that month)', ASOF: 'ASOF (as of that month)', UNSPECIFIED: 'UNSPECIFIED',
    BEFORE: 'BEFORE (earlier than the month)', WITHIN: 'WITHIN (in the month)', AFTER: 'AFTER (later than the month)' }),
  ja: Object.freeze({ cutoff: '資料の締切日：', target: '主張の対象月：', mode: '時間の意味：', granularity: '時間の粒度：',
    note: '記録日は記録時刻であり、事実の有効期間ではない。', relation: '対象月に対する記録時刻：',
    IN: 'IN（月内）', BY: 'BY（その月までに）', ASOF: 'ASOF（その月の時点）', UNSPECIFIED: 'UNSPECIFIED（未指定）',
    BEFORE: 'BEFORE（対象月より前）', WITHIN: 'WITHIN（対象月内）', AFTER: 'AFTER（対象月より後）' }),
});

/** Own JSON data only, used to reject forged prepared bindings without invoking getters/toJSON. */
function canonical(value: unknown, budget = { nodes: 300_000 }, depth = 0): unknown {
  if (--budget.nodes < 0 || depth > 12) invalid('LIMIT');
  if (value === null || typeof value === 'boolean' || typeof value === 'string') return value;
  if (typeof value === 'number') { if (!Number.isFinite(value)) invalid('INVALID_INPUT'); return value; }
  if (Array.isArray(value)) return array(value, 4096).map(child => canonical(child, budget, depth + 1));
  if (typeof value !== 'object' || value === null || isProxy(value)) invalid('INVALID_INPUT');
  const names = Reflect.ownKeys(Object.getOwnPropertyDescriptors(value));
  if (names.length > 32 || names.some(name => typeof name !== 'string')) invalid('INVALID_INPUT');
  const copied = record(value, names as string[]);
  return Object.fromEntries((names as string[]).sort(order).map(name => [name, canonical(copied[name], budget, depth + 1)]));
}

/** Only the visible task input is accepted. Gold, frame type and world/fact histories are not inputs. */
export function prepareClaimNliTasks(input: unknown, policyVersion: unknown = CLAIM_TASK_POLICY.version): PreparedClaimNliTasks {
  const policy = claimTaskPolicyForVersion(policyVersion);
  const rows = array(input, CLAIM_TASK_POLICY.maxItems);
  if (rows.length === 0) invalid('EMPTY_INPUT');
  const seen = new Set<string>(), sources = new Map<string, string>();
  const items = rows.map(raw => {
    const row = record(raw, ['itemId', 'lang', 'claim', 'asOf', 'evidence']);
    const itemId = text(row.itemId, 256), claim = text(row.claim, 4096), asOf = date(row.asOf);
    if (seen.has(itemId)) invalid('DUPLICATE_ITEM_ID'); seen.add(itemId);
    if (row.lang !== 'zh' && row.lang !== 'en' && row.lang !== 'ja') invalid('INVALID_LANGUAGE');
    const memoryIds = new Set<string>();
    const evidence = array(row.evidence, 128).map(rawEvidence => {
      const e = record(rawEvidence, ['memoryId', 'recorded', 'statement']);
      const memoryId = text(e.memoryId, 256), recorded = date(e.recorded), statement = text(e.statement, 32768);
      if (recorded > asOf) invalid('EVIDENCE_AFTER_ASOF');
      if (memoryIds.has(memoryId)) invalid('DUPLICATE_MEMORY_ID'); memoryIds.add(memoryId);
      const body = JSON.stringify([recorded, statement]);
      if (sources.has(memoryId) && sources.get(memoryId) !== body) invalid('MEMORY_BODY_MISMATCH');
      sources.set(memoryId, body);
      return Object.freeze({ memoryId, recorded, statement });
    });
    if (evidence.length === 0) invalid('NO_EVIDENCE');
    return Object.freeze({ itemId, lang: row.lang, claim, asOf, evidence: Object.freeze(evidence) });
  });
  const requests: ClaimNliRequest[] = [], bindings: ClaimTaskBinding[] = [];
  for (const item of items) {
    const template = CLAIM_TASK_TEMPLATES[item.lang];
    const temporal = policy.version === CLAIM_TASK_TEMPORAL_RELATION_POLICY.version ? TEMPORAL_TEMPLATES[item.lang] : null;
    const target = temporal ? parseClaimTaskTargetMonth(item.claim) : UNSPECIFIED_TARGET;
    let premise = template.head + item.asOf + template.afterDate;
    if (temporal) premise = temporal.cutoff + item.asOf + '\n' + temporal.target + (target.month ?? 'UNSPECIFIED')
      + '\n' + temporal.mode + temporal[target.mode] + '\n' + temporal.granularity + target.granularity
      + '\n' + temporal.note + template.afterDate.slice(1);
    const members: ClaimTaskBinding['members'][number][] = [];
    const sorted = [...item.evidence].sort((a, b) => order(a.recorded, b.recorded) || order(a.memoryId, b.memoryId));
    for (const [index, e] of sorted.entries()) {
      premise += (index === 0 ? '' : '\n\n') + template.recorded + e.recorded + '\n';
      if (temporal) {
        const month = e.recorded.slice(0, 7);
        const relation = target.month === null ? 'UNSPECIFIED' : month < target.month ? 'BEFORE' : month > target.month ? 'AFTER' : 'WITHIN';
        premise += temporal.relation + temporal[relation] + '\n';
      }
      const startInclusive = Buffer.byteLength(premise, 'utf8');
      premise += e.statement;
      members.push(Object.freeze({ memoryId: e.memoryId, recorded: e.recorded, statementSha256: claimTaskSha256(e.statement),
        startInclusive, endExclusive: Buffer.byteLength(premise, 'utf8') }));
    }
    text(premise, 32768);
    const inputSha256 = claimTaskSha256(JSON.stringify(item)), contextSha256 = claimTaskSha256(premise);
    const requestId = 'joint-' + claimTaskSha256(JSON.stringify([item.itemId, inputSha256, contextSha256]));
    requests.push(Object.freeze({ id: requestId, premise, hypothesis: item.claim }));
    bindings.push(Object.freeze({ itemId: item.itemId, requestId, inputSha256, claimSha256: claimTaskSha256(item.claim),
      contextSha256, pairSha256: claimTaskSha256(JSON.stringify([premise, item.claim])), members: Object.freeze(members) }));
  }
  return Object.freeze({ policy, items: Object.freeze(items), requests: Object.freeze(requests), bindings: Object.freeze(bindings) });
}

export function validatePreparedClaimNliTasks(value: unknown): PreparedClaimNliTasks {
  const copied = canonical(value), row = record(copied, ['policy', 'items', 'requests', 'bindings']);
  const boundPolicy = record(row.policy, Object.keys(CLAIM_TASK_POLICY));
  const rebuilt = prepareClaimNliTasks(row.items, boundPolicy.version);
  if (JSON.stringify(canonical(rebuilt)) !== JSON.stringify(copied)) invalid('PREPARED_BINDING_MISMATCH');
  return rebuilt;
}

function workerReport(value: unknown, count: number, expectedAdapterSha256?: string) {
  const row = record(value, ['status', 'inputPairs', 'tokenizedPairs', 'writtenPairs', 'scoredPairs', 'truncatedPairs',
    'removedTokens', 'forwardBatchesAttempted', 'forwardBatchesCompleted', 'device', 'dtype', 'maxLength',
    'batchSize', 'labelOrder', 'stage', 'unwrittenPairs'], ['modelId', 'revision', 'assetsSha256', 'modelKey', 'runtime', 'errorType', 'error', 'adapterSha256']);
  if (expectedAdapterSha256 === undefined ? Object.hasOwn(row, 'adapterSha256') : row.adapterSha256 !== expectedAdapterSha256)
    invalid('ADAPTER_IDENTITY_MISMATCH');
  if (row.status !== 'COMPLETE' && row.status !== 'FAILED') invalid('WORKER_NOT_TERMINAL');
  if ((row.device !== 'cpu' && row.device !== 'cuda') || row.dtype !== CLAIM_TASK_POLICY.dtype
    || row.maxLength !== CLAIM_TASK_POLICY.maxLength || integer(row.batchSize, 16) < 1
    || JSON.stringify(array(row.labelOrder, 3)) !== JSON.stringify(['entailment', 'neutral', 'contradiction'])) invalid('WORKER_POLICY_MISMATCH');
  for (const key of ['inputPairs', 'tokenizedPairs', 'writtenPairs', 'scoredPairs', 'truncatedPairs', 'unwrittenPairs',
    'forwardBatchesAttempted', 'forwardBatchesCompleted']) integer(row[key], count);
  integer(row.removedTokens);
  if ((row.writtenPairs as number) + (row.unwrittenPairs as number) !== row.inputPairs
    || (row.scoredPairs as number) > (row.writtenPairs as number)) invalid('WORKER_COUNTS_MISMATCH');
  let modelKey: string | null = null;
  if (row.status === 'COMPLETE' || row.modelKey !== undefined) {
    if (row.modelId !== CLAIM_TASK_POLICY.modelId || row.revision !== CLAIM_TASK_POLICY.revision
      || row.assetsSha256 !== CLAIM_TASK_POLICY.assetsSha256) invalid('MODEL_MISMATCH');
    const runtime = record(row.runtime, ['torch', 'transformers', 'tokenizerClass', 'modelClass']);
    for (const key of ['torch', 'transformers', 'tokenizerClass', 'modelClass']) text(runtime[key], 128);
    if (!/^[A-Za-z][A-Za-z0-9_]{0,127}$/.test(runtime.tokenizerClass as string)
      || runtime.modelClass !== 'DebertaV2ForSequenceClassification') invalid('MODEL_RUNTIME_MISMATCH');
    modelKey = CLAIM_TASK_POLICY.modelId + '@' + CLAIM_TASK_POLICY.revision + ';assets=' + CLAIM_TASK_POLICY.assetsSha256
      + ';fp32;device=' + row.device + ';max=512;tokenizer=' + runtime.tokenizerClass;
    if (expectedAdapterSha256 !== undefined) modelKey += ';adapter=' + expectedAdapterSha256;
    if (row.modelKey !== modelKey) invalid('MODEL_KEY_MISMATCH');
  }
  if (row.status === 'COMPLETE' && (row.inputPairs !== count || row.tokenizedPairs !== count
    || row.writtenPairs !== count || row.unwrittenPairs !== 0 || row.stage !== 'done'
    || (row.scoredPairs as number) + (row.truncatedPairs as number) !== count
    || row.forwardBatchesAttempted !== row.forwardBatchesCompleted)) invalid('WORKER_COUNTS_MISMATCH');
  return { complete: row.status === 'COMPLETE', modelKey, written: row.writtenPairs as number,
    batchSize: row.batchSize as number, scored: row.scoredPairs as number, truncated: row.truncatedPairs as number,
    removed: row.removedTokens as number, forwards: row.forwardBatchesCompleted as number };
}

/** Consumes externally produced logits, not an attestation that a model ran. Caller owns execution provenance.
 * A derived chronological premise is not a native citation, current permission, or a proof of temporal reasoning. */
export function consumeClaimNliTasks(prepared: PreparedClaimNliTasks, workerRows: unknown, report: unknown,
  expectedAdapterSha256?: string): ClaimTaskConsumption {
  if (expectedAdapterSha256 !== undefined && (typeof expectedAdapterSha256 !== 'string'
    || !/^[a-f0-9]{64}$/.test(expectedAdapterSha256))) invalid('INVALID_ADAPTER_SHA256');
  const source = validatePreparedClaimNliTasks(prepared);
  if (expectedAdapterSha256 !== undefined && source.policy.version !== CLAIM_TASK_POLICY.version) invalid('ADAPTER_POLICY_MISMATCH');
  const runtime = workerReport(report, source.items.length, expectedAdapterSha256);
  const expected = new Map(source.requests.map((request, index) => [request.id, index]));
  const scores = new Map<string, Record<string, unknown>>();
  for (const raw of array(workerRows, source.items.length)) {
    const row = record(raw, ['id', 'modelKey', 'pairSha256', 'claimText', 'evidenceText', 'logits', 'scoreBinding', 'missing', 'status', 'tokenization']);
    const id = text(row.id, 128), index = expected.get(id);
    if (index === undefined) invalid('UNKNOWN_SCORE_ID');
    if (scores.has(id)) invalid('DUPLICATE_SCORE_ID');
    const request = source.requests[index]!, binding = source.bindings[index]!;
    const scoreBinding = record(row.scoreBinding, ['nliModelKey', 'claimText', 'evidenceText']);
    if (runtime.modelKey === null || row.modelKey !== runtime.modelKey || scoreBinding.nliModelKey !== runtime.modelKey
      || row.pairSha256 !== binding.pairSha256 || row.claimText !== request.hypothesis || row.evidenceText !== request.premise
      || scoreBinding.claimText !== request.hypothesis || scoreBinding.evidenceText !== request.premise) invalid('SCORE_BINDING_MISMATCH');
    const mask = record(row.missing, ['nli']);
    if (typeof mask.nli !== 'boolean' || mask.nli !== (row.logits === null)) invalid('SCORE_MASK_MISMATCH');
    const tokenization = record(row.tokenization, ['originalPairTokens', 'inputTokens', 'removedTokens', 'truncated']);
    const original = integer(tokenization.originalPairTokens), used = integer(tokenization.inputTokens, 512);
    const removed = integer(tokenization.removedTokens);
    if (used < 1 || original < used || original - used !== removed || tokenization.truncated !== (removed > 0)
      || (removed > 0 ? row.status !== 'TRUNCATED_NOT_SCORED' || row.logits !== null : row.status !== 'SCORED' || row.logits === null)) invalid('TOKENIZATION_MISMATCH');
    scores.set(id, { ...row, truncated: removed > 0, removedTokens: removed });
  }
  if (scores.size !== runtime.written) invalid('WORKER_COUNTS_MISMATCH');
  if (runtime.complete) {
    const rows = [...scores.values()], truncated = rows.filter(row => row.truncated).length;
    const removed = rows.reduce((sum, row) => sum + (row.removedTokens as number), 0);
    const forwardBatches = new Set(source.requests.flatMap((request, index) => scores.get(request.id)!.truncated
      ? [] : [Math.floor(index / runtime.batchSize)]));
    if (runtime.scored !== rows.length - truncated || runtime.truncated !== truncated || runtime.removed !== removed
      || runtime.forwards !== forwardBatches.size) invalid('WORKER_COUNTS_MISMATCH');
  }
  const items: ClaimTaskItemResult[] = source.items.map((item, index) => {
    const binding = source.bindings[index]!, request = source.requests[index]!, row = scores.get(request.id);
    const unavailable = (reason: ClaimTaskUnavailableReason, kernelAdvice: ClaimAssessment | null = null): ClaimTaskItemResult =>
      Object.freeze({ itemId: item.itemId, binding, status: 'UNAVAILABLE', label: null, reason, kernelAdvice });
    if (!row) return unavailable('MISSING_SCORE');
    if (!runtime.complete) return unavailable('WORKER_FAILED');
    if (row.truncated) return unavailable('TRUNCATED_NOT_SCORED');
    let rawLogits: unknown[];
    try { rawLogits = array(row.logits, 3); } catch { return unavailable('INVALID_LOGITS'); }
    if (rawLogits.length !== 3 || rawLogits.some(value => typeof value !== 'number' || !Number.isFinite(value) || Math.abs(value) > 1e6))
      return unavailable('INVALID_LOGITS');
    const logits = rawLogits as unknown as NliLogits;
    const probabilities = calibratedClaimProbabilities(logits, CLAIM_TASK_POLICY.temperature);
    const kernelAdvice = assessClaims({ claims: [{ id: item.itemId, text: item.claim, language: item.lang, evidence: [{
      sourceRef: { id: 'derived-claim-context-' + binding.contextSha256, revision: 1 }, sourceText: request.premise,
      exactText: request.premise, range: { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(request.premise, 'utf8') },
      nliLogits: logits, claimEmbedding: null, evidenceEmbedding: null, missing: { nli: false, embedding: true },
      scoreBinding: { claimText: item.claim, evidenceText: request.premise, nliModelKey: runtime.modelKey },
    }] }], calibration: { modelKey: runtime.modelKey!, temperature: CLAIM_TASK_POLICY.temperature } })[0]!;
    const values = [probabilities.support, probabilities.uncertain, probabilities.contradiction];
    const maximum = Math.max(...values), winners = values.flatMap((value, slot) => value === maximum ? [slot] : []);
    if (winners.length !== 1) return unavailable('TIED_MAXIMUM', kernelAdvice);
    const label = (['entails', 'neutral', 'contradicts'] as const)[winners[0]!]!;
    return Object.freeze({ itemId: item.itemId, binding, status: 'SCORED', label, reason: null, kernelAdvice });
  });
  const prediction = items.flatMap(item => item.status === 'SCORED' ? [Object.freeze({ itemId: item.itemId, label: item.label })] : []);
  return Object.freeze({ status: !runtime.complete ? 'WORKER_FAILED' : prediction.length === items.length ? 'COMPLETE' : 'PARTIAL',
    policy: source.policy, modelKey: runtime.modelKey, items: Object.freeze(items), prediction: Object.freeze(prediction) });
}
