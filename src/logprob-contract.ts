import { createHash } from 'node:crypto';

export const LOGPROB_CONTRACT = Object.freeze({
  schema: 'galatea.teacher-forced-logprobs/v1',
  modelId: 'nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4',
  modelRevision: 'da5b2650a835292c678994a1fa3fb653250fb508',
  vllmVersion: '0.31.0',
  vllmRevision: 'db9527a46873454610df6dbedf79a36d6bf1a7f6',
  maxTokens: 4096,
  maxTopLogprobs: 20,
  maxReceiptBytes: 2 * 1024 * 1024,
});

type JsonObject = Record<string, unknown>;
type FailureStatus = 'INVALID' | 'UNKNOWN' | 'UNSUPPORTED';
type Provenance = 'SYNTHETIC' | 'CAPTURED';
export type LogprobValidation = {
  status: 'VALID';
  provenance: Provenance;
  attemptId: string;
  bindingSha256: string;
  runtimeSha256: string;
  positions: number[];
  values: number[];
} | { status: FailureStatus; reason: string };
export type LogprobTolerance = { absolute: number; relative: number };
export type LogprobComparison = {
  status: 'COMPARABLE' | FailureStatus;
  numericalResult: 'WITHIN_TOLERANCE' | 'OUTSIDE_TOLERANCE' | 'NOT_COMPARABLE';
  evidence: 'SYNTHETIC_ONLY' | 'CAPTURED_UNATTESTED' | 'NOT_ESTABLISHED';
  serverExecution: 'UNKNOWN';
  bitwiseEquality: 'NOT_ESTABLISHED';
  trainingEffect: 'NOT_EVALUATED';
  reason?: string;
  tolerance?: LogprobTolerance;
  sameDeclaredRuntime?: boolean;
  metrics?: {
    comparedTokens: number;
    maxAbsoluteDelta: number;
    meanAbsoluteDelta: number;
    leftMeanNll: number;
    rightMeanNll: number;
    violatingPositions: number[];
  };
};

class ContractFailure extends Error {
  readonly status: FailureStatus;
  constructor(status: FailureStatus, reason: string) {
    super(reason);
    this.status = status;
  }
}

function fail(status: FailureStatus, reason: string): never {
  throw new ContractFailure(status, reason);
}

function object(value: unknown, keys?: readonly string[]): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) fail('INVALID', 'OBJECT_REQUIRED');
  const result = value as JsonObject;
  if (keys && (Object.keys(result).length !== keys.length || keys.some(key => !Object.hasOwn(result, key))))
    fail('INVALID', 'FIELDS');
  return result;
}

function integer(value: unknown, min = 0, max = 2147483647): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || Object.is(value, -0) || value < min || value > max)
    fail('INVALID', 'INTEGER_RANGE');
  return value;
}

function label(value: unknown): string {
  if (typeof value !== 'string' || !/^[A-Za-z0-9_./:-]{1,160}$/u.test(value)) fail('INVALID', 'LABEL');
  return value;
}

function digest(value: unknown, length = 64): void {
  if (value === null) fail('UNKNOWN', 'UNFROZEN_BINDING');
  if (typeof value !== 'string' || !new RegExp(`^[0-9a-f]{${length}}$`, 'u').test(value)) fail('INVALID', 'DIGEST');
}

function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value !== null && typeof value === 'object') {
    const record = value as JsonObject;
    return `{${Object.keys(record).sort().map(key => `${JSON.stringify(key)}:${canonical(record[key])}`).join(',')}}`;
  }
  return JSON.stringify(value) ?? fail('INVALID', 'NON_JSON');
}

function fingerprint(value: unknown): string {
  return createHash('sha256').update(canonical(value)).digest('hex');
}

function tokenIds(value: unknown): number[] {
  if (!Array.isArray(value) || value.length < 2 || value.length > LOGPROB_CONTRACT.maxTokens)
    fail('INVALID', 'TOKEN_COUNT');
  return value.map(token => integer(token));
}

function logprob(value: unknown): number {
  if (value === null || value === undefined) fail('UNKNOWN', 'MISSING_REFERENCE_LOGPROB');
  if (typeof value !== 'number' || !Number.isFinite(value) || value > 0) fail('INVALID', 'LOGPROB_NUMBER');
  return value;
}

function validateInput(value: unknown): { input: JsonObject; tokens: number[]; positions: number[] } {
  const input = object(value, ['promptTokenIds','scorePositions','renderedUtf8Sha256','templateOptionsSha256',
    'thinking','addGenerationPrompt','continueFinalMessage','assembly','bosTokenId','eosTokenId','eosIncluded',
    'addSpecialTokens','truncation','modality']);
  digest(input.renderedUtf8Sha256);
  digest(input.templateOptionsSha256);
  if (input.thinking !== 'enabled' && input.thinking !== 'disabled') fail('UNKNOWN', 'THINKING_MODE');
  if (typeof input.addGenerationPrompt !== 'boolean' || typeof input.continueFinalMessage !== 'boolean' ||
      (input.addGenerationPrompt && input.continueFinalMessage)) fail('INVALID', 'TEMPLATE_FLAGS');
  if (input.assembly !== 'render-once-tokenize-once' || input.addSpecialTokens !== false ||
      input.truncation !== 'none' || input.modality !== 'text-only-unpadded') fail('UNSUPPORTED', 'INPUT_PROFILE');
  const tokens = tokenIds(input.promptTokenIds);
  if (input.bosTokenId !== null && integer(input.bosTokenId) !== tokens[0]) fail('INVALID', 'BOS_ALIGNMENT');
  const eosTokenId = integer(input.eosTokenId);
  if (typeof input.eosIncluded !== 'boolean' || input.eosIncluded !== (tokens.at(-1) === eosTokenId))
    fail('INVALID', 'EOS_ALIGNMENT');
  if (!Array.isArray(input.scorePositions) || input.scorePositions.length === 0 || input.scorePositions.length >= tokens.length)
    fail('INVALID', 'SCORE_MASK');
  const positions = input.scorePositions.map(position => integer(position, 1, tokens.length - 1));
  if (positions.some((position, index) => index > 0 && position <= positions[index - 1]!)) fail('INVALID', 'SCORE_MASK');
  return { input, tokens, positions };
}

function validateModel(value: unknown): JsonObject {
  const model = object(value, ['modelId','modelRevision','baseWeightsSha256','adapterSha256',
    'tokenizerRevision','tokenizerArtifactsSha256','chatTemplateSha256']);
  if (model.modelId === null || model.modelRevision === null) fail('UNKNOWN', 'UNFROZEN_BINDING');
  if (model.modelId !== LOGPROB_CONTRACT.modelId || model.modelRevision !== LOGPROB_CONTRACT.modelRevision)
    fail('UNSUPPORTED', 'MODEL_REVISION');
  digest(model.baseWeightsSha256);
  if (model.adapterSha256 !== null) digest(model.adapterSha256);
  digest(model.tokenizerRevision, 40);
  digest(model.tokenizerArtifactsSha256);
  digest(model.chatTemplateSha256);
  return model;
}

function validateRuntime(value: unknown, profile: unknown): JsonObject {
  const runtime = object(value, ['engineVersion','engineCommit','contextSha256','logprobsMode',
    'weightStorage','computeDtype','kvCacheDtype','ssmStateDtype','prefixCaching','speculativeDecoding']);
  if (runtime.engineVersion === null || runtime.engineVersion === 'unknown') fail('UNKNOWN', 'ENGINE_VERSION_UNKNOWN');
  label(runtime.engineVersion);
  digest(runtime.engineCommit, 40);
  digest(runtime.contextSha256);
  if (runtime.logprobsMode === null || runtime.logprobsMode === 'unknown') fail('UNKNOWN', 'LOGPROBS_MODE_UNKNOWN');
  if (runtime.logprobsMode !== 'raw_logprobs') fail('UNSUPPORTED', 'LOGPROBS_MODE');
  if (runtime.weightStorage !== 'mixed-nvfp4') fail('UNSUPPORTED', 'WEIGHT_STORAGE');
  for (const key of ['computeDtype','kvCacheDtype','ssmStateDtype']) {
    if (runtime[key] === null || runtime[key] === 'unknown') fail('UNKNOWN', 'PRECISION_UNKNOWN');
    label(runtime[key]);
  }
  if (runtime.prefixCaching !== false || runtime.speculativeDecoding !== false) fail('UNSUPPORTED', 'RUNTIME_PROFILE');
  if (profile === 'vllm-completion-prompt-v1' &&
      (runtime.engineVersion !== LOGPROB_CONTRACT.vllmVersion || runtime.engineCommit !== LOGPROB_CONTRACT.vllmRevision))
    fail('UNSUPPORTED', 'ENGINE_REVISION');
  return runtime;
}

function vllmValues(payload: JsonObject, tokens: number[], positions: number[], attemptId: string): number[] {
  const request = object(payload.request, ['model','request_id','prompt','prompt_logprobs','return_token_ids',
    'add_special_tokens','max_tokens','stream','n','echo','temperature','top_p','top_k','min_p',
    'repetition_penalty','presence_penalty','frequency_penalty','seed']);
  label(request.model);
  if (request.request_id !== attemptId) fail('INVALID', 'REQUEST_BINDING');
  if (canonical(tokenIds(request.prompt)) !== canonical(tokens)) fail('INVALID', 'REQUEST_TOKENS');
  const topCount = integer(request.prompt_logprobs, 0, LOGPROB_CONTRACT.maxTopLogprobs);
  integer(request.seed, 0, 2147483647);
  if (request.return_token_ids !== true || request.add_special_tokens !== false || request.max_tokens !== 1 ||
      request.stream !== false || request.n !== 1 || request.echo !== false || request.temperature !== 1 ||
      request.top_p !== 1 || request.top_k !== -1 || request.min_p !== 0 || request.repetition_penalty !== 1 ||
      request.presence_penalty !== 0 || request.frequency_penalty !== 0) fail('UNSUPPORTED', 'REQUEST_PROFILE');
  const response = object(payload.response);
  if (Object.hasOwn(response, 'error')) fail('UNKNOWN', 'SERVER_ERROR');
  if (response.id !== `cmpl-${attemptId}` || response.object !== 'text_completion' || response.model !== request.model)
    fail('INVALID', 'RESPONSE_BINDING');
  if (!Array.isArray(response.choices) || response.choices.length !== 1) fail('INVALID', 'CHOICES');
  const choice = object(response.choices[0]);
  if (choice.index !== 0 || (choice.finish_reason !== 'stop' && choice.finish_reason !== 'length')) fail('UNKNOWN', 'INCOMPLETE_RESPONSE');
  if (choice.prompt_token_ids === null || choice.prompt_token_ids === undefined) fail('UNKNOWN', 'MISSING_PROMPT_TOKEN_IDS');
  if (canonical(tokenIds(choice.prompt_token_ids)) !== canonical(tokens)) fail('INVALID', 'RESPONSE_TOKENS');
  const usage = object(response.usage);
  if (usage.prompt_tokens !== tokens.length || usage.completion_tokens !== 1 || usage.total_tokens !== tokens.length + 1)
    fail('INVALID', 'USAGE_ALIGNMENT');
  if (!Array.isArray(choice.token_ids) || choice.token_ids.length !== 1) fail('INVALID', 'GENERATED_TOKEN_COUNT');
  integer(choice.token_ids[0]);
  const rows = choice.prompt_logprobs;
  if (rows === undefined || rows === null) fail('UNKNOWN', 'MISSING_PROMPT_LOGPROBS');
  if (!Array.isArray(rows) || rows.length !== tokens.length || rows[0] !== null) fail('INVALID', 'PROMPT_ALIGNMENT');
  const selected = new Map<number, number>();
  for (let position = 1; position < rows.length; position++) {
    if (rows[position] === null) fail('UNKNOWN', 'MISSING_PROMPT_ROW');
    const row = object(rows[position]);
    const keys = Object.keys(row);
    if (keys.length > topCount + 1) fail('INVALID', 'TOP_LOGPROBS_COUNT');
    for (const key of keys) {
      if (!/^(0|[1-9][0-9]*)$/u.test(key)) fail('INVALID', 'TOKEN_ID_KEY');
      integer(Number(key));
      const entry = object(row[key]);
      logprob(entry.logprob);
      if (entry.logprob === -9999) fail('UNKNOWN', 'AMBIGUOUS_CLAMPED_LOGPROB');
      if (entry.rank !== undefined && entry.rank !== null) integer(entry.rank, 1);
    }
    const referenceKey = String(tokens[position]);
    if (!Object.hasOwn(row, referenceKey)) fail('UNKNOWN', 'REFERENCE_OUTSIDE_RETURNED_SET');
    selected.set(position, logprob(object(row[referenceKey]).logprob));
  }
  return positions.map(position => selected.get(position)!);
}

function referenceValues(payload: JsonObject, tokens: number[], positions: number[]): number[] {
  if (payload.request !== null) fail('INVALID', 'REFERENCE_REQUEST');
  const response = object(payload.response, ['prompt_token_ids','token_logprobs','semantics']);
  if (response.semantics !== 'ln-p-token-i-given-tokens-before-i') fail('UNSUPPORTED', 'REFERENCE_SEMANTICS');
  if (canonical(tokenIds(response.prompt_token_ids)) !== canonical(tokens)) fail('INVALID', 'RESPONSE_TOKENS');
  const values = response.token_logprobs;
  if (!Array.isArray(values) || values.length !== tokens.length || values[0] !== null) fail('INVALID', 'PROMPT_ALIGNMENT');
  for (const value of values) if (value !== null) logprob(value);
  return positions.map(position => logprob(values[position]));
}

export function validateLogprobReceipt(value: unknown): LogprobValidation {
  try {
    const receipt = object(value, ['schema','profile','provenance','attempt','model','input','runtime','request','response']);
    if (receipt.schema !== LOGPROB_CONTRACT.schema) fail('UNSUPPORTED', 'SCHEMA');
    if (receipt.profile !== 'vllm-completion-prompt-v1' && receipt.profile !== 'reference-forward-v1') fail('UNSUPPORTED', 'PROFILE');
    if (receipt.provenance !== 'SYNTHETIC' && receipt.provenance !== 'CAPTURED') fail('INVALID', 'PROVENANCE');
    const attempt = object(receipt.attempt, ['id','status']);
    const attemptId = label(attempt.id);
    if (attempt.status === 'UNKNOWN' || attempt.status === 'FAILED') fail('UNKNOWN', 'ATTEMPT_NOT_COMPLETED');
    if (attempt.status !== 'COMPLETED') fail('INVALID', 'ATTEMPT_STATUS');
    const model = validateModel(receipt.model);
    const { input, tokens, positions } = validateInput(receipt.input);
    const runtime = validateRuntime(receipt.runtime, receipt.profile);
    const values = receipt.profile === 'vllm-completion-prompt-v1'
      ? vllmValues(receipt, tokens, positions, attemptId) : referenceValues(receipt, tokens, positions);
    return { status:'VALID', provenance:receipt.provenance, attemptId, bindingSha256:fingerprint({ model, input }),
      runtimeSha256:fingerprint(runtime), positions, values };
  } catch (error) {
    if (error instanceof ContractFailure) return { status:error.status, reason:error.message };
    throw error;
  }
}

export function parseLogprobReceipt(text: string): unknown {
  if (Buffer.byteLength(text, 'utf8') > LOGPROB_CONTRACT.maxReceiptBytes) throw new Error('RECEIPT_BYTE_LIMIT');
  const parsed: unknown = JSON.parse(text);
  const stack: Array<{ keys: Set<string>; expectsKey: boolean } | null> = [];
  for (const match of text.matchAll(/"(?:[^"\\]|\\.)*"|[{}\[\],:]/gu)) {
    const token = match[0];
    if (token === '{' || token === '[') {
      stack.push(token === '{' ? { keys:new Set(), expectsKey:true } : null);
      if (stack.length > 32) throw new Error('RECEIPT_DEPTH_LIMIT');
    } else if (token === '}' || token === ']') stack.pop();
    else {
      const frame = stack.at(-1);
      if (frame && token === ',') frame.expectsKey = true;
      else if (frame?.expectsKey && token.startsWith('"')) {
        const key = JSON.parse(token) as string;
        if (frame.keys.has(key)) throw new Error('RECEIPT_DUPLICATE_KEY');
        frame.keys.add(key);
        frame.expectsKey = false;
      }
    }
  }
  return parsed;
}

export function compareLogprobReceipts(left: unknown, right: unknown, tolerance: LogprobTolerance): LogprobComparison {
  const boundary = { serverExecution:'UNKNOWN', bitwiseEquality:'NOT_ESTABLISHED', trainingEffect:'NOT_EVALUATED' } as const;
  const unavailable = (status: FailureStatus, reason: string): LogprobComparison => ({ ...boundary, status, reason,
    numericalResult:'NOT_COMPARABLE', evidence:'NOT_ESTABLISHED' });
  if (!tolerance || Object.keys(tolerance).length !== 2 || !Object.hasOwn(tolerance, 'absolute') ||
      !Object.hasOwn(tolerance, 'relative') || !Number.isFinite(tolerance.absolute) || !Number.isFinite(tolerance.relative) ||
      tolerance.absolute < 0 || tolerance.relative < 0) return unavailable('INVALID', 'TOLERANCE');
  const leftResult = validateLogprobReceipt(left), rightResult = validateLogprobReceipt(right);
  if (leftResult.status !== 'VALID') return unavailable(leftResult.status, leftResult.reason);
  if (rightResult.status !== 'VALID') return unavailable(rightResult.status, rightResult.reason);
  if (leftResult.provenance !== rightResult.provenance) return unavailable('UNKNOWN', 'MIXED_PROVENANCE');
  if (leftResult.attemptId === rightResult.attemptId) return unavailable('UNKNOWN', 'SAME_ATTEMPT');
  if (leftResult.bindingSha256 !== rightResult.bindingSha256) return unavailable('INVALID', 'COMPARISON_BINDING');
  let maxAbsoluteDelta = 0, meanAbsoluteDelta = 0, leftMeanNll = 0, rightMeanNll = 0;
  const violatingPositions: number[] = [];
  const count = leftResult.values.length;
  for (let index = 0; index < count; index++) {
    const leftValue = leftResult.values[index]!, rightValue = rightResult.values[index]!;
    const delta = Math.abs(leftValue - rightValue);
    const allowed = tolerance.absolute + tolerance.relative * Math.max(Math.abs(leftValue), Math.abs(rightValue));
    if (!Number.isFinite(allowed)) return unavailable('INVALID', 'NUMERICAL_OVERFLOW');
    maxAbsoluteDelta = Math.max(maxAbsoluteDelta, delta);
    meanAbsoluteDelta += delta / count;
    leftMeanNll -= leftValue / count;
    rightMeanNll -= rightValue / count;
    if (delta > allowed) violatingPositions.push(leftResult.positions[index]!);
  }
  if (![maxAbsoluteDelta, meanAbsoluteDelta, leftMeanNll, rightMeanNll].every(Number.isFinite))
    return unavailable('INVALID', 'NUMERICAL_OVERFLOW');
  return { ...boundary, status:'COMPARABLE', numericalResult:violatingPositions.length ? 'OUTSIDE_TOLERANCE' : 'WITHIN_TOLERANCE',
    evidence:leftResult.provenance === 'SYNTHETIC' ? 'SYNTHETIC_ONLY' : 'CAPTURED_UNATTESTED', tolerance:{ ...tolerance },
    sameDeclaredRuntime:leftResult.runtimeSha256 === rightResult.runtimeSha256,
    metrics:{ comparedTokens:count, maxAbsoluteDelta, meanAbsoluteDelta, leftMeanNll, rightMeanNll, violatingPositions } };
}
