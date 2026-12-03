/** Opt-in assembly, not an automatic memory writer or a model-quality claim.
 * Apply after trusted subject preparation, before the same createCp1LocalBindings.
 * No process/model/request is started by import or construction.
 */
import { createHash } from 'node:crypto';
import { readFileSync, statSync } from 'node:fs';
import { isAbsolute } from 'node:path';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { createPersistentExactCounter } from '../src/cp1-token-counter.ts';
import { createLocalCognitiveRecall } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveEmbeddingRequest, CognitiveEmbeddingResult } from '../src/cognitive-cycle-runtime.ts';
import type { LocalMemoryEmbeddingConfig } from '../src/local-memory-embedding.ts';
import type { FormationEncoderIdentity } from '../src/memory-formation.ts';
import { MEMORY_FORMATION_LIMITS } from '../src/memory-formation.ts';
import type { MemoryHybridPolicyV2 } from '../src/memory-hybrid-retrieval.ts';
import type { NativeMemoryConceptConfig } from '../src/native-memory-concept.ts';
import { createRawTextHttpPortWithDiagnostics, resolveRawTextHttpConfig } from '../src/raw-text-http.ts';

type MemoryPorts = NonNullable<Cp1LocalBindingsConfig['perceptualMemory']>;
export type WakingMemoryOptions = Readonly<{
  embedding: Omit<LocalMemoryEmbeddingConfig, 'device'> & Readonly<{ workerSha256: string }>;
  /** Original qualified V2 artifact, including its embedding/concept binding; never relabel V3. */
  policy: Readonly<{ path: string; sha256: string }>;
  /** Empty conflict references only. Does not empty the journal, Store or native recall grant. */
  conflictReference: 'empty-reference-v1';
  permissions: MemoryPorts['permissions'];
  ownerCurrent(): boolean;
  /** Independent serving reference for durable waking traces, captured afresh per form. */
  bindTraceProducer?: NonNullable<MemoryPorts['bindTraceProducer']>;
  /** Explicit formation allocation; the subject's original decision budget is not changed. */
  formationBudget: Readonly<{ contextTokens: number; maxTokens: number; maxFinalBytes: number }>;
  /** Existing trusted client, or a synthetic test transport. No credential discovery. */
  fetch?: typeof fetch;
}>;
export type WakingMemoryPorts = Readonly<{
  perceptualMemory: MemoryPorts;
  /** Fences new work, aborts/awaits owned CPU encodes and closes the original exact counter.
   * Caller must abort AND await its in-flight native form/Host requests before disposal;
   * this method does not claim settlement of caller-owned Raw requests or close the Store.
   */
  close(): Promise<void>;
}>;
const MODEL = 'intfloat/multilingual-e5-small' as const;
const REVISION = '614241f622f53c4eeff9890bdc4f31cfecc418b3' as const;
const MODEL_ID = MODEL + '@' + REVISION;
const sha = (bytes: Uint8Array | string): string => createHash('sha256').update(bytes).digest('hex');
function requireValue(value: unknown, code: string): asserts value {
  if (!value) throw new Error('WAKING_MEMORY_' + code);
}
function pinnedFile(path: string, expected: string, limit: number): Buffer {
  requireValue(isAbsolute(path) && /^[a-f0-9]{64}$/.test(expected), 'ARTIFACT_BINDING');
  const stat = statSync(path);
  requireValue(stat.isFile() && stat.size <= limit, 'ARTIFACT_SIZE');
  const bytes = readFileSync(path);
  requireValue(bytes.length <= limit && sha(bytes) === expected, 'ARTIFACT_HASH');
  return bytes;
}
function object(value: unknown): Record<string, unknown> {
  requireValue(value !== null && typeof value === 'object' && !Array.isArray(value), 'POLICY');
  return value as Record<string, unknown>;
}

export function createWakingMemoryPorts(preparedConfig: Cp1LocalBindingsConfig,
  options: WakingMemoryOptions): WakingMemoryPorts {
  requireValue(preparedConfig.perceptualMemory === undefined, 'ALREADY_ENABLED');
  requireValue(options.conflictReference === 'empty-reference-v1' && typeof options.ownerCurrent === 'function', 'CONFIG');
  const local = { ...options.embedding, device: 'cpu' as const };
  pinnedFile(local.workerPath, local.workerSha256, 1_048_576);
  pinnedFile(local.manifestPath, local.manifestSha256, 1_048_576);
  const artifact = object(JSON.parse(pinnedFile(options.policy.path, options.policy.sha256, 1_048_576).toString('utf8')));
  const binding = object(artifact.binding), fitted = object(artifact.result), policy = object(fitted.policy);
  requireValue(artifact.format === 'MEMORY_SELF_TASK_POLICY_V1' && fitted.status === 'QUALIFIED'
    && binding.embeddingRevision === MODEL_ID && binding.manifestSha256 === local.manifestSha256
    && binding.workerSha256 === local.workerSha256 && policy.version === 2 && policy.poolKind === 'native-4'
    && policy.featureSchema === 'memory-hybrid-bm25-dense-metadata-query-signals-v2'
    && object(object(policy.calibration).hybrid).status === 'QUALIFIED', 'POLICY_BINDING');
  const permissions = Object.freeze({ ...options.permissions });
  requireValue(Object.keys(permissions).length === 4
    && ['transientRawText', 'publish', 'invalidate', 'recall'].every(key =>
      typeof permissions[key as keyof typeof permissions] === 'boolean'), 'PERMISSIONS');
  const budget = Object.freeze({ ...options.formationBudget });
  requireValue(Number.isSafeInteger(budget.contextTokens) && budget.contextTokens > MEMORY_FORMATION_LIMITS.outputTokens
    && Number.isSafeInteger(budget.maxTokens) && budget.maxTokens >= 1 && budget.maxTokens <= MEMORY_FORMATION_LIMITS.outputTokens
    && Number.isSafeInteger(budget.maxFinalBytes) && budget.maxFinalBytes >= 1
    && budget.maxFinalBytes <= MEMORY_FORMATION_LIMITS.finalBytes, 'BUDGET');
  const rawConfig = resolveRawTextHttpConfig({ ...preparedConfig.http,
    maxTokens: budget.maxTokens, maxFinalBytes: budget.maxFinalBytes });
  requireValue(rawConfig.requestRecipe !== undefined && budget.maxFinalBytes <= rawConfig.maxResponseBytes, 'RECIPE');
  // One original finite encoder is shared by formation and recall; it already rejects concurrent work.
  const original = createLocalCognitiveRecall(local, policy as unknown as MemoryHybridPolicyV2, 1,
    { strategy: 'concept-q-v2', concept: binding.concept as NativeMemoryConceptConfig });
  const encoder: FormationEncoderIdentity = Object.freeze({ modelId: MODEL, revision: REVISION,
    manifestSha256: local.manifestSha256, workerSha256: local.workerSha256, dimension: 384, maxLength: 512,
    queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' });
  // Formation is text-only. Preserve the same original text tokenizer; do not invoke image preprocessing.
  const counter = createPersistentExactCounter({ pythonPath: preparedConfig.tokenizer.pythonPath,
    assetRoot: preparedConfig.tokenizer.assetRoot, runtime: preparedConfig.tokenizer.runtime }, rawConfig.requestRecipe.thinking,
    { maxMissAttempts: preparedConfig.callBudget === 'unlimited' ? null : 192 });
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, {
    ...(preparedConfig.apiKey === undefined ? {} : { apiKey: preparedConfig.apiKey }),
    ...(options.fetch === undefined ? {} : { fetch: options.fetch }),
  });
  const ownerCurrent = options.ownerCurrent, lifetime = new AbortController();
  const pending = new Set<Promise<CognitiveEmbeddingResult>>();
  let closed = false, closing: Promise<void> | undefined;
  function current(): boolean {
    if (closed) return false;
    try { return ownerCurrent() === true; } catch { return false; }
  }
  function encode(input: CognitiveEmbeddingRequest): Promise<CognitiveEmbeddingResult> {
    if (!current()) return Promise.reject(new Error('WAKING_MEMORY_NOT_CURRENT'));
    const request = { ...input, signal: AbortSignal.any([input.signal, lifetime.signal]),
      validateBeforeSend: () => current() && input.validateBeforeSend() === true };
    const result = original.encode(request);
    pending.add(result);
    result.then(() => pending.delete(result), () => pending.delete(result));
    return result; // Preserve the original encoder Promise and its physical child-close meaning.
  }
  const reference = Object.freeze({ kind: 'empty-conflict-reference-v1', modelId: MODEL_ID,
    manifestSha256: local.manifestSha256, workerSha256: local.workerSha256, records: [], embeddings: [] });
  const phaseBudget = Object.freeze({ maxTokens: budget.maxTokens, maxFinalBytes: budget.maxFinalBytes });
  const bindTraceProducer = options.bindTraceProducer?.bind(options);
  const perceptualMemory: MemoryPorts = Object.freeze({ permissions,
    ...(bindTraceProducer ? { bindTraceProducer(run: Parameters<typeof bindTraceProducer>[0]) {
      if (!current()) return null;
      const bound = bindTraceProducer(run);
      return bound === null ? null : { referenceDigest: bound.referenceDigest, current: () => current() && bound.current() };
    } } : {}),
    formation: Object.freeze({ rawText: raw.port, rawConfig, encoder,
      bank: Object.freeze({ sourceSha256: sha(JSON.stringify(reference)), records: Object.freeze([]),
        embeddings: Object.freeze([]), encoder }), embedding: Object.freeze({ encode }),
      budget: Object.freeze({ contextTokens: budget.contextTokens, countPromptTokens: counter.countMessages }),
      validateBeforeSend: current, structuredOutput: 'json-schema-v1', evidenceMode: 'quote-v1',
      itemPolicy: 'reject-invalid-v1', semanticMode: 'subject-relation-v1',
      phaseBudgets: Object.freeze({ extraction: phaseBudget, conflict: phaseBudget }),
    }), recall: Object.freeze({ ...original, encode }) });
  return Object.freeze({ perceptualMemory, close() {
    if (closing === undefined) {
      closed = true; lifetime.abort();
      closing = Promise.all([counter.close(), Promise.allSettled([...pending])]).then(() => undefined);
    }
    return closing;
  } });
}
