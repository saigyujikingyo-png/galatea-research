import { performance } from 'node:perf_hooks';
import { createHash } from 'node:crypto';
import type { DraftRequest, DraftResult, Proposal, TargetRequest, Verification } from './response-preparation.ts';

type Body = Readonly<Record<string, unknown>>;
export type NativeResponse = Readonly<{
  content: string; reasoning: string; tokenIds: readonly number[]; finishReason: string;
  firstContentMs: number | null; elapsedMs: number; usage: unknown; serverMetrics: unknown;
  promptFingerprint: string; proposalSubmitted: boolean;
  // HTTP termination is observable here; physical GPU settlement is not.
  transport: 'completed'; physicalCancellation: 'NOT_OBSERVED';
}>;
export type NativeAdapterOptions = Readonly<{
  endpoint: string; model: string; targetKey: string; vocabularySize: number;
  buildDraft(request: DraftRequest): Body;
  buildTarget(request: TargetRequest): Body;
  targetSignal?: AbortSignal;
  draftContent?: true;
  now?(): number;
  fetch?: typeof globalThis.fetch;
  maxWireBytes?: number;
  onTargetContent?(delta: string, elapsedMs: number): void;
}>;

const fields = ['response_preparation_version', 'response_preparation_tokens',
  'response_preparation_target_key'] as const;
function tokens(value: unknown, vocabularySize: number, maximum: number): number[] {
  if (!Array.isArray(value) || value.length > maximum
    || Array.from(value).some(v => !Number.isSafeInteger(v) || v < 0 || v >= vocabularySize))
    throw new Error('NATIVE_TOKEN_IDS');
  return [...value] as number[];
}
function record(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('NATIVE_RESPONSE_SHAPE');
  return value as Record<string, unknown>;
}
function bodyCopy(value: Body): Record<string, unknown> {
  // Own serialized snapshot: no factory mutation after an await changes this request.
  const body = record(JSON.parse(JSON.stringify(value)));
  if (!Array.isArray(body.messages) || body.messages.length === 0) throw new Error('NATIVE_MESSAGES');
  if (body.n !== undefined && body.n !== 1) throw new Error('NATIVE_SINGLE_SEQUENCE');
  if (body.vllm_xargs !== undefined) {
    const extra = record(body.vllm_xargs);
    if (fields.some(key => Object.hasOwn(extra, key))) throw new Error('NATIVE_RESERVED_ARGS');
  }
  return body;
}

/** Actual HTTP transport for a separately bound fixed-vLLM native extension.
 * Merely submitting vllm_xargs does NOT establish that an unpatched engine consumes them.
 * Root binds the targetKey to its exact service/model/template/sampling/grammar.
 */
export function createNativeVllmAdapter(options: NativeAdapterOptions) {
  options = Object.freeze({ ...options });
  const endpoint = new URL(options.endpoint);
  if (!['http:', 'https:'].includes(endpoint.protocol) || endpoint.username || endpoint.password
    || !options.model || !options.targetKey || !Number.isSafeInteger(options.vocabularySize)
    || options.vocabularySize < 1) throw new Error('NATIVE_BINDING');
  const now = options.now ?? (() => performance.now());
  const fetcher = options.fetch ?? globalThis.fetch;
  const maxWireBytes = options.maxWireBytes ?? 8 * 1024 * 1024;
  if (!Number.isSafeInteger(maxWireBytes) || maxWireBytes < 1) throw new Error('NATIVE_WIRE_LIMIT');

  async function run(body: Record<string, unknown>, requestId: string, isDraft: boolean,
    signal?: AbortSignal): Promise<NativeResponse> {
    const fingerprint = createHash('sha256').update(JSON.stringify(body.messages)).digest('hex');
    const proposalSubmitted = Object.hasOwn(record(body.vllm_xargs ?? {}), fields[1]);
    const request = { ...body, model: options.model, n: 1, request_id: requestId, stream: true,
      return_token_ids: true, stream_options: { ...record(body.stream_options ?? {}), include_usage: true } };
    const controller = new AbortController();
    const combined = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
    const started = now();
    let content = '', reasoning = '', firstContentMs: number | null = null;
    const tokenIds: number[] = [];
    let finishReason: string | null = null, usage: unknown = null, serverMetrics: unknown = null;
    let wireBytes = 0, buffer = '', dataLines: string[] = [], done = false;
    let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
    function event() {
      if (dataLines.length === 0) return;
      if (combined.aborted) throw new Error('NATIVE_CANCELLED');
      const data = dataLines.join('\n'); dataLines = [];
      if (done) throw new Error('NATIVE_AFTER_DONE');
      if (data === '[DONE]') { done = true; return; }
      const value = record(JSON.parse(data));
      if (value.error) throw new Error('NATIVE_MODEL_ERROR');
      if (value.usage !== undefined && value.usage !== null) usage = value.usage;
      if (value.metrics !== undefined && value.metrics !== null) serverMetrics = value.metrics;
      if (!Array.isArray(value.choices)) throw new Error('NATIVE_CHOICES');
      for (const raw of value.choices) {
        const choice = record(raw);
        if (choice.index !== 0) throw new Error('NATIVE_CHOICE_INDEX');
        const delta = record(choice.delta ?? {});
        if (delta.content !== undefined && delta.content !== null) {
          if (typeof delta.content !== 'string') throw new Error('NATIVE_CONTENT');
          const text = delta.content;
          content += text;
          if (firstContentMs === null && text.trim()) firstContentMs = Math.max(0, now() - started);
          if (!isDraft && text) options.onTargetContent?.(text, Math.max(0, now() - started));
        }
        if (delta.reasoning !== undefined && delta.reasoning !== null) {
          if (typeof delta.reasoning !== 'string') throw new Error('NATIVE_REASONING');
          reasoning += delta.reasoning;
        }
        if (choice.token_ids !== undefined && choice.token_ids !== null)
          tokenIds.push(...tokens(choice.token_ids, options.vocabularySize, maxWireBytes));
        if (choice.finish_reason !== undefined && choice.finish_reason !== null) {
          if (typeof choice.finish_reason !== 'string') throw new Error('NATIVE_FINISH_REASON');
          finishReason = choice.finish_reason;
        }
      }
    }
    function line(value: string) {
      if (value.endsWith('\r')) value = value.slice(0, -1);
      if (value === '') event();
      else if (value.startsWith('data:')) dataLines.push(value.slice(5).replace(/^ /, ''));
    }
    try {
      const response = await fetcher(endpoint, { method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify(request), signal: combined });
      if (!response.ok) throw new Error('NATIVE_HTTP_' + response.status);
      if (!response.body) throw new Error('NATIVE_NO_STREAM');
      reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8', { fatal: true });
      while (true) {
        const chunk = await reader.read();
        if (chunk.done) break;
        wireBytes += chunk.value.byteLength;
        if (wireBytes > maxWireBytes) throw new Error('NATIVE_WIRE_LIMIT');
        buffer += decoder.decode(chunk.value, { stream: true });
        let at: number;
        while ((at = buffer.indexOf('\n')) >= 0) { line(buffer.slice(0, at)); buffer = buffer.slice(at + 1); }
      }
      buffer += decoder.decode();
      if (buffer) line(buffer);
      event();
      if (!done || finishReason === null) throw new Error('NATIVE_INCOMPLETE_STREAM');
      if (combined.aborted) throw new Error('NATIVE_CANCELLED');
      return Object.freeze({ content, reasoning, tokenIds: Object.freeze(tokenIds), finishReason,
        firstContentMs, elapsedMs: Math.max(0, now() - started), usage, serverMetrics,
        promptFingerprint: fingerprint, proposalSubmitted,
        transport: 'completed', physicalCancellation: 'NOT_OBSERVED' });
    } finally {
      controller.abort();
      try { await reader?.cancel(); } catch { /* original transport failure is retained */ }
      reader?.releaseLock();
    }
  }

  return {
    async prepareDraft(request: DraftRequest, signal: AbortSignal): Promise<DraftResult & Readonly<{ content?: string }>> {
      if (request.targetKey !== options.targetKey) throw new Error('NATIVE_TARGET_KEY');
      const body = bodyCopy(options.buildDraft(request));
      const limit = body.max_completion_tokens ?? body.max_tokens;
      if (!Number.isSafeInteger(limit) || (limit as number) < 1 || (limit as number) > 64)
        throw new Error('NATIVE_DRAFT_LIMIT');
      // The native trial's semantic proposal is itself a greedy, finite generation.
      if (body.temperature !== 0) throw new Error('NATIVE_DRAFT_TEMPERATURE');
      const suffix = createHash('sha256').update(request.intent).digest('hex').slice(0, 16);
      const result = await run(body, request.requestId + '-prepare-' + suffix, true, signal);
      const draft = tokens(result.tokenIds, options.vocabularySize, 64);
      if (draft.length === 0) throw new Error('NATIVE_EMPTY_PROPOSAL');
      return Object.freeze({ targetKey: options.targetKey, tokens: Object.freeze(draft),
        ...(options.draftContent && (result.finishReason === 'stop' || result.finishReason === 'length') ? { content: result.content } : {}) });
    },
    async verify(request: TargetRequest, proposal: Proposal | null): Promise<Verification<NativeResponse>> {
      if (request.targetKey !== options.targetKey) throw new Error('NATIVE_TARGET_KEY');
      const body = bodyCopy(options.buildTarget(request));
      // Admission is checked in the original owner's monotonic domain. The worker does
      // not get a cross-machine clock or a renewed per-scheduling TTL.
      const at = now();
      if (proposal !== null && proposal.version === 1 && proposal.requestId === request.requestId
        && proposal.targetKey === options.targetKey
        && Number.isFinite(proposal.createdAtMs) && Number.isFinite(proposal.expiresAtMs)
        && at >= proposal.createdAtMs && at < proposal.expiresAtMs) {
        const draft = tokens(proposal.draftTokens, options.vocabularySize, 64);
        if (draft.length) body.vllm_xargs = { ...record(body.vllm_xargs ?? {}),
          response_preparation_version: 1, response_preparation_tokens: draft,
          response_preparation_target_key: options.targetKey };
      }
      const result = await run(body, request.requestId, false, options.targetSignal);
      // Upstream per-request metrics mix MTP and external proposals. Keep them in
      // output.serverMetrics, never re-label their total as branch acceptance.
      return { output: result, acceptedDraftTokens: result.proposalSubmitted ? null : 0 };
    },
  };
}
