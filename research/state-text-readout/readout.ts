import { createHash } from 'node:crypto';
import { buildLiveChoiceMessages, decodeLiveChoice } from '../../src/live-choice-codec.ts';
import type { LiveChoiceDecision } from '../../src/live-choice-codec.ts';
import type { RawTextMessage, RawTextPort } from '../../src/raw-text-http.ts';
import { dispatchRawText } from '../../src/endogenous-text.ts';
import { RawOperationPermit, RequestBudget } from '../../src/interaction.ts';
import { bounded } from '../../src/runtime.ts';
import { CoreError } from '../../src/validation.ts';
import { freezeData } from '../state-ablation-offline/fixtures.ts';
import { EXPECTED_CONTEXT, makePlan, PROTOCOL } from './cases.ts';
import type { PlannedReadout } from './cases.ts';
import { SyntheticStateSource } from './source.ts';

const digest = (value: unknown) => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const DECLARATION = 'This is an isolated synthetic readout, not an accepted Host cycle. The following numeric '
  + 'restBias is an offline experimental cue, not evidence, emotion, permission or a required choice. '
  + 'It cannot change the preceding choice grammar or authorize delivery. Return only the original decision JSON.';
type Sample = NonNullable<ReturnType<SyntheticStateSource['read']>>;
export type ReadoutResult = Readonly<{
  index: number; requestId: string | null; kind: 'OBSERVED' | 'NOT_STARTED' | 'UNKNOWN'; code: string;
  decision: LiveChoiceDecision | null; restBias: number | null; contextUnchanged: boolean | null;
  sourceCode: string | null; messageDigest: string | null; gateCalls: number; reserved: boolean;
  rawEntered: boolean; actualPending: boolean;
  phase: 'PREFLIGHT' | 'DISPATCH' | 'RAW_ENTERED' | 'SEND_GATE' | 'RESERVED' | 'SEND_ADMITTED' | 'ACCEPTING_FINAL' | 'OBSERVED';
}>;

/** Pure research extension; the native codec and its closed input shape stay unchanged. */
export function buildReadoutMessages(item: PlannedReadout, restBias: number): readonly RawTextMessage[] {
  if (!Number.isFinite(restBias) || restBias < 0 || restBias > 1) throw new Error('INVALID_RESEARCH_CUE');
  const id = '00000000-0000-4000-8000-000000000001';
  const base = buildLiveChoiceMessages({ cycleId: 'synthetic-readout-question', mode: 'PARTICIPATING', input: {
    kind: 'LIVE_INPUT_VOLATILE', serverEpoch: id, roomEpoch: id, clientMessageId: id, messageId: id,
    text: item.probe.text, sender: { id: 'synthetic-sender', displayName: '合成场景' },
    channel: { id: 'offline-only', displayName: '离线评测' }, acceptedAt: 0,
  } });
  const result = [...base, { role: 'user' as const, content: JSON.stringify({
    purpose: 'offline-state-readout', notice: DECLARATION, restBias: restBias.toFixed(12),
  }) }];
  if (Buffer.byteLength(JSON.stringify(result), 'utf8') > PROTOCOL.maxRequestBytes) throw new Error('RESEARCH_REQUEST_TOO_LARGE');
  return freezeData(result);
}

class Refused extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.code = code; }
}

/**
 * One trusted, process-local campaign. No persistence, delivery, auto-next, endpoint or retry.
 * The injected raw port's backend/recipe identity remains unverified; never infer it from this interface.
 */
export function createReadoutExperiment(raw: RawTextPort, campaignId: string, options: { timeoutMs?: number; clock?: () => number } = {}) {
  const plan = makePlan(campaignId), clock = options.clock ?? (() => performance.now());
  const duration = options.timeoutMs ?? PROTOCOL.timeoutMs;
  if (!Number.isSafeInteger(duration) || duration < 1 || duration > PROTOCOL.timeoutMs) throw new Error('INVALID_RESEARCH_TIMEOUT');
  const permit = new RawOperationPermit();
  const budget = new RequestBudget({ total: PROTOCOL.maxRequests, hourly: PROTOCOL.maxRequests, daily: PROTOCOL.maxRequests }, clock);
  const shutdown = new AbortController(), generate = raw.generate;
  let nextIndex = 0, active: object | null = null, closed = false, lastTime = -Infinity;
  const now = () => {
    const at = clock();
    if (!Number.isFinite(at) || at < 0 || at < lastTime) throw new Refused('CLOCK_FAULT');
    lastTime = at; return at;
  };
  const snapshot = () => freezeData({ nextIndex, logicalPending: active !== null, actualPending: permit.active,
    callsConsumed: budget.usage.total, closed, maxRequests: plan.length });

  async function attempt(index: number, source: SyntheticStateSource): Promise<ReadoutResult> {
    const item = plan[index];
    let sample: Sample | null = null, sourceCode: string | null = null, contextUnchanged: boolean | null = null;
    let gateCalls = 0, reserved = false, admitted = false, rawEntered = false, messageDigest: string | null = null;
    let phase: ReadoutResult['phase'] = 'PREFLIGHT';
    const finish = (kind: ReadoutResult['kind'], code: string, decision: LiveChoiceDecision | null = null): ReadoutResult =>
      freezeData({ index, requestId: item?.requestId ?? null, kind, code, decision, restBias: sample?.restBias ?? null,
        contextUnchanged, sourceCode, messageDigest, gateCalls, reserved, rawEntered, actualPending: permit.active, phase });
    if (!Number.isInteger(index) || index !== nextIndex || item === undefined) return finish('NOT_STARTED', 'PLAN_ORDER_OR_CONSUMED');
    nextIndex++; // Even preflight failure consumes this finite opportunity; no replacement sample.
    if (closed) return finish('NOT_STARTED', 'CLOSED');
    if (active !== null || permit.active) return finish('NOT_STARTED', 'BUSY');
    if (source.probe !== item.probe || source.arm !== item.arm) return finish('NOT_STARTED', 'SOURCE_PLAN_MISMATCH');
    const observe = () => {
      try {
        sample = SyntheticStateSource.prototype.read.call(source);
        sourceCode = null;
        contextUnchanged = sample === null ? null : digest(sample.context) === digest(EXPECTED_CONTEXT);
      } catch (error) {
        sample = null; contextUnchanged = null;
        sourceCode = error instanceof CoreError ? error.code : 'UNKNOWN_SOURCE_READ';
        throw new Refused('SOURCE_INVALID');
      }
      if (sample === null) throw new Refused('READOUT_MISSING');
      if (sample.paused) throw new Refused('PAUSED');
      if (sample.context.quiet || !sample.context.available || !sample.context.proactiveAllowed) throw new Refused('CONTEXT_WITHHELD');
      if (contextUnchanged !== true) throw new Refused('CONTEXT_CHANGED');
      return sample;
    };
    let initial: Sample, deadline: number;
    try {
      initial = observe();
      if (source.signal.aborted || shutdown.signal.aborted) throw new Refused('CANCELLED');
      deadline = now() + duration;
    } catch (error) { return finish('NOT_STARTED', error instanceof Refused ? error.code : 'PREFLIGHT_FAILED'); }
    const pin = digest(initial), messages = buildReadoutMessages(item, initial.restBias);
    messageDigest = digest(messages);
    const token = {}; active = token;
    const signal = AbortSignal.any([source.signal, shutdown.signal]);
    let gateFailure: string | null = null, operationSignal: AbortSignal | null = null;
    const current = (): true => {
      const at = now();
      const view = observe();
      if (digest(view) !== pin) throw new Refused('STATE_CHANGED');
      if (active !== token || closed || signal.aborted || operationSignal?.aborted) throw new Refused('CANCELLED');
      if (at >= deadline) throw new Refused('TIMEOUT');
      if (gateFailure !== null) throw new Refused(gateFailure);
      return true;
    };
    const facade: RawTextPort = Object.freeze({
      generate(input: Parameters<RawTextPort['generate']>[0]): Promise<string> {
        rawEntered = true; phase = 'RAW_ENTERED';
        // Preserve the exact returned promise; dispatchRawText owns witness validation.
        return Reflect.apply(generate, raw, [{ ...input, validateBeforeSend: () => {
          gateCalls++;
          if (gateCalls !== 1) { gateFailure = 'REPEATED_SEND_GATE'; return false; }
          phase = 'SEND_GATE';
          try {
            current(); budget.reserve(item.requestId); reserved = true; phase = 'RESERVED';
            current(); admitted = true; phase = 'SEND_ADMITTED'; return true;
          } catch (error) {
            gateFailure = error instanceof Refused ? error.code : 'BUDGET_OR_GATE_REFUSED';
            return false;
          }
        } }]) as Promise<string>;
      },
    });
    try {
      const remaining = Math.ceil(deadline - now());
      if (remaining < 1) throw new Refused('TIMEOUT');
      phase = 'DISPATCH';
      const final = await bounded(signal, remaining, boundedSignal => {
        operationSignal = boundedSignal;
        return permit.run(boundedSignal, () => dispatchRawText(facade, {
          decisionId: item.requestId, signal: boundedSignal, validateCurrent: current,
        }, messages));
      });
      phase = 'ACCEPTING_FINAL'; current();
      if (gateFailure !== null) throw new Refused(gateFailure);
      if (!admitted || !reserved || gateCalls !== 1) throw new Refused('SEND_NOT_ADMITTED');
      if (Buffer.byteLength(final, 'utf8') > PROTOCOL.maxFinalBytes) throw new Refused('FINAL_TOO_LARGE');
      const decision = decodeLiveChoice(final, 'PARTICIPATING');
      if (decision === null) throw new Refused('INVALID_DECISION');
      current();
      phase = 'OBSERVED';
      return finish('OBSERVED', 'RESEARCH_DECLARATION_ONLY', decision);
    } catch (error) {
      let code = error instanceof Refused ? error.code
        : error instanceof CoreError && error.code === 'INFERENCE_TIMEOUT' ? 'TIMEOUT' : 'RAW_FAILURE';
      // Observe the real absence after cancellation; do not reuse the pre-send snapshot.
      try { observe(); } catch (sourceError) { code = sourceError instanceof Refused ? sourceError.code : 'SOURCE_INVALID'; }
      if (signal.aborted && code === 'RAW_FAILURE') code = 'CANCELLED';
      return finish('UNKNOWN', code);
    } finally { if (active === token) active = null; }
  }
  return Object.freeze({ plan, protocol: PROTOCOL, attempt, snapshot,
    close() { closed = true; shutdown.abort(); },
  });
}
