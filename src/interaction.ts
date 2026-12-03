import type { MemoryRecord, Proposal, SourceRef } from './contracts.ts';
import type { AppraisalHypothesis } from './background-state.ts';
import { abortError } from './runtime.ts';
import { CoreError, fail, proposal, text } from './validation.ts';
import { fields, parseJson } from './wire.ts';

export type Prior = { social: number; novelty: number; disengagement: number };
export type RecallAudit = { ref: SourceRef; statement: string; basis: MemoryRecord['basis'];
  beforeRank: number; afterRank: number; beforeScore: number; afterScore: number; features: Prior };
/** This legacy text path is a development bypass, never perceptual/spoken acceptance evidence. Local receipts only. */
export const COUPLED_TEXT_BYPASS = Object.freeze({ boundary: 'DEV_BYPASS', modality: 'TEXT_BYPASS' } as const);
export type InteractionRequest = {
  /** Local budget/audit identity, not part of the model payload. */
  requestId: string; selectedText: string | null;
  recalled: Array<Pick<RecallAudit, 'ref' | 'statement' | 'basis'>>; signal: AbortSignal;
  /** Trusted local fence, never serialized into the provider payload. */
  validateBeforeSend?: () => void;
};
export type InteractionResponse = { version: 1; responseText: string; appraisal: AppraisalHypothesis; memoryProposal: Proposal | null };
export interface InteractionProvider { interact(input: InteractionRequest): Promise<InteractionResponse> }
export type BackendMode = 'baseline' | 'no-state' | 'flywire';
/** A bounded experimental codec. Its outputs can only reorder already-authorized candidates. */
export interface PriorAdapter {
  manifest: { implementation: string; sourceHash: string; biologicalClaim: 'none' };
  step(input: { dtMs: number; features: Prior; signal: AbortSignal }): Promise<Prior>;
  reset(): Promise<void>;
}
export function validatePrior(value: Prior): Prior {
  if (!value || ![value.social, value.novelty, value.disengagement].every(x => Number.isFinite(x) && x >= 0 && x <= 1))
    fail('INVALID_NEURAL_PRIOR');
  return { social:value.social, novelty:value.novelty, disengagement:value.disengagement };
}
export function interactionResponse(input: unknown): InteractionResponse {
  const value = fields(typeof input === 'string' ? parseJson(input, 65_536) : input,
    ['version','responseText','appraisal','memoryProposal']);
  if (value.version !== 1) fail('UNSUPPORTED_PROTOCOL');
  text(value.responseText, 4096);
  const a = fields(value.appraisal, ['kind','confidence','valence','arousal','uncertainty','fatigue']);
  if (a.kind !== 'appraisal-hypothesis' || typeof a.confidence !== 'number' || !Number.isFinite(a.confidence)
    || a.confidence < 0 || a.confidence > 1 || ![a.valence,a.arousal,a.uncertainty,a.fatigue]
      .every(x => typeof x === 'number' && Number.isFinite(x) && x >= -1 && x <= 1)) fail('INVALID_APPRAISAL');
  const p = value.memoryProposal === null ? null : proposal(fields(value.memoryProposal,
    ['kind','statement','basis','validFrom','validTo']) as Proposal);
  if (p && (!['claim','episode'].includes(p.kind) || p.basis !== 'self_report' || p.validFrom !== null || p.validTo !== null))
    fail('INVALID_MEMORY_CANDIDATE');
  return { version:1, responseText:value.responseText,
    appraisal:{ kind:'appraisal-hypothesis', confidence:a.confidence, valence:a.valence as number,
      arousal:a.arousal as number, uncertainty:a.uncertainty as number, fatigue:a.fatigue as number }, memoryProposal:p };
}

/** Caller cancellation is prompt; the sole raw permit survives until actual settlement. */
export class RawOperationPermit {
  #active = false;
  #observationVersion: object = {};
  get observationVersion(): object { return this.#observationVersion; }
  #idleWaiter: (() => void) | null = null;
  #release: { promise: Promise<void>; resolve: () => void } | null = null;
  /** Data-free settlement of this actual local acquisition; independent of waitForIdle's single caller. */
  observeRelease(generation: object): Promise<void> | null {
    if (!this.#active || generation !== this.#observationVersion) return null;
    if (this.#release === null) {
      let signal!: () => void;
      const promise = new Promise<void>(resolve => { signal = resolve; });
      this.#release = { promise: Object.freeze(promise), resolve: signal };
    }
    return this.#release.promise;
  }
  get active(): boolean { return this.#active; }
  /** One local observer; cancellation only removes it, never releases raw work. */
  waitForIdle(signal:AbortSignal):Promise<void> {
    if(signal.aborted)return Promise.reject(abortError());
    if(!this.#active)return Promise.resolve();
    if(this.#idleWaiter)return Promise.reject(new CoreError('INTERACTION_BACKPRESSURE'));
    return new Promise((resolve,reject)=>{
      const cleanup=()=>{signal.removeEventListener('abort',cancel);if(this.#idleWaiter===ready)this.#idleWaiter=null;};
      const ready=()=>{cleanup();resolve();},cancel=()=>{cleanup();reject(abortError());};
      this.#idleWaiter=ready;signal.addEventListener('abort',cancel,{once:true});
    });
  }
  run<T>(signal: AbortSignal, operation: () => Promise<T>): Promise<T> {
    if (signal.aborted) return Promise.reject(abortError());
    if (this.#active) return Promise.reject(new CoreError('INTERACTION_BACKPRESSURE'));
    this.#active = true; this.#observationVersion = {};
    return new Promise<T>((resolve, reject) => {
      let done = false;
      const finish = (ok: boolean, value: unknown) => {
        if (done) return;
        done = true; signal.removeEventListener('abort', cancel);
        if (ok) resolve(value as T); else reject(value);
      };
      const cancel = () => finish(false, abortError());
      signal.addEventListener('abort', cancel, { once:true });
      let raw: Promise<T>;
      try { raw = Promise.resolve(operation()); } catch (error) { raw = Promise.reject(error); }
      const settle = (ok: boolean, value: unknown) => {
        const release = this.#release; this.#release = null;
        this.#active = false; this.#observationVersion = {}; finish(ok, value);
        try { this.#idleWaiter?.(); } finally { release?.resolve(); }
      };
      void raw.then(value => settle(true, value), error => settle(false, error));
    });
  }
}

export type RequestCallLimits = Readonly<{ total: number; hourly: number; daily: number }>
  | Readonly<{ total: null; hourly: null; daily: null }>;
export type NativeCallBudgetCounts = Readonly<{
  mode?: never;
  total: Readonly<{ limit: number; used: number; remaining: number }>;
  hour: Readonly<{ limit: number; used: number; remaining: number; windowMs: 3_600_000; nextExpiryAtMs: number | null }>;
  day: Readonly<{ limit: number; used: number; remaining: number; windowMs: 86_400_000; nextExpiryAtMs: number | null }>;
}> | Readonly<{
  mode: 'UNLIMITED';
  total: Readonly<{ limit: null; used: number; remaining: null }>;
  /** Historical monotonic timestamps cannot be recovered after a cold open.
   * observedUsed counts only this process; used stays unknown until old spend expires. */
  hour: Readonly<{ limit: null; used: number | null; observedUsed: number; remaining: null;
    windowMs: 3_600_000; nextExpiryAtMs: number | null }>;
  day: Readonly<{ limit: null; used: number | null; observedUsed: number; remaining: null;
    windowMs: 86_400_000; nextExpiryAtMs: number | null }>;
}>;

/** Process-lifetime budget, reserved immediately before fetch. No retries or refunds. */
export class RequestBudget {
  #clock: () => number; #last = 0; #total = 0; #sent: number[] = [];
  #observationVersion: object = {}; #reservationDepth = 0; #reservationUncertain = false;
  get observationVersion(): object { return this.#observationVersion; }
  readonly #limits: RequestCallLimits;
  readonly #openedAt: number; #coldHistory = false;
  readonly #durable: { initialTotal: number; reserve(requestId?: string): void } | undefined;
  constructor(limits: RequestCallLimits, clock = () => performance.now(),
    durable?: { initialTotal: number; reserve(requestId?: string): void }) {
    const unlimited = limits.total === null && limits.hourly === null && limits.daily === null;
    if (!unlimited && ![limits.total,limits.hourly,limits.daily].every(n => typeof n === 'number'
      && Number.isSafeInteger(n) && n > 0 && n <= 1_000_000)) fail('INVALID_REQUEST_BUDGET');
    this.#limits = { ...limits }; this.#clock = clock;
    this.#last = this.#now(); this.#openedAt = this.#last;
    this.#durable = durable;
    if (durable) {
      if (!Number.isSafeInteger(durable.initialTotal) || durable.initialTotal < 0
        || (limits.total !== null && durable.initialTotal > limits.total)) fail('INVALID_REQUEST_BUDGET');
      this.#total = durable.initialTotal;
      if (unlimited) this.#coldHistory = this.#total > 0;
      // Preserve the original bounded restart policy. Unlimited counts never
      // expand lifetime spend into fictitious current monotonic timestamps.
      else this.#sent = Array(this.#total).fill(this.#last) as number[];
    }
  }
  #now(): number { const now = this.#clock(); if (!Number.isFinite(now) || now < this.#last) fail('BUDGET_CLOCK_INVALID'); this.#last = now; return now; }
  reserve(requestId?: string): void {
    this.#reservationDepth++; this.#observationVersion = {};
    try {
      const now = this.#now();
      this.#sent = this.#sent.filter(at => now-at < 86_400_000);
      if (this.#limits.total !== null && (this.#total >= this.#limits.total
        || this.#sent.filter(at => now-at < 3_600_000).length >= this.#limits.hourly
        || this.#sent.length >= this.#limits.daily)) fail('REQUEST_BUDGET_EXHAUSTED');
      // Counter representation must stay exact; this is not a finite call allocation.
      if (this.#total === Number.MAX_SAFE_INTEGER) fail('REQUEST_COUNT_OVERFLOW');
      try { this.#durable?.reserve(requestId); }
      catch (error) { this.#reservationUncertain = true; throw error; }
      this.#total++; this.#sent.push(now);
    } finally { this.#reservationDepth--; this.#observationVersion = {}; }
  }
  /** Fresh facts from the original clock and counters. No reservation, refund or pruning.
   * A durable callback throw cannot establish whether its write happened. */
  observe(): Readonly<{ asOf: number; version: object; calls: NativeCallBudgetCounts }> {
    if (this.#reservationDepth !== 0) fail('BUDGET_RESERVATION_IN_PROGRESS');
    if (this.#reservationUncertain) fail('BUDGET_RESERVATION_UNCERTAIN');
    const version = this.#observationVersion, asOf = this.#now();
    if (version !== this.#observationVersion || this.#reservationDepth !== 0) fail('BUDGET_OBSERVATION_CHANGED');
    if (asOf < 0 || asOf > Number.MAX_SAFE_INTEGER - 86_400_000) fail('BUDGET_CLOCK_INVALID');
    const day = this.#sent.filter(at => asOf - at < 86_400_000), hour = day.filter(at => asOf - at < 3_600_000);
    if (this.#limits.total === null) {
      const window = <W extends 3_600_000 | 86_400_000>(windowMs: W, sent: readonly number[]) => {
        const unknown = this.#coldHistory && asOf - this.#openedAt < windowMs;
        const localExpiry = sent.length ? sent.reduce((earliest, at) => Math.min(earliest, at)) + windowMs : null;
        const nextExpiryAtMs = unknown ? Math.min(this.#openedAt + windowMs, localExpiry ?? Infinity) : localExpiry;
        return Object.freeze({ limit: null, used: unknown ? null : sent.length, observedUsed: sent.length,
          remaining: null, windowMs, nextExpiryAtMs });
      };
      return Object.freeze({ asOf, version, calls: Object.freeze({ mode: 'UNLIMITED' as const,
        total: Object.freeze({ limit: null, used: this.#total, remaining: null }),
        hour: window(3_600_000, hour), day: window(86_400_000, day) }) });
    }
    const total = Object.freeze({ limit: this.#limits.total, used: this.#total, remaining: Math.max(0, this.#limits.total - this.#total) });
    return Object.freeze({ asOf, version, calls: Object.freeze({ total,
      hour: Object.freeze({ limit: this.#limits.hourly, used: hour.length, remaining: Math.max(0, this.#limits.hourly - hour.length),
        windowMs: 3_600_000 as const, nextExpiryAtMs: hour.length ? hour.reduce((earliest, at) => Math.min(earliest, at)) + 3_600_000 : null }),
      day: Object.freeze({ limit: this.#limits.daily, used: day.length, remaining: Math.max(0, this.#limits.daily - day.length),
        windowMs: 86_400_000 as const, nextExpiryAtMs: day.length ? day.reduce((earliest, at) => Math.min(earliest, at)) + 86_400_000 : null }),
    }) });
  }
  get usage() {
    if (this.#limits.total === null) {
      const hour = this.#sent.filter(at => this.#last-at < 3_600_000).length;
      const day = this.#sent.filter(at => this.#last-at < 86_400_000).length;
      return { mode: 'UNLIMITED' as const, total: this.#total,
        hour: this.#coldHistory && this.#last-this.#openedAt < 3_600_000 ? null : hour,
        day: this.#coldHistory && this.#last-this.#openedAt < 86_400_000 ? null : day,
        observedHour: hour, observedDay: day, limits: { ...this.#limits } };
    }
    return { total:this.#total, hour:this.#sent.filter(at => this.#last-at < 3_600_000).length,
      day:this.#sent.length, limits:{ ...this.#limits } };
  }
}
/** Host creates one for its lifetime; sessions/rebinds/backend switches reuse it. */
export class InteractionResources {
  lastRequestAudit: { requestId:string;payloadSha256:string;recalled:Array<Pick<RecallAudit,'ref'>>;
    bypass:typeof COUPLED_TEXT_BYPASS } | null = null;
  readonly calls = new RawOperationPermit();
  readonly transport = new RawOperationPermit();
  readonly neural = new RawOperationPermit();
  readonly budget: RequestBudget;
  constructor(budget: RequestBudget) { this.budget = budget; }
}
