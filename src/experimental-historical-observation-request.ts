import { verify, type KeyObject } from 'node:crypto';
import { types } from 'node:util';
import type { LiveChoiceContext } from './live-choice-codec.ts';
import { buildPublishedMemoryLiveChoiceMessages, type PublishedMemoryContext } from './published-memory-live-choice-codec.ts';
import { RAW_TEXT_HTTP_LIMITS, type RawTextMessage, type RawTextPort } from './raw-text-http.ts';
import { inboxRecord, inboxScope, inboxTime, type InboxScope } from './text-instance-inbox-journal-format.ts';

type ExperimentSetup = Readonly<{ enabled: true; verificationKey: KeyObject; scope: InboxScope; nowMs: () => number; maxRequestBytes: number }>;
export type HistoricalObservationBinding = Readonly<{ requestId: string; scope: InboxScope; evidence: string; revision: number; nowMs: number }>;
type SendSetup = Omit<ExperimentSetup, 'nowMs'> & Readonly<{ readCurrent: (requestId: string) => HistoricalObservationBinding | null }>;
type SendAttempt = Omit<Parameters<RawTextPort['generate']>[0], 'messages'>;
const PURPOSE = 'synthetic-historical-withdrawal-observation-v1';
const SOURCE = 'synthetic-background-observer';
const WINDOW_MS = 60_000;

function pin(setup: ExperimentSetup | SendSetup | undefined, callback: 'nowMs' | 'readCurrent') {
  if (!setup) return null;
  try {
    const fields = inboxRecord(setup, ['enabled', 'verificationKey', 'scope', callback, 'maxRequestBytes']);
    const key = fields.verificationKey, budget = inboxTime(fields.maxRequestBytes), read = fields[callback];
    if (fields.enabled !== true || !types.isKeyObject(key) || key.type !== 'public' || key.asymmetricKeyType !== 'ed25519'
      || typeof read !== 'function' || (callback === 'readCurrent' && types.isProxy(read)) || budget < 1 || budget > RAW_TEXT_HTTP_LIMITS.requestBytes) return null;
    return { key, scope: JSON.stringify(inboxScope(fields.scope)), read: read as (requestId?: string) => unknown, budget };
  } catch { return null; }
}

type Trust = NonNullable<ReturnType<typeof pin>>;

function selection(original: readonly RawTextMessage[], encoded: unknown, trust: Trust) {
  if (typeof encoded !== 'string' || encoded.length > 4_096 || Buffer.byteLength(encoded) > 4_096) return null;
  try {
    const content = original[1]?.content;
    if (typeof content !== 'string') return null;
    const normalized = JSON.parse(content) as LiveChoiceContext;
    if (normalized.mode !== 'PARTICIPATING' || normalized.input?.kind !== 'DURABLE_INBOX_INPUT'
      || JSON.stringify(normalized.input.input.scope) !== trust.scope) return null;
    const { payload, signature } = inboxRecord(JSON.parse(encoded), ['payload', 'signature']);
    if (typeof payload !== 'string' || typeof signature !== 'string' || !/^[A-Za-z0-9_-]{86}$/u.test(signature)) return null;
    const proof = Buffer.from(signature, 'base64url');
    if (proof.toString('base64url') !== signature || !verify(null, Buffer.from(payload, 'utf8'), trust.key, proof)) return null;
    const sample = inboxRecord(JSON.parse(payload), ['purpose', 'source', 'scope', 'observedAtMs', 'withdrawal']);
    if (sample.purpose !== PURPOSE || sample.source !== SOURCE || JSON.stringify(inboxScope(sample.scope)) !== trust.scope) return null;
    const observed = inboxTime(sample.observedAtMs);
    const value = sample.withdrawal;
    if (typeof value !== 'number' || !Number.isFinite(value) || Object.is(value, -0) || value < 0 || value > 1) return null;
    const note = Object.freeze({ role: 'user' as const, content: JSON.stringify({
      purpose: 'historical-observation-only', previouslyObservedWithdrawal: value,
    }) });
    const messages = Object.freeze([...original, note]);
    return Buffer.byteLength(JSON.stringify(messages), 'utf8') <= trust.budget - 1_024 ? { messages, observed } : null;
  } catch { return null; }
}

function fresh(observed: number, now: number): boolean { return now >= observed && now - observed < WINDOW_MS; }

export function createHistoricalObservationRequestExperiment(setup?: ExperimentSetup) {
  const trust = pin(setup, 'nowMs');
  return (context: LiveChoiceContext, memory: PublishedMemoryContext, evidence?: unknown, receipt?: string): readonly RawTextMessage[] => {
    const original = buildPublishedMemoryLiveChoiceMessages(context, memory, receipt);
    if (!trust) return original;
    const selected = selection(original, evidence, trust), { read } = trust;
    try { return selected && fresh(selected.observed, inboxTime(read())) ? selected.messages : original; }
    catch { return original; }
  };
}

function current(trust: Trust, requestId: string, evidence: string, observed: number) {
  try {
    const { read } = trust;
    const snapshot = read(requestId);
    if (types.isPromise(snapshot)) { void Promise.prototype.then.call(snapshot, undefined, () => {}); return null; }
    const fields = inboxRecord(snapshot, ['requestId', 'scope', 'evidence', 'revision', 'nowMs']);
    if (fields.requestId !== requestId || fields.evidence !== evidence || JSON.stringify(inboxScope(fields.scope)) !== trust.scope) return null;
    const revision = inboxTime(fields.revision), now = inboxTime(fields.nowMs);
    return fresh(observed, now) ? { revision, now } : null;
  } catch { return null; }
}

export function createHistoricalObservationRequestSender(raw: RawTextPort, setup?: SendSetup) {
  const trust = pin(setup, 'readCurrent');
  return (context: LiveChoiceContext, memory: PublishedMemoryContext, attempt: SendAttempt, evidence?: unknown, receipt?: string): Promise<string> => {
    const original = buildPublishedMemoryLiveChoiceMessages(context, memory, receipt);
    const { requestId, signal, validateBeforeSend } = inboxRecord(attempt, ['requestId', 'signal', 'validateBeforeSend']) as SendAttempt;
    const baseline = () => raw.generate({ requestId, signal, messages: original, validateBeforeSend });
    if (!trust || typeof evidence !== 'string' || typeof requestId !== 'string' || typeof validateBeforeSend !== 'function' || types.isProxy(validateBeforeSend)) return baseline();
    const selected = selection(original, evidence, trust);
    if (!selected) return baseline();
    const binding = current(trust, requestId, evidence, selected.observed);
    if (!binding) return baseline();
    return raw.generate({ requestId, signal, messages: selected.messages, validateBeforeSend: () => {
      const allowed = validateBeforeSend();
      if (allowed !== true) return allowed;
      const live = current(trust, requestId, evidence, selected.observed);
      return live !== null && live.revision === binding.revision && live.now >= binding.now;
    } });
  };
}
