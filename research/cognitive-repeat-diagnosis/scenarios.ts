import { createHash } from 'node:crypto';
import type { RawTextMessage } from '../../src/raw-text-http.ts';

export type ScenarioId = 'receipt-before-next' | 'receipt-after-next-snapshot' | 'mixed-window-12'
  | 'fixed-playback-before-next' | 'fixed-playback-after-next';
export type SyntheticRound = Readonly<{ heard: string; say: string | null }>;
export type RepeatScenario = Readonly<{
  id: ScenarioId; rounds: readonly SyntheticRound[];
  firstPlayback: 'after-output' | 'after-next-snapshot';
  /** Only the explicit receipt-timing fixtures separate physical end from arrival. */
  fixedPlaybackSeconds?: .25;
}>;
export const REPEATED_SAY = 'Synthetic acknowledgement.';
export const WINDOW_SENTINEL = 'Synthetic first answer: amber kite.';
const prompts = Object.freeze([
  'Synthetic turn one: describe a blue triangle.',
  'Synthetic turn two: count three paper circles.',
  'Synthetic turn three: choose a name for a toy boat.',
  'Synthetic turn four: explain a red square.',
]);
export const REPEAT_SCENARIOS: readonly RepeatScenario[] = Object.freeze([
  Object.freeze({ id: 'receipt-before-next' as const, firstPlayback: 'after-output' as const,
    rounds: Object.freeze(prompts.map(heard => Object.freeze({ heard, say: REPEATED_SAY }))) }),
  Object.freeze({ id: 'receipt-after-next-snapshot' as const, firstPlayback: 'after-next-snapshot' as const,
    rounds: Object.freeze(prompts.map(heard => Object.freeze({ heard, say: REPEATED_SAY }))) }),
  Object.freeze({ id: 'mixed-window-12' as const, firstPlayback: 'after-output' as const,
    rounds: Object.freeze(Array.from({ length: 9 }, (_, i) => Object.freeze({
      heard: 'Synthetic window input ' + i + ': identify paper token ' + i + '.',
      say: i === 0 ? WINDOW_SENTINEL : REPEATED_SAY,
    }))) }),
]);
const timingRounds: readonly SyntheticRound[] = Object.freeze([
  Object.freeze({ heard: 'Synthetic timing input one: identify marker A.', say: 'AMBER-A' }),
  Object.freeze({ heard: 'Synthetic timing input two: identify marker B.', say: 'AMBER-B' }),
  Object.freeze({ heard: 'Synthetic timing input three: wait silently.', say: null }),
]);
/** Kept out of the original default suite: exactly two SAY actions and a final native SILENT cut. */
export const RECEIPT_TIMING_SCENARIOS: readonly RepeatScenario[] = Object.freeze([
  Object.freeze({ id: 'fixed-playback-before-next' as const, firstPlayback: 'after-output' as const,
    fixedPlaybackSeconds: .25 as const, rounds: timingRounds }),
  Object.freeze({ id: 'fixed-playback-after-next' as const, firstPlayback: 'after-next-snapshot' as const,
    fixedPlaybackSeconds: .25 as const, rounds: timingRounds }),
]);
export const PAIR_DECODE = Object.freeze({
  seed: 1701, temperature: 0, top_p: 1, max_tokens: 512,
  chat_template_kwargs: Object.freeze({ enable_thinking: false, medium_effort: false }),
});
export type JsonObject = Record<string, unknown>;
export function object(value: unknown): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) throw new Error('EXPECTED_OBJECT');
  return value as JsonObject;
}
export function cloneJson<T>(value: T): T { return JSON.parse(JSON.stringify(value)) as T; }
export function sha256(value: string | Uint8Array): string { return createHash('sha256').update(value).digest('hex'); }
export function parseRequest(text: string): JsonObject {
  const request = object(JSON.parse(text));
  requestMessages(request); return request;
}
export function requestMessages(request: JsonObject): readonly RawTextMessage[] {
  if (!Array.isArray(request.messages)) throw new Error('REQUEST_MESSAGES');
  return request.messages.map(value => {
    const message = object(value);
    if ((message.role !== 'system' && message.role !== 'user') || typeof message.content !== 'string')
      throw new Error('SYNTHETIC_TEXT_MESSAGES_ONLY');
    return Object.freeze({ role: message.role, content: message.content });
  });
}
export type PerceptionProjection = Readonly<{ index: number; now: JsonObject; earlier: readonly JsonObject[] }>;
/** Recognize the actual standalone perception message, never parse embedded heard text. */
export function perceptionProjection(messages: readonly RawTextMessage[]): PerceptionProjection {
  const found: PerceptionProjection[] = [];
  messages.forEach((message, index) => {
    if (typeof message.content !== 'string' || !message.content.startsWith('{')) return;
    let value: unknown;
    try { value = JSON.parse(message.content); } catch { return; }
    if (value === null || typeof value !== 'object' || Array.isArray(value)) return;
    const record = object(value);
    if (!Object.hasOwn(record, 'now') || !Object.hasOwn(record, 'earlier')) return;
    if (message.role !== 'user' || Object.keys(record).length !== 2 || !Array.isArray(record.earlier))
      throw new Error('PERCEPTION_SHAPE_CHANGED');
    found.push({ index, now: object(record.now), earlier: record.earlier.map(object) });
  });
  if (found.length !== 1) throw new Error('ONE_NATIVE_PERCEPTION_MESSAGE_REQUIRED');
  return found[0]!;
}
export type Omission = Readonly<{
  messages: readonly RawTextMessage[];
  removed: readonly Readonly<{ section: 'now.your_output' | 'earlier'; index: number; entry: JsonObject }>[];
}>;
/** Offline diagnostic intervention only; no native history, cut, receipt or policy is changed. */
export function omitYouSaidForDiagnosis(messages: readonly RawTextMessage[]): Omission {
  const view = perceptionProjection(messages), now = cloneJson(view.now);
  const removed: Array<{ section: 'now.your_output' | 'earlier'; index: number; entry: JsonObject }> = [];
  const keep = (rows: readonly JsonObject[], section: 'now.your_output' | 'earlier') =>
    rows.filter((entry, index) => {
      if (!Object.hasOwn(entry, 'you_said')) return true;
      removed.push({ section, index, entry: cloneJson(entry) }); return false;
    });
  if (Object.hasOwn(now, 'your_output')) {
    if (!Array.isArray(now.your_output)) throw new Error('OUTPUT_ROWS');
    const outputs = keep(now.your_output.map(object), 'now.your_output');
    if (outputs.length) now.your_output = outputs; else delete now.your_output;
  }
  const earlier = keep(view.earlier, 'earlier');
  if (!removed.length) return { messages: cloneJson(messages), removed };
  return { messages: messages.map<RawTextMessage>((message, index) => index === view.index
    ? { role: 'user', content: JSON.stringify({ now, earlier }) } : cloneJson(message)), removed };
}
export function pairedRequests(request: JsonObject) {
  if (request.max_tokens !== PAIR_DECODE.max_tokens || request.temperature !== PAIR_DECODE.temperature
    || request.top_p !== PAIR_DECODE.top_p
    || JSON.stringify(request.chat_template_kwargs) !== JSON.stringify(PAIR_DECODE.chat_template_kwargs))
    throw new Error('PAIRED_DECODE_MISMATCH');
  const messages = requestMessages(request), omitted = omitYouSaidForDiagnosis(messages);
  const current: JsonObject = { ...cloneJson(request), seed: PAIR_DECODE.seed };
  const omission: JsonObject = { ...cloneJson(current), messages: omitted.messages };
  return {
    diagnosticOnly: true,
    design: 'same-captured-history-single-request-intervention' as const,
    modelBinding: 'UNBOUND_REAL_MODEL_AND_RUNTIME' as const,
    seedAddition: 'prospective paired requests only; original native request is retained unchanged' as const,
    currentHistory: current,
    omitYouSaid: omission,
    removed: omitted.removed,
  };
}
