import { createHash } from 'node:crypto';
import type { DecisionOption } from './cognitive-decision-codec.ts';
import type { DecisionModulation } from './cognitive-decision-policy.ts';
import { liveAffectModulation, LIVE_AFFECT_LIMITS, LIVE_AFFECT_NEUTRAL_MODULATION } from './affect-live-state.ts';
import type { LiveAffectEvent, LiveAffectFallbackReason } from './affect-live-state.ts';

/** Learned live affect state, format affect-live-n1: forward pass, readout and fallback order.
 *
 * An event-driven GRU. Between events every hidden unit decays toward zero with its own learned time constant.
 * Three heads predict, as probabilities: speech addressed to her within the next 30 s; her speech being
 * interrupted if she speaks within the next 30 s; her next output or deliberate recall failing. Training is
 * self-supervised prediction of those observations; there is no reward here and no label of feeling.
 *
 * The readout is fixed, not learned. With b a head's bias and a the part of its logit that comes from the
 * state, the excess is 0 when a <= 0 and sigmoid(b + a) * (1 - exp(-a)) when a > 0. That equals
 * (p - rest) / (1 - rest) with p = sigmoid(b + a) and rest = sigmoid(b), and stays exact when a large bias
 * rounds both probabilities to 1. The excess goes through the same mapping as the hand-set baseline
 * (liveAffectModulation), so every number stays on its own side of 0.5 within 0.2, and an explicit limit also
 * keeps each step within 0.2.
 *
 * Decay alone does not promise a recovery time: a unit may hold for half an hour, and the excess can rise
 * again in silence when units with opposite output weights decay at different speeds. So the readout carries
 * a designed cap, not a learned ability: full for `holdMs` after the last event that was not her own speech,
 * then falling in a straight line to zero at `quietMs`. It depends on that elapsed time only, never on how
 * often the state is read, and it leaves the three predictions untouched.
 *
 * How long an excess stays near its ceiling is not judged here, for the same reason as in the hand-set
 * baseline: it belongs to the offline acceptance on fixed streams.
 *
 * No training, clock, timer or I/O. Loading weights can throw; given loaded weights and a session made here,
 * read, settle and fail never throw. Only a fault switches the network off: a number that is not finite or is
 * out of range, or an event, time or round that cannot be used. It then stays off for the rest of its session
 * and the choice uses neutral numbers.
 *
 * What the network does to the choice is counted and never judged here. Staying quiet is one of her choices,
 * not a fault: rounds in a row turned quiet, and rounds in a row turned active, are kept for the record and
 * switch nothing off. */
export const LIVE_NETWORK_FORMAT = 'affect-live-n1';
export const LIVE_NETWORK_KINDS = Object.freeze(['addressed', 'partner_arousal', 'startle', 'interrupted', 'failed', 'not_found', 'own_speech'] as const);
export const LIVE_NETWORK_VALUES = Object.freeze(['arousal', 'loud', 'pitchMove', 'rate', 'overlap', 'turnEnd'] as const);
/** `inputs` = 7 kinds + 6 values + 6 masks + 1 gap. `selfGain` attenuates her own completed speech, as the feature contract does.
 * `holdMs` and `quietMs` shape the readout's cap in silence. */
export const LIVE_NETWORK_LIMITS = Object.freeze({ inputs: 20, outputs: 3, hiddenMax: 64, tauMinMs: 5_000, tauMaxMs: 1_800_000,
  selfGain: 0.1, gapScaleS: 3600, overlapMaxS: 5, zMax: 3, holdMs: 120_000, quietMs: 600_000 });

type Kind = typeof LIVE_NETWORK_KINDS[number];
type ValueName = typeof LIVE_NETWORK_VALUES[number];
/** `arousal` and `turnEnd` are in [0, 1]; `loud`, `pitchMove` and `rate` are z-scores; `overlap` is in seconds. */
export type LiveNetworkEvent = Readonly<{ kind: Kind; tMs: number; values?: Readonly<Partial<Record<ValueName, number>>> }>;
export type LiveNetworkWeights = Readonly<{ format: typeof LIVE_NETWORK_FORMAT; hidden: number; sha256: string;
  /** The three predictions with the state at rest. */
  rest: readonly number[] }>;
export type LiveNetworkSession = Readonly<{
  hidden: readonly number[]; atMs: number;
  /** The time of the last event, for the gap input; the session start before any event. */
  lastEventMs: number;
  /** The time of the last event that was not her own speech, for the cap in silence; the session start before any. */
  lastExternalMs: number;
  predictions: readonly number[];
  /** How far each prediction stands above rest, 0 to 1, before the cap in silence. */
  excessRaw: readonly number[];
  /** The excess the modulation uses, after the cap: arousal, pressure, doubt. */
  excess: readonly number[];
  modulation: DecisionModulation;
  mode: 'live' | 'fallback';
  /** Set by a fault only; this module never gives the reason 'quiet-streak'. */
  fallback: Readonly<{ reason: LiveAffectFallbackReason; sinceMs: number }> | null;
  /** Rounds in a row in which the choice was REST or SILENT and the neutral choice was neither. A record, not a trigger. */
  quietStreak: number;
  /** Rounds in a row in which the neutral choice was REST or SILENT and the choice was neither. A record, not a trigger. */
  activeStreak: number;
}>;

type Tensors = Readonly<{ H: number; wih: Float64Array; whh: Float64Array; bih: Float64Array; bhh: Float64Array; tauMs: Float64Array;
  wout: Float64Array; bout: Float64Array }>;
const loaded = new WeakMap<LiveNetworkWeights, Tensors>();
const QUIET: readonly DecisionOption[] = ['REST', 'SILENT'];
const OPTIONS: readonly DecisionOption[] = ['THINK', 'RECALL', 'SPEAK', 'ASK', 'ACT', 'REST', 'SILENT'];
const sigmoid = (value: number) => value >= 0 ? 1 / (1 + Math.exp(-value)) : Math.exp(value) / (1 + Math.exp(value));
const time = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0;
const within = (value: unknown, low: number, high: number): value is number => typeof value === 'number' && value >= low && value <= high;
function refuse(): never { throw new Error('LIVE_NETWORK_INPUT'); }

/** Raw little-endian f32 in this order: weight_ih(3H,20), weight_hh(3H,H), bias_ih(3H), bias_hh(3H), tau_ms(H),
 * weight_out(3,H), bias_out(3). Gate order r, z, n as in PyTorch's GRUCell. A digest proves byte identity only. */
export function loadLiveNetwork(manifest: unknown, bytes: Uint8Array, expectedSha256: string): LiveNetworkWeights {
  if (manifest === null || typeof manifest !== 'object' || !(bytes instanceof Uint8Array)) refuse();
  const m = manifest as Record<string, unknown>, { inputs, outputs, hiddenMax, tauMinMs, tauMaxMs } = LIVE_NETWORK_LIMITS;
  if (Object.keys(m).sort().join() !== 'format,hidden,inputs,weightsSha256' || m.format !== LIVE_NETWORK_FORMAT || m.inputs !== inputs
    || !Number.isInteger(m.hidden) || (m.hidden as number) < 1 || (m.hidden as number) > hiddenMax
    || typeof expectedSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(expectedSha256) || m.weightsSha256 !== expectedSha256) refuse();
  const H = m.hidden as number, sizes = [3 * H * inputs, 3 * H * H, 3 * H, 3 * H, H, outputs * H, outputs];
  if (bytes.byteLength !== 4 * sizes.reduce((sum, size) => sum + size, 0)
    || createHash('sha256').update(bytes).digest('hex') !== expectedSha256) refuse();
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 0;
  const [wih, whh, bih, bhh, tauMs, wout, bout] = sizes.map(size => {
    const tensor = new Float64Array(size);
    for (let i = 0; i < size; i++, offset += 4) { tensor[i] = view.getFloat32(offset, true); if (!Number.isFinite(tensor[i]!)) refuse(); }
    return tensor;
  }) as [Float64Array, Float64Array, Float64Array, Float64Array, Float64Array, Float64Array, Float64Array];
  if (!tauMs.every(tau => tau >= tauMinMs && tau <= tauMaxMs)) refuse();
  const weights: LiveNetworkWeights = Object.freeze({ format: LIVE_NETWORK_FORMAT, hidden: H, sha256: expectedSha256,
    rest: Object.freeze(Array.from(bout, sigmoid)) });
  loaded.set(weights, Object.freeze({ H, wih, whh, bih, bhh, tauMs, wout, bout }));
  return weights;
}

/** The 20 inputs for one event, or null when the event cannot be used. */
export function encodeLiveNetworkEvent(event: LiveNetworkEvent, gapMs: number): Float64Array | null {
  const kind = LIVE_NETWORK_KINDS.indexOf(event.kind), { selfGain, gapScaleS, overlapMaxS, zMax } = LIVE_NETWORK_LIMITS;
  if (kind < 0) return null;
  const x = new Float64Array(LIVE_NETWORK_LIMITS.inputs), values = event.values ?? {};
  if (values === null || typeof values !== 'object') return null;
  x[kind] = event.kind === 'own_speech' ? selfGain : 1;
  for (const [i, name] of LIVE_NETWORK_VALUES.entries()) {
    const value = values[name];
    if (value === undefined) continue;
    if (typeof value !== 'number' || !Number.isFinite(value)) return null;
    if (name === 'arousal' || name === 'turnEnd') { if (!within(value, 0, 1)) return null; x[7 + i] = value; }
    else if (name === 'overlap') { if (value < 0) return null; x[7 + i] = Math.min(value, overlapMaxS) / overlapMaxS; }
    else x[7 + i] = Math.max(-zMax, Math.min(zMax, value)) / zMax;
    x[13 + i] = 1;
  }
  if (event.kind === 'partner_arousal' && values.arousal === undefined) return null;
  x[19] = Math.min(1, Math.log1p(gapMs / 1000) / Math.log1p(gapScaleS));
  return x;
}
function decay(t: Tensors, h: Float64Array, elapsedMs: number): void {
  for (let i = 0; i < t.H; i++) h[i] = h[i]! * Math.exp(-elapsedMs / t.tauMs[i]!);
}
function step(t: Tensors, h: Float64Array, x: Float64Array): Float64Array {
  const { H } = t, n = LIVE_NETWORK_LIMITS.inputs, next = new Float64Array(H);
  const gate = (row: number, hiddenScale = 1) => {
    let input = t.bih[row]!, recurrent = t.bhh[row]!;
    for (let j = 0; j < n; j++) input += t.wih[row * n + j]! * x[j]!;
    for (let k = 0; k < H; k++) recurrent += t.whh[row * H + k]! * h[k]!;
    return input + hiddenScale * recurrent;
  };
  for (let i = 0; i < H; i++) {
    const r = sigmoid(gate(i)), z = sigmoid(gate(H + i)), candidate = Math.tanh(gate(2 * H + i, r));
    next[i] = (1 - z) * candidate + z * h[i]!;
  }
  return next;
}
/** The three predictions and their excess over rest. The state's part of each logit is summed apart from the bias. */
function heads(t: Tensors, h: Float64Array): { predictions: number[]; excessRaw: number[] } {
  const predictions: number[] = [], excessRaw: number[] = [];
  for (let k = 0; k < LIVE_NETWORK_LIMITS.outputs; k++) {
    let a = 0;
    for (let i = 0; i < t.H; i++) a += t.wout[k * t.H + i]! * h[i]!;
    const p = sigmoid(t.bout[k]! + a);
    predictions.push(p); excessRaw.push(a > 0 ? p * -Math.expm1(-a) : 0);
  }
  return { predictions, excessRaw };
}
/** The readout's cap after `quietMs` without an event other than her own speech. */
function cap(quietMs: number): number {
  const { holdMs, quietMs: endMs } = LIVE_NETWORK_LIMITS;
  return quietMs <= holdMs ? 1 : quietMs >= endMs ? 0 : (endMs - quietMs) / (endMs - holdMs);
}

export function startLiveNetwork(weights: LiveNetworkWeights, atMs: number): LiveNetworkSession {
  const t = loaded.get(weights);
  if (t === undefined || !time(atMs)) refuse();
  return Object.freeze({ hidden: Object.freeze(Array.from({ length: t.H }, () => 0)), atMs, lastEventMs: atMs, lastExternalMs: atMs,
    predictions: weights.rest, excessRaw: Object.freeze([0, 0, 0]), excess: Object.freeze([0, 0, 0]),
    modulation: LIVE_AFFECT_NEUTRAL_MODULATION, mode: 'live', fallback: null, quietStreak: 0, activeStreak: 0 });
}
function toFallback(session: LiveNetworkSession, reason: LiveAffectFallbackReason, atMs: number): LiveNetworkSession {
  return Object.freeze({ ...session, atMs, modulation: LIVE_AFFECT_NEUTRAL_MODULATION, mode: 'fallback', fallback: Object.freeze({ reason, sinceMs: atMs }) });
}
/** For the caller's catch block. */
export function failLiveNetwork(session: LiveNetworkSession, atMs: number): LiveNetworkSession {
  return session.mode === 'fallback' ? session : toFallback(session, 'numeric', time(atMs) ? Math.max(atMs, session.atMs) : session.atMs);
}

/** Before the choice: takes the events since the last read in time order and gives the modulation for this choice. */
export function readLiveNetwork(weights: LiveNetworkWeights, session: LiveNetworkSession, toMs: number,
  events: readonly LiveNetworkEvent[]): Readonly<{ session: LiveNetworkSession; modulation: DecisionModulation }> {
  const out = (next: LiveNetworkSession) => Object.freeze({ session: next, modulation: next.modulation });
  if (session.mode === 'fallback') return out(time(toMs) && toMs >= session.atMs ? Object.freeze({ ...session, atMs: toMs }) : session);
  const t = loaded.get(weights);
  if (t === undefined || t.H !== session.hidden.length || !time(toMs) || toMs < session.atMs
    || !Array.isArray(events) || events.length > LIVE_AFFECT_LIMITS.events) return out(failLiveNetwork(session, session.atMs));
  let h: Float64Array = Float64Array.from(session.hidden), at = session.atMs, { lastEventMs, lastExternalMs } = session;
  for (const event of events) {
    if (event === null || typeof event !== 'object' || !time(event.tMs) || event.tMs < at || event.tMs > toMs) return out(toFallback(session, 'numeric', toMs));
    const x = encodeLiveNetworkEvent(event, event.tMs - lastEventMs);
    if (x === null) return out(toFallback(session, 'numeric', toMs));
    decay(t, h, event.tMs - at);
    h = step(t, h, x); at = lastEventMs = event.tMs;
    if (event.kind !== 'own_speech') lastExternalMs = event.tMs;
  }
  decay(t, h, toMs - at);
  const { predictions, excessRaw } = heads(t, h), ceiling = cap(toMs - lastExternalMs);
  const excess = excessRaw.map(d => Math.min(d, ceiling));
  if (![...h, ...predictions, ...excessRaw].every(Number.isFinite) || !excessRaw.every(d => d >= 0 && d <= 1)) return out(toFallback(session, 'numeric', toMs));
  const target = liveAffectModulation({ arousal: excess[0]!, pressure: excess[1]!, doubt: excess[2]! }), limit = LIVE_AFFECT_LIMITS.excursion;
  // The explicit step limit. The one-sided readout already keeps each step within it.
  const modulation = Object.freeze(Object.fromEntries((Object.keys(target) as (keyof DecisionModulation)[]).map(key =>
    [key, session.modulation[key] + Math.max(-limit, Math.min(limit, target[key] - session.modulation[key]))])) as Record<keyof DecisionModulation, number>);
  return out(Object.freeze({ ...session, hidden: Object.freeze(Array.from(h)), atMs: toMs, lastEventMs, lastExternalMs,
    predictions: Object.freeze(predictions), excessRaw: Object.freeze(excessRaw), excess: Object.freeze(excess), modulation }));
}

/** After the choice: counts what the network did to it, and switches nothing off. A round turned quiet extends
 * `quietStreak`, a round turned active extends `activeStreak`, and any other round with a choice ends both. A round
 * without a choice leaves both as they are. Only a round that cannot be used is a fault. */
export function settleLiveNetwork(session: LiveNetworkSession, round: Readonly<{ neutralChoice: DecisionOption | null;
  choice: DecisionOption | null }>): LiveNetworkSession {
  if (session.mode === 'fallback') return session;
  const known = (value: unknown) => value === null || OPTIONS.includes(value as DecisionOption);
  if (round === null || typeof round !== 'object' || !known(round.neutralChoice) || !known(round.choice)
    || (round.neutralChoice === null) !== (round.choice === null)) return toFallback(session, 'numeric', session.atMs);
  if (round.choice === null || round.neutralChoice === null) return session;
  const neutralQuiet = QUIET.includes(round.neutralChoice), quiet = QUIET.includes(round.choice);
  return Object.freeze({ ...session, quietStreak: !neutralQuiet && quiet ? session.quietStreak + 1 : 0,
    activeStreak: neutralQuiet && !quiet ? session.activeStreak + 1 : 0 });
}

/** The same events for an offline hand-set comparator. Her own completed speech is not one of its events. */
export function toBaselineEvents(events: readonly LiveNetworkEvent[]): readonly LiveAffectEvent[] {
  const result: LiveAffectEvent[] = [];
  for (const event of events) {
    if (event.kind === 'own_speech') continue;
    if (event.kind === 'partner_arousal') { result.push({ kind: 'partner_arousal', tMs: event.tMs, value: event.values?.arousal as number }); continue; }
    result.push({ kind: event.kind, tMs: event.tMs });
    if (event.kind === 'addressed' && event.values?.arousal !== undefined) result.push({ kind: 'partner_arousal', tMs: event.tMs, value: event.values.arousal });
  }
  return Object.freeze(result);
}

/** What the choice uses: the network while it is live, else neutral numbers. The hand-set baseline never takes
 * over. It can be evaluated offline on the same events as a comparison. */
export function chooseLiveAffect(network: LiveNetworkSession | null): Readonly<{ source: 'network' | 'neutral'; modulation: DecisionModulation }> {
  if (network !== null && network.mode === 'live') return Object.freeze({ source: 'network', modulation: network.modulation });
  return Object.freeze({ source: 'neutral', modulation: LIVE_AFFECT_NEUTRAL_MODULATION });
}
