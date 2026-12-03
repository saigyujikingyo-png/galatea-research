/**
 * Chat HTTPS session and volatile inbox request listener for the frozen client API v1.
 *
 * createChatHttpService returns {handler, owner}. handler is a native HTTPS request listener; owner is a
 * local closure capability, never an HTTP route. This module never listens, reads certificates/config,
 * serves static files, persists, restores, logs request material or pulls a subject. Inbox records are
 * RAM-only temporary transport acceptance: no durable delivery and no cross-boot exactly-once claim.
 *
 * Sanitized ChatHttpServiceError codes (message === code, never input material):
 * - INVALID_BOOTSTRAP: construction with an invalid publicOrigin, sender, channel or clock.
 * - SERVICE_CLOSED: issuePairingCode after close().
 * - CLOCK_FAILED: issuePairingCode after a nonfinite/negative/backward/throwing monotonic reading; the
 *   instance is then permanently closed (HTTP answers 503 UNAVAILABLE).
 * - ISSUE_FENCED: revokeSessions() ran reentrantly from the clock during issuePairingCode; nothing issued.
 * revokeSessions() and close() never throw; close() is idempotent and permanent.
 *
 * Live text transport (LIVE_TEXT_TRANSPORT_PROTOTYPE): owner.bindLive (non-enumerable, once per service) returns
 * a privileged local port; /api/live/* adds one bounded SSE downlink, a separate RAM live mailbox, metadata-only
 * receipts and client-app ACKs. Every live effect first consults the host's synchronous readCurrent; nothing
 * authorizes by default. UNKNOWN/ACK facts describe transport, never human reading, TA intent or a Store record.
 * - INVALID_INPUT, LIVE_ALREADY_BOUND, LIVE_CLOSED, LIVE_UNAVAILABLE, LIVE_AUTHORITY_DENIED: live port codes.
 *
 * Deployment requirement: the hosting HTTPS server's header, request and socket limits/timeouts are not
 * enforced by this listener alone.
 */
import { AsyncLocalStorage } from 'node:async_hooks';
import { createHash, randomBytes, randomUUID, timingSafeEqual } from 'node:crypto';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { TLSSocket } from 'node:tls';
import { isProxy } from 'node:util/types';
import { CHAT_LIVE_LIMITS, decodeLiveBind, decodeLiveOffer, judgeLiveAuthority, liveBindingKey } from './chat-live-transport.ts';
import type { LiveBindOptions, LiveBinding, LiveInputVolatile, LiveNotSentCode, LiveOfferResult, LivePhase, LivePort,
  LiveReadCurrent, LiveVerdict, LocalDeliveryResult } from './chat-live-transport.ts';
import type { Clock } from './store.ts';
import { passiveTimeReader, processClock } from './passive-time.ts';

export const CHAT_SESSION_COOKIE = '__Host-galatea_session';
export const CHAT_HTTP_LIMITS = Object.freeze({
  sessions: 64, anonymousTtlMs: 300_000, authenticatedTtlMs: 1_800_000, pairingTtlMs: 300_000,
  bodyBytes: 32_768, bodyDeadlineMs: 5_000, bodyReaders: 16,
  mailboxOperations: 64, mailboxBytes: 1_048_576, textUnits: 4_096, textBytes: 16_384, pairingCodeUnits: 128,
});

export type ChatParty = { id: string; displayName: string };
export type ChatInputReference = Readonly<{ transport: 'inbox' | 'live'; serverEpoch: string; roomEpoch: string | null;
  sessionRef: string; clientMessageId: string; messageId: string }>;
export type ChatReceivedMetadata = Readonly<{ reference: ChatInputReference; sender: Readonly<ChatParty>;
  channel: Readonly<ChatParty>; acceptedAt: number }>;
export type ChatReceivedInput = ChatReceivedMetadata & Readonly<{ text: string }>;
export type ChatHttpServiceOptions = { publicOrigin: string; sender: ChatParty; channel: ChatParty; clock?: Clock };
export type ChatHttpOwner = {
  issuePairingCode(): { code: string; validForMs: number };
  revokeSessions(): void;
  close(): void;
  /** Once per service lifetime; never reachable from HTTP. */
  bindLive(options: LiveBindOptions): LivePort;
};
export type ChatHttpInboxOwner = ChatHttpOwner & {
  receivedInputs(): readonly ChatReceivedMetadata[];
  transferInput(reference: ChatInputReference): ChatReceivedInput | null;
};
export type ChatHttpService = { handler: (req: IncomingMessage, res: ServerResponse) => void; owner: ChatHttpOwner };
export type ChatHttpInboxService = ChatHttpService & { owner: ChatHttpInboxOwner };
export type ChatHttpServiceErrorCode = 'INVALID_BOOTSTRAP' | 'SERVICE_CLOSED' | 'CLOCK_FAILED' | 'ISSUE_FENCED'
  | 'INVALID_INPUT' | 'LIVE_ALREADY_BOUND' | 'LIVE_CLOSED' | 'LIVE_UNAVAILABLE' | 'LIVE_AUTHORITY_DENIED';
export type { LiveBindOptions, LiveBinding, LiveInputVolatile, LiveOfferResult, LivePhase, LivePort, LocalDeliveryResult };
export class ChatHttpServiceError extends Error {
  readonly code: ChatHttpServiceErrorCode;
  constructor(code: ChatHttpServiceErrorCode) { super(code); this.name = 'ChatHttpServiceError'; this.code = code; }
}

type WireCode = 'INVALID_REQUEST' | 'UNAUTHENTICATED' | 'PAIRING_DENIED' | 'CSRF_DENIED' | 'ROUTE_DENIED'
  | 'EPOCH_CHANGED' | 'IDEMPOTENCY_CONFLICT' | 'ALREADY_AUTHENTICATED' | 'CAPACITY' | 'UNAVAILABLE';
const STATUS: Readonly<Record<WireCode, number>> = {
  INVALID_REQUEST: 400, UNAUTHENTICATED: 401, PAIRING_DENIED: 401, CSRF_DENIED: 403, ROUTE_DENIED: 403,
  EPOCH_CHANGED: 409, IDEMPOTENCY_CONFLICT: 409, ALREADY_AUTHENTICATED: 409, CAPACITY: 429, UNAVAILABLE: 503,
};
type Session = { readonly key: string; readonly csrf: string; readonly state: 'anonymous' | 'authenticated';
  readonly provenance: string;
  readonly expiresAt: number; readonly generation: number; live: boolean };
type Accepted = Readonly<{ version: 1; serverEpoch: string; clientMessageId: string; kind: 'ACCEPTED_VOLATILE';
  messageId: string; acceptedAt: number }>;
type Route = { kind: 'session' | 'pair' | 'logout' | 'inbox' }
  | { kind: 'receipt'; clientMessageId: string; requestServerEpoch: string };
type Letter = { serverEpoch: string; clientMessageId: string; text: string };
type LiveWireCode = WireCode | 'LIVE_BUSY' | 'LIVE_STALE';
const LIVE_STATUS: Readonly<Record<LiveWireCode, number>> = { ...STATUS, LIVE_BUSY: 409, LIVE_STALE: 409 };
type LiveRoute = { kind: 'events'; requestServerEpoch: string } | { kind: 'messages' | 'acks' }
  | { kind: 'receipt'; clientMessageId: string; requestServerEpoch: string; requestRoomEpoch: string };
type LiveAccepted = Readonly<{ version: 1; serverEpoch: string; roomEpoch: string; clientMessageId: string;
  kind: 'ACCEPTED_VOLATILE'; messageId: string; acceptedAt: number }>;
/** The live mailbox record itself is the take order: no queue mirror, and taking never refunds capacity. */
type RetainedInput = { readonly text: string; readonly receipt: Accepted; readonly sessionRef: string; taken: boolean };
type LiveInput = RetainedInput & { readonly receipt: LiveAccepted };
/** A dispatch attempt bound to its stream, original session and ackNonce digest; UNKNOWN until a matching ACK. */
type LiveOutput = { readonly text: string; readonly streamId: string; readonly stream: LiveStream; readonly session: Session; readonly nonce: Buffer;
  result: LocalDeliveryResult };
type Timer = ReturnType<typeof setTimeout>;
type LiveStream = { readonly id: string; readonly session: Session; readonly res: ServerResponse;
  readonly expiresAt: number; open: boolean; blocked: boolean; beat: Timer | null; lifetime: Timer | null;
  drain: Timer | null; readonly onClose: () => void; readonly onDrain: () => void };
type LiveState = { readonly binding: LiveBinding; readonly key: string; readonly readCurrent: LiveReadCurrent;
  closed: boolean; stream: LiveStream | null; readonly inputs: Map<string, LiveInput>; inputBytes: number;
  readonly outputs: Map<string, LiveOutput>; outputBytes: number };
type LiveStep = { verdict: LiveVerdict; fence: number; wallAt: number | null; now: number | null };

type PortControl = (action: 'close' | 'fence') => void;
// Private Host/service seam, not a public LivePort or request/config hook. The Body caller supplies
// only its captured native owner/passive-clock closure; it must never call user code or abort.
type TimedHostOffer = (input: Parameters<LivePort['offerPublicText']>[0], bodyTail?: () => boolean) => LiveOfferResult;
type BindingAttempt = { anchored: boolean; listener: ChatHttpService | undefined; issued: PortControl | null; open: boolean };
type PortEpisode = { service: ChatHttpService; reader: LiveReadCurrent; attempt: BindingAttempt | null; current(): boolean;
  captureCurrent(): () => boolean; timedOffer: TimedHostOffer;
  retainedOutput(operationId: string, text: string): (() => boolean) | null };
const portMethods = ['binding', 'takeInput', 'offerPublicText', 'receipt', 'fence', 'close'] as const;
const portEpisodes = new WeakMap<object, PortEpisode>();
const listenerServices = new WeakMap<object, ChatHttpService>();
const managedReaders = new WeakMap<LiveReadCurrent, BindingAttempt>();
// The scope authorizes synchronous allocation, not lifecycle control of a managed room.
const portScope = new AsyncLocalStorage<BindingAttempt>();
/** Bind once. Only a fresh native port from this exact service can attest the episode. A failure
 * never transfers ownership of a pre-existing port (including copied close/fence capabilities). */
export function bindLivePortForHost(service: ChatHttpService | null, reader: LiveReadCurrent, bind: () => LivePort) {
  const handler = service && Object.getOwnPropertyDescriptor(service, 'handler')?.value as unknown;
  const attempt: BindingAttempt = { anchored: service !== null,
    listener: typeof handler === 'function' ? listenerServices.get(handler) : undefined, issued: null, open: true };
  if (attempt.anchored) {
    if (managedReaders.has(reader)) throw new ChatHttpServiceError('INVALID_INPUT');
    managedReaders.set(reader, attempt);
  }
  try {
    const port = portScope.run(attempt, () => { try { return bind(); } finally { attempt.open = false; } });
    if (!port || typeof port !== 'object' || isProxy(port)) throw new ChatHttpServiceError('INVALID_INPUT');
    const native = portEpisodes.get(port);
    if (attempt.anchored && attempt.listener && !attempt.issued) throw new ChatHttpServiceError('INVALID_INPUT');
    for (const key of portMethods) {
      const fn = Object.getOwnPropertyDescriptor(port, key)?.value as unknown;
      const control = typeof fn === 'function' ? portEpisodes.get(fn) : undefined;
      if (control && control.attempt !== attempt) throw new ChatHttpServiceError('INVALID_INPUT');
    }
    if (native && native.attempt !== attempt) throw new ChatHttpServiceError('INVALID_INPUT');
    // An observer may receive its issued port; only the original native service and reader attest receipts.
    const issued = attempt.issued;
    const attested = native?.service === service && native.reader === reader ? native : null;
    return { port, current: attested?.current ?? null, captureCurrent: attested?.captureCurrent ?? null,
      timedOffer: attested?.timedOffer ?? null, retainedOutput: attested?.retainedOutput ?? null,
      control(action: 'close' | 'fence') {
        if (attempt.anchored) issued?.(action); // Never delegate native cleanup to an opaque adapter.
        else portScope.run(attempt, () => port[action]());
      } };
  } catch (error) {
    // Issuance preceded a throwing binder or a rejected result. Close this exact room without
    // touching the returned adapter or restoring the consumed one-shot binding.
    attempt.issued?.('close'); throw error;
  }
}

const LIMITS = CHAT_HTTP_LIMITS;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const SECRET = /^[A-Za-z0-9_-]{43}$/;
const IDENTIFIER = /^[A-Za-z0-9][A-Za-z0-9._:/-]*$/;
const JSON_TYPE = /^application\/json(?:[ \t]*;[ \t]*charset=(?:utf-8|"utf-8"))?$/i;
const RECEIPT_PATH = /^\/api\/inbox\/receipts\/([^/]*)$/;
const RECEIPT_QUERY = /^serverEpoch=([^&]*)$/;
/** Security headers that must appear at most once; Node's parsed headers would silently join or drop repeats. */
const SINGLE_HEADERS = new Set(['host', 'origin', 'cookie', 'x-csrf-token', 'content-type', 'content-length',
  'content-encoding', 'transfer-encoding']);
const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
const systemClock: Clock = Object.freeze({ wall: () => Date.now(), monotonic: processClock });
const LIVE = CHAT_LIVE_LIMITS;
/** Exactly the four live endpoints; every other path keeps the original listener and error shape. */
const LIVE_PATH = /^\/api\/live\/(?:events|messages|acks|receipts\/[^/?#]*)(?:\?|$)/;
const LIVE_RECEIPT_PATH = /^\/api\/live\/receipts\/([^/]*)$/;
const LIVE_RECEIPT_QUERY = /^serverEpoch=([^&]*)&roomEpoch=([^&]*)$/;
const KEEPALIVE = ': keepalive\n\n';
const NONCE_PROBE = 'A'.repeat(43); // same length as secret() and a base64url SHA-256 digest

/** Bootstrap snapshots are validated once; requests can never set sender/channel. */
export function createChatHttpService(options: ChatHttpServiceOptions): ChatHttpInboxService {
  if (!isRecord(options)) invalid();
  const { origin, host } = originOf(options.publicOrigin);
  const sender = partyOf(options.sender);
  const channel = partyOf(options.channel);
  const clock = clockOf(options.clock);
  const mono = !isProxy(clock) ? Object.getOwnPropertyDescriptor(clock, 'monotonic') : undefined;
  const terminalClock = mono?.configurable === false && mono.writable === false && typeof mono.value === 'function'
    ? passiveTimeReader(mono.value) : null;
  const serverEpoch = randomUUID();
  const sessions = new Map<string, Session>();
  const mailbox = new Map<string, RetainedInput>();
  let mailboxBytes = 2; // serialized as one JSON array: '[' + records joined by ',' + ']'
  let pairing: { digest: Buffer; expiresAt: number } | null = null;
  let generation = 0;
  let lastMonotonic = 0;
  let readers = 0;
  let closed = false;
  let clockFailed = false;
  let live: LiveState | null = null;
  /** Bumped by every stream/port fence and by any reentrant live effect; checked after each live callback. */
  let liveFence = 0;
  let liveBusy = false;

  const revokeAll = (): void => {
    for (const session of sessions.values()) session.live = false;
    sessions.clear();
    pairing = null;
    generation += 1;
    if (live !== null && live.stream !== null) closeStream(live.stream);
  };
  const shutdown = (): void => { closed = true; revokeAll(); closeLive(); };
  /** Trusted callback that may reentrantly revoke/close; an invalid reading fails the instance closed forever. */
  const monotonic = (): number | null => {
    if (closed) return null;
    let value: unknown;
    try { value = clock.monotonic(); } catch { value = Number.NaN; }
    if (closed) return null;
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value < lastMonotonic) {
      clockFailed = true;
      shutdown();
      return null;
    }
    lastMonotonic = value;
    return value;
  };
  const wall = (): number | null => {
    let value: unknown;
    try { value = clock.wall(); } catch { return null; }
    return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
  };
  const usable = (session: Session, now: number): boolean => session.live && session.generation === generation
    && now < session.expiresAt && sessions.get(session.key) === session;
  const retire = (session: Session): void => {
    session.live = false;
    if (sessions.get(session.key) === session) sessions.delete(session.key);
    if (live !== null && live.stream !== null && live.stream.session === session) closeStream(live.stream);
  };
  const lookup = (token: string | null, now: number): Session | null => {
    const session = token === null ? undefined : sessions.get(sha256(token).toString('base64url'));
    if (session === undefined) return null;
    if (usable(session, now)) return session;
    retire(session);
    return null;
  };
  const mint = (state: Session['state'], now: number): { session: Session; token: string } => {
    const token = secret();
    const session: Session = { key: sha256(token).toString('base64url'), csrf: secret(), provenance: randomUUID(), state, generation, live: true,
      expiresAt: now + (state === 'anonymous' ? LIMITS.anonymousTtlMs : LIMITS.authenticatedTtlMs) };
    sessions.set(session.key, session);
    return { session, token };
  };
  const fail = (res: ServerResponse, code: WireCode): void =>
    sendJson(res, STATUS[code], { version: 1, serverEpoch, error: { code } }, null, true);
  const sessionShape = (session: Session): object => session.state === 'anonymous'
    ? { version: 1, serverEpoch, state: 'anonymous', csrfToken: session.csrf }
    : { version: 1, serverEpoch, state: 'authenticated', csrfToken: session.csrf,
      sender: { id: sender.id, displayName: sender.displayName },
      channel: { id: channel.id, displayName: channel.displayName } };
  const inboxKey = (clientMessageId: string): string =>
    JSON.stringify([serverEpoch, sender.id, channel.id, clientMessageId]);

  const answerSession = (res: ServerResponse, session: Session | null, now: number): void => {
    if (session !== null) return sendJson(res, 200, sessionShape(session), null, false);
    for (const stale of [...sessions.values()]) if (!usable(stale, now)) retire(stale);
    if (sessions.size >= LIMITS.sessions) return fail(res, 'CAPACITY');
    const fresh = mint('anonymous', now);
    sendJson(res, 200, sessionShape(fresh.session), fresh.token, false);
  };
  const answerReceipt = (res: ServerResponse, session: Session | null, clientMessageId: string,
    requestServerEpoch: string): void => {
    if (session === null || session.state !== 'authenticated') return fail(res, 'UNAUTHENTICATED');
    const retained = requestServerEpoch === serverEpoch ? mailbox.get(inboxKey(clientMessageId)) : undefined;
    sendJson(res, 200, retained?.receipt
      ?? { version: 1, serverEpoch, requestServerEpoch, clientMessageId, kind: 'UNKNOWN' }, null, false);
  };

  // Commit steps run synchronously after the final fence: no await or external callback before effects.
  const commitPair = (res: ServerResponse, session: Session, pairingCode: string, now: number): void => {
    if (session.state === 'authenticated') return fail(res, 'ALREADY_AUTHENTICATED');
    const offered = sha256(pairingCode);
    const current = pairing;
    if (current !== null && now >= current.expiresAt) pairing = null;
    if (current === null || now >= current.expiresAt || !timingSafeEqual(offered, current.digest))
      return fail(res, 'PAIRING_DENIED');
    pairing = null;
    retire(session);
    const next = mint('authenticated', now);
    sendJson(res, 200, sessionShape(next.session), next.token, false);
  };
  const commitLogout = (res: ServerResponse, session: Session, now: number): void => {
    retire(session);
    const next = mint('anonymous', now);
    sendJson(res, 200, sessionShape(next.session), next.token, false);
  };
  const commitLetter = (res: ServerResponse, letter: Letter, acceptedAt: number | null, session: Session): void => {
    if (letter.serverEpoch !== serverEpoch) return fail(res, 'EPOCH_CHANGED');
    const key = inboxKey(letter.clientMessageId);
    const prior = mailbox.get(key);
    if (prior !== undefined) return prior.text === letter.text
      ? sendJson(res, 200, prior.receipt, null, false) : fail(res, 'IDEMPOTENCY_CONFLICT');
    if (acceptedAt === null) return fail(res, 'UNAVAILABLE');
    let messageId = randomUUID();
    while (messageId === letter.clientMessageId) messageId = randomUUID();
    const receipt: Accepted = Object.freeze({ version: 1 as const, serverEpoch, clientMessageId: letter.clientMessageId,
      kind: 'ACCEPTED_VOLATILE' as const, messageId, acceptedAt });
    const identity = [serverEpoch, sender.id, channel.id, letter.clientMessageId];
    const bytes = Buffer.byteLength(JSON.stringify({ identity, text: letter.text, receipt }), 'utf8');
    const total = mailboxBytes + bytes + (mailbox.size === 0 ? 0 : 1);
    if (mailbox.size >= LIMITS.mailboxOperations || total > LIMITS.mailboxBytes) return fail(res, 'CAPACITY');
    mailbox.set(key, { text: letter.text, receipt, sessionRef: session.provenance, taken: false });
    mailboxBytes = total;
    // A lost response after this point keeps the record for receipt reconciliation; nothing is rolled back.
    sendJson(res, 202, receipt, null, false);
  };

  // Live transport. Each effect runs its trusted callbacks (readCurrent, then clocks) in one fenced step, then
  // re-checks local state and commits synchronously: no await or external callback after the final check.
  const liveFail = (res: ServerResponse, code: LiveWireCode): void => sendJson(res, LIVE_STATUS[code],
    { version: 1, serverEpoch, roomEpoch: live === null ? null : live.binding.roomEpoch, error: { code } }, null, true);
  const liveInputKey = (state: LiveState, clientMessageId: string): string =>
    JSON.stringify([serverEpoch, state.binding.roomEpoch, sender.id, channel.id, clientMessageId]);
  /** Owned SSE teardown: idempotent; frees the one slot, clears timers/listeners, destroys only this response. */
  const closeStream = (stream: LiveStream): void => {
    if (!stream.open) return;
    stream.open = false;
    liveFence += 1;
    if (live !== null && live.stream === stream) live.stream = null;
    if (stream.beat !== null) clearInterval(stream.beat);
    if (stream.lifetime !== null) clearTimeout(stream.lifetime);
    if (stream.drain !== null) clearTimeout(stream.drain);
    stream.beat = null;
    stream.lifetime = null;
    stream.drain = null;
    stream.res.off('close', stream.onClose).off('drain', stream.onDrain);
    try { stream.res.destroy(); } catch { /* already unusable */ }
  };
  /** Permanent and idempotent; every live record stays retained for receipt reads. */
  const closeLive = (): void => {
    if (live === null) return;
    if (!live.closed) { live.closed = true; liveFence += 1; }
    if (live.stream !== null) closeStream(live.stream);
  };
  /**
   * One live step: readCurrent, then (only when current) the requested clocks. A live effect started while
   * another step is inside its callbacks is reentrant: it bumps the fence, refusing the outer step, and gets
   * null. A permanent verdict closes the port; a temporary verdict or reentry drops this step's owned stream.
   */
  const liveStep = (state: LiveState, phase: LivePhase, clocks: 'none' | 'monotonic' | 'wall-then-monotonic'):
    LiveStep | null => {
    if (liveBusy) { liveFence += 1; return null; }
    liveBusy = true;
    const fence = liveFence;
    const stream = state.stream;
    let verdict: LiveVerdict = 'TEMPORARY';
    let wallAt: number | null = null;
    let now: number | null = null;
    try {
      try {
        const raw: unknown = Reflect.apply(state.readCurrent, undefined, [state.binding, phase]);
        verdict = judgeLiveAuthority(raw, state.binding, state.key);
      } catch { verdict = 'TEMPORARY'; }
      if (verdict === 'CURRENT' && clocks === 'wall-then-monotonic') wallAt = wall();
      if (verdict === 'CURRENT' && clocks !== 'none') now = monotonic();
      // Output authority must be the last callback before the effect. In particular, a
      // service clock may revoke a selected source without changing this transport's fence.
      if (phase === 'OUTPUT' && verdict === 'CURRENT' && now !== null && !closed && !state.closed
        && liveFence === fence && state.stream === stream && stream !== null && stream.open) {
        try {
          verdict = judgeLiveAuthority(Reflect.apply(state.readCurrent, undefined, [state.binding, phase]),
            state.binding, state.key);
        } catch { verdict = 'TEMPORARY'; }
      }
    } finally { liveBusy = false; }
    if (verdict === 'PERMANENT') closeLive();
    else if ((verdict === 'TEMPORARY' || liveFence !== fence) && stream !== null) closeStream(stream);
    return { verdict, fence, wallAt, now };
  };
  /** One frame attempt. A false return blocks every later frame until drain (no rewrite); a throw closes it. */
  const writeFrame = (stream: LiveStream, frame: string): void => {
    const res = stream.res;
    if (!stream.open || stream.blocked) return;
    if (res.destroyed || res.writableEnded) return closeStream(stream);
    let flushed: boolean;
    try { flushed = res.write(frame); } catch { return closeStream(stream); }
    if (flushed || !stream.open) return;
    stream.blocked = true;
    stream.drain = setTimeout(() => closeStream(stream), LIVE.backpressureMs);
  };
  const drained = (stream: LiveStream): void => {
    if (!stream.open || !stream.blocked) return;
    stream.blocked = false;
    if (stream.drain !== null) clearTimeout(stream.drain);
    stream.drain = null;
  };
  /** Native heartbeat: rechecks CONNECT authority, clock, session and lifetime; never queued behind backpressure. */
  const beat = (stream: LiveStream): void => {
    const state = live;
    if (state === null || state.stream !== stream || state.closed || closed) return closeStream(stream);
    const step = liveStep(state, 'CONNECT', 'monotonic');
    const now = step === null ? null : step.now;
    if (step === null || step.verdict !== 'CURRENT' || now === null || closed || state.closed
      || liveFence !== step.fence || state.stream !== stream) return closeStream(stream);
    if (!usable(stream.session, now)) { retire(stream.session); return closeStream(stream); }
    if (now >= stream.expiresAt) return closeStream(stream);
    if (!stream.blocked) writeFrame(stream, KEEPALIVE);
  };
  /** A slot holder that is still writable on a live socket within its session and lifetime is never stolen. */
  const streamAlive = (stream: LiveStream, now: number): boolean => {
    const socket = stream.res.socket;
    return stream.open && !stream.res.destroyed && !stream.res.writableEnded && socket !== null && !socket.destroyed
      && usable(stream.session, now) && now < stream.expiresAt;
  };

  type LiveCaller = { readonly session: Session; readonly csrf: string | undefined; readonly generation: number };
  const connectLive = (req: IncomingMessage, res: ServerResponse, session: Session, requestServerEpoch: string,
    now: number): void => {
    if (requestServerEpoch !== serverEpoch) return liveFail(res, 'EPOCH_CHANGED');
    const state = live;
    if (state === null || state.closed) return liveFail(res, 'UNAVAILABLE');
    const prior = state.stream;
    if (prior !== null) {
      if (streamAlive(prior, now)) return liveFail(res, 'LIVE_BUSY');
      closeStream(prior);
    }
    if (!deliverable(req, res)) return;
    const step = liveStep(state, 'CONNECT', 'monotonic');
    const later = step === null ? null : step.now;
    if (step === null || step.verdict !== 'CURRENT' || later === null || closed || state.closed
      || liveFence !== step.fence) return liveFail(res, 'UNAVAILABLE');
    if (!deliverable(req, res)) return;
    if (!usable(session, later)) { retire(session); return liveFail(res, 'UNAUTHENTICATED'); }
    if (state.stream !== null) return liveFail(res, 'LIVE_BUSY');
    const stream: LiveStream = { id: randomUUID(), session, res, open: true, blocked: false,
      expiresAt: Math.min(later + LIVE.streamMs, session.expiresAt), beat: null, lifetime: null, drain: null,
      onClose: () => closeStream(stream), onDrain: () => drained(stream) };
    state.stream = stream;
    // Headers are committed from here on: any failure closes this owned response, never the JSON fail path.
    res.on('close', stream.onClose).on('drain', stream.onDrain).on('error', ignoreError);
    try {
      res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff' });
    } catch { return closeStream(stream); }
    stream.lifetime = setTimeout(() => closeStream(stream), stream.expiresAt - later);
    stream.beat = setInterval(() => beat(stream), LIVE.heartbeatMs);
    writeFrame(stream, frameOf({ version: 1, kind: 'READY', serverEpoch, roomEpoch: state.binding.roomEpoch,
      streamId: stream.id }));
  };
  /** Final checks shared by live POSTs after their step; returns the final monotonic reading or answers itself. */
  const recheckLive = (req: IncomingMessage, res: ServerResponse, state: LiveState, caller: LiveCaller,
    step: LiveStep | null): number | null => {
    const later = step === null ? null : step.now;
    if (step === null || step.verdict !== 'CURRENT' || later === null || closed) { liveFail(res, 'UNAVAILABLE'); return null; }
    if (!deliverable(req, res)) return null;
    if (generation !== caller.generation || !usable(caller.session, later)) {
      retire(caller.session);
      liveFail(res, 'UNAUTHENTICATED');
      return null;
    }
    if (!sameSecret(caller.csrf, caller.session.csrf)) { liveFail(res, 'CSRF_DENIED'); return null; }
    if (state.closed || liveFence !== step.fence) { liveFail(res, 'UNAVAILABLE'); return null; }
    return later;
  };
  const acceptLiveMessage = (req: IncomingMessage, res: ServerResponse, state: LiveState, caller: LiveCaller,
    stream: LiveStream, value: unknown): void => {
    if (!hasExactKeys(value, ['version', 'serverEpoch', 'roomEpoch', 'streamId', 'clientMessageId', 'text'])
      || value.version !== 1 || !isUuid(value.serverEpoch) || !isUuid(value.roomEpoch) || !isUuid(value.streamId)
      || !isUuid(value.clientMessageId) || !letterText(value.text)) return liveFail(res, 'INVALID_REQUEST');
    if (value.serverEpoch !== serverEpoch) return liveFail(res, 'EPOCH_CHANGED');
    if (value.roomEpoch !== state.binding.roomEpoch || value.streamId !== stream.id) return liveFail(res, 'LIVE_STALE');
    const step = liveStep(state, 'INPUT', 'wall-then-monotonic');
    const later = recheckLive(req, res, state, caller, step);
    if (later === null) return;
    // Only the original stream may carry it: a replacement stream or session never rescues a slow body.
    if (state.stream !== stream || !stream.open) return liveFail(res, 'LIVE_STALE');
    if (later >= stream.expiresAt) { closeStream(stream); return liveFail(res, 'LIVE_STALE'); }
    commitLiveMessage(res, state, value.clientMessageId, value.text, step === null ? null : step.wallAt, caller.session);
  };
  const commitLiveMessage = (res: ServerResponse, state: LiveState, clientMessageId: string, text: string,
    acceptedAt: number | null, session: Session): void => {
    const key = liveInputKey(state, clientMessageId);
    const prior = state.inputs.get(key);
    if (prior !== undefined) return prior.text === text
      ? sendJson(res, 200, prior.receipt, null, false) : liveFail(res, 'IDEMPOTENCY_CONFLICT');
    if (acceptedAt === null) return liveFail(res, 'UNAVAILABLE');
    let messageId = randomUUID();
    while (messageId === clientMessageId) messageId = randomUUID();
    const roomEpoch = state.binding.roomEpoch;
    const receipt: LiveAccepted = Object.freeze({ version: 1 as const, serverEpoch, roomEpoch, clientMessageId,
      kind: 'ACCEPTED_VOLATILE' as const, messageId, acceptedAt });
    const identity = [serverEpoch, roomEpoch, sender.id, channel.id, clientMessageId];
    // Counted with the longer untaken flag: consumption never changes a record's size or refunds capacity.
    const bytes = Buffer.byteLength(JSON.stringify({ identity, text, receipt, taken: false }), 'utf8');
    const total = state.inputBytes + bytes + (state.inputs.size === 0 ? 0 : 1);
    if (state.inputs.size >= LIVE.inputs || total > LIVE.inputBytes) return liveFail(res, 'CAPACITY');
    state.inputs.set(key, { text, receipt, sessionRef: session.provenance, taken: false });
    state.inputBytes = total;
    // As with letters, a lost response keeps the record for receipt reconciliation; nothing is rolled back.
    sendJson(res, 202, receipt, null, false);
  };
  const acknowledgeLive = (req: IncomingMessage, res: ServerResponse, state: LiveState, caller: LiveCaller,
    value: unknown): void => {
    if (!hasExactKeys(value, ['version', 'serverEpoch', 'roomEpoch', 'streamId', 'operationId', 'ackNonce'])
      || value.version !== 1 || !isUuid(value.serverEpoch) || !isUuid(value.roomEpoch) || !isUuid(value.streamId)
      || !isUuid(value.operationId) || typeof value.ackNonce !== 'string' || !SECRET.test(value.ackNonce))
      return liveFail(res, 'INVALID_REQUEST');
    if (value.serverEpoch !== serverEpoch) return liveFail(res, 'EPOCH_CHANGED');
    if (value.roomEpoch !== state.binding.roomEpoch) return liveFail(res, 'LIVE_STALE');
    const record = state.outputs.get(value.operationId);
    // Bound to the original dispatch session, stream and nonce; whichever stream is active now is irrelevant.
    if (record === undefined || record.session !== caller.session || record.streamId !== value.streamId
      || !timingSafeEqual(sha256(value.ackNonce), record.nonce)) return liveFail(res, 'LIVE_STALE');
    const step = liveStep(state, 'ACK', 'monotonic');
    if (recheckLive(req, res, state, caller, step) === null) return;
    const roomEpoch = state.binding.roomEpoch;
    const operationId = value.operationId;
    if (record.result.kind === 'UNKNOWN')
      record.result = Object.freeze({ kind: 'CLIENT_REPORTED_RECEIVED' as const, serverEpoch, roomEpoch, operationId });
    sendJson(res, 200, { version: 1, serverEpoch, roomEpoch, operationId, kind: 'CLIENT_REPORTED_RECEIVED' }, null, false);
  };
  /** Metadata only, no authority call: historical acceptance survives port close; never a body or current readability. */
  const answerLiveReceipt = (res: ServerResponse, session: Session | null,
    route: { clientMessageId: string; requestServerEpoch: string; requestRoomEpoch: string }): void => {
    if (session === null || session.state !== 'authenticated') return liveFail(res, 'UNAUTHENTICATED');
    const state = live;
    const retained = state !== null && route.requestServerEpoch === serverEpoch
      && route.requestRoomEpoch === state.binding.roomEpoch
      ? state.inputs.get(liveInputKey(state, route.clientMessageId)) : undefined;
    sendJson(res, 200, retained?.receipt ?? { version: 1, serverEpoch, requestServerEpoch: route.requestServerEpoch,
      requestRoomEpoch: route.requestRoomEpoch, clientMessageId: route.clientMessageId, kind: 'UNKNOWN' }, null, false);
  };

  const handleLive = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const socket = req.socket;
    if (!(socket instanceof TLSSocket) || socket.encrypted !== true) return liveFail(res, 'ROUTE_DENIED');
    if (closed) return liveFail(res, 'UNAVAILABLE');
    const headers = singleHeaders(req.rawHeaders);
    if (headers === null) return liveFail(res, 'INVALID_REQUEST');
    if (headers.get('host') !== host) return liveFail(res, 'ROUTE_DENIED');
    const route = liveRouteOf(req.method, req.url ?? '');
    if (typeof route === 'string') return liveFail(res, route);
    const read = route.kind === 'events' || route.kind === 'receipt';
    const requestOrigin = headers.get('origin');
    if (read ? requestOrigin !== undefined && requestOrigin !== origin : requestOrigin !== origin)
      return liveFail(res, 'CSRF_DENIED');
    if (read && !bodyless(headers)) return liveFail(res, 'INVALID_REQUEST');
    if (route.kind === 'events' && rawHeaderPresent(req.rawHeaders, 'last-event-id')) return liveFail(res, 'INVALID_REQUEST');
    const now = monotonic();
    if (now === null) return liveFail(res, 'UNAVAILABLE');
    const token = cookieToken(headers.get('cookie'));
    if (token === false) return liveFail(res, 'INVALID_REQUEST');
    const session = lookup(token, now);
    if (route.kind === 'receipt') return answerLiveReceipt(res, session, route);
    if (session === null) return liveFail(res, 'UNAUTHENTICATED');
    const csrf = headers.get('x-csrf-token');
    if (!sameSecret(csrf, session.csrf)) return liveFail(res, 'CSRF_DENIED');
    if (session.state !== 'authenticated') return liveFail(res, 'UNAUTHENTICATED');
    if (route.kind === 'events') return connectLive(req, res, session, route.requestServerEpoch, now);
    if (!framedJson(headers)) return liveFail(res, 'INVALID_REQUEST');
    const state = live;
    if (state === null || state.closed) return liveFail(res, 'UNAVAILABLE');
    // A message is bound to this session's stream from before the body wait; an ACK needs no active stream.
    const stream = state.stream;
    if (route.kind === 'messages' && (stream === null || stream.session !== session)) return liveFail(res, 'LIVE_STALE');
    if (readers >= LIMITS.bodyReaders) return liveFail(res, 'CAPACITY');
    const caller: LiveCaller = { session, csrf, generation };
    readers += 1;
    let bytes: Buffer | null;
    try { bytes = await readBody(req, res); } finally { readers -= 1; }
    if (bytes === null) return liveFail(res, 'INVALID_REQUEST');
    const value = parseJson(bytes);
    if (route.kind === 'acks') return acknowledgeLive(req, res, state, caller, value);
    if (stream !== null) acceptLiveMessage(req, res, state, caller, stream, value);
  };
  /** Unexpected failure: an owned SSE response is torn down; only an uncommitted response is answered in JSON. */
  const abandonLive = (res: ServerResponse): void => {
    if (live !== null && live.stream !== null && live.stream.res === res) return closeStream(live.stream);
    if (!res.headersSent) return liveFail(res, 'UNAVAILABLE');
    try { res.destroy(); } catch { /* already unusable */ }
  };

  const handle = async (req: IncomingMessage, res: ServerResponse): Promise<void> => {
    const socket = req.socket;
    if (!(socket instanceof TLSSocket) || socket.encrypted !== true) return fail(res, 'ROUTE_DENIED');
    if (closed) return fail(res, 'UNAVAILABLE');
    const headers = singleHeaders(req.rawHeaders);
    if (headers === null) return fail(res, 'INVALID_REQUEST');
    if (headers.get('host') !== host) return fail(res, 'ROUTE_DENIED');
    const route = routeOf(req.method, req.url ?? '');
    if (typeof route === 'string') return fail(res, route);
    const read = route.kind === 'session' || route.kind === 'receipt';
    const requestOrigin = headers.get('origin');
    if (read ? requestOrigin !== undefined && requestOrigin !== origin : requestOrigin !== origin)
      return fail(res, 'CSRF_DENIED');
    if (read && !bodyless(headers)) return fail(res, 'INVALID_REQUEST');
    const now = monotonic();
    if (now === null) return fail(res, 'UNAVAILABLE');
    const token = cookieToken(headers.get('cookie'));
    if (token === false) return fail(res, 'INVALID_REQUEST');
    const session = lookup(token, now);
    if (route.kind === 'session') return answerSession(res, session, now);
    if (route.kind === 'receipt') return answerReceipt(res, session, route.clientMessageId, route.requestServerEpoch);
    if (session === null) return fail(res, 'UNAUTHENTICATED');
    const csrf = headers.get('x-csrf-token');
    if (!sameSecret(csrf, session.csrf)) return fail(res, 'CSRF_DENIED');
    if (route.kind === 'inbox' && session.state !== 'authenticated') return fail(res, 'UNAUTHENTICATED');
    if (!framedJson(headers)) return fail(res, 'INVALID_REQUEST');
    if (readers >= LIMITS.bodyReaders) return fail(res, 'CAPACITY');
    // Exact session object and owner generation are captured before the body wait (epoch is per instance).
    const fencedGeneration = generation;
    readers += 1;
    let bytes: Buffer | null;
    try { bytes = await readBody(req, res); } finally { readers -= 1; }
    if (bytes === null) return fail(res, 'INVALID_REQUEST');
    const value = parseJson(bytes);
    let pairingCode = '';
    let letter: Letter | null = null;
    if (route.kind === 'pair') {
      if (!hasExactKeys(value, ['version', 'pairingCode']) || value.version !== 1 || typeof value.pairingCode !== 'string'
        || value.pairingCode.length === 0 || value.pairingCode.length > LIMITS.pairingCodeUnits)
        return fail(res, 'INVALID_REQUEST');
      pairingCode = value.pairingCode;
    } else if (route.kind === 'logout') {
      if (!hasExactKeys(value, ['version']) || value.version !== 1) return fail(res, 'INVALID_REQUEST');
    } else {
      if (!hasExactKeys(value, ['version', 'serverEpoch', 'clientMessageId', 'text']) || value.version !== 1
        || typeof value.serverEpoch !== 'string' || !UUID.test(value.serverEpoch)
        || typeof value.clientMessageId !== 'string' || !UUID.test(value.clientMessageId) || !letterText(value.text))
        return fail(res, 'INVALID_REQUEST');
      letter = { serverEpoch: value.serverEpoch, clientMessageId: value.clientMessageId, text: value.text };
    }
    // Wall may cross a TTL boundary; sample monotonic last, then fence both callbacks' effects.
    const acceptedAt = letter === null ? null : wall();
    const later = monotonic();
    if (later === null || closed) return fail(res, 'UNAVAILABLE');
    if (!deliverable(req, res)) return;
    if (generation !== fencedGeneration || !usable(session, later)) {
      retire(session);
      return fail(res, 'UNAUTHENTICATED');
    }
    if (!sameSecret(csrf, session.csrf)) return fail(res, 'CSRF_DENIED');
    if (route.kind === 'pair') return commitPair(res, session, pairingCode, later);
    if (route.kind === 'logout') return commitLogout(res, session, later);
    if (letter !== null) commitLetter(res, letter, acceptedAt, session);
  };

  // Privileged local port. Never reachable from HTTP; failures are finite codes, never host or body material.
  const notSent = (code: LiveNotSentCode): LiveOfferResult => Object.freeze({ kind: 'NOT_SENT' as const, code });
  /** TAKE_INPUT needs current port/route authority, not a connected sender; the oldest untaken input is consumed. */
  const takeInput = (state: LiveState): LiveInputVolatile | null => {
    if (state.closed) throw new ChatHttpServiceError('LIVE_CLOSED');
    const step = liveStep(state, 'TAKE_INPUT', 'none');
    if (step === null) throw new ChatHttpServiceError('LIVE_UNAVAILABLE');
    if (step.verdict === 'PERMANENT') throw new ChatHttpServiceError('LIVE_AUTHORITY_DENIED');
    if (step.verdict !== 'CURRENT') throw new ChatHttpServiceError('LIVE_UNAVAILABLE');
    if (state.closed) throw new ChatHttpServiceError('LIVE_CLOSED');
    if (closed || liveFence !== step.fence) throw new ChatHttpServiceError('LIVE_UNAVAILABLE');
    for (const record of state.inputs.values()) {
      if (record.taken) continue;
      record.taken = true;
      const { receipt } = record;
      return Object.freeze({ kind: 'LIVE_INPUT_VOLATILE' as const, serverEpoch, roomEpoch: receipt.roomEpoch,
        clientMessageId: receipt.clientMessageId, messageId: receipt.messageId, text: record.text, sender, channel,
        acceptedAt: receipt.acceptedAt });
    }
    return null;
  };
  /** A transport capability only: its caller owns the actual public-expression decision. Never throws. */
  const offerPublicText = (state: LiveState, input: unknown, timed = false, bodyTail?: () => boolean): LiveOfferResult => {
    if (state.closed) return notSent('CLOSED');
    if (liveBusy) { liveFence += 1; return notSent('BUSY'); }
    // Nothing after the record is retained can throw (the frame write is guarded), so this never hides a dispatch.
    try { return offerOnce(state, input, timed, bodyTail); } catch { return notSent('UNAVAILABLE'); }
  };
  const offerOnce = (state: LiveState, input: unknown, timed: boolean, bodyTail?: () => boolean): LiveOfferResult => {
    const offer = decodeLiveOffer(input);
    if (offer === null || !letterText(offer.text)) return notSent('INVALID_INPUT');
    const { operationId, text } = offer;
    const roomEpoch = state.binding.roomEpoch;
    const prior = state.outputs.get(operationId);
    if (prior !== undefined) return prior.text === text ? prior.result
      : Object.freeze({ kind: 'CONFLICT' as const, serverEpoch, roomEpoch, operationId });
    const stream = state.stream;
    if (stream === null || !stream.open) return notSent('NOT_CONNECTED');
    if (stream.blocked) return notSent('BUSY');
    const frame = (ackNonce: string): string => frameOf({ version: 1, kind: 'PUBLIC_TEXT', serverEpoch, roomEpoch,
      streamId: stream.id, operationId, text, ackNonce });
    if (Buffer.byteLength(frame(NONCE_PROBE), 'utf8') > LIVE.frameBytes) return notSent('INVALID_INPUT');
    // The complete retained record at its worst-case ACK state, plus one JSON array separator.
    const bytes = Buffer.byteLength(JSON.stringify({ identity: [serverEpoch, roomEpoch, sender.id, channel.id, operationId],
      streamId: stream.id, text, nonceDigest: NONCE_PROBE, state: 'CLIENT_REPORTED_RECEIVED' }), 'utf8');
    const total = state.outputBytes + bytes + (state.outputs.size === 0 ? 0 : 1);
    if (state.outputs.size >= LIVE.outputs || total > LIVE.outputBytes) return notSent('CAPACITY');
    const step = liveStep(state, 'OUTPUT', 'monotonic');
    if (step === null) return notSent('BUSY');
    if (step.verdict === 'PERMANENT') return notSent('AUTHORITY_DENIED');
    if (step.verdict !== 'CURRENT') return notSent('UNAVAILABLE');
    if (state.closed) return notSent('CLOSED');
    const now = step.now;
    if (now === null || closed || liveFence !== step.fence) return notSent('UNAVAILABLE');
    if (state.stream !== stream || !stream.open) return notSent('NOT_CONNECTED');
    if (!usable(stream.session, now)) { retire(stream.session); closeStream(stream); return notSent('NOT_CONNECTED'); }
    if (now >= stream.expiresAt) { closeStream(stream); return notSent('NOT_CONNECTED'); }
    if (stream.blocked) return notSent('BUSY');
    const ackNonce = secret();
    const result: LocalDeliveryResult = Object.freeze({ kind: 'UNKNOWN' as const, serverEpoch, roomEpoch, operationId });
    const record: LiveOutput = { text, streamId: stream.id, stream, session: stream.session, nonce: sha256(ackNonce), result };
    if (timed) {
      const at = terminalClock?.();
      if (at === undefined || !Number.isFinite(at) || at < lastMonotonic) return notSent('UNAVAILABLE');
      lastMonotonic = at;
      if (!usable(stream.session, at)) { retire(stream.session); closeStream(stream); return notSent('NOT_CONNECTED'); }
      if (at >= stream.expiresAt) { closeStream(stream); return notSent('NOT_CONNECTED'); }
    }
    // After native nonce/hash preparation and the original passive transport deadline. Refusal
    // precedes retention; a later write/ACK failure still keeps the original UNKNOWN record.
    if (bodyTail !== undefined) {
      try { if (bodyTail() !== true) return notSent('UNAVAILABLE'); }
      catch { return notSent('UNAVAILABLE'); }
    }
    // Retained as UNKNOWN before the first write: a throw, false return, disconnect or deadline never refunds it.
    state.outputs.set(operationId, record);
    state.outputBytes = total;
    writeFrame(stream, frame(ackNonce));
    return result;
  };
  /** Pure metadata observation; works after port close and never returns a body or nonce. */
  const liveReceipt = (state: LiveState, operationId: unknown): LocalDeliveryResult | null => {
    if (!isUuid(operationId)) throw new ChatHttpServiceError('INVALID_INPUT');
    return state.outputs.get(operationId)?.result ?? null;
  };
  const bindLive = (options: LiveBindOptions): LivePort => {
    if (closed) throw new ChatHttpServiceError(clockFailed ? 'CLOCK_FAILED' : 'SERVICE_CLOSED');
    if (live !== null) throw new ChatHttpServiceError('LIVE_ALREADY_BOUND');
    const decoded = decodeLiveBind(options);
    if (decoded === null) throw new ChatHttpServiceError('INVALID_INPUT');
    // An anchored attempt must identify this listener before it can allocate the one live room.
    const bindingAttempt = portScope.getStore() ?? null, readerOwner = managedReaders.get(decoded.readCurrent);
    if ((readerOwner && readerOwner !== bindingAttempt) || (bindingAttempt && (!bindingAttempt.open || bindingAttempt.issued
      || (bindingAttempt.anchored && bindingAttempt.listener !== service))))
      throw new ChatHttpServiceError('INVALID_INPUT');
    let roomEpoch = randomUUID();
    while (roomEpoch === serverEpoch) roomEpoch = randomUUID();
    // Sender, channel and boot come from the trusted bootstrap only.
    const binding: LiveBinding = Object.freeze({ run: decoded.run, routeLease: decoded.routeLease, serverEpoch, roomEpoch,
      senderId: sender.id, channelId: channel.id });
    const state: LiveState = { binding, key: liveBindingKey(binding), readCurrent: decoded.readCurrent, closed: false,
      stream: null, inputs: new Map(), inputBytes: 2, outputs: new Map(), outputBytes: 2 };
    live = state;
    const nativeControl: PortControl = action => {
      if (action === 'close') closeLive(); else if (!state.closed) liveFence += 1;
    };
    const publicControl: PortControl = action => {
      if (bindingAttempt?.anchored) return; // The host alone received nativeControl at issuance.
      const caller = portScope.getStore();
      if (caller === undefined || caller === bindingAttempt) nativeControl(action);
    };
    const port: LivePort = Object.freeze({
      binding: (): LiveBinding => binding,
      takeInput: (): LiveInputVolatile | null => takeInput(state),
      offerPublicText: (input: { operationId: string; text: string }): LiveOfferResult => offerPublicText(state, input),
      receipt: (operationId: string): LocalDeliveryResult | null => liveReceipt(state, operationId),
      fence: (): void => publicControl('fence'),
      close: (): void => publicControl('close'),
    });
    const sessionGeneration = generation;
    const captureCurrent = (): (() => boolean) => {
      const boundFence = liveFence;
      return () => !closed && !state.closed && live === state && generation === sessionGeneration && liveFence === boundFence;
    };
    const episode: PortEpisode = { service, reader: decoded.readCurrent, attempt: bindingAttempt,
      timedOffer: (input, bodyTail) => offerPublicText(state, input, true, bodyTail),
      current: captureCurrent(), captureCurrent,
      // Private native proof: a matching hash/offer result cannot manufacture this retained record.
      // This is retention, not socket delivery, client ACK, or speech permission.
      retainedOutput(operationId, text) {
        const retained = state.outputs.get(operationId);
        if (!retained || retained.text !== text || !terminalClock) return null;
        const originalStream = retained.stream, originalSession = retained.session;
        return () => {
          // Original passive service clock and original owners only. The event loop may not yet
          // have run their expiry timers; a replacement stream/session cannot renew this proof.
          const at = terminalClock();
          return !closed && !clockFailed && !state.closed && live === state
            && state.outputs.get(operationId) === retained && retained.text === text
            && state.stream === originalStream && originalStream.open
            && originalStream.id === retained.streamId && originalStream.session === originalSession
            && Number.isFinite(at) && at >= lastMonotonic && at < originalStream.expiresAt
            && usable(originalSession, at);
        };
      } };
    if (bindingAttempt) {
      // A legitimate observer can wrap the host reader; both readers now belong to this bind.
      if (bindingAttempt.anchored) managedReaders.set(decoded.readCurrent, bindingAttempt);
      bindingAttempt.issued = nativeControl;
    }
    portEpisodes.set(port, episode);
    for (const key of portMethods) portEpisodes.set(port[key], episode);
    return port;
  };

  const handler = (req: IncomingMessage, res: ServerResponse): void => {
    if (LIVE_PATH.test(req.url ?? '')) { void handleLive(req, res).catch(() => abandonLive(res)); return; }
    void handle(req, res).catch(() => fail(res, 'UNAVAILABLE'));
  };
  const metadata = (record: RetainedInput, transport: 'inbox' | 'live'): ChatReceivedMetadata => Object.freeze({
    reference: Object.freeze({ transport, serverEpoch, roomEpoch: transport === 'live' ? (record as LiveInput).receipt.roomEpoch : null,
      sessionRef: record.sessionRef, clientMessageId: record.receipt.clientMessageId, messageId: record.receipt.messageId }),
    sender, channel, acceptedAt: record.receipt.acceptedAt,
  });
  const receivedInputs = (): readonly ChatReceivedMetadata[] => {
    if (closed) throw new ChatHttpServiceError('SERVICE_CLOSED');
    return Object.freeze([
      ...[...mailbox.values()].filter(record => !record.taken).map(record => metadata(record, 'inbox')),
      ...(live === null || live.closed ? [] : [...live.inputs.values()].filter(record => !record.taken).map(record => metadata(record, 'live'))),
    ]);
  };
  const transferInput = (reference: ChatInputReference): ChatReceivedInput | null => {
    if (closed) throw new ChatHttpServiceError('SERVICE_CLOSED');
    if (reference === null || typeof reference !== 'object' || isProxy(reference)
      || ![Object.prototype, null].includes(Object.getPrototypeOf(reference))) throw new ChatHttpServiceError('INVALID_INPUT');
    const keys = ['transport', 'serverEpoch', 'roomEpoch', 'sessionRef', 'clientMessageId', 'messageId'] as const;
    const descriptors = Object.getOwnPropertyDescriptors(reference);
    if (Reflect.ownKeys(descriptors).length !== keys.length || keys.some(key => !descriptors[key]
      || !Object.hasOwn(descriptors[key], 'value') || !descriptors[key]!.enumerable)) throw new ChatHttpServiceError('INVALID_INPUT');
    const copy = Object.fromEntries(keys.map(key => [key, descriptors[key]!.value]));
    if ((copy.transport !== 'inbox' && copy.transport !== 'live') || !isUuid(copy.serverEpoch) || !isUuid(copy.sessionRef)
      || !isUuid(copy.clientMessageId) || !isUuid(copy.messageId)
      || (copy.transport === 'inbox' ? copy.roomEpoch !== null : !isUuid(copy.roomEpoch))) throw new ChatHttpServiceError('INVALID_INPUT');
    const record = copy.transport === 'inbox' ? mailbox.get(inboxKey(copy.clientMessageId))
      : live === null || live.closed ? undefined : live.inputs.get(liveInputKey(live, copy.clientMessageId));
    if (record === undefined || record.taken) return null;
    const actual = metadata(record, copy.transport);
    if (keys.some(key => actual.reference[key] !== copy[key])) return null;
    record.taken = true;
    return Object.freeze({ ...actual, text: record.text });
  };
  // bindLive is non-enumerable so the frozen v1 owner key set (issue/revoke/close) stays exactly as before.
  const owner = Object.freeze(Object.defineProperties({
    issuePairingCode: (): { code: string; validForMs: number } => {
      if (closed) throw new ChatHttpServiceError(clockFailed ? 'CLOCK_FAILED' : 'SERVICE_CLOSED');
      const before = generation;
      const now = monotonic();
      if (now === null || closed) throw new ChatHttpServiceError(clockFailed ? 'CLOCK_FAILED' : 'SERVICE_CLOSED');
      if (generation !== before) throw new ChatHttpServiceError('ISSUE_FENCED');
      const code = secret();
      pairing = { digest: sha256(code), expiresAt: now + LIMITS.pairingTtlMs };
      return { code, validForMs: LIMITS.pairingTtlMs };
    },
    revokeSessions: (): void => { revokeAll(); },
    close: (): void => { if (!closed) shutdown(); },
  }, { bindLive: { value: bindLive, enumerable: false }, receivedInputs: { value: receivedInputs, enumerable: false },
    transferInput: { value: transferInput, enumerable: false } })) as ChatHttpInboxOwner;
  const service = Object.freeze({ handler, owner });
  listenerServices.set(handler, service);
  return service;
}

function invalid(): never { throw new ChatHttpServiceError('INVALID_BOOTSTRAP'); }
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
/** Exact own-key set. Native JSON.parse keeps the last duplicate key; that is accepted by contract. */
function hasExactKeys(value: unknown, keys: readonly string[]): value is Record<string, unknown> {
  if (!isRecord(value)) return false;
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => own.includes(key));
}
function wellFormed(text: string): boolean { return Buffer.from(text, 'utf8').toString('utf8') === text; }
function sha256(text: string): Buffer { return createHash('sha256').update(text, 'utf8').digest(); }
function secret(): string { return randomBytes(32).toString('base64url'); }

function originOf(value: unknown): { origin: string; host: string } {
  if (typeof value !== 'string') invalid();
  let url: URL;
  try { url = new URL(value); } catch { return invalid(); }
  if (url.protocol !== 'https:' || url.username !== '' || url.password !== '' || url.pathname !== '/'
    || url.search !== '' || url.hash !== '' || (value !== url.origin && value !== `${url.origin}/`)) invalid();
  return { origin: url.origin, host: url.host };
}
function partyOf(value: unknown): Readonly<ChatParty> {
  if (!hasExactKeys(value, ['id', 'displayName'])) invalid();
  const { id, displayName } = value;
  if (typeof id !== 'string' || id.length > 128 || !IDENTIFIER.test(id)) invalid();
  if (typeof displayName !== 'string' || displayName.length === 0 || displayName.length > 80 || !wellFormed(displayName))
    invalid();
  return Object.freeze({ id, displayName });
}
function clockOf(value: unknown): Clock {
  if (value === undefined) return systemClock;
  if (!isRecord(value) || typeof value.wall !== 'function' || typeof value.monotonic !== 'function') invalid();
  return value as unknown as Clock;
}

function routeOf(method: string | undefined, target: string): Route | WireCode {
  if (!target.startsWith('/') || target.includes('#')) return 'ROUTE_DENIED';
  const mark = target.indexOf('?');
  const path = mark < 0 ? target : target.slice(0, mark);
  const query = mark < 0 ? null : target.slice(mark + 1);
  const receipt = RECEIPT_PATH.exec(path);
  if (receipt !== null) {
    if (method !== 'GET') return 'ROUTE_DENIED';
    const clientMessageId = receipt[1] ?? '';
    const requestServerEpoch = (query === null ? null : RECEIPT_QUERY.exec(query))?.[1] ?? '';
    return UUID.test(clientMessageId) && UUID.test(requestServerEpoch)
      ? { kind: 'receipt', clientMessageId, requestServerEpoch } : 'INVALID_REQUEST';
  }
  let kind: 'session' | 'pair' | 'logout' | 'inbox';
  if (path === '/api/session' && method === 'GET') kind = 'session';
  else if (path === '/api/session' && method === 'POST') kind = 'pair';
  else if (path === '/api/logout' && method === 'POST') kind = 'logout';
  else if (path === '/api/inbox' && method === 'POST') kind = 'inbox';
  else return 'ROUTE_DENIED';
  return query === null ? { kind } : 'INVALID_REQUEST';
}
function liveRouteOf(method: string | undefined, target: string): LiveRoute | LiveWireCode {
  if (!target.startsWith('/') || target.includes('#')) return 'ROUTE_DENIED';
  const mark = target.indexOf('?');
  const path = mark < 0 ? target : target.slice(0, mark);
  const query = mark < 0 ? null : target.slice(mark + 1);
  const receipt = LIVE_RECEIPT_PATH.exec(path);
  if (receipt !== null) {
    if (method !== 'GET') return 'ROUTE_DENIED';
    const clientMessageId = receipt[1] ?? '';
    const epochs = query === null ? null : LIVE_RECEIPT_QUERY.exec(query);
    const requestServerEpoch = epochs?.[1] ?? '';
    const requestRoomEpoch = epochs?.[2] ?? '';
    return UUID.test(clientMessageId) && UUID.test(requestServerEpoch) && UUID.test(requestRoomEpoch)
      ? { kind: 'receipt', clientMessageId, requestServerEpoch, requestRoomEpoch } : 'INVALID_REQUEST';
  }
  if (path === '/api/live/events') {
    if (method !== 'GET') return 'ROUTE_DENIED';
    const requestServerEpoch = (query === null ? null : RECEIPT_QUERY.exec(query))?.[1] ?? '';
    return UUID.test(requestServerEpoch) ? { kind: 'events', requestServerEpoch } : 'INVALID_REQUEST';
  }
  const kind = path === '/api/live/messages' ? 'messages' : path === '/api/live/acks' ? 'acks' : null;
  if (kind === null || method !== 'POST') return 'ROUTE_DENIED';
  return query === null ? { kind } : 'INVALID_REQUEST';
}
/** Any occurrence of a header name, including ones Node would otherwise merge or drop. */
function rawHeaderPresent(raw: readonly string[], name: string): boolean {
  for (let index = 0; index < raw.length; index += 2) if ((raw[index] ?? '').toLowerCase() === name) return true;
  return false;
}
function isUuid(value: unknown): value is string { return typeof value === 'string' && UUID.test(value); }
/** Exactly one UTF-8 `data:` line; JSON escapes every CR/LF inside it. */
function frameOf(body: object): string { return `data: ${JSON.stringify(body)}\n\n`; }
/** Terminal sink on an owned SSE response: it can never reopen a stream, only absorb a late socket error. */
function ignoreError(): void { /* the stream is already closed or closing through its 'close' listener */ }
function singleHeaders(raw: readonly string[]): Map<string, string> | null {
  const found = new Map<string, string>();
  for (let index = 0; index + 1 < raw.length; index += 2) {
    const name = (raw[index] ?? '').toLowerCase();
    if (!SINGLE_HEADERS.has(name)) continue;
    if (found.has(name)) return null;
    found.set(name, raw[index + 1] ?? '');
  }
  return found;
}
/** null: no target cookie. false: malformed or repeated target cookie, rejected rather than replaced. */
function cookieToken(header: string | undefined): string | null | false {
  let token: string | null = null;
  for (const part of header === undefined ? [] : header.split(';')) {
    const split = part.indexOf('=');
    if (split < 0 || part.slice(0, split).trim() !== CHAT_SESSION_COOKIE) continue;
    const value = part.slice(split + 1).trim();
    if (token !== null || !SECRET.test(value)) return false;
    token = value;
  }
  return token;
}
function sameSecret(candidate: string | undefined, expected: string): boolean {
  return candidate !== undefined && SECRET.test(candidate)
    && timingSafeEqual(Buffer.from(candidate, 'latin1'), Buffer.from(expected, 'latin1'));
}
function framedJson(headers: Map<string, string>): boolean {
  const type = headers.get('content-type');
  const length = headers.get('content-length');
  const transfer = headers.get('transfer-encoding');
  if (type === undefined || !JSON_TYPE.test(type) || headers.has('content-encoding')) return false;
  if (length === undefined) return transfer !== undefined && transfer.toLowerCase() === 'chunked';
  return transfer === undefined && /^[0-9]{1,5}$/.test(length) && Number(length) > 0 && Number(length) <= LIMITS.bodyBytes;
}
function bodyless(headers: Map<string, string>): boolean {
  const length = headers.get('content-length');
  return !headers.has('transfer-encoding') && (length === undefined || length === '0');
}
function letterText(value: unknown): value is string {
  return typeof value === 'string' && value.length <= LIMITS.textUnits && value.trim() !== ''
    && Buffer.byteLength(value, 'utf8') <= LIMITS.textBytes && wellFormed(value);
}
function parseJson(bytes: Buffer): unknown {
  try { return JSON.parse(decoder.decode(bytes)) as unknown; } catch { return undefined; }
}

/**
 * Bounded body read: byte cap, strict completion, abort/error/close events and a fixed total deadline.
 * Every exit removes listeners and the timer; failures pause the stream instead of draining it.
 */
function readBody(req: IncomingMessage, res: ServerResponse): Promise<Buffer | null> {
  return new Promise((resolve) => {
    const chunks: Buffer[] = [];
    let size = 0;
    let settled = false;
    const finish = (bytes: Buffer | null): void => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      req.off('data', onData).off('end', onEnd).off('error', onAbort).off('close', onAbort);
      res.off('close', onAbort);
      if (bytes === null) req.pause();
      chunks.length = 0;
      resolve(bytes);
    };
    const onData = (chunk: Buffer): void => {
      if (size + chunk.length > LIMITS.bodyBytes) return finish(null);
      size += chunk.length;
      chunks.push(chunk);
    };
    // Native IncomingMessage may be destroyed after a complete read; completion, not `destroyed`, decides.
    const onEnd = (): void => finish(req.complete ? Buffer.concat(chunks, size) : null);
    const onAbort = (): void => finish(null);
    const timer = setTimeout(onAbort, LIMITS.bodyDeadlineMs);
    req.on('data', onData).on('end', onEnd).on('error', onAbort).on('close', onAbort);
    res.on('close', onAbort);
    if (req.destroyed || res.destroyed) onAbort();
  });
}
/** After a complete read the response must still be writable on a live connection. */
function deliverable(req: IncomingMessage, res: ServerResponse): boolean {
  const socket = req.socket;
  return !res.headersSent && !res.writableEnded && !res.destroyed && !socket.destroyed && socket.writable;
}
function sendJson(res: ServerResponse, status: number, body: object, cookie: string | null, close: boolean): void {
  if (res.headersSent || res.writableEnded || res.destroyed) return;
  const payload = Buffer.from(JSON.stringify(body), 'utf8');
  const headers: Record<string, string | number> = { 'Content-Type': 'application/json',
    'Content-Length': payload.length, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
  if (cookie !== null) headers['Set-Cookie'] = `${CHAT_SESSION_COOKIE}=${cookie}; HttpOnly; Secure; SameSite=Strict; Path=/`;
  // Errors may leave an unread body; closing bounds it instead of draining attacker data.
  if (close) headers.Connection = 'close';
  try { res.writeHead(status, headers); res.end(payload); } catch { res.destroy(); }
}
