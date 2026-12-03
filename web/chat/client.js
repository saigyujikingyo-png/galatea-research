// Galatea chat client: browser ES module, no dependencies, no DOM access.
//
// client.js owns pure wire validation, the bounded same-origin fetch and the
// metadata-only operation records; app.js owns rendering. Authentication lives
// only in the server's HttpOnly cookie: this module never reads cookies, keeps
// the CSRF value in memory only and never stores letter text, codes or tokens.
//
// createChatClient(dependencies?)
//   dependencies: { fetch, storage, locks, crypto, timeoutMs }. An absent key
//   uses the native facility (fetch, localStorage, navigator.locks, crypto);
//   an explicit null marks it unsupported. timeoutMs exists for synthetic
//   tests and may shorten, never extend, the 10000 ms bound.
//
// Every operation settles (never rejects) to a frozen { kind, ...fields, session }.
// session is the sanitized current view:
//   { status: 'PENDING' | 'UNAVAILABLE' | 'ANONYMOUS' }
//   { status: 'AUTHENTICATED', sender: { id, displayName }, channel: { id, displayName } }
// operation is a stored record { serverEpoch, clientMessageId, state }.
//
//   refreshSession()  ANONYMOUS | AUTHENTICATED | UNKNOWN | BUSY | SUPERSEDED
//   pair(code)        AUTHENTICATED | PAIRING_DENIED | ALREADY_AUTHENTICATED | UNKNOWN
//                     | INVALID_INPUT | UNAVAILABLE{reason} | BUSY | SUPERSEDED
//   logout()          ANONYMOUS | UNKNOWN | UNAVAILABLE{reason} | BUSY | SUPERSEDED
//   submit(text)      No POST was sent:
//                       INVALID_INPUT | BUSY | UNAVAILABLE{reason}
//                       NOT_SENT{operation}  (binding changed after the UNKNOWN intent was kept)
//                     The single POST may have been sent (it is never repeated):
//                       ACCEPTED_VOLATILE{operation, acceptedAt} | REJECTED{operation, code}
//                       UNKNOWN{operation} | CONFLICT{operation}
//   queryReceipt(key) CONFIRMED{operation, acceptedAt} | NOT_CONFIRMED{operation}
//                     | UNKNOWN{operation} | CONFLICT{operation} | INVALID_INPUT | UNAVAILABLE{reason}
//                     operation is the stored record or null; a query never downgrades it.
//   listOperations()  OK{operations, appendBlocked: null | reason} | UNAVAILABLE{reason}  (synchronous)
//   getSession()      the session view (synchronous)
//
// reason: NO_SESSION | NETWORK_UNAVAILABLE | STORAGE_UNAVAILABLE | STORAGE_INVALID | STORAGE_FULL
//         | LOCKS_UNAVAILABLE | CRYPTO_UNAVAILABLE | WRITE_FAILED | SESSION_CHANGED
// code (REJECTED only): INVALID_REQUEST | UNAUTHENTICATED | CSRF_DENIED | ROUTE_DENIED | CAPACITY
//
// Live conversation (wire v1; live-client.js holds its pure protocol rules). The
// server owns participation and route authority; nothing here infers presence,
// reading or a reply. dependencies may add liveIdleTimeoutMs / liveLifetimeMs,
// which shorten, never extend, the 20 s idle and 30 min stream bounds.
//   connectLive({ onText, onState? })
//                     CONNECTED (only after a valid READY) | BUSY | UNAVAILABLE{reason}
//                     | SUPERSEDED | UNKNOWN. One physical fetch, held under the native
//                     exclusive lock galatea.chat.live.receiver.v1 (ifAvailable, never
//                     stolen) until fetch and reader cleanup actually settle. Never
//                     reconnects, resends or falls back to letters by itself.
//     onText(frozen { serverEpoch, roomEpoch, operationId, text }) runs once per new
//                     public text. Only a synchronous literal true permits its single
//                     ACK; anything else sends no ACK and closes the stream.
//     onState(liveState) runs asynchronously and carries only the sanitized state.
//   disconnectLive()  requests abort/cancel once; returns the live state (synchronous).
//   getLiveState()    { status: DISCONNECTED | CONNECTING | CONNECTED | DISCONNECTING
//                     | UNAVAILABLE, reason? } (synchronous). CONNECTED is network state,
//                     never presence. DISCONNECTING lasts until physical cleanup settles.
//   sendLive(text)    the submit() family on the connected stream, plus
//                     UNAVAILABLE{NOT_CONNECTED}; records add roomEpoch:
//                     { serverEpoch, roomEpoch, clientMessageId, state } in
//                     galatea.chat.live.operations.v1 (its own key and lock).
//   queryLiveReceipt({ serverEpoch, roomEpoch, clientMessageId })  the queryReceipt() family.
//   listLiveOperations()  the listOperations() family for live records (synchronous).
//
// live reason: USER | SESSION_CHANGED | NO_SESSION | BUSY | TIMEOUT | IDLE | LIFETIME | ENDED
//              | NETWORK | PROTOCOL | STREAM_LIMIT | RECEIVER_FULL | RECEIVER_REFUSED
//              | LIVE_UNAVAILABLE | NETWORK_UNAVAILABLE | LOCKS_UNAVAILABLE | INVALID_INPUT | UNKNOWN

import {
  LIVE_LIMITS,
  LIVE_OPERATIONS_LOCK,
  LIVE_RECEIVER_LOCK,
  createFrameReader,
  createLiveRecords,
  createReceivedFrames,
  isEventStream,
  isLiveRejection,
  parseLiveAccepted,
  parseLiveAck,
  parseLiveError,
  parseLiveReceiptUnknown,
  parsePublicText,
  parseReady,
  readLiveKey,
} from './live-client.js';

export { LIVE_LIMITS, LIVE_OPERATIONS_KEY } from './live-client.js';

export const OPERATIONS_KEY = 'galatea.chat.operations.v1';
export const OPERATIONS_LOCK = 'galatea.chat.operations.v1';
export const LIMITS = Object.freeze({
  textUnits: 4096,
  textBytes: 16384,
  pairingUnits: 128,
  operations: 64,
  bytes: 32768,
  timeoutMs: 10000,
});

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const IDENTIFIER = /^[A-Za-z0-9][A-Za-z0-9._:/-]*$/;
const CSRF_TOKEN = /^[A-Za-z0-9_-]{43}$/;
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
const STATES = ['UNKNOWN', 'ACCEPTED_VOLATILE', 'REJECTED'];
const ERROR_CODES = new Map([
  [400, ['INVALID_REQUEST']],
  [401, ['UNAUTHENTICATED', 'PAIRING_DENIED']],
  [403, ['CSRF_DENIED', 'ROUTE_DENIED']],
  [409, ['EPOCH_CHANGED', 'IDEMPOTENCY_CONFLICT', 'ALREADY_AUTHENTICATED']],
  [429, ['CAPACITY']],
  [503, ['UNAVAILABLE']],
]);
// The only inbox errors the server emits before acceptance. Every 409 stays UNKNOWN.
const INBOX_REJECTIONS = new Set([
  '400:INVALID_REQUEST',
  '401:UNAUTHENTICATED',
  '403:CSRF_DENIED',
  '403:ROUTE_DENIED',
  '429:CAPACITY',
]);
const SESSION_LOSS = new Set(['UNAUTHENTICATED', 'CSRF_DENIED', 'EPOCH_CHANGED']);
const SIZE_PROBE = Object.freeze({
  serverEpoch: '00000000-0000-0000-0000-000000000000',
  clientMessageId: '00000000-0000-0000-0000-000000000000',
  state: 'ACCEPTED_VOLATILE',
});
const LOCK_FAILED = Symbol('lock-failed');
const encoder = new TextEncoder();

const utf8Length = (value) => encoder.encode(value).byteLength;
const isUuid = (value) => typeof value === 'string' && UUID.test(value);
const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);
const sameKey = (a, b) => a.serverEpoch === b.serverEpoch && a.clientMessageId === b.clientMessageId;

function hasExactKeys(value, keys) {
  if (!isObject(value)) return false;
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

function isWellFormed(text) {
  return typeof text.isWellFormed === 'function' ? text.isWellFormed() : !LONE_SURROGATE.test(text);
}

function isLetterText(text) {
  return typeof text === 'string'
    && /\S/.test(text)
    && text.length <= LIMITS.textUnits
    && isWellFormed(text)
    && utf8Length(text) <= LIMITS.textBytes;
}

function parseParty(value) {
  if (!hasExactKeys(value, ['id', 'displayName'])) return null;
  const { id, displayName } = value;
  if (typeof id !== 'string' || id.length > 128 || !IDENTIFIER.test(id)) return null;
  if (typeof displayName !== 'string' || displayName.length < 1 || displayName.length > 80) return null;
  return Object.freeze({ id, displayName });
}

function parseSession(json) {
  if (!isObject(json) || json.version !== 1 || !isUuid(json.serverEpoch)) return null;
  if (typeof json.csrfToken !== 'string' || !CSRF_TOKEN.test(json.csrfToken)) return null;
  const base = { serverEpoch: json.serverEpoch, csrfToken: json.csrfToken };
  if (json.state === 'anonymous') {
    return hasExactKeys(json, ['version', 'serverEpoch', 'state', 'csrfToken'])
      ? Object.freeze({ status: 'ANONYMOUS', ...base })
      : null;
  }
  if (json.state !== 'authenticated') return null;
  if (!hasExactKeys(json, ['version', 'serverEpoch', 'state', 'csrfToken', 'sender', 'channel'])) return null;
  const sender = parseParty(json.sender);
  const channel = parseParty(json.channel);
  return sender && channel ? Object.freeze({ status: 'AUTHENTICATED', ...base, sender, channel }) : null;
}

function parseError(reply) {
  const json = reply?.json;
  if (!hasExactKeys(json, ['version', 'serverEpoch', 'error'])) return null;
  if (json.version !== 1 || !isUuid(json.serverEpoch) || !hasExactKeys(json.error, ['code'])) return null;
  const code = json.error.code;
  if (!ERROR_CODES.get(reply.status)?.includes(code)) return null;
  return { status: reply.status, code, serverEpoch: json.serverEpoch };
}

// Accepted shape for both the inbox POST and the receipt query. The epoch and
// client ID must equal the attempted operation; messageId is checked on its own.
function parseAccepted(json, key) {
  if (!hasExactKeys(json, ['version', 'serverEpoch', 'clientMessageId', 'kind', 'messageId', 'acceptedAt'])) return null;
  if (json.version !== 1 || json.kind !== 'ACCEPTED_VOLATILE') return null;
  if (json.serverEpoch !== key.serverEpoch || json.clientMessageId !== key.clientMessageId) return null;
  if (!isUuid(json.messageId) || !Number.isSafeInteger(json.acceptedAt) || json.acceptedAt < 0) return null;
  return { acceptedAt: json.acceptedAt };
}

function parseReceiptUnknown(json, key) {
  if (!hasExactKeys(json, ['version', 'serverEpoch', 'requestServerEpoch', 'clientMessageId', 'kind'])) return null;
  if (json.version !== 1 || json.kind !== 'UNKNOWN' || !isUuid(json.serverEpoch)) return null;
  if (json.requestServerEpoch !== key.serverEpoch || json.clientMessageId !== key.clientMessageId) return null;
  return { serverEpoch: json.serverEpoch };
}

function parseRecord(value) {
  if (!hasExactKeys(value, ['serverEpoch', 'clientMessageId', 'state'])) return null;
  const { serverEpoch, clientMessageId, state } = value;
  if (!isUuid(serverEpoch) || !isUuid(clientMessageId) || !STATES.includes(state)) return null;
  return Object.freeze({ serverEpoch, clientMessageId, state });
}

function readKey(request) {
  if (!isObject(request) || !isUuid(request.serverEpoch) || !isUuid(request.clientMessageId)) return null;
  return Object.freeze({ serverEpoch: request.serverEpoch, clientMessageId: request.clientMessageId });
}

function serialize(operations) {
  return JSON.stringify({
    version: 1,
    operations: operations.map(({ serverEpoch, clientMessageId, state }) => ({ serverEpoch, clientMessageId, state })),
  });
}

function quietly(action) {
  try {
    Promise.resolve(action()).catch(() => {});
  } catch {
    // The body or reader is already unusable; nothing else to release.
  }
}

const discard = (response) => quietly(() => response?.body?.cancel());

// Requests cancellation at most once. Its promise is observed, never awaited:
// a noncooperative source may leave that cleanup pending forever.
function cancelOnce(target) {
  let pending = target;
  return () => {
    const current = pending;
    pending = null;
    if (current) quietly(() => current.cancel());
  };
}

function isUsableResponse(response) {
  return isObject(response)
    && Number.isInteger(response.status)
    && response.redirected !== true
    && !['opaque', 'opaqueredirect', 'error'].includes(response.type);
}

// Streams at most LIMITS.bytes, with or without Content-Length, then decodes
// strict UTF-8. Never uses response.text()/json(). Returns null on any doubt.
// own(cancel) lets the caller's deadline cancel the reader while the body is
// unfinished; own(null) takes that back once it is fully read or cancelled.
async function readBounded(response, isSettled, own) {
  const body = response.body;
  if (!body || typeof body.getReader !== 'function') {
    discard(response);
    return null;
  }
  const reader = body.getReader();
  const cancel = cancelOnce(reader);
  own(cancel);
  const chunks = [];
  let total = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (isSettled()) throw new Error('late');
      if (done) break;
      if (!ArrayBuffer.isView(value)) throw new Error('chunk');
      total += value.byteLength;
      if (total > LIMITS.bytes) throw new Error('oversized');
      chunks.push(new Uint8Array(value.buffer, value.byteOffset, value.byteLength).slice());
    }
  } catch {
    cancel();
    return null;
  } finally {
    own(null);
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return null;
  }
}

function nativeFetch() {
  return typeof globalThis.fetch === 'function' ? (input, init) => globalThis.fetch(input, init) : null;
}

function nativeStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

function nativeLocks() {
  try {
    return globalThis.navigator?.locks ?? null;
  } catch {
    return null;
  }
}

function nativeCrypto() {
  return globalThis.crypto ?? null;
}

function asStorage(source) {
  try {
    return source && typeof source.getItem === 'function' && typeof source.setItem === 'function' ? source : null;
  } catch {
    return null;
  }
}

function asLocks(source) {
  try {
    return source && typeof source.request === 'function' ? source : null;
  } catch {
    return null;
  }
}

function asRandomUUID(source) {
  try {
    if (!source || typeof source.randomUUID !== 'function') return null;
  } catch {
    return null;
  }
  return () => {
    try {
      const id = source.randomUUID();
      return isUuid(id) ? id : null;
    } catch {
      return null;
    }
  };
}

function boundedTimeout(value, limit = LIMITS.timeoutMs) {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
    ? Math.min(value, limit)
    : limit;
}

// Observes a possibly asynchronous callback value so a rejection is never unhandled.
function observe(value) {
  if (value === null || (typeof value !== 'object' && typeof value !== 'function')) return;
  try {
    Promise.resolve(value).then(undefined, () => {});
  } catch {
    // An unreadable thenable has nothing left to observe.
  }
}

// Resolves once the requested cleanup settles, whatever its outcome. It may stay
// pending forever for a noncooperative source; only the physical owner awaits it.
function settledQuietly(action) {
  try {
    return Promise.resolve(action()).then(() => {}, () => {});
  } catch {
    return Promise.resolve();
  }
}

const LIVE_UNAVAILABLE_REASONS = new Set(['LIVE_UNAVAILABLE', 'LOCKS_UNAVAILABLE', 'NETWORK_UNAVAILABLE']);
const liveStateOf = (status, reason = null) => Object.freeze(reason ? { status, reason } : { status });

// The connectLive() result for an attempt that closed before a valid READY.
function connectOutcome(reason) {
  if (reason === 'BUSY') return ['BUSY', {}];
  if (reason === 'USER' || reason === 'SESSION_CHANGED') return ['SUPERSEDED', {}];
  if (reason === 'NO_SESSION' || LIVE_UNAVAILABLE_REASONS.has(reason)) return ['UNAVAILABLE', { reason }];
  return ['UNKNOWN', {}];
}

function joinChunks(chunks, total) {
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

export function createChatClient(dependencies = {}) {
  const deps = isObject(dependencies) ? dependencies : {};
  const pick = (name, fallback) => (Object.hasOwn(deps, name) ? deps[name] : fallback());
  const fetchSource = pick('fetch', nativeFetch);
  const fetchImpl = typeof fetchSource === 'function' ? fetchSource : null;
  const storage = asStorage(pick('storage', nativeStorage));
  const locks = asLocks(pick('locks', nativeLocks));
  const randomUUID = asRandomUUID(pick('crypto', nativeCrypto));
  const timeoutMs = boundedTimeout(deps.timeoutMs);
  const liveIdleMs = boundedTimeout(deps.liveIdleTimeoutMs, LIVE_LIMITS.idleMs);
  const liveLifetimeMs = boundedTimeout(deps.liveLifetimeMs, LIVE_LIMITS.lifetimeMs);
  const liveRecords = createLiveRecords(storage);
  const received = createReceivedFrames();

  const PENDING = Object.freeze({ status: 'PENDING' });
  const UNAVAILABLE = Object.freeze({ status: 'UNAVAILABLE' });
  // No session evidence exists until a GET or POST response validates one.
  let session = UNAVAILABLE;
  let generation = 0;
  let mutationPending = false;
  let submitting = false;
  // The one live attempt that owns, or may still own, the physical stream.
  let live = null;
  let liveView = liveStateOf('DISCONNECTED');
  let liveSending = false;

  function sessionView() {
    if (session.status !== 'AUTHENTICATED') return Object.freeze({ status: session.status });
    return Object.freeze({ status: 'AUTHENTICATED', sender: session.sender, channel: session.channel });
  }

  const result = (kind, fields = {}) => Object.freeze({ kind, ...fields, session: sessionView() });

  // Starting a transition synchronously retires every older response and
  // fences the live stream bound to the old session.
  function beginTransition() {
    generation += 1;
    const gen = generation;
    session = PENDING;
    fenceLive('SESSION_CHANGED');
    return gen;
  }

  // Only a response from the current generation may invalidate the session.
  function invalidate(gen) {
    if (gen !== generation) return;
    generation += 1;
    session = UNAVAILABLE;
    fenceLive('SESSION_CHANGED');
  }

  // One request, one finite deadline over fetch and body. A transport that
  // ignores abort can only settle into a discarded promise after we return,
  // and a body still being read is cancelled then without awaiting its source.
  function requestOnce(path, init) {
    if (!fetchImpl) return Promise.resolve(null);
    const controller = new AbortController();
    let settled = false;
    let release = null;
    const work = (async () => {
      const response = await fetchImpl(path, {
        ...init,
        credentials: 'same-origin',
        cache: 'no-store',
        redirect: 'error',
        signal: controller.signal,
      });
      if (settled || !isUsableResponse(response)) {
        discard(response);
        return null;
      }
      const text = await readBounded(response, () => settled, (cancel) => {
        release = cancel;
      });
      if (text === null) return null;
      return { status: response.status, json: JSON.parse(text) };
    })().catch(() => null);
    let timer;
    const deadline = new Promise((resolve) => {
      timer = setTimeout(resolve, timeoutMs, null);
    });
    return Promise.race([work, deadline]).finally(() => {
      settled = true;
      clearTimeout(timer);
      release?.();
      controller.abort();
    });
  }

  const getInit = () => ({ method: 'GET', headers: { Accept: 'application/json' } });
  const postInit = (body, csrfToken) => ({
    method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json', 'X-CSRF-Token': csrfToken },
    body,
  });

  // Native Web Locks only, exclusive, never steal. The task is synchronous
  // storage work; it is skipped if the wait outlived the finite deadline.
  async function withOperationsLock(task, name = OPERATIONS_LOCK) {
    if (!locks) return LOCK_FAILED;
    const controller = new AbortController();
    let expired = false;
    let timer;
    const deadline = new Promise((resolve) => {
      timer = setTimeout(() => {
        expired = true;
        controller.abort();
        resolve(LOCK_FAILED);
      }, timeoutMs);
    });
    const granted = (async () => locks.request(
      name,
      { mode: 'exclusive', signal: controller.signal },
      () => (expired ? LOCK_FAILED : task()),
    ))().catch(() => LOCK_FAILED);
    try {
      return await Promise.race([granted, deadline]);
    } finally {
      clearTimeout(timer);
    }
  }

  function readOperations() {
    const invalid = { ok: false, reason: 'STORAGE_INVALID' };
    if (!storage) return { ok: false, reason: 'STORAGE_UNAVAILABLE' };
    let raw;
    try {
      raw = storage.getItem(OPERATIONS_KEY);
    } catch {
      return { ok: false, reason: 'STORAGE_UNAVAILABLE' };
    }
    if (raw === null) return { ok: true, operations: [] };
    if (typeof raw !== 'string' || utf8Length(raw) > LIMITS.bytes) return invalid;
    let json;
    try {
      json = JSON.parse(raw);
    } catch {
      return invalid;
    }
    if (!hasExactKeys(json, ['version', 'operations']) || json.version !== 1) return invalid;
    if (!Array.isArray(json.operations) || json.operations.length > LIMITS.operations) return invalid;
    const operations = [];
    for (const item of json.operations) {
      const record = parseRecord(item);
      if (!record || operations.some((known) => sameKey(known, record))) return invalid;
      operations.push(record);
    }
    return { ok: true, operations };
  }

  const fits = (operations) => operations.length <= LIMITS.operations && utf8Length(serialize(operations)) <= LIMITS.bytes;

  function writeOperations(operations) {
    if (!fits(operations)) return 'STORAGE_FULL';
    const serialized = serialize(operations);
    try {
      storage.setItem(OPERATIONS_KEY, serialized);
      return storage.getItem(OPERATIONS_KEY) === serialized ? 'WRITTEN' : 'WRITE_FAILED';
    } catch {
      return 'WRITE_FAILED';
    }
  }

  function appendIntent(operation) {
    const read = readOperations();
    if (!read.ok) return read.reason;
    if (read.operations.some((known) => known.clientMessageId === operation.clientMessageId)) return 'CRYPTO_UNAVAILABLE';
    return writeOperations([...read.operations, operation]);
  }

  // UNKNOWN may become one terminal state; terminal states never change.
  function upgradeRecord(key, state) {
    const read = readOperations();
    if (!read.ok) return 'FAILED';
    const index = read.operations.findIndex((known) => sameKey(known, key));
    if (index < 0) return 'MISSING';
    const current = read.operations[index].state;
    if (current === state) return 'UNCHANGED';
    if (current !== 'UNKNOWN') return 'CONFLICT';
    const next = read.operations.map((known, i) => (i === index ? { ...known, state } : known));
    return writeOperations(next) === 'WRITTEN' ? 'UPDATED' : 'FAILED';
  }

  function findRecord(key) {
    const read = readOperations();
    return read.ok ? read.operations.find((known) => sameKey(known, key)) ?? null : null;
  }

  function capabilityGap() {
    if (!fetchImpl) return 'NETWORK_UNAVAILABLE';
    if (!storage) return 'STORAGE_UNAVAILABLE';
    if (!locks) return 'LOCKS_UNAVAILABLE';
    if (!randomUUID) return 'CRYPTO_UNAVAILABLE';
    return null;
  }

  async function refreshSession() {
    if (mutationPending) return result('BUSY');
    const gen = beginTransition();
    const reply = await requestOnce('/api/session', getInit());
    if (gen !== generation) return result('SUPERSEDED');
    const next = reply?.status === 200 ? parseSession(reply.json) : null;
    session = next ?? UNAVAILABLE;
    return result(next ? next.status : 'UNKNOWN');
  }

  async function pair(pairingCode) {
    if (mutationPending) return result('BUSY');
    if (typeof pairingCode !== 'string' || pairingCode.length < 1 || pairingCode.length > LIMITS.pairingUnits) {
      return result('INVALID_INPUT');
    }
    if (session.status !== 'ANONYMOUS') return result('UNAVAILABLE', { reason: 'NO_SESSION' });
    const { serverEpoch, csrfToken } = session;
    mutationPending = true;
    const gen = beginTransition();
    try {
      const reply = await requestOnce('/api/session', postInit(JSON.stringify({ version: 1, pairingCode }), csrfToken));
      if (gen !== generation) return result('SUPERSEDED');
      const next = reply?.status === 200 ? parseSession(reply.json) : null;
      if (next?.status === 'AUTHENTICATED') {
        session = next;
        return result('AUTHENTICATED');
      }
      const error = parseError(reply);
      if (error?.code === 'PAIRING_DENIED') {
        // A same-boot denial leaves the captured anonymous session in place.
        session = error.serverEpoch === serverEpoch
          ? Object.freeze({ status: 'ANONYMOUS', serverEpoch, csrfToken })
          : UNAVAILABLE;
        return result('PAIRING_DENIED');
      }
      session = UNAVAILABLE;
      return result(error?.code === 'ALREADY_AUTHENTICATED' ? 'ALREADY_AUTHENTICATED' : 'UNKNOWN');
    } catch {
      if (gen === generation) session = UNAVAILABLE;
      return result('UNKNOWN');
    } finally {
      mutationPending = false;
    }
  }

  async function logout() {
    if (mutationPending) return result('BUSY');
    if (session.status !== 'AUTHENTICATED') return result('UNAVAILABLE', { reason: 'NO_SESSION' });
    const { csrfToken } = session;
    mutationPending = true;
    const gen = beginTransition();
    try {
      const reply = await requestOnce('/api/logout', postInit(JSON.stringify({ version: 1 }), csrfToken));
      if (gen !== generation) return result('SUPERSEDED');
      const next = reply?.status === 200 ? parseSession(reply.json) : null;
      session = next?.status === 'ANONYMOUS' ? next : UNAVAILABLE;
      return result(next?.status === 'ANONYMOUS' ? 'ANONYMOUS' : 'UNKNOWN');
    } catch {
      if (gen === generation) session = UNAVAILABLE;
      return result('UNKNOWN');
    } finally {
      mutationPending = false;
    }
  }

  function isCurrent(binding) {
    return binding.gen === generation
      && session.status === 'AUTHENTICATED'
      && session.serverEpoch === binding.serverEpoch
      && session.sender.id === binding.senderId
      && session.channel.id === binding.channelId;
  }

  async function submit(text) {
    if (submitting) return result('BUSY');
    if (!isLetterText(text)) return result('INVALID_INPUT');
    if (session.status !== 'AUTHENTICATED') return result('UNAVAILABLE', { reason: 'NO_SESSION' });
    const gap = capabilityGap();
    if (gap) return result('UNAVAILABLE', { reason: gap });
    const binding = {
      gen: generation,
      serverEpoch: session.serverEpoch,
      csrfToken: session.csrfToken,
      senderId: session.sender.id,
      channelId: session.channel.id,
    };
    submitting = true;
    let operation = null;
    let dispatched = false;
    try {
      const clientMessageId = randomUUID();
      if (!clientMessageId) return result('UNAVAILABLE', { reason: 'CRYPTO_UNAVAILABLE' });
      operation = Object.freeze({ serverEpoch: binding.serverEpoch, clientMessageId, state: 'UNKNOWN' });
      const body = JSON.stringify({ version: 1, serverEpoch: binding.serverEpoch, clientMessageId, text });
      if (utf8Length(body) > LIMITS.bytes) return result('INVALID_INPUT');

      const written = await withOperationsLock(() => (isCurrent(binding) ? appendIntent(operation) : 'SESSION_CHANGED'));
      if (written !== 'WRITTEN') {
        return result('UNAVAILABLE', { reason: written === LOCK_FAILED ? 'WRITE_FAILED' : written });
      }
      // Recheck immediately before the only dispatch; nothing awaits in between.
      if (!isCurrent(binding)) return result('NOT_SENT', { operation });
      dispatched = true;
      const reply = await requestOnce('/api/inbox', postInit(body, binding.csrfToken));
      return await settleSubmission(binding, operation, reply);
    } catch {
      return dispatched
        ? result('UNKNOWN', { operation: findRecord(operation) ?? operation })
        : result('UNAVAILABLE', { reason: 'WRITE_FAILED' });
    } finally {
      submitting = false;
    }
  }

  // Updates only the historical operation fact; never restores authentication.
  async function settleSubmission(binding, operation, reply) {
    const error = parseError(reply);
    if (error && (error.serverEpoch !== binding.serverEpoch || SESSION_LOSS.has(error.code))) invalidate(binding.gen);

    let state = null;
    let fields = {};
    const accepted = reply && (reply.status === 202 || reply.status === 200) ? parseAccepted(reply.json, operation) : null;
    if (accepted) {
      state = 'ACCEPTED_VOLATILE';
      fields = { acceptedAt: accepted.acceptedAt };
    } else if (error && error.serverEpoch === operation.serverEpoch && INBOX_REJECTIONS.has(`${error.status}:${error.code}`)) {
      state = 'REJECTED';
      fields = { code: error.code };
    }
    if (!state) return result('UNKNOWN', { operation: findRecord(operation) ?? operation });

    const persisted = await withOperationsLock(() => upgradeRecord(operation, state));
    if (persisted === 'UPDATED' || persisted === 'UNCHANGED') {
      return result(state, { operation: Object.freeze({ ...operation, state }), ...fields });
    }
    // A failed write keeps the prior UNKNOWN; a contradiction never overwrites history.
    return result(persisted === 'CONFLICT' ? 'CONFLICT' : 'UNKNOWN', { operation: findRecord(operation) ?? operation });
  }

  async function queryReceipt(request) {
    const key = readKey(request);
    if (!key) return result('INVALID_INPUT');
    if (session.status !== 'AUTHENTICATED') return result('UNAVAILABLE', { reason: 'NO_SESSION' });
    const gen = generation;
    const sessionEpoch = session.serverEpoch;
    const path = `/api/inbox/receipts/${key.clientMessageId}?serverEpoch=${key.serverEpoch}`;
    const reply = await requestOnce(path, getInit());
    try {
      const ok = reply?.status === 200;
      const accepted = ok ? parseAccepted(reply.json, key) : null;
      if (accepted) {
        const persisted = await withOperationsLock(() => upgradeRecord(key, 'ACCEPTED_VOLATILE'));
        if (persisted === 'CONFLICT') return result('CONFLICT', { operation: findRecord(key) });
        if (persisted === 'UPDATED' || persisted === 'UNCHANGED' || persisted === 'MISSING') {
          return result('CONFIRMED', { operation: findRecord(key), acceptedAt: accepted.acceptedAt });
        }
        return result('UNKNOWN', { operation: findRecord(key) });
      }
      const unknown = ok ? parseReceiptUnknown(reply.json, key) : null;
      const error = parseError(reply);
      const currentEpoch = unknown?.serverEpoch ?? error?.serverEpoch;
      if ((currentEpoch && currentEpoch !== sessionEpoch) || (error && SESSION_LOSS.has(error.code))) invalidate(gen);
      // Retention uncertainty never erases a retained accepted or rejected fact.
      return result(unknown ? 'NOT_CONFIRMED' : 'UNKNOWN', { operation: findRecord(key) });
    } catch {
      return result('UNKNOWN', { operation: null });
    }
  }

  function listOperations() {
    const read = readOperations();
    if (!read.ok) return result('UNAVAILABLE', { reason: read.reason });
    const appendBlocked = capabilityGap() ?? (fits([...read.operations, SIZE_PROBE]) ? null : 'STORAGE_FULL');
    return result('OK', { operations: Object.freeze(read.operations), appendBlocked });
  }

  // ---- Live stream -------------------------------------------------------------
  // An attempt is closed synchronously (closeLive) and finished only after its
  // receiver lock is actually released (finishLive). Every step after an await
  // or callback checks attempt.closed, so a late or abort-ignoring transport
  // can neither deliver text or an ACK nor change the current state.

  function liveCurrent(attempt) {
    return live === attempt && !attempt.closed && attempt.phase === 'CONNECTED' && isCurrent(attempt.binding);
  }

  // State listeners never run inside a transition.
  function notifyLive(listener, view) {
    if (!listener) return;
    queueMicrotask(() => {
      try {
        observe(listener(view));
      } catch {
        // A state listener cannot change transport state.
      }
    });
  }

  function publishLive(attempt, status, reason = null) {
    liveView = liveStateOf(status, reason);
    notifyLive(attempt.onState, liveView);
  }

  function fenceLive(reason) {
    if (live) closeLive(live, reason);
  }

  function cancelReader(attempt) {
    if (!attempt.reader || attempt.cancelled) return;
    const reader = attempt.reader;
    attempt.cancelled = settledQuietly(() => reader.cancel());
  }

  // Fences first, then requests abort and reader cancellation once, never awaiting them.
  function closeLive(attempt, reason) {
    if (attempt.closed) return;
    attempt.closed = true;
    attempt.reason = reason;
    const connecting = attempt.phase === 'CONNECTING';
    attempt.phase = 'CLOSED';
    clearTimeout(attempt.handshakeTimer);
    clearTimeout(attempt.idleTimer);
    clearTimeout(attempt.lifetimeTimer);
    if (connecting) attempt.settle(...connectOutcome(reason));
    if (live === attempt) publishLive(attempt, 'DISCONNECTING', reason);
    try {
      attempt.controller.abort();
    } catch {
      // Abort is only a request; the physical owner awaits actual settlement.
    }
    cancelReader(attempt);
  }

  // Runs after the receiver lock is released: only now may another stream start.
  function finishLive(attempt) {
    closeLive(attempt, 'UNKNOWN');
    if (live !== attempt) return;
    live = null;
    publishLive(attempt, LIVE_UNAVAILABLE_REASONS.has(attempt.reason) ? 'UNAVAILABLE' : 'DISCONNECTED', attempt.reason);
  }

  function armIdle(attempt) {
    clearTimeout(attempt.idleTimer);
    attempt.idleTimer = setTimeout(() => closeLive(attempt, 'IDLE'), liveIdleMs);
  }

  async function connectLive(options) {
    let onText;
    let onState;
    try {
      ({ onText, onState } = isObject(options) ? options : {});
    } catch {
      onText = null;
    }
    if (typeof onText !== 'function' || (onState !== undefined && typeof onState !== 'function')) {
      return result('UNAVAILABLE', { reason: 'INVALID_INPUT' });
    }
    if (live) return result('BUSY');
    if (session.status !== 'AUTHENTICATED') return result('UNAVAILABLE', { reason: 'NO_SESSION' });
    const gap = !fetchImpl ? 'NETWORK_UNAVAILABLE' : (!locks ? 'LOCKS_UNAVAILABLE' : null);
    if (gap) {
      liveView = liveStateOf('UNAVAILABLE', gap);
      notifyLive(onState, liveView);
      return result('UNAVAILABLE', { reason: gap });
    }
    const attempt = {
      binding: {
        gen: generation,
        serverEpoch: session.serverEpoch,
        csrfToken: session.csrfToken,
        senderId: session.sender.id,
        channelId: session.channel.id,
      },
      onText,
      onState: onState ?? null,
      phase: 'CONNECTING',
      closed: false,
      reason: null,
      stream: null,
      controller: new AbortController(),
      reader: null,
      cancelled: null,
      handshakeTimer: undefined,
      idleTimer: undefined,
      lifetimeTimer: undefined,
      settle: null,
    };
    const connected = new Promise((resolve) => {
      attempt.settle = (kind, fields) => {
        attempt.settle = () => {};
        resolve(result(kind, fields));
      };
    });
    live = attempt;
    publishLive(attempt, 'CONNECTING');
    // One deadline covers the lock, the response headers and the first READY.
    attempt.handshakeTimer = setTimeout(() => closeLive(attempt, 'TIMEOUT'), timeoutMs);
    attempt.lifetimeTimer = setTimeout(() => closeLive(attempt, 'LIFETIME'), liveLifetimeMs);
    let request = null;
    try {
      request = locks.request(
        LIVE_RECEIVER_LOCK,
        { mode: 'exclusive', ifAvailable: true },
        (lock) => (lock ? runLive(attempt) : closeLive(attempt, 'BUSY')),
      );
    } catch {
      request = null;
    }
    const unsupported = () => {
      closeLive(attempt, 'LOCKS_UNAVAILABLE');
      finishLive(attempt);
    };
    try {
      if (typeof request?.then !== 'function') unsupported();
      else request.then(() => finishLive(attempt), unsupported);
    } catch {
      unsupported();
    }
    return connected;
  }

  // The physical owner, run while the receiver lock is held. It returns only
  // after the fetch has settled and any body or reader cancellation it
  // requested has settled; an abort-ignoring transport keeps the lock held.
  async function runLive(attempt) {
    let response = null;
    try {
      if (attempt.closed) return;
      if (!isCurrent(attempt.binding)) {
        closeLive(attempt, 'SESSION_CHANGED');
        return;
      }
      try {
        // Checked synchronously above; nothing awaits between the check and dispatch.
        response = await fetchImpl(`/api/live/events?serverEpoch=${attempt.binding.serverEpoch}`, {
          method: 'GET',
          headers: { Accept: 'text/event-stream', 'X-CSRF-Token': attempt.binding.csrfToken },
          credentials: 'same-origin',
          cache: 'no-store',
          redirect: 'error',
          signal: attempt.controller.signal,
        });
      } catch {
        closeLive(attempt, 'NETWORK');
        return;
      }
      if (attempt.closed) return;
      if (!isUsableResponse(response)) {
        closeLive(attempt, 'NETWORK');
        return;
      }
      if (response.status !== 200) {
        await refuseLive(attempt, response);
        return;
      }
      if (!isEventStream(response)) {
        closeLive(attempt, 'PROTOCOL');
        return;
      }
      await readLive(attempt, response);
    } catch {
      // A transport, parser or callback failure closes only this owned stream.
    } finally {
      closeLive(attempt, 'UNKNOWN');
      if (attempt.reader) {
        cancelReader(attempt);
        await attempt.cancelled;
      } else if (response) {
        await settledQuietly(() => response.body?.cancel());
      }
    }
  }

  // Reads one bounded JSON error body with a reader this attempt owns.
  async function readLiveJson(attempt, response) {
    const body = response.body;
    if (!body || typeof body.getReader !== 'function') return null;
    attempt.reader = body.getReader();
    const chunks = [];
    let total = 0;
    try {
      for (;;) {
        const { done, value } = await attempt.reader.read();
        if (attempt.closed) return null;
        if (done) break;
        if (!ArrayBuffer.isView(value)) return null;
        total += value.byteLength;
        if (total > LIMITS.bytes) return null;
        chunks.push(new Uint8Array(value.buffer, value.byteOffset, value.byteLength).slice());
      }
      return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(joinChunks(chunks, total)));
    } catch {
      return null;
    }
  }

  async function refuseLive(attempt, response) {
    const status = response.status;
    const json = await readLiveJson(attempt, response);
    if (attempt.closed) return;
    const error = parseLiveError({ status, json });
    const { binding } = attempt;
    if (error && (error.serverEpoch !== binding.serverEpoch || SESSION_LOSS.has(error.code))) {
      closeLive(attempt, 'NO_SESSION');
      invalidate(binding.gen);
    } else if (error?.code === 'LIVE_BUSY') {
      closeLive(attempt, 'BUSY');
    } else if (error?.code === 'UNAVAILABLE') {
      closeLive(attempt, 'LIVE_UNAVAILABLE');
    } else {
      closeLive(attempt, 'UNKNOWN');
    }
  }

  async function readLive(attempt, response) {
    const body = response.body;
    if (!body || typeof body.getReader !== 'function') {
      closeLive(attempt, 'PROTOCOL');
      return;
    }
    attempt.reader = body.getReader();
    const frames = createFrameReader();
    while (!attempt.closed) {
      let step;
      try {
        step = await attempt.reader.read();
      } catch {
        closeLive(attempt, 'NETWORK');
        return;
      }
      if (attempt.closed) return;
      if (step.done) {
        closeLive(attempt, 'ENDED');
        return;
      }
      const parsed = ArrayBuffer.isView(step.value) ? frames.push(step.value) : { frames: [], error: 'PROTOCOL' };
      for (const frame of parsed.frames) {
        if (attempt.closed) return;
        handleFrame(attempt, frame);
      }
      if (parsed.error) closeLive(attempt, parsed.error);
    }
  }

  function handleFrame(attempt, frame) {
    if (attempt.phase === 'CONNECTING') {
      const ready = frame.kind === 'DATA' ? parseReady(frame.value, attempt.binding.serverEpoch) : null;
      if (!ready) return closeLive(attempt, 'PROTOCOL');
      if (!isCurrent(attempt.binding)) return closeLive(attempt, 'SESSION_CHANGED');
      clearTimeout(attempt.handshakeTimer);
      attempt.stream = ready;
      attempt.phase = 'CONNECTED';
      armIdle(attempt);
      publishLive(attempt, 'CONNECTED');
      return attempt.settle('CONNECTED');
    }
    if (frame.kind === 'KEEPALIVE') return armIdle(attempt);
    const text = parsePublicText(frame.value, attempt.stream);
    if (!text) return closeLive(attempt, 'PROTOCOL');
    armIdle(attempt);
    return deliverText(attempt, text);
  }

  // The frame is recorded before the callback; only a synchronous literal true
  // from the still-current page admits it, and only then may one ACK leave.
  function deliverText(attempt, frame) {
    const { verdict, entry } = received.admit(frame);
    if (verdict === 'DUPLICATE') return;
    if (verdict !== 'NEW') {
      closeLive(attempt, verdict === 'FULL' ? 'RECEIVER_FULL' : 'PROTOCOL');
      return;
    }
    if (!liveCurrent(attempt)) return;
    let verdictOfPage;
    try {
      verdictOfPage = attempt.onText(Object.freeze({
        serverEpoch: frame.serverEpoch,
        roomEpoch: frame.roomEpoch,
        operationId: frame.operationId,
        text: frame.text,
      }));
    } catch {
      verdictOfPage = false;
    }
    if (verdictOfPage !== true) {
      observe(verdictOfPage);
      entry.state = 'REFUSED';
      closeLive(attempt, 'RECEIVER_REFUSED');
      return;
    }
    entry.state = 'ADMITTED';
    if (!liveCurrent(attempt)) return;
    acknowledge(attempt, entry).catch(() => {});
  }

  // One ACK per admitted frame, never retried or recreated. A late reply may
  // settle the in-memory entry but never restores a stream or a session.
  async function acknowledge(attempt, entry) {
    const { serverEpoch, roomEpoch, streamId, operationId, ackNonce } = entry;
    const body = JSON.stringify({ version: 1, serverEpoch, roomEpoch, streamId, operationId, ackNonce });
    entry.state = 'ACK_SENT';
    const reply = await requestOnce('/api/live/acks', postInit(body, attempt.binding.csrfToken));
    if (reply?.status === 200 && parseLiveAck(reply.json, entry)) {
      entry.state = 'CLIENT_REPORTED_RECEIVED';
      return;
    }
    entry.state = 'ACK_UNKNOWN';
    const error = parseLiveError(reply);
    if (error && (error.serverEpoch !== attempt.binding.serverEpoch || SESSION_LOSS.has(error.code))) {
      invalidate(attempt.binding.gen);
    }
  }

  function disconnectLive() {
    if (live) closeLive(live, 'USER');
    return liveView;
  }

  async function sendLive(text) {
    if (liveSending) return result('BUSY');
    if (!isLetterText(text)) return result('INVALID_INPUT');
    if (session.status !== 'AUTHENTICATED') return result('UNAVAILABLE', { reason: 'NO_SESSION' });
    const gap = capabilityGap();
    if (gap) return result('UNAVAILABLE', { reason: gap });
    const attempt = live;
    if (!attempt || !liveCurrent(attempt)) return result('UNAVAILABLE', { reason: 'NOT_CONNECTED' });
    const { binding, stream } = attempt;
    const stillOpen = () => {
      if (!isCurrent(binding)) return 'SESSION_CHANGED';
      return liveCurrent(attempt) ? null : 'NOT_CONNECTED';
    };
    liveSending = true;
    let operation = null;
    let dispatched = false;
    try {
      const clientMessageId = randomUUID();
      if (!clientMessageId) return result('UNAVAILABLE', { reason: 'CRYPTO_UNAVAILABLE' });
      const { serverEpoch, roomEpoch, streamId } = stream;
      operation = Object.freeze({ serverEpoch, roomEpoch, clientMessageId, state: 'UNKNOWN' });
      const body = JSON.stringify({ version: 1, serverEpoch, roomEpoch, streamId, clientMessageId, text });
      if (utf8Length(body) > LIMITS.bytes) return result('INVALID_INPUT');

      const written = await withOperationsLock(() => stillOpen() ?? liveRecords.append(operation), LIVE_OPERATIONS_LOCK);
      if (written !== 'WRITTEN') {
        return result('UNAVAILABLE', { reason: written === LOCK_FAILED ? 'WRITE_FAILED' : written });
      }
      // Recheck immediately before the only dispatch; nothing awaits in between.
      if (stillOpen()) return result('NOT_SENT', { operation });
      dispatched = true;
      const reply = await requestOnce('/api/live/messages', postInit(body, binding.csrfToken));
      return await settleLiveSubmission(binding, operation, reply);
    } catch {
      return dispatched
        ? result('UNKNOWN', { operation: liveRecords.find(operation) ?? operation })
        : result('UNAVAILABLE', { reason: 'WRITE_FAILED' });
    } finally {
      liveSending = false;
    }
  }

  // Updates only the historical operation fact; never restores a session or stream.
  async function settleLiveSubmission(binding, operation, reply) {
    const error = parseLiveError(reply);
    if (error && (error.serverEpoch !== binding.serverEpoch || SESSION_LOSS.has(error.code))) invalidate(binding.gen);

    let state = null;
    let fields = {};
    const accepted = reply && (reply.status === 202 || reply.status === 200) ? parseLiveAccepted(reply.json, operation) : null;
    if (accepted) {
      state = 'ACCEPTED_VOLATILE';
      fields = { acceptedAt: accepted.acceptedAt };
    } else if (isLiveRejection(error, operation)) {
      state = 'REJECTED';
      fields = { code: error.code };
    }
    if (!state) return result('UNKNOWN', { operation: liveRecords.find(operation) ?? operation });

    const persisted = await withOperationsLock(() => liveRecords.upgrade(operation, state), LIVE_OPERATIONS_LOCK);
    if (persisted === 'UPDATED' || persisted === 'UNCHANGED') {
      return result(state, { operation: Object.freeze({ ...operation, state }), ...fields });
    }
    return result(persisted === 'CONFLICT' ? 'CONFLICT' : 'UNKNOWN', { operation: liveRecords.find(operation) ?? operation });
  }

  async function queryLiveReceipt(request) {
    const key = readLiveKey(request);
    if (!key) return result('INVALID_INPUT');
    if (session.status !== 'AUTHENTICATED') return result('UNAVAILABLE', { reason: 'NO_SESSION' });
    const gen = generation;
    const sessionEpoch = session.serverEpoch;
    const path = `/api/live/receipts/${key.clientMessageId}?serverEpoch=${key.serverEpoch}&roomEpoch=${key.roomEpoch}`;
    const reply = await requestOnce(path, getInit());
    try {
      const ok = reply?.status === 200;
      const accepted = ok ? parseLiveAccepted(reply.json, key) : null;
      if (accepted) {
        const persisted = await withOperationsLock(() => liveRecords.upgrade(key, 'ACCEPTED_VOLATILE'), LIVE_OPERATIONS_LOCK);
        if (persisted === 'CONFLICT') return result('CONFLICT', { operation: liveRecords.find(key) });
        if (persisted === 'UPDATED' || persisted === 'UNCHANGED' || persisted === 'MISSING') {
          return result('CONFIRMED', { operation: liveRecords.find(key), acceptedAt: accepted.acceptedAt });
        }
        return result('UNKNOWN', { operation: liveRecords.find(key) });
      }
      const unknown = ok ? parseLiveReceiptUnknown(reply.json, key) : null;
      const error = parseLiveError(reply);
      const currentEpoch = unknown?.serverEpoch ?? error?.serverEpoch;
      if ((currentEpoch && currentEpoch !== sessionEpoch) || (error && SESSION_LOSS.has(error.code))) invalidate(gen);
      // Historical acceptance proves nothing about current readability; UNKNOWN never downgrades it.
      return result(unknown ? 'NOT_CONFIRMED' : 'UNKNOWN', { operation: liveRecords.find(key) });
    } catch {
      return result('UNKNOWN', { operation: null });
    }
  }

  function listLiveOperations() {
    const read = liveRecords.read();
    if (!read.ok) return result('UNAVAILABLE', { reason: read.reason });
    const appendBlocked = capabilityGap() ?? (liveRecords.canAppend(read.operations) ? null : 'STORAGE_FULL');
    return result('OK', { operations: Object.freeze(read.operations), appendBlocked });
  }

  return Object.freeze({
    refreshSession,
    pair,
    logout,
    submit,
    queryReceipt,
    listOperations,
    getSession: sessionView,
    connectLive,
    disconnectLive,
    getLiveState: () => liveView,
    sendLive,
    queryLiveReceipt,
    listLiveOperations,
  });
}
