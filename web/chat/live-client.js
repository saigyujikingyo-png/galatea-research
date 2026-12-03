// Galatea live conversation protocol: browser ES module, no dependencies, no DOM,
// no network and no authentication state.
//
// client.js stays the only session coordinator and owns every request. This
// module only checks the frozen live wire v1, parses the restricted event
// stream incrementally and keeps the two bounded live ledgers: the persisted,
// metadata-only uplink records and the in-memory received-frame map. It never
// sees cookies or the CSRF value and never persists message text or nonces.

export const LIVE_OPERATIONS_KEY = 'galatea.chat.live.operations.v1';
export const LIVE_OPERATIONS_LOCK = 'galatea.chat.live.operations.v1';
export const LIVE_RECEIVER_LOCK = 'galatea.chat.live.receiver.v1';
export const LIVE_LIMITS = Object.freeze({
  textUnits: 4096,
  textBytes: 16384,
  operations: 64,
  operationBytes: 32768,
  frameBytes: 32768,
  streamBytes: 3 * 1024 * 1024,
  streamFrames: 512,
  receivedFrames: 64,
  receivedBytes: 1024 * 1024,
  idleMs: 20000,
  lifetimeMs: 30 * 60 * 1000,
});

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const NONCE = /^[A-Za-z0-9_-]{43}$/;
const EVENT_STREAM = /^text\/event-stream(?:[ \t]*;[ \t]*charset=(?:utf-8|"utf-8"))?$/i;
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;
const STATES = ['UNKNOWN', 'ACCEPTED_VOLATILE', 'REJECTED'];
const ERROR_CODES = new Map([
  [400, ['INVALID_REQUEST']],
  [401, ['UNAUTHENTICATED']],
  [403, ['CSRF_DENIED', 'ROUTE_DENIED']],
  [409, ['EPOCH_CHANGED', 'IDEMPOTENCY_CONFLICT', 'LIVE_BUSY', 'LIVE_STALE']],
  [429, ['CAPACITY']],
  [503, ['UNAVAILABLE']],
]);
// Definite no-acceptance replies. Every 409, 5xx or mismatched reply stays UNKNOWN.
const REJECTIONS = new Set([
  '400:INVALID_REQUEST',
  '401:UNAUTHENTICATED',
  '403:CSRF_DENIED',
  '403:ROUTE_DENIED',
  '429:CAPACITY',
]);
const SIZE_PROBE = Object.freeze({
  serverEpoch: '00000000-0000-0000-0000-000000000000',
  roomEpoch: '00000000-0000-0000-0000-000000000000',
  clientMessageId: '00000000-0000-0000-0000-000000000000',
  state: 'ACCEPTED_VOLATILE',
});
// Received entries are sized with the longest state they can ever hold.
const WIDEST_RECEIVED_STATE = 'CLIENT_REPORTED_RECEIVED';
const KEEPALIVE = ': keepalive';
const KEEPALIVE_FRAME = Object.freeze({ kind: 'KEEPALIVE' });
const DATA_PREFIX = 'data: {';
const LF = 0x0a;
const CR = 0x0d;
const encoder = new TextEncoder();
const frameDecoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

const utf8Length = (value) => encoder.encode(value).byteLength;
const isUuid = (value) => typeof value === 'string' && UUID.test(value);
const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);

function hasExactKeys(value, keys) {
  if (!isObject(value)) return false;
  const own = Object.keys(value);
  return own.length === keys.length && keys.every((key) => Object.hasOwn(value, key));
}

function isWellFormed(text) {
  return typeof text.isWellFormed === 'function' ? text.isWellFormed() : !LONE_SURROGATE.test(text);
}

export function isLiveText(text) {
  return typeof text === 'string'
    && /\S/.test(text)
    && text.length <= LIVE_LIMITS.textUnits
    && isWellFormed(text)
    && utf8Length(text) <= LIVE_LIMITS.textBytes;
}

export function isEventStream(response) {
  try {
    const type = response.headers.get('content-type');
    const encoding = response.headers.get('content-encoding');
    return typeof type === 'string' && EVENT_STREAM.test(type) && (encoding === null || /^identity$/i.test(encoding));
  } catch {
    return false;
  }
}

// ---- Restricted event stream -------------------------------------------------
// Only two frames exist: `data: <one-line JSON object>` LF LF and `: keepalive`
// LF LF. No CR, id, retry, event, multiline data or other comment. Chunks are
// split or coalesced arbitrarily: bytes are buffered until a whole frame is
// present, so the outcome never depends on network chunk boundaries.

function parseFrame(bytes) {
  if (bytes.includes(CR)) return null;
  let line;
  try {
    line = frameDecoder.decode(bytes);
  } catch {
    return null;
  }
  if (line === KEEPALIVE) return KEEPALIVE_FRAME;
  if (!line.startsWith(DATA_PREFIX)) return null;
  let value;
  try {
    value = JSON.parse(line.slice(DATA_PREFIX.length - 1));
  } catch {
    return null;
  }
  return isObject(value) ? Object.freeze({ kind: 'DATA', value }) : null;
}

function join(first, second) {
  const bytes = new Uint8Array(first.byteLength + second.byteLength);
  bytes.set(first, 0);
  bytes.set(second, first.byteLength);
  return bytes;
}

// push(chunk) returns { frames, error }. frames complete before a failure are
// still returned in order; after any error the reader stays failed.
// error: PROTOCOL (malformed or oversized frame) | STREAM_LIMIT (3 MiB or 512 frames).
export function createFrameReader() {
  let pending = new Uint8Array(0);
  let total = 0;
  let count = 0;
  let failure = null;

  function push(chunk) {
    const frames = [];
    if (failure) return { frames, error: failure };
    const bytes = new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    const room = LIVE_LIMITS.streamBytes - total;
    const usable = bytes.byteLength > room ? bytes.subarray(0, room) : bytes;
    total += usable.byteLength;
    const buffer = pending.byteLength === 0 ? usable : join(pending, usable);
    let start = 0;
    let error = null;
    for (;;) {
      const end = buffer.indexOf(LF, start);
      if (end < 0) {
        // Even two more LF bytes could not keep this frame within its bound.
        if (buffer.byteLength - start > LIVE_LIMITS.frameBytes - 2) error = 'PROTOCOL';
        break;
      }
      if (end - start + 2 > LIVE_LIMITS.frameBytes) {
        error = 'PROTOCOL';
        break;
      }
      if (end + 1 >= buffer.byteLength) break;
      if (buffer[end + 1] !== LF) {
        error = 'PROTOCOL';
        break;
      }
      const frame = parseFrame(buffer.subarray(start, end));
      if (!frame) {
        error = 'PROTOCOL';
        break;
      }
      count += 1;
      if (count > LIVE_LIMITS.streamFrames) {
        error = 'STREAM_LIMIT';
        break;
      }
      frames.push(frame);
      start = end + 2;
    }
    if (!error && usable !== bytes) error = 'STREAM_LIMIT';
    if (error) {
      failure = error;
      pending = new Uint8Array(0);
    } else {
      pending = buffer.slice(start);
    }
    return { frames, error };
  }

  return Object.freeze({ push });
}

// READY proves transport only. All three identifiers are distinct canonical UUIDs.
export function parseReady(value, serverEpoch) {
  if (!hasExactKeys(value, ['version', 'kind', 'serverEpoch', 'roomEpoch', 'streamId'])) return null;
  if (value.version !== 1 || value.kind !== 'READY' || value.serverEpoch !== serverEpoch) return null;
  const { roomEpoch, streamId } = value;
  if (!isUuid(roomEpoch) || !isUuid(streamId) || new Set([serverEpoch, roomEpoch, streamId]).size !== 3) return null;
  return Object.freeze({ serverEpoch, roomEpoch, streamId });
}

export function parsePublicText(value, stream) {
  if (!hasExactKeys(value, ['version', 'kind', 'serverEpoch', 'roomEpoch', 'streamId', 'operationId', 'text', 'ackNonce'])) {
    return null;
  }
  if (value.version !== 1 || value.kind !== 'PUBLIC_TEXT') return null;
  if (value.serverEpoch !== stream.serverEpoch || value.roomEpoch !== stream.roomEpoch || value.streamId !== stream.streamId) {
    return null;
  }
  const { operationId, text, ackNonce } = value;
  if (!isUuid(operationId) || !isLiveText(text) || typeof ackNonce !== 'string' || !NONCE.test(ackNonce)) return null;
  return Object.freeze({ ...stream, operationId, text, ackNonce });
}

// ---- Live replies -----------------------------------------------------------------

export function parseLiveError(reply) {
  const json = reply?.json;
  if (!hasExactKeys(json, ['version', 'serverEpoch', 'roomEpoch', 'error'])) return null;
  if (json.version !== 1 || !isUuid(json.serverEpoch)) return null;
  if (json.roomEpoch !== null && !isUuid(json.roomEpoch)) return null;
  if (!hasExactKeys(json.error, ['code'])) return null;
  const code = json.error.code;
  if (!ERROR_CODES.get(reply.status)?.includes(code)) return null;
  return { status: reply.status, code, serverEpoch: json.serverEpoch, roomEpoch: json.roomEpoch };
}

// A rejection settles an operation only when both epochs match its dispatch.
export function isLiveRejection(error, operation) {
  return error !== null
    && error.serverEpoch === operation.serverEpoch
    && error.roomEpoch === operation.roomEpoch
    && REJECTIONS.has(`${error.status}:${error.code}`);
}

// Accepted shape for both the live message POST and the receipt query.
export function parseLiveAccepted(json, key) {
  if (!hasExactKeys(json, ['version', 'serverEpoch', 'roomEpoch', 'clientMessageId', 'kind', 'messageId', 'acceptedAt'])) {
    return null;
  }
  if (json.version !== 1 || json.kind !== 'ACCEPTED_VOLATILE') return null;
  if (json.serverEpoch !== key.serverEpoch || json.roomEpoch !== key.roomEpoch) return null;
  if (json.clientMessageId !== key.clientMessageId) return null;
  if (!isUuid(json.messageId) || json.messageId === json.clientMessageId) return null;
  if (!Number.isSafeInteger(json.acceptedAt) || json.acceptedAt < 0) return null;
  return { acceptedAt: json.acceptedAt };
}

export function parseLiveReceiptUnknown(json, key) {
  if (!hasExactKeys(json, ['version', 'serverEpoch', 'requestServerEpoch', 'requestRoomEpoch', 'clientMessageId', 'kind'])) {
    return null;
  }
  if (json.version !== 1 || json.kind !== 'UNKNOWN' || !isUuid(json.serverEpoch)) return null;
  if (json.requestServerEpoch !== key.serverEpoch || json.requestRoomEpoch !== key.roomEpoch) return null;
  if (json.clientMessageId !== key.clientMessageId) return null;
  return { serverEpoch: json.serverEpoch };
}

export function parseLiveAck(json, entry) {
  return hasExactKeys(json, ['version', 'serverEpoch', 'roomEpoch', 'operationId', 'kind'])
    && json.version === 1
    && json.kind === 'CLIENT_REPORTED_RECEIVED'
    && json.serverEpoch === entry.serverEpoch
    && json.roomEpoch === entry.roomEpoch
    && json.operationId === entry.operationId;
}

// ---- Persisted uplink records (metadata only) --------------------------------------

const sameLiveKey = (a, b) => a.serverEpoch === b.serverEpoch
  && a.roomEpoch === b.roomEpoch
  && a.clientMessageId === b.clientMessageId;

function parseLiveRecord(value) {
  if (!hasExactKeys(value, ['serverEpoch', 'roomEpoch', 'clientMessageId', 'state'])) return null;
  const { serverEpoch, roomEpoch, clientMessageId, state } = value;
  if (!isUuid(serverEpoch) || !isUuid(roomEpoch) || !isUuid(clientMessageId) || !STATES.includes(state)) return null;
  return Object.freeze({ serverEpoch, roomEpoch, clientMessageId, state });
}

export function readLiveKey(request) {
  if (!isObject(request)) return null;
  const { serverEpoch, roomEpoch, clientMessageId } = request;
  if (!isUuid(serverEpoch) || !isUuid(roomEpoch) || !isUuid(clientMessageId)) return null;
  return Object.freeze({ serverEpoch, roomEpoch, clientMessageId });
}

function serialize(operations) {
  return JSON.stringify({
    version: 1,
    operations: operations.map(({ serverEpoch, roomEpoch, clientMessageId, state }) => (
      { serverEpoch, roomEpoch, clientMessageId, state }
    )),
  });
}

// Same discipline as the letter records: strict read, write and readback, no
// eviction, cleanup or migration. Callers hold the live operations Web Lock.
export function createLiveRecords(storage) {
  function read() {
    const invalid = { ok: false, reason: 'STORAGE_INVALID' };
    if (!storage) return { ok: false, reason: 'STORAGE_UNAVAILABLE' };
    let raw;
    try {
      raw = storage.getItem(LIVE_OPERATIONS_KEY);
    } catch {
      return { ok: false, reason: 'STORAGE_UNAVAILABLE' };
    }
    if (raw === null) return { ok: true, operations: [] };
    if (typeof raw !== 'string' || utf8Length(raw) > LIVE_LIMITS.operationBytes) return invalid;
    let json;
    try {
      json = JSON.parse(raw);
    } catch {
      return invalid;
    }
    if (!hasExactKeys(json, ['version', 'operations']) || json.version !== 1) return invalid;
    if (!Array.isArray(json.operations) || json.operations.length > LIVE_LIMITS.operations) return invalid;
    const operations = [];
    for (const item of json.operations) {
      const record = parseLiveRecord(item);
      if (!record || operations.some((known) => sameLiveKey(known, record))) return invalid;
      operations.push(record);
    }
    return { ok: true, operations };
  }

  const fits = (operations) => operations.length <= LIVE_LIMITS.operations
    && utf8Length(serialize(operations)) <= LIVE_LIMITS.operationBytes;

  function write(operations) {
    if (!fits(operations)) return 'STORAGE_FULL';
    const serialized = serialize(operations);
    try {
      storage.setItem(LIVE_OPERATIONS_KEY, serialized);
      return storage.getItem(LIVE_OPERATIONS_KEY) === serialized ? 'WRITTEN' : 'WRITE_FAILED';
    } catch {
      return 'WRITE_FAILED';
    }
  }

  function append(operation) {
    const current = read();
    if (!current.ok) return current.reason;
    if (current.operations.some((known) => known.clientMessageId === operation.clientMessageId)) return 'CRYPTO_UNAVAILABLE';
    return write([...current.operations, operation]);
  }

  // UNKNOWN may become one terminal state; terminal states never change.
  function upgrade(key, state) {
    const current = read();
    if (!current.ok) return 'FAILED';
    const index = current.operations.findIndex((known) => sameLiveKey(known, key));
    if (index < 0) return 'MISSING';
    const prior = current.operations[index].state;
    if (prior === state) return 'UNCHANGED';
    if (prior !== 'UNKNOWN') return 'CONFLICT';
    const next = current.operations.map((known, i) => (i === index ? { ...known, state } : known));
    return write(next) === 'WRITTEN' ? 'UPDATED' : 'FAILED';
  }

  function find(key) {
    const current = read();
    return current.ok ? current.operations.find((known) => sameLiveKey(known, key)) ?? null : null;
  }

  const canAppend = (operations) => fits([...operations, SIZE_PROBE]);

  return Object.freeze({ read, append, upgrade, find, canAppend });
}

// ---- Received frames (page memory only) --------------------------------------------
// Keyed by (serverEpoch, roomEpoch, operationId); at most 64 entries and 1 MiB of
// serialized IDs, text, nonce and state. Nothing is evicted: a full map refuses.

export function createReceivedFrames() {
  const entries = new Map();
  let bytes = 2; // serialized as one JSON array: '[' + entries joined by ',' + ']'

  // verdict: NEW{entry} | DUPLICATE | CONFLICT | FULL. An existing entry is never changed.
  function admit(frame) {
    const { serverEpoch, roomEpoch, streamId, operationId, text, ackNonce } = frame;
    const key = JSON.stringify([serverEpoch, roomEpoch, operationId]);
    const prior = entries.get(key);
    if (prior) {
      const same = prior.text === text && prior.ackNonce === ackNonce && prior.streamId === streamId;
      return { verdict: same ? 'DUPLICATE' : 'CONFLICT', entry: null };
    }
    const size = utf8Length(JSON.stringify({
      serverEpoch, roomEpoch, streamId, operationId, text, ackNonce, state: WIDEST_RECEIVED_STATE,
    }));
    const total = bytes + size + (entries.size === 0 ? 0 : 1);
    if (entries.size >= LIVE_LIMITS.receivedFrames || total > LIVE_LIMITS.receivedBytes) return { verdict: 'FULL', entry: null };
    const entry = { serverEpoch, roomEpoch, streamId, operationId, text, ackNonce, state: 'DELIVERING' };
    entries.set(key, entry);
    bytes = total;
    return { verdict: 'NEW', entry };
  }

  return Object.freeze({ admit });
}
