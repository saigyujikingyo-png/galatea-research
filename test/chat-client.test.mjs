import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createChatClient } from '../web/chat/client.js';

// Independently written before reading the UI implementation. Contract 58cd9bef.
// Every account, response, message and credential-like value below is synthetic.
// The author chooses the public return union: assertions use HTTP/storage effects.
const KEY = 'galatea.chat.operations.v1';
const uuid = n => `00000000-0000-4000-8000-${n.toString(16).padStart(12, '0')}`;
const EPOCH = uuid(100), NEXT_EPOCH = uuid(101), CSRF = 's'.repeat(43);
const TEXT = 'SYNTHETIC_PRIVATE_LETTER\n<not-html> 原样保留。';
const auth = (extra = {}) => ({ version: 1, serverEpoch: EPOCH, state: 'authenticated', csrfToken: CSRF,
  sender: { id: 'synthetic:sender', displayName: '合成发件人' },
  channel: { id: 'synthetic:inbox', displayName: '合成收件箱' }, ...extra });
const anonymous = (extra = {}) => ({ version: 1, serverEpoch: EPOCH, state: 'anonymous', csrfToken: 'a'.repeat(43), ...extra });
const json = (value, status = 200, headers = {}) => new Response(JSON.stringify(value),
  { status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store', ...headers } });
const error = (status, code, serverEpoch = EPOCH) => json({ version: 1, serverEpoch, error: { code } }, status);
const tick = () => new Promise(resolve => setImmediate(resolve));
const scenario = (name, body) => test(name, { timeout: 2000 }, body);
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function outcome(action) {
  try { return { returned: true, value: await action() }; }
  catch (value) { return { returned: false, value }; }
}
async function until(condition) {
  const start = performance.now();
  while (!condition()) {
    if (performance.now() - start > 500) assert.fail('synthetic operation did not reach its observed boundary');
    await tick();
  }
}

// A shared implementation of the public Web Locks scheduling semantics. Tests
// deliberately hold this lock to expose session changes while submit is waiting.
function lockFixture() {
  let tail = Promise.resolve(), held = 0;
  const calls = [], control = { afterRelease: undefined };
  const api = { request(name, options, callback) {
    if (typeof options === 'function') { callback = options; options = {}; }
    options ??= {};
    calls.push({ name, options });
    assert.equal(name, KEY); assert.equal(options.mode ?? 'exclusive', 'exclusive'); assert.notEqual(options.steal, true);
    const previous = tail, release = deferred();
    tail = previous.then(() => release.promise);
    return previous.then(async () => {
      held++; assert.equal(held, 1);
      try { return await callback({ name, mode: 'exclusive' }); }
      finally { held--; release.resolve(); control.afterRelease?.(); }
    });
  } };
  return { api, calls, control, get held() { return held; }, async hold() {
    const entered = deferred(), release = deferred();
    const complete = api.request(KEY, () => { entered.resolve(); return release.promise; });
    await entered.promise;
    return { release: () => release.resolve(), complete };
  } };
}
function storageFixture(locks, initial = null) {
  let raw = initial;
  const writes = [], events = [];
  const control = { failRead: false, failWrite: false, failReadback: false };
  const api = {
    getItem(key) {
      assert.equal(key, KEY); events.push('read');
      if (control.failRead || (control.failReadback && writes.length > 0)) throw Error('SYNTHETIC_STORAGE_READ_FAILURE');
      return raw;
    },
    setItem(key, value) {
      assert.equal(key, KEY); assert.equal(locks.held, 1, 'every metadata mutation must use the shared lock');
      assert.equal(typeof value, 'string'); events.push('write');
      if (control.failWrite) throw Error('SYNTHETIC_STORAGE_WRITE_FAILURE');
      writes.push(value); raw = value;
    },
    removeItem() { assert.fail('operation history must not be deleted'); },
    clear() { assert.fail('operation history must not be cleared'); },
  };
  return { api, writes, events, control, get raw() { return raw; },
    operations: () => raw === null ? [] : JSON.parse(raw).operations };
}
function world(options = {}) {
  const locks = options.locks ?? lockFixture();
  const storage = options.storage ?? storageFixture(locks, options.initial ?? null);
  const requests = [], accepted = new Map();
  let session = options.session ?? auth(), sequence = options.seed ?? 1000;
  const control = { route: options.route, session: next => { session = next; } };
  const crypto = options.crypto ?? { randomUUID: () => uuid(++sequence) };
  function receipt(request) {
    const body = request.body, key = `${body.serverEpoch}/${body.clientMessageId}`;
    if (!accepted.has(key)) accepted.set(key, { version: 1, serverEpoch: body.serverEpoch,
      clientMessageId: body.clientMessageId, kind: 'ACCEPTED_VOLATILE', messageId: uuid(20000 + accepted.size), acceptedAt: 100_000 });
    return { ...accepted.get(key) };
  }
  const fetch = async (input, init) => {
    const native = input instanceof Request ? new Request(input, init) : new Request(new URL(input, 'https://synthetic.invalid'), init);
    const req = { input, url: new URL(native.url), method: native.method, headers: native.headers,
      credentials: native.credentials, cache: native.cache, redirect: native.redirect,
      rawBody: '', body: null, signal: native.signal,
      dispatchStorage: storage.raw, dispatchLastStorageEvent: storage.events.at(-1), dispatchLockHeld: locks.held };
    // Count dispatch before body decoding: a malformed request must not look
    // like zero HTTP merely because the synthetic server cannot parse it.
    requests.push(req);
    req.rawBody = native.method === 'GET' ? '' : await native.text();
    req.body = req.rawBody === '' ? null : JSON.parse(req.rawBody);
    if (control.route) {
      const result = control.route(req, { receipt, storage, requests });
      if (result !== undefined) return await result;
    }
    if (req.url.pathname === '/api/session' && req.method === 'GET') return json(session);
    if (req.url.pathname === '/api/session' && req.method === 'POST') {
      session = auth({ csrfToken: 'p'.repeat(43) }); return json(session);
    }
    if (req.url.pathname === '/api/logout' && req.method === 'POST') {
      session = anonymous({ csrfToken: 'l'.repeat(43) }); return json(session);
    }
    if (req.url.pathname === '/api/inbox' && req.method === 'POST') return json(receipt(req), 202);
    if (req.url.pathname.startsWith('/api/inbox/receipts/') && req.method === 'GET') {
      const clientMessageId = decodeURIComponent(req.url.pathname.split('/').at(-1));
      const requestServerEpoch = req.url.searchParams.get('serverEpoch');
      return json(accepted.get(`${requestServerEpoch}/${clientMessageId}`) ??
        { version: 1, serverEpoch: EPOCH, requestServerEpoch, clientMessageId, kind: 'UNKNOWN' });
    }
    assert.fail(`unexpected synthetic HTTP route: ${req.method} ${req.url.pathname}`);
  };
  return { requests, storage, locks, control, receipt,
    inbox: () => requests.filter(r => r.method === 'POST' && r.url.pathname === '/api/inbox'),
    client: (extra = {}) => createChatClient({ fetch, storage: storage.api, locks: locks.api, crypto,
      timeoutMs: options.timeoutMs ?? 200, ...extra }) };
}
async function signedIn(w) { const client = w.client(); await outcome(() => client.refreshSession()); return client; }
function onlyState(w, state) {
  assert.equal(w.storage.operations().length, 1); assert.equal(w.storage.operations()[0].state, state);
}
function metadataOnly(storage) {
  for (const encoded of storage.writes) {
    const value = JSON.parse(encoded);
    assert.deepEqual(Object.keys(value).sort(), ['operations', 'version']); assert.equal(value.version, 1);
    assert(Buffer.byteLength(encoded, 'utf8') <= 32768); assert(value.operations.length <= 64);
    for (const operation of value.operations) {
      assert.deepEqual(Object.keys(operation).sort(), ['clientMessageId', 'serverEpoch', 'state']);
      assert(['UNKNOWN', 'ACCEPTED_VOLATILE', 'REJECTED'].includes(operation.state));
    }
    for (const secret of [TEXT, CSRF, 'SYNTHETIC_PAIRING_PRIVATE']) assert(!encoded.includes(secret));
  }
}

scenario('an intent is persisted and read back before the single same-origin inbox POST', async () => {
  const w = world({ route: (req, f) => {
    if (req.url.pathname !== '/api/inbox') return;
    assert.deepEqual(JSON.parse(req.dispatchStorage).operations,
      [{ serverEpoch: EPOCH, clientMessageId: req.body.clientMessageId, state: 'UNKNOWN' }]);
    assert.equal(req.dispatchLastStorageEvent, 'read', 'dispatch requires verified storage readback');
    assert.equal(req.dispatchLockHeld, 0, 'network dispatch must not hold the metadata lock');
    return json(f.receipt(req), 202);
  } });
  const client = await signedIn(w);
  await outcome(() => client.submit(TEXT));
  assert.equal(w.inbox().length, 1); const request = w.inbox()[0];
  assert.deepEqual(Object.keys(request.body).sort(), ['clientMessageId', 'serverEpoch', 'text', 'version']);
  assert.equal(request.body.text, TEXT); assert.equal(request.body.serverEpoch, EPOCH);
  assert.equal(request.headers.get('x-csrf-token'), CSRF); assert.equal(request.headers.get('origin'), null);
  assert.equal(request.headers.get('authorization'), null); assert.match(request.headers.get('content-type'), /^application\/json\b/u);
  assert.equal(request.credentials, 'same-origin'); assert.equal(request.cache, 'no-store'); assert.equal(request.redirect, 'error');
  assert.equal(request.url.origin, 'https://synthetic.invalid'); onlyState(w, 'ACCEPTED_VOLATILE'); metadataOnly(w.storage);
});

scenario('pairing rotates CSRF, logout preserves operation facts, and refresh never auto-sends', async () => {
  const w = world({ session: anonymous() }), client = w.client();
  await outcome(() => client.refreshSession()); await outcome(() => client.pair('SYNTHETIC_PAIRING_PRIVATE'));
  const paired = w.requests.find(r => r.method === 'POST' && r.url.pathname === '/api/session');
  assert(paired); assert.deepEqual(paired.body, { version: 1, pairingCode: 'SYNTHETIC_PAIRING_PRIVATE' });
  assert.equal(paired.headers.get('x-csrf-token'), 'a'.repeat(43));
  await outcome(() => client.submit(TEXT)); assert.equal(w.inbox()[0].headers.get('x-csrf-token'), 'p'.repeat(43));
  const saved = w.storage.raw; await outcome(() => client.logout());
  assert.equal(w.storage.raw, saved); await outcome(() => client.submit('must not dispatch while anonymous'));
  const fresh = w.client(); await outcome(() => fresh.refreshSession()); await outcome(() => fresh.listOperations());
  assert.equal(w.inbox().length, 1); assert.equal(w.storage.raw, saved); metadataOnly(w.storage);
});
for (const [name, reply] of [
  ['non-success status', () => json(auth(), 503)],
  ['extra authority field', () => json(auth({ selfPolicy: 'synthetic-forgery' }))],
]) scenario(`a session with ${name} cannot authorize a message`, async () => {
  const w = world({ route: req => req.url.pathname === '/api/session' ? reply() : undefined }), client = w.client();
  await outcome(() => client.refreshSession()); const before = w.storage.raw;
  await outcome(() => client.submit(TEXT)); assert.equal(w.inbox().length, 0); assert.equal(w.storage.raw, before);
});

for (const text of ['', ' \n\t', 'x'.repeat(4097), 7])
scenario(`invalid text ${typeof text === 'string' ? text.length : 'nonstring'} is refused before POST or metadata mutation`, async () => {
  const w = world(), client = await signedIn(w), before = w.storage.raw;
  await outcome(() => client.submit(text)); assert.equal(w.inbox().length, 0); assert.equal(w.storage.raw, before);
});
scenario('a valid 4096-unit multibyte text is not silently narrowed or rewritten', async () => {
  const w = world(), client = await signedIn(w), text = '字'.repeat(4096);
  await outcome(() => client.submit(text)); assert.equal(w.inbox().length, 1); assert.equal(w.inbox()[0].body.text, text);
  onlyState(w, 'ACCEPTED_VOLATILE');
});

const operation = (n, state = 'UNKNOWN') => ({ serverEpoch: EPOCH, clientMessageId: uuid(n), state });
for (const [name, initial] of [
  ['full', JSON.stringify({ version: 1, operations: Array.from({ length: 64 }, (_, i) => operation(i + 1)) })],
  ['broken JSON', '{broken'],
  ['extra field', JSON.stringify({ version: 1, operations: [], body: 'synthetic forbidden value' })],
  ['invalid state', JSON.stringify({ version: 1, operations: [operation(1, 'SENT')] })],
  ['duplicate key', JSON.stringify({ version: 1, operations: [operation(1), operation(1)] })],
  ['oversized', JSON.stringify({ version: 1, operations: [] }) + ' '.repeat(32768)],
]) scenario(`${name} operation storage is preserved byte-for-byte and never permits a POST`, async () => {
  const w = world({ initial });
  await outcome(async () => { const client = await signedIn(w); await client.submit(TEXT); });
  assert.equal(w.inbox().length, 0); assert.equal(w.storage.raw, initial); assert.equal(w.storage.writes.length, 0);
});
for (const fault of ['failRead', 'failWrite', 'failReadback'])
scenario(`${fault} before intent verification prevents dispatch`, async () => {
  const w = world(); w.storage.control[fault] = true;
  await outcome(async () => { const client = await signedIn(w); await client.submit(TEXT); });
  assert.equal(w.inbox().length, 0); metadataOnly(w.storage);
});
scenario('missing Web Locks refuses dispatch instead of using an unlocked fallback', async () => {
  const w = world(); await outcome(async () => {
    const client = w.client({ locks: {} }); await client.refreshSession(); await client.submit(TEXT);
  });
  assert.equal(w.inbox().length, 0); assert.equal(w.storage.writes.length, 0);
});
scenario('two tabs share the lock and preserve both distinct intents and outcomes', async () => {
  const w = world(), first = await signedIn(w), second = await signedIn(w);
  await Promise.all([outcome(() => first.submit('synthetic A')), outcome(() => second.submit('synthetic B'))]);
  assert.equal(w.inbox().length, 2); const rows = w.storage.operations();
  assert.equal(rows.length, 2); assert.equal(new Set(rows.map(r => r.clientMessageId)).size, 2);
  assert(rows.every(r => r.state === 'ACCEPTED_VOLATILE')); assert(w.locks.calls.length >= 4); metadataOnly(w.storage);
});
scenario('an already-recorded UUID cannot be reused for a second message', async () => {
  const w = world({ crypto: { randomUUID: () => uuid(999) } }), client = await signedIn(w);
  await outcome(() => client.submit('synthetic original')); const saved = w.storage.raw;
  await outcome(() => client.submit('synthetic different body'));
  assert.equal(w.inbox().length, 1); assert.equal(w.storage.raw, saved);
});

const uncertain = [
  ['conflict', () => error(409, 'IDEMPOTENCY_CONFLICT')],
  ['epoch rejection', () => error(409, 'EPOCH_CHANGED', NEXT_EPOCH)],
  ['server fault', () => error(500, 'UNAVAILABLE')],
  ['unavailable', () => error(503, 'UNAVAILABLE')],
  ['cross-epoch rejection', () => error(403, 'ROUTE_DENIED', NEXT_EPOCH)],
  ['wrong endpoint error', () => error(401, 'PAIRING_DENIED')],
  ['unknown error', () => error(400, 'SYNTHETIC_UNRECOGNIZED')],
  ['wrong success status', (req, f) => json(f.receipt(req), 201)],
  ['wrong epoch', (req, f) => json({ ...f.receipt(req), serverEpoch: NEXT_EPOCH }, 202)],
  ['wrong client ID', (req, f) => json({ ...f.receipt(req), clientMessageId: uuid(9999) }, 202)],
  ['extra body field', (req, f) => json({ ...f.receipt(req), body: 'forbidden response field' }, 202)],
  ['invalid server ID', (req, f) => json({ ...f.receipt(req), messageId: 'not-a-uuid' }, 202)],
  ['malformed JSON', () => new Response('{', { status: 202, headers: { 'content-type': 'application/json' } })],
];
for (const [name, reply] of uncertain)
scenario(`${name} preserves UNKNOWN and never retries`, async () => {
  const w = world({ route: (req, f) => req.url.pathname === '/api/inbox' ? reply(req, f) : undefined });
  const client = await signedIn(w); await outcome(() => client.submit(TEXT));
  assert.equal(w.inbox().length, 1); onlyState(w, 'UNKNOWN'); await tick(); assert.equal(w.inbox().length, 1);
});
for (const [status, code] of [[400, 'INVALID_REQUEST'], [401, 'UNAUTHENTICATED'], [403, 'CSRF_DENIED'], [403, 'ROUTE_DENIED'], [429, 'CAPACITY']])
scenario(`${status} ${code} is a definite same-epoch rejection, never a replay grant`, async () => {
  const w = world({ route: req => req.url.pathname === '/api/inbox' ? error(status, code) : undefined });
  const client = await signedIn(w); await outcome(() => client.submit(TEXT));
  onlyState(w, 'REJECTED'); assert.equal(w.inbox().length, 1);
});

for (const contentLength of [null, '1'])
scenario(`streamed response over 32KiB is refused with Content-Length ${contentLength}`, async () => {
  let cancelled = 0;
  const w = world({ route: (req, f) => {
    if (req.url.pathname !== '/api/inbox') return;
    const body = JSON.stringify(f.receipt(req));
    const bytes = new TextEncoder().encode(body + ' '.repeat(32769 - Buffer.byteLength(body)));
    const stream = new ReadableStream({ start(controller) { controller.enqueue(bytes); }, cancel() { cancelled++; } });
    return new Response(stream, { status: 202, headers: { 'content-type': 'application/json',
      ...(contentLength === null ? {} : { 'content-length': contentLength }) } });
  } });
  const client = await signedIn(w); await outcome(() => client.submit(TEXT));
  onlyState(w, 'UNKNOWN'); assert.equal(w.inbox().length, 1); assert.equal(cancelled, 1);
});
scenario('the exact 32KiB response boundary remains usable', async () => {
  const w = world({ route: (req, f) => {
    if (req.url.pathname !== '/api/inbox') return;
    const body = JSON.stringify(f.receipt(req));
    return new Response(body + ' '.repeat(32768 - Buffer.byteLength(body)),
      { status: 202, headers: { 'content-type': 'application/json' } });
  } });
  const client = await signedIn(w); await outcome(() => client.submit(TEXT)); onlyState(w, 'ACCEPTED_VOLATILE');
});
for (const late of ['success', 'rejection'])
scenario(`an abort-ignoring fetch ${late} after the deadline cannot upgrade UNKNOWN`, async () => {
  const pending = deferred(); let captured;
  const w = world({ timeoutMs: 20, route: (req, f) => {
    if (req.url.pathname !== '/api/inbox') return;
    captured = { req, f }; return pending.promise;
  } });
  const client = await signedIn(w), call = outcome(() => client.submit(TEXT));
  await until(() => captured !== undefined); await call; onlyState(w, 'UNKNOWN');
  assert.equal(captured.req.signal.aborted, true);
  if (late === 'success') pending.resolve(json(captured.f.receipt(captured.req), 202));
  else pending.reject(Error('SYNTHETIC_LATE_FETCH_REJECTION'));
  await tick(); await tick(); onlyState(w, 'UNKNOWN'); assert.equal(w.inbox().length, 1);
});
scenario('the deadline includes a stalled native body and does not await noncooperative cancellation', async () => {
  const cleanup = deferred(); let controller, cancelled = 0, captured;
  const w = world({ timeoutMs: 20, route: (req, f) => {
    if (req.url.pathname !== '/api/inbox') return;
    captured = { req, f };
    return new Response(new ReadableStream({ start(value) { controller = value; },
      cancel() { cancelled++; return cleanup.promise; } }), { status: 202, headers: { 'content-type': 'application/json' } });
  } });
  const client = await signedIn(w);
  try {
    await outcome(() => client.submit(TEXT)); onlyState(w, 'UNKNOWN'); assert.equal(cancelled, 1);
    // A closed/cancelled native stream refuses these late bytes; if it is still
    // readable, they must nevertheless not authorize a late metadata upgrade.
    try { controller.enqueue(new TextEncoder().encode(JSON.stringify(captured.f.receipt(captured.req)))); controller.close(); } catch { /* native cancellation */ }
    await tick(); onlyState(w, 'UNKNOWN'); assert.equal(w.inbox().length, 1);
  } finally { cleanup.resolve(); }
});
scenario('failure to persist an accepted response retains the prior UNKNOWN record', async () => {
  const w = world({ route: (req, f) => {
    if (req.url.pathname !== '/api/inbox') return;
    assert.equal(f.storage.operations()[0].state, 'UNKNOWN'); f.storage.control.failWrite = true;
    return json(f.receipt(req), 202);
  } });
  const client = await signedIn(w); await outcome(() => client.submit(TEXT));
  onlyState(w, 'UNKNOWN'); assert.equal(w.inbox().length, 1); metadataOnly(w.storage);
});

scenario('an in-flight GET cannot defeat a logout that actually starts', async t => {
  const old = deferred(); let gets = 0;
  const w = world({ route: req => req.url.pathname === '/api/session' && req.method === 'GET' && ++gets === 2 ? old.promise : undefined });
  const client = await signedIn(w), refresh = outcome(() => client.refreshSession());
  await until(() => gets === 2); const attempted = await outcome(() => client.logout());
  const dispatched = w.requests.filter(r => r.url.pathname === '/api/logout').length;
  assert(dispatched <= 1);
  old.resolve(json(auth())); await refresh;
  if (dispatched === 0) {
    // The frozen contract permits conservative session serialization. Its
    // author-defined outcome must be reviewed as refusal/busy, not logged out.
    t.diagnostic(`logout serialized behind GET; inspect the finite outcome: ${JSON.stringify(attempted)}`);
    await outcome(() => client.logout());
  }
  assert.equal(w.requests.filter(r => r.url.pathname === '/api/logout').length, 1);
  await outcome(() => client.submit(TEXT));
  assert.equal(w.inbox().length, 0); assert.equal(w.storage.operations().length, 0);
});
scenario('an old failed GET cannot invalidate a newer GET that actually starts', async t => {
  const old = deferred(); let gets = 0;
  const w = world({ route: req => req.url.pathname === '/api/session' && req.method === 'GET' && ++gets === 2 ? old.promise : undefined });
  const client = await signedIn(w), first = outcome(() => client.refreshSession());
  await until(() => gets === 2); const attempted = await outcome(() => client.refreshSession());
  const newerStarted = gets === 3;
  old.resolve(error(503, 'UNAVAILABLE')); await first;
  if (!newerStarted) {
    t.diagnostic(`refresh serialized behind GET; inspect the finite outcome: ${JSON.stringify(attempted)}`);
    await outcome(() => client.refreshSession());
  }
  await outcome(() => client.submit(TEXT)); assert.equal(w.inbox().length, 1); onlyState(w, 'ACCEPTED_VOLATILE');
});
for (const mutation of ['pair', 'logout'])
scenario(`pending ${mutation} rejects pair/logout/refresh without fetch or superseding its generation`, async () => {
  const pending = deferred(); let entered = false;
  const w = world({ session: mutation === 'pair' ? anonymous() : auth(), route: req => {
    if (req.method === 'POST' && req.url.pathname === (mutation === 'pair' ? '/api/session' : '/api/logout')) {
      entered = true; return pending.promise;
    }
  } });
  const client = w.client(); await outcome(() => client.refreshSession());
  const first = outcome(() => mutation === 'pair' ? client.pair('synthetic-pair') : client.logout());
  await until(() => entered); const before = w.requests.length;
  await Promise.all([outcome(() => client.refreshSession()), outcome(() => client.pair('synthetic-other')), outcome(() => client.logout())]);
  assert.equal(w.requests.length, before);
  pending.resolve(json(mutation === 'pair' ? auth({ csrfToken: 'p'.repeat(43) }) : anonymous())); await first;
  await outcome(() => client.submit(TEXT));
  assert.equal(w.inbox().length, mutation === 'pair' ? 1 : 0, 'a refused overlapping call must not obsolete the valid mutation response');
});
scenario('logout while submit waits for the operation lock prevents any body dispatch', async () => {
  const w = world(), client = await signedIn(w), held = await w.locks.hold();
  const before = w.locks.calls.length, submitted = outcome(() => client.submit(TEXT));
  try {
    await until(() => w.locks.calls.length > before); await outcome(() => client.logout());
  } finally { held.release(); await held.complete; }
  await submitted; assert.equal(w.inbox().length, 0);
  assert(w.storage.operations().every(r => r.state === 'UNKNOWN')); metadataOnly(w.storage);
});
scenario('logout after the UNKNOWN write but before fetch retains the intent and dispatches no body', async () => {
  const w = world(), client = await signedIn(w); let logout;
  w.locks.control.afterRelease = () => {
    if (!w.storage.operations().some(row => row.state === 'UNKNOWN')) return;
    w.locks.control.afterRelease = undefined;
    logout = outcome(() => client.logout());
  };
  await outcome(() => client.submit(TEXT)); assert(logout); await logout;
  onlyState(w, 'UNKNOWN'); assert.equal(w.inbox().length, 0); metadataOnly(w.storage);
});
scenario('a post-dispatch ACK may settle its operation but cannot restore the logged-out session', async () => {
  const pending = deferred(); let captured;
  const w = world({ route: (req, f) => {
    if (req.url.pathname !== '/api/inbox') return;
    captured = { req, f }; return pending.promise;
  } });
  const client = await signedIn(w), submitted = outcome(() => client.submit(TEXT));
  await until(() => captured !== undefined); await outcome(() => client.logout());
  pending.resolve(json(captured.f.receipt(captured.req), 202)); await submitted;
  onlyState(w, 'ACCEPTED_VOLATILE'); await outcome(() => client.submit('not authorized now'));
  assert.equal(w.inbox().length, 1);
});
for (const reply of ['UNKNOWN after restart', 'UNAUTHENTICATED'])
scenario(`a manual ${reply} receipt query cannot POST or downgrade historical ACKs`, async () => {
  const w = world(), client = await signedIn(w); await outcome(() => client.submit(TEXT));
  const saved = w.storage.raw, id = w.storage.operations()[0];
  w.control.route = req => req.url.pathname.startsWith('/api/inbox/receipts/') ?
    (reply === 'UNAUTHENTICATED' ? error(401, 'UNAUTHENTICATED') : json({ version: 1, serverEpoch: NEXT_EPOCH,
      requestServerEpoch: id.serverEpoch, clientMessageId: id.clientMessageId, kind: 'UNKNOWN' })) : undefined;
  await outcome(() => client.queryReceipt({ serverEpoch: id.serverEpoch, clientMessageId: id.clientMessageId }));
  assert.equal(w.storage.raw, saved); assert.equal(w.inbox().length, 1);
  const query = w.requests.at(-1); assert.equal(query.method, 'GET');
  assert.equal(query.url.searchParams.get('serverEpoch'), id.serverEpoch);
  assert.equal(query.url.pathname, `/api/inbox/receipts/${id.clientMessageId}`);
});
scenario('receipt reconciliation can confirm an old UNKNOWN only with matching original epoch and client ID', async () => {
  const initial = JSON.stringify({ version: 1, operations: [operation(88)] });
  const w = world({ initial }), client = await signedIn(w), wanted = { serverEpoch: EPOCH, clientMessageId: uuid(88) };
  for (const patch of [{ serverEpoch: NEXT_EPOCH }, { clientMessageId: uuid(89) }]) {
    w.control.route = req => req.url.pathname.startsWith('/api/inbox/receipts/') ? json({ version: 1, ...wanted,
      kind: 'ACCEPTED_VOLATILE', messageId: uuid(555), acceptedAt: 100_000, ...patch }) : undefined;
    await outcome(() => client.queryReceipt(wanted)); onlyState(w, 'UNKNOWN');
  }
  w.control.route = req => req.url.pathname.startsWith('/api/inbox/receipts/') ? json({ version: 1, ...wanted,
    kind: 'ACCEPTED_VOLATILE', messageId: uuid(555), acceptedAt: 100_000 }) : undefined;
  await outcome(() => client.queryReceipt(wanted)); onlyState(w, 'ACCEPTED_VOLATILE'); assert.equal(w.inbox().length, 0);
});
scenario('a contradictory accepted query cannot overwrite a retained REJECTED outcome', async () => {
  const initial = JSON.stringify({ version: 1, operations: [operation(88, 'REJECTED')] });
  const w = world({ initial }), client = await signedIn(w), wanted = { serverEpoch: EPOCH, clientMessageId: uuid(88) };
  w.control.route = req => req.url.pathname.startsWith('/api/inbox/receipts/') ? json({ version: 1, ...wanted,
    kind: 'ACCEPTED_VOLATILE', messageId: uuid(555), acceptedAt: 100_000 }) : undefined;
  await outcome(() => client.queryReceipt(wanted)); assert.equal(w.storage.raw, initial); assert.equal(w.inbox().length, 0);
});
scenario('a new server epoch and a fresh client never erase or auto-resend previous UNKNOWN operations', async () => {
  const initial = JSON.stringify({ version: 1, operations: [operation(88)] });
  const w = world({ initial, session: auth({ serverEpoch: NEXT_EPOCH }) }), client = w.client();
  await outcome(() => client.refreshSession()); await outcome(() => client.listOperations()); await tick();
  assert.equal(w.storage.raw, initial); assert.equal(w.inbox().length, 0);
});
