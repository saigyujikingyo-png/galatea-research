import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash, X509Certificate } from 'node:crypto';
import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { connect as connectTcp, createServer as createTcpServer } from 'node:net';
import type { AddressInfo, Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { connect, Server, TLSSocket } from 'node:tls';
import type { ConnectionOptions } from 'node:tls';
import { fileURLToPath } from 'node:url';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, LinkProbe } from '../src/edge-percept-contract.ts';
import { PublishedMemoryLiveChoiceHostError } from '../src/published-memory-live-choice-host.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualSpeech } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualBindingsFactory } from '../src/perceptual-stdio.ts';
import { PERCEPTUAL_TLS_LIMITS, startPerceptualTls } from '../src/perceptual-tls.ts';
import { TLS_A } from './fixtures/tier1-generation-tls-material.ts';

// Real loopback TLS, original NDJSON, driver and journal. The Host below is fake:
// no actual model, device, CP1 custody or output authorization is certified here.
import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const loopbackLeaf = makeTestLeaf('localhost');
const CERT = loopbackLeaf.certificate, KEY = loopbackLeaf.key;
const PIN = createHash('sha256').update(new X509Certificate(CERT).raw).digest('hex');
const BODY = 'synthetic-tls-body', SESSION = 'synthetic-tls-session', CLOCK = 'synthetic-tls-clock';
const TLS = { key: KEY, cert: CERT, ca: CERT, clientFingerprintSha256: PIN };
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
type Frame = { type: string; reason?: string; code?: string; probe?: LinkProbe; command?: EffectorCommand;
  result?: { kind?: string; outcome?: string; code?: string | null; salient?: string | null; perception?: { commands: Array<{ state: string }> } } };
function heard(seq: number): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' }, t_start: 99, t_end: 100,
    clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content: 'synthetic words',
    confidence: .8, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null,
    speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null };
}
const echo = (probe: LinkProbe) => ({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION,
  seq: 0, nonce: probe.nonce, clocks: { [CLOCK]: 100 } });
async function within<T>(promise: Promise<T>, label: string, ms = 8000): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try { return await Promise.race([promise, new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(label)), ms);
  })]); } finally { if (timer !== undefined) clearTimeout(timer); }
}
function root(t: TestContext): string {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-tls-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  return directory;
}
function peer(t: TestContext, port: number, overrides: ConnectionOptions = {}) {
  const socket = connect({ host: '127.0.0.1', port, servername: 'localhost', ca: CERT, key: KEY, cert: CERT,
    minVersion: 'TLSv1.3', rejectUnauthorized: true, ...overrides });
  const frames: Frame[] = [], notifications = new Set<() => void>();
  let pending = '', raw = '', failure = false, done = false, parseFailure = false;
  socket.setEncoding('utf8');
  socket.on('error', () => { failure = true; });
  const secure = new Promise<boolean>(resolve => {
    socket.once('secureConnect', () => resolve(true));
    socket.once('close', () => resolve(false));
  });
  const closed = new Promise<void>(resolve => socket.once('close', () => {
    done = true; for (const notify of notifications) notify(); resolve();
  }));
  socket.on('data', (chunk: string) => {
    raw += chunk; pending += chunk;
    for (;;) {
      const newline = pending.indexOf('\n'); if (newline < 0) break;
      try { frames.push(JSON.parse(pending.slice(0, newline)) as Frame); } catch { parseFailure = true; }
      pending = pending.slice(newline + 1);
    }
    for (const notify of notifications) notify();
  });
  t.after(async () => { socket.destroy(); await within(closed, 'CLIENT_NOT_CLOSED'); assert.equal(parseFailure, false); });
  function waitFor(predicate: (frame: Frame) => boolean): Promise<Frame> {
    return within(new Promise<Frame>((resolve, reject) => {
      const inspect = () => {
        const value = frames.find(predicate);
        if (value !== undefined) { notifications.delete(inspect); resolve(value); }
        else if (done) { notifications.delete(inspect); reject(new Error('TLS_CLOSED_WITHOUT_FRAME')); }
      };
      notifications.add(inspect); inspect();
    }), 'FRAME_TIMEOUT');
  }
  return { socket, secure, closed, frames, waitFor,
    send: (value: unknown) => socket.write(JSON.stringify(value) + '\n'),
    get raw() { return raw; }, get failed() { return failure; }, get pending() { return pending; } };
}
async function rawPeer(t: TestContext, port: number): Promise<{ socket: Socket; closed: Promise<void> }> {
  const socket = connectTcp({ host: '127.0.0.1', port });
  socket.on('error', () => {});
  const closed = new Promise<void>(resolve => socket.once('close', resolve));
  t.after(async () => { socket.destroy(); await within(closed, 'RAW_NOT_CLOSED'); });
  await within(new Promise<void>((resolve, reject) => { socket.once('connect', resolve); socket.once('error', reject); }), 'RAW_CONNECT_TIMEOUT');
  return { socket, closed };
}
async function fixture(t: TestContext, mode: 'say' | 'held' | 'busy-once' = 'say', pin = PIN) {
  const directory = root(t), controller = new AbortController();
  const clock = createManualLiveChoiceClock(1000);
  const state = { factories: 0, calls: 0, closed: 0, requestId: '', perception: null as PerceptualCycle | null };
  let release: (() => void) | undefined;
  const options = { instanceDirectory: directory, journalId: 'synthetic-tls-journal',
    body: { body_id: BODY, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample };
  const createBindings: PerceptualBindingsFactory = ({ send }) => {
    state.factories++;
    const perception = createPerceptualCycle({ ...options, send }); state.perception = perception;
    let busy = mode === 'busy-once';
    return { perception, select() {
      if (busy) { busy = false; throw new PublishedMemoryLiveChoiceHostError('BUSY'); }
      return { version: 1 };
    }, close() { state.closed++; },
      host: { async considerCognitive(request) {
        state.calls++; state.requestId = request.requestId;
        if (mode === 'held') await new Promise<void>(resolve => { release = resolve; });
        if (mode === 'held') return { kind: 'SELECTED', cycleId: request.requestId, option: 'SILENT', delivery: null };
        const dispatch = perception.port.commit({ requestId: request.requestId, snapshot: perception.port.capture(),
          action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'synthetic spoken words' } },
          validateBeforeSend: () => true });
        return { kind: 'SELECTED', cycleId: request.requestId, option: 'SPEAK', delivery: null, perception: dispatch };
      } } };
  };
  const server = await startPerceptualTls({ host: '127.0.0.1', port: 0,
    tls: { ...TLS, clientFingerprintSha256: pin }, createBindings, signal: controller.signal });
  t.after(async () => { controller.abort(); release?.(); await within(server.closed, 'SERVER_NOT_CLOSED'); });
  return { server, state, directory, controller, options, release: () => release?.(),
    connect: () => peer(t, server.address.port) };
}

test('mTLS rejects missing/untrusted certificates and TLS1.2 before constructing Core; a later valid peer can enter', async t => {
  const f = await fixture(t);
  for (const overrides of [{ key: undefined, cert: undefined }, { key: TLS_A.key, cert: TLS_A.certificate },
    { minVersion: 'TLSv1.2', maxVersion: 'TLSv1.2' }] as ConnectionOptions[]) {
    const p = peer(t, f.server.address.port, overrides);
    await within(p.closed, 'UNAUTHENTICATED_PEER_NOT_CLOSED');
    assert.equal(p.frames.length, 0); assert.equal(f.state.factories, 0);
  }
  const valid = f.connect(); await valid.waitFor(m => m.type === 'probe');
  assert.equal(valid.socket.getProtocol(), 'TLSv1.3'); assert.equal(valid.socket.authorized, true);
  assert.equal(f.state.factories, 1);
  valid.socket.end();
  assert.deepEqual(await within(f.server.closed, 'SERVER_EOF'), { reason: 'EOF', code: null });
  await valid.closed; assert(valid.frames.some(m => m.type === 'closed' && m.reason === 'EOF'));
  assert.equal(valid.pending, ''); assert.equal(f.state.closed, 1); assert.equal(f.state.calls, 0);
});

test('a chain-valid certificate with the wrong exact leaf pin cannot construct Core', async t => {
  const f = await fixture(t, 'say', '0'.repeat(64)), p = f.connect();
  assert.equal(await p.secure, true);
  await within(p.closed, 'PIN_MISMATCH_NOT_CLOSED');
  assert.equal(p.frames.length, 0); assert.equal(f.state.factories, 0);
  f.controller.abort();
  assert.deepEqual(await f.server.closed, { reason: 'ABORTED', code: null });
});

test('real TLS carries original probe/echo, fragmented observed, once dispatch and nonce-bound playback', async t => {
  const f = await fixture(t), p = f.connect();
  const probe = (await p.waitFor(m => m.type === 'probe')).probe!;
  p.send(echo(probe));
  const record = Buffer.from(JSON.stringify(heard(1)) + '\n');
  p.socket.write(record.subarray(0, 33)); await tick(); p.socket.write(record.subarray(33));
  const command = (await p.waitFor(m => m.type === 'command')).command!;
  assert.equal(command.kind, 'say');
  const result = await p.waitFor(m => m.type === 'result');
  assert.equal(result.result?.perception?.commands[0]?.state, 'HANDED_OVER');
  p.send(heard(1)); await p.waitFor(m => m.result?.outcome === 'DUPLICATE');
  const speech = command as Extract<EffectorCommand, { kind: 'say' }>;
  p.send({ iface: EDGE_IFACE, kind: 'playback', body_id: BODY, session: SESSION, seq: 2,
    action: speech.action, nonce: speech.nonce, played_units: Array.from(speech.text).length,
    total_units: Array.from(speech.text).length, complete: true, interrupted_by: null,
    t_start: 100, t_end: 100, clock: CLOCK });
  await p.waitFor(m => m.type === 'ingress' && m.result?.outcome === 'ADMITTED' && readNativePerceptualSpeech(f.state.perception!.port) === 'idle');
  assert.equal(readNativePerceptualSpeech(f.state.perception!.port), 'idle');
  p.send({ ...heard(3), config: 'PRIVATE_CONFIG_SENTINEL', grant: 'arbitrary' });
  await p.waitFor(m => m.result?.outcome === 'REFUSED');
  p.socket.end();
  assert.deepEqual(await f.server.closed, { reason: 'EOF', code: null });
  await p.closed;
  assert.equal(f.state.factories, 1); assert.equal(f.state.calls, 1); assert.equal(f.state.closed, 1);
  assert.equal(p.frames.filter(m => m.type === 'command').length, 1); assert.equal(p.raw.includes('PRIVATE_CONFIG_SENTINEL'), false);
});

test('one busy selection reports an unstarted opportunity while the same TLS client can continue', async t => {
  const f = await fixture(t, 'busy-once'), p = f.connect();
  const probe = (await p.waitFor(frame => frame.type === 'probe')).probe!;
  p.send(echo(probe)); p.send(heard(1));
  const busy = await p.waitFor(frame => frame.type === 'result');
  assert.deepEqual(busy.result, { kind: 'NOT_STARTED', code: 'BUSY', option: null, perception: null,
    readContinuation: null, thinkContinuation: null });
  assert.equal(f.state.calls, 0); assert.equal(f.state.closed, 0);
  p.send(heard(2));
  await p.waitFor(frame => frame.type === 'command' && frame.command?.kind === 'say');
  await p.waitFor(frame => frame.type === 'result' && frame.result?.kind === 'SELECTED');
  p.socket.end(); assert.deepEqual(await f.server.closed, { reason: 'EOF', code: null });
  assert.equal(f.state.factories, 1); assert.equal(f.state.calls, 1); assert.equal(f.state.closed, 1);
  assert.equal(p.frames.some(frame => frame.type === 'error'), false);
});

test('an already connected second TLS peer and an unfinished raw handshake cannot hold the one-client terminal', async t => {
  const f = await fixture(t);
  const idle = await rawPeer(t, f.server.address.port), contender = await rawPeer(t, f.server.address.port);
  const p = f.connect(); await p.waitFor(m => m.type === 'probe');
  const second = peer(t, f.server.address.port, { socket: contender.socket });
  await within(second.closed, 'SECOND_AUTHENTICATED_PEER_NOT_REJECTED');
  assert.equal(second.frames.length, 0); assert.equal(f.state.factories, 1);
  p.socket.end(); await within(f.server.closed, 'RAW_HANDSHAKE_HELD_SERVER_CLOSE', 2500);
  await within(idle.closed, 'IDLE_RAW_NOT_RETIRED', 2500); await p.closed;
  const reconnect = peer(t, f.server.address.port);
  await reconnect.closed; assert.equal(f.state.factories, 1); assert.equal(f.state.closed, 1);
});

test('native handshake deadline and connection cap bound pre-authentication sockets without creating Core', async t => {
  const f = await fixture(t);
  const sockets = [];
  for (let i = 0; i < PERCEPTUAL_TLS_LIMITS.connections; i++) sockets.push(await rawPeer(t, f.server.address.port));
  const excess = await rawPeer(t, f.server.address.port);
  await within(excess.closed, 'CONNECTION_CAP_NOT_ENFORCED', 2000);
  assert.equal(f.state.factories, 0);
  await within(Promise.all(sockets.map(s => s.closed)), 'HANDSHAKES_DID_NOT_EXPIRE',
    PERCEPTUAL_TLS_LIMITS.handshakeMs + 2500);
  const p = f.connect(); await p.waitFor(m => m.type === 'probe'); p.socket.end();
  await f.server.closed; assert.equal(f.state.factories, 1);
});

test('disconnect after handed-over SAY leaves original journal UNKNOWN; no second Core or replay', async t => {
  const f = await fixture(t), p = f.connect();
  p.send(echo((await p.waitFor(m => m.type === 'probe')).probe!)); p.send(heard(1));
  await p.waitFor(m => m.type === 'result'); p.socket.destroy();
  await within(f.server.closed, 'DISCONNECT_NOT_CLOSED');
  let replayed = 0;
  const reopened = createPerceptualCycle({ ...f.options, send: () => { replayed++; return 'handed_over'; } });
  t.after(() => reopened.close());
  const prior = reopened.port.commit({ requestId: f.state.requestId, snapshot: reopened.port.capture(),
    action: null, validateBeforeSend: () => true });
  assert.deepEqual(prior.commands.map(c => c.state), ['UNKNOWN']);
  assert.equal(replayed, 0); assert.equal(f.state.closed, 1); assert.equal(f.state.factories, 1);
});

test('abort closes original owner without waiting for a held fake Host response', async t => {
  const f = await fixture(t, 'held'), p = f.connect();
  p.send(echo((await p.waitFor(m => m.type === 'probe')).probe!)); p.send(heard(1));
  await p.waitFor(m => m.result?.salient === 'heard');
  await tick(); assert.equal(f.state.calls, 1);
  f.controller.abort();
  assert.deepEqual(await within(f.server.closed, 'HELD_HOST_BLOCKED_CLOSE', 2000), { reason: 'ABORTED', code: null });
  assert.equal(f.state.closed, 1); assert.equal(f.state.calls, 1);
  f.release(); await tick(); assert.equal(f.state.calls, 1); assert.equal(p.frames.some(m => m.type === 'result'), false);
});

test('real TLS write backpressure stays handed_over and flushes before the half-close terminal', async t => {
  let serverSocket: TLSSocket | null = null, falseWrites = 0;
  const originalEmit = Server.prototype.emit, originalWrite = TLSSocket.prototype.write;
  t.mock.method(Server.prototype, 'emit', function (this: Server, event: string | symbol, ...args: unknown[]) {
    if (event === 'secureConnection') serverSocket = args[0] as TLSSocket;
    return Reflect.apply(originalEmit, this, [event, ...args]) as boolean;
  });
  t.mock.method(TLSSocket.prototype, 'write', function (this: TLSSocket, ...args: unknown[]) {
    const result = Reflect.apply(originalWrite, this, args) as boolean;
    if (this === serverSocket && !result) falseWrites++;
    return result;
  });
  const directory = root(t), controller = new AbortController();
  const payload = 'x'.repeat(1024);
  let handed = 0, closeCount = 0, dispatchState: string | undefined;
  let queued!: () => void;
  const queueObserved = new Promise<void>(resolve => { queued = resolve; });
  const server = await startPerceptualTls({ host: '127.0.0.1', port: 0, tls: TLS, signal: controller.signal,
    createBindings({ send }) {
      const clock = createManualLiveChoiceClock(1000);
      const perception = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-tls-pressure',
        body: { body_id: BODY, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample, send });
      return { perception, select: () => ({ version: 1 }), close() { closeCount++; },
        host: { async considerCognitive(request) {
          assert(serverSocket !== null); serverSocket.cork();
          // Fill the actual TLS queue past its native high-water mark. These direct
          // filler writes are transport-only; the final command uses the real journal.
          for (let i = 0; i < 80; i++) {
            if (send({ iface: EDGE_IFACE, kind: 'say', body_id: BODY, session: SESSION,
              action: 'synthetic-' + i, nonce: i.toString(16).padStart(32, '0'), text: payload, lang: null }) === 'handed_over') handed++;
          }
          const dispatch = perception.port.commit({ requestId: request.requestId, snapshot: perception.port.capture(),
            action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'synthetic final pressure' } },
            validateBeforeSend: () => true });
          dispatchState = dispatch.commands[0]?.state; queued();
          return { kind: 'SELECTED', cycleId: request.requestId, option: 'SPEAK', delivery: null, perception: dispatch };
        } } };
    } });
  t.after(async () => { (serverSocket as TLSSocket | null)?.uncork(); controller.abort(); await server.closed; });
  const p = peer(t, server.address.port);
  p.send(echo((await p.waitFor(m => m.type === 'probe')).probe!)); p.send(heard(1));
  await within(queueObserved, 'NATIVE_TLS_QUEUE_NOT_EXERCISED');
  assert(falseWrites > 0); assert.equal(handed, 80); assert.equal(dispatchState, 'HANDED_OVER');
  (serverSocket as TLSSocket | null)!.uncork();
  await p.waitFor(m => m.type === 'result');
  p.socket.end(); await server.closed; await p.closed;
  assert.equal(p.frames.filter(m => m.type === 'command').length, 81);
  assert.equal(closeCount, 1); assert(p.frames.some(m => m.type === 'closed' && m.reason === 'EOF'));
});

test('abort during the sole async factory never reopens Core; a late returned binding is retired by the original helper', async t => {
  const directory = root(t), controller = new AbortController();
  let entered!: () => void, release!: () => void, retired!: () => void;
  const factoryEntered = new Promise<void>(resolve => { entered = resolve; });
  const hold = new Promise<void>(resolve => { release = resolve; });
  const factoryRetired = new Promise<void>(resolve => { retired = resolve; });
  let calls = 0, closed = 0;
  const server = await startPerceptualTls({ host: '127.0.0.1', port: 0, tls: TLS, signal: controller.signal,
    async createBindings({ send }) {
      calls++; entered(); await hold;
      const clock = createManualLiveChoiceClock(1000);
      const perception = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-late-factory',
        body: { body_id: BODY, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample, send });
      return { perception, select: () => ({ version: 1 }), close() { closed++; retired(); },
        host: { async considerCognitive() { throw new Error('LATE_FACTORY_MUST_NOT_RUN'); } } };
    } });
  t.after(async () => { controller.abort(); release(); await server.closed; await factoryRetired; });
  const p = peer(t, server.address.port);
  await factoryEntered; controller.abort();
  assert.deepEqual(await within(server.closed, 'PENDING_FACTORY_BLOCKED_ABORT'), { reason: 'ABORTED', code: null });
  assert.equal(closed, 0); // Original helper does not pretend the pending factory has settled.
  release(); await within(factoryRetired, 'LATE_BINDINGS_NOT_RETIRED'); await p.closed;
  assert.equal(calls, 1); assert.equal(closed, 1); assert.equal(p.frames.some(m => m.type === 'probe'), false);
  const retry = peer(t, server.address.port); await retry.closed; assert.equal(calls, 1);
});

test('truncated NDJSON and throwing local bindings preserve fixed original failures without a replacement owner', async t => {
  const f = await fixture(t), p = f.connect();
  await p.waitFor(m => m.type === 'probe'); p.socket.end('{"PRIVATE_TRUNCATED_SENTINEL"');
  assert.deepEqual(await f.server.closed, { reason: 'ERROR', code: 'TRUNCATED_INPUT' });
  await p.closed; assert.equal(p.raw.includes('PRIVATE_TRUNCATED_SENTINEL'), false); assert.equal(f.state.calls, 0);
  const controller = new AbortController();
  let calls = 0;
  const server = await startPerceptualTls({ host: '127.0.0.1', port: 0, tls: TLS, signal: controller.signal,
    createBindings() { calls++; throw new Error('PRIVATE_FACTORY_SENTINEL'); } });
  t.after(async () => { controller.abort(); await server.closed; });
  const failed = peer(t, server.address.port);
  assert.deepEqual(await server.closed, { reason: 'ERROR', code: 'BINDINGS_FAILED' });
  await failed.closed; assert.equal(calls, 1); assert.equal(failed.raw.includes('PRIVATE_FACTORY_SENTINEL'), false);
});

test('abort waits for the local close callback even when the raw socket has already closed', async t => {
  const directory = root(t), controller = new AbortController();
  let closeStarted!: () => void, releaseClose!: () => void;
  const closing = new Promise<void>(resolve => { closeStarted = resolve; });
  const heldClose = new Promise<void>(resolve => { releaseClose = resolve; });
  const server = await startPerceptualTls({ host: '127.0.0.1', port: 0, tls: TLS, signal: controller.signal,
    createBindings({ send }) {
      const clock = createManualLiveChoiceClock(1000);
      const perception = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-delayed-close',
        body: { body_id: BODY, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample, send });
      return { perception, select: () => ({ version: 1 }), close() { closeStarted(); return heldClose; },
        host: { async considerCognitive() { throw new Error('UNEXPECTED_FAKE_HOST_CALL'); } } };
    } });
  t.after(async () => { controller.abort(); releaseClose(); await within(server.closed, 'DELAYED_CLOSE_NOT_FINISHED', 2000); });
  const p = peer(t, server.address.port);
  await p.waitFor(m => m.type === 'probe');
  let finished = false; void server.closed.then(() => { finished = true; });
  controller.abort(); await closing; await p.closed; await tick();
  assert.equal(finished, false); // Physical socket close is not the local owner close.
  releaseClose();
  assert.deepEqual(await within(server.closed, 'LATE_LOCAL_CLOSE_NOT_SETTLED', 2000), { reason: 'ABORTED', code: null });
});

test('invalid local config, pre-abort and occupied listener fail with fixed codes and no binding factory', async t => {
  let calls = 0;
  const createBindings: PerceptualBindingsFactory = () => { calls++; throw new Error('PRIVATE_FACTORY_SENTINEL'); };
  await assert.rejects(startPerceptualTls({ host: '127.0.0.1', port: 0, tls: { ...TLS, clientFingerprintSha256: 'bad' }, createBindings }),
    { message: 'PERCEPTUAL_TLS_CONFIG' });
  const controller = new AbortController(); controller.abort();
  await assert.rejects(startPerceptualTls({ host: '127.0.0.1', port: 0, tls: TLS, createBindings, signal: controller.signal }),
    { message: 'PERCEPTUAL_TLS_ABORTED' });
  const occupied = createTcpServer();
  await new Promise<void>(resolve => occupied.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise<void>((resolve, reject) => occupied.close(error => error ? reject(error) : resolve())));
  await assert.rejects(startPerceptualTls({ host: '127.0.0.1', port: (occupied.address() as AddressInfo).port, tls: TLS, createBindings }),
    { message: 'PERCEPTUAL_TLS_LISTEN_FAILED' });
  assert.equal(calls, 0);
});

test('CLI imports only the explicit local module, keeps stdout empty, flushes EOF and redacts startup exceptions', async t => {
  const directory = root(t), config = join(directory, 'synthetic-config.mjs');
  mkdirSync(join(directory, 'journal'), { mode: 0o700 });
  writeFileSync(config, `
import { createPerceptualCycle } from ${JSON.stringify(new URL('../src/perceptual-cycle.ts', import.meta.url).href)};
import { createManualLiveChoiceClock } from ${JSON.stringify(new URL('../src/passive-time.ts', import.meta.url).href)};
export function createTlsConfig() {
  return { host: '127.0.0.1', port: 0, tls: ${JSON.stringify(TLS)}, createBindings({send}) {
    const clock = createManualLiveChoiceClock(1000);
    const perception = createPerceptualCycle({ instanceDirectory: ${JSON.stringify(join(directory, 'journal'))},
      journalId: 'synthetic-tls-cli', body: { body_id: 'synthetic-tls-cli', label: 'Synthetic' },
      clock: clock.sample, monotonic: clock.sample, send });
    return { perception, select: () => ({version:1}), close() {}, host: { async considerCognitive() {
      throw new Error('UNEXPECTED_FAKE_HOST_CALL');
    }}};
  }};
}
`, 'utf8');
  async function launch(path: string, success: boolean): Promise<void> {
    const child = spawn(process.execPath, [fileURLToPath(new URL('../scripts/perceptual-tls.ts', import.meta.url)), '--config', path],
      { cwd: directory, env: { ...process.env, TEMP: directory, TMP: directory, TMPDIR: directory },
        stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    let stdout = '', stderr = '', done = false;
    child.stdout.setEncoding('utf8'); child.stderr.setEncoding('utf8');
    child.stdout.on('data', (v: string) => { stdout += v; });
    const lines: Array<{ type: string; address?: { port: number }; code?: string; reason?: string }> = [];
    let text = '';
    let ready!: (port: number) => void;
    const port = new Promise<number>(resolve => { ready = resolve; });
    child.stderr.on('data', (v: string) => {
      stderr += v; text += v;
      for (;;) {
        const at = text.indexOf('\n'); if (at < 0) break;
        const record = JSON.parse(text.slice(0, at)) as (typeof lines)[number]; lines.push(record); text = text.slice(at + 1);
        if (record.type === 'listening') ready(record.address!.port);
      }
    });
    const exit = new Promise<{ code: number | null; signal: string | null }>((resolve, reject) => {
      child.once('error', reject); child.once('close', (code, signal) => {
        done = true;
        writeFileSync(join(directory, success ? 'cli-success.json' : 'cli-failure.json'),
          JSON.stringify({ pid: child.pid, code, signal, stdout, stderr }) + '\n');
        resolve({ code, signal });
      });
    });
    t.after(async () => { if (!done) child.kill('SIGTERM'); await within(exit, 'OWNED_CLI_NOT_CLOSED'); });
    if (success) {
      const p = peer(t, await within(port, 'CLI_LISTEN_TIMEOUT'));
      await p.waitFor(m => m.type === 'probe'); p.socket.end();
      await p.closed; assert(p.frames.some(m => m.type === 'closed' && m.reason === 'EOF'));
    }
    const result = await within(exit, 'CLI_EXIT_TIMEOUT');
    writeFileSync(join(directory, success ? 'cli-success.json' : 'cli-failure.json'),
      JSON.stringify({ pid: child.pid, ...result, stdout, stderr }) + '\n');
    assert.deepEqual(result, { code: success ? 0 : 1, signal: null }); assert.equal(stdout, '');
    assert.equal(stderr.includes('PRIVATE_STARTUP_SENTINEL'), false);
    if (success) assert(lines.some(v => v.type === 'closed' && v.reason === 'EOF'));
    else assert.deepEqual(lines, [{ type: 'error', code: 'TLS_START_FAILED' }]);
  }
  await launch(config, true);
  const bad = join(directory, 'bad-config.mjs');
  writeFileSync(bad, "throw new Error('PRIVATE_STARTUP_SENTINEL');\n", 'utf8');
  await launch(bad, false);
});
