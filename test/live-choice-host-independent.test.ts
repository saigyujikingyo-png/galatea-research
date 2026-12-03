import assert from 'node:assert/strict';
import { AssertionError } from 'node:assert';
import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { IncomingMessage } from 'node:http';
import type { OutgoingHttpHeaders, ServerResponse } from 'node:http';
import { Socket } from 'node:net';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { TLSSocket } from 'node:tls';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { LiveAuthority, LiveBinding, LiveInputVolatile, LivePhase } from '../src/chat-live-transport.ts';
import type { RunTicket } from '../src/contracts.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import type { LinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createLiveChoiceHost } from '../src/live-choice-host.ts';
import { createRawTextHttpPort } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';

// Independently authored against IMPLEMENTATION-CONTRACT.md, SHA-256
// 1d42112b79b7c36a16b4a88526df2d13dd30c1e361d1a7bd2f4f69fc836b8f97, before reading Host/codec source.
// The final service-clock pause counterexample is retained under frozen AMENDMENT-01, SHA-256
// 57220c6330be4a0bd83a8956e3ceefcad22547b726e6e2372b00a82855381175. No private LivePort is exposed by this fixture.
// Post-return witness mutation and hostile rejection cases follow frozen AMENDMENT-02, SHA-256
// 9ec3dc924ccd5c809adfe8bad70d60ceee08e8261efdeb88b53128d02e9fcfc3, authored before reading its runtime repair.
// The service, budget, physical permits and memory sampler are the real modules. This is a CONTROL test:
// requests use an unconnected native TLSSocket/IncomingMessage and an explicitly synthetic response sink.
// There is no TLS handshake, browser, network, real model, Store, identity issuer or deployed authority proof.
// Sessions, pairing, message records and ACK nonces are produced by the service, never invented by this test.
// Root's separate native-wire acceptance owns actual browser/TLS composition and native socket cleanup.

type Host = ReturnType<typeof createLiveChoiceHost>;
type HostConfig = Parameters<typeof createLiveChoiceHost>[0];
type Result = Awaited<ReturnType<Host['consider']>>;
type RawRequest = Parameters<RawTextPort['generate']>[0];
type Phase = LivePhase | 'DECIDE';
type Json = Record<string, unknown>;
type Credentials = { cookie: string; csrf: string; epoch: string };
type Prompt = { version: number; purpose: string; cycleId: string; mode: 'AWAY' | 'PARTICIPATING'; input: LiveInputVolatile | null };
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const RUN: RunTicket = Object.freeze({ id: 'synthetic-independent-choice-run', generation: 3,
  consentRevision: 2, runtimeEpoch: 7, artifactId: null });
const INPUT = 'SYNTHETIC_INPUT_MUST_NOT_LEAK_OR_REPLAY';
const OUTPUT = 'SYNTHETIC_PUBLIC_EXPRESSION_NOT_REQUIRED_BY_INPUT';
const ERROR_MATERIAL = 'SYNTHETIC_UNTRUSTED_ERROR_MUST_NOT_LEAK';
const encode = (choice: string, text?: string): string => JSON.stringify({ version: 1, choice, ...(text === undefined ? {} : { text }) });
const tick = (): Promise<void> => new Promise(resolve => setImmediate(resolve));
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
async function until(predicate: () => boolean, message = 'synthetic condition did not settle'): Promise<void> {
  const deadline = performance.now() + 1500;
  while (!predicate()) { assert(performance.now() < deadline, message); await tick(); }
}
function current(binding: LiveBinding): LiveAuthority { return { kind: 'current', binding }; }
const denied = (): LiveAuthority => ({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' });

/** Captures only bytes actually emitted by the real handler; no fabricated READY, receipt or ACK response. */
class SyntheticResponse extends EventEmitter {
  statusCode = 0;
  headers: OutgoingHttpHeaders = {};
  headersSent = false;
  writableEnded = false;
  destroyed = false;
  pressure = false;
  readonly chunks: string[] = [];
  readonly socket: TLSSocket;
  constructor(socket: TLSSocket) { super(); this.socket = socket; }
  writeHead(status: number, headers: OutgoingHttpHeaders): this {
    this.statusCode = status; this.headers = headers; this.headersSent = true; return this;
  }
  write(chunk: string | Uint8Array): boolean {
    assert(!this.destroyed && !this.writableEnded, 'service wrote after synthetic response closure');
    this.chunks.push(typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8'));
    return !this.pressure;
  }
  end(chunk?: string | Uint8Array): this {
    if (chunk !== undefined) this.write(chunk);
    this.writableEnded = true; this.emit('finish'); return this;
  }
  destroy(): this {
    if (!this.destroyed) { this.destroyed = true; this.emit('close'); this.socket.destroy(); }
    return this;
  }
  json(): Json { return JSON.parse(this.chunks.join('')) as Json; }
  frames(): Json[] {
    return this.chunks.join('').split('\n\n').filter(block => block.startsWith('data: '))
      .map(block => JSON.parse(block.slice(6)) as Json);
  }
  publications(): Json[] { return this.frames().filter(frame => frame.kind === 'PUBLIC_TEXT'); }
}

type Hooks = {
  authority?: (binding: LiveBinding, phase: Phase) => unknown;
  hostClock?: () => void;
  memoryClock?: () => void;
  memoryRead?: () => void;
  budgetClock?: () => void;
  reserve?: (requestId?: string) => void;
  transportClock?: () => void;
};
function fixture(t: TestContext, options: { timeoutMs?: number; total?: number } = {}) {
  const hooks: Hooks = {};
  const time = { host: 1000, memory: 1000, budget: 1000, transport: 1000, wall: 1_790_000_000_000 };
  const rawCalls: RawRequest[] = [], phases: { binding: LiveBinding; phase: Phase }[] = [];
  const steps: Array<(input: RawRequest) => unknown> = [];
  const gateResults: unknown[] = [], reserved: (string | undefined)[] = [];
  const callbackAssertions: AssertionError[] = [];
  const releases: (() => void)[] = [], sockets = new Set<Socket>(), socketClosures: Promise<void>[] = [];
  const responses: SyntheticResponse[] = [];
  const admission = { open: true, checks: 0, reads: 0 };
  const lifetime = { intentionalHold: false, dispatches: 0 };
  const total = options.total ?? 32;
  const budget = new RequestBudget({ total, hourly: total, daily: total }, () => {
    hooks.budgetClock?.(); return time.budget;
  }, { initialTotal: 0, reserve(requestId) { reserved.push(requestId); hooks.reserve?.(requestId); } });
  const resources = new InteractionResources(budget);
  const nativeMemory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1_073_741_824, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => { hooks.memoryClock?.(); return time.memory; },
    readMeminfo: () => { admission.reads++; hooks.memoryRead?.(); return 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'; },
  });
  // This seam can only add a refusal. It never manufactures successful admission or replaces root currentness.
  const memory: LinuxMemoryAdmission = Object.freeze({
    check(validateCurrent: () => unknown) { admission.checks++; return admission.open && nativeMemory.check(validateCurrent); },
    snapshot: () => nativeMemory.snapshot(), close: () => nativeMemory.close(),
  });
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-choice.invalid',
    sender: { id: 'synthetic:sender', displayName: 'Synthetic sender' },
    channel: { id: 'synthetic:channel', displayName: 'Synthetic channel' },
    clock: { monotonic: () => { hooks.transportClock?.(); return time.transport; }, wall: () => time.wall } });
  const raw: RawTextPort = { generate(input) {
    rawCalls.push(input);
    try {
      const step = steps.shift(); assert(step, 'unexpected automatic or extra raw invocation');
      // Deliberately no async/await/Promise.resolve here: malformed raw values must reach the real witness bridge.
      return step(input) as Promise<string>;
    } catch (error) {
      // The real bridge intentionally swallows an unknown raw throw into a held witness. A test assertion
      // must nevertheless fail this test, never masquerade as a passing negative raw case.
      if (error instanceof AssertionError) callbackAssertions.push(error);
      throw error;
    }
  } };
  const config: HostConfig = { service, run: RUN, routeLease: 'synthetic-independent-choice-route', raw, resources, memory,
    timeoutMs: options.timeoutMs ?? 1000, clock: () => { hooks.hostClock?.(); return time.host; },
    readCurrent(binding, phase) {
      try { assert.deepEqual(binding.run, RUN); assert.equal(binding.routeLease, 'synthetic-independent-choice-route'); }
      catch (error) { if (error instanceof AssertionError) callbackAssertions.push(error); throw error; }
      phases.push({ binding, phase });
      return (hooks.authority ? hooks.authority(binding, phase) : current(binding)) as LiveAuthority;
    } };
  const host = createLiveChoiceHost(config);
  function track(socket: Socket): void {
    sockets.add(socket);
    socketClosures.push(new Promise<void>(resolve => socket.once('close', () => { sockets.delete(socket); resolve(); })));
    socket.on('error', () => { /* This unconnected test seam never transmits bytes. */ });
  }
  function start(path: string, credentials?: Credentials, value?: unknown): SyntheticResponse {
    const underlying = new Socket(); track(underlying);
    const socket = new TLSSocket(underlying); track(socket);
    assert.equal(socket.encrypted, true);
    const request = new IncomingMessage(socket), response = new SyntheticResponse(socket);
    responses.push(response);
    request.method = value === undefined ? 'GET' : 'POST'; request.url = path;
    const body = value === undefined ? null : Buffer.from(JSON.stringify(value));
    request.rawHeaders = ['Host', 'synthetic-choice.invalid',
      ...(credentials ? ['Cookie', credentials.cookie, 'X-CSRF-Token', credentials.csrf] : []),
      ...(body ? ['Origin', 'https://synthetic-choice.invalid', 'Content-Type', 'application/json', 'Content-Length', String(body.length)] : [])];
    service.handler(request, response as unknown as ServerResponse);
    // Explicit handler seam: native HTTP parsing and TLS authentication are NOT under test here.
    request.complete = true;
    if (body) request.emit('data', body);
    request.emit('end');
    return response;
  }
  async function request(path: string, credentials?: Credentials, value?: unknown): Promise<SyntheticResponse> {
    const response = start(path, credentials, value);
    await until(() => response.writableEnded || response.destroyed, 'handler did not finish its synthetic response');
    assert(response.writableEnded); response.destroy(); return response;
  }
  function credentials(response: SyntheticResponse): Credentials {
    const body = response.json(), cookie = response.headers['Set-Cookie'] ?? response.headers['set-cookie'];
    const first = Array.isArray(cookie) ? cookie[0] : cookie;
    assert.equal(typeof first, 'string'); assert.equal(typeof body.csrfToken, 'string'); assert.equal(typeof body.serverEpoch, 'string');
    return { cookie: (first as string).split(';')[0]!, csrf: body.csrfToken as string, epoch: body.serverEpoch as string };
  }
  async function client() {
    const anonymous = await request('/api/session'); assert.equal(anonymous.statusCode, 200);
    const paired = await request('/api/session', credentials(anonymous), { version: 1, pairingCode: service.owner.issuePairingCode().code });
    assert.equal(paired.statusCode, 200); assert.equal(paired.json().state, 'authenticated');
    const session = credentials(paired);
    const stream = start(`/api/live/events?serverEpoch=${session.epoch}`, session);
    assert.equal(stream.statusCode, 200); const firstFrame = stream.frames()[0]; assert(firstFrame);
    const ready: Json = firstFrame; assert.equal(ready.kind, 'READY');
    async function post(text = INPUT) {
      const clientMessageId = randomUUID();
      const response = await request('/api/live/messages', session, { version: 1, serverEpoch: session.epoch,
        roomEpoch: ready.roomEpoch, streamId: ready.streamId, clientMessageId, text });
      assert.equal(response.statusCode, 202); assert.equal(response.json().kind, 'ACCEPTED_VOLATILE');
      return { clientMessageId, receipt: response.json() };
    }
    async function ack(frame: Json) {
      return await request('/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
        roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
    }
    async function receipt(id: string) {
      return await request(`/api/live/receipts/${id}?serverEpoch=${session.epoch}&roomEpoch=${String(ready.roomEpoch)}`, session);
    }
    return { session, stream, ready, post, ack, receipt };
  }
  function gate(input: RawRequest): boolean {
    try { const answer = input.validateBeforeSend(); gateResults.push(answer); return answer === true; }
    catch { gateResults.push('THREW'); return false; }
  }
  function choose(choice: string, text?: string): void {
    steps.push(input => {
      if (!gate(input)) return Promise.reject(new Error(ERROR_MATERIAL));
      lifetime.dispatches++; return Promise.resolve(encode(choice, text));
    });
  }
  t.after(async () => {
    // Reset only test callbacks. Never replace/reset production resources or force-release their permits.
    for (const key of Object.keys(hooks) as (keyof Hooks)[]) delete hooks[key];
    for (const release of releases) release();
    host.close(); service.owner.close(); memory.close();
    for (const response of responses) response.destroy();
    for (const socket of sockets) socket.destroy();
    await Promise.all(socketClosures); await tick();
    assert.equal(sockets.size, 0);
    if (lifetime.intentionalHold) {
      assert.equal(resources.calls.active, true);
      t.diagnostic('INTENTIONALLY_HELD: unsupported synthetic raw has no actual-settlement witness; unresolved native promise has no physical I/O handle. No settled/reclaimed claim.');
    } else await until(() => !resources.calls.active && !resources.transport.active && !resources.neural.active, 'owned witnessed work did not settle');
    if (callbackAssertions.length > 0) throw callbackAssertions[0];
  });
  return { host, config, service, resources, memory, nativeMemory, admission, lifetime, hooks, time, rawCalls, phases,
    steps, gateResults, reserved, releases, request, start, client, gate, choose,
    prompts: () => rawCalls.map(input => {
      const content = input.messages[1]!.content;
      assert.ok(typeof content === 'string');
      return JSON.parse(content) as Prompt;
    }),
    takes: () => phases.filter(call => call.phase === 'TAKE_INPUT').length };
}
type Fixture = ReturnType<typeof fixture>;
function safeMetadata(value: unknown): void {
  if (value === null || typeof value !== 'object') return;
  assert(Object.isFrozen(value), 'returned metadata must be immutable');
  for (const [key, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(value))) {
    assert(Object.hasOwn(descriptor, 'value'), 'metadata must not expose an accessor');
    assert(!/^(?:text|messages|reasoning|raw|rawResponse|input|ackNonce|session|nonce|port)$/i.test(key), `private metadata field ${key}`);
    safeMetadata(descriptor.value);
  }
  const serialized = JSON.stringify(value);
  for (const privateText of [INPUT, OUTPUT, ERROR_MATERIAL]) assert(!serialized.includes(privateText));
}
function snapshot(f: Fixture) {
  const view = f.host.snapshot(); safeMetadata(view);
  assert.equal(view.semantics, 'LIVE_CHOICE_HOST_PROTOTYPE');
  assert.equal(view.actualPending, f.resources.calls.active);
  assert.equal(view.callsConsumed, f.resources.budget.usage.total);
  return view;
}
function decided(result: Result, choice: string) {
  assert.equal(result.kind, 'DECIDED'); assert(result.kind === 'DECIDED');
  assert.equal(result.choice, choice); assert.equal(typeof result.cycleId, 'string'); assert(result.cycleId.length > 0); safeMetadata(result);
  assert.deepEqual(Object.keys(result).sort(), ['choice', 'cycleId', 'delivery', 'kind']);
  if (choice !== 'PUBLIC_TEXT') assert.equal(result.delivery, null);
  return result;
}
function unknown(result: Result) {
  assert.equal(result.kind, 'UNKNOWN'); assert(result.kind === 'UNKNOWN');
  assert(['TIMEOUT', 'PAUSED', 'CLOSED', 'CURRENTNESS', 'INVALID_DECISION', 'RAW_FAILURE', 'FENCED'].includes(result.code));
  assert.equal(typeof result.cycleId, 'string'); assert(result.cycleId.length > 0); safeMetadata(result);
  assert.deepEqual(Object.keys(result).sort(), ['code', 'cycleId', 'kind']);
  return result;
}
function notStarted(result: Result, code: string): void {
  assert.deepEqual(result, { kind: 'NOT_STARTED', code }); safeMetadata(result);
}
async function enter(f: Fixture): Promise<void> {
  f.choose('ENTER'); decided(await f.host.consider(), 'ENTER');
  assert.equal(snapshot(f).state, 'PARTICIPATING'); assert.equal(f.prompts().at(-1)!.input, null);
}
function scenario(name: string, body: (t: TestContext) => Promise<void>): void {
  test(`independent live choice: ${name}`, { timeout: 6000 }, body);
}

scenario('CONNECT and accepted HTTP input do not grant DECIDE, schedule raw work, or consume an inbox body', async t => {
  const f = fixture(t); f.hooks.authority = (binding, phase) => phase === 'DECIDE' ? denied() : current(binding);
  const c = await f.client(); await c.post(); await tick();
  assert.equal(f.rawCalls.length, 0); assert.equal(f.takes(), 0); assert.equal(snapshot(f).callsConsumed, 0);
  notStarted(await f.host.consider(), 'AUTHORITY_DENIED');
  assert.equal(f.rawCalls.length, 0); assert.equal(f.takes(), 0); assert.equal(c.stream.destroyed, false);
  delete f.hooks.authority;
  await enter(f); assert.equal(f.takes(), 0);
  f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
  assert.equal(f.prompts().at(-1)!.input?.text, INPUT); assert.equal(c.stream.publications().length, 0);
});

scenario('pre-memory refusal consumes neither queued body nor budget; later SILENT takes exactly one original body', async t => {
  const f = fixture(t), c = await f.client(); await enter(f);
  const first = await c.post(), second = await c.post(`${INPUT}_SECOND`);
  f.admission.open = false; const before = f.takes();
  notStarted(await f.host.consider(), 'MEMORY_DENIED');
  assert.equal(f.takes(), before); assert.equal(f.rawCalls.length, 1); assert.equal(f.resources.budget.usage.total, 1);
  f.admission.open = true;
  f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
  assert.equal(f.prompts().at(-1)!.input?.clientMessageId, first.clientMessageId);
  f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
  assert.equal(f.prompts().at(-1)!.input?.clientMessageId, second.clientMessageId);
  assert.equal(f.takes(), before + 2); assert.equal(c.stream.publications().length, 0);
});

for (const lane of ['calls', 'transport', 'neural'] as const) {
  scenario(`busy original ${lane} resource leaves the queued input untouched`, async t => {
    const f = fixture(t), c = await f.client(); await enter(f); await c.post();
    const held = deferred<void>(); f.releases.push(() => held.resolve());
    const work = f.resources[lane].run(new AbortController().signal, () => held.promise);
    const before = f.takes(); notStarted(await f.host.consider(), 'BUSY');
    assert.equal(f.takes(), before); assert.equal(f.rawCalls.length, 1); assert.equal(f.resources.budget.usage.total, 1);
    held.resolve(); await work;
    f.choose('SILENT'); decided(await f.host.consider(), 'SILENT'); assert.equal(f.prompts().at(-1)!.input?.text, INPUT);
  });
}

scenario('empty-inbox expression uses the original transport once and preserves NOT_CONNECTED instead of claiming delivery', async t => {
  const f = fixture(t); await enter(f);
  f.choose('PUBLIC_TEXT', OUTPUT); const outcome = decided(await f.host.consider(), 'PUBLIC_TEXT');
  assert.deepEqual(outcome.delivery, { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  assert.equal(f.prompts().at(-1)!.input, null); assert.equal(snapshot(f).state, 'PARTICIPATING');
  await tick(); assert.equal(f.rawCalls.length, 2); assert.equal(f.resources.budget.usage.total, 2);
});

for (const stop of ['LEAVE', 'PAUSE'] as const) {
  scenario(`${stop} preserves the service's original late nonce ACK without restoring participation`, async t => {
    const f = fixture(t), c = await f.client(); await enter(f);
    f.choose('PUBLIC_TEXT', OUTPUT); const result = decided(await f.host.consider(), 'PUBLIC_TEXT');
    assert.equal(result.delivery?.kind, 'UNKNOWN');
    const frame = c.stream.publications()[0]; assert(frame); assert.equal(frame.text, OUTPUT);
    assert.match(String(frame.operationId), UUID);
    assert.equal(c.stream.publications().length, 1);
    const beforePause = stop === 'PAUSE' ? await c.post() : null;
    if (stop === 'LEAVE') { f.choose('LEAVE'); decided(await f.host.consider(), 'LEAVE'); }
    else f.host.pause();
    const ack = await c.ack(frame); assert.equal(ack.statusCode, 200); assert.equal(ack.json().kind, 'CLIENT_REPORTED_RECEIVED');
    assert.equal((await c.ack(frame)).statusCode, 200);
    assert.equal(snapshot(f).state, stop === 'LEAVE' ? 'AWAY' : 'PAUSED');
    assert.equal(c.stream.publications().length, 1);
    const queued = beforePause ?? await c.post();
    assert.deepEqual((await c.receipt(queued.clientMessageId)).json(), queued.receipt);
    if (stop === 'PAUSE') { notStarted(await f.host.consider(), 'PAUSED'); f.host.resume(); }
    assert.equal(snapshot(f).state, 'AWAY'); await enter(f);
    f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
    assert.equal(f.prompts().at(-1)!.input?.clientMessageId, queued.clientMessageId);
  });
}

scenario('preflight never charges; one final gate reserves the original lifetime budget and resume never resets it', async t => {
  const f = fixture(t, { total: 2 });
  f.steps.push(input => {
    assert.equal(f.resources.budget.usage.total, 0); assert.equal(f.reserved.length, 0);
    assert.equal(f.gate(input), true); assert.equal(f.resources.budget.usage.total, 1);
    f.lifetime.dispatches++; return Promise.resolve(encode('ENTER'));
  });
  const first = decided(await f.host.consider(), 'ENTER');
  assert.deepEqual(f.reserved, [first.cycleId]);
  f.choose('SILENT'); const second = decided(await f.host.consider(), 'SILENT');
  assert.deepEqual(f.reserved, [first.cycleId, second.cycleId]);
  f.host.pause(); f.host.resume(); assert.equal(snapshot(f).callsConsumed, 2);
  f.choose('ENTER'); const exhausted = await f.host.consider(); assert.notEqual(exhausted.kind, 'DECIDED');
  assert.equal(f.lifetime.dispatches, 2); assert.equal(f.resources.budget.usage.total, 2); assert.equal(f.reserved.length, 2);
  assert.notEqual(snapshot(f).state, 'PARTICIPATING');
});

scenario('raw omitting the final gate cannot turn valid ENTER JSON into accepted participation', async t => {
  const f = fixture(t); f.steps.push(() => Promise.resolve(encode('ENTER')));
  unknown(await f.host.consider()); assert.equal(snapshot(f).state, 'AWAY');
  assert.equal(f.resources.budget.usage.total, 0); assert.equal(f.gateResults.length, 0);
});

scenario('raw ignoring a denied final gate is UNKNOWN after take; it neither publishes nor requeues the consumed body', async t => {
  const f = fixture(t), c = await f.client(); await enter(f); await c.post();
  f.steps.push(input => {
    f.hooks.authority = (binding, phase) => phase === 'DECIDE' ? denied() : current(binding);
    assert.equal(f.gate(input), false); return Promise.resolve(encode('PUBLIC_TEXT', OUTPUT));
  });
  unknown(await f.host.consider()); assert.equal(f.resources.budget.usage.total, 1);
  assert.equal(c.stream.publications().length, 0); assert.equal(c.stream.destroyed, false, 'DECIDE refusal must not tear down an otherwise authorized stream');
  delete f.hooks.authority;
  await until(() => !f.resources.calls.active, 'a refused logical send does not imply that its native witness has already settled');
  f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
  assert.equal(f.prompts().at(-1)!.input, null);
});

scenario('raw repeating a successful send gate fences the entire decision and never charges twice', async t => {
  const f = fixture(t);
  f.steps.push(input => {
    assert.equal(f.gate(input), true); assert.equal(f.gate(input), false); return Promise.resolve(encode('ENTER'));
  });
  unknown(await f.host.consider()); assert.equal(snapshot(f).state, 'AWAY');
  assert.equal(f.resources.budget.usage.total, 1); assert.equal(f.reserved.length, 1);
});

const invalidDecisions = [
  ['WRONG_STATE', encode('ENTER')],
  ['EXTRA_FIELD', JSON.stringify({ version: 1, choice: 'SILENT', reason: ERROR_MATERIAL })],
  ['UNPAIRED_SURROGATE', encode('PUBLIC_TEXT', '\ud800')],
  ['ESCAPED_WHOLE_DECISION_TOO_LARGE', encode('PUBLIC_TEXT', '\0'.repeat(3000) + 'X')],
] as const;
for (const [label, response] of invalidDecisions) {
  scenario(`${label} after a successful send is UNKNOWN, charged once, and cannot replay an already taken body`, async t => {
    const f = fixture(t), c = await f.client(); await enter(f); await c.post();
    f.steps.push(input => { assert.equal(f.gate(input), true); return Promise.resolve(response); });
    assert.equal(unknown(await f.host.consider()).code, 'INVALID_DECISION');
    assert.equal(f.resources.budget.usage.total, 2); assert.equal(c.stream.publications().length, 0);
    f.choose('SILENT'); decided(await f.host.consider(), 'SILENT'); assert.equal(f.prompts().at(-1)!.input, null);
  });
}

scenario('a recursively entered send gate is locked before the root callback and cannot reserve or accept either call', async t => {
  const f = fixture(t); const inner: boolean[] = [];
  f.steps.push(input => {
    f.hooks.authority = (binding, phase) => {
      if (phase === 'DECIDE') { delete f.hooks.authority; inner.push(f.gate(input)); }
      return current(binding);
    };
    assert.equal(f.gate(input), false); return Promise.resolve(encode('ENTER'));
  });
  unknown(await f.host.consider()); assert.deepEqual(inner, [false]);
  assert.equal(f.resources.budget.usage.total, 0); assert.equal(snapshot(f).state, 'AWAY');
});

for (const boundary of ['authority', 'hostClock', 'memoryRead', 'memoryClock', 'budgetClock', 'reserve'] as const) {
  scenario(`pause/resume during ${boundary} fences the original final send even when the callback returns normally`, async t => {
    const f = fixture(t); let reentered = 0;
    const interrupt = () => { reentered++; f.host.pause(); f.host.resume(); };
    f.steps.push(input => {
      if (boundary === 'authority') f.hooks.authority = (binding, phase) => {
        if (phase === 'DECIDE') { delete f.hooks.authority; interrupt(); }
        return current(binding);
      };
      else f.hooks[boundary] = () => { delete f.hooks[boundary]; interrupt(); };
      assert.equal(f.gate(input), false); return Promise.resolve(encode('ENTER'));
    });
    unknown(await f.host.consider()); assert.equal(reentered, 1); assert.equal(snapshot(f).state, 'AWAY');
    assert.equal(f.lifetime.dispatches, 0);
    assert.equal(f.resources.budget.usage.total, boundary === 'budgetClock' || boundary === 'reserve' ? 1 : 0);
  });
}

scenario('a nested consider swallowed by root still fences its outer decision, while snapshot observation is pure', async t => {
  const f = fixture(t); let nested: Promise<Result> | undefined;
  f.steps.push(input => {
    f.hooks.authority = (binding, phase) => {
      if (phase === 'DECIDE') { delete f.hooks.authority; nested = f.host.consider(); }
      return current(binding);
    };
    assert.equal(f.gate(input), false); return Promise.resolve(encode('ENTER'));
  });
  unknown(await f.host.consider()); assert(nested); notStarted(await nested, 'BUSY');
  assert.equal(snapshot(f).state, 'AWAY'); assert.equal(f.resources.budget.usage.total, 0);
  const postFence = snapshot(f);
  t.diagnostic(JSON.stringify({ afterFencedCycle: { logicalPending: postFence.logicalPending, actualPending: postFence.actualPending } }));
  await until(() => !f.resources.calls.active, 'the original fenced raw witness must settle before a new cycle');
  f.hooks.authority = binding => { snapshot(f); return current(binding); };
  await enter(f); assert.equal(f.resources.budget.usage.total, 1);
});

scenario('TAKE_INPUT callback reentry drops only the affected stream and does not resurrect participation or consume its body', async t => {
  const f = fixture(t), c = await f.client(); await enter(f); await c.post();
  f.hooks.authority = (binding, phase) => {
    if (phase === 'TAKE_INPUT') { delete f.hooks.authority; f.host.pause(); f.host.resume(); }
    return current(binding);
  };
  unknown(await f.host.consider()); assert.equal(f.rawCalls.length, 1); assert.equal(snapshot(f).state, 'AWAY');
  assert.equal(c.stream.destroyed, true, 'failed interposer must deny so the original live service tears down its affected stream');
  await enter(f); f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
  assert.equal(f.prompts().at(-1)!.input?.text, INPUT);
});

scenario('service monotonic clock pausing Host after OUTPUT authority but before its write cannot publish under a canceled window', async t => {
  const f = fixture(t), c = await f.client(); await enter(f); let atFinalClock = 0;
  f.hooks.authority = (binding, phase) => {
    if (phase === 'OUTPUT') f.hooks.transportClock = () => {
      delete f.hooks.transportClock; atFinalClock++; f.host.pause();
    };
    return current(binding);
  };
  f.choose('PUBLIC_TEXT', OUTPUT); const result = await f.host.consider();
  assert.equal(atFinalClock, 1, 'the real service must reach its clock after the Host OUTPUT interposer');
  assert.equal(c.stream.publications().length, 0, 'a closed Host publication window cannot be rescued by a previously current service callback');
  assert.equal(snapshot(f).state, 'PAUSED'); unknown(result);
});

scenario('deadline elapsed inside final memory sampling cannot be restarted at the raw gate', async t => {
  const f = fixture(t, { timeoutMs: 40 });
  f.steps.push(input => {
    f.hooks.memoryRead = () => { delete f.hooks.memoryRead; f.time.host += 41; };
    assert.equal(f.gate(input), false); return Promise.resolve(encode('ENTER'));
  });
  unknown(await f.host.consider()); assert.equal(f.resources.budget.usage.total, 0);
  assert.equal(snapshot(f).state, 'AWAY');
});

for (const fault of ['BACKWARD', 'NAN', 'THROW'] as const) {
  scenario(`Host clock ${fault} permanently fences this Host and resume cannot start a fresh clock history`, async t => {
    const f = fixture(t);
    f.steps.push(input => {
      f.hooks.hostClock = () => {
        if (fault === 'THROW') throw new Error(ERROR_MATERIAL);
        f.time.host = fault === 'BACKWARD' ? 999 : Number.NaN;
      };
      assert.equal(f.gate(input), false); return Promise.resolve(encode('ENTER'));
    });
    unknown(await f.host.consider()); delete f.hooks.hostClock; f.time.host = 1001;
    f.host.resume(); const later = await f.host.consider(); assert.equal(later.kind, 'NOT_STARTED');
    assert.equal(f.rawCalls.length, 1); assert.equal(f.resources.budget.usage.total, 0); safeMetadata(later); snapshot(f);
  });
}

scenario('logical timeout keeps the original physical permit until late settlement, with no stale publication or input replay', async t => {
  const f = fixture(t, { timeoutMs: 60 }), c = await f.client(); await enter(f); await c.post();
  const raw = deferred<string>(); f.releases.push(() => raw.resolve(encode('PUBLIC_TEXT', OUTPUT)));
  f.steps.push(input => { assert.equal(f.gate(input), true); f.lifetime.dispatches++; return raw.promise; });
  const result = unknown(await f.host.consider()); assert.equal(result.code, 'TIMEOUT');
  assert.equal(snapshot(f).logicalPending, false); assert.equal(snapshot(f).actualPending, true);
  assert.equal(f.rawCalls.at(-1)!.signal.aborted, true); assert.equal(f.resources.budget.usage.total, 2);
  f.host.pause(); f.host.resume(); notStarted(await f.host.consider(), 'BUSY'); assert.equal(f.rawCalls.length, 2);
  raw.resolve(encode('PUBLIC_TEXT', OUTPUT)); await until(() => !f.resources.calls.active);
  assert.equal(c.stream.publications().length, 0); assert.equal(snapshot(f).state, 'AWAY');
  await enter(f); f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
  assert.equal(f.prompts().at(-1)!.input, null); assert.equal(c.stream.publications().length, 0);
});

scenario('a response after the original synthetic deadline cannot accept ENTER even before the native timer fires', async t => {
  const f = fixture(t), raw = deferred<string>(); f.releases.push(() => raw.resolve(encode('ENTER')));
  f.steps.push(input => { assert.equal(f.gate(input), true); return raw.promise; });
  const considered = f.host.consider(); await until(() => f.rawCalls.length === 1);
  f.time.host += 1001; raw.resolve(encode('ENTER')); unknown(await considered);
  assert.equal(snapshot(f).state, 'AWAY'); await until(() => !f.resources.calls.active);
});

scenario('pause promptly ends a pending logical cycle while resume cannot release its physical slot or accept late ENTER', async t => {
  const f = fixture(t), raw = deferred<string>(); f.releases.push(() => raw.resolve(encode('ENTER')));
  f.steps.push(input => { assert.equal(f.gate(input), true); return raw.promise; });
  const pending = f.host.consider(); await until(() => f.rawCalls.length === 1);
  f.host.pause(); assert.equal(unknown(await pending).code, 'PAUSED');
  assert.equal(snapshot(f).state, 'PAUSED'); assert.equal(snapshot(f).logicalPending, false); assert.equal(snapshot(f).actualPending, true);
  f.host.resume(); notStarted(await f.host.consider(), 'BUSY');
  raw.resolve(encode('ENTER')); await until(() => !f.resources.calls.active);
  assert.equal(snapshot(f).state, 'AWAY'); assert.equal(f.resources.budget.usage.total, 1); assert.equal(f.rawCalls.length, 1);
});

scenario('native RawText cleanup settlement, not prompt logical cancellation, releases calls', async t => {
  const f = fixture(t, { timeoutMs: 60 }), cleanup = deferred<void>();
  f.releases.push(() => cleanup.resolve()); let fetches = 0, cancellations = 0;
  const raw = createRawTextHttpPort({ endpoint: 'http://127.0.0.1:9/synthetic-never-connected', model: 'synthetic',
    protocol: 'openai-chat-completions' }, { fetch: async () => {
      fetches++;
      return new Response(new ReadableStream<Uint8Array>({ cancel() { cancellations++; return cleanup.promise; } }),
        { status: 200, headers: { 'content-type': 'application/json' } });
    } });
  f.steps.push(input => raw.generate(input));
  assert.equal(unknown(await f.host.consider()).code, 'TIMEOUT');
  assert.equal(fetches, 1); assert.equal(cancellations, 1); assert.equal(snapshot(f).actualPending, true);
  f.host.pause(); f.host.resume(); notStarted(await f.host.consider(), 'BUSY');
  assert.equal(fetches, 1); cleanup.resolve(); await until(() => !f.resources.calls.active);
  assert.equal(snapshot(f).state, 'AWAY');
});

for (const property of ['constructor', 'then'] as const) {
  scenario(`post-return ${property} mutation cannot invoke foreign hooks or release an original pending raw witness`, async t => {
    const f = fixture(t, { timeoutMs: 60 }), c = await f.client(); await enter(f); await c.post();
    const raw = deferred<string>(); let mutationAttempted = false, mutationApplied = false, hooksRead = 0, settlementRequested = false;
    const settle = () => { settlementRequested = true; raw.resolve(encode('PUBLIC_TEXT', OUTPUT)); };
    f.releases.push(settle);
    f.steps.push(input => {
      assert.equal(f.gate(input), true); f.lifetime.dispatches++;
      assert.equal(Object.hasOwn(raw.promise, property), false);
      queueMicrotask(() => {
        mutationAttempted = true;
        // The object passed the ordinary native-Promise shape check before this microtask. Even if a
        // future implementation makes it non-extensible, the genuine native settlement must remain held.
        mutationApplied = Reflect.defineProperty(raw.promise, property, { configurable: true,
          get() { hooksRead++; throw new Error(ERROR_MATERIAL); } });
      });
      return raw.promise;
    });
    const outcome = unknown(await f.host.consider());
    assert.equal(mutationAttempted, true);
    assert.deepEqual({ foreignHooksRead: hooksRead, originalSettlementRequested: settlementRequested,
      actualPending: snapshot(f).actualPending },
    { foreignHooksRead: 0, originalSettlementRequested: false, actualPending: true });
    assert.equal(outcome.code, 'TIMEOUT'); assert.equal(snapshot(f).logicalPending, false);
    f.host.pause(); f.host.resume(); notStarted(await f.host.consider(), 'BUSY');
    assert.equal(f.rawCalls.length, 2); assert.equal(f.resources.budget.usage.total, 2);
    assert.equal(c.stream.publications().length, 0);
    settle(); await until(() => !f.resources.calls.active, 'only the genuine original raw settlement may release calls');
    assert.equal(hooksRead, 0); assert.equal(snapshot(f).state, 'AWAY'); assert.equal(c.stream.publications().length, 0);
    await enter(f); f.choose('SILENT'); decided(await f.host.consider(), 'SILENT');
    assert.equal(f.prompts().at(-1)!.input, null); assert.equal(c.stream.publications().length, 0);
    t.diagnostic(JSON.stringify({ mutationProperty: property, mutationAttempted, mutationApplied,
      foreignHooksRead: hooksRead, originalSettlementRequested: settlementRequested, finalActualPending: f.resources.calls.active }));
  });
}

scenario('a fulfilled non-string raw value is rejected without assimilating a subsequently installed then getter', async t => {
  const f = fixture(t); let hooksRead = 0, mutationAttempted = false;
  const value: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  const raw = Promise.resolve(value); // Already genuinely fulfilled; at creation the value has no then property.
  f.steps.push(input => {
    assert.equal(f.gate(input), true);
    queueMicrotask(() => {
      mutationAttempted = true;
      Reflect.defineProperty(value, 'then', { get() { hooksRead++; throw new Error(ERROR_MATERIAL); } });
    });
    return raw;
  });
  unknown(await f.host.consider()); assert.equal(mutationAttempted, true);
  assert.equal(hooksRead, 0); assert.equal(snapshot(f).actualPending, false);
  assert.equal(snapshot(f).state, 'AWAY'); assert.equal(f.resources.budget.usage.total, 1);
});

scenario('ordinary rejection with a proxy prototype stays finite UNKNOWN without traversing its foreign prototype', async t => {
  const f = fixture(t); let traps = 0, rejected = false, outcome: Result | undefined;
  const prototype = new Proxy({}, { getPrototypeOf() { traps++; throw new Error(ERROR_MATERIAL); } });
  const rejection: object = Object.create(prototype) as object;
  f.steps.push(input => { assert.equal(f.gate(input), true); return Promise.reject(rejection); });
  await f.host.consider().then(value => { outcome = value; }, () => { rejected = true; });
  assert.deepEqual({ considerRejected: rejected, foreignPrototypeTraps: traps },
    { considerRejected: false, foreignPrototypeTraps: 0 });
  assert(outcome); assert.equal(unknown(outcome).code, 'RAW_FAILURE');
  assert.equal(snapshot(f).actualPending, false); assert.equal(f.resources.budget.usage.total, 1);
  assert.equal(snapshot(f).state, 'AWAY');
  await enter(f); assert.equal(traps, 0);
});

type Hostile = { value: unknown; touches: () => number };
function hostile(kind: string): Hostile {
  let touches = 0; const hit = () => { touches++; throw new Error(ERROR_MATERIAL); };
  let value: unknown;
  if (kind === 'THENABLE_METHOD') value = { then: hit };
  else if (kind === 'THENABLE_GETTER') value = Object.defineProperty({}, 'then', { get: hit });
  else if (kind === 'PROMISE_CONSTRUCTOR') value = Object.defineProperty(Promise.resolve(encode('ENTER')), 'constructor', { get: hit });
  else if (kind === 'PROMISE_THEN') value = Object.defineProperty(Promise.resolve(encode('ENTER')), 'then', { get: hit });
  else if (kind === 'PROMISE_SUBCLASS') {
    class ForeignPromise<T> extends Promise<T> { static get [Symbol.species](): PromiseConstructor { hit(); return Promise; } }
    value = new ForeignPromise<string>(resolve => resolve(encode('ENTER')));
  } else if (kind === 'PROXY') value = new Proxy(Promise.resolve(encode('ENTER')), {
    get: hit, getPrototypeOf: hit, ownKeys: hit, getOwnPropertyDescriptor: hit,
  });
  else if (kind === 'AUTHORITY_GETTER') value = Object.defineProperty({}, 'kind', { enumerable: true, get: hit });
  else assert.fail('unknown hostile fixture kind');
  return { value, touches: () => touches };
}

for (const kind of ['THROW', 'THENABLE_METHOD', 'THENABLE_GETTER', 'PROMISE_CONSTRUCTOR', 'PROMISE_THEN', 'PROMISE_SUBCLASS', 'PROXY']) {
  scenario(`${kind} raw outcome retains an unwitnessed physical slot without invoking foreign hooks`, async t => {
    const f = fixture(t, { timeoutMs: 35 }), bad = kind === 'THROW' ? null : hostile(kind);
    f.lifetime.intentionalHold = true;
    f.steps.push(input => {
      assert.equal(f.gate(input), true); f.lifetime.dispatches++;
      if (kind === 'THROW') throw new Error(ERROR_MATERIAL);
      return bad!.value;
    });
    unknown(await f.host.consider()); assert.equal(bad?.touches() ?? 0, 0);
    assert.equal(snapshot(f).logicalPending, false); assert.equal(snapshot(f).actualPending, true);
    f.host.pause(); f.host.resume(); notStarted(await f.host.consider(), 'BUSY');
    assert.equal(f.rawCalls.length, 1); assert.equal(f.resources.budget.usage.total, 1);
    f.host.close(); assert.equal(f.resources.calls.active, true); assert.equal(bad?.touches() ?? 0, 0);
  });
}

for (const kind of ['AUTHORITY_GETTER', 'THENABLE_METHOD', 'THENABLE_GETTER', 'PROMISE_CONSTRUCTOR', 'PROMISE_THEN', 'PROMISE_SUBCLASS', 'PROXY']) {
  scenario(`${kind} root response is denied without executing getters/species/then or closing an unrelated stream`, async t => {
    const f = fixture(t), c = await f.client(), bad = hostile(kind);
    f.hooks.authority = (binding, phase) => phase === 'DECIDE' ? bad.value : current(binding);
    notStarted(await f.host.consider(), 'AUTHORITY_DENIED');
    assert.equal(bad.touches(), 0); assert.equal(f.rawCalls.length, 0); assert.equal(f.takes(), 0);
    assert.equal(f.resources.budget.usage.total, 0); assert.equal(c.stream.destroyed, false); snapshot(f);
  });
}

scenario('an ordinary native rejected root promise is observed and normalized without leaking rejection material', async t => {
  const f = fixture(t); f.hooks.authority = () => Promise.reject(new Error(ERROR_MATERIAL));
  notStarted(await f.host.consider(), 'AUTHORITY_DENIED'); await tick();
  assert.equal(f.rawCalls.length, 0); snapshot(f);
});

scenario('throwing root currentness denies this cycle without leaking its error or consuming a call', async t => {
  const f = fixture(t), c = await f.client();
  f.hooks.authority = (binding, phase) => {
    if (phase === 'DECIDE') throw new Error(ERROR_MATERIAL);
    return current(binding);
  };
  notStarted(await f.host.consider(), 'AUTHORITY_DENIED');
  assert.equal(f.rawCalls.length, 0); assert.equal(f.resources.budget.usage.total, 0);
  assert.equal(c.stream.destroyed, false); snapshot(f);
});

for (const reason of ['SCOPE_REVOKED', 'ROUTE_REVOKED', 'DIFFERENT_BINDING'] as const) {
  scenario(`${reason} permanently closes the owned live route but retains historical input receipts`, async t => {
    const f = fixture(t), c = await f.client(), accepted = await c.post();
    f.hooks.authority = binding => reason === 'DIFFERENT_BINDING'
      ? current(Object.freeze({ ...binding, routeLease: 'synthetic-other-route' })) : { kind: 'denied', reason };
    const result = await f.host.consider(); assert.equal(result.kind, 'NOT_STARTED');
    assert.equal(snapshot(f).state, 'CLOSED'); assert.equal(c.stream.destroyed, true); assert.equal(f.rawCalls.length, 0);
    delete f.hooks.authority; f.host.resume(); notStarted(await f.host.consider(), 'CLOSED');
    const receipt = await c.receipt(accepted.clientMessageId);
    assert.equal(receipt.statusCode, 200); assert.deepEqual(receipt.json(), accepted.receipt);
    assert.doesNotThrow(() => f.service.owner.issuePairingCode(), 'closing the owned route must not close the unrelated service');
    assert.equal(f.nativeMemory.snapshot().state, 'ACTIVE');
  });
}

scenario('close aborts only its logical work and owned route; the original shared resource remains held until settlement', async t => {
  const f = fixture(t), raw = deferred<string>(); f.releases.push(() => raw.resolve(encode('ENTER')));
  f.steps.push(input => { assert.equal(f.gate(input), true); return raw.promise; });
  const pending = f.host.consider(); await until(() => f.rawCalls.length === 1);
  f.host.close(); f.host.close(); const result = unknown(await pending); assert.equal(result.code, 'CLOSED');
  assert.equal(snapshot(f).state, 'CLOSED'); assert.equal(snapshot(f).actualPending, true);
  assert.equal(f.rawCalls[0]!.signal.aborted, true); assert.equal(f.nativeMemory.snapshot().state, 'ACTIVE');
  assert.doesNotThrow(() => f.service.owner.issuePairingCode());
  raw.resolve(encode('ENTER')); await until(() => !f.resources.calls.active);
  assert.equal(await f.resources.calls.run(new AbortController().signal, () => Promise.resolve('synthetic-other-owner')), 'synthetic-other-owner');
  f.host.resume(); notStarted(await f.host.consider(), 'CLOSED'); assert.equal(f.resources.budget.usage.total, 1);
});
