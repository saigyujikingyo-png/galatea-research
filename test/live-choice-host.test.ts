import { makeTestLeaf } from './fixtures/ephemeral-tls.ts';
const testTLS = makeTestLeaf('localhost');
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { createServer, request as httpsRequest } from 'node:https';
import type { ClientRequest, IncomingMessage, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { Duplex } from 'node:stream';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveAuthority, LiveBinding, LiveInputVolatile, LiveOfferResult, LivePhase, LivePort, LiveReadCurrent } from '../src/chat-live-transport.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { dispatchRawText } from '../src/endogenous-text.ts';
import { createLiveChoiceHost, LiveChoiceHostError } from '../src/live-choice-host.ts';
import type { LiveChoiceHostConfig } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';

function textContent(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected text-only fixture content');
  return value;
}

// Host unit seams only: synthetic root, mailbox and client acknowledgement.
// These tests do not claim native HTTP/TLS/ACK or real TA/model acceptance.
// Public test-only TLS pair reused from the accepted native fixtures. Never deploy.
const CERT: string = testTLS.certificate;
const KEY: string = testTLS.key;

type RawInput = Parameters<RawTextPort['generate']>[0];
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function until(predicate: () => boolean): Promise<void> {
  const end = performance.now() + 1000;
  while (!predicate()) { assert(performance.now() < end, 'synthetic operation did not reach its boundary'); await tick(); }
}
const choice = (value: string, text?: string) => JSON.stringify({ version: 1, choice: value, ...(text === undefined ? {} : { text }) });
function fixture(t: TestContext, options: { timeoutMs?: number; limit?: number;
  durable?: ConstructorParameters<typeof RequestBudget>[2] } = {}) {
  const hooks: {
    clock?: () => void; memory?: () => void; budget?: () => void;
    root?: (binding: LiveBinding, phase: LivePhase | 'DECIDE') => unknown;
    generate?: (input: RawInput) => unknown;
  } = {};
  let mono = 100, available = 100000, rawCalls = 0, fetches = 0, answer = choice('ENTER');
  let readCurrent: LiveReadCurrent | null = null, binding: LiveBinding | null = null, bound = false;
  let closed = false, closeCalls = 0, serviceCloseCalls = 0, takeCalls = 0, offerCalls = 0, connected = true, fence = 0;
  const inputs: LiveInputVolatile[] = [], rawInputs: RawInput[] = [], phases: Array<LivePhase | 'DECIDE'> = [];
  const offers: Array<{ operationId: string; text: string; result: LiveOfferResult }> = [];
  const sender = Object.freeze({ id: 'synthetic-sender', displayName: '合成联系人' });
  const channel = Object.freeze({ id: 'synthetic-channel', displayName: '合成通道' });
  const permit = (phase: LivePhase): boolean => {
    assert(binding && readCurrent);
    const result = readCurrent(binding, phase);
    if (result.kind === 'current') { assert.equal(result.binding, binding); return true; }
    connected = false;
    if (result.reason !== 'TEMPORARILY_UNAVAILABLE') closed = true;
    return false;
  };
  const port: LivePort = Object.freeze({
    binding: () => { assert(binding); return binding; },
    takeInput: () => {
      takeCalls++;
      if (closed || !permit('TAKE_INPUT')) throw new Error('SYNTHETIC_TAKE_DENIED');
      return inputs.shift() ?? null;
    },
    offerPublicText: (offer: { operationId: string; text: string }): LiveOfferResult => {
      offerCalls++;
      if (closed) return Object.freeze({ kind: 'NOT_SENT', code: 'CLOSED' });
      if (!connected) return Object.freeze({ kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
      if (!permit('OUTPUT')) return Object.freeze({ kind: 'NOT_SENT', code: 'UNAVAILABLE' });
      assert(binding);
      const result = Object.freeze({ kind: 'UNKNOWN' as const, serverEpoch: binding.serverEpoch,
        roomEpoch: binding.roomEpoch, operationId: offer.operationId });
      offers.push({ ...offer, result }); return result;
    },
    receipt: (operationId: string) => {
      const result = offers.find(offer => offer.operationId === operationId)?.result;
      return result?.kind === 'UNKNOWN' || result?.kind === 'CLIENT_REPORTED_RECEIVED' ? result : null;
    },
    fence: () => { if (!closed) fence++; },
    close: () => { if (!closed) { closeCalls++; closed = true; connected = false; } },
  });
  const service: ChatHttpService = { handler: () => {}, owner: {
    issuePairingCode: () => ({ code: 'synthetic', validForMs: 1 }), revokeSessions: () => {},
    close: () => { serviceCloseCalls++; },
    bindLive: options => {
      if (bound) throw new Error('SYNTHETIC_ALREADY_BOUND'); bound = true;
      binding = Object.freeze({ run: options.run, routeLease: options.routeLease, serverEpoch: randomUUID(),
        roomEpoch: randomUUID(), senderId: sender.id, channelId: channel.id });
      readCurrent = options.readCurrent; return port;
    },
  } };
  const limit = options.limit ?? 100;
  const budget = new RequestBudget({ total: limit, hourly: limit, daily: limit }, () => { hooks.budget?.(); return mono; }, options.durable);
  const resources = new InteractionResources(budget);
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => mono,
    readMeminfo: () => { hooks.memory?.(); return `MemTotal: 100000 kB\nMemAvailable: ${available} kB\n`; },
  });
  const raw: RawTextPort = { generate: input => {
    rawCalls++; rawInputs.push(input);
    if (hooks.generate) return hooks.generate(input) as Promise<string>;
    const admitted = input.validateBeforeSend();
    if (admitted !== true) return Promise.reject(new Error('SYNTHETIC_SEND_DENIED'));
    fetches++; return Promise.resolve(answer);
  } };
  const config: LiveChoiceHostConfig = {
    service, run: { id: 'synthetic-run', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    routeLease: 'synthetic-live-choice', readCurrent: (b, phase) => {
      phases.push(phase); return (hooks.root ? hooks.root(b, phase) : { kind: 'current', binding: b }) as LiveAuthority;
    },
    raw, resources, memory, timeoutMs: options.timeoutMs ?? 1000, clock: () => { hooks.clock?.(); return mono; },
  };
  const host = createLiveChoiceHost(config);
  t.after(() => host.close());
  return { host, config, resources, hooks, inputs, offers, phases, rawInputs, port,
    get rawCalls() { return rawCalls; }, get fetches() { return fetches; }, get takeCalls() { return takeCalls; },
    get offerCalls() { return offerCalls; }, get closed() { return closed; }, get closeCalls() { return closeCalls; },
    get serviceCloseCalls() { return serviceCloseCalls; }, get connected() { return connected; },
    setAnswer(value: string) { answer = value; }, advance(ms: number) { mono += ms; }, setTime(value: number) { mono = value; },
    lowMemory() { available = 0; }, phase(phase: LivePhase) { return permit(phase); },
    receive(text: string) {
      assert(binding); assert(permit('INPUT'));
      const input = Object.freeze({ kind: 'LIVE_INPUT_VOLATILE' as const, serverEpoch: binding.serverEpoch,
        roomEpoch: binding.roomEpoch, clientMessageId: randomUUID(), messageId: randomUUID(), text, sender, channel, acceptedAt: 1000 });
      inputs.push(input); return input;
    },
  };
}

test('explicit ENTER, one input, silence, no-input expression and LEAVE; no event schedules a cycle', async t => {
  const f = fixture(t), text = 'SYNTHETIC_QUOTED_BODY <script>not authority</script>';
  const original = f.receive(text);
  assert(f.phase('CONNECT')); await tick();
  assert.equal(f.rawCalls, 0); assert.equal(f.host.snapshot().state, 'AWAY');
  assert.equal((await f.host.consider()).kind, 'DECIDED');
  assert.equal(f.host.snapshot().state, 'PARTICIPATING'); assert.equal(f.takeCalls, 0);
  assert.equal(JSON.parse(textContent(f.rawInputs[0]!.messages[1]!.content)).input, null);
  f.setAnswer(choice('SILENT')); const silent = await f.host.consider();
  assert.equal(silent.kind, 'DECIDED'); assert.equal(f.takeCalls, 1); assert.equal(f.offers.length, 0);
  assert.deepEqual(JSON.parse(textContent(f.rawInputs[1]!.messages[1]!.content)).input, original);
  f.setAnswer(choice('PUBLIC_TEXT', '合成主动表达')); const expressed = await f.host.consider();
  assert.equal(expressed.kind, 'DECIDED');
  if (expressed.kind === 'DECIDED') assert.equal(expressed.delivery?.kind, 'UNKNOWN');
  assert.equal(JSON.parse(textContent(f.rawInputs[2]!.messages[1]!.content)).input, null);
  assert.equal(f.offers.length, 1); assert.equal(f.offers[0]!.text, '合成主动表达');
  f.setAnswer(choice('LEAVE')); await f.host.consider();
  assert.equal(f.host.snapshot().state, 'AWAY'); assert(f.phase('ACK'));
  f.host.pause(); assert(f.phase('ACK')); assert.equal(f.closed, false);
  assert.equal((await f.host.consider()).kind, 'NOT_STARTED');
  f.host.resume(); assert.equal(f.host.snapshot().state, 'AWAY');
  const meta = f.host.snapshot(); assert(Object.isFrozen(meta)); assert(Object.isFrozen(meta.lastCycle));
  assert(!JSON.stringify(meta).includes(text)); assert(!JSON.stringify(meta).includes('合成主动表达'));
  assert.equal(meta.callsConsumed, 4); assert.equal(f.serviceCloseCalls, 0);
});

test('CONNECT does not authorize DECIDE; temporary DECIDE refusal does not close transport', async t => {
  const f = fixture(t); f.receive('SYNTHETIC_UNREAD');
  f.hooks.root = (binding, phase) => phase === 'DECIDE'
    ? { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' } : { kind: 'current', binding };
  assert(f.phase('CONNECT'));
  assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.rawCalls, 0); assert.equal(f.takeCalls, 0); assert.equal(f.inputs.length, 1);
  assert.equal(f.host.snapshot().callsConsumed, 0); assert.equal(f.closed, false); assert.equal(f.connected, true);
});

test('preflight memory denial preserves unread input and the original budget', async t => {
  const f = fixture(t); await f.host.consider(); f.receive('SYNTHETIC_STILL_UNREAD'); f.lowMemory();
  assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'MEMORY_DENIED' });
  assert.equal(f.takeCalls, 0); assert.equal(f.inputs.length, 1); assert.equal(f.host.snapshot().callsConsumed, 1);
});

test('pre-existing shared physical work refuses before taking an input', async t => {
  for (const kind of ['calls', 'transport', 'neural'] as const) {
    const f = fixture(t); await f.host.consider(); f.receive('SYNTHETIC_UNREAD');
    const held = deferred<void>(), operation = f.resources[kind].run(new AbortController().signal, () => held.promise);
    assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.equal(f.takeCalls, 0); assert.equal(f.inputs.length, 1);
    f.host.close(); assert.equal(f.resources[kind].active, true);
    held.resolve(); await operation;
  }
});

test('gate omitted, refused but ignored, or repeated cannot accept even valid JSON', async t => {
  for (const behavior of ['omitted', 'ignored', 'repeated'] as const) {
    const f = fixture(t); const gates: unknown[] = [];
    f.hooks.generate = input => {
      if (behavior === 'ignored') f.lowMemory();
      if (behavior !== 'omitted') gates.push(input.validateBeforeSend());
      if (behavior === 'repeated') gates.push(input.validateBeforeSend());
      return Promise.resolve(choice('ENTER'));
    };
    const result = await f.host.consider(); assert.equal(result.kind, 'UNKNOWN', behavior);
    assert.equal(f.host.snapshot().state, 'AWAY'); assert.equal(f.offerCalls, 0);
    assert.equal(f.host.snapshot().callsConsumed, behavior === 'repeated' ? 1 : 0);
    assert.deepEqual(gates, behavior === 'omitted' ? [] : behavior === 'ignored' ? [false] : [true, false]);
  }
});

test('pause/resume keeps lifetime spend and actual permit until native settlement, without replay', async t => {
  const f = fixture(t), pending = deferred<string>(); let admitted: unknown;
  f.hooks.generate = input => { admitted = input.validateBeforeSend(); return pending.promise; };
  const first = f.host.consider(); await until(() => f.rawCalls === 1);
  assert.equal(admitted, true); assert.equal(f.host.snapshot().actualPending, true);
  f.host.pause(); f.host.resume();
  const result = await first; assert.equal(result.kind, 'UNKNOWN');
  if (result.kind === 'UNKNOWN') assert.equal(result.code, 'PAUSED');
  assert.equal(f.host.snapshot().state, 'AWAY'); assert.equal(f.host.snapshot().callsConsumed, 1);
  assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'BUSY' });
  pending.resolve(choice('ENTER')); await until(() => !f.host.snapshot().actualPending);
  assert.equal(f.host.snapshot().state, 'AWAY'); assert.equal(f.rawCalls, 1);
  delete f.hooks.generate; await f.host.consider();
  assert.equal(f.host.snapshot().state, 'PARTICIPATING'); assert.equal(f.host.snapshot().callsConsumed, 2);
});

test('native timeout is logical only; ignored abort and late final cannot enter', async t => {
  const f = fixture(t, { timeoutMs: 25 }), pending = deferred<string>();
  f.hooks.generate = input => { input.validateBeforeSend(); return pending.promise; };
  const result = await f.host.consider(); assert.equal(result.kind, 'UNKNOWN');
  if (result.kind === 'UNKNOWN') assert.equal(result.code, 'TIMEOUT');
  assert.equal(f.host.snapshot().actualPending, true); assert.equal(f.host.snapshot().logicalPending, false);
  pending.resolve(choice('ENTER')); await until(() => !f.host.snapshot().actualPending);
  assert.equal(f.host.snapshot().state, 'AWAY'); assert.equal(f.offerCalls, 0);
});

test('unknown synchronous start/throw and foreign thenables retain the permit without assimilation', async t => {
  for (const behavior of ['throw', 'thenable', 'native-own-then'] as const) {
    const f = fixture(t, { timeoutMs: 25 }); let thenReads = 0;
    f.hooks.generate = input => {
      input.validateBeforeSend();
      if (behavior === 'throw') throw new Error('SYNTHETIC_PRIVATE_PROVIDER_ERROR');
      const result: object = behavior === 'native-own-then' ? Promise.resolve(choice('ENTER')) : {};
      Object.defineProperty(result, 'then', { get() { thenReads++; throw new Error('MUST_NOT_READ'); } });
      return result;
    };
    const result = await f.host.consider(); assert.equal(result.kind, 'UNKNOWN'); assert.equal(thenReads, 0);
    assert.equal(f.host.snapshot().actualPending, true); f.host.pause(); f.host.resume();
    assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'BUSY' });
    f.host.close(); assert.equal(f.host.snapshot().actualPending, true); assert.equal(f.rawCalls, 1);
    t.diagnostic(`${behavior}: conservative physical hold remains; no physical-stop claim`);
  }
});

test('raw witness survives queued constructor/then mutation and stays held until original settlement', async t => {
  for (const property of ['constructor', 'then'] as const) {
    const f = fixture(t, { timeoutMs: 30 }), pending = deferred<string>(); let hookReads = 0;
    t.after(() => pending.resolve(choice('ENTER')));
    f.hooks.generate = input => {
      input.validateBeforeSend();
      queueMicrotask(() => Object.defineProperty(pending.promise, property, {
        get() { hookReads++; throw new Error('SYNTHETIC_MUTATED_RAW_HOOK'); },
      }));
      return pending.promise;
    };
    const operation = f.host.consider(); await until(() => f.rawCalls === 1); await tick();
    assert.equal(hookReads, 0, property); assert.equal(f.host.snapshot().actualPending, true, property);
    const result = await operation; assert.equal(result.kind, 'UNKNOWN');
    assert.equal(f.host.snapshot().actualPending, true);
    assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'BUSY' });
    pending.resolve(choice('ENTER')); await until(() => !f.host.snapshot().actualPending);
    assert.equal(hookReads, 0); assert.equal(f.rawCalls, 1); assert.equal(f.host.snapshot().state, 'AWAY');
  }
});

test('non-string raw fulfillment cannot enter another thenable assimilation in the shared bridge', async () => {
  let hookReads = 0;
  const raw: RawTextPort = { generate() {
    const value = {};
    const settled = Promise.resolve(value);
    queueMicrotask(() => Object.defineProperty(value, 'then', {
      get() { hookReads++; throw new Error('SYNTHETIC_FULFILLMENT_HOOK'); },
    }));
    return settled as unknown as Promise<string>;
  } };
  const witness = dispatchRawText(raw, { decisionId: 'synthetic-direct-bridge', signal: new AbortController().signal,
    validateCurrent: () => true }, Object.freeze([Object.freeze({ role: 'user', content: 'SYNTHETIC' })]));
  let failed = false;
  try { await witness; } catch { failed = true; }
  assert.equal(failed, true); assert.equal(hookReads, 0);
});

test('native rejected Raw settles normally and private/hostile errors do not escape metadata', async t => {
  for (const error of [new Error('SYNTHETIC_PRIVATE_ERROR'), new Proxy({}, { getPrototypeOf() { throw new Error('NO_INSPECTION'); } }),
    Object.create(new Proxy({}, { getPrototypeOf() { throw new Error('SYNTHETIC_PROXY_PROTOTYPE_TRAP'); } })) as object]) {
    const f = fixture(t);
    f.hooks.generate = input => { input.validateBeforeSend(); return Promise.reject(error); };
    const result = await f.host.consider(); assert.equal(result.kind, 'UNKNOWN');
    if (result.kind === 'UNKNOWN') assert.equal(result.code, 'RAW_FAILURE');
    assert.equal(f.host.snapshot().actualPending, false);
    assert(!JSON.stringify(f.host.snapshot()).includes('SYNTHETIC_PRIVATE_ERROR'));
  }
});

test('native denied authority is observed; malformed promise/getter/proxy values are not invoked', async t => {
  let getters = 0;
  const unsafe = Promise.resolve({}); Object.defineProperty(unsafe, 'constructor', { get() { getters++; throw new Error('NO_SPECIES'); } });
  const badValues: unknown[] = [Promise.reject(new Error('SYNTHETIC_ROOT_FAILURE')), unsafe,
    { get then() { getters++; throw new Error('NO_THEN'); } },
    new Proxy({}, { get() { getters++; throw new Error('NO_PROXY'); } })];
  for (const value of badValues) {
    const f = fixture(t); f.hooks.root = () => value;
    assert.equal((await f.host.consider()).kind, 'NOT_STARTED'); assert.equal(f.rawCalls, 0);
  }
  await tick(); assert.equal(getters, 0);
});

test('valid different binding or explicit root revocation permanently closes only the owned port', async t => {
  for (const kind of ['different', 'SCOPE_REVOKED', 'ROUTE_REVOKED'] as const) {
    const f = fixture(t);
    f.hooks.root = binding => kind === 'different'
      ? { kind: 'current', binding: { ...binding, routeLease: 'different-valid-lease' } }
      : { kind: 'denied', reason: kind };
    assert.equal((await f.host.consider()).kind, 'NOT_STARTED');
    assert.equal(f.host.snapshot().state, 'CLOSED'); assert.equal(f.closed, true); assert.equal(f.serviceCloseCalls, 0);
    delete f.hooks.root; f.host.resume(); assert.deepEqual(await f.host.consider(), { kind: 'NOT_STARTED', code: 'CLOSED' });
    assert.equal(f.config.memory.snapshot().state, 'ACTIVE');
  }
});

test('effectful callback reentry is fenced even when swallowed; budget never charges twice', async t => {
  for (const callback of ['root', 'clock', 'memory', 'budget', 'raw'] as const) {
    const f = fixture(t); let fired = false;
    const reenter = () => { if (f.rawCalls > 0 && !fired) { fired = true; f.host.resume(); } };
    if (callback === 'root') f.hooks.root = binding => { reenter(); return { kind: 'current', binding }; };
    if (callback === 'clock') f.hooks.clock = reenter;
    if (callback === 'memory') f.hooks.memory = reenter;
    if (callback === 'budget') f.hooks.budget = reenter;
    if (callback === 'raw') f.hooks.generate = input => { reenter(); input.validateBeforeSend(); return Promise.resolve(choice('ENTER')); };
    const result = await f.host.consider(); assert.equal(fired, true, callback); assert.equal(result.kind, 'UNKNOWN', callback);
    assert.equal(f.fetches, 0, callback); assert.equal(f.host.snapshot().state, 'AWAY');
    assert.equal(f.host.snapshot().callsConsumed, callback === 'budget' ? 1 : 0, callback);
    assert.equal(f.closed, false, callback);
  }
});

test('durable budget callback can pause after consumption without final send admission or refund', async t => {
  let onReserve = () => {}, reserves = 0;
  const f = fixture(t, { durable: { initialTotal: 0, reserve() { reserves++; onReserve(); } } });
  onReserve = () => f.host.pause();
  const result = await f.host.consider(); assert.equal(result.kind, 'UNKNOWN');
  assert.equal(f.fetches, 0); assert.equal(reserves, 1); assert.equal(f.host.snapshot().callsConsumed, 1);
  assert.equal(f.host.snapshot().state, 'PAUSED'); f.host.resume();
  assert.equal(f.host.snapshot().callsConsumed, 1); assert.equal(f.closed, false);
});

test('explicit pause then resume inside a callback returns AWAY while fencing the entire old cycle', async t => {
  const f = fixture(t); let fired = false;
  f.hooks.root = binding => {
    if (f.rawCalls > 0 && !fired) { fired = true; f.host.pause(); f.host.resume(); }
    return { kind: 'current', binding };
  };
  const old = await f.host.consider(); assert.equal(old.kind, 'UNKNOWN'); assert.equal(fired, true);
  assert.equal(f.host.snapshot().state, 'AWAY'); assert.equal(f.host.snapshot().callsConsumed, 0);
  assert.equal(f.fetches, 0); assert.equal(f.offerCalls, 0); assert.equal(f.closed, false);
  await until(() => !f.host.snapshot().actualPending);
  await f.host.consider(); assert.equal(f.host.snapshot().state, 'PARTICIPATING');
  assert.equal(f.host.snapshot().callsConsumed, 1);
});

test('deadline is not renewed at the send gate; a backward clock permanently fences', async t => {
  const f = fixture(t, { timeoutMs: 50 });
  f.hooks.generate = input => { f.advance(50); input.validateBeforeSend(); return Promise.resolve(choice('ENTER')); };
  const expired = await f.host.consider(); assert.equal(expired.kind, 'UNKNOWN');
  if (expired.kind === 'UNKNOWN') assert.equal(expired.code, 'TIMEOUT');
  assert.equal(f.host.snapshot().callsConsumed, 0); assert.equal(f.host.snapshot().state, 'AWAY');
  await until(() => !f.host.snapshot().actualPending);
  f.setTime(10); assert.equal((await f.host.consider()).kind, 'NOT_STARTED');
  assert.equal(f.host.snapshot().state, 'CLOSED'); f.host.resume(); assert.equal(f.host.snapshot().state, 'CLOSED');
});

test('an old gate cannot fence a later cycle, and pure snapshots do not fence the current cycle', async t => {
  const f = fixture(t); let oldGate!: () => unknown;
  f.hooks.generate = input => { oldGate = input.validateBeforeSend; input.validateBeforeSend(); return Promise.resolve(choice('ENTER')); };
  await f.host.consider();
  const held = deferred<string>();
  f.hooks.generate = input => { input.validateBeforeSend(); return held.promise; };
  f.hooks.root = binding => { f.host.snapshot(); return { kind: 'current', binding }; };
  const current = f.host.consider(); await until(() => f.rawCalls === 2);
  assert.equal(oldGate(), false); held.resolve(choice('SILENT'));
  const result = await current; assert.equal(result.kind, 'DECIDED'); assert.equal(f.host.snapshot().state, 'PARTICIPATING');
});

test('invalid or wrong-state decisions consume their original request but do not enter or publish', async t => {
  for (const answer of [choice('SILENT'), choice('ENTER') + 'suffix', choice('PUBLIC_TEXT', 'unexpected'), '{"version":1,"choice":"ENTER","reason":"private"}']) {
    const f = fixture(t); f.setAnswer(answer);
    const result = await f.host.consider(); assert.equal(result.kind, 'UNKNOWN');
    if (result.kind === 'UNKNOWN') assert.equal(result.code, 'INVALID_DECISION');
    assert.equal(f.host.snapshot().state, 'AWAY'); assert.equal(f.offerCalls, 0); assert.equal(f.host.snapshot().callsConsumed, 1);
  }
});

test('constructor rejects closed-shape accessor/proxy configuration without invoking it or closing another binding', t => {
  const f = fixture(t); let reads = 0;
  const bad = { ...f.config }; Object.defineProperty(bad, 'raw', { enumerable: true, get() { reads++; return f.config.raw; } });
  assert.throws(() => createLiveChoiceHost(bad), error => error instanceof LiveChoiceHostError && error.code === 'INVALID_CONFIG');
  assert.throws(() => createLiveChoiceHost(new Proxy(f.config, { ownKeys() { reads++; return []; } })), LiveChoiceHostError);
  assert.equal(reads, 0);
  assert.throws(() => createLiveChoiceHost(f.config), error => error instanceof LiveChoiceHostError && error.code === 'BIND_FAILED');
  assert.equal(f.closed, false); assert.equal(f.serviceCloseCalls, 0);
});

type Json = Record<string, unknown>;
type Session = { cookie: string; csrf: string; epoch: string };
function field(value: Json, key: string): string { assert.equal(typeof value[key], 'string', key); return value[key] as string; }
async function nativeFixture(t: TestContext) {
  const server = createServer({ cert: CERT, key: KEY }), sockets = new Set<Duplex>(), requests = new Set<ClientRequest>();
  let service!: ReturnType<typeof createChatHttpService>, host!: ReturnType<typeof createLiveChoiceHost>, live!: LivePort;
  let answer = choice('ENTER'), publicWrites = 0, outputChecked = false, pauseOnOutputClock = false;
  let rawInput: RawInput | null = null, callCount = 0;
  const verified: boolean[] = [];
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  t.after(async () => {
    host?.close(); service?.owner.close();
    const closing = [...requests, ...sockets].map(resource => new Promise<void>(resolve => resource.once('close', () => resolve())));
    for (const req of requests) req.destroy(); for (const socket of sockets) socket.destroy();
    if (server.listening) await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
    await Promise.all(closing);
    assert.equal(requests.size, 0); assert.equal(sockets.size, 0); assert(verified.every(Boolean));
    t.diagnostic(JSON.stringify({ nativeHttps: verified.length, verifiedTls: verified.filter(Boolean).length,
      openRequests: requests.size, openSockets: sockets.size, model: 0, externalNetwork: 0 }));
  });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  const port = (server.address() as AddressInfo).port, origin = `https://localhost:${port}`;
  service = createChatHttpService({ publicOrigin: origin, sender: { id: 'synthetic-account', displayName: 'Synthetic' },
    channel: { id: 'synthetic-channel', displayName: 'Synthetic' }, clock: { wall: () => 100000,
      monotonic: () => {
        if (pauseOnOutputClock && outputChecked) { pauseOnOutputClock = false; host.pause(); }
        return 1000;
      } } });
  const originalService = service;
  const assembly: ChatHttpService = { handler: service.handler, owner: { ...service.owner,
    bindLive(options) { live = originalService.owner.bindLive(options); return live; } } };
  host = createLiveChoiceHost({ service: assembly,
    run: { id: 'synthetic-native-run', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
    routeLease: 'synthetic-native-live-choice', readCurrent: (binding, phase) => {
      if (phase === 'OUTPUT') outputChecked = true;
      return { kind: 'current', binding };
    }, resources: new InteractionResources(new RequestBudget({ total: 20, hourly: 20, daily: 20 })),
    memory: createLinuxMemoryAdmission({ minimumAvailableBytes: 0, maxSampleAgeMs: 1000 }, {
      platform: 'linux', clock: () => 1000, readMeminfo: () => 'MemTotal: 100000 kB\nMemAvailable: 100000 kB\n',
    }), timeoutMs: 1000, clock: () => 1000,
    raw: { generate(input) {
      callCount++; rawInput = input;
      return input.validateBeforeSend() === true ? Promise.resolve(answer) : Promise.reject(new Error('SYNTHETIC_GATE_DENIED'));
    } },
  });
  server.on('request', (req, res) => {
    const write = res.write;
    res.write = function(this: ServerResponse, ...args: unknown[]) {
      if (typeof args[0] === 'string' && args[0].includes('"kind":"PUBLIC_TEXT"')) publicWrites++;
      return Reflect.apply(write, this, args) as boolean;
    } as unknown as ServerResponse['write'];
    service.handler(req, res);
  });
  const start = (path: string, session?: Session, value?: unknown) => {
    const bytes = value === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(value));
    const response = deferred<IncomingMessage>();
    const req = httpsRequest({ hostname: '127.0.0.1', servername: 'localhost', port, path,
      method: value === undefined ? 'GET' : 'POST', ca: CERT, rejectUnauthorized: true, agent: false,
      headers: { Host: `localhost:${port}`,
        ...(session ? { Cookie: session.cookie, 'X-CSRF-Token': session.csrf } : {}),
        ...(value === undefined ? {} : { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': bytes.length }) },
    }, res => response.resolve(res));
    requests.add(req); req.once('close', () => requests.delete(req));
    req.once('error', error => {
      const code: unknown = Object.getOwnPropertyDescriptor(error, 'code')?.value;
      const known = ['EACCES', 'EPERM', 'ECONNREFUSED', 'ECONNRESET', 'CERT_HAS_EXPIRED', 'CERT_NOT_YET_VALID',
        'ERR_TLS_CERT_ALTNAME_INVALID', 'DEPTH_ZERO_SELF_SIGNED_CERT'];
      response.reject(new Error(`SYNTHETIC_HTTPS_FAILED:${typeof code === 'string' && known.includes(code) ? code : 'UNKNOWN'}`));
    });
    req.setTimeout(5000, () => req.destroy());
    req.once('socket', socket => socket.once('secureConnect', () => {
      verified.push('authorized' in socket && socket.authorized === true);
    }));
    req.end(bytes); return { req, response: response.promise };
  };
  const json = async (path: string, session?: Session, value?: unknown) => {
    const { response } = start(path, session, value), res = await response;
    const chunks: Buffer[] = []; let count = 0;
    for await (const chunk of res) { const bytes = Buffer.from(chunk); count += bytes.length; assert(count <= 65536); chunks.push(bytes); }
    return { status: res.statusCode, body: JSON.parse(Buffer.concat(chunks).toString('utf8')) as Json, headers: res.headers };
  };
  const sessionOf = (reply: Awaited<ReturnType<typeof json>>): Session => {
    const cookie = reply.headers['set-cookie']?.[0]; assert(cookie);
    return { cookie: cookie.split(';')[0]!, csrf: field(reply.body, 'csrfToken'), epoch: field(reply.body, 'serverEpoch') };
  };
  const login = async (): Promise<Session> => {
    const anonymous = await json('/api/session'); assert.equal(anonymous.status, 200);
    const paired = await json('/api/session', sessionOf(anonymous), { version: 1, pairingCode: service.owner.issuePairingCode().code });
    assert.equal(paired.status, 200); return sessionOf(paired);
  };
  const stream = async (session: Session) => {
    const { req, response } = start(`/api/live/events?serverEpoch=${session.epoch}`, session), res = await response;
    assert.equal(res.statusCode, 200);
    const frames: Json[] = [], errors: string[] = [], closed = deferred<void>(); let pending = '', ended = false;
    res.setEncoding('utf8');
    res.on('data', (chunk: string) => {
      pending += chunk;
      if (Buffer.byteLength(pending) > 65536) { errors.push('FRAME_TOO_LARGE'); req.destroy(); return; }
      for (;;) {
        const marker = pending.indexOf('\n\n'); if (marker < 0) break;
        const block = pending.slice(0, marker); pending = pending.slice(marker + 2);
        if (block.startsWith(':')) continue;
        try { frames.push(JSON.parse(block.slice(6)) as Json); } catch { errors.push('INVALID_JSON'); }
      }
    });
    res.once('error', () => {}); res.once('close', () => { ended = true; closed.resolve(); });
    await until(() => frames.some(frame => frame.kind === 'READY'));
    return { frames, errors, closed: closed.promise, get ended() { return ended; }, req };
  };
  return { host, json, login, stream, get live() { return live; }, get rawInput() { return rawInput; },
    get publicWrites() { return publicWrites; }, get callCount() { return callCount; }, setAnswer(value: string) { answer = value; },
    armPauseAfterOutputAuthority() { outputChecked = false; pauseOnOutputClock = true; },
  };
}

test('native service clock after OUTPUT is fenced; temporary fence preserves input/receipt and legitimate late ACK',
  { timeout: 15000 }, async t => {
    const f = await nativeFixture(t), session = await f.login(), stream = await f.stream(session);
    const ready = stream.frames.find(frame => frame.kind === 'READY')!;
    const identity = { version: 1, serverEpoch: session.epoch, roomEpoch: field(ready, 'roomEpoch'), streamId: field(ready, 'streamId') };
    const clientMessageId = randomUUID(), text = 'SYNTHETIC_NATIVE_INPUT';
    const accepted = await f.json('/api/live/messages', session, { ...identity, clientMessageId, text });
    assert.equal(accepted.status, 202); assert.equal(f.callCount, 0);
    f.live.fence(); await tick(); assert.equal(stream.ended, false);
    await f.host.consider(); f.setAnswer(choice('SILENT')); await f.host.consider();
    assert(f.rawInput); assert.equal(JSON.parse(textContent(f.rawInput.messages[1]!.content)).input.text, text);
    f.setAnswer(choice('PUBLIC_TEXT', 'SYNTHETIC_PUBLIC_ACCEPTED')); const published = await f.host.consider();
    assert.equal(published.kind, 'DECIDED');
    await until(() => stream.frames.some(frame => frame.kind === 'PUBLIC_TEXT'));
    const frame = stream.frames.find(value => value.kind === 'PUBLIC_TEXT')!;
    const operationId = field(frame, 'operationId');
    const before = f.live.receipt(operationId); assert.equal(before?.kind, 'UNKNOWN');
    f.live.fence(); assert.deepEqual(f.live.receipt(operationId), before); assert.equal(stream.ended, false);
    f.setAnswer(choice('LEAVE')); await f.host.consider(); f.host.pause(); await tick();
    assert.equal(stream.ended, false, 'idle temporary fencing does not tear down an otherwise current stream');
    const ack = await f.json('/api/live/acks', session, { ...identity, operationId, ackNonce: field(frame, 'ackNonce') });
    assert.equal(ack.status, 200); assert.equal(ack.body.kind, 'CLIENT_REPORTED_RECEIVED');
    assert.equal(f.live.receipt(operationId)?.kind, 'CLIENT_REPORTED_RECEIVED');
    const receipt = await f.json(`/api/live/receipts/${clientMessageId}?serverEpoch=${identity.serverEpoch}&roomEpoch=${identity.roomEpoch}`, session);
    assert.equal(receipt.status, 200); assert.equal(receipt.body.messageId, accepted.body.messageId);

    f.host.resume(); f.setAnswer(choice('ENTER')); await f.host.consider();
    f.setAnswer(choice('PUBLIC_TEXT', 'SYNTHETIC_MUST_NOT_WRITE')); f.armPauseAfterOutputAuthority();
    const refused = await f.host.consider(); assert.equal(refused.kind, 'UNKNOWN');
    assert.equal(f.host.snapshot().state, 'PAUSED'); assert.equal(f.publicWrites, 1);
    await until(() => stream.ended); await stream.closed;
    assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 1);
    assert.deepEqual(stream.errors, []);
    const explicitlyReconnected = await f.stream(session);
    assert(explicitlyReconnected.frames.some(frame => frame.kind === 'READY'), 'temporary fence did not permanently close the route');
    assert.equal(f.live.receipt(operationId)?.kind, 'CLIENT_REPORTED_RECEIVED');
  });
