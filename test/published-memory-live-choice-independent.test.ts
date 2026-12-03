import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { mkdtempSync } from 'node:fs';
import { IncomingMessage } from 'node:http';
import type { OutgoingHttpHeaders, ServerResponse } from 'node:http';
import { Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { TLSSocket } from 'node:tls';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { Proposal, RunTicket, ScopeIdentity, SourceRef } from '../src/contracts.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createLiveChoiceHost } from '../src/live-choice-host.ts';
import * as oldCodec from '../src/live-choice-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPrivateWorkingState, createPrivateWorkingStateForRun } from '../src/private-working-state.ts';
import type { WorkingStateSelection, WorkingStateSlots } from '../src/private-working-state.ts';
import { createPublishedMemoryLiveChoiceHost, PublishedMemoryLiveChoiceHostError } from '../src/published-memory-live-choice-host.ts';
import { PUBLISHED_MEMORY_CONTEXT_MAX_BYTES } from '../src/published-memory-live-choice-codec.ts';
import { createRawTextHttpPort } from '../src/raw-text-http.ts';
import type { RawTextMessage, RawTextPort } from '../src/raw-text-http.ts';
import { MemoryStore } from '../src/store.ts';
import { publish } from './retrieval-fixtures.ts';

// Independently authored from frozen contract A5C5F992CB9FC648DAC4FC35DC1D15FE77E625928381C34015EC88CFBD533296
// plus frozen addendum C9B67C860A92484EA60A4286A561664797B589AA9B7DBE9827DD6782EDA574BE,
// and separately committed addendum 02 C838F9C63915E3A797CE5ADA5941C2FA96F2EA4D3EEB11F4BA6FB48A9AA57698,
// and baseline 8be8ec254df41c918f4eed0d46c90ecbd5fb133b, before reading the new implementation/author tests.
// All records, grants, accounts, clocks and model responses are synthetic. Actual AnchoredVault/Store public
// APIs publish the memories. Actual ChatHttpService handlers mint pairing, READY, inbound records and ACKs.
// The response sink and unconnected native TLSSocket seam follow the baseline independent Host tests:
// they establish a connected service stream, NOT a TLS handshake, browser policy or deployed identity.
// Temporary stores are retained, never deleted. Unsupported witnesses intentionally retain their permits.

type Host = ReturnType<typeof createPublishedMemoryLiveChoiceHost>;
type Config = Parameters<typeof createPublishedMemoryLiveChoiceHost>[0];
type Result = Awaited<ReturnType<Host['consider']>>;
type RawRequest = Parameters<RawTextPort['generate']>[0];
type Json = Record<string, unknown>;
type Credentials = { cookie: string; csrf: string; epoch: string };
const WHO: ScopeIdentity = { tenantId: 'synthetic-published-choice', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const ROOT_BODY = 'SYNTHETIC_ANCESTOR_ONLY_DO_NOT_SEND';
const SECRET = 'SYNTHETIC_SELECTED_PRIVATE_STATEMENT';
const UNSELECTED = 'SYNTHETIC_UNSELECTED_DO_NOT_SEND';
const INPUT = 'SYNTHETIC_EXTERNAL_MESSAGE_NOT_A_MEMORY';
const OUTPUT = 'SYNTHETIC_PUBLIC_TEXT';
const ERROR_BODY = 'SYNTHETIC_CAUGHT_ERROR_DO_NOT_EXPOSE';
const PURPOSE = 'published-working-memory-for-live-choice';
const encode = (choice: string, text?: string) => JSON.stringify({ version: 1, choice, ...(text === undefined ? {} : { text }) });
const slots = (patch: Partial<WorkingStateSlots> = {}): WorkingStateSlots => ({
  goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null, ...patch,
});
const tick = (): Promise<void> => new Promise(resolve => setImmediate(resolve));
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
async function until(predicate: () => boolean): Promise<void> {
  const deadline = performance.now() + 3000;
  while (!predicate()) { assert(performance.now() < deadline, 'synthetic condition did not settle'); await tick(); }
}
function code(expected: string) {
  return (error: unknown) => error instanceof PublishedMemoryLiveChoiceHostError
    && error.code === expected && error.message === expected && !String(error).includes(ERROR_BODY);
}
function selectedPayload(messages: readonly RawTextMessage[]): Json {
  const candidates = messages.filter(message => message.role === 'user').flatMap(message => {
    assert.ok(typeof message.content === 'string');
    try { const value = JSON.parse(message.content) as Json; return value.purpose === PURPOSE ? [value] : []; }
    catch { return []; }
  });
  assert.equal(candidates.length, 1, 'one separate complete JSON memory payload');
  return candidates[0]!;
}
function livePayload(messages: readonly RawTextMessage[]): Json {
  const result = messages.filter(message => message.role === 'user').flatMap(message => {
    assert.ok(typeof message.content === 'string');
    try { const value = JSON.parse(message.content) as Json; return value.purpose === 'live-participation-choice' ? [value] : []; }
    catch { return []; }
  });
  assert.equal(result.length, 1); return result[0]!;
}
function noPrivateMetadata(value: unknown): void {
  const encoded = JSON.stringify(value) ?? '';
  for (const text of [ROOT_BODY, SECRET, UNSELECTED, INPUT, OUTPUT, ERROR_BODY]) assert(!encoded.includes(text));
  if (value === null || typeof value !== 'object') return;
  assert(Object.isFrozen(value));
  for (const [key, descriptor] of Object.entries(Object.getOwnPropertyDescriptors(value))) {
    assert(Object.hasOwn(descriptor, 'value'));
    assert(!/^(?:statement|text|messages|reasoning|contextGrant|slots|ackNonce|input|body)$/i.test(key));
    noPrivateMetadata(descriptor.value);
  }
}

class Sink extends EventEmitter {
  statusCode = 0; headers: OutgoingHttpHeaders = {}; headersSent = false;
  writableEnded = false; destroyed = false; readonly chunks: string[] = []; readonly socket: TLSSocket;
  constructor(socket: TLSSocket) { super(); this.socket = socket; }
  writeHead(status: number, headers: OutgoingHttpHeaders): this {
    this.statusCode = status; this.headers = headers; this.headersSent = true; return this;
  }
  write(chunk: string | Uint8Array): boolean {
    assert(!this.destroyed && !this.writableEnded, 'write after synthetic response closure');
    this.chunks.push(typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8')); return true;
  }
  end(chunk?: string | Uint8Array): this {
    if (chunk !== undefined) this.write(chunk); this.writableEnded = true; this.emit('finish'); return this;
  }
  destroy(): this {
    if (!this.destroyed) { this.destroyed = true; this.emit('close'); this.socket.destroy(); } return this;
  }
  json(): Json { return JSON.parse(this.chunks.join('')) as Json; }
  frames(): Json[] {
    return this.chunks.join('').split('\n\n').filter(block => block.startsWith('data: '))
      .map(block => JSON.parse(block.slice(6)) as Json);
  }
  publications(): Json[] { return this.frames().filter(frame => frame.kind === 'PUBLIC_TEXT'); }
}

function fixture(t: TestContext, timeoutMs = 1000) {
  let wall = 100_000, eventCount = 0;
  const hooks: { reserve?: () => void; memoryRead?: () => void; hostClock?: () => void;
    transportClock?: () => void; storeWall?: () => number } = {};
  const directory = mkdtempSync(join(tmpdir(), 'published-memory-choice-independent-'));
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'),
    authorityId: 'synthetic-authority', custodyDomain: 'synthetic-independent-domain' });
  const vaultConfig = { directory: join(directory, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic-instance',
    storageDomain: 'synthetic-vault-domain', authority, keys: generateKeySet() };
  const vault = AnchoredVault.create(vaultConfig, 32, { clock: { wall: () => hooks.storeWall?.() ?? wall, monotonic: () => 1000 } });
  const store = vault.store, scope = store.ensureScope(WHO);
  const resources = new InteractionResources(new RequestBudget({ total: 32, hourly: 32, daily: 32 }, () => 1000,
    { initialTotal: 0, reserve() { hooks.reserve?.(); } }));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => 1000,
    readMeminfo: () => { hooks.memoryRead?.(); return 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'; },
  });
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-published-choice.invalid',
    sender: { id: 'synthetic-correspondent', displayName: 'Synthetic correspondent' },
    channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { monotonic: () => { hooks.transportClock?.(); return 1000; }, wall: () => wall } });
  const rawCalls: RawRequest[] = [], gateResults: unknown[] = [], steps: Array<(input: RawRequest) => unknown> = [];
  const hosts: Host[] = [], releases: Array<() => void> = [], sinks: Sink[] = [], sockets = new Set<Socket>();
  const socketClosures: Promise<void>[] = [], callbackErrors: unknown[] = [];
  const lifetime = { intentionalHold: false };
  const raw: RawTextPort = { generate(input) {
    rawCalls.push(input);
    const step = steps.shift();
    if (step === undefined) {
      callbackErrors.push(new Error('unexpected automatic or extra raw invocation'));
      return Promise.resolve(encode('REST'));
    }
    // Preserve the original return object, including unsupported witnesses.
    return step(input) as Promise<string>;
  } };
  const event = (text = ROOT_BODY): SourceRef => {
    const accepted = store.acceptEvent(store.scope(scope.id), {
      source: 'synthetic-local-publication', eventKey: `synthetic-${++eventCount}`,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: text, occurredAt: null },
    });
    return { id: accepted.id, revision: accepted.revision };
  };
  const publishMemory = (refs: SourceRef[], patch: Partial<Proposal> = {}): SourceRef => publish(store, store.scope(scope.id), refs,
    { kind: 'claim', statement: SECRET, basis: 'self_report', validFrom: null, validTo: null, ...patch });
  function config(refs: readonly SourceRef[], patch: Partial<Config> = {}): Config {
    return { vault, run: store.beginRun(store.scope(scope.id)), identity: { ...WHO }, service,
      route: { lease: 'synthetic-route', senderId: 'synthetic-correspondent', channelId: 'synthetic-channel',
        decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: refs.map(ref => ({ ...ref })), read: true, choiceUse: true },
      raw, resources, memory, timeoutMs, clock: () => { hooks.hostClock?.(); return 1000; }, ...patch };
  }
  function mount(value: Config): Host { const host = createPublishedMemoryLiveChoiceHost(value); hosts.push(host); return host; }
  function gate(input: RawRequest): boolean {
    try { const verdict = input.validateBeforeSend(); gateResults.push(verdict); return verdict === true; }
    catch { gateResults.push('THREW'); return false; }
  }
  function choose(choice: string, text?: string): void {
    steps.push(input => gate(input) ? Promise.resolve(encode(choice, text)) : Promise.reject(new Error(ERROR_BODY)));
  }
  function hold(final = encode('ENTER')) {
    const pending = deferred<string>(); releases.push(() => pending.resolve(final));
    steps.push(input => gate(input) ? pending.promise : Promise.reject(new Error(ERROR_BODY)));
    return pending;
  }
  function track(socket: Socket): void {
    sockets.add(socket); socket.on('error', () => {});
    socketClosures.push(new Promise(resolve => socket.once('close', () => { sockets.delete(socket); resolve(); })));
  }
  function start(path: string, credentials?: Credentials, value?: unknown): Sink {
    const underlying = new Socket(); track(underlying);
    const socket = new TLSSocket(underlying); track(socket);
    const request = new IncomingMessage(socket), response = new Sink(socket); sinks.push(response);
    request.method = value === undefined ? 'GET' : 'POST'; request.url = path;
    const body = value === undefined ? null : Buffer.from(JSON.stringify(value));
    request.rawHeaders = ['Host', 'synthetic-published-choice.invalid',
      ...(credentials ? ['Cookie', credentials.cookie, 'X-CSRF-Token', credentials.csrf] : []),
      ...(body ? ['Origin', 'https://synthetic-published-choice.invalid', 'Content-Type', 'application/json', 'Content-Length', String(body.length)] : [])];
    service.handler(request, response as unknown as ServerResponse);
    request.complete = true; if (body) request.emit('data', body); request.emit('end'); return response;
  }
  async function request(path: string, credentials?: Credentials, value?: unknown): Promise<Sink> {
    const response = start(path, credentials, value); await until(() => response.writableEnded || response.destroyed);
    assert(response.writableEnded); response.destroy(); return response;
  }
  function credentials(response: Sink): Credentials {
    const data = response.json(), cookies = response.headers['Set-Cookie'] ?? response.headers['set-cookie'];
    const first = Array.isArray(cookies) ? cookies[0] : cookies;
    assert.equal(typeof first, 'string'); assert.equal(typeof data.csrfToken, 'string'); assert.equal(typeof data.serverEpoch, 'string');
    return { cookie: (first as string).split(';')[0]!, csrf: data.csrfToken as string, epoch: data.serverEpoch as string };
  }
  async function client() {
    const anonymous = await request('/api/session'); assert.equal(anonymous.statusCode, 200);
    const paired = await request('/api/session', credentials(anonymous), { version: 1, pairingCode: service.owner.issuePairingCode().code });
    assert.equal(paired.statusCode, 200); const session = credentials(paired);
    const stream = start(`/api/live/events?serverEpoch=${session.epoch}`, session);
    assert.equal(stream.statusCode, 200); const ready = stream.frames()[0]!; assert.equal(ready.kind, 'READY');
    return { stream, ready, session,
      async post(text = INPUT) {
        const clientMessageId = randomUUID();
        const response = await request('/api/live/messages', session, { version: 1, serverEpoch: session.epoch,
          roomEpoch: ready.roomEpoch, streamId: ready.streamId, clientMessageId, text });
        assert.equal(response.statusCode, 202); assert.equal(response.json().kind, 'ACCEPTED_VOLATILE'); return response.json();
      },
      ack: (frame: Json) => request('/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
        roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce }),
    };
  }
  t.after(async () => {
    for (const key of Object.keys(hooks) as Array<keyof typeof hooks>) delete hooks[key];
    for (const release of releases) release(); for (const host of hosts) host.close(); service.owner.close(); memory.close();
    for (const sink of sinks) sink.destroy(); for (const socket of sockets) socket.destroy();
    await Promise.all(socketClosures); await tick(); assert.equal(sockets.size, 0);
    if (lifetime.intentionalHold) {
      assert.equal(resources.calls.active, true);
      t.diagnostic('INTENTIONALLY_HELD: unsupported synthetic witness; no actual-settlement/reclaimed claim and no physical I/O handle.');
    } else await until(() => !resources.calls.active && !resources.transport.active && !resources.neural.active);
    vault.close(); authority.close();
    if (callbackErrors.length) throw callbackErrors[0];
  });
  return { vault, vaultConfig, store, scope, service, memory, resources, raw, rawCalls, steps, gateResults, lifetime,
    hooks, releases, event, publishMemory, config, mount, choose, hold, gate, client, request, setWall: (value: number) => { wall = value; } };
}
type Fixture = ReturnType<typeof fixture>;
async function decide(f: Fixture, host: Host, selection: WorkingStateSelection, choice: string, text?: string): Promise<Result> {
  f.choose(choice, text); const result = await host.consider(selection); await until(() => !f.resources.calls.active);
  assert.equal(result.kind, 'DECIDED'); if (result.kind === 'DECIDED') assert.equal(result.choice, choice); return result;
}

test('only exact host-selected published fields reach the actual RawText HTTP serialization boundary', async t => {
  const f = fixture(t), root = f.event(), other = f.publishMemory([root], { statement: UNSELECTED });
  const a = f.publishMemory([root], { kind: 'commitment' });
  const b = f.publishMemory([root], { kind: 'belief', basis: 'inference', statement: 'SYNTHETIC_UNCERTAIN', validFrom: 99_000, validTo: 101_000 });
  let body = '';
  const raw = createRawTextHttpPort({ endpoint: 'http://127.0.0.1:18451/v1/chat/completions', model: 'synthetic-model',
    protocol: 'openai-chat-completions' }, { fetch: (async (_url, init) => {
      body = String(init?.body); return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
        message: { role: 'assistant', content: encode('REST') } }] }), { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch });
  const before = f.vault.head, run = f.store.beginRun(f.scope), host = f.mount(f.config([a, b, other], { raw, run }));
  const selected = host.select(slots({ goal: a, adoptedConclusion: b, nextStep: a }));
  const result = await host.consider(selected); assert.equal(result.kind, 'DECIDED');
  const messages = (JSON.parse(body) as { messages: RawTextMessage[] }).messages, payload = selectedPayload(messages);
  assert.deepEqual(payload, { version: 1, purpose: PURPOSE, selectedBy: 'host', slots: {
    goal: { ref: a, kind: 'commitment', basis: 'self_report', statement: SECRET, validFrom: null, validTo: null },
    adoptedConclusion: { ref: b, kind: 'belief', basis: 'inference', statement: 'SYNTHETIC_UNCERTAIN', validFrom: 99_000, validTo: 101_000 },
    openQuestion: null, nextStep: { ref: a, kind: 'commitment', basis: 'self_report', statement: SECRET, validFrom: null, validTo: null },
  } });
  assert.equal(PUBLISHED_MEMORY_CONTEXT_MAX_BYTES, 32768);
  assert(Buffer.byteLength(JSON.stringify(payload)) <= PUBLISHED_MEMORY_CONTEXT_MAX_BYTES);
  for (const forbidden of [ROOT_BODY, UNSELECTED, root.id, other.id, WHO.tenantId, WHO.relationshipId, 'contextGrant']) assert(!body.includes(forbidden));
  for (const message of messages.filter(message => message.role === 'system')) {
    assert.ok(typeof message.content === 'string');
    assert(!message.content.includes(SECRET));
  }
  assert.equal(f.store.scope(f.scope.id).runtimeEpoch, run.runtimeEpoch); assert.deepEqual(f.vault.head, before);
  noPrivateMetadata(result); noPrivateMetadata(host.snapshot());
});

test('construction rejects mismatched actual scope, identity, run, artifact and paired route', async t => {
  const mutations: Array<[string, (c: Config) => Config]> = [
    ...(['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const).map(field => [field,
      (c: Config): Config => ({ ...c, identity: { ...c.identity, [field]: 'foreign' } })] as [string, (c: Config) => Config]),
    ['scope', c => ({ ...c, run: { ...c.run, id: 'absent-scope' } })],
    ['generation', c => ({ ...c, run: { ...c.run, generation: c.run.generation + 1 } })],
    ['consent', c => ({ ...c, run: { ...c.run, consentRevision: c.run.consentRevision + 1 } })],
    ['runtime', c => ({ ...c, run: { ...c.run, runtimeEpoch: c.run.runtimeEpoch + 1 } })],
    ['artifact', c => ({ ...c, run: { ...c.run, artifactId: 'absent-artifact' } })],
    ['sender', c => ({ ...c, route: { ...c.route, senderId: 'other-correspondent' } })],
    ['channel', c => ({ ...c, route: { ...c.route, channelId: 'other-channel' } })],
  ];
  for (const [name, mutate] of mutations) await t.test(name, child => {
    const f = fixture(child), ref = f.publishMemory([f.event()]), before = f.store.scope(f.scope.id);
    assert.throws(() => f.mount(mutate(f.config([ref]))), code('INVALID_CONFIG'));
    assert.deepEqual(f.store.scope(f.scope.id), before); assert.equal(f.rawCalls.length, 0);
  });
});

test('closed grants reject duplicate or malformed refs, accessors, proxies and extra authority without foreign hooks', t => {
  const f = fixture(t), root = f.event(), ref = f.publishMemory([root]), base = f.config([ref]); let reads = 0;
  const overLimit = [ref, ...Array.from({ length: 4 }, () => f.publishMemory([root]))];
  const accessor = { ...ref }; Object.defineProperty(accessor, 'id', { enumerable: true, get() { reads++; throw new Error(ERROR_BODY); } });
  const proxy = new Proxy([ref], { get() { reads++; throw new Error(ERROR_BODY); }, ownKeys() { reads++; throw new Error(ERROR_BODY); } });
  const grants: unknown[] = [
    { ...base.contextGrant, refs: [ref, { ...ref }] }, { ...base.contextGrant, refs: [{ ...ref, revision: 0 }] },
    { ...base.contextGrant, refs: overLimit }, { ...base.contextGrant, purpose: 'GENERIC_MEMORY_PERMISSION' },
    { ...base.contextGrant, refs: [accessor] }, { ...base.contextGrant, refs: proxy },
    { ...base.contextGrant, read: false }, { ...base.contextGrant, choiceUse: false },
    { ...base.contextGrant, disclosure: 'EVERYWHERE' }, { ...base.contextGrant, wildcard: true },
    { ...base.contextGrant, [Symbol('private-extra')]: true },
  ];
  for (const grant of grants) assert.throws(() => f.mount({ ...base, contextGrant: grant } as Config), code('INVALID_CONFIG'));
  assert.equal(reads, 0); assert.equal(f.rawCalls.length, 0);
});

test('closed construction records reject hostile fields without reading getters or proxy traps', t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), base = f.config([ref]); let reads = 0;
  const get = () => { reads++; throw new Error(ERROR_BODY); };
  const accessor = { ...base }; Object.defineProperty(accessor, 'vault', { enumerable: true, get });
  const run = { ...base.run }; Object.defineProperty(run, 'runtimeEpoch', { enumerable: true, get });
  const route = new Proxy(base.route, { get, ownKeys: get, getPrototypeOf: get });
  const invalid: unknown[] = [accessor, { ...base, run }, { ...base, route },
    { ...base, identity: { ...base.identity, [Symbol('ungranted')]: true } },
    { ...base, arbitraryPermission: true }];
  for (const config of invalid) assert.throws(() => f.mount(config as Config), code('INVALID_CONFIG'));
  assert.equal(reads, 0); assert.equal(f.rawCalls.length, 0);
});

test('caller mutation cannot retarget identity, source grant, run or route flags', async t => {
  const f = fixture(t), root = f.event(), allowed = f.publishMemory([root]), outside = f.publishMemory([root], { statement: UNSELECTED });
  const config = f.config([allowed]), host = f.mount(config);
  (config.identity as ScopeIdentity).subjectId = 'later-forged'; (config.run as RunTicket).runtimeEpoch++;
  (config.route as { senderId: string; express: boolean }).senderId = 'later-recipient';
  (config.route as { express: boolean }).express = false;
  (config.contextGrant.refs as SourceRef[])[0]!.id = outside.id;
  const selection = host.select(slots({ goal: allowed })); await decide(f, host, selection, 'REST');
  assert.equal((selectedPayload(f.rawCalls[0]!.messages).slots as Json).goal !== null, true);
  assert(!JSON.stringify(f.rawCalls[0]!.messages).includes(UNSELECTED));
});

test('only granted published records can be selected; malformed slot accessors never run', async t => {
  for (const kind of ['ungranted', 'event', 'revision', 'accessor'] as const) await t.test(kind, child => {
    const f = fixture(child), root = f.event(), allowed = f.publishMemory([root]), outside = f.publishMemory([root], { statement: UNSELECTED });
    let host: Host;
    try { host = f.mount(f.config(kind === 'event' ? [root] : [allowed])); }
    catch (error) {
      // A root event can be refused eagerly at construction or at select; it never becomes published context.
      assert.equal(kind, 'event'); assert(code('INVALID_CONFIG')(error)); assert.equal(f.rawCalls.length, 0); return;
    }
    let reads = 0;
    let value: WorkingStateSlots = slots({ goal: kind === 'ungranted' ? outside : kind === 'event' ? root : { ...allowed, revision: 2 } });
    if (kind === 'accessor') { value = slots(); Object.defineProperty(value, 'goal', { enumerable: true, get() { reads++; throw new Error(ERROR_BODY); } }); }
    assert.throws(() => host.select(value), code('SELECTION_REFUSED')); assert.equal(reads, 0); assert.equal(f.rawCalls.length, 0);
  });
});

test('mail alone does not invoke cognition and invalid selection does not consume the original input', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), host = f.mount(f.config([ref])), c = await f.client();
  const selected = host.select(slots({ goal: ref })); await c.post(); await tick(); assert.equal(f.rawCalls.length, 0);
  await decide(f, host, selected, 'ENTER'); assert.equal(livePayload(f.rawCalls[0]!.messages).input, null);
  const denied = await host.consider({ ...selected }); assert.deepEqual(denied, { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.rawCalls.length, 1); await decide(f, host, selected, 'SILENT');
  assert.equal((livePayload(f.rawCalls[1]!.messages).input as Json).text, INPUT);
  assert.equal(JSON.stringify(selectedPayload(f.rawCalls[1]!.messages)).includes(INPUT), false);
});

test('default NONE blocks real connected OUTPUT with UNAVAILABLE and leaves the route usable', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), config = f.config([ref]), host = f.mount(config);
  const c = await f.client(), selected = host.select(slots({ goal: ref }));
  await decide(f, host, selected, 'ENTER'); const result = await decide(f, host, selected, 'PUBLIC_TEXT', OUTPUT);
  assert.equal(result.kind, 'DECIDED'); if (result.kind === 'DECIDED') assert.deepEqual(result.delivery, { kind: 'NOT_SENT', code: 'UNAVAILABLE' });
  assert.equal(c.stream.publications().length, 0); assert(c.stream.destroyed || c.stream.writableEnded);
  assert.equal(host.snapshot().state, 'PARTICIPATING');
  const nextClient = await f.client(), empty = host.select(slots());
  await decide(f, host, empty, 'PUBLIC_TEXT', OUTPUT); assert.equal(nextClient.stream.publications().length, 1);
  noPrivateMetadata(host.snapshot());
});

test('fixed route flags apply at their own decision, input and expression phases', async t => {
  for (const flag of ['decide', 'takeInput', 'express'] as const) await t.test(flag, async child => {
    const f = fixture(child), ref = f.publishMemory([f.event()]), base = f.config([ref]);
    const host = f.mount({ ...base, route: { ...base.route, [flag]: false },
      contextGrant: { ...base.contextGrant, disclosure: 'BOUND_ROUTE' } });
    const selected = host.select(slots({ goal: ref })), c = await f.client();
    await c.post();
    if (flag === 'decide') {
      assert.deepEqual(await host.consider(selected), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
      assert.equal(f.rawCalls.length, 0); assert.equal(f.resources.budget.usage.total, 0); return;
    }
    await decide(f, host, selected, 'ENTER');
    const result = await decide(f, host, selected, flag === 'express' ? 'PUBLIC_TEXT' : 'SILENT',
      flag === 'express' ? OUTPUT : undefined);
    if (flag === 'takeInput') {
      assert.equal(livePayload(f.rawCalls[1]!.messages).input, null); assert.equal(host.snapshot().lastCycle?.inputTaken, false);
    }
    else if (result.kind === 'DECIDED') assert.deepEqual(result.delivery, { kind: 'NOT_SENT', code: 'UNAVAILABLE' });
    assert.equal(c.stream.publications().length, 0);
  });
});

test('BOUND_ROUTE allows original public expression; pause and later context expiry do not reject its original ACK', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()], { validTo: 100_100 }), base = f.config([ref]);
  const host = f.mount({ ...base, contextGrant: { ...base.contextGrant, disclosure: 'BOUND_ROUTE' } }), c = await f.client();
  const selected = host.select(slots({ goal: ref })); await decide(f, host, selected, 'ENTER');
  const result = await decide(f, host, selected, 'PUBLIC_TEXT', OUTPUT);
  assert.equal(result.kind, 'DECIDED'); if (result.kind === 'DECIDED') assert.equal(result.delivery?.kind, 'UNKNOWN');
  const frame = c.stream.publications()[0]!; assert.equal(frame.text, OUTPUT);
  host.pause(); f.setWall(100_200);
  const ack = await c.ack(frame); assert.equal(ack.statusCode, 200); assert.equal(ack.json().kind, 'CLIENT_REPORTED_RECEIVED');
  assert.throws(() => host.select(slots()), code('PAUSED')); host.resume(); assert.equal(host.snapshot().state, 'AWAY');
  assert.deepEqual(await host.consider(selected), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  await decide(f, host, host.select(slots()), 'REST'); noPrivateMetadata(host.snapshot());
});

test('context overflow is refused before taking mail, without truncation or consuming a raw call', async t => {
  const f = fixture(t), small = f.publishMemory([f.event()]), huge = f.publishMemory([f.event()], { statement: '界'.repeat(4096) });
  const host = f.mount(f.config([small, huge])), c = await f.client();
  await decide(f, host, host.select(slots()), 'ENTER'); await c.post();
  const large = host.select(slots({ goal: huge, adoptedConclusion: huge, openQuestion: huge, nextStep: huge }));
  assert.deepEqual(await host.consider(large), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.rawCalls.length, 1); assert.equal(f.resources.budget.usage.total, 1);
  await decide(f, host, host.select(slots({ goal: small })), 'SILENT');
  assert.equal((livePayload(f.rawCalls[1]!.messages).input as Json).text, INPUT);
});

test('a copied, superseded or foreign handle cannot read or replace the current selection', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), host = f.mount(f.config([ref]));
  const old = host.select(slots({ goal: ref })), current = host.select(slots({ nextStep: ref }));
  const g = fixture(t), foreignRef = g.publishMemory([g.event()]), foreignHost = g.mount(g.config([foreignRef]));
  const foreign = foreignHost.select(slots({ goal: foreignRef })); let traps = 0;
  const proxy = new Proxy({}, { get() { traps++; throw new Error(ERROR_BODY); }, ownKeys() { traps++; throw new Error(ERROR_BODY); } });
  for (const invalid of [old, { ...current }, foreign, proxy])
    assert.deepEqual(await host.consider(invalid as WorkingStateSelection), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(traps, 0); assert.equal(f.rawCalls.length, 0); await decide(f, host, current, 'REST');
});

for (const mutation of ['expire', 'revoke-ancestor', 'correct-ancestor', 'purge', 'consent', 'close-vault'] as const) {
  test(`original capture becomes unusable after ${mutation} while a public decision is pending`, async t => {
    const f = fixture(t), root = f.event(), parent = f.publishMemory([root]);
    const ref = f.publishMemory([parent], { validTo: 100_100 }), base = f.config([ref]);
    const host = f.mount({ ...base, contextGrant: { ...base.contextGrant, disclosure: 'BOUND_ROUTE' } }), c = await f.client();
    const selected = host.select(slots({ goal: ref })); await decide(f, host, selected, 'ENTER');
    const pending = f.hold(encode('PUBLIC_TEXT', OUTPUT)), result = host.consider(selected);
    await until(() => f.rawCalls.length === 2); assert.equal(f.resources.calls.active, true);
    if (mutation === 'expire') f.setWall(100_200);
    else if (mutation === 'revoke-ancestor') f.store.revoke(f.scope, root);
    else if (mutation === 'correct-ancestor') f.store.reviseEvent(f.scope, root, {
      speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_CORRECTION', occurredAt: null });
    else if (mutation === 'purge') f.store.purge(f.scope);
    else if (mutation === 'consent') f.store.setLearningConsent(f.scope, true);
    else f.vault.close();
    pending.resolve(encode('PUBLIC_TEXT', OUTPUT)); assert.equal((await result).kind, 'UNKNOWN');
    await until(() => !f.resources.calls.active); assert.equal(c.stream.publications().length, 0);
    assert.equal(f.resources.budget.usage.total, 2); noPrivateMetadata(host.snapshot());
  });
}

for (const mutation of ['expire', 'revoke-selected'] as const) {
  test(`the service clock cannot legitimize old context after ${mutation} at OUTPUT`, async t => {
    const f = fixture(t), ref = f.publishMemory([f.event()], { validTo: 100_100 }), base = f.config([ref]);
    const host = f.mount({ ...base, contextGrant: { ...base.contextGrant, disclosure: 'BOUND_ROUTE' } }), c = await f.client();
    const selected = host.select(slots({ goal: ref })); await decide(f, host, selected, 'ENTER');
    const pending = f.hold(encode('PUBLIC_TEXT', OUTPUT)), result = host.consider(selected);
    await until(() => f.rawCalls.length === 2); let mutations = 0;
    f.hooks.transportClock = () => {
      delete f.hooks.transportClock; mutations++;
      // This is the authority mutation alone: do not call host.close, host.pause or a port fence.
      if (mutation === 'expire') f.setWall(100_200); else f.store.revoke(f.scope, ref);
    };
    pending.resolve(encode('PUBLIC_TEXT', OUTPUT)); const outcome = await result;
    await until(() => !f.resources.calls.active); assert.equal(mutations, 1);
    assert.equal(c.stream.publications().length, 0);
    if (outcome.kind === 'DECIDED') {
      assert.equal(outcome.choice, 'PUBLIC_TEXT'); assert.equal(outcome.delivery?.kind, 'NOT_SENT');
    } else assert.equal(outcome.kind, 'UNKNOWN');
    noPrivateMetadata(outcome); noPrivateMetadata(host.snapshot());
  });

  test(`original service output record stays absent when its clock causes ${mutation}`, async t => {
    const f = fixture(t), ref = f.publishMemory([f.event()], { validTo: 100_100 }), run = f.store.beginRun(f.scope);
    const working = createPrivateWorkingState({ store: f.store, identity: WHO,
      epoch: { id: run.id, generation: run.generation, consentRevision: run.consentRevision },
      validateCurrent: () => { f.store.validateRun(run); return true; } });
    const selected = working.select(slots({ goal: ref })); let outputReads = 0, mutations = 0;
    const port = f.service.owner.bindLive({ run, routeLease: 'synthetic-addendum-route', readCurrent(binding, phase) {
      try {
        if (phase === 'OUTPUT') { outputReads++; working.read(selected); }
        else f.store.validateRun(run);
        return { kind: 'current', binding };
      } catch { return { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' }; }
    } });
    t.after(() => { working.close(); port.close(); });
    const c = await f.client(), operationId = randomUUID();
    f.hooks.transportClock = () => {
      delete f.hooks.transportClock; mutations++;
      if (mutation === 'expire') f.setWall(100_200); else f.store.revoke(f.scope, ref);
    };
    assert.deepEqual(port.offerPublicText({ operationId, text: OUTPUT }), { kind: 'NOT_SENT', code: 'UNAVAILABLE' });
    assert.equal(mutations, 1); assert(outputReads >= 2, 'reconsult OUTPUT after its original monotonic callback');
    assert.equal(c.stream.publications().length, 0); assert.equal(port.receipt(operationId), null);
  });
}

test('validateRun retains predicates while leaving existing endogenous control, fanout and checkpoint bytes untouched', t => {
  let wall = 100_000, mutations = 0, writes = 0;
  let controlWriter: ((expected: string | null, next: string) => void) | undefined;
  const store = new MemoryStore(':memory:', { schemaVersion: 2, clock: { wall: () => wall, monotonic: () => 1000 },
    persist: () => { writes++; }, bindEndogenousWriter: writer => { controlWriter = writer; },
    endogenousMutation: encoded => { mutations++; return `${encoded}.unexpected-mutation`; } });
  t.after(() => store.close());
  const initial = store.ensureScope(WHO); store.setLearningConsent(initial, true); const scope = store.scope(initial.id);
  const root = store.acceptEvent(scope, { source: 'synthetic-addendum', eventKey: 'control', evidence: {
    speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: ROOT_BODY, occurredAt: null } });
  const ref = publish(store, scope, [root], { kind: 'claim', statement: SECRET, basis: 'self_report', validFrom: null, validTo: 100_100 });
  // Register synthetic metadata only: no model, training, worker or artifact file is executed or opened.
  const register = () => {
    const job = store.beginJob(scope, [ref], 'training'), lease = store.claimLease(scope, job.id);
    return store.registerArtifact(scope, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-never-executed' }).id;
  };
  const activeId = register(), inactiveId = register(), activeRun = store.activateArtifact(scope, activeId);
  const run = store.beginRun(store.scope(scope.id)); assert(controlWriter); controlWriter(null, 'SYNTHETIC_EXISTING_CONTROL');
  const before = store.snapshot(), control = store.endogenousControl(), writesBefore = writes, mutationsBefore = mutations;
  store.validateRun(run); store.validateRun(activeRun); store.validateRun(run);
  for (const invalid of [
    { ...run, id: 'absent-scope' }, { ...run, generation: run.generation + 1 },
    { ...run, consentRevision: run.consentRevision + 1 }, { ...run, runtimeEpoch: run.runtimeEpoch + 1 },
    { ...run, artifactId: 'absent-artifact' }, { ...run, artifactId: inactiveId },
  ]) assert.throws(() => store.validateRun(invalid));
  wall = 100_200; assert.throws(() => store.validateRun(activeRun), 'expired artifact source closure remains invalid');
  store.validateRun(run);
  assert.equal(mutations, mutationsBefore); assert.equal(writes, writesBefore);
  assert.equal(store.endogenousControl(), control); assert.deepEqual(store.snapshot(), before);
});

test('mutation inside final reservation prevents actual fetch without refunding the consumed budget', async t => {
  const f = fixture(t), root = f.event(), ref = f.publishMemory([root]); let fetches = 0;
  const raw = createRawTextHttpPort({ endpoint: 'http://127.0.0.1:18452/v1/chat/completions', model: 'synthetic',
    protocol: 'openai-chat-completions' }, { fetch: (async () => { fetches++; return new Response('{}'); }) as typeof fetch });
  const host = f.mount(f.config([ref], { raw })), selected = host.select(slots({ goal: ref }));
  f.hooks.reserve = () => { delete f.hooks.reserve; f.store.revoke(f.scope, root); };
  assert.equal((await host.consider(selected)).kind, 'UNKNOWN'); await until(() => !f.resources.calls.active);
  assert.equal(fetches, 0); assert.equal(f.resources.budget.usage.total, 1);
});

test('BUSY precedes selection inspection and pause cannot release ignored-abort work or revive its handle', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), host = f.mount(f.config([ref]));
  const selected = host.select(slots({ goal: ref })), pending = f.hold(), result = host.consider(selected);
  await until(() => f.rawCalls.length === 1); let traps = 0;
  const hostile = new Proxy({}, { get() { traps++; throw new Error(ERROR_BODY); }, ownKeys() { traps++; throw new Error(ERROR_BODY); } });
  assert.deepEqual(await host.consider(hostile as WorkingStateSelection), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.throws(() => host.select(hostile as WorkingStateSlots), code('BUSY')); assert.equal(traps, 0);
  host.pause(); assert.equal((await result).kind, 'UNKNOWN'); assert.equal(f.resources.calls.active, true);
  host.resume(); assert.equal(host.snapshot().state, 'AWAY');
  assert.throws(() => host.select(slots()), code('BUSY'));
  assert.deepEqual(await host.consider(selected), { kind: 'NOT_STARTED', code: 'BUSY' });
  pending.resolve(encode('ENTER')); await until(() => !f.resources.calls.active);
  assert.deepEqual(await host.consider(selected), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  await decide(f, host, host.select(slots()), 'REST'); assert.equal(f.rawCalls.length, 2);
});

test('context reentry through a trusted memory callback fences the original cycle', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), host = f.mount(f.config([ref]));
  const selected = host.select(slots({ goal: ref })); let nested: Promise<Result> | undefined;
  f.hooks.memoryRead = () => { delete f.hooks.memoryRead; nested = host.consider(selected); };
  const outer = await host.consider(selected); assert.notEqual(outer.kind, 'DECIDED');
  assert(nested); assert.deepEqual(await nested, { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.rawCalls.length, 0); assert.equal(f.resources.budget.usage.total, 0);
});

for (const unsupported of ['thenable', 'own-constructor', 'throws-after-gate'] as const) {
  test(`new composition does not launder ${unsupported} into a settled raw witness`, async t => {
    const f = fixture(t, 25), ref = f.publishMemory([f.event()]), host = f.mount(f.config([ref]));
    const selected = host.select(slots({ goal: ref })); let hooks = 0;
    f.lifetime.intentionalHold = true;
    f.steps.push(input => {
      f.gate(input);
      if (unsupported === 'throws-after-gate') throw new Error(ERROR_BODY);
      if (unsupported === 'thenable') return Object.defineProperty({}, 'then', { get() { hooks++; throw new Error(ERROR_BODY); } });
      const result = Promise.resolve(encode('ENTER'));
      Object.defineProperty(result, 'constructor', { get() { hooks++; throw new Error(ERROR_BODY); } }); return result;
    });
    assert.equal((await host.consider(selected)).kind, 'UNKNOWN'); assert.equal(hooks, 0);
    assert.equal(f.resources.calls.active, true); host.pause(); host.resume();
    assert.equal(host.snapshot().actualPending, true); assert.equal(f.resources.budget.usage.total, 1);
    noPrivateMetadata(host.snapshot());
  });
}

test('post-return native Promise mutation cannot bypass the original synchronous witness attachment', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), host = f.mount(f.config([ref]));
  const selected = host.select(slots({ goal: ref })), pending = deferred<string>(); let hooks = 0;
  f.releases.push(() => pending.resolve(encode('REST')));
  f.steps.push(input => {
    f.gate(input);
    queueMicrotask(() => Object.defineProperty(pending.promise, 'then', { get() { hooks++; throw new Error(ERROR_BODY); } }));
    return pending.promise;
  });
  const result = host.consider(selected); await until(() => f.rawCalls.length === 1); await tick();
  assert.equal(f.resources.calls.active, true); pending.resolve(encode('REST'));
  assert.equal((await result).kind, 'DECIDED'); await until(() => !f.resources.calls.active); assert.equal(hooks, 0);
});

test('closing the composition retains borrowed vault, service and resource owners', async t => {
  const f = fixture(t), ref = f.publishMemory([f.event()]), host = f.mount(f.config([ref]));
  const selected = host.select(slots({ goal: ref })); host.close(); host.close(); host.pause(); host.resume();
  assert.throws(() => host.select(slots()), code('CLOSED'));
  assert.deepEqual(await host.consider(selected), { kind: 'NOT_STARTED', code: 'CLOSED' });
  assert.equal(f.store.scope(f.scope.id).subjectId, WHO.subjectId); assert(f.service.owner.issuePairingCode().code);
  assert.equal(f.memory.check(() => true), true); assert.equal(f.resources.calls.active, false);
});

test('the old factory and codec retain their closed public surface', t => {
  assert.deepEqual(Object.keys(oldCodec).sort(), ['buildLiveChoiceMessages', 'decodeLiveChoice']);
  assert.throws(() => oldCodec.buildLiveChoiceMessages({ cycleId: randomUUID(), mode: 'AWAY', input: null,
    memory: {} } as Parameters<typeof oldCodec.buildLiveChoiceMessages>[0]));
  const f = fixture(t), run = f.store.beginRun(f.scope);
  assert.throws(() => createLiveChoiceHost({ service: f.service, run, routeLease: 'old-route', raw: f.raw,
    resources: f.resources, memory: f.memory, timeoutMs: 1000, readCurrent: binding => ({ kind: 'current', binding }),
    contextGrant: {} } as Parameters<typeof createLiveChoiceHost>[0]));
  assert.equal(f.rawCalls.length, 0);
});

// Addendum 02 additions. The original main/addendum-01 assertions above remain preserved in commit 59cd6e8.
const ARTIFACT_ONLY = 'SYNTHETIC_ARTIFACT_SOURCE_NEVER_SELECTED_OR_SENT';
function artifactFixture(f: Fixture, artifactValidTo = 100_100, selectedValidTo: number | null = null) {
  f.store.setLearningConsent(f.store.scope(f.scope.id), true);
  const scope = f.store.scope(f.scope.id);
  const artifactSource = f.publishMemory([f.event()], { statement: ARTIFACT_ONLY, validTo: artifactValidTo });
  const selected = f.publishMemory([f.event()], { validTo: selectedValidTo });
  const register = () => {
    // Metadata-only synthetic training-job registration; no training process or model artifact is executed.
    const job = f.store.beginJob(scope, [artifactSource], 'training'), lease = f.store.claimLease(scope, job.id);
    return f.store.registerArtifact(scope, job.id, lease.token,
      { sha256: 'b'.repeat(64), implementation: 'synthetic-no-artifact-file' }).id;
  };
  const active = register(), inactive = register(), run = f.store.activateArtifact(scope, active);
  return { artifactSource, selected, inactive, run };
}

test('joint retrieval samples one asOf for artifact and selected source without returning artifact contents or writing', t => {
  const f = fixture(t), a = artifactFixture(f), before = f.store.snapshot(), head = f.vault.head;
  let reads = 0;
  f.hooks.storeWall = () => 100_099 + reads++;
  const view = f.store.retrievalSnapshotForRun(a.run, [a.selected]);
  assert.equal(reads, 1); assert.equal(view.asOf, 100_099); assert.equal(view.selected.length, 1);
  assert.equal(view.selected[0]!.memory.id, a.selected.id);
  for (const forbidden of [ARTIFACT_ONLY, a.artifactSource.id, a.inactive, a.run.artifactId!])
    assert(!JSON.stringify(view).includes(forbidden));
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  // The next sampled time is exactly expiry; the same selected B remains live, but artifact A cannot authorize it.
  assert.throws(() => f.store.retrievalSnapshotForRun(a.run, [a.selected]));
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
});

test('joint retrieval is read-only with an existing mutation-sensitive control cell', t => {
  let writes = 0, mutations = 0, writer: ((expected: string | null, next: string) => void) | undefined;
  const store = new MemoryStore(':memory:', { schemaVersion: 2, clock: { wall: () => 100_000, monotonic: () => 1000 },
    persist: () => { writes++; }, bindEndogenousWriter: value => { writer = value; },
    endogenousMutation: encoded => { mutations++; return `${encoded}.unexpected`; } });
  t.after(() => store.close()); const scope = store.ensureScope(WHO);
  const root = store.acceptEvent(scope, { source: 'synthetic-joint-control', eventKey: 'once', evidence: {
    speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: ROOT_BODY, occurredAt: null } });
  const ref = publish(store, scope, [root]), run = store.beginRun(scope);
  assert(writer); writer(null, 'SYNTHETIC_JOINT_EXISTING_CONTROL');
  const before = store.snapshot(), control = store.endogenousControl(), writesBefore = writes, mutationsBefore = mutations;
  assert.equal(store.retrievalSnapshotForRun(run, [ref]).selected[0]!.memory.id, ref.id);
  assert.equal(mutations, mutationsBefore); assert.equal(writes, writesBefore);
  assert.equal(store.endogenousControl(), control); assert.deepEqual(store.snapshot(), before);
});

test('joint retrieval preserves inactive artifact, revoked closure and selected-source TTL failures', async t => {
  for (const failure of ['inactive-artifact', 'revoked-artifact-source', 'selected-ttl'] as const) await t.test(failure, child => {
    const f = fixture(child), a = artifactFixture(f, 101_000, 100_100);
    assert.equal(f.store.retrievalSnapshotForRun(a.run, [a.selected]).selected.length, 1);
    if (failure === 'inactive-artifact')
      assert.throws(() => f.store.retrievalSnapshotForRun({ ...a.run, artifactId: a.inactive }, [a.selected]));
    else if (failure === 'revoked-artifact-source') {
      f.store.revoke(f.store.scope(f.scope.id), a.artifactSource);
      assert.throws(() => f.store.retrievalSnapshotForRun(a.run, [a.selected]));
    } else {
      f.setWall(100_100); assert.throws(() => f.store.retrievalSnapshotForRun(a.run, [a.selected]));
    }
  });
});

test('run-bound working state copies the ticket and rejects artifact expiry at its final observation', t => {
  const f = fixture(t), a = artifactFixture(f), ticket = { ...a.run };
  const owner = createPrivateWorkingStateForRun({ store: f.store, run: ticket, identity: WHO, validateCurrent: () => true });
  t.after(() => owner.close()); const selected = owner.select(slots({ goal: a.selected }));
  ticket.artifactId = null; ticket.runtimeEpoch++;
  let reads = 0; f.hooks.storeWall = () => { reads++; return 100_000; };
  assert.equal(owner.read(selected).slots.goal!.memory.id, a.selected.id);
  const lastObservation = reads; assert(lastObservation > 0); reads = 0;
  f.hooks.storeWall = () => ++reads >= lastObservation ? 100_100 : 100_000;
  assert.throws(() => owner.read(selected), 'artifact authority must be checked at the final PWS asOf too');
  assert.equal(reads, lastObservation);
  assert.throws(() => createPrivateWorkingState({ store: f.store,
    epoch: { id: a.run.id, generation: a.run.generation, consentRevision: a.run.consentRevision },
    identity: WHO, validateCurrent: () => true, run: a.run } as Parameters<typeof createPrivateWorkingState>[0]));
});

test('artifact expiry on the last wall sample of final send cannot reach actual fetch', async t => {
  const f = fixture(t), a = artifactFixture(f);
  let phase: 'measure' | 'expire' = 'measure', armed = false, reads = 0, lastSendRead = 0, wall = 100_000;
  const fetched: Array<{ phase: string; wall: number; body: string }> = [];
  f.hooks.storeWall = () => {
    if (armed) {
      reads++;
      if (phase === 'expire' && reads >= lastSendRead) wall = 100_100;
    }
    return wall;
  };
  const http = createRawTextHttpPort({ endpoint: 'http://127.0.0.1:18453/v1/chat/completions', model: 'synthetic-artifact',
    protocol: 'openai-chat-completions' }, { fetch: (async (_url, init) => {
      fetched.push({ phase, wall, body: String(init?.body) });
      if (phase === 'measure') lastSendRead = reads;
      return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
        message: { role: 'assistant', content: encode('REST') } }] }), { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch });
  const raw: RawTextPort = { generate(input) {
    // The baseline actual HTTP port has a synchronous gate then fetch. Return its exact native Promise unchanged.
    reads = 0; armed = true;
    try { return http.generate(input); } finally { armed = false; }
  } };
  const host = f.mount(f.config([a.selected], { raw, run: a.run })), selected = host.select(slots({ goal: a.selected }));
  assert.equal((await host.consider(selected)).kind, 'DECIDED'); await until(() => !f.resources.calls.active);
  assert.equal(fetched.length, 1); assert(lastSendRead > 0); assert(!fetched[0]!.body.includes(ARTIFACT_ONLY));
  phase = 'expire'; const result = await host.consider(selected); await until(() => !f.resources.calls.active);
  assert.equal(wall, 100_100, 'expiry was crossed inside the real final send gate');
  assert.equal(fetched.length, 1, 'no fetch may occur once final selected-source time reaches artifact expiry');
  assert.equal(result.kind, 'UNKNOWN'); noPrivateMetadata(host.snapshot());
});

test('artifact-source expiry in the OUTPUT clock prevents publication even when selected memory stays valid', async t => {
  const f = fixture(t), a = artifactFixture(f), base = f.config([a.selected], { run: a.run });
  const host = f.mount({ ...base, contextGrant: { ...base.contextGrant, disclosure: 'BOUND_ROUTE' } });
  const c = await f.client(), selected = host.select(slots({ goal: a.selected }));
  await decide(f, host, selected, 'ENTER');
  const pending = f.hold(encode('PUBLIC_TEXT', OUTPUT)), result = host.consider(selected);
  await until(() => f.rawCalls.length === 2); let expiries = 0;
  f.hooks.transportClock = () => { delete f.hooks.transportClock; expiries++; f.setWall(100_100); };
  pending.resolve(encode('PUBLIC_TEXT', OUTPUT)); const outcome = await result; await until(() => !f.resources.calls.active);
  assert.equal(expiries, 1); assert.equal(c.stream.publications().length, 0);
  if (outcome.kind === 'DECIDED') assert.equal(outcome.delivery?.kind, 'NOT_SENT'); else assert.equal(outcome.kind, 'UNKNOWN');
  assert(!JSON.stringify(f.rawCalls[1]!.messages).includes(ARTIFACT_ONLY));
});
