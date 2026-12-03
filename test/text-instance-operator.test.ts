import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { request as httpsRequest } from 'node:https';
import type { ClientRequest, OutgoingHttpHeaders } from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { resolveRawTextHttpConfig } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextRequestRecipe } from '../src/raw-text-http.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { createOwnedTextInstanceOperator, createTextInstanceOperator, TEXT_INSTANCE_MODEL_BASELINE, TextInstanceOperatorError } from '../src/text-instance-operator.ts';
import type { TextInstanceOperatorConfig, TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
import { admission, assertDuplicateRefused, authorityConfig, configFor, decision, emptySlots,
  CERT, freePort, MAX_CALLS, provision, rejectsWith, scriptedRaw, tempRoot, until, VAULT_ID } from './fixtures/text-instance-launcher-child.ts';

const recipe = (thinking: RawTextRequestRecipe['thinking'] = 'medium'): RawTextRequestRecipe =>
  ({ kind: 'nemotron-3.5-vllm-text-v1', thinking, temperature: 0.65, topP: 0.95 });
const configuration = (http: Partial<RawTextHttpConfig> = {}): TextInstanceOperatorConfig => ({
  model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: 'unknown', adapter: { kind: 'unknown' } },
  backend: { kind: 'vllm', version: 'unknown', precision: { weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'auto', ssmState: 'float32' } },
  http: { endpoint: 'http://127.0.0.1:1/v1/chat/completions', model: 'synthetic-alias', protocol: 'openai-chat-completions', ...http },
});
const digest = (value: string): string => createHash('sha256').update(value).digest('hex');
const inertFetch = (() => { throw new Error('SYNTHETIC_FETCH_MUST_NOT_RUN'); }) as typeof fetch;

function setup(t: TestContext) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission();
  const instances: TextInstance[] = [];
  t.after(async () => { for (const instance of instances) await instance.close(); memory.close(); });
  const config = async (mode: 'create' | 'open' = 'create', scopeId: string | null = null): Promise<TextInstanceOperatorLaunchConfig> => {
    const { raw, ...launch } = configFor({ mode, scopeId, root, keys, memory, raw: scriptedRaw().raw, port: await freePort() });
    return launch;
  };
  return { root, keys, memory, config, keep(instance: TextInstance) { instances.push(instance); return instance; } };
}

async function modelServer(t: TestContext) {
  const bodies: string[] = [], authorizations: unknown[] = [], script: string[] = [];
  const server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on('data', (chunk: Buffer) => chunks.push(chunk));
    request.once('end', () => {
      bodies.push(Buffer.concat(chunks).toString('utf8')); authorizations.push(request.headers.authorization);
      const content = script.shift();
      const body = JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }] });
      response.writeHead(200, { 'content-type': 'application/json' }); response.end(body);
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }));
  const endpoint = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/chat/completions`;
  const guardedFetch = ((url, init) => { assert.equal(String(url), endpoint); return fetch(url, init); }) as typeof fetch;
  return { bodies, authorizations, script, endpoint, guardedFetch };
}

test('operator binds a frozen normalized declaration without endpoint, alias, keys, body or attestation', () => {
  const caller = configuration({ requestRecipe: recipe() });
  const operator = createTextInstanceOperator(caller, { apiKey: 'SYNTHETIC_SECRET_A', fetch: inertFetch });
  const { sha256, ...declaration } = operator.binding;
  assert.equal(sha256, digest(JSON.stringify(declaration)));
  assert.equal(operator.binding.request.endpointSha256, digest(caller.http.endpoint));
  assert.equal(operator.binding.request.modelAliasSha256, digest(caller.http.model));
  assert.equal(operator.binding.backendEvidence, 'NOT_VERIFIED');
  assert.equal(operator.binding.model.adapter.kind, 'unknown');
  assert.equal(operator.binding.request.responseProfile, 'strict-openai-final-v1');
  for (const object of [operator, operator.binding, operator.binding.model, operator.binding.model.adapter,
    operator.binding.backend, operator.binding.backend.precision, operator.binding.request, operator.binding.request.requestRecipe])
    assert(Object.isFrozen(object));
  assert(!Object.isFrozen(caller)); assert(!Object.isFrozen(caller.http.requestRecipe));
  const serialized = JSON.stringify(operator);
  for (const privateValue of [caller.http.endpoint, caller.http.model, 'SYNTHETIC_SECRET_A']) assert(!serialized.includes(privateValue));
  assert.equal(createTextInstanceOperator(caller, { apiKey: 'SYNTHETIC_SECRET_B', fetch: inertFetch }).binding.sha256, sha256);
  Object.assign(caller.http.requestRecipe!, { thinking: 'off' });
  Object.assign(caller.backend.precision, { compute: 'bfloat16' });
  Object.assign(caller.model.adapter, { kind: 'none' });
  assert.equal(operator.binding.request.requestRecipe?.thinking, 'medium');
  assert.equal(operator.binding.backend.precision.compute, 'unknown');
  assert.equal(operator.binding.model.adapter.kind, 'unknown');
  assert.notEqual(createTextInstanceOperator(caller, { fetch: inertFetch }).binding.sha256, sha256);
});

test('normalization keeps omission distinct and canonicalizes defaults and data-property order', () => {
  const input = configuration(), baseline = createTextInstanceOperator(input, { fetch: inertFetch }).binding;
  assert.equal(baseline.request.requestRecipe, null);
  assert(!Object.hasOwn(resolveRawTextHttpConfig(input.http), 'requestRecipe'));
  const normalized = resolveRawTextHttpConfig(input.http);
  assert.equal(normalized.maxTokens, 1024); assert(Object.isFrozen(normalized));
  const reordered = Object.assign(Object.create(null), { http: normalized, backend: input.backend, model: input.model });
  assert.equal(createTextInstanceOperator(reordered, { fetch: inertFetch }).binding.sha256, baseline.sha256);
  const variants = [configuration({ requestRecipe: recipe('off') }), configuration({ responseProfile: 'vllm-0.31-final-v1' }),
    configuration({ endpoint: 'http://127.0.0.1:2/v1/chat/completions' }), configuration({ model: 'another-alias' }),
    configuration({ maxTokens: 512 }), configuration({ maxRequestBytes: 1024 }), configuration({ maxResponseBytes: 1024 }),
    configuration({ maxFinalBytes: 512 })];
  for (const candidate of variants) assert.notEqual(createTextInstanceOperator(candidate, { fetch: inertFetch }).binding.sha256, baseline.sha256);
});

test('configuration rejects substitution, missing declarations and unsupported values before fetch', () => {
  const mutate: Array<(candidate: TextInstanceOperatorConfig) => void> = [
    candidate => Object.assign(candidate.model, { repository: TEXT_INSTANCE_MODEL_BASELINE.replace('NVFP4', 'BF16') }),
    candidate => Object.assign(candidate.model, { revision: 'latest' }),
    candidate => Reflect.deleteProperty(candidate.model, 'adapter'),
    candidate => Object.assign(candidate.model, { adapter: { kind: 'declared' } }),
    candidate => Object.assign(candidate.model, { adapter: { kind: 'none', sha256: 'a'.repeat(64) } }),
    candidate => Object.assign(candidate.backend, { kind: 'other', version: '0.31.0' }),
    candidate => Object.assign(candidate.backend, { version: 'SECRET_FREE_FORM_VERSION' }),
    candidate => Reflect.deleteProperty(candidate.backend.precision, 'ssmState'),
    candidate => Object.assign(candidate.backend.precision, { weightStorage: 'nf4' }),
    candidate => Object.assign(candidate.backend.precision, { weightStorage: 'gguf' }),
    candidate => Object.assign(candidate.backend.precision, { compute: 'nvfp4' }),
    candidate => Object.assign(candidate.http, { requestRecipe: undefined }),
    candidate => Object.assign(candidate.http, { requestRecipe: { ...recipe(), temperature: NaN } }),
    candidate => Object.assign(candidate.http, { requestRecipe: { ...recipe(), topP: 0 } }),
    candidate => Object.assign(candidate.http, { endpoint: 'https://example.invalid/?secret=x' }),
    candidate => Object.assign(candidate.http, { responseProfile: 'auto' }),
    candidate => Object.assign(candidate.http, { maxTokens: 8193 }),
  ];
  for (const change of mutate) {
    const candidate = configuration(); change(candidate);
    assert.throws(() => createTextInstanceOperator(candidate, { fetch: inertFetch }), error =>
      error instanceof Error && /^(TEXT_INSTANCE_OPERATOR_CONFIG|RAW_TEXT_[A-Z_]+)$/u.test(error.message));
  }
  for (const maxTokens of [4097, 8192]) {
    const candidate = configuration(); Object.assign(candidate.http, { maxTokens });
    assert.doesNotThrow(() => createTextInstanceOperator(candidate, { fetch: inertFetch }));
  }
  const known = configuration();
  Object.assign(known.model, { revision: 'a'.repeat(40), adapter: { kind: 'declared', sha256: 'b'.repeat(64) } });
  Object.assign(known.backend, { version: '0.31.0' });
  assert.equal(createTextInstanceOperator(known, { fetch: inertFetch }).binding.model.adapter.kind, 'declared');
});

test('all configuration objects reject proxy traps and accessors without invoking them', () => {
  const paths = [[], ['model'], ['model', 'adapter'], ['backend'], ['backend', 'precision'], ['http'], ['http', 'requestRecipe']];
  let traps = 0;
  for (const path of paths) for (const attack of ['proxy', 'accessor', 'symbol', 'hidden', 'extra', 'prototype']) {
    let candidate: unknown = configuration({ requestRecipe: recipe() });
    let parent: Record<string, unknown> | undefined, key = '';
    let target = candidate as Record<string, unknown>;
    for (const step of path) { parent = target; key = step; target = target[step] as Record<string, unknown>; }
    let poisoned: unknown = target;
    if (attack === 'proxy') poisoned = new Proxy(target, {
      get() { traps++; throw new Error('TRAP'); }, ownKeys() { traps++; throw new Error('TRAP'); },
      getPrototypeOf() { traps++; throw new Error('TRAP'); }, getOwnPropertyDescriptor() { traps++; throw new Error('TRAP'); },
    });
    if (attack === 'accessor') Object.defineProperty(target, Object.keys(target)[0]!, { enumerable: true,
      get() { traps++; throw new Error('GETTER'); } });
    if (attack === 'symbol') Object.defineProperty(target, Symbol('unexpected'), { value: 1 });
    if (attack === 'hidden') Object.defineProperty(target, Object.keys(target)[0]!, { enumerable: false });
    if (attack === 'extra') target.unexpected = true;
    if (attack === 'prototype') Object.setPrototypeOf(target, { inherited: true });
    if (parent) parent[key] = poisoned; else candidate = poisoned;
    assert.throws(() => createTextInstanceOperator(candidate as TextInstanceOperatorConfig, { fetch: inertFetch }));
  }
  const dependencyGetter = Object.defineProperty({}, 'fetch', { enumerable: true, get() { traps++; return inertFetch; } });
  assert.throws(() => createTextInstanceOperator(configuration(), dependencyGetter));
  assert.throws(() => createTextInstanceOperator(configuration(), { fetch: new Proxy(inertFetch, { apply() { traps++; } }) }));
  assert.equal(traps, 0);
});

test('launch validation refuses before listener, storage, memory admission or request side effects', async t => {
  const fixture = setup(t), valid = await fixture.config();
  let checks = 0, traps = 0;
  const memory = { ...fixture.memory, check() { checks++; throw new Error('MUST_NOT_CHECK'); } };
  const operator = createTextInstanceOperator(configuration(), { fetch: inertFetch });
  const invalid = { ...valid, memory, raw: scriptedRaw().raw };
  await assert.rejects(operator.launch(invalid), TextInstanceOperatorError);
  await assert.rejects(operator.launch(new Proxy(valid, { ownKeys() { traps++; return []; } })), TextInstanceOperatorError);
  await assert.rejects(operator.launch({ ...valid, memory, choice: { ...valid.choice, hourly: 0 } }), rejectsWith('INVALID_CONFIG'));
  const getter = Object.defineProperty({ ...valid, memory }, 'tls', { enumerable: true, get() { traps++; return valid.tls; } });
  await assert.rejects(operator.launch(getter), TextInstanceOperatorError);
  assert.equal(checks, 0); assert.equal(traps, 0);
  assert(!existsSync(valid.vault.directory)); assert(!existsSync(valid.authority.directory));
  const probe = createServer();
  await new Promise<void>((resolve, reject) => { probe.once('error', reject); probe.listen(valid.tls.port, '127.0.0.1', resolve); });
  await new Promise<void>(resolve => probe.close(() => resolve()));
});

for (const thinking of [undefined, 'off', 'medium', 'high'] as const) {
  test(`native loopback operator launch preserves exact wire recipe: ${thinking ?? 'omitted'}`, async t => {
    const model = await modelServer(t), fixture = setup(t);
    provision(fixture.root);
    const caller = configuration({ endpoint: model.endpoint, maxTokens: 256,
      ...(thinking === undefined ? {} : { requestRecipe: recipe(thinking) }) });
    const operator = createTextInstanceOperator(caller, { apiKey: 'SYNTHETIC_HTTP_KEY', fetch: model.guardedFetch });
    const instance = fixture.keep(await operator.launch(await fixture.config()));
    assert.equal(model.bodies.length, 0);
    const before = JSON.stringify(operator.binding);
    if (caller.http.requestRecipe) Object.assign(caller.http.requestRecipe, { thinking: 'high', temperature: 2, topP: 1 });
    Object.assign(caller.http, { model: 'CHANGED_AFTER_BIND', maxTokens: 4096, endpoint: 'http://127.0.0.1:1/changed' });
    model.script.push(decision('REST'));
    const result = await instance.consider({ requestId: 'synthetic-wire', selection: instance.select(emptySlots()) });
    assert.equal(result.kind, 'DECIDED');
    await until(() => !instance.snapshot().live.actualPending);
    assert.equal(model.bodies.length, 1); assert.deepEqual(model.authorizations, ['Bearer SYNTHETIC_HTTP_KEY']);
    const body = JSON.parse(model.bodies[0]!) as Record<string, unknown>;
    const expected = { model: 'synthetic-alias', stream: false, max_tokens: 256, messages: body.messages,
      ...(thinking === undefined ? {} : { temperature: 0.65, top_p: 0.95,
        chat_template_kwargs: { enable_thinking: thinking !== 'off', medium_effort: thinking === 'medium' } }) };
    assert.equal(model.bodies[0], JSON.stringify(expected));
    assert.equal(JSON.stringify(operator.binding), before);
    await instance.close();
    const reopened = fixture.keep(await operator.launch(await fixture.config('open', instance.descriptor.scopeId)));
    assertDuplicateRefused(await reopened.consider({ requestId: 'synthetic-wire', selection: reopened.select(emptySlots()) }));
    assert.equal(model.bodies.length, 1);
  });
}

test('one operator holds the same port through concurrent launch, close, fetch and body-cancel settlement; UNKNOWN never refunds or replays', async t => {
  const fixture = setup(t); provision(fixture.root);
  let fetches = 0, cancelStarted = false, releaseFetch!: (response: Response) => void, releaseCancel!: () => void;
  const cancellation = new Promise<void>(resolve => { releaseCancel = resolve; });
  const delayedFetch = (() => { fetches++; return new Promise<Response>(resolve => { releaseFetch = resolve; }); }) as typeof fetch;
  const operator = createTextInstanceOperator(configuration({ requestRecipe: recipe() }), { fetch: delayedFetch });
  const config = await fixture.config(), opening = operator.launch(config);
  await assert.rejects(operator.launch(config), rejectsWith('RAW_HELD'));
  const first = fixture.keep(await opening);
  const pending = first.consider({ requestId: 'held', selection: first.select(emptySlots()) });
  await until(() => fetches === 1);
  const closing = first.close(); assert.strictEqual(first.close(), closing);
  assert.equal((await closing).physicalPendingAtClose, true);
  assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: 'held', code: 'CLOSED' });
  assert.equal(first.snapshot().live.callsConsumed, 1); assert.equal(first.snapshot().live.actualPending, true);
  const reopen = await fixture.config('open', first.descriptor.scopeId);
  await assert.rejects(operator.launch(reopen), rejectsWith('RAW_HELD'));
  releaseFetch(new Response(new ReadableStream<Uint8Array>({ cancel() { cancelStarted = true; return cancellation; } }),
    { headers: { 'content-type': 'application/json' } }));
  await until(() => cancelStarted);
  await assert.rejects(operator.launch(reopen), rejectsWith('RAW_HELD'));
  releaseCancel();
  await until(() => !first.snapshot().live.actualPending);
  const authority = LocalSqliteAuthority.open(authorityConfig(fixture.root));
  try {
    const capacity = AnchoredVault.inspectCapacity({ authority, vaultId: VAULT_ID, maxCalls: MAX_CALLS, keys: fixture.keys });
    assert.equal(capacity.safety?.reserved, 1); assert.equal(capacity.safety?.unknownCount, 1);
  } finally { authority.close(); }
  const second = fixture.keep(await operator.launch(reopen));
  assert.deepEqual(second.reconcileReceipt('held'), { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId: null } });
  assertDuplicateRefused(await second.consider({ requestId: 'held', selection: second.select(emptySlots()) }));
  assert.equal(fetches, 1);
});

test('owned operator keeps a lost post receipt UNKNOWN and refuses the same ID after reopen', async t => {
  const fixture = setup(t); provision(fixture.root);
  const config = configuration({ endpoint:'https://synthetic.invalid/v1/chat/completions' });
  const sent:string[] = [], prepared:string[] = [], id = randomUUID();
  const operator = createOwnedTextInstanceOperator(config, {
    generation:new AbortController().signal, prepare:async route => {
      prepared.push(route.requestId);
      return async call => { sent.push(call.requestId); throw Error('synthetic lost receipt'); };
    },
  });
  assert.deepEqual(operator.binding, createTextInstanceOperator(config, { fetch:inertFetch }).binding);
  assert.equal(operator.binding.backendEvidence, 'NOT_VERIFIED');
  const first = fixture.keep(await operator.launch(await fixture.config()));
  assert.deepEqual(await first.consider({ requestId:id, selection:first.select(emptySlots()) }), { kind:'UNKNOWN', cycleId:id, code:'RAW_FAILURE' });
  assert.equal(first.snapshot().live.callsConsumed, 1);
  await first.close();
  const next = fixture.keep(await operator.launch(await fixture.config('open', first.descriptor.scopeId)));
  assert.deepEqual(next.reconcileReceipt(id), { kind:'UNCHANGED', receipt:{ state:'unknown', reserved:true, deliveryId:null } });
  assertDuplicateRefused(await next.consider({ requestId:id, selection:next.select(emptySlots()) }));
  assert.deepEqual(prepared, [id]); assert.deepEqual(sent, [id]);
});

test('operator public delivery still requires explicit reconciliation after a native TLS ACK and never resends', async t => {
  const model = await modelServer(t), fixture = setup(t); provision(fixture.root);
  const operator = createTextInstanceOperator(configuration({ endpoint: model.endpoint, requestRecipe: recipe('off') }),
    { fetch: model.guardedFetch });
  const config = await fixture.config(), instance = fixture.keep(await operator.launch(config));
  type Json = Record<string, unknown>;
  type Session = { cookie: string; csrf: string; epoch: string };
  const requests = new Set<ClientRequest>();
  t.after(() => { for (const request of requests) request.destroy(); });
  const native = (method: string, path: string, headers: OutgoingHttpHeaders) => {
    const request = httpsRequest({ hostname: '127.0.0.1', port: config.tls.port, servername: 'localhost', ca: CERT,
      rejectUnauthorized: true, agent: false, method, path, headers: { Host: `localhost:${config.tls.port}`, ...headers } });
    requests.add(request); request.once('close', () => requests.delete(request));
    request.setTimeout(5000, () => request.destroy(new Error('SYNTHETIC_TLS_DEADLINE')));
    return request;
  };
  const call = (method: string, path: string, session?: Session, body?: unknown) => new Promise<{ body: Json; cookie: string }>((resolve, reject) => {
    const data = body === undefined ? '' : JSON.stringify(body);
    const request = native(method, path, { ...(session ? { Cookie: session.cookie, 'X-CSRF-Token': session.csrf } : {}),
      ...(method === 'POST' ? { Origin: config.contact.publicOrigin, 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) } : {}) });
    request.once('error', reject);
    request.once('response', response => {
      const chunks: Buffer[] = []; response.on('data', (chunk: Buffer) => chunks.push(chunk)); response.once('error', reject);
      response.once('end', () => {
        try { assert.equal(response.statusCode, 200);
          resolve({ body: JSON.parse(Buffer.concat(chunks).toString('utf8')) as Json, cookie: response.headers['set-cookie']?.[0]?.split(';')[0] ?? '' });
        } catch (error) { reject(error); }
      });
    });
    request.end(data);
  });
  const sessionOf = (response: Awaited<ReturnType<typeof call>>): Session =>
    ({ cookie: response.cookie, csrf: String(response.body.csrfToken), epoch: String(response.body.serverEpoch) });
  const anonymous = sessionOf(await call('GET', '/api/session'));
  const session = sessionOf(await call('POST', '/api/session', anonymous, { version: 1, pairingCode: instance.issuePairingCode().code }));
  const frames: Json[] = [];
  const events = native('GET', '/api/live/events?serverEpoch=' + session.epoch,
    { Cookie: session.cookie, 'X-CSRF-Token': session.csrf, Accept: 'text/event-stream' });
  const streamReady = new Promise<void>((resolve, reject) => {
    events.once('error', reject);
    events.once('response', response => {
      if (response.statusCode !== 200) { reject(new Error('SYNTHETIC_STREAM_REFUSED')); return; }
      let buffered = '';
      response.setEncoding('utf8');
      response.on('data', (chunk: string) => {
        buffered += chunk;
        for (let boundary = buffered.indexOf('\n\n'); boundary >= 0; boundary = buffered.indexOf('\n\n')) {
          const frame = buffered.slice(0, boundary); buffered = buffered.slice(boundary + 2);
          if (frame.startsWith('data: ')) frames.push(JSON.parse(frame.slice(6)) as Json);
        }
        if (frames.length > 0) resolve();
      });
      response.once('error', reject);
    });
  });
  events.end(); await streamReady;
  assert.equal(frames[0]?.kind, 'READY');
  model.script.push(decision('ENTER'), decision('PUBLIC_TEXT', 'SYNTHETIC_OPERATOR_PUBLIC_TEXT'));
  assert.equal((await instance.consider({ requestId: 'enter', selection: instance.select(emptySlots()) })).kind, 'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  const result = await instance.consider({ requestId: 'public', selection: instance.select(emptySlots()) });
  assert.equal(result.kind, 'DECIDED');
  if (result.kind === 'DECIDED') assert.equal(result.delivery?.kind, 'UNKNOWN');
  await until(() => !instance.snapshot().live.actualPending && frames.some(frame => frame.kind === 'PUBLIC_TEXT'));
  const frame = frames.find(frame => frame.kind === 'PUBLIC_TEXT')!;
  assert.equal(frame.text, 'SYNTHETIC_OPERATOR_PUBLIC_TEXT');
  const authority = LocalSqliteAuthority.open(authorityConfig(fixture.root));
  t.after(() => authority.close());
  const before = authority.inspect(VAULT_ID);
  await call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch, roomEpoch: frame.roomEpoch,
    streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
  assert.deepEqual(authority.inspect(VAULT_ID), before, 'the HTTP ACK alone does not advance the durable head');
  assert.deepEqual(instance.reconcileReceipt('public'), { kind: 'ACKNOWLEDGED',
    receipt: { state: 'acknowledged', reserved: true, deliveryId: frame.operationId } });
  assertDuplicateRefused(await instance.consider({ requestId: 'public', selection: instance.select(emptySlots()) }));
  assert.equal(instance.snapshot().live.callsConsumed, 2); assert.equal(model.bodies.length, 2);
  assert(!JSON.stringify(operator.binding).includes('SYNTHETIC_OPERATOR_PUBLIC_TEXT'));
  await instance.close();
  const reopened = fixture.keep(await operator.launch(await fixture.config('open', instance.descriptor.scopeId)));
  assert.equal(reopened.reconcileReceipt('public').kind, 'ACKNOWLEDGED');
  assertDuplicateRefused(await reopened.consider({ requestId: 'public', selection: reopened.select(emptySlots()) }));
  assert.equal(model.bodies.length, 2);
});
