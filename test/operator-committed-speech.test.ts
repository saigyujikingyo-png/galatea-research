import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { Server } from 'node:net';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import type { CommittedPublicExpression, TextInstance, TextInstanceCommittedSpeechConfig } from '../src/text-instance-launcher.ts';
import { createOwnedTextInstanceOperator, createTextInstanceOperator, createTextInstanceOperatorWithDiagnostics,
  TEXT_INSTANCE_MODEL_BASELINE, TextInstanceOperatorError } from '../src/text-instance-operator.ts';
import type { TextInstanceOperator, TextInstanceOperatorConfig, TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
import { SpeechError, speechHash } from '../src/speech-contract.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, rejectsWith, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { login, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { FakeAuthority, FakeBackend, FakeGate, profile } from './fixtures/speech-synthetic.ts';

// Synthetic ports only. Test execution and typechecking are left to the user's manual validation.
const factoryKinds = ['default', 'diagnostic', 'owned'] as const;
type FactoryKind = typeof factoryKinds[number];
const endpoint = 'https://synthetic.invalid/v1/chat/completions';
const configuration = (): TextInstanceOperatorConfig => ({
  model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: 'unknown', adapter: { kind: 'unknown' } },
  backend: { kind: 'vllm', version: 'unknown', precision: {
    weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'unknown', ssmState: 'unknown',
  } },
  http: { endpoint, model: 'synthetic-operator-speech', protocol: 'openai-chat-completions', maxTokens: 256 },
});
function operatorFor(kind: FactoryKind, fetch: typeof globalThis.fetch, prepare: () => never): TextInstanceOperator {
  if (kind === 'owned') return createOwnedTextInstanceOperator(configuration(), {
    generation: new AbortController().signal, prepare: async () => prepare(),
  });
  return (kind === 'diagnostic' ? createTextInstanceOperatorWithDiagnostics : createTextInstanceOperator)(configuration(), { fetch });
}
function speechFixture() {
  const authority = new FakeAuthority(), backend = new FakeBackend(), gate = new FakeGate();
  const counters = { clock: 0, gate: 0, sink: 0, acquire: 0 };
  const acquire = authority.output.acquire;
  authority.output.acquire = input => { counters.acquire++; return acquire(input); };
  gate.check = () => { counters.gate++; gate.hook?.(); return gate.current; };
  const config: TextInstanceCommittedSpeechConfig = { mode: 'synthetic-test',
    ports: { backend, gate, authority, controllerBindingId: 'synthetic-operator-speech',
      now: () => { counters.clock++; return performance.now(); }, sink: { forward() { counters.sink++; } } },
    fixed: { effectNamespaceId: 'synthetic-operator-expression', hostId: 'synthetic-host', hostGeneration: 0,
      permissionId: 'synthetic-permission', permissionEpoch: 0, contextRevision: 0,
      profile, dispatchWithinMs: 20_000, maxUtteranceMs: 5000 } };
  return { config, authority, backend, gate, counters };
}
function fixture(t: TestContext) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), instances: TextInstance[] = [];
  t.diagnostic('RETAINED_SYNTHETIC_ROOT=' + root);
  t.after(async () => { try { for (const instance of instances) await instance.close(); } finally { memory.close(); } });
  return { root, memory,
    async config(mode: 'create' | 'open' = 'create', scopeId: string | null = null): Promise<TextInstanceOperatorLaunchConfig> {
      const { raw: _unused, ...config } = configFor({ root, keys, memory, port: await freePort(), mode, scopeId,
        raw: { generate() { throw new Error('UNUSED_FIXTURE_RAW'); } } });
      return config;
    },
    async launch(operator: TextInstanceOperator, config: TextInstanceOperatorLaunchConfig) {
      const instance = await operator.launch(config); instances.push(instance); return instance;
    },
  };
}
const speechError = (expected: string) => (error: unknown) => error instanceof SpeechError && error.code === expected;

for (const kind of factoryKinds) test(`${kind}: speech is absent by default and explicit launch submits nothing`, async t => {
  let rawEffects = 0;
  const forbidden = (): never => { rawEffects++; throw new Error('UNPLANNED_RAW'); };
  const f = fixture(t), operator = operatorFor(kind, forbidden, forbidden), binding = operator.binding;
  provision(f.root);
  const plain = await f.launch(operator, await f.config());
  assert.equal(Object.hasOwn(plain, 'committedSpeech'), false);
  const scopeId = plain.descriptor.scopeId;
  await plain.close();
  const speech = speechFixture();
  const config: TextInstanceOperatorLaunchConfig = Object.assign(Object.create(null), await f.config('open', scopeId),
    { committedSpeech: speech.config });
  const instance = await f.launch(operator, config);
  assert(instance.committedSpeech); assert(Object.isFrozen(instance)); assert(Object.isFrozen(instance.committedSpeech));
  assert.deepEqual(Object.keys(instance.committedSpeech).sort(),
    ['considerSevenWithBodyRate', 'considerSevenWithExpression', 'observeMemoryCandidate', 'submitCommittedSpeech']);
  assert.equal(instance.descriptor.scopeId, scopeId);
  assert.equal(instance.snapshot().live.state, 'AWAY');
  assert.equal(instance.snapshot().live.callsConsumed, 0);
  assert.equal(rawEffects, 0); assert.equal(speech.counters.acquire, 0);
  assert.equal(speech.authority.claimCalls, 0); assert.equal(speech.backend.workers.length, 0);
  assert.equal(speech.counters.sink, 0);
  assert.strictEqual(operator.binding, binding); assert.equal(binding.backendEvidence, 'NOT_VERIFIED');
  await instance.close();
  assert.equal(rawEffects, 0); assert.equal(speech.backend.workers.length, 0);
});

test('speech config refusals retain their original error layer and invoke no traps, ports or storage', async t => {
  const f = fixture(t), base = await f.config();
  let effects = 0, traps = 0;
  const forbidden = (): never => { effects++; throw new Error('UNPLANNED_EFFECT'); };
  const trap = (): never => { traps++; throw new Error('UNPLANNED_TRAP'); };
  const proxy = <T extends object>(value: T): T => new Proxy(value, {
    get: trap, getPrototypeOf: trap, getOwnPropertyDescriptor: trap, ownKeys: trap,
  });
  t.mock.method(globalThis, 'fetch', forbidden); t.mock.method(Server.prototype, 'listen', forbidden);
  t.mock.method(LocalSqliteAuthority, 'create', forbidden); t.mock.method(LocalSqliteAuthority, 'open', forbidden);
  t.mock.method(AnchoredVault, 'create', forbidden); t.mock.method(AnchoredVault, 'open', forbidden);
  const sample = speechFixture();
  const declared: TextInstanceCommittedSpeechConfig = { ...sample.config, ports: { ...sample.config.ports,
    backend: { capabilities: sample.backend.capabilities, start: forbidden },
    gate: { check: forbidden, subscribeInvalidation: forbidden },
    authority: { assurance: 'synthetic-only', claims: { claim: forbidden },
      output: { acquire: forbidden, isCurrent: forbidden, release: forbidden, block: forbidden } },
    sink: { forward: forbidden }, now: forbidden } };
  const valid = { ...base, memory: { ...f.memory, check: forbidden }, committedSpeech: declared };
  const roots: readonly [string, unknown][] = [
    ['root proxy', proxy(valid)],
    ['speech getter', Object.defineProperty({ ...valid }, 'committedSpeech', { enumerable: true, get: trap })],
    ['hidden speech', Object.defineProperty({ ...valid }, 'committedSpeech', { enumerable: false, value: declared })],
    ['unknown root key', { ...valid, automaticSpeech: true }],
    ['symbol root key', { ...valid, [Symbol('speech')]: declared }],
    ['raw injection', { ...valid, raw: { generate: forbidden } }],
  ];
  const nested: readonly [string, unknown][] = [
    ['own undefined', undefined], ['null', null], ['speech proxy', proxy(declared)],
    ['extra speech key', { ...declared, automatic: true }],
    ['ports getter', Object.defineProperty({ ...declared }, 'ports', { enumerable: true, get: trap })],
    ['business mode', { ...declared, mode: 'business' }],
    ['durable authority', { ...declared, ports: { ...declared.ports,
      authority: { ...declared.ports.authority, assurance: 'host-durable' } } }],
    ['non-synthetic backend', { ...declared, ports: { ...declared.ports,
      backend: { ...declared.ports.backend, capabilities: { ...sample.backend.capabilities, kind: 'native' } } } }],
    ['backend getter', { ...declared, ports: { ...declared.ports,
      backend: Object.defineProperty({ ...declared.ports.backend }, 'start', { enumerable: true, get: trap }) } }],
    ['backend callback proxy', { ...declared, ports: { ...declared.ports,
      backend: { ...declared.ports.backend, start: proxy(forbidden) } } }],
  ];
  for (const kind of factoryKinds) {
    const operator = operatorFor(kind, forbidden, forbidden);
    for (const [label, config] of roots)
      await assert.rejects(f.launch(operator, config as TextInstanceOperatorLaunchConfig), TextInstanceOperatorError, `${kind}: ${label}`);
    for (const [label, committedSpeech] of nested)
      await assert.rejects(f.launch(operator, { ...valid, committedSpeech } as TextInstanceOperatorLaunchConfig),
        rejectsWith('INVALID_CONFIG'), `${kind}: ${label}`);
    assert.equal(effects, 0, kind); assert.equal(traps, 0, kind);
    assert(!existsSync(base.authority.directory)); assert(!existsSync(base.vault.directory));
  }
});

test('diagnostic operator preserves native expression identity, explicit submit and history after pause/close', async t => {
  const ids = Object.freeze(['operator-speech-enter-' + randomUUID(), 'operator-speech-expression-' + randomUUID()]);
  const text = 'Synthetic operator expression for speech history.';
  const contents = [decision('ENTER'), JSON.stringify({ version: 1, option: 'SPEAK', text })];
  const bodies: string[] = [];
  const syntheticFetch = (async (url, init) => {
    assert.equal(String(url), endpoint); assert.equal(init?.method, 'POST'); assert.equal(typeof init?.body, 'string');
    const index = bodies.length; assert(index < ids.length, 'UNPLANNED_FETCH');
    const body = init!.body as string, envelope = JSON.parse(body);
    assert.equal(envelope.max_tokens, 256);
    assert.equal(JSON.parse(envelope.messages[1].content).cycleId, ids[index]);
    bodies.push(body);
    return new Response(JSON.stringify({ choices: [
      { index: 0, message: { role: 'assistant', content: contents[index]! }, finish_reason: 'stop' },
    ] }), { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch;
  t.mock.method(globalThis, 'fetch', () => { throw new Error('REAL_FETCH_FORBIDDEN'); });
  const operator = createTextInstanceOperatorWithDiagnostics(configuration(), { fetch: syntheticFetch });
  const f = fixture(t); provision(f.root);
  const seed = await f.launch(operator, await f.config());
  const nativeId = 'synthetic-operator-reference', exactText = 'Synthetic selected reference for an explicit expression.';
  const sourceRef = seed.admitSelected({ nativeId, exactText });
  const publication = approveTextInstanceMemory(seed, { nativeId, sourceRef, exactText }, { query: exactText, limit: 4 });
  assert(publication.kind === 'PUBLISHED_REFERENCE');
  const ref = publication.memoryRef, scopeId = seed.descriptor.scopeId;
  await seed.close();
  const speech = speechFixture(), base = await f.config('open', scopeId);
  const instance = await f.launch(operator, { ...base,
    choice: { ...base.choice, refs: [ref], disclosure: 'BOUND_ROUTE' }, committedSpeech: speech.config });
  assert(instance.committedSpeech);
  const facade = instance.committedSpeech;
  assert.equal(bodies.length, 0); assert.equal(speech.authority.claimCalls, 0); assert.equal(speech.backend.workers.length, 0);
  const request = (requestId: string) => ({ requestId, selection: instance.select({ ...emptySlots(), goal: ref }) });
  assert.deepEqual(await instance.consider(request(ids[0]!)), { kind: 'DECIDED', cycleId: ids[0], choice: 'ENTER', delivery: null });
  await until(() => !instance.snapshot().live.actualPending);
  const client = tlsClient(t, base.tls.port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session); await stream.next('READY');
  const result = await facade.considerSevenWithExpression(request(ids[1]!));
  await until(() => !instance.snapshot().live.actualPending);
  assert(result.nativeResult.kind === 'SELECTED'); assert(result.expression);
  assert.equal(result.nativeResult.option, 'SPEAK'); assert.equal(result.nativeResult.delivery?.kind, 'UNKNOWN');
  const expression = result.expression, frame = await stream.next('PUBLIC_TEXT');
  assert.deepEqual(instance.reconcileReceipt(ids[1]!), { kind: 'UNCHANGED',
    receipt: { state: 'taken', reserved: true, deliveryId: frame.operationId } });
  assert.equal(instance.snapshot().live.callsConsumed, 2); assert.equal(bodies.length, 2);
  assert.equal(speech.counters.acquire, 0); assert.equal(speech.authority.claimCalls, 0); assert.equal(speech.backend.workers.length, 0);
  for (const clone of [{}, JSON.parse(JSON.stringify(expression))])
    assert.throws(() => facade.submitCommittedSpeech(clone as CommittedPublicExpression), speechError('INVALID_OR_CONSUMED_EXPRESSION'));
  assert.equal(speech.counters.acquire, 0);

  // The launcher's captured original method and receiver survive caller method replacement.
  speech.backend.start = () => { throw new Error('REPLACED_BACKEND_MUST_NOT_RUN'); };
  const operation = facade.submitCommittedSpeech(expression);
  await until(() => speech.backend.workers.some(worker => worker.dispatches.length > 0));
  const worker = speech.backend.workers[0]!;
  assert.deepEqual(worker.dispatches, [text]); assert.equal(speech.authority.claimCalls, 1);
  instance.pause(); instance.resume();
  const terminal = await operation.result;
  assert.equal(terminal.outcome, 'stopped_reported');
  await until(() => speech.authority.releases === 1);
  await instance.close();
  assert.equal(worker.stops, 1); assert.equal(operation.snapshot().forwarding, 'stale');
  assert.equal(speech.authority.leases.size, 0); assert.equal(speech.counters.sink, 0);
  const counters = () => ({ ...speech.counters, raw: bodies.length, claims: speech.authority.claimCalls,
    releases: speech.authority.releases, workers: speech.backend.workers.length,
    dispatches: worker.dispatches.length, stops: worker.stops });
  const before = counters();
  const history = await facade.observeMemoryCandidate(operation);
  assert.equal(history.kind, 'speech-memory-candidate'); assert.equal(history.semantics, 'HISTORICAL_ONLY_NOT_PERMISSION');
  assert.equal(history.effectKey, terminal.effectKey); assert.equal(history.fingerprint, terminal.fingerprint);
  assert.equal(history.provenance.binding.scopeId, scopeId);
  assert.deepEqual(history.expression, { kind: 'host_prepared_expression', sha256: speechHash(text),
    utf8Bytes: Buffer.byteLength(text, 'utf8'), sourceRefs: [ref] });
  assert.deepEqual(history.technicalEvent, { kind: 'technical_event', report: 'engine_stopped_worker_clean' });
  assert.equal(history.playedPrefix, 'UNKNOWN'); assert.equal(history.historyExposure, 'UNKNOWN');
  assert.equal(history.userAudibility, 'NOT_EVALUATED'); assert(!JSON.stringify(history).includes(text));
  assert.deepEqual(await facade.observeMemoryCandidate(operation), history);
  assert.throws(() => facade.submitCommittedSpeech(expression), speechError('INVALID_OR_CONSUMED_EXPRESSION'));
  assert.deepEqual(counters(), before); assert.equal(bodies.length, 2);
  assert.equal(result.nativeResult.delivery?.kind, 'UNKNOWN'); assert.equal(operator.binding.backendEvidence, 'NOT_VERIFIED');
});
