import assert from 'node:assert/strict';
import { setImmediate as nextTurn } from 'node:timers/promises';
import { inspect } from 'node:util';
import test from 'node:test';
import {
  createRawTextHttpPort, createRawTextHttpPortWithDiagnostics, RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES,
} from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort, RawTextRequestRecipe } from '../src/raw-text-http.ts';
import { CoreError } from '../src/validation.ts';

// Independent contract tests authored against f782295; execution awaits the new
// public requestRecipe interface. The frozen source exposes factories, not a
// RawTextHttpBackend class. All transport dependencies below are synthetic.
const KEY = 'SYNTHETIC_SECRET_SENTINEL';
const INPUT = 'SYNTHETIC_INPUT_SENTINEL';
const PRIVATE = 'SYNTHETIC_REASONING_SENTINEL';
const FINAL = 'SYNTHETIC_FINAL_SENTINEL';
const BASE: RawTextHttpConfig = {
  endpoint: 'https://synthetic.invalid/v1/chat/completions',
  model: 'synthetic-model', protocol: 'openai-chat-completions',
};
const LEGACY_BYTES = '{"model":"synthetic-model","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"synthetic input"}]}';
type Input = Parameters<RawTextPort['generate']>[0];

function recipe(thinking: RawTextRequestRecipe['thinking'] = 'medium'): RawTextRequestRecipe {
  return { kind: 'nemotron-3.5-vllm-text-v1', thinking, temperature: 0.6, topP: 0.95 };
}
function input(overrides: Partial<Input> = {}): Input {
  return { requestId: 'synthetic-request', messages: [{ role: 'user', content: 'synthetic input' }],
    signal: new AbortController().signal, validateBeforeSend: () => true, ...overrides };
}
function envelope(message: object = { role: 'assistant', content: 'synthetic final' }, finish = 'stop'): object {
  return { choices: [{ index: 0, message, finish_reason: finish }] };
}
function response(body: object = envelope()): Response {
  return new Response(JSON.stringify(body), { headers: { 'content-type': 'application/json' } });
}
function capture(body: object = envelope()) {
  const bodies: string[] = [];
  const fetcher: typeof fetch = async (_url, init) => {
    assert.ok(init && typeof init.body === 'string');
    bodies.push(init.body);
    return response(body);
  };
  return { bodies, dependencies: { apiKey: KEY, fetch: fetcher } };
}
function noLeak(value: unknown): void {
  const rendered = inspect(value, { depth: null, showHidden: true });
  for (const sentinel of [KEY, INPUT, PRIVATE, FINAL]) assert.ok(!rendered.includes(sentinel));
}
function errorCode(...codes: string[]): (error: unknown) => boolean {
  return error => {
    assert.ok(error instanceof CoreError);
    assert.ok(codes.includes(error.code), `unexpected code: ${error.code}`);
    assert.equal(error.message, error.code);
    assert.equal(error.cause, undefined);
    noLeak(error);
    return true;
  };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
async function bounded<T>(pending: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([pending, new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error('synthetic wait exceeded 2000ms')), 2000);
    })]);
  } finally { if (timer !== undefined) clearTimeout(timer); }
}

test('recipe wire: historical bytes, three explicit modes, and valid numeric edges', { timeout: 5000 }, async () => {
  const legacy = capture();
  await createRawTextHttpPort(BASE, legacy.dependencies).generate(input());
  assert.deepEqual(legacy.bodies, [LEGACY_BYTES]);
  const cases = [
    { thinking: 'off', temperature: 0, topP: 1, kwargs: { enable_thinking: false, medium_effort: false } },
    { thinking: 'medium', temperature: 0.6, topP: 0.95, kwargs: { enable_thinking: true, medium_effort: true } },
    { thinking: 'high', temperature: 2, topP: Number.MIN_VALUE, kwargs: { enable_thinking: true, medium_effort: false } },
  ] as const;
  for (const row of cases) {
    const wire = capture();
    const selected: RawTextRequestRecipe = { kind: 'nemotron-3.5-vllm-text-v1',
      thinking: row.thinking, temperature: row.temperature, topP: row.topP };
    await createRawTextHttpPort({ ...BASE, requestRecipe: selected }, wire.dependencies).generate(input());
    assert.equal(wire.bodies.length, 1);
    // Compare the entire wire object; new key ordering is not part of the contract.
    // This also excludes extra_body, kind, thinking, and any other extra fields.
    assert.deepEqual(JSON.parse(wire.bodies[0]!), {
      model: 'synthetic-model', stream: false, max_tokens: 1024,
      messages: [{ role: 'user', content: 'synthetic input' }],
      temperature: row.temperature, top_p: row.topP, chat_template_kwargs: row.kwargs,
    }, row.thinking);
  }
});

test('recipe snapshot: a null-prototype caller can change after construction without changing either send', { timeout: 5000 }, async () => {
  const caller: { -readonly [K in keyof RawTextRequestRecipe]: RawTextRequestRecipe[K] } = { ...recipe() };
  Object.setPrototypeOf(caller, null);
  const wire = capture();
  const backend = createRawTextHttpPort({ ...BASE, requestRecipe: caller }, wire.dependencies);
  caller.thinking = 'off'; caller.temperature = 2; caller.topP = 1;
  await backend.generate(input());
  let reads = 0;
  Object.defineProperty(caller, 'temperature', { enumerable: true, get() { reads++; throw new Error(KEY); } });
  await backend.generate(input({ requestId: 'synthetic-second' }));
  assert.equal(reads, 0);
  assert.equal(wire.bodies.length, 2);
  assert.equal(wire.bodies[1], wire.bodies[0]);
  const sent = JSON.parse(wire.bodies[0]!);
  assert.equal(sent.temperature, 0.6);
  assert.equal(sent.top_p, 0.95);
  assert.deepEqual(sent.chat_template_kwargs, { enable_thinking: true, medium_effort: true });
});

test('recipe values: fixed errors, no coercion, no fetch, no sentinel leakage', () => {
  const wire = capture();
  let coercions = 0;
  const hostileNumber = { valueOf() { coercions++; throw new Error(KEY); }, toString() { coercions++; return INPUT; } };
  const cases: [string, unknown][] = [
    ...[NaN, Infinity, -Infinity, -0.01, 2.01, '0.6', null, undefined, hostileNumber]
      .map(value => ['temperature', { ...recipe(), temperature: value }] as [string, unknown]),
    ...[NaN, Infinity, -Infinity, 0, -0.01, 1.01, '0.95', undefined]
      .map(value => ['topP', { ...recipe(), topP: value }] as [string, unknown]),
    ['kind', { ...recipe(), kind: INPUT }], ['thinking', { ...recipe(), thinking: INPUT }],
    ['thinking boolean', { ...recipe(), thinking: false }],
  ];
  for (const [label, invalid] of cases) {
    assert.throws(() => createRawTextHttpPort({ ...BASE, requestRecipe: invalid as RawTextRequestRecipe }, wire.dependencies),
      errorCode('RAW_TEXT_REQUEST_RECIPE'), label);
  }
  assert.equal(coercions, 0);
  assert.equal(wire.bodies.length, 0);
});

test('recipe shape: own data only, complete and closed; getters and proxy traps never execute', () => {
  const wire = capture();
  let traps = 0;
  const trap = (): never => { traps++; throw new Error(`${KEY}:${INPUT}`); };
  const accessor = { ...recipe() };
  Object.defineProperty(accessor, 'thinking', { enumerable: true, get: trap });
  const hiddenExtra = { ...recipe() };
  Object.defineProperty(hiddenExtra, INPUT, { value: KEY });
  const proxy = new Proxy(recipe(), { get: trap, getPrototypeOf: trap, ownKeys: trap, getOwnPropertyDescriptor: trap });
  const revoked = Proxy.revocable(recipe(), {});
  revoked.revoke();
  const invalid: unknown[] = [null, false, INPUT, [], {}, Object.create(recipe()),
    { ...recipe(), [INPUT]: KEY }, { ...recipe(), [Symbol(INPUT)]: KEY }, hiddenExtra, accessor, proxy, revoked.proxy];
  for (const key of ['kind', 'thinking', 'temperature', 'topP'] as const) {
    const partial: Partial<RawTextRequestRecipe> = { ...recipe() };
    // Deliberately malformed runtime fixture, not an alternate validator.
    Reflect.deleteProperty(partial, key);
    invalid.push(partial);
  }
  for (const value of invalid) {
    assert.throws(() => createRawTextHttpPort({ ...BASE, requestRecipe: value as RawTextRequestRecipe }, wire.dependencies),
      errorCode('RAW_TEXT_SHAPE', 'RAW_TEXT_REQUEST_RECIPE'));
  }
  const outer = { ...BASE };
  Object.defineProperty(outer, 'requestRecipe', { enumerable: true, get: trap });
  assert.throws(() => createRawTextHttpPort(outer, wire.dependencies), errorCode('RAW_TEXT_SHAPE', 'RAW_TEXT_REQUEST_RECIPE'));
  assert.equal(traps, 0);
  assert.equal(wire.bodies.length, 0);
});

test('recipe request limit counts the actual UTF-8 body: exact fit sends, one byte less cannot send', { timeout: 5000 }, async () => {
  const messages: Input['messages'] = [{ role: 'user', content: `${INPUT}:中🧪\n"\\` }];
  for (const thinking of ['off', 'medium', 'high'] as const) {
    const selected: RawTextRequestRecipe = { ...recipe(thinking), temperature: 0.1234567890123456, topP: 0.9876543210987654 };
    const reference = capture();
    await createRawTextHttpPort({ ...BASE, requestRecipe: selected }, reference.dependencies).generate(input({ messages }));
    const body = reference.bodies[0]!;
    const bytes = Buffer.byteLength(body, 'utf8');
    assert.ok(bytes > body.length, 'fixture must distinguish UTF-8 bytes from JS character count');
    const rejected = capture();
    let gateCalls = 0;
    const tooSmall = createRawTextHttpPort({ ...BASE, requestRecipe: selected, maxRequestBytes: bytes - 1 }, rejected.dependencies);
    await assert.rejects(tooSmall.generate(input({ messages, validateBeforeSend: () => { gateCalls++; return true; } })),
      errorCode('RAW_TEXT_REQUEST_TOO_LARGE'));
    assert.equal(rejected.bodies.length, 0);
    assert.equal(gateCalls, 0);
    const exact = capture();
    await createRawTextHttpPort({ ...BASE, requestRecipe: selected, maxRequestBytes: bytes }, exact.dependencies)
      .generate(input({ messages }));
    assert.deepEqual(exact.bodies, [body]);
  }
});

test('recipe dispatch preserves revocation, gate-side abort, and the synchronous gate-to-fetch boundary', { timeout: 5000 }, async () => {
  const wire = capture();
  let allowed = true;
  const backend = createRawTextHttpPort({ ...BASE, requestRecipe: recipe() }, wire.dependencies);
  allowed = false;
  await assert.rejects(backend.generate(input({ validateBeforeSend: () => allowed })), errorCode('RAW_TEXT_SEND_DENIED'));
  const controller = new AbortController();
  await assert.rejects(backend.generate(input({ signal: controller.signal, validateBeforeSend: () => {
    controller.abort(KEY); return true;
  } })), errorCode('RAW_TEXT_ABORTED'));
  await assert.rejects(backend.generate(input({ validateBeforeSend: () => Promise.resolve(true) })), errorCode('RAW_TEXT_SEND_DENIED'));
  assert.equal(wire.bodies.length, 0);
  const events: string[] = [];
  const fetcher: typeof fetch = async () => { events.push('fetch'); return response(); };
  const immediate = createRawTextHttpPort({ ...BASE, requestRecipe: recipe() }, { fetch: fetcher });
  const pending = immediate.generate(input({ validateBeforeSend: () => {
    events.push('gate'); queueMicrotask(() => events.push('microtask')); return true;
  } }));
  events.push('returned');
  try { assert.deepEqual(events, ['gate', 'fetch', 'returned']); }
  finally { await bounded(pending); }
});

test('recipe cancellation holds busy until physical cancel settlement, then permits a fresh request', { timeout: 5000 }, async () => {
  const release = deferred<void>(), cancelling = deferred<void>();
  const held = new ReadableStream<Uint8Array>({
    cancel() { cancelling.resolve(); return release.promise; },
  });
  let sends = 0, settled = false;
  const fetcher: typeof fetch = async () => ++sends === 1
    ? new Response(held, { headers: { 'content-type': 'application/json' } }) : response();
  const handle = createRawTextHttpPortWithDiagnostics({ ...BASE, requestRecipe: recipe('high') }, { apiKey: KEY, fetch: fetcher });
  const controller = new AbortController();
  const outcome = handle.port.generate(input({ signal: controller.signal })).then(
    value => { settled = true; return { ok: true as const, value }; },
    error => { settled = true; return { ok: false as const, error: error as unknown }; },
  );
  try {
    await nextTurn();
    assert.equal(handle.snapshot()?.stage, 'READ');
    controller.abort(KEY);
    await bounded(cancelling.promise);
    assert.equal(settled, false);
    assert.equal(handle.snapshot()?.cancelState, 'PENDING');
    assert.equal(handle.snapshot()?.settled, false);
    await bounded(assert.rejects(handle.port.generate(input({ requestId: 'blocked-while-cancelling' })), errorCode('RAW_TEXT_BUSY')));
    assert.equal(sends, 1);
    noLeak(handle.snapshot());
  } finally {
    controller.abort(); release.resolve();
    await bounded(outcome);
  }
  const result = await outcome;
  assert.equal(result.ok, false);
  if (!result.ok) errorCode('RAW_TEXT_ABORTED')(result.error);
  assert.equal(handle.snapshot()?.cancelState, 'FULFILLED');
  assert.equal(handle.snapshot()?.settled, true);
  assert.equal(await handle.port.generate(input({ requestId: 'fresh-after-settlement' })), 'synthetic final');
  assert.equal(sends, 2);
});

test('recipe leaves diagnostics content-free and final-only response acceptance fail-closed', { timeout: 5000 }, async () => {
  for (const responseProfile of ['strict-openai-final-v1', 'vllm-0.31-final-v1'] as const) {
    const config: RawTextHttpConfig = { ...BASE, responseProfile, requestRecipe: recipe('high') };
    const finalMessage = { role: 'assistant', content: FINAL, reasoning: PRIVATE, reasoning_content: PRIVATE };
    const good = capture(envelope(finalMessage));
    const handle = createRawTextHttpPortWithDiagnostics(config, good.dependencies);
    assert.equal(await handle.port.generate(input({ messages: [{ role: 'user', content: INPUT }] })), FINAL);
    const diagnostic = handle.snapshot();
    assert.ok(diagnostic);
    assert.equal(diagnostic.outcome, 'ACCEPTED');
    assert.equal(diagnostic.reasoningKind, 'NONEMPTY_STRING');
    assert.equal(diagnostic.reasoningContentKind, 'NONEMPTY_STRING');
    assert.ok(Object.isFrozen(diagnostic));
    assert.ok(Buffer.byteLength(JSON.stringify(diagnostic), 'utf8') <= RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES);
    noLeak(diagnostic);
    const rejected = [
      { body: envelope(finalMessage, 'length'), code: 'RAW_TEXT_RESPONSE_INVALID', stage: 'FINISH_REASON' },
      { body: envelope({ ...finalMessage, tool_calls: [{ id: PRIVATE }] }), code: 'RAW_TEXT_RESPONSE_INVALID', stage: 'MESSAGE_POLICY' },
      { body: envelope({ ...finalMessage, content: null }), code: 'RAW_TEXT_STRING', stage: 'FINAL_TEXT' },
      { body: envelope({ ...finalMessage, reasoning: { text: PRIVATE } }), code: 'RAW_TEXT_RESPONSE_INVALID', stage: 'REASONING' },
      { body: { ...envelope(finalMessage), [PRIVATE]: KEY }, code: 'RAW_TEXT_SHAPE', stage: 'ENVELOPE' },
      { body: { ...envelope(finalMessage), prompt_text: PRIVATE },
        code: responseProfile === 'strict-openai-final-v1' ? 'RAW_TEXT_SHAPE' : 'RAW_TEXT_RESPONSE_INVALID', stage: 'ENVELOPE' },
    ];
    for (const row of rejected) {
      const wire = capture(row.body);
      const failed = createRawTextHttpPortWithDiagnostics(config, wire.dependencies);
      await assert.rejects(failed.port.generate(input({ messages: [{ role: 'user', content: INPUT }] })), errorCode(row.code));
      const snapshot = failed.snapshot();
      assert.ok(snapshot);
      assert.equal(snapshot.outcome, 'REJECTED');
      assert.equal(snapshot.failureStage, row.stage);
      assert.equal(snapshot.settled, true);
      assert.equal(wire.bodies.length, 1);
      noLeak(snapshot);
    }
  }
});
