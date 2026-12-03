import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import {
  createOwnedRawTextHttpPort, createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation,
} from '../src/raw-text-http.ts';
import type { OwnedRawTextPost, RawTextCallEffort, RawTextHttpConfig, RawTextPort, RawTextRequestRecipe } from '../src/raw-text-http.ts';
import { CoreError } from '../src/validation.ts';

// Synthetic fetch/owned-writer functions only. The expected wire literals do not
// import the serializer or reconstruct its output from its observed fields.
const BASE:RawTextHttpConfig = { endpoint:'https://synthetic.invalid/v1/chat/completions',
  model:'synthetic-effort', protocol:'openai-chat-completions' };
const LEGACY = '{"model":"synthetic-effort","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"synthetic prompt"}]}';
const LOWER = '{"model":"synthetic-effort","stream":false,"max_tokens":256,"messages":[{"role":"user","content":"synthetic prompt"}]}';
const ONE = '{"model":"synthetic-effort","stream":false,"max_tokens":1,"messages":[{"role":"user","content":"synthetic prompt"}]}';
const ORIGINAL_RECIPE = {
  off:'{"model":"synthetic-effort","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"synthetic prompt"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":false,"medium_effort":false}}',
  medium:'{"model":"synthetic-effort","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"synthetic prompt"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":true}}',
  high:'{"model":"synthetic-effort","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"synthetic prompt"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":false}}',
} as const;
const LOWER_RECIPE = {
  off:'{"model":"synthetic-effort","stream":false,"max_tokens":256,"messages":[{"role":"user","content":"synthetic prompt"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":false,"medium_effort":false}}',
  medium:'{"model":"synthetic-effort","stream":false,"max_tokens":256,"messages":[{"role":"user","content":"synthetic prompt"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":true}}',
  high:'{"model":"synthetic-effort","stream":false,"max_tokens":256,"messages":[{"role":"user","content":"synthetic prompt"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":false}}',
} as const;
type Input = Parameters<RawTextPort['generate']>[0];
type Thinking = RawTextRequestRecipe['thinking'];
const recipe = (thinking:Thinking):RawTextRequestRecipe => ({ kind:'nemotron-3.5-vllm-text-v1', thinking, temperature:0.6, topP:0.95 });
const input = (requestId='synthetic-effort', signal=new AbortController().signal):Input => ({
  requestId, messages:[{ role:'user', content:'synthetic prompt' }], signal, validateBeforeSend:() => true,
});
const response = () => new Response('{"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"synthetic final"}}]}',
  { headers:{ 'content-type':'application/json' } });
const sha256 = (body:string) => createHash('sha256').update(body, 'utf8').digest('hex');
function capture(config:RawTextHttpConfig=BASE) {
  const bodies:string[] = [];
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async (url, init) => {
    assert.equal(url, BASE.endpoint); assert.equal(init?.method, 'POST'); assert.equal(typeof init?.body, 'string');
    bodies.push(init!.body as string); return response();
  } });
  return { ...handle, bodies };
}
function observed(port:RawTextPort, raw:Promise<string>) {
  const result = readRawTextRequestObservation(port, raw); assert(result); return result;
}
function code(expected:string) {
  return (error:unknown) => {
    assert(error instanceof CoreError); assert.equal(error.code, expected); assert.equal(error.message, expected); return true;
  };
}
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve=yes; });
  return { promise, resolve };
}

test('call effort preserves literal legacy/equal bytes and restores the configured request after attenuation', async () => {
  for (const thinking of [undefined, 'off', 'medium', 'high'] as const) {
    const config = thinking === undefined ? BASE : { ...BASE, requestRecipe:recipe(thinking) };
    const wire = capture(config), expected = thinking === undefined ? LEGACY : ORIGINAL_RECIPE[thinking];
    const equal:RawTextCallEffort = thinking === undefined ? { maxTokens:1024 } : { maxTokens:1024, thinking };
    const calls:Input[] = [input('absent'), { ...input('equal'), effort:equal },
      { ...input('lower'), effort:{ maxTokens:256 } }, input('restored')];
    for (const call of calls) assert.equal(await wire.port.generate(call), 'synthetic final');
    assert.deepEqual(wire.bodies, [expected, expected, thinking === undefined ? LOWER : LOWER_RECIPE[thinking], expected]);
    assert.deepEqual(Reflect.ownKeys(wire.port), ['generate']);
  }
});

test('call caps are positive safe integers bounded by the original resolved cap, with no coercion or fallback', async () => {
  const wire = capture({ ...BASE, maxTokens:37 }); let gates=0, coercions=0;
  const invalid:unknown[] = [undefined, 0, -0, -1, 1.5, 38, 1024, 4096, NaN, Infinity,
    Number.MAX_SAFE_INTEGER + 1, '1', 1n, true, null, new Number(1),
    { valueOf() { coercions++; return 1; }, toString() { coercions++; return '1'; } }];
  for (const maxTokens of invalid) {
    const raw = wire.port.generate({ ...input(), effort:{ maxTokens } as RawTextCallEffort,
      validateBeforeSend:() => { gates++; return true; } });
    await assert.rejects(raw, code('RAW_TEXT_LIMIT'));
    const snapshot = observed(wire.port, raw);
    assert.equal(snapshot.actualBodyUtf8, null); assert.equal(snapshot.actualMaxTokens, null);
    assert.equal(snapshot.sendGate, 'NOT_REACHED'); assert.equal(snapshot.postInvocationCount, 0);
  }
  assert.equal(gates, 0); assert.equal(coercions, 0); assert.deepEqual(wire.bodies, []);
  for (const maxTokens of [1, 37]) {
    const raw = wire.port.generate({ ...input(), effort:{ maxTokens } }); await raw;
    assert.equal(observed(wire.port, raw).actualMaxTokens, maxTokens);
    assert.equal(JSON.parse(wire.bodies.at(-1)!).max_tokens, maxTokens);
  }
  const defaults = capture();
  await assert.rejects(defaults.port.generate({ ...input(), effort:{ maxTokens:1025 } }), code('RAW_TEXT_LIMIT'));
  assert.deepEqual(defaults.bodies, []);
});

test('call effort is a closed own-data record; malformed shapes never invoke getters, proxies or preparation', async () => {
  let traps=0, prepares=0, gates=0, posts=0;
  const trap = ():never => { traps++; throw Error('synthetic forbidden getter'); };
  const port = createOwnedRawTextHttpPort(BASE, { generation:new AbortController().signal, prepare:async () => {
    prepares++; return async () => { posts++; return response(); };
  } });
  const accessor = { maxTokens:1 };
  Object.defineProperty(accessor, 'maxTokens', { enumerable:true, get:trap });
  const thinkingAccessor = { maxTokens:1 };
  Object.defineProperty(thinkingAccessor, 'thinking', { enumerable:true, get:trap });
  const hidden = { maxTokens:1 };
  Object.defineProperty(hidden, 'thinking', { value:'off' });
  const proxy = new Proxy({ maxTokens:1 }, { get:trap, getPrototypeOf:trap, ownKeys:trap, getOwnPropertyDescriptor:trap });
  const revoked = Proxy.revocable({ maxTokens:1 }, {}); revoked.revoke();
  const invalid:unknown[] = [undefined, null, false, 'low', [], {}, Object.create({ maxTokens:1 }),
    accessor, thinkingAccessor, hidden, proxy, revoked.proxy, { maxTokens:1, [Symbol('extra')]:true }];
  for (const key of ['model','endpoint','service','grant','maxCalls','retry','temperature','topP','kind','toJSON'])
    invalid.push({ maxTokens:1, [key]:trap });
  for (const effort of invalid) await assert.rejects(port.generate({ ...input(), effort:effort as RawTextCallEffort,
    validateBeforeSend:() => { gates++; return true; } }), code('RAW_TEXT_SHAPE'));
  const outer = { ...input() };
  Object.defineProperty(outer, 'effort', { enumerable:true, get:trap });
  await assert.rejects(port.generate(outer), code('RAW_TEXT_SHAPE'));
  assert.deepEqual({ traps, prepares, gates, posts }, { traps:0, prepares:0, gates:0, posts:0 });
  const nullPrototype = Object.assign(Object.create(null) as { maxTokens:number }, { maxTokens:1 });
  assert.equal(await port.generate({ ...input(), effort:nullPrototype }), 'synthetic final');
  assert.deepEqual({ prepares, posts }, { prepares:1, posts:1 });
});

test('thinking requires the original recipe and attenuates only within its original mode ceiling', async () => {
  const admitted:Readonly<Record<Thinking, readonly Thinking[]>> = { off:['off'], medium:['off','medium'], high:['off','medium','high'] };
  for (const ceiling of ['off','medium','high'] as const) {
    const wire = capture({ ...BASE, requestRecipe:recipe(ceiling) });
    for (const thinking of ['off','medium','high'] as const) {
      const before = wire.bodies.length;
      const raw = wire.port.generate({ ...input(), effort:{ maxTokens:256, thinking } });
      if (admitted[ceiling].includes(thinking)) {
        await raw; assert.equal(wire.bodies.at(-1), LOWER_RECIPE[thinking]);
        assert.equal(observed(wire.port, raw).actualMaxTokens, 256);
      } else {
        await assert.rejects(raw, code('RAW_TEXT_REQUEST_RECIPE'));
        assert.equal(wire.bodies.length, before); assert.equal(observed(wire.port, raw).actualBodyUtf8, null);
      }
    }
  }
  const legacy = capture();
  for (const thinking of ['off','medium','high'] as const)
    await assert.rejects(legacy.port.generate({ ...input(), effort:{ maxTokens:1, thinking } }), code('RAW_TEXT_REQUEST_RECIPE'));
  assert.deepEqual(legacy.bodies, []);
  const enabled = capture({ ...BASE, requestRecipe:recipe('high') });
  for (const thinking of [undefined, null, 'low', false, 1])
    await assert.rejects(enabled.port.generate({ ...input(), effort:{ maxTokens:1, thinking } as RawTextCallEffort }), code('RAW_TEXT_REQUEST_RECIPE'));
  assert.deepEqual(enabled.bodies, []);
});

test('effort and the configured ceiling are copied before owned preparation and gate-side mutation', { timeout:3000 }, async () => {
  const preparation = deferred<OwnedRawTextPost | null>(), events:string[] = [];
  const callerEffort:{ maxTokens:number; thinking:Thinking } = { maxTokens:256, thinking:'off' };
  const callerRecipe = { ...recipe('high') }, config = { ...BASE, maxTokens:1024, requestRecipe:callerRecipe };
  let reads=0, body='';
  const port = createOwnedRawTextHttpPort(config, { generation:new AbortController().signal, prepare:() => {
    events.push('prepare'); return preparation.promise;
  } });
  const call = { ...input(), effort:callerEffort, validateBeforeSend:() => {
    events.push('gate'); call.effort = { maxTokens:1024, thinking:'high' };
    Object.defineProperty(callerEffort, 'maxTokens', { get() { reads++; throw Error('must not reread'); } });
    queueMicrotask(() => events.push('microtask')); return true;
  } };
  const raw = port.generate(call);
  assert.deepEqual(events, ['prepare']);
  callerEffort.maxTokens=4096; callerEffort.thinking='high';
  Object.defineProperty(callerEffort, 'thinking', { get() { reads++; throw Error('must not reread'); } });
  config.maxTokens=1; callerRecipe.thinking='off'; callerRecipe.temperature=2;
  preparation.resolve(async sent => {
    events.push('post'); body=sent.bodyUtf8; assert.equal(sent.endpoint, BASE.endpoint); return response();
  });
  await raw;
  assert.deepEqual(events, ['prepare','gate','post','microtask']); assert.equal(reads, 0);
  assert.equal(body, LOWER_RECIPE.off); assert.equal(readRawTextRequestObservation(port, raw), null);
});

test('actual UTF-8 request bounds include the extra one or two bytes of a thinking downshift', async () => {
  const off = '{"model":"synthetic-effort","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"字 🧪"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":false,"medium_effort":false}}';
  const originals = {
    high:'{"model":"synthetic-effort","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"字 🧪"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":false}}',
    medium:'{"model":"synthetic-effort","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"字 🧪"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":true}}',
  } as const;
  const offBytes = Buffer.byteLength(off, 'utf8'); assert(offBytes > off.length);
  for (const thinking of ['high','medium'] as const) {
    const originalBytes = Buffer.byteLength(originals[thinking], 'utf8');
    assert.equal(offBytes - originalBytes, thinking === 'high' ? 1 : 2);
    const small = capture({ ...BASE, requestRecipe:recipe(thinking), maxRequestBytes:originalBytes });
    const messages:Input['messages'] = [{ role:'user', content:'字 🧪' }];
    await small.port.generate({ ...input(), messages }); assert.deepEqual(small.bodies, [originals[thinking]]);
    let gates=0;
    const denied = small.port.generate({ ...input(), messages, effort:{ maxTokens:1024, thinking:'off' },
      validateBeforeSend:() => { gates++; return true; } });
    await assert.rejects(denied, code('RAW_TEXT_REQUEST_TOO_LARGE'));
    const failed = observed(small.port, denied);
    assert.equal(failed.actualBodyUtf8, null); assert.equal(failed.actualMaxTokens, null);
    assert.equal(failed.sendGate, 'NOT_REACHED'); assert.equal(failed.postInvocationCount, 0); assert.equal(gates, 0);
    assert.equal(small.bodies.length, 1);
    const exact = capture({ ...BASE, requestRecipe:recipe(thinking), maxRequestBytes:offBytes });
    const raw = exact.port.generate({ ...input(), messages, effort:{ maxTokens:1024, thinking:'off' } }); await raw;
    const snapshot = observed(exact.port, raw);
    assert.deepEqual(exact.bodies, [off]); assert.equal(snapshot.actualBodyUtf8, off);
    assert.equal(snapshot.actualBodyUtf8Bytes, offBytes); assert.equal(snapshot.actualBodyUtf8Sha256, sha256(off));
  }
});

test('an effort request still obeys the current final gate and post-gate abort without fallback', async () => {
  for (const outcome of ['deny','throw','promise','abort'] as const) {
    const controller = new AbortController(), wire = capture({ ...BASE, requestRecipe:recipe('high') });
    let gates=0;
    const raw = wire.port.generate({ ...input(outcome, controller.signal), effort:{ maxTokens:256, thinking:'off' },
      validateBeforeSend:() => {
        gates++; if (outcome === 'throw') throw Error('synthetic denial');
        if (outcome === 'promise') return Promise.resolve(true);
        if (outcome === 'abort') { controller.abort(); return true; }
        return false;
      } });
    await assert.rejects(raw, code(outcome === 'abort' ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_SEND_DENIED'));
    const snapshot = observed(wire.port, raw);
    assert.equal(snapshot.actualBodyUtf8, LOWER_RECIPE.off); assert.equal(snapshot.actualMaxTokens, 256);
    assert.equal(snapshot.sendGate, outcome === 'abort' ? 'PASSED' : 'REJECTED');
    assert.equal(snapshot.postInvocationCount, 0); assert.equal(snapshot.settlement, 'OBSERVED');
    assert.equal(gates, 1); assert.deepEqual(wire.bodies, []);
  }
});

test('owned effort cannot retain stale permission or survive caller/generation retirement during preparation', { timeout:3000 }, async () => {
  for (const outcome of ['revoked','caller','generation'] as const) {
    const preparation = deferred<OwnedRawTextPost | null>(), caller = new AbortController(), generation = new AbortController();
    let allowed=true, gates=0, posts=0;
    const port = createOwnedRawTextHttpPort({ ...BASE, requestRecipe:recipe('high') }, {
      generation:generation.signal, prepare:() => preparation.promise,
    });
    const raw = port.generate({ ...input(outcome, caller.signal), effort:{ maxTokens:256, thinking:'off' },
      validateBeforeSend:() => { gates++; return allowed; } });
    if (outcome === 'revoked') allowed=false;
    if (outcome === 'caller') caller.abort();
    if (outcome === 'generation') generation.abort();
    preparation.resolve(async () => { posts++; return response(); });
    await assert.rejects(raw, code(outcome === 'caller' ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_SEND_DENIED'));
    assert.equal(posts, 0); assert.equal(gates, outcome === 'revoked' ? 1 : 0);
  }
});

test('observations bind each original Promise to its effective cap/body and BUSY never borrows them', async () => {
  const held = deferred<Response>(), bodies:string[] = []; let sends=0;
  const handle = createRawTextHttpPortWithDiagnostics(BASE, { fetch:(_url, init) => {
    bodies.push(init!.body as string); return ++sends === 1 ? held.promise : Promise.resolve(response());
  } });
  const effort = { maxTokens:256 };
  const first = handle.port.generate({ ...input('first'), effort, validateBeforeSend:() => { effort.maxTokens=1024; return true; } });
  const before = observed(handle.port, first);
  assert.equal(before.actualBodyUtf8, LOWER); assert.equal(before.actualMaxTokens, 256);
  assert.equal(before.postInvocationCount, 1); assert.equal(before.settlement, 'NOT_OBSERVED');
  const busy = handle.port.generate({ ...input('busy'), effort:{ maxTokens:1 } });
  await assert.rejects(busy, code('RAW_TEXT_BUSY'));
  const blocked = observed(handle.port, busy);
  assert.equal(blocked.requestId, null); assert.equal(blocked.actualBodyUtf8, null); assert.equal(blocked.actualMaxTokens, null);
  assert.equal(blocked.diagnostic, null); assert.equal(blocked.sendGate, 'NOT_REACHED'); assert.equal(blocked.postInvocationCount, 0);
  held.resolve(response()); await first;
  const second = handle.port.generate({ ...input('second'), effort:{ maxTokens:1 } }); await second;
  const third = handle.port.generate(input('unparameterized')); await third;
  assert.deepEqual(bodies, [LOWER, ONE, LEGACY]); assert.equal(sends, 3);
  for (const [raw, requestId, expectedBody, maxTokens] of [
    [first, 'first', LOWER, 256], [second, 'second', ONE, 1], [third, 'unparameterized', LEGACY, 1024],
  ] as const) {
    const snapshot = observed(handle.port, raw);
    assert.equal(snapshot.requestId, requestId); assert.equal(snapshot.actualBodyUtf8, expectedBody);
    assert.equal(snapshot.actualBodyUtf8Sha256, sha256(expectedBody));
    assert.equal(snapshot.actualBodyUtf8Bytes, Buffer.byteLength(expectedBody, 'utf8'));
    assert.equal(snapshot.actualMaxTokens, maxTokens); assert.equal(snapshot.sendGate, 'PASSED');
    assert.equal(snapshot.postInvocationCount, 1); assert.equal(snapshot.settlement, 'OBSERVED');
    assert.equal(snapshot.diagnostic?.usageUnverified, true); assert.equal(snapshot.diagnostic?.completionTokens, null);
  }
  assert.equal(before.settlement, 'NOT_OBSERVED'); assert.equal(before.actualMaxTokens, 256);
  const adopted = first.then(value => value);
  assert.equal(readRawTextRequestObservation(handle.port, adopted), null);
  assert.equal(readRawTextRequestObservation({ ...handle.port }, first), null); await adopted;
});
