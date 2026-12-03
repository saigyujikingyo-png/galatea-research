import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { RequestListener } from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'node:test';
import { createRawTextHttpPort, createRawTextHttpPortWithDiagnostics, RAW_TEXT_HTTP_LIMITS } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort, RawTextRequestRecipe, RawTextResponseProfile } from '../src/raw-text-http.ts';

const config:RawTextHttpConfig = { endpoint:'http://127.0.0.1:1/v1/chat/completions', model:'fixture/model', protocol:'openai-chat-completions' };
const vllmConfig:RawTextHttpConfig = { ...config, responseProfile:'vllm-0.31-final-v1' };
const requestRecipe:RawTextRequestRecipe = { kind:'nemotron-3.5-vllm-text-v1', thinking:'medium', temperature:0.6, topP:0.95 };
const recipeConfig:RawTextHttpConfig = { ...config, requestRecipe };
function input(extra:Partial<Parameters<RawTextPort['generate']>[0]> = {}):Parameters<RawTextPort['generate']>[0] {
  return { requestId:'fixture/request', messages:[{ role:'user', content:'Synthetic input.' }],
    signal:new AbortController().signal, validateBeforeSend:() => true, ...extra };
}
function envelope(content = 'Synthetic final.') {
  return { model:'unverified/provider-label', choices:[{ index:0, finish_reason:'stop', message:{ role:'assistant', content,
    reasoning_content:'Synthetic hidden field; never returned.' } }] };
}
function vllmEnvelope(content = 'Synthetic final.') {
  const original = envelope(content);
  return { ...original, prompt_logprobs:null, prompt_token_ids:null, prompt_text:null,
    kv_transfer_params:null, ec_transfer_params:null, metrics:null,
    choices:[{ ...original.choices[0]!, stop_reason:null, token_ids:null, routed_experts:null }] };
}
// Public a6a14633 S3 probe keys/value types, with synthetic text only; not a service response.
function observedVllmEnvelope() {
  return {
    id:'chatcmpl-synthetic', object:'chat.completion', created:1, model:'fixture/model',
    choices:[{ index:0, message:{ role:'assistant', content:'Synthetic final.', refusal:null, annotations:null,
      audio:null, function_call:null, reasoning:'fixture/HIDDEN-REASONING-MUST-NOT-ESCAPE' },
      logprobs:null, finish_reason:'stop', stop_reason:null, token_ids:null, routed_experts:null }],
    service_tier:null, system_fingerprint:'synthetic',
    usage:{ prompt_tokens:1, total_tokens:2, completion_tokens:1, prompt_tokens_details:null, completion_tokens_details:null },
    prompt_logprobs:null, prompt_token_ids:null, prompt_text:null, kv_transfer_params:null, ec_transfer_params:null, metrics:null,
  };
}
function reply(content = 'Synthetic final.'):Response { return new Response(JSON.stringify(envelope(content)), { headers:{ 'content-type':'application/json' } }); }
function deferred<T>() {
  let resolve!:(value:T) => void, reject!:(error:Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }
async function server(handler:RequestListener) {
  const owned = createServer(handler);
  await new Promise<void>((resolve, reject) => { owned.once('error', reject); owned.listen(0, '127.0.0.1', resolve); });
  return { endpoint:`http://127.0.0.1:${(owned.address() as AddressInfo).port}/v1/chat/completions`,
    async close() { owned.closeAllConnections(); await new Promise<void>((resolve, reject) => owned.close(error => error ? reject(error) : resolve())); } };
}

test('raw HTTP rejects unsafe endpoints, unknown protocols and raised byte/token limits', () => {
  for (const endpoint of ['http://example.com/a','http://localhost/a','file:///a','https://u:p@example.com/a',
    'https://example.com/a?x=1','https://example.com/a?','https://example.com/a#','https://example.com/a#b'])
    assert.throws(() => createRawTextHttpPort({ ...config, endpoint }), /RAW_TEXT_ENDPOINT/u);
  assert.throws(() => createRawTextHttpPort({ ...config, protocol:'auto' } as unknown as RawTextHttpConfig), /RAW_TEXT_PROTOCOL/u);
  for (const [key, hard] of [['maxRequestBytes',131072],['maxResponseBytes',131072],['maxFinalBytes',32768],['maxTokens',8192]] as const)
    for (const value of [0, -1, 1.1, NaN, hard + 1]) assert.throws(() => createRawTextHttpPort({ ...config, [key]:value }), /RAW_TEXT_LIMIT/u);
  assert.throws(() => createRawTextHttpPort(config, { apiKey:'fixture\r\nsecret' }), /RAW_TEXT_API_KEY/u);
  assert.doesNotThrow(() => createRawTextHttpPort({ ...config, endpoint:'https://example.invalid/v1/chat/completions' }));
  assert.doesNotThrow(() => createRawTextHttpPort({ ...config, endpoint:'http://[::1]:1/chat' }));
});

test('raw HTTP performs a real loopback POST, sends bounded fixed config and returns only final text', async () => {
  let requests = 0, payload:unknown, wire = '', contentType:unknown, authorization:unknown;
  const owned = await server((req, res) => {
    requests++; contentType = req.headers['content-type']; authorization = req.headers.authorization;
    const chunks:Buffer[] = []; req.on('data', (chunk:Buffer) => chunks.push(chunk));
    req.on('end', () => { wire = Buffer.concat(chunks).toString(); payload = JSON.parse(wire);
      res.writeHead(200, { 'content-type':'application/json; charset=UTF-8' }); res.end(JSON.stringify(envelope('合成 final 😀'))); });
  });
  try {
    const mutable = { ...config, endpoint:owned.endpoint, maxTokens:123 };
    const port = createRawTextHttpPort(mutable, { apiKey:'fixture-only-key' });
    mutable.model = 'fixture/mutated'; mutable.maxTokens = 4096;
    const raw = port.generate(input());
    assert.equal(raw.constructor, Promise); assert.equal(Object.getPrototypeOf(raw), Promise.prototype); assert(Object.isFrozen(raw));
    assert.equal(await raw, '合成 final 😀'); assert.equal(requests, 1);
    assert.equal(wire, '{"model":"fixture/model","stream":false,"max_tokens":123,"messages":[{"role":"user","content":"Synthetic input."}]}');
    assert.deepEqual(payload, { model:'fixture/model', stream:false, max_tokens:123, messages:[{ role:'user', content:'Synthetic input.' }] });
    assert.equal(contentType, 'application/json'); assert.equal(authorization, 'Bearer fixture-only-key');
  } finally { await owned.close(); }
});

test('raw HTTP emits exact off/medium/high recipe fields independently of the response profile', async () => {
  for (const [thinking, kwargs] of [
    ['off', { enable_thinking:false, medium_effort:false }],
    ['medium', { enable_thinking:true, medium_effort:true }],
    ['high', { enable_thinking:true, medium_effort:false }],
  ] as const) for (const selected of [config, { ...config, responseProfile:'strict-openai-final-v1' as const }, vllmConfig]) {
    const sent:string[] = [];
    const port = createRawTextHttpPort({ ...selected, maxTokens:17, requestRecipe:{ ...requestRecipe, thinking } }, {
      fetch:async (_url, init) => {
        sent.push(String(init?.body));
        return new Response(JSON.stringify(vllmEnvelope()), { headers:{ 'content-type':'application/json' } });
      },
    });
    const raw = port.generate(input());
    assert.equal(Object.getPrototypeOf(raw), Promise.prototype); assert(Object.isFrozen(raw));
    if (selected.responseProfile === 'vllm-0.31-final-v1') assert.equal(await raw, 'Synthetic final.');
    else await assert.rejects(raw, /RAW_TEXT_SHAPE/u);
    assert.deepEqual(sent, [JSON.stringify({ model:'fixture/model', stream:false, max_tokens:17,
      messages:[{ role:'user', content:'Synthetic input.' }], temperature:0.6, top_p:0.95, chat_template_kwargs:kwargs })]);
  }
});

test('raw HTTP copies plain and null-prototype recipes without freezing or retaining caller data', async () => {
  for (const prototype of [Object.prototype, null]) {
    const mutableRecipe:Record<string, unknown> = Object.assign(Object.create(prototype) as Record<string, unknown>, requestRecipe);
    const mutableConfig:{ -readonly [K in keyof RawTextHttpConfig]:RawTextHttpConfig[K] } = {
      ...config, requestRecipe:mutableRecipe as RawTextRequestRecipe,
    };
    const sent:unknown[] = []; let accessed = 0;
    const port = createRawTextHttpPort(mutableConfig, { fetch:async (_url, init) => {
      sent.push(JSON.parse(String(init?.body))); return reply();
    } });
    assert.equal(Object.isFrozen(mutableRecipe), false);
    mutableRecipe.kind = 'fixture/mutated'; mutableRecipe.temperature = 2; delete mutableRecipe.topP;
    Object.defineProperty(mutableRecipe, 'thinking', { get() { accessed++; throw new Error('fixture/private-getter'); } });
    mutableConfig.requestRecipe = { ...requestRecipe, thinking:'off' };
    for (let i = 0; i < 2; i++) assert.equal(await port.generate(input()), 'Synthetic final.');
    const expected = { model:'fixture/model', stream:false, max_tokens:1024,
      messages:[{ role:'user', content:'Synthetic input.' }], temperature:0.6, top_p:0.95,
      chat_template_kwargs:{ enable_thinking:true, medium_effort:true } };
    assert.deepEqual(sent, [expected, expected]); assert.equal(accessed, 0);
  }
});

test('raw HTTP rejects invalid recipe values at construction with a fixed error and zero fetch', () => {
  let calls = 0, coerced = 0;
  const hostile = { [Symbol.toPrimitive]() { coerced++; throw new Error('fixture/private-coercion'); } };
  const invalid = [
    ...['fixture/private-kind', '', null, 1, hostile].map(kind => ({ ...requestRecipe, kind })),
    ...['auto', 'HIGH', '', undefined, null, false, hostile].map(thinking => ({ ...requestRecipe, thinking })),
    ...[-Number.MIN_VALUE, 2 + Number.EPSILON * 2, NaN, Infinity, -Infinity, '1', null, undefined, true, 1n, new Number(1), hostile]
      .map(temperature => ({ ...requestRecipe, temperature })),
    ...[0, -0, -Number.MIN_VALUE, 1 + Number.EPSILON, NaN, Infinity, -Infinity, '1', null, undefined, true, 1n, new Number(1), hostile]
      .map(topP => ({ ...requestRecipe, topP })),
  ];
  for (const factory of [createRawTextHttpPort, createRawTextHttpPortWithDiagnostics]) for (const value of invalid)
    assert.throws(() => factory({ ...config, requestRecipe:value } as unknown as RawTextHttpConfig,
      { fetch:async () => { calls++; return reply(); } }), { message:'RAW_TEXT_REQUEST_RECIPE' });
  assert.equal(calls, 0); assert.equal(coerced, 0);
});

test('raw HTTP recipes require closed own data properties and reject unsafe objects without invoking them', () => {
  let calls = 0, touched = 0;
  const trap = ():never => { touched++; throw new Error('fixture/private-trap'); };
  const revoked = Proxy.revocable({ ...requestRecipe }, {}); revoked.revoke();
  const invalid:unknown[] = [undefined, null, false, 1, 'recipe', [], () => requestRecipe, new Date(),
    Object.create(requestRecipe), new Proxy({ ...requestRecipe }, { getPrototypeOf:trap, ownKeys:trap, get:trap }), revoked.proxy,
    { ...requestRecipe, extra_body:{} }, { ...requestRecipe, chat_template_kwargs:{} },
    { ...requestRecipe, top_p:0.95 }, { ...requestRecipe, reasoning_effort:'high' },
    { ...requestRecipe, [Symbol('fixture/unknown')]:true }, { ...requestRecipe, toJSON:trap },
    Object.defineProperty({ ...requestRecipe }, 'topP', { enumerable:false }),
    Object.defineProperty({ ...requestRecipe }, 'topP', { set:trap }),
  ];
  for (const field of ['kind','thinking','temperature','topP']) {
    const missing:Record<string, unknown> = { ...requestRecipe }; delete missing[field]; invalid.push(missing);
    invalid.push(Object.defineProperty({ ...requestRecipe }, field, { get:trap }));
  }
  for (const factory of [createRawTextHttpPort, createRawTextHttpPortWithDiagnostics]) {
    const dependencies = { fetch:async () => { calls++; return reply(); } };
    for (const value of invalid)
      assert.throws(() => factory({ ...config, requestRecipe:value } as RawTextHttpConfig, dependencies), { message:'RAW_TEXT_SHAPE' });
    assert.throws(() => factory(Object.defineProperty({ ...config }, 'requestRecipe', { enumerable:true, get:trap }), dependencies),
      { message:'RAW_TEXT_SHAPE' });
  }
  assert.equal(calls, 0); assert.equal(touched, 0);
});

test('raw HTTP recipe numeric boundaries keep maxTokens and the full request byte limit independent', async () => {
  for (const [temperature, topP, maxTokens] of [[0, Number.MIN_VALUE, 1], [2, 1, 4096]] as const) {
    let sent:Record<string, unknown> = {};
    const port = createRawTextHttpPort({ ...config, maxTokens, requestRecipe:{ ...requestRecipe, temperature, topP } }, {
      fetch:async (_url, init) => { sent = JSON.parse(String(init?.body)) as Record<string, unknown>; return reply(); },
    });
    assert.equal(await port.generate(input()), 'Synthetic final.');
    assert.equal(sent.temperature, temperature); assert.equal(sent.top_p, topP); assert.equal(sent.max_tokens, maxTokens);
  }
  for (const maxTokens of [0, 8193]) assert.throws(() => createRawTextHttpPort({ ...recipeConfig, maxTokens }), /RAW_TEXT_LIMIT/u);
  const expected = '{"model":"fixture/model","stream":false,"max_tokens":1024,"messages":[{"role":"user","content":"Synthetic input."}],'
    + '"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":true}}';
  const bytes = Buffer.byteLength(expected, 'utf8');
  for (const maxRequestBytes of [bytes - 1, bytes]) {
    let calls = 0, gates = 0;
    const port = createRawTextHttpPort({ ...recipeConfig, maxRequestBytes }, { fetch:async (_url, init) => {
      calls++; assert.equal(init?.body, expected); return reply();
    } });
    const raw = port.generate(input({ validateBeforeSend:() => { gates++; return true; } }));
    if (maxRequestBytes < bytes) await assert.rejects(raw, /RAW_TEXT_REQUEST_TOO_LARGE/u);
    else assert.equal(await raw, 'Synthetic final.');
    assert.equal(calls, maxRequestBytes < bytes ? 0 : 1); assert.equal(gates, calls);
  }
});

test('raw HTTP recipes preserve final-only rejection and diagnostic boundaries without retries', async () => {
  for (const thinking of ['off','medium','high'] as const) {
    const value = envelope(); let calls = 0;
    const handle = createRawTextHttpPortWithDiagnostics({ ...config, requestRecipe:{ ...requestRecipe, thinking } }, {
      fetch:async () => { calls++; return new Response(JSON.stringify(value), { headers:{ 'content-type':'application/json' } }); },
    });
    assert.equal(await handle.port.generate(input()), 'Synthetic final.');
    assert.equal(handle.snapshot()!.outcome, 'ACCEPTED');
    value.choices[0]!.message.content = '';
    await assert.rejects(handle.port.generate(input()), /RAW_TEXT_STRING/u);
    assert.equal(handle.snapshot()!.failureStage, 'FINAL_TEXT');
    value.choices[0]!.finish_reason = 'length';
    await assert.rejects(handle.port.generate(input()), /RAW_TEXT_RESPONSE_INVALID/u);
    const observed = handle.snapshot()!;
    assert.equal(observed.failureStage, 'FINISH_REASON'); assert.equal(observed.finishReason, 'LENGTH');
    assert.equal(observed.usageUnverified, true); assert.equal(observed.eofObserved, true); assert.equal(observed.settled, true);
    assert(!Object.hasOwn(observed, 'requestRecipe')); assert(!JSON.stringify(observed).includes('Synthetic'));
    assert.equal(calls, 3);
  }
});

test('raw HTTP response profiles are closed and snapshotted locally without entering the request body', async () => {
  for (const responseProfile of ['auto','vllm-0.31','',null,1,{},[]])
    assert.throws(() => createRawTextHttpPort({ ...config, responseProfile } as unknown as RawTextHttpConfig), /RAW_TEXT_RESPONSE_PROFILE/u);
  for (const initial of [undefined, 'strict-openai-final-v1', 'vllm-0.31-final-v1'] as const) {
    const mutable:{ -readonly [K in keyof RawTextHttpConfig]:RawTextHttpConfig[K] } = { ...config };
    if (initial !== undefined) mutable.responseProfile = initial;
    let fetched = 0, body:unknown;
    const port = createRawTextHttpPort(mutable, { fetch:async (_url, init) => {
      fetched++; body = JSON.parse(String(init?.body));
      return new Response(JSON.stringify(vllmEnvelope()), { headers:{ 'content-type':'application/json' } });
    } });
    mutable.responseProfile = initial === 'vllm-0.31-final-v1' ? 'strict-openai-final-v1' : 'vllm-0.31-final-v1';
    if (initial === 'vllm-0.31-final-v1') assert.equal(await port.generate(input()), 'Synthetic final.');
    else await assert.rejects(port.generate(input()), /RAW_TEXT_SHAPE/u);
    assert.equal(fetched, 1);
    assert.deepEqual(body, { model:'fixture/model', stream:false, max_tokens:1024, messages:[{ role:'user', content:'Synthetic input.' }] });
  }
});

test('raw HTTP vLLM candidate accepts absent/null vendor fields and discards hidden reasoning', async () => {
  const sentinel = 'fixture/HIDDEN-REASONING-MUST-NOT-ESCAPE';
  for (const value of [envelope(), vllmEnvelope()]) {
    const message = { ...value.choices[0]!.message, reasoning:sentinel, reasoning_content:sentinel };
    const body = { ...value, choices:[{ ...value.choices[0]!, message }] };
    const port = createRawTextHttpPort(vllmConfig, { fetch:async () => new Response(JSON.stringify(body), { headers:{ 'content-type':'application/json' } }) });
    assert.equal(await port.generate(input()), 'Synthetic final.');
    message.content = '';
    await assert.rejects(port.generate(input()), error => {
      assert.equal((error as Error).message, 'RAW_TEXT_STRING');
      assert(!(error as Error).stack?.includes(sentinel)); return true;
    });
  }
});

test('raw HTTP accepts the observed vLLM null-annotations shape and still rejects unknown outer keys', async () => {
  const body = observedVllmEnvelope();
  const port = createRawTextHttpPort(vllmConfig, { fetch:async () => new Response(JSON.stringify(body), {
    headers:{ 'content-type':'application/json' } }) });
  assert.equal(await port.generate(input()), 'Synthetic final.');
  const unknown = createRawTextHttpPort(vllmConfig, { fetch:async () => new Response(JSON.stringify({ ...body,
    galatea_unknown_probe_key:null }), { headers:{ 'content-type':'application/json' } }) });
  await assert.rejects(unknown.generate(input()), error => {
    assert.equal((error as Error).message, 'RAW_TEXT_SHAPE');
    assert(!(error as Error).stack?.includes(body.choices[0]!.message.reasoning)); return true;
  });
});

test('raw HTTP annotations stay absent/empty-only for strict profiles; explicit vLLM alone also admits null', async () => {
  for (const selected of [config, { ...config, responseProfile:'strict-openai-final-v1' as const }, vllmConfig]) {
    let annotations:unknown;
    const port = createRawTextHttpPort(selected, { fetch:async () => {
      const body = envelope();
      return new Response(JSON.stringify({ ...body, choices:[{ ...body.choices[0]!,
        message:{ ...body.choices[0]!.message, annotations } }] }), { headers:{ 'content-type':'application/json' } });
    } });
    for (const empty of [undefined, []]) {
      annotations = empty; assert.equal(await port.generate(input()), 'Synthetic final.');
    }
    annotations = null;
    if (selected.responseProfile === 'vllm-0.31-final-v1') assert.equal(await port.generate(input()), 'Synthetic final.');
    else await assert.rejects(port.generate(input()), /RAW_TEXT_RESPONSE_INVALID/u);
    for (const invalid of [false, 0, 'fixture/private-annotation', {}, [{}], [null]]) {
      annotations = invalid;
      await assert.rejects(port.generate(input()), error => {
        assert.equal((error as Error).message, 'RAW_TEXT_RESPONSE_INVALID');
        assert(!(error as Error).stack?.includes('fixture/private-annotation')); return true;
      });
    }
  }
});

test('raw HTTP strict default rejects all nine vendor fields and vLLM rejects every non-null value', async () => {
  const fields = {
    envelope:['prompt_logprobs','prompt_token_ids','prompt_text','kv_transfer_params','ec_transfer_params','metrics'],
    choice:['stop_reason','token_ids','routed_experts'],
  } as const;
  for (const layer of ['envelope','choice'] as const) for (const key of fields[layer]) {
    const value = envelope(), target:Record<string, unknown> = layer === 'envelope' ? value : value.choices[0]!;
    const fetcher = async () => new Response(JSON.stringify(value), { headers:{ 'content-type':'application/json' } });
    target[key] = null;
    for (const strictConfig of [config, { ...config, responseProfile:'strict-openai-final-v1' as RawTextResponseProfile }])
      await assert.rejects(createRawTextHttpPort(strictConfig, { fetch:fetcher }).generate(input()), /RAW_TEXT_SHAPE/u, `${layer}.${key}`);
    const candidate = createRawTextHttpPort(vllmConfig, { fetch:fetcher });
    assert.equal(await candidate.generate(input()), 'Synthetic final.', `${layer}.${key}`);
    for (const bad of [false,0,'fixture/private-vendor',[],{}]) {
      target[key] = bad;
      await assert.rejects(candidate.generate(input()), error => {
        assert.equal((error as Error).message, 'RAW_TEXT_RESPONSE_INVALID');
        assert(!(error as Error).stack?.includes('fixture/private-vendor')); return true;
      }, `${layer}.${key}`);
    }
  }
});

test('raw HTTP real sockets reject malformed UTF-8/JSON, redirects, truncation and oversized bodies without retries', async () => {
  let scenario = '', requests = 0, redirectTarget = 0;
  const owned = await server((req, res) => {
    requests++; req.resume();
    if (req.url === '/redirect-target') { redirectTarget++; res.end('{}'); return; }
    if (scenario === 'redirect') { res.writeHead(302, { location:'/redirect-target' }); res.end(); return; }
    if (scenario === 'type') { res.writeHead(200, { 'content-type':'text/plain' }); res.end('{}'); return; }
    if (scenario === 'declared') { res.writeHead(200, { 'content-type':'application/json', 'content-length':'65537' }); res.end(); return; }
    if (scenario === 'truncated') { res.writeHead(200, { 'content-type':'application/json', 'content-length':'1000', connection:'close' }); res.end('{'); return; }
    res.writeHead(200, { 'content-type':'application/json' });
    if (scenario === 'utf8') res.end(Buffer.from([0xff,0xfe]));
    else if (scenario === 'bom') res.end(Buffer.concat([Buffer.from([0xef,0xbb,0xbf]), Buffer.from(JSON.stringify(envelope()))]));
    else if (scenario === 'large') { res.write(' '.repeat(32768)); res.end(' '.repeat(32769)); }
    else res.end('{broken');
  });
  try {
    const port = createRawTextHttpPort({ ...config, endpoint:owned.endpoint });
    for (const name of ['json','utf8','bom','redirect','type','declared','truncated','large']) {
      scenario = name; const before = requests;
      await assert.rejects(port.generate(input()), /RAW_TEXT_/u, name);
      assert.equal(requests, before + 1, name);
    }
    assert.equal(redirectTarget, 0);
  } finally { await owned.close(); }
});

for (const selectedConfig of [config, recipeConfig]) test(`raw HTTP gate rejects every nonliteral true and consumes ordinary rejected promises/thenables with zero fetch (${selectedConfig.requestRecipe ? 'recipe' : 'legacy'})`, async () => {
  let fetched = 0, gateCalls = 0;
  const port = createRawTextHttpPort(selectedConfig, { fetch:async () => { fetched++; return reply(); } });
  const denied:Array<() => unknown> = [() => false, () => undefined, () => null, () => 1, () => 'true', () => ({}),
    () => Promise.resolve(true), () => Promise.reject(new Error('fixture/secret-denied')),
    () => ({ then(_yes:unknown, no:(error:Error) => void) { no(new Error('fixture/then')); return Promise.reject(new Error('fixture/returned')); } }),
    () => { throw new Error('fixture/secret-throw'); }];
  for (const deny of denied) await assert.rejects(port.generate(input({ validateBeforeSend:() => { gateCalls++; return deny(); } })), error => {
    assert.equal((error as Error).message, 'RAW_TEXT_SEND_DENIED'); return true;
  });
  await tick(); assert.equal(fetched, 0); assert.equal(gateCalls, denied.length);
  assert.equal(await port.generate(input()), 'Synthetic final.'); assert.equal(fetched, 1);
});

for (const selectedConfig of [config, recipeConfig]) test(`raw HTTP constructs and snapshots the payload before the last synchronous gate (${selectedConfig.requestRecipe ? 'recipe' : 'legacy'})`, async () => {
  const order:string[] = []; let body = '';
  const port = createRawTextHttpPort(selectedConfig, { fetch:async (_url, init) => { order.push('fetch'); body = String(init?.body); return reply(); } });
  const selected = [{ role:'user' as const, content:'Original synthetic data.' }];
  await port.generate(input({ messages:selected, validateBeforeSend:() => {
    order.push('gate'); selected[0]!.content = 'Changed inside gate'; queueMicrotask(() => order.push('microtask')); return true;
  } }));
  assert.deepEqual(order, ['gate','fetch','microtask']); assert(body.includes('Original synthetic data.')); assert(!body.includes('Changed inside gate'));
  const abort = new AbortController(); let gates = 0;
  await assert.rejects(port.generate(input({ signal:abort.signal, validateBeforeSend:() => { gates++; abort.abort(new Error('fixture/private')); return true; } })), /RAW_TEXT_ABORTED/u);
  await assert.rejects(port.generate(input({ signal:abort.signal, validateBeforeSend:() => { gates++; return true; } })), /RAW_TEXT_ABORTED/u);
  assert.equal(gates, 1); assert.equal(order.filter(x => x === 'fetch').length, 1);
});

test('raw HTTP enforces UTF-8 request/final and full JSON payload limits before dispatch', async () => {
  let fetched = 0, gates = 0;
  const port = createRawTextHttpPort({ ...config, maxRequestBytes:180 }, { fetch:async () => { fetched++; return reply(); } });
  await assert.rejects(port.generate(input({ messages:[{ role:'user', content:'汉'.repeat(50) }], validateBeforeSend:() => { gates++; return true; } })), /RAW_TEXT_REQUEST_TOO_LARGE/u);
  await assert.rejects(port.generate(input({ messages:[{ role:'user', content:'\ud800' }] })), /RAW_TEXT_STRING/u);
  await assert.rejects(port.generate(input({ messages:[{ role:'assistant', content:'x' }] } as never)), /RAW_TEXT_SHAPE/u);
  assert.equal(fetched, 0); assert.equal(gates, 0);
  const final = createRawTextHttpPort({ ...config, maxFinalBytes:6 }, { fetch:async () => reply('汉汉') });
  assert.equal(await final.generate(input()), '汉汉');
  const excessive = createRawTextHttpPort({ ...config, maxFinalBytes:5 }, { fetch:async () => reply('汉汉') });
  await assert.rejects(excessive.generate(input()), /RAW_TEXT_STRING/u);
  const hard = createRawTextHttpPort(config, { fetch:async () => reply('a'.repeat(RAW_TEXT_HTTP_LIMITS.finalBytes + 1)) });
  await assert.rejects(hard.generate(input()), /RAW_TEXT_STRING/u);
});

for (const selectedConfig of [config, vllmConfig]) test(`raw HTTP validates Content-Length exactly, encoding, closed chat shape and final-only semantics (${selectedConfig.responseProfile ?? 'default'})`, async () => {
  const valid = JSON.stringify(envelope('ok')), bytes = Buffer.byteLength(valid);
  for (const headers of [
    { 'content-length':String(bytes - 1) }, { 'content-length':String(bytes + 1) }, { 'content-length':'1.5' },
    { 'content-length':'-1' }, { 'content-length':'01' }, { 'content-length':'9007199254740992' },
    { 'content-encoding':'gzip' }, { 'content-type':'application/json; charset=latin1' },
  ]) {
    const port = createRawTextHttpPort(selectedConfig, { fetch:async () => new Response(valid, { headers:{ 'content-type':'application/json', ...headers } }) });
    await assert.rejects(port.generate(input()), /RAW_TEXT_/u);
  }
  const exact = createRawTextHttpPort({ ...selectedConfig, maxResponseBytes:bytes }, { fetch:async () => new Response(valid, {
    headers:{ 'content-type':'application/json', 'content-length':String(bytes) } }) });
  assert.equal(await exact.generate(input()), 'ok');
  const envelopes = [ { ...envelope(), extra:'forbidden' }, { choices:[] }, { choices:[...envelope().choices, ...envelope().choices] },
    { choices:[{ ...envelope().choices[0], extra:null }] }, { choices:[{ ...envelope().choices[0], index:1 }] },
    { choices:[{ ...envelope().choices[0], finish_reason:'length' }] },
    { choices:[{ ...envelope().choices[0], finish_reason:'tool_calls' }] },
    ...[{ tool_calls:[{}] }, { audio:{} }, { function_call:{} }, { refusal:'denied' }, { content:[{ type:'text', text:'x' }] },
      { content:'' }, { content:'\ud800' }, { reasoning_content:{} }, { reasoning:[] }, { role:'tool' }, { extra:null }].map(change => ({ choices:[{ ...envelope().choices[0],
        message:{ ...envelope().choices[0]!.message, ...change } }] })) ];
  for (const value of envelopes) {
    const port = createRawTextHttpPort(selectedConfig, { fetch:async () => new Response(JSON.stringify(value), { headers:{ 'content-type':'application/json' } }) });
    await assert.rejects(port.generate(input()), /RAW_TEXT_/u);
  }
});

for (const selectedConfig of [config, recipeConfig]) test(`raw HTTP abort while fetch ignores signal holds the slot through late rejection and observes it (${selectedConfig.requestRecipe ? 'recipe' : 'legacy'})`, async () => {
  const pending = deferred<Response>(); let fetched = 0, settled = false;
  const port = createRawTextHttpPort(selectedConfig, { fetch:() => { fetched++; return pending.promise; } });
  const abort = new AbortController(), raw = port.generate(input({ signal:abort.signal }));
  const outcome = assert.rejects(raw, error => { assert.equal((error as Error).message, 'RAW_TEXT_ABORTED'); return true; });
  void raw.then(() => { settled = true; }, () => { settled = true; });
  abort.abort(new Error('fixture/private-abort')); await tick();
  assert.equal(settled, false); await assert.rejects(port.generate(input({ requestId:'fixture/other' })), /RAW_TEXT_BUSY/u);
  assert.equal(fetched, 1); pending.reject(new Error('fixture/private-late-network')); await outcome; await tick();
  assert.equal(settled, true); assert.equal(fetched, 1);
});

for (const selectedConfig of [config, recipeConfig]) test(`raw HTTP abort before headers waits for late response cancellation to actually settle (${selectedConfig.requestRecipe ? 'recipe' : 'legacy'})`, async () => {
  const pending = deferred<Response>(), cleanup = deferred<void>(); let canceled = 0, settled = false, fetched = 0;
  const response = new Response(new ReadableStream<Uint8Array>({ cancel() { canceled++; return cleanup.promise; } }), { headers:{ 'content-type':'application/json' } });
  const port = createRawTextHttpPort(selectedConfig, { fetch:() => { fetched++; return pending.promise; } });
  const abort = new AbortController(), raw = port.generate(input({ signal:abort.signal }));
  const outcome = assert.rejects(raw, /RAW_TEXT_ABORTED/u); void raw.then(() => { settled = true; }, () => { settled = true; });
  try {
    abort.abort(); pending.resolve(response); await tick();
    assert.equal(canceled, 1); assert.equal(settled, false);
    await assert.rejects(port.generate(input()), /RAW_TEXT_BUSY/u); assert.equal(fetched, 1);
  } finally { cleanup.resolve(); }
  await outcome; assert.equal(settled, true);
});

for (const selectedConfig of [config, recipeConfig]) test(`raw HTTP body abort keeps the actual reader cancellation promise and raw slot pending (${selectedConfig.requestRecipe ? 'recipe' : 'legacy'})`, async () => {
  const cleanup = deferred<void>(), reading = deferred<void>(); let canceled = 0, settled = false;
  const port = createRawTextHttpPort(selectedConfig, { fetch:async () => new Response(new ReadableStream<Uint8Array>({
    pull() { reading.resolve(); }, cancel() { canceled++; return cleanup.promise; },
  }), { headers:{ 'content-type':'application/json' } }) });
  const abort = new AbortController(), raw = port.generate(input({ signal:abort.signal }));
  const outcome = assert.rejects(raw, /RAW_TEXT_ABORTED/u); void raw.then(() => { settled = true; }, () => { settled = true; });
  try {
    await reading.promise; await tick(); abort.abort(); await tick();
    assert.equal(canceled, 1); assert.equal(settled, false); await assert.rejects(port.generate(input()), /RAW_TEXT_BUSY/u);
  } finally { cleanup.resolve(); }
  await outcome; assert.equal(settled, true);
});

test('raw HTTP byte overflow and HTTP failure await hanging cleanup; rejection is sanitized and no retry occurs', async () => {
  for (const failure of ['oversize','status'] as const) {
    const cleanup = deferred<void>(); let canceled = 0, settled = false, fetched = 0;
    const port = createRawTextHttpPort({ ...config, maxResponseBytes:10 }, { fetch:async () => {
      fetched++; return new Response(new ReadableStream<Uint8Array>({
        start(controller) { controller.enqueue(new Uint8Array(11)); }, cancel() { canceled++; return cleanup.promise; },
      }), { status:failure === 'status' ? 429 : 200, headers:{ 'content-type':'application/json' } });
    } });
    const raw = port.generate(input()), outcome = assert.rejects(raw, failure === 'status' ? /RAW_TEXT_HTTP_STATUS/u : /RAW_TEXT_RESPONSE_TOO_LARGE/u);
    void raw.then(() => { settled = true; }, () => { settled = true; });
    try { await tick(); assert.equal(canceled, 1); assert.equal(settled, false);
      await assert.rejects(port.generate(input()), /RAW_TEXT_BUSY/u); assert.equal(fetched, 1);
    } finally { cleanup.reject(new Error('fixture/private-cleanup')); }
    await outcome; assert.equal(settled, true); assert.equal(fetched, 1);
  }
});

test('raw HTTP observes ordinary body read rejection and rejects reentrant dispatch without clearing the old slot', async () => {
  let controller!:ReadableStreamDefaultController<Uint8Array>, fetched = 0, reentrant:Promise<string> | undefined;
  const port = createRawTextHttpPort(config, { fetch:async () => { fetched++; return new Response(new ReadableStream<Uint8Array>({
    start(value) { controller = value; },
  }), { headers:{ 'content-type':'application/json' } }); } });
  const raw = port.generate(input({ validateBeforeSend:() => { reentrant = port.generate(input()); return true; } }));
  const outcome = assert.rejects(raw, error => { assert.equal((error as Error).message, 'RAW_TEXT_RESPONSE_INVALID'); return true; });
  await assert.rejects(reentrant!, /RAW_TEXT_BUSY/u); await tick(); await assert.rejects(port.generate(input()), /RAW_TEXT_BUSY/u);
  controller.error(new Error('fixture/private-read')); await outcome; assert.equal(fetched, 1);
});
