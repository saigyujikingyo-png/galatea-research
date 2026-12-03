import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'node:test';
import { createHybridHttpBackend } from '../src/hybrid-http.ts';
import { HYBRID_PROTOCOL } from '../src/hybrid-profile.ts';
import type { HybridProfile } from '../src/hybrid-profile.ts';
import { createRawTextHttpPort, createRawTextHttpPortWithDiagnostics,
  RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextHttpDiagnostic, RawTextPort } from '../src/raw-text-http.ts';

// Independent public-boundary tests authored against the frozen contract and
// pre-implementation main. Every request, credential and provider value is synthetic.
const config:RawTextHttpConfig = { endpoint:'http://127.0.0.1:1/INDEPENDENT_PRIVATE_ENDPOINT',
  model:'INDEPENDENT_PRIVATE_MODEL', protocol:'openai-chat-completions' };
const vllm:RawTextHttpConfig = { ...config, responseProfile:'vllm-0.31-final-v1' };
const sentinel = 'INDEPENDENT_PRIVATE_SENTINEL';
type JsonObject = Record<string, unknown>;
type Handle = ReturnType<typeof createRawTextHttpPortWithDiagnostics>;
type Stage = RawTextHttpDiagnostic['stage'];
type ValueKind = RawTextHttpDiagnostic['contentKind'];
const fields = ['format','outcome','stage','failureStage','settled','abortObserved','fetchStarted','httpStatus',
  'bytesRead','bytesSaturated','eofObserved','cancelState','json','envelopeKind','choicesKind','choiceKind',
  'messageKind','contentKind','reasoningKind','reasoningContentKind','usageKind','choiceCount','finishReason',
  'vendorObserved','vendorPresent','vendorNonNull','usageUnverified','promptTokens','completionTokens','totalTokens'] as const;
const stages = ['INPUT','SEND_GATE','FETCH','HEADERS','READ','UTF8','JSON','ENVELOPE','CHOICES','CHOICE',
  'FINISH_REASON','MESSAGE','MESSAGE_POLICY','REASONING','FINAL_TEXT','CLEANUP'];
const kinds = ['NOT_OBSERVED','ABSENT','NULL','EMPTY_STRING','NONEMPTY_STRING','ARRAY','OBJECT','NUMBER','BOOLEAN'];
const finishes = ['NOT_OBSERVED','ABSENT','NULL','STOP','LENGTH','CONTENT_FILTER','TOOL_CALLS','FUNCTION_CALL','OTHER_STRING','OTHER_TYPE'];

function input(extra:Partial<Parameters<RawTextPort['generate']>[0]> = {}):Parameters<RawTextPort['generate']>[0] {
  return { requestId:'INDEPENDENT_PRIVATE_REQUEST', messages:[{ role:'user', content:'INDEPENDENT_PRIVATE_INPUT' }],
    signal:new AbortController().signal, validateBeforeSend:() => true, ...extra };
}
function fixture(content:unknown = 'Synthetic final.') {
  const message:JsonObject = { role:'assistant', content };
  const choice:JsonObject = { index:0, message, finish_reason:'stop' };
  const envelope:JsonObject = { choices:[choice] };
  return { envelope, choice, message };
}
function response(value:unknown = fixture().envelope, init:ResponseInit = {}):Response {
  return new Response(JSON.stringify(value), { ...init, headers:{ 'content-type':'application/json', ...init.headers } });
}
function rawResponse(text:string | Uint8Array):Response {
  return new Response(typeof text === 'string' ? text : Buffer.from(text), { headers:{ 'content-type':'application/json' } });
}
function deferred<T>() {
  let resolve!:(value:T) => void, reject!:(reason:unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }
function snapshot(handle:Handle):RawTextHttpDiagnostic {
  const value = handle.snapshot();
  assert.ok(value, 'an admitted request has one diagnostic');
  assert.deepEqual(Reflect.ownKeys(value).sort(), [...fields].sort());
  assert(Object.isFrozen(value));
  assert.equal(value.format, 'RAW_TEXT_HTTP_STRUCTURE_V1');
  assert.equal(value.usageUnverified, true);
  assert(['PENDING','ACCEPTED','REJECTED'].includes(value.outcome));
  assert(stages.includes(value.stage));
  assert(value.failureStage === null || stages.includes(value.failureStage));
  assert(['NOT_REQUESTED','PENDING','FULFILLED','REJECTED'].includes(value.cancelState));
  assert(['NOT_ATTEMPTED','PARSED','INVALID'].includes(value.json));
  for (const key of ['envelopeKind','choicesKind','choiceKind','messageKind','contentKind','reasoningKind','reasoningContentKind','usageKind'] as const)
    assert(kinds.includes(value[key]), key);
  assert(finishes.includes(value.finishReason));
  for (const key of ['settled','abortObserved','fetchStarted','bytesSaturated','eofObserved'] as const)
    assert.equal(typeof value[key], 'boolean', key);
  for (const item of Object.values(value)) {
    assert(item === null || ['string','number','boolean'].includes(typeof item), 'flat primitives only');
    if (typeof item === 'number') assert(Number.isSafeInteger(item) && item >= 0);
  }
  assert(value.httpStatus === null || value.httpStatus <= 599);
  assert(value.bytesRead <= 65537);
  assert(value.choiceCount === null || value.choiceCount <= 2);
  for (const key of ['vendorObserved','vendorPresent','vendorNonNull'] as const) assert(value[key] <= 511);
  assert.equal(value.vendorPresent & ~value.vendorObserved, 0);
  assert.equal(value.vendorNonNull & ~value.vendorPresent, 0);
  const serialized = JSON.stringify(value);
  assert(Buffer.byteLength(serialized, 'utf8') <= 2048);
  assert(!serialized.includes('INDEPENDENT_PRIVATE_'));
  return value;
}
async function settledResult(promise:Promise<string>) {
  try { return { accepted:true as const, text:await promise }; }
  catch (error) {
    assert(error instanceof Error);
    assert(!error.message.includes('INDEPENDENT_PRIVATE_'));
    assert(!error.stack?.includes('INDEPENDENT_PRIVATE_'));
    return { accepted:false as const, code:error.message };
  }
}
function result(port:RawTextPort, request = input()) { return settledResult(port.generate(request)); }
async function rejected(handle:Handle, code:string, stage:Stage, request = input()) {
  assert.deepEqual(await result(handle.port, request), { accepted:false, code });
  const value = snapshot(handle);
  assert.equal(value.outcome, 'REJECTED');
  assert.equal(value.failureStage, stage);
  assert.equal(value.settled, true);
  return value;
}
function profile():HybridProfile {
  const hash = 'a'.repeat(64);
  return { version:1, profileId:'synthetic/diagnostic-consumer',
    model:{ id:'synthetic/model', revision:'a'.repeat(40), sha256:hash, precision:'synthetic' },
    tokenizer:{ id:'synthetic/tokenizer', revision:hash, sha256:hash }, processor:{ id:'synthetic/processor', revision:hash, sha256:hash },
    chatTemplateSha256:hash, adapterSha256:null, routerAuxSha256:null,
    runtime:{ id:'synthetic/runtime', buildSha256:hash, kernelSha256:hash, cacheLayoutSha256:hash, topologySha256:hash },
    modelModalities:['text'], stateFamilies:['attention-kv','ssm','convolution','position-prefix'], protocol:HYBRID_PROTOCOL };
}

test('independent diagnostics: opt-in handle preserves the exact legacy raw shape and Hybrid consumer', async () => {
  assert.equal(RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES, 2048);
  const plain = createRawTextHttpPort(config, { fetch:async () => response() });
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response() });
  assert.deepEqual(Reflect.ownKeys(handle).sort(), ['port','snapshot']);
  assert(Object.isFrozen(handle));
  assert.equal(handle.snapshot(), null);
  for (const factory of [createRawTextHttpPort, createRawTextHttpPortWithDiagnostics])
    assert.throws(() => factory({ ...config, diagnostics:true } as RawTextHttpConfig), /RAW_TEXT_SHAPE/u);
  for (const raw of [plain, handle.port]) {
    assert.deepEqual(Reflect.ownKeys(raw), ['generate']);
    assert(Object.isFrozen(raw));
    assert.doesNotThrow(() => createHybridHttpBackend({ rawText:raw, profile:profile(), validateBeforeSend:() => true }));
    const promise = raw.generate(input());
    assert.equal(Object.getPrototypeOf(promise), Promise.prototype);
    assert(Object.isFrozen(promise));
    assert(!Object.hasOwn(promise, 'then'));
    assert(!Object.hasOwn(promise, 'constructor'));
    assert.equal(await promise, 'Synthetic final.');
  }
  const value = snapshot(handle);
  assert.equal(value.outcome, 'ACCEPTED');
  assert.equal(value.failureStage, null);
  assert.equal(value.settled, true);
});

test('independent diagnostics: identical request bytes and final synchronous once gate for both factories', async () => {
  const sent:Array<{ body:unknown; headers:unknown; method:unknown; redirect:unknown }> = [];
  for (const diagnostic of [false, true]) {
    const order:string[] = [];
    const mutable = { ...config, maxTokens:67 };
    const fetcher:typeof fetch = async (_url, init) => {
      order.push('fetch'); sent.push({ body:init?.body, headers:init?.headers, method:init?.method, redirect:init?.redirect });
      return response();
    };
    const handle = diagnostic ? createRawTextHttpPortWithDiagnostics(mutable, { fetch:fetcher, apiKey:'INDEPENDENT_PRIVATE_KEY' }) : null;
    const port = handle?.port ?? createRawTextHttpPort(mutable, { fetch:fetcher, apiKey:'INDEPENDENT_PRIVATE_KEY' });
    mutable.model = 'synthetic/mutated'; mutable.maxTokens = 4096;
    const selected = [{ role:'user' as const, content:'Original synthetic message.' }];
    assert.equal(await port.generate(input({ messages:selected, validateBeforeSend:() => {
      order.push('gate'); selected[0]!.content = 'Changed after serialization.';
      queueMicrotask(() => order.push('microtask')); return true;
    } })), 'Synthetic final.');
    assert.deepEqual(order, ['gate','fetch','microtask']);
    if (handle) snapshot(handle);
  }
  assert.deepEqual(sent[0], sent[1]);
  assert.equal(sent[0]!.body, JSON.stringify({ model:config.model, stream:false, max_tokens:67,
    messages:[{ role:'user', content:'Original synthetic message.' }] }));
});

test('independent diagnostics: denied, asynchronous and aborting gates never fetch or consume a second call', async () => {
  let fetched = 0;
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => { fetched++; return response(); } });
  for (const deny of [() => false, () => 1, () => ({}), () => Promise.resolve(true),
    () => Promise.reject(new Error(sentinel)), () => { throw new Error(sentinel); }]) {
    const value = await rejected(handle, 'RAW_TEXT_SEND_DENIED', 'SEND_GATE', input({ validateBeforeSend:deny }));
    assert.equal(value.fetchStarted, false); assert.equal(value.httpStatus, null);
    assert.equal(value.bytesRead, 0); assert.equal(value.json, 'NOT_ATTEMPTED');
  }
  const abort = new AbortController(); let gates = 0;
  const value = await rejected(handle, 'RAW_TEXT_ABORTED', 'SEND_GATE', input({ signal:abort.signal,
    validateBeforeSend:() => { gates++; abort.abort(new Error(sentinel)); return true; } }));
  assert.equal(value.abortObserved, true);
  await result(handle.port, input({ signal:abort.signal, validateBeforeSend:() => { gates++; return true; } }));
  await tick(); assert.equal(gates, 1); assert.equal(fetched, 0);
});

test('independent diagnostics: legacy permissive metadata and unusual reasoning strings remain accepted', async () => {
  for (const selected of [config, vllm]) for (const metadata of [null, false, 17, sentinel, [], { [sentinel]:sentinel }]) {
    const body = fixture(' \t\n');
    Object.assign(body.envelope, { id:metadata, object:metadata, created:metadata, model:metadata,
      usage:metadata, system_fingerprint:metadata, service_tier:metadata });
    body.choice.logprobs = metadata;
    Object.assign(body.message, { reasoning:'\u0000\ud800' + sentinel, reasoning_content:sentinel,
      refusal:null, function_call:null, audio:null, tool_calls:[], annotations:[] });
    const handle = createRawTextHttpPortWithDiagnostics(selected, { fetch:async () => response(body.envelope) });
    const legacy = createRawTextHttpPort(selected, { fetch:async () => response(body.envelope) });
    const actual = await result(handle.port);
    assert.deepEqual(actual, await result(legacy));
    assert.equal(actual.accepted, true);
    const value = snapshot(handle);
    assert.equal(value.contentKind, 'NONEMPTY_STRING');
    assert.equal(value.reasoningKind, 'NONEMPTY_STRING');
    assert.equal(value.reasoningContentKind, 'NONEMPTY_STRING');
  }
});

test('independent diagnostics: every vendor bit is observed before strict or vLLM acceptance', async () => {
  const envelopeNames = ['prompt_logprobs','prompt_token_ids','prompt_text','kv_transfer_params','ec_transfer_params','metrics'];
  const choiceNames = ['stop_reason','token_ids','routed_experts'];
  for (const [bit, name] of [...envelopeNames, ...choiceNames].entries()) for (const field of [null, false, 0, sentinel, [], {}]) {
    const body = fixture();
    (bit < 6 ? body.envelope : body.choice)[name] = field;
    for (const selected of [config, vllm]) {
      const handle = createRawTextHttpPortWithDiagnostics(selected, { fetch:async () => response(body.envelope) });
      const actual = await result(handle.port);
      const expected = await result(createRawTextHttpPort(selected, { fetch:async () => response(body.envelope) }));
      assert.deepEqual(actual, expected);
      assert.equal(actual.accepted, selected === vllm && field === null);
      const value = snapshot(handle);
      assert.equal(value.vendorObserved, 511);
      assert.equal(value.vendorPresent, 1 << bit);
      assert.equal(value.vendorNonNull, field === null ? 0 : 1 << bit);
    }
  }
  const body = fixture();
  for (const name of envelopeNames) body.envelope[name] = null;
  for (const name of choiceNames) body.choice[name] = null;
  body.message.annotations = null;
  const handle = createRawTextHttpPortWithDiagnostics(vllm, { fetch:async () => response(body.envelope) });
  assert.equal(await handle.port.generate(input()), 'Synthetic final.');
  assert.equal(snapshot(handle).vendorPresent, 511); assert.equal(snapshot(handle).vendorNonNull, 0);
  await rejected(createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(body.envelope) }), 'RAW_TEXT_SHAPE', 'ENVELOPE');
});

test('independent diagnostics: annotations and final-only policy retain exact old rejection classes', async () => {
  const cases:Array<{ patch:JsonObject; code:string; stage:Stage }> = [
    { patch:{ annotations:null }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'MESSAGE_POLICY' },
    { patch:{ annotations:[null] }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'MESSAGE_POLICY' },
    { patch:{ tool_calls:[{}] }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'MESSAGE_POLICY' },
    { patch:{ refusal:sentinel }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'MESSAGE_POLICY' },
    { patch:{ function_call:{} }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'MESSAGE_POLICY' },
    { patch:{ audio:{} }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'MESSAGE_POLICY' },
    { patch:{ role:'tool' }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'MESSAGE_POLICY' },
    { patch:{ reasoning:[] }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'REASONING' },
    { patch:{ reasoning_content:{} }, code:'RAW_TEXT_RESPONSE_INVALID', stage:'REASONING' },
    { patch:{ content:'' }, code:'RAW_TEXT_STRING', stage:'FINAL_TEXT' },
    { patch:{ content:'\ud800' }, code:'RAW_TEXT_STRING', stage:'FINAL_TEXT' },
    { patch:{ content:'\u0000' }, code:'RAW_TEXT_STRING', stage:'FINAL_TEXT' },
    { patch:{ content:null }, code:'RAW_TEXT_STRING', stage:'FINAL_TEXT' },
  ];
  for (const selected of [config, vllm]) for (const item of cases) {
    const body = fixture(); Object.assign(body.message, item.patch);
    const handle = createRawTextHttpPortWithDiagnostics(selected, { fetch:async () => response(body.envelope) });
    if (selected === vllm && item.patch.annotations === null) {
      assert.equal(await handle.port.generate(input()), 'Synthetic final.'); snapshot(handle);
    } else {
      const value = await rejected(handle, item.code, item.stage);
      assert.equal(value.eofObserved, true); assert.equal(value.json, 'PARSED');
      assert.deepEqual(await result(createRawTextHttpPort(selected, { fetch:async () => response(body.envelope) })), { accepted:false, code:item.code });
    }
  }
});

test('independent diagnostics: unknown names and body strings never escape finite rejected snapshots', async () => {
  for (const layer of ['envelope','choice','message'] as const) {
    const body = fixture(sentinel);
    body.envelope.model = sentinel; body.envelope.id = sentinel;
    body.message.reasoning = sentinel; body.message.reasoning_content = sentinel;
    body[layer]['INDEPENDENT_PRIVATE_UNKNOWN_KEY'] = { [sentinel]:sentinel };
    const handle = createRawTextHttpPortWithDiagnostics(config, { apiKey:'INDEPENDENT_PRIVATE_KEY', fetch:async () => response(body.envelope) });
    const value = await rejected(handle, 'RAW_TEXT_SHAPE', layer === 'envelope' ? 'ENVELOPE' : layer === 'choice' ? 'CHOICE' : 'MESSAGE');
    assert.equal(value.json, 'PARSED'); assert.equal(value.contentKind, 'NONEMPTY_STRING');
    assert.equal(value.reasoningKind, 'NONEMPTY_STRING'); assert.equal(value.finishReason, 'STOP');
  }
});

test('independent diagnostics: structure distinguishes unobserved, absent, empty, null and cardinality', async () => {
  const cases:Array<{ body:unknown; expected:Partial<RawTextHttpDiagnostic> }> = [
    { body:null, expected:{ envelopeKind:'NULL', choicesKind:'NOT_OBSERVED', vendorObserved:0 } },
    { body:17, expected:{ envelopeKind:'NUMBER', choicesKind:'NOT_OBSERVED', vendorObserved:0 } },
    { body:[], expected:{ envelopeKind:'ARRAY', choicesKind:'NOT_OBSERVED', vendorObserved:0 } },
    { body:{}, expected:{ envelopeKind:'OBJECT', choicesKind:'ABSENT', choiceKind:'NOT_OBSERVED', vendorObserved:63 } },
    { body:{ choices:null }, expected:{ choicesKind:'NULL', choiceCount:null, choiceKind:'NOT_OBSERVED', vendorObserved:63 } },
    { body:{ choices:[] }, expected:{ choicesKind:'ARRAY', choiceCount:0, choiceKind:'NOT_OBSERVED', vendorObserved:63 } },
    { body:{ choices:[{}, {}, {}] }, expected:{ choiceCount:2, choiceKind:'NOT_OBSERVED', finishReason:'NOT_OBSERVED', vendorObserved:63 } },
    { body:{ choices:[null] }, expected:{ choiceCount:1, choiceKind:'NULL', messageKind:'NOT_OBSERVED', vendorObserved:63 } },
    { body:{ choices:[{}] }, expected:{ choiceKind:'OBJECT', messageKind:'ABSENT', finishReason:'ABSENT', vendorObserved:511 } },
    { body:{ choices:[{ message:null }] }, expected:{ messageKind:'NULL', contentKind:'NOT_OBSERVED', vendorObserved:511 } },
    { body:{ choices:[{ message:{} }] }, expected:{ messageKind:'OBJECT', contentKind:'ABSENT', reasoningKind:'ABSENT', reasoningContentKind:'ABSENT' } },
  ];
  for (const item of cases) {
    const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(item.body) });
    assert.equal((await result(handle.port)).accepted, false);
    const value = snapshot(handle);
    assert.equal(value.json, 'PARSED');
    for (const [key, expected] of Object.entries(item.expected)) assert.equal(value[key as keyof RawTextHttpDiagnostic], expected, key);
  }
  const values:Array<[unknown, ValueKind]> = [[null,'NULL'],['','EMPTY_STRING'],[' ','NONEMPTY_STRING'],
    [sentinel,'NONEMPTY_STRING'],[[], 'ARRAY'],[{},'OBJECT'],[1,'NUMBER'],[false,'BOOLEAN']];
  for (const [field, expected] of values) {
    const body = fixture(field); body.message.reasoning = field; body.message.reasoning_content = field;
    const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(body.envelope) });
    await result(handle.port);
    const value = snapshot(handle);
    assert.equal(value.contentKind, expected); assert.equal(value.reasoningKind, expected); assert.equal(value.reasoningContentKind, expected);
  }
});

test('independent diagnostics: known finish reasons are literal finite categories and never acceptance evidence', async () => {
  const cases:Array<[unknown, RawTextHttpDiagnostic['finishReason']]> = [[undefined,'ABSENT'],[null,'NULL'],['stop','STOP'],
    ['length','LENGTH'],['content_filter','CONTENT_FILTER'],['tool_calls','TOOL_CALLS'],['function_call','FUNCTION_CALL'],
    ['STOP','OTHER_STRING'],[sentinel,'OTHER_STRING'],['','OTHER_STRING'],[false,'OTHER_TYPE'],[0,'OTHER_TYPE'],[{},'OTHER_TYPE'],[[],'OTHER_TYPE']];
  for (const [field, expected] of cases) {
    const body = fixture(); body.choice.finish_reason = field;
    const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(body.envelope) });
    const actual = await result(handle.port);
    assert.equal(actual.accepted, field === 'stop');
    const value = snapshot(handle); assert.equal(value.finishReason, expected);
    if (field !== 'stop') assert.equal(value.failureStage, field === undefined ? 'CHOICE' : 'FINISH_REASON');
  }
});

test('independent diagnostics: usage is unverified, noncoercing, independent of totals and never a new validator', async () => {
  const usageCases:Array<[string, ValueKind, number | null, number | null, number | null]> = [
    ['null','NULL',null,null,null], ['[]','ARRAY',null,null,null], ['false','BOOLEAN',null,null,null],
    ['"INDEPENDENT_PRIVATE_USAGE"','NONEMPTY_STRING',null,null,null], ['17','NUMBER',null,null,null],
    ['{}','OBJECT',null,null,null],
    ['{"prompt_tokens":0,"completion_tokens":9007199254740991,"total_tokens":1}','OBJECT',0,9007199254740991,1],
    ['{"prompt_tokens":-1,"completion_tokens":1.5,"total_tokens":"42"}','OBJECT',null,null,null],
    ['{"prompt_tokens":1e400,"completion_tokens":9007199254740992,"total_tokens":false}','OBJECT',null,null,null],
    ['{"prompt_tokens":null,"completion_tokens":{},"total_tokens":[]}','OBJECT',null,null,null],
    ['{"__proto__":{"prompt_tokens":42},"completion_tokens":7,"completion_tokens_details":{"reasoning_tokens":999}}','OBJECT',null,7,null],
  ];
  const suffix = JSON.stringify(fixture().envelope).slice(1);
  for (const [usage, kind, prompt, completion, total] of usageCases) {
    const wire = '{"usage":' + usage + ',' + suffix;
    const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => rawResponse(wire) });
    assert.deepEqual(await result(handle.port), { accepted:true, text:'Synthetic final.' });
    assert.deepEqual(await result(createRawTextHttpPort(config, { fetch:async () => rawResponse(wire) })), { accepted:true, text:'Synthetic final.' });
    const value = snapshot(handle);
    assert.equal(value.usageKind, kind); assert.equal(value.promptTokens, prompt);
    assert.equal(value.completionTokens, completion); assert.equal(value.totalTokens, total);
  }
});

test('independent diagnostics: one original reader and one parse across fragmented UTF-8 with no body convenience calls', async () => {
  const wire = Buffer.from(JSON.stringify(fixture('汉😀').envelope));
  const stream = new ReadableStream<Uint8Array>({ start(controller) {
    for (const byte of wire) controller.enqueue(Uint8Array.of(byte)); controller.close();
  } });
  const reply = new Response(stream, { headers:{ 'content-type':'application/json', 'content-length':String(wire.byteLength) } });
  let readers = 0, reads = 0, parses = 0;
  const originalReader = stream.getReader.bind(stream) as () => ReadableStreamDefaultReader<Uint8Array>;
  Object.defineProperty(stream, 'getReader', { value:() => {
    readers++; const reader = originalReader(), originalRead = reader.read.bind(reader);
    Object.defineProperty(reader, 'read', { value:() => { reads++; return originalRead(); } }); return reader;
  } });
  Object.defineProperty(stream, 'tee', { value:() => { assert.fail('diagnostics must not tee the original stream'); } });
  for (const key of ['clone','text','json','arrayBuffer','blob','formData'])
    Object.defineProperty(reply, key, { value:() => { assert.fail('diagnostics must not use ' + key); } });
  const handle = createRawTextHttpPortWithDiagnostics({ ...config, maxResponseBytes:wire.byteLength, maxFinalBytes:7 }, { fetch:async () => reply });
  const originalParse = JSON.parse;
  try {
    JSON.parse = (text:string, reviver?:Parameters<typeof JSON.parse>[1]) => { parses++; return originalParse(text, reviver); };
    assert.equal(await handle.port.generate(input()), '汉😀');
    const value = snapshot(handle);
    assert.equal(value.bytesRead, wire.byteLength); assert.equal(value.bytesSaturated, false);
    assert.equal(value.eofObserved, true); assert.equal(value.json, 'PARSED');
    assert.equal(value.cancelState, 'NOT_REQUESTED');
  } finally { JSON.parse = originalParse; }
  assert.equal(readers, 1); assert.equal(reads, wire.byteLength + 1); assert.equal(parses, 1);
});

test('independent diagnostics: byte counters distinguish exact limit, cap and saturation without inventing EOF', async () => {
  const cases = [
    { limit:10, chunks:[10], bytes:10, saturated:false, eof:true, json:'INVALID', stage:'JSON' },
    { limit:10, chunks:[11], bytes:11, saturated:false, eof:false, json:'NOT_ATTEMPTED', stage:'READ' },
    { limit:10, chunks:[12], bytes:11, saturated:true, eof:false, json:'NOT_ATTEMPTED', stage:'READ' },
    { limit:10, chunks:[8,3], bytes:11, saturated:false, eof:false, json:'NOT_ATTEMPTED', stage:'READ' },
    { limit:10, chunks:[8,4], bytes:11, saturated:true, eof:false, json:'NOT_ATTEMPTED', stage:'READ' },
    { limit:65536, chunks:[65538], bytes:65537, saturated:true, eof:false, json:'NOT_ATTEMPTED', stage:'READ' },
  ];
  for (const item of cases) {
    const stream = new ReadableStream<Uint8Array>({ start(controller) {
      for (const length of item.chunks) controller.enqueue(new Uint8Array(length)); controller.close();
    } });
    const handle = createRawTextHttpPortWithDiagnostics({ ...config, maxResponseBytes:item.limit }, { fetch:async () =>
      new Response(stream, { headers:{ 'content-type':'application/json' } }) });
    assert.equal((await result(handle.port)).accepted, false);
    const value = snapshot(handle);
    assert.equal(value.bytesRead, item.bytes); assert.equal(value.bytesSaturated, item.saturated);
    assert.equal(value.eofObserved, item.eof); assert.equal(value.json, item.json); assert.equal(value.failureStage, item.stage);
  }
});

test('independent diagnostics: invalid UTF-8, BOM, invalid JSON and final failures retain prior natural EOF', async () => {
  const cases:Array<{ wire:Uint8Array | string; stage:Stage; json:RawTextHttpDiagnostic['json']; code:string }> = [
    { wire:Uint8Array.of(0xff, 0xfe), stage:'UTF8', json:'NOT_ATTEMPTED', code:'RAW_TEXT_RESPONSE_INVALID' },
    { wire:Buffer.concat([Buffer.from([0xef,0xbb,0xbf]), Buffer.from(JSON.stringify(fixture().envelope))]), stage:'JSON', json:'INVALID', code:'RAW_TEXT_RESPONSE_INVALID' },
    { wire:'{broken INDEPENDENT_PRIVATE_PARSE', stage:'JSON', json:'INVALID', code:'RAW_TEXT_RESPONSE_INVALID' },
    { wire:JSON.stringify(fixture('').envelope), stage:'FINAL_TEXT', json:'PARSED', code:'RAW_TEXT_STRING' },
  ];
  for (const item of cases) {
    const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => rawResponse(item.wire) });
    const value = await rejected(handle, item.code, item.stage);
    assert.equal(value.eofObserved, true); assert.equal(value.json, item.json);
    assert.equal(value.bytesRead, typeof item.wire === 'string' ? Buffer.byteLength(item.wire) : item.wire.byteLength);
    assert.equal(value.cancelState, 'FULFILLED');
  }
});

test('independent diagnostics: HTTP and header rejection do not claim body reads or JSON observation', async () => {
  const cases:Array<{ init:ResponseInit; code:string; status:number }> = [
    { init:{ status:429 }, code:'RAW_TEXT_HTTP_STATUS', status:429 },
    { init:{ status:599 }, code:'RAW_TEXT_HTTP_STATUS', status:599 },
    { init:{ headers:{ 'content-type':'text/plain' } }, code:'RAW_TEXT_CONTENT_TYPE', status:200 },
    { init:{ headers:{ 'content-encoding':'gzip' } }, code:'RAW_TEXT_CONTENT_ENCODING', status:200 },
    { init:{ headers:{ 'content-length':'01' } }, code:'RAW_TEXT_CONTENT_LENGTH', status:200 },
    { init:{ headers:{ 'content-length':'65537' } }, code:'RAW_TEXT_RESPONSE_TOO_LARGE', status:200 },
  ];
  for (const item of cases) {
    const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(fixture().envelope, item.init) });
    const value = await rejected(handle, item.code, 'HEADERS');
    assert.equal(value.httpStatus, item.status); assert.equal(value.bytesRead, 0); assert.equal(value.eofObserved, false);
    assert.equal(value.json, 'NOT_ATTEMPTED'); assert.equal(value.envelopeKind, 'NOT_OBSERVED');
    assert.equal(value.vendorObserved, 0);
  }
  const empty = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => Response.error() });
  assert.equal((await rejected(empty, 'RAW_TEXT_HTTP_STATUS', 'HEADERS')).httpStatus, 0);
});

test('independent diagnostics: invalid synthetic status is not serialized and missing-body cancellation is only a no-op settlement', async () => {
  for (const status of [NaN, Infinity, -1, 600, 1.5, sentinel]) {
    const reply = response(); Object.defineProperty(reply, 'status', { value:status });
    const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => reply });
    assert.equal((await rejected(handle, 'RAW_TEXT_HTTP_STATUS', 'HEADERS')).httpStatus, null);
  }
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(null,
    { headers:{ 'content-type':'application/json' } }) });
  assert.deepEqual(await result(handle.port), { accepted:false, code:'RAW_TEXT_RESPONSE_INVALID' });
  const value = snapshot(handle);
  assert.equal(value.outcome, 'REJECTED'); assert.equal(value.settled, true);
  assert.equal(value.cancelState, 'FULFILLED'); assert.equal(value.bytesRead, 0);
  assert.equal(value.eofObserved, false); assert.equal(value.json, 'NOT_ATTEMPTED');
});

test('independent diagnostics: content length mismatch follows observed EOF without claiming JSON parse', async () => {
  const body = JSON.stringify(fixture().envelope);
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(body,
    { headers:{ 'content-type':'application/json', 'content-length':String(Buffer.byteLength(body) + 1) } }) });
  const value = await rejected(handle, 'RAW_TEXT_CONTENT_LENGTH', 'READ');
  assert.equal(value.eofObserved, true); assert.equal(value.json, 'NOT_ATTEMPTED');
  assert.equal(value.bytesRead, Buffer.byteLength(body));
});

test('independent diagnostics: ignored abort during pending fetch is visible, cannot clear busy and settles only on original rejection', async () => {
  const pending = deferred<Response>(); const abort = new AbortController(); let fetched = 0, settled = false;
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:() => { fetched++; return pending.promise; } });
  const raw = handle.port.generate(input({ signal:abort.signal }));
  const outcome = settledResult(raw);
  void raw.then(() => { settled = true; }, () => { settled = true; });
  const before = snapshot(handle);
  assert.equal(before.stage, 'FETCH'); assert.equal(before.abortObserved, false);
  try {
    abort.abort(new Error(sentinel)); await tick();
    const during = snapshot(handle);
    assert.equal(during.abortObserved, true); assert.equal(during.settled, false); assert.equal(settled, false);
    assert.equal(during.cancelState, 'NOT_REQUESTED'); assert.equal(during.httpStatus, null);
    assert.deepEqual(await result(handle.port), { accepted:false, code:'RAW_TEXT_BUSY' });
    assert.deepEqual(snapshot(handle), during); assert.equal(fetched, 1);
    assert.equal(before.abortObserved, false, 'earlier frozen snapshots must remain unchanged');
  } finally { pending.reject(new Error('INDEPENDENT_PRIVATE_NETWORK')); }
  assert.deepEqual(await outcome, { accepted:false, code:'RAW_TEXT_ABORTED' });
  const after = snapshot(handle); assert.equal(after.settled, true); assert.equal(after.failureStage, 'FETCH');
  assert.equal(after.eofObserved, false); assert.equal(after.json, 'NOT_ATTEMPTED');
});

test('independent diagnostics: abort before headers retains late body cancellation and the old slot', async () => {
  const pending = deferred<Response>(), cleanup = deferred<void>(); const abort = new AbortController();
  let canceled = 0, fetched = 0, settled = false;
  const reply = new Response(new ReadableStream<Uint8Array>({ cancel() { canceled++; return cleanup.promise; } }),
    { headers:{ 'content-type':'application/json' } });
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:() => { fetched++; return pending.promise; } });
  const raw = handle.port.generate(input({ signal:abort.signal })), outcome = settledResult(raw);
  void raw.then(() => { settled = true; }, () => { settled = true; });
  try {
    abort.abort(new Error(sentinel)); pending.resolve(reply); await tick();
    const value = snapshot(handle);
    assert.equal(value.outcome, 'REJECTED'); assert.equal(value.abortObserved, true);
    assert.equal(value.cancelState, 'PENDING'); assert.equal(value.settled, false);
    assert.equal(value.eofObserved, false); assert.equal(value.json, 'NOT_ATTEMPTED'); assert.equal(value.bytesRead, 0);
    assert.equal(settled, false); assert.equal(canceled, 1);
    assert.deepEqual(await result(handle.port), { accepted:false, code:'RAW_TEXT_BUSY' }); assert.equal(fetched, 1);
  } finally { cleanup.resolve(undefined); }
  assert.deepEqual(await outcome, { accepted:false, code:'RAW_TEXT_ABORTED' });
  assert.equal(snapshot(handle).cancelState, 'FULFILLED'); assert.equal(snapshot(handle).settled, true);
});

test('independent diagnostics: cancel-induced done while read is pending never becomes natural EOF', async () => {
  const cleanup = deferred<void>(), reading = deferred<void>(); const abort = new AbortController(); let canceled = 0, settled = false;
  const stream = new ReadableStream<Uint8Array>({ pull() { reading.resolve(undefined); }, cancel() { canceled++; return cleanup.promise; } });
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(stream,
    { headers:{ 'content-type':'application/json' } }) });
  const raw = handle.port.generate(input({ signal:abort.signal })), outcome = settledResult(raw);
  void raw.then(() => { settled = true; }, () => { settled = true; });
  try {
    await reading.promise; await tick();
    assert.equal(snapshot(handle).stage, 'READ');
    abort.abort(new Error(sentinel)); await tick();
    const value = snapshot(handle);
    assert.equal(value.outcome, 'REJECTED'); assert.equal(value.failureStage, 'READ');
    assert.equal(value.abortObserved, true); assert.equal(value.eofObserved, false);
    assert.equal(value.json, 'NOT_ATTEMPTED'); assert.equal(value.cancelState, 'PENDING');
    assert.equal(value.settled, false); assert.equal(settled, false); assert.equal(canceled, 1);
    assert.deepEqual(await result(handle.port), { accepted:false, code:'RAW_TEXT_BUSY' });
    assert.deepEqual(snapshot(handle), value);
  } finally { cleanup.reject(new Error('INDEPENDENT_PRIVATE_CANCEL')); }
  assert.deepEqual(await outcome, { accepted:false, code:'RAW_TEXT_ABORTED' });
  const after = snapshot(handle); assert.equal(after.cancelState, 'REJECTED'); assert.equal(after.settled, true);
  assert.equal(after.eofObserved, false);
});

test('independent diagnostics: first HTTP failure survives a later abort during pending cleanup', async () => {
  const cleanup = deferred<void>(); const abort = new AbortController(); let settled = false, canceled = 0;
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(new ReadableStream<Uint8Array>({
    cancel() { canceled++; return cleanup.promise; },
  }), { status:503, headers:{ 'content-type':'application/json' } }) });
  const raw = handle.port.generate(input({ signal:abort.signal })), outcome = settledResult(raw);
  void raw.then(() => { settled = true; }, () => { settled = true; });
  try {
    await tick(); const failure = snapshot(handle);
    assert.equal(failure.outcome, 'REJECTED'); assert.equal(failure.failureStage, 'HEADERS');
    assert.equal(failure.cancelState, 'PENDING'); assert.equal(failure.settled, false);
    abort.abort(new Error(sentinel)); await tick(); const afterAbort = snapshot(handle);
    assert.equal(afterAbort.failureStage, 'HEADERS'); assert.equal(afterAbort.abortObserved, true);
    assert.equal(settled, false); assert.equal(canceled, 1);
    assert.deepEqual(await result(handle.port), { accepted:false, code:'RAW_TEXT_BUSY' });
  } finally { cleanup.resolve(undefined); }
  assert.deepEqual(await outcome, { accepted:false, code:'RAW_TEXT_ABORTED' });
  const value = snapshot(handle); assert.equal(value.failureStage, 'HEADERS'); assert.equal(value.httpStatus, 503);
});

test('independent diagnostics: ordinary read rejection and oversize cleanup retain accurate stages and observations', async () => {
  let controller!:ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({ start(value) { controller = value; } });
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(stream,
    { headers:{ 'content-type':'application/json' } }) });
  const raw = result(handle.port); await tick();
  controller.enqueue(Uint8Array.of(123)); await tick(); controller.error(new Error(sentinel));
  assert.deepEqual(await raw, { accepted:false, code:'RAW_TEXT_RESPONSE_INVALID' });
  const value = snapshot(handle); assert.equal(value.failureStage, 'READ'); assert.equal(value.bytesRead, 1);
  assert.equal(value.eofObserved, false); assert.equal(value.json, 'NOT_ATTEMPTED'); assert.equal(value.cancelState, 'REJECTED');

  const cleanup = deferred<void>(); let canceled = 0;
  const excessive = createRawTextHttpPortWithDiagnostics({ ...config, maxResponseBytes:10 }, { fetch:async () =>
    new Response(new ReadableStream<Uint8Array>({ start(control) { control.enqueue(new Uint8Array(12)); },
      cancel() { canceled++; return cleanup.promise; } }), { headers:{ 'content-type':'application/json' } }) });
  const outcome = result(excessive.port);
  try {
    await tick(); const pending = snapshot(excessive);
    assert.equal(pending.outcome, 'REJECTED'); assert.equal(pending.failureStage, 'READ');
    assert.equal(pending.bytesRead, 11); assert.equal(pending.bytesSaturated, true); assert.equal(pending.cancelState, 'PENDING');
    assert.equal(pending.settled, false); assert.equal(canceled, 1);
    assert.deepEqual(await result(excessive.port), { accepted:false, code:'RAW_TEXT_BUSY' });
  } finally { cleanup.resolve(undefined); }
  assert.deepEqual(await outcome, { accepted:false, code:'RAW_TEXT_RESPONSE_TOO_LARGE' });
});

test('independent diagnostics: reentrant busy cannot reset state, next admitted input failure must reset it', async () => {
  const pending = deferred<Response>(); let fetched = 0, gates = 0;
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:() => { fetched++; return pending.promise; } });
  let denied:ReturnType<typeof result> | undefined;
  const raw = result(handle.port, input({ validateBeforeSend:() => {
    gates++; const before = snapshot(handle); denied = result(handle.port);
    assert.deepEqual(snapshot(handle), before); return true;
  } }));
  try {
    assert.ok(denied); assert.deepEqual(await denied, { accepted:false, code:'RAW_TEXT_BUSY' });
    assert.equal(gates, 1); assert.equal(fetched, 1);
  } finally { pending.resolve(response()); }
  assert.deepEqual(await raw, { accepted:true, text:'Synthetic final.' });
  const accepted = snapshot(handle), serialized = JSON.stringify(accepted);
  assert.equal(Reflect.set(accepted, 'bytesRead', 99), false);
  assert.equal(Reflect.deleteProperty(accepted, 'json'), false);
  assert.notEqual(handle.snapshot(), accepted, 'each snapshot is a copy');
  const next = await rejected(handle, 'RAW_TEXT_STRING', 'INPUT', input({ requestId:'' }));
  assert.equal(next.fetchStarted, false); assert.equal(next.httpStatus, null); assert.equal(next.bytesRead, 0);
  assert.equal(next.eofObserved, false); assert.equal(next.json, 'NOT_ATTEMPTED');
  assert.equal(next.contentKind, 'NOT_OBSERVED'); assert.equal(next.vendorObserved, 0);
  assert.equal(next.cancelState, 'NOT_REQUESTED'); assert.equal(next.abortObserved, false);
  assert.equal(JSON.stringify(accepted), serialized); assert.equal(fetched, 1);
});

test('independent diagnostics: settled signal state is frozen and later abort cannot affect a new request', async () => {
  const old = new AbortController(); let fetches = 0;
  const pending = deferred<Response>();
  const handle = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => ++fetches === 1 ? response() : pending.promise });
  await handle.port.generate(input({ signal:old.signal })); const completed = snapshot(handle);
  assert.equal(completed.abortObserved, false);
  old.abort(new Error(sentinel)); assert.deepEqual(snapshot(handle), completed);
  const raw = result(handle.port); const next = snapshot(handle);
  assert.equal(next.abortObserved, false); assert.equal(next.settled, false);
  assert.equal(next.httpStatus, null); assert.equal(next.json, 'NOT_ATTEMPTED');
  pending.resolve(response()); assert.deepEqual(await raw, { accepted:true, text:'Synthetic final.' });
  assert.equal(snapshot(handle).abortObserved, false);
});

test('independent diagnostics: native loopback fragmented success and truncated transfer use the original reads only', { timeout:10000 }, async () => {
  let requests = 0, truncate = false;
  const payload = Buffer.from(JSON.stringify(fixture('合成😀').envelope));
  const server = createServer((request, reply) => {
    requests++; request.resume();
    if (truncate) {
      reply.writeHead(200, { 'content-type':'application/json', 'content-length':'1000', connection:'close' }); reply.end('{');
    } else {
      reply.writeHead(200, { 'content-type':'application/json', 'content-length':String(payload.length) });
      reply.write(payload.subarray(0, payload.length - 3)); reply.end(payload.subarray(payload.length - 3));
    }
  });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  try {
    const handle = createRawTextHttpPortWithDiagnostics({ ...config,
      endpoint:`http://127.0.0.1:${(server.address() as AddressInfo).port}/synthetic` });
    assert.equal(await handle.port.generate(input()), '合成😀');
    const complete = snapshot(handle); assert.equal(complete.bytesRead, payload.length); assert.equal(complete.eofObserved, true);
    truncate = true;
    const failed = await rejected(handle, 'RAW_TEXT_RESPONSE_INVALID', 'READ');
    assert.equal(failed.httpStatus, 200); assert.equal(failed.eofObserved, false); assert.equal(failed.json, 'NOT_ATTEMPTED');
    assert.equal(requests, 2);
  } finally { server.closeAllConnections(); await new Promise<void>(resolve => server.close(() => resolve())); }
});
