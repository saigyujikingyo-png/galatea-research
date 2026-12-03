import assert from 'node:assert/strict';
import { createHash, generateKeyPairSync } from 'node:crypto';
import test from 'node:test';
import {
  createOwnedRawTextHttpPort, createRawTextHttpPort, createRawTextHttpPortWithDiagnostics,
  createWorkerReceiptedRawTextHttpPort, readRawTextRequestObservation,
} from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort } from '../src/raw-text-http.ts';

// Fresh synthetic dependencies only. No sockets, model/service/device access or old once fixtures.
const config:RawTextHttpConfig = { endpoint:'https://synthetic.invalid/v1/chat/completions',
  model:'synthetic-observation', protocol:'openai-chat-completions', maxTokens:512 };
type Input = Parameters<RawTextPort['generate']>[0];
const input = (requestId='synthetic-observation', signal=new AbortController().signal):Input => ({
  requestId, messages:[{ role:'user', content:'synthetic prompt' }], signal, validateBeforeSend:() => true,
});
const envelope = (content='synthetic final', finish='stop') => ({
  choices:[{ index:0, finish_reason:finish, message:{ role:'assistant', content, reasoning:'PRIVATE_REASONING_SENTINEL' } }],
});
const response = (wire=JSON.stringify(envelope()), headers:Record<string,string>={}) =>
  new Response(wire, { headers:{ 'content-type':'application/json', ...headers } });
const sha256 = (bytes:string | Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve=yes; });
  return { promise, resolve };
}
function observed(port:RawTextPort, promise:Promise<string>) {
  const result=readRawTextRequestObservation(port, promise);
  assert(result); return result;
}

test('only explicit diagnostic factory records; ordinary and owned defaults remain unobserved', async () => {
  const plain=createRawTextHttpPort(config, { fetch:async () => response() });
  const first=plain.generate(input('default'));
  assert.equal(readRawTextRequestObservation(plain, first), null);
  await first;
  assert.equal(readRawTextRequestObservation(plain, first), null);
  const owned=createOwnedRawTextHttpPort(config, { generation:new AbortController().signal,
    prepare:async () => async () => response() });
  const second=owned.generate(input('owned-default'));
  await second;
  assert.equal(readRawTextRequestObservation(owned, second), null);
  const key=generateKeyPairSync('ed25519').publicKey.export({ format:'der', type:'spki' }).toString('base64url');
  const worker=createWorkerReceiptedRawTextHttpPort(config, { generation:new AbortController().signal,
    prepare:async () => async () => response() }, key);
  const third=worker.generate({ ...input('worker-default'), validateBeforeSend:() => false });
  await assert.rejects(third, /RAW_TEXT_SEND_DENIED/u);
  assert.equal(readRawTextRequestObservation(worker, third), null);
  assert.deepEqual(Reflect.ownKeys(plain), ['generate']);
  assert.deepEqual(Reflect.ownKeys(owned), ['generate']);
  assert.deepEqual(Reflect.ownKeys(worker), ['generate']);
});

test('reader binds original port and Promise identity, snapshots are immutable and never adopt wrappers', async () => {
  const headers=deferred<Response>();
  const handle=createRawTextHttpPortWithDiagnostics(config, { fetch:() => headers.promise });
  const port=handle.port, raw=port.generate(input('identity'));
  const before=observed(port, raw);
  assert.equal(before.requestId, 'identity'); assert.equal(before.settlement, 'NOT_OBSERVED');
  assert.equal(before.diagnostic?.settled, false); assert.equal(before.postInvocationCount, 1);
  assert(Object.isFrozen(raw)); assert(Object.isFrozen(before)); assert(Object.isFrozen(before.diagnostic));
  assert.equal(Reflect.set(before, 'requestId', 'forged'), false);
  assert.equal(Reflect.set(before.diagnostic!, 'settled', true), false);
  const other=createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response() }).port;
  const wrapper=raw.then(value => value), adoption=new Promise<string>(resolve => resolve(raw));
  assert.equal(readRawTextRequestObservation(other, raw), null);
  assert.equal(readRawTextRequestObservation({ ...port }, raw), null);
  assert.equal(readRawTextRequestObservation(port, wrapper), null);
  assert.equal(readRawTextRequestObservation(port, adoption), null);
  assert.equal(readRawTextRequestObservation(port, {} as Promise<string>), null);
  assert.equal(readRawTextRequestObservation(new Proxy(port, { get() { throw Error('must not read'); } }), raw), null);
  headers.resolve(response());
  await Promise.all([raw, wrapper, adoption]);
  const after=observed(port, raw);
  assert.equal(after.settlement, 'OBSERVED'); assert.equal(after.diagnostic?.settled, true);
  assert.equal(before.settlement, 'NOT_OBSERVED'); assert.equal(before.diagnostic?.settled, false);
  assert.deepEqual(Reflect.ownKeys(handle), ['port','snapshot']);
  assert.deepEqual(handle.snapshot(), after.diagnostic);
});

test('wire snapshot uses the one original serializer result and separates body and returned-content hashes', async () => {
  let wire='';
  const final='  exact returned text 🌒  ';
  const responseWire=JSON.stringify(envelope(final), null, 2)+'\n';
  const handle=createRawTextHttpPortWithDiagnostics({ ...config,
    requestRecipe:{ kind:'nemotron-3.5-vllm-text-v1', thinking:'medium', temperature:0.4, topP:0.91 },
  }, { apiKey:'SYNTHETIC_HEADER_SENTINEL', fetch:async (_url, init) => {
    assert.equal(typeof init?.body, 'string'); wire=init!.body as string; return response(responseWire);
  } });
  const call={ ...input('original-id'), messages:[{ role:'user' as const, content:'字 🌒 "quoted"\nnext' }],
    validateBeforeSend:() => { call.requestId='changed-id'; call.messages[0]!.content='changed prompt'; return true; } };
  const raw=handle.port.generate(call);
  assert.equal(await raw, final);
  const snapshot=observed(handle.port, raw);
  const expected=String.raw`{"model":"synthetic-observation","stream":false,"max_tokens":512,"messages":[{"role":"user","content":"字 🌒 \"quoted\"\nnext"}],"temperature":0.4,"top_p":0.91,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":true}}`;
  // The captured transport string is authoritative; whitespace, Unicode and escapes are exact.
  assert.equal(JSON.parse(wire).messages[0].content, '字 🌒 "quoted"\nnext');
  assert.equal(snapshot.actualBodyUtf8, wire);
  assert.equal(snapshot.actualBodyUtf8Sha256, sha256(wire));
  assert.equal(snapshot.actualBodyUtf8Bytes, Buffer.byteLength(wire));
  assert.equal(snapshot.actualMaxTokens, 512); assert.equal(snapshot.requestId, 'original-id');
  assert.equal(snapshot.sendGate, 'PASSED'); assert.equal(snapshot.postInvocationCount, 1);
  assert.equal(snapshot.responseBodySha256, sha256(responseWire));
  assert.equal(snapshot.responseBodyBytes, Buffer.byteLength(responseWire));
  assert.equal(snapshot.returnedContentUtf8Sha256, sha256(final));
  assert.equal(snapshot.returnedContentUtf8Bytes, Buffer.byteLength(final));
  assert.notEqual(snapshot.responseBodySha256, snapshot.returnedContentUtf8Sha256);
  assert.notEqual(snapshot.responseBodySha256, sha256(JSON.stringify(JSON.parse(responseWire))));
  for (const privateValue of ['SYNTHETIC_HEADER_SENTINEL','PRIVATE_REASONING_SENTINEL', final])
    assert.equal(JSON.stringify(snapshot).includes(privateValue), false);
  assert.equal(wire, expected);
});

test('BUSY creates no diagnostic or request identity and never borrows the previous request', async () => {
  const headers=deferred<Response>(); let calls=0;
  const handle=createRawTextHttpPortWithDiagnostics(config, { fetch:() => { calls++; return headers.promise; } });
  const first=handle.port.generate(input('first'));
  const firstSnapshot=observed(handle.port, first), latest=handle.snapshot();
  const second=handle.port.generate(input('second'));
  const pending=observed(handle.port, second);
  assert.equal(pending.requestId, null); assert.equal(pending.diagnostic, null);
  assert.equal(pending.actualBodyUtf8, null); assert.equal(pending.actualMaxTokens, null);
  assert.equal(pending.postInvocationCount, 0); assert.equal(pending.sendGate, 'NOT_REACHED');
  assert.equal(pending.settlement, 'NOT_OBSERVED');
  await assert.rejects(second, /RAW_TEXT_BUSY/u);
  assert.equal(observed(handle.port, second).settlement, 'OBSERVED');
  assert.equal(observed(handle.port, second).diagnostic, null);
  assert.deepEqual(handle.snapshot(), latest); assert.equal(calls, 1);
  headers.resolve(response()); await first;
  assert.equal(firstSnapshot.diagnostic?.settled, false);
  assert.equal(observed(handle.port, first).requestId, 'first');
});

test('LENGTH and accepted raw text retain original partial unverified usage, including negative zero', async () => {
  const cases=[
    { wire:'{"choices":[{"index":0,"finish_reason":"length","message":{"role":"assistant","content":""}}],"usage":{"prompt_tokens":-0,"completion_tokens":null,"total_tokens":7}}',
      accepted:false, prompt:-0, completion:null, total:7 },
    { wire:JSON.stringify({ ...envelope('not a native seven decision'), usage:{ prompt_tokens:'7', completion_tokens:9 } }),
      accepted:true, prompt:null, completion:9, total:null },
    { wire:JSON.stringify({ ...envelope('valid raw text'), usage:{ prompt_tokens:2.5, completion_tokens:-1, total_tokens:0 } }),
      accepted:true, prompt:null, completion:null, total:0 },
  ];
  for (const [index, row] of cases.entries()) {
    const port=createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(row.wire) }).port;
    const raw=port.generate(input(`usage-${index}`));
    if (row.accepted) await raw; else await assert.rejects(raw, /RAW_TEXT_RESPONSE_INVALID/u);
    const snapshot=observed(port, raw), diagnostic=snapshot.diagnostic!;
    assert(Object.is(diagnostic.promptTokens, row.prompt));
    assert.equal(diagnostic.completionTokens, row.completion); assert.equal(diagnostic.totalTokens, row.total);
    assert.equal(diagnostic.usageUnverified, true); assert.equal(diagnostic.eofObserved, true);
    assert.equal(snapshot.responseBodySha256, sha256(row.wire));
    assert.equal(snapshot.returnedContentUtf8Sha256 !== null, row.accepted);
    if (!row.accepted) { assert.equal(diagnostic.finishReason, 'LENGTH'); assert.equal(diagnostic.failureStage, 'FINISH_REASON'); }
  }
});

test('natural EOF hashes complete original bytes even when UTF8, JSON or declared length is rejected', async () => {
  const rows:readonly { bytes:Uint8Array<ArrayBuffer>; headers:Record<string,string>; code:string }[]=[
    { bytes:Buffer.from([0xff]), headers:{}, code:'RAW_TEXT_RESPONSE_INVALID' },
    { bytes:Buffer.from(''), headers:{}, code:'RAW_TEXT_RESPONSE_INVALID' },
    { bytes:Buffer.from('\ufeff'+JSON.stringify(envelope())), headers:{}, code:'RAW_TEXT_RESPONSE_INVALID' },
    { bytes:Buffer.from(JSON.stringify(envelope())), headers:{ 'content-length':'1' }, code:'RAW_TEXT_CONTENT_LENGTH' },
  ];
  for (const [index, row] of rows.entries()) {
    const port=createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(row.bytes,
      { headers:{ 'content-type':'application/json', ...row.headers } }) }).port;
    const raw=port.generate(input(`eof-${index}`));
    await assert.rejects(raw, new RegExp(row.code, 'u'));
    const snapshot=observed(port, raw);
    assert.equal(snapshot.diagnostic?.eofObserved, true);
    assert.equal(snapshot.responseBodySha256, sha256(row.bytes));
    assert.equal(snapshot.responseBodyBytes, row.bytes.byteLength);
    assert.equal(snapshot.returnedContentUtf8Sha256, null);
  }
});

test('NUL and lone-surrogate raw rejection retains full HTTP hash without inventing returned UTF8', async () => {
  for (const content of ['before\0after', '\ud800']) {
    const wire=JSON.stringify(envelope(content));
    const port=createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(wire) }).port;
    const raw=port.generate(input()); await assert.rejects(raw, /RAW_TEXT_STRING/u);
    const snapshot=observed(port, raw);
    assert.equal(snapshot.responseBodySha256, sha256(wire));
    assert.equal(snapshot.returnedContentUtf8Sha256, null); assert.equal(snapshot.returnedContentUtf8Bytes, null);
    assert.equal(snapshot.diagnostic?.failureStage, 'FINAL_TEXT');
  }
});

test('overflow and a broken prefix never become a full response hash', async () => {
  const overflow=createRawTextHttpPortWithDiagnostics({ ...config, maxResponseBytes:8 }, {
    fetch:async () => new Response(new Uint8Array(32), { headers:{ 'content-type':'application/json' } }),
  }).port;
  const tooLarge=overflow.generate(input('overflow')); await assert.rejects(tooLarge, /RAW_TEXT_RESPONSE_TOO_LARGE/u);
  const over=observed(overflow, tooLarge);
  assert.equal(over.diagnostic?.bytesRead, 9); assert.equal(over.diagnostic?.bytesSaturated, true);
  assert.equal(over.diagnostic?.eofObserved, false); assert.equal(over.responseBodySha256, null);
  assert.equal(over.responseBodyBytes, null);
  let chunks=0;
  const broken=createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(new ReadableStream<Uint8Array>({
    pull(controller) { if (chunks++ === 0) controller.enqueue(new Uint8Array([123,34])); else controller.error(Error('synthetic read failed')); },
  }, { highWaterMark:0 }), { headers:{ 'content-type':'application/json' } }) }).port;
  const failed=broken.generate(input('prefix')); await assert.rejects(failed, /RAW_TEXT_RESPONSE_INVALID/u);
  const partial=observed(broken, failed);
  assert.equal(partial.diagnostic?.bytesRead, 2); assert.equal(partial.diagnostic?.eofObserved, false);
  assert.equal(partial.responseBodySha256, null); assert.equal(partial.responseBodyBytes, null);
});

test('gate failure, post-gate abort and a throwing fetch keep separate facts and original errors', async () => {
  for (const stage of ['deny','abort','throw'] as const) {
    const abort=new AbortController(); let calls=0;
    const port=createRawTextHttpPortWithDiagnostics(config, { fetch:() => { calls++; throw Error('SYNTHETIC_TRANSPORT_ERROR'); } }).port;
    const raw=port.generate({ ...input(stage, abort.signal), validateBeforeSend:() => {
      if (stage === 'abort') abort.abort(); return stage !== 'deny';
    } });
    await assert.rejects(raw, new RegExp(stage === 'deny' ? 'RAW_TEXT_SEND_DENIED' : stage === 'abort' ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_NETWORK', 'u'));
    const snapshot=observed(port, raw);
    assert.equal(snapshot.sendGate, stage === 'deny' ? 'REJECTED' : 'PASSED');
    assert.equal(snapshot.postInvocationCount, stage === 'throw' ? 1 : 0);
    assert.equal(snapshot.diagnostic?.fetchStarted, stage === 'throw'); assert.equal(calls, snapshot.postInvocationCount);
    assert.equal(snapshot.settlement, 'OBSERVED'); assert.equal(snapshot.responseBodySha256, null);
    assert.equal(snapshot.diagnostic?.promptTokens, null); assert.equal(snapshot.diagnostic?.completionTokens, null);
  }
});

test('invalid input and oversized serialization never retain an unbounded body or invoke input getters', async () => {
  let getterCalls=0, fetchCalls=0;
  const port=createRawTextHttpPortWithDiagnostics({ ...config, maxRequestBytes:128 }, {
    fetch:async () => { fetchCalls++; return response(); },
  }).port;
  const invalid={ ...input() };
  Object.defineProperty(invalid, 'requestId', { get() { getterCalls++; return 'forged'; }, enumerable:true });
  const first=port.generate(invalid); await assert.rejects(first, /RAW_TEXT_SHAPE/u);
  assert.equal(getterCalls, 0); assert.equal(observed(port, first).requestId, null);
  const second=port.generate({ ...input('large'), messages:[{ role:'user', content:'z'.repeat(100) }] });
  await assert.rejects(second, /RAW_TEXT_REQUEST_TOO_LARGE/u);
  const snapshot=observed(port, second);
  assert.equal(snapshot.actualBodyUtf8, null); assert.equal(snapshot.actualBodyUtf8Sha256, null);
  assert.equal(snapshot.actualBodyUtf8Bytes, null); assert.equal(snapshot.actualMaxTokens, null);
  assert.equal(snapshot.sendGate, 'NOT_REACHED'); assert.equal(fetchCalls, 0);
});

test('ignored abort and pending cancellation retain original settlement and BUSY; snapshots never update late', async () => {
  for (const phase of ['FETCH','READ'] as const) {
    const headers=deferred<Response>(), cancellation=deferred<void>(), pulling=deferred<void>();
    const port=createRawTextHttpPortWithDiagnostics(config, { fetch:() => headers.promise }).port;
    const abort=new AbortController(), raw=port.generate(input(`pending-${phase}`, abort.signal));
    const rejection=assert.rejects(raw, /RAW_TEXT_ABORTED/u);
    const reply=new Response(new ReadableStream<Uint8Array>({
      pull() { pulling.resolve(); }, cancel:() => cancellation.promise,
    }, { highWaterMark:0 }), { headers:{ 'content-type':'application/json' } });
    if (phase === 'READ') { headers.resolve(reply); await pulling.promise; }
    abort.abort();
    const original=observed(port, raw);
    assert.equal(original.settlement, 'NOT_OBSERVED'); assert.equal(original.diagnostic?.settled, false);
    assert.equal(original.diagnostic?.abortObserved, true);
    if (phase === 'FETCH') headers.resolve(reply);
    await tick();
    const waiting=observed(port, raw);
    assert.equal(waiting.diagnostic?.cancelState, 'PENDING'); assert.equal(waiting.settlement, 'NOT_OBSERVED');
    assert.equal(waiting.diagnostic?.eofObserved, false); assert.equal(waiting.responseBodySha256, null);
    const busy=port.generate(input('busy-during-cancel')); await assert.rejects(busy, /RAW_TEXT_BUSY/u);
    assert.equal(observed(port, busy).diagnostic, null);
    cancellation.resolve(); await rejection;
    const done=observed(port, raw);
    assert.equal(done.settlement, 'OBSERVED'); assert.equal(done.diagnostic?.settled, true);
    assert.equal(done.diagnostic?.cancelState, 'FULFILLED'); assert.equal(done.responseBodySha256, null);
    assert.equal(original.settlement, 'NOT_OBSERVED'); assert.equal(original.diagnostic?.settled, false);
    assert.equal(waiting.diagnostic?.cancelState, 'PENDING');
  }
});

test('default owned throwing post preserves unwitnessed-write fencing without enabling collection', async () => {
  let posts=0;
  const port=createOwnedRawTextHttpPort(config, { generation:new AbortController().signal,
    prepare:async () => () => { posts++; throw Error('synthetic owned throw'); } });
  const first=port.generate(input('owned-throw')); await assert.rejects(first, /RAW_TEXT_NETWORK/u);
  assert.equal(readRawTextRequestObservation(port, first), null);
  const second=port.generate(input('owned-fenced')); await assert.rejects(second, /RAW_TEXT_SEND_DENIED/u);
  assert.equal(readRawTextRequestObservation(port, second), null); assert.equal(posts, 1);
});
