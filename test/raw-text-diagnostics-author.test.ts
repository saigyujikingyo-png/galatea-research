import assert from 'node:assert/strict';
import test from 'node:test';
import { createRawTextHttpPort, createRawTextHttpPortWithDiagnostics, RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort } from '../src/raw-text-http.ts';

const config:RawTextHttpConfig = { endpoint:'http://127.0.0.1:1/v1/chat/completions', model:'synthetic/model', protocol:'openai-chat-completions' };
const input = (signal = new AbortController().signal):Parameters<RawTextPort['generate']>[0] => ({
  requestId:'synthetic/PRIVATE-REQUEST-ID', messages:[{ role:'user', content:'synthetic/PRIVATE-INPUT' }], signal, validateBeforeSend:() => true,
});
const body = (content:unknown = 'synthetic final', finish_reason:unknown = 'stop') => ({
  choices:[{ index:0, finish_reason, message:{ role:'assistant', content, reasoning:'synthetic/PRIVATE-REASONING' } }],
});
const response = (value:unknown) => new Response(JSON.stringify(value), { headers:{ 'content-type':'application/json' } });
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}

test('diagnostics opt in preserves original port shape, wire bytes and final-only result', async () => {
  const requests:string[] = [];
  const fetcher:typeof fetch = async (_url, init) => { requests.push(String(init?.body)); return response(body()); };
  const old = createRawTextHttpPort(config, { fetch:fetcher });
  const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:fetcher });
  assert.deepEqual(Reflect.ownKeys(old), ['generate']);
  assert.deepEqual(Reflect.ownKeys(diagnostic.port), ['generate']);
  assert.deepEqual(Reflect.ownKeys(diagnostic), ['port','snapshot']);
  assert.equal(diagnostic.snapshot(), null);
  assert.equal(await old.generate(input()), 'synthetic final');
  assert.equal(await diagnostic.port.generate(input()), 'synthetic final');
  assert.equal(requests[0], requests[1]);
  const observed = diagnostic.snapshot()!;
  assert.equal(observed.outcome, 'ACCEPTED'); assert.equal(observed.settled, true);
  assert.equal(observed.failureStage, null); assert.equal(observed.eofObserved, true);
  assert.equal(observed.contentKind, 'NONEMPTY_STRING'); assert.equal(observed.reasoningKind, 'NONEMPTY_STRING');
  assert.equal(observed.reasoningContentKind, 'ABSENT'); assert.equal(observed.vendorObserved, 511);
  assert.equal(observed.vendorPresent, 0); assert(Object.isFrozen(observed));
  assert(Buffer.byteLength(JSON.stringify(observed)) <= RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES);
  assert(!JSON.stringify(observed).includes('synthetic/'));
});

test('rejected final keeps finite structure and unverified token counts without leaking fields', async () => {
  let value:unknown = { ...body('', 'length'), usage:{ prompt_tokens:3, completion_tokens:256, total_tokens:259 } };
  const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(value), apiKey:'synthetic/PRIVATE-CREDENTIAL' });
  await assert.rejects(diagnostic.port.generate(input()), /RAW_TEXT_RESPONSE_INVALID/u);
  const first = diagnostic.snapshot()!;
  assert.equal(first.failureStage, 'FINISH_REASON'); assert.equal(first.finishReason, 'LENGTH');
  assert.equal(first.contentKind, 'EMPTY_STRING'); assert.equal(first.eofObserved, true);
  assert.equal(first.completionTokens, 256); assert.equal(first.usageUnverified, true);
  value = { ...body(), 'synthetic/PRIVATE-UNKNOWN-KEY':'synthetic/PRIVATE-UNKNOWN-VALUE' };
  await assert.rejects(diagnostic.port.generate(input()), /RAW_TEXT_SHAPE/u);
  const second = diagnostic.snapshot()!;
  assert.equal(second.failureStage, 'ENVELOPE'); assert.equal(second.finishReason, 'STOP');
  assert.equal(second.completionTokens, null); assert.equal(second.usageKind, 'ABSENT');
  assert.equal(first.finishReason, 'LENGTH');
  assert(!JSON.stringify(second).includes('PRIVATE')); assert(!JSON.stringify(second).includes('synthetic'));
});

test('same original parser distinguishes UTF8, JSON and final rejection after natural EOF', async () => {
  for (const [bytes, stage, json] of [
    [new Uint8Array([255]), 'UTF8', 'NOT_ATTEMPTED'],
    [new TextEncoder().encode('{bad'), 'JSON', 'INVALID'],
    [new TextEncoder().encode(JSON.stringify(body(''))), 'FINAL_TEXT', 'PARSED'],
  ] as const) {
    const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(bytes, { headers:{ 'content-type':'application/json' } }) });
    await assert.rejects(diagnostic.port.generate(input()), /RAW_TEXT_/u);
    const observed = diagnostic.snapshot()!;
    assert.equal(observed.failureStage, stage); assert.equal(observed.json, json);
    assert.equal(observed.eofObserved, true); assert.equal(observed.bytesRead, bytes.byteLength);
    assert.equal(observed.cancelState, 'FULFILLED'); assert.equal(observed.outcome, 'REJECTED');
  }
});

test('abort during ignored fetch is visible without claiming settlement and BUSY cannot replace it', async () => {
  const headers = deferred<Response>(), cancellation = deferred<void>(); let calls = 0;
  const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => { calls++; return headers.promise; } });
  const abort = new AbortController(), raw = diagnostic.port.generate(input(abort.signal));
  const rejected = assert.rejects(raw, /RAW_TEXT_ABORTED/u);
  abort.abort(new Error('synthetic/PRIVATE-ABORT'));
  const waiting = diagnostic.snapshot()!;
  assert.equal(waiting.abortObserved, true); assert.equal(waiting.settled, false); assert.equal(waiting.stage, 'FETCH');
  await assert.rejects(diagnostic.port.generate(input()), /RAW_TEXT_BUSY/u);
  assert.deepEqual(diagnostic.snapshot(), waiting); assert.equal(calls, 1);
  headers.resolve(new Response(new ReadableStream<Uint8Array>({ cancel:() => cancellation.promise }), { headers:{ 'content-type':'application/json' } }));
  await tick();
  const pending = diagnostic.snapshot()!;
  assert.equal(pending.failureStage, 'HEADERS'); assert.equal(pending.outcome, 'REJECTED');
  assert.equal(pending.cancelState, 'PENDING'); assert.equal(pending.settled, false); assert.equal(pending.eofObserved, false);
  cancellation.resolve(); await rejected;
  assert.equal(diagnostic.snapshot()!.settled, true); assert.equal(diagnostic.snapshot()!.cancelState, 'FULFILLED');
  assert.equal(waiting.settled, false);
});

test('cancel-induced done is not EOF and the same pending reader cancellation retains the raw slot', async () => {
  const pulling = deferred<void>(), cancellation = deferred<void>();
  const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => new Response(new ReadableStream<Uint8Array>({
    pull:() => { pulling.resolve(); }, cancel:() => cancellation.promise,
  }), { headers:{ 'content-type':'application/json' } }) });
  const abort = new AbortController(), raw = diagnostic.port.generate(input(abort.signal));
  const rejected = assert.rejects(raw, /RAW_TEXT_ABORTED/u);
  await pulling.promise; await tick(); abort.abort(); await tick();
  const pending = diagnostic.snapshot()!;
  assert.equal(pending.failureStage, 'READ'); assert.equal(pending.eofObserved, false);
  assert.equal(pending.cancelState, 'PENDING'); assert.equal(pending.settled, false);
  await assert.rejects(diagnostic.port.generate(input()), /RAW_TEXT_BUSY/u);
  cancellation.resolve(); await rejected;
  assert.equal(diagnostic.snapshot()!.settled, true);
});

test('structural observer never validates permissive metadata or trims old accepted whitespace', async () => {
  const value = { ...body('   '), id:{ arbitrary:true }, usage:{ prompt_tokens:'secret', completion_tokens:-1, total_tokens:1.5 } };
  const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => response(value) });
  assert.equal(await diagnostic.port.generate(input()), '   ');
  const observed = diagnostic.snapshot()!;
  assert.equal(observed.contentKind, 'NONEMPTY_STRING'); assert.equal(observed.promptTokens, null);
  assert.equal(observed.completionTokens, null); assert.equal(observed.totalTokens, null);
  assert.equal(observed.outcome, 'ACCEPTED');
});

test('malformed injected stream chunks cannot create nonfinite or negative diagnostic counts', async () => {
  for (const chunk of ['synthetic/PRIVATE-NONBYTE', { byteLength:-1 }, { byteLength:0.5 },
    { byteLength:NaN }, { byteLength:Infinity }, { byteLength:Number.MAX_SAFE_INTEGER + 1 }]) {
    const fetcher:typeof fetch = async () => new Response(new ReadableStream<Uint8Array>({
      start(controller) { controller.enqueue(chunk as unknown as Uint8Array); controller.close(); },
    }), { headers:{ 'content-type':'application/json' } });
    const old = createRawTextHttpPort(config, { fetch:fetcher });
    const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:fetcher });
    let oldCode:unknown;
    await assert.rejects(old.generate(input()), error => {
      oldCode = (error as { code?:unknown }).code;
      return oldCode === 'RAW_TEXT_RESPONSE_INVALID' || oldCode === 'RAW_TEXT_RESPONSE_TOO_LARGE';
    });
    await assert.rejects(diagnostic.port.generate(input()), error => (error as { code?:unknown }).code === oldCode);
    const observed = diagnostic.snapshot()!;
    assert(Number.isSafeInteger(observed.bytesRead));
    assert(observed.bytesRead >= 0 && observed.bytesRead <= 65537);
    assert.equal(observed.outcome, 'REJECTED'); assert.equal(observed.settled, true);
    assert(Buffer.byteLength(JSON.stringify(observed)) <= RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES);
    assert(!JSON.stringify(observed).includes('PRIVATE'));
  }
});
