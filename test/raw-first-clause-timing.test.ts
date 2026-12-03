import assert from 'node:assert/strict';
import test from 'node:test';
import { readAnchoredRawTextFirstClauseTiming } from '../src/anchored-published-memory-live-choice-host.ts';
import { processClock } from '../src/passive-time.ts';
import { createOwnedRawTextHttpPort, createRawTextHttpPort, readRawTextFirstClauseTiming,
  readRawTextRequestObservation } from '../src/raw-text-http.ts';
import type { OwnedRawTextPost, RawTextFirstClauseTiming, RawTextPort } from '../src/raw-text-http.ts';

const config = { endpoint:'https://synthetic.invalid/v1/chat/completions', model:'synthetic',
  protocol:'openai-chat-completions' as const };
const input = (requestId:string, signal=new AbortController().signal) => ({
  requestId, signal, messages:[{ role:'user' as const, content:'synthetic private prompt' }],
  validateBeforeSend:() => true,
});
const stream = { kind:'first-clause-v1' as const, onContent(_delta:string) {} };
const event = (delta:Record<string, string | null>, finish:'stop' | null=null) =>
  'data: ' + JSON.stringify({ choices:[{ index:0, delta, finish_reason:finish }] }) + '\n\n';
const done = 'data: [DONE]\n\n';
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; });
  return { promise, resolve };
}
function controlledBody(cancel:() => void | Promise<void> = () => {}) {
  let writer!:ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start(controller) { writer = controller; }, cancel });
  return { writer, response:new Response(body, { headers:{ 'content-type':'text/event-stream' } }),
    write(text:string) { writer.enqueue(Buffer.from(text)); } };
}
function timing(port:RawTextPort, original:Promise<string>):RawTextFirstClauseTiming {
  const snapshot = readRawTextFirstClauseTiming(port, original);
  assert(snapshot);
  assert(Object.isFrozen(snapshot));
  return snapshot;
}

test('native stream timestamps identify accepted content before its callback, DONE, and later natural EOF', async () => {
  const body = controlledBody();
  let gateAt = 0, fetchAt = 0, fetches = 0;
  const port = createRawTextHttpPort(config, { fetch:async () => {
    fetchAt = processClock(); fetches++; return body.response;
  } });
  const delivered:{ delta:string; at:number; snapshot:RawTextFirstClauseTiming }[] = [];
  const beforeCall = processClock();
  const original = port.generate({ ...input('split'),
    validateBeforeSend() { gateAt = processClock(); return true; },
    stream:{ kind:'first-clause-v1', onContent(delta) {
      delivered.push({ delta, at:processClock(), snapshot:timing(port, original) });
    } } });
  let settled = false;
  void original.then(() => { settled = true; }, () => { settled = true; });
  const started = timing(port, original);
  assert.equal(started.requestId, 'split');
  assert(beforeCall <= started.rawCallAtMs && started.rawCallAtMs <= gateAt);
  assert(started.postInvokedAtMs !== null && gateAt <= started.postInvokedAtMs && started.postInvokedAtMs <= fetchAt);
  assert.deepEqual([started.firstSseContentAtMs, started.sseDoneAtMs, started.responseEofAtMs], [null, null, null]);
  assert.equal(readRawTextRequestObservation(port, original), null);

  body.write(event({ role:'assistant' }) + event({ content:'' }) + event({ reasoning:'synthetic reasoning' })
    + event({ reasoning_content:'synthetic thought', content:null }));
  const bytes = Buffer.from(event({ content:'第一' }));
  const split = bytes.indexOf(Buffer.from('第')) + 1;
  body.writer.enqueue(bytes.subarray(0, split));
  await tick();
  assert.equal(timing(port, original).firstSseContentAtMs, null);
  assert.equal(delivered.length, 0);
  const beforeContent = processClock();
  body.writer.enqueue(bytes.subarray(split));
  body.write(event({ content:'句' }));
  await tick();
  assert.deepEqual(delivered.map(item => item.delta), ['第一', '句']);
  const first = delivered[0]!;
  const contentAt = first.snapshot.firstSseContentAtMs;
  assert(contentAt !== null && beforeContent <= contentAt && contentAt <= first.at);
  assert.equal(delivered[1]!.snapshot.firstSseContentAtMs, contentAt);
  assert.equal(first.snapshot.sseDoneAtMs, null);
  body.write(event({}, 'stop'));
  await tick();
  assert.equal(timing(port, original).sseDoneAtMs, null);
  const beforeDone = processClock();
  body.write(done);
  await tick();
  const waiting = timing(port, original);
  assert(waiting.sseDoneAtMs !== null && beforeDone <= waiting.sseDoneAtMs && waiting.sseDoneAtMs <= processClock());
  assert.equal(waiting.responseEofAtMs, null);
  assert.equal(settled, false);
  const beforeEof = processClock();
  body.writer.close();
  assert.equal(await original, '第一句');
  const final = timing(port, original);
  assert(final.responseEofAtMs !== null && beforeEof <= final.responseEofAtMs && final.responseEofAtMs <= processClock());
  assert.deepEqual(final, { ...started, firstSseContentAtMs:contentAt, sseDoneAtMs:waiting.sseDoneAtMs,
    responseEofAtMs:final.responseEofAtMs });
  assert.equal(started.firstSseContentAtMs, null);
  assert.equal(waiting.responseEofAtMs, null);
  assert.deepEqual(Object.keys(final).sort(),
    ['requestId','rawCallAtMs','postInvokedAtMs','firstSseContentAtMs','sseDoneAtMs','responseEofAtMs'].sort());
  assert.equal(readRawTextRequestObservation(port, original), null);
  assert.deepEqual(readAnchoredRawTextFirstClauseTiming(port, original), final);
  assert.equal(fetches, 1);
});

test('owned preparation, actual throwing POST, and a denied gate retain only their own milestones', async () => {
  const prepared = deferred<OwnedRawTextPost>();
  const owner = createOwnedRawTextHttpPort(config, { generation:new AbortController().signal,
    prepare:() => prepared.promise });
  const original = owner.generate({ ...input('owned'), stream });
  const pending = timing(owner, original);
  assert.equal(pending.postInvokedAtMs, null);
  const busy = owner.generate({ ...input('busy'), stream });
  await assert.rejects(busy, /RAW_TEXT_BUSY/);
  assert.equal(readRawTextFirstClauseTiming(owner, busy), null);
  const seenAtPost:RawTextFirstClauseTiming[] = [];
  prepared.resolve(() => {
    seenAtPost.push(timing(owner, original)); throw Error('synthetic post failure');
  });
  await assert.rejects(original, /RAW_TEXT_NETWORK/);
  const posted = timing(owner, original);
  assert(posted.postInvokedAtMs !== null && posted.postInvokedAtMs >= pending.rawCallAtMs);
  assert.deepEqual(seenAtPost, [posted]);
  assert.deepEqual([posted.firstSseContentAtMs, posted.sseDoneAtMs, posted.responseEofAtMs], [null, null, null]);
  assert.equal(pending.postInvokedAtMs, null);

  const plain = createRawTextHttpPort(config, { fetch:async () => { throw Error('unexpected write'); } });
  const denied = plain.generate({ ...input('denied'), stream, validateBeforeSend:() => false });
  await assert.rejects(denied, /RAW_TEXT_SEND_DENIED/);
  const prior = timing(plain, denied);
  assert.deepEqual(prior, { requestId:'denied', rawCallAtMs:prior.rawCallAtMs, postInvokedAtMs:null,
    firstSseContentAtMs:null, sseDoneAtMs:null, responseEofAtMs:null });
  const adopted = denied.catch(() => 'adopted');
  for (const read of [readRawTextFirstClauseTiming, readAnchoredRawTextFirstClauseTiming]) {
    assert.equal(read(plain, adopted), null);
    assert.equal(read(owner, denied), null);
    assert.equal(read({ ...plain }, denied), null);
    assert.equal(read(new Proxy(plain, { get() { throw Error('must not read'); } }), denied), null);
  }
  const nonstream = plain.generate({ ...input('ordinary'), validateBeforeSend:() => false });
  await assert.rejects(nonstream, /RAW_TEXT_SEND_DENIED/);
  assert.equal(readRawTextFirstClauseTiming(plain, nonstream), null);
});

test('early parser failures preserve reached points and distinguish missing DONE from EOF', async () => {
  const content = event({ content:'synthetic' });
  for (const [wire, callbackThrows, sawContent, sawDone, sawEof] of [
    [done, false, false, false, false],
    [event({ role:'user', content:'wrong role' }), false, false, false, false],
    [content, true, true, false, false],
    [content, false, true, false, true],
    [content + event({}, 'stop') + done + done, false, true, true, false],
  ] as const) {
    const port = createRawTextHttpPort(config, { fetch:async () =>
      new Response(wire, { headers:{ 'content-type':'text/event-stream' } }) });
    const original = port.generate({ ...input('parser'), stream:{ kind:'first-clause-v1', onContent() {
      if (callbackThrows) throw Error('synthetic decoder failure');
    } } });
    await assert.rejects(original, /RAW_TEXT_RESPONSE_INVALID/);
    const result = timing(port, original);
    assert.deepEqual([result.firstSseContentAtMs, result.sseDoneAtMs, result.responseEofAtMs]
      .map(value => value !== null), [sawContent, sawDone, sawEof]);
  }
});

test('caller abort and owned generation cancellation do not turn an outstanding read into natural EOF', async () => {
  for (const role of ['caller','generation'] as const) {
    const caller = new AbortController(), generation = new AbortController(), release = deferred<void>();
    let cancellations = 0;
    const body = controlledBody(() => { cancellations++; return release.promise; });
    const port = role === 'caller' ? createRawTextHttpPort(config, { fetch:async () => body.response })
      : createOwnedRawTextHttpPort(config, { generation:generation.signal, prepare:async () => async () => body.response });
    const original = port.generate({ ...input(role, caller.signal), stream });
    body.write(event({ content:'synthetic' }) + event({}, 'stop') + done);
    await tick();
    const waiting = timing(port, original);
    assert.notEqual(waiting.sseDoneAtMs, null);
    let settled = false;
    void original.then(() => { settled = true; }, () => { settled = true; });
    (role === 'caller' ? caller : generation).abort();
    await tick();
    assert.equal(cancellations, 1);
    assert.equal(settled, false);
    assert.deepEqual(timing(port, original), waiting);
    release.resolve();
    await assert.rejects(original, role === 'caller' ? /RAW_TEXT_ABORTED/ : /RAW_TEXT_NETWORK/);
    assert.equal(waiting.responseEofAtMs, null);
    assert.deepEqual(timing(port, original), waiting);
  }
});

for (const source of ['caller', 'owned caller', 'owned generation'] as const) {
  test(`synchronous ${source} abort stops subsequent events already in the same network chunk`, async () => {
    const caller = new AbortController(), generation = new AbortController(), release = deferred<void>();
    let posts = 0, cancellations = 0, settled = false;
    const body = controlledBody(() => { cancellations++; return release.promise; });
    const post = async () => { posts++; return body.response; };
    const port = source === 'caller' ? createRawTextHttpPort(config, { fetch:post })
      : createOwnedRawTextHttpPort(config, { generation:generation.signal, prepare:async () => post });
    const retiring = source === 'owned generation' ? generation : caller;
    const delivered:string[] = [];
    const original = port.generate({ ...input('coalesced', caller.signal), stream:{ kind:'first-clause-v1',
      onContent(delta) { delivered.push(delta); retiring.abort(); } } });
    void original.then(() => { settled = true; }, () => { settled = true; });

    // One enqueue produces one reader chunk, including the events following the revoking callback.
    body.write(event({ content:'first' }) + event({ content:'tail' }) + event({}, 'stop') + done);
    await tick();
    const pending = timing(port, original), settledDuringCancel = settled;
    release.resolve();
    await assert.rejects(original, source === 'owned generation' ? /RAW_TEXT_NETWORK/ : /RAW_TEXT_ABORTED/);

    assert.notEqual(pending.firstSseContentAtMs, null);
    assert.deepEqual({ delivered, sseDoneAtMs:pending.sseDoneAtMs, responseEofAtMs:pending.responseEofAtMs,
      posts, cancellations, settledDuringCancel }, { delivered:['first'], sseDoneAtMs:null, responseEofAtMs:null,
      posts:1, cancellations:1, settledDuringCancel:false });
    assert.deepEqual(timing(port, original), pending);
  });
}
