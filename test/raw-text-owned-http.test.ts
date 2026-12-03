import assert from 'node:assert/strict';
import { randomUUID, X509Certificate } from 'node:crypto';
import { once } from 'node:events';
import { createServer as httpServer, request } from 'node:http';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { createServer as httpsServer } from 'node:https';
import type { AddressInfo } from 'node:net';
import { connect } from 'node:tls';
import test from 'node:test';
import { runInNewContext } from 'node:vm';
import { createOwnedRawTextHttpPort, createRawTextHttpPort } from '../src/raw-text-http.ts';
import type { OwnedRawTextPost, OwnedRawTextTransport, RawTextHttpConfig, RawTextPort } from '../src/raw-text-http.ts';
import { CERT, KEY } from './fixtures/text-instance-launcher-child.ts';

const http:RawTextHttpConfig = { endpoint:'https://localhost:443/answer', model:'test-alias', protocol:'openai-chat-completions', maxTokens:23 };
const message = 'two 字 / 🌒: "quoted"\nnext';
const input = (gate:() => unknown = () => true, signal = new AbortController().signal) => ({
  requestId:randomUUID(), messages:[{ role:'user' as const, content:message }], signal, validateBeforeSend:gate,
});
const json = JSON.stringify({ choices:[{ index:0, finish_reason:'stop', message:{ role:'assistant', content:'synthetic final' } }] });
const reply = () => new Response(json, { headers:{ 'content-type':'application/json' } });
const binding = (prepare:OwnedRawTextTransport['prepare'], generation = new AbortController().signal) => ({ generation, prepare });

// Observe the POST at the receiving socket. Only the generic public test fixture supplies TLS material.
test('owned HTTPS writes the default serializer bytes on the prepared socket; no raw ID on the default route', async t => {
  const received:{ body:Buffer; port:number; method:string; path:string; headers:Record<string,unknown> }[] = [];
  const receive = async (req:IncomingMessage, res:ServerResponse) => {
    const chunks:Buffer[] = []; for await (const chunk of req) chunks.push(Buffer.from(chunk));
    received.push({ body:Buffer.concat(chunks), port:req.socket.remotePort!, method:req.method!, path:req.url!, headers:{ ...req.headers } });
    res.writeHead(200, { 'content-type':'application/json' }); res.end(json);
  };
  const server = httpsServer({ key:KEY, cert:CERT }, receive), ordinary = httpServer(receive);
  const channels = new Map<number,{ bytes:number; closed:Promise<unknown> }>();
  server.on('secureConnection', socket => {
    const channel = { bytes:0, closed:new Promise<void>(resolve => socket.once('close', () => resolve())) }; channels.set(socket.remotePort!, channel);
    socket.on('data', (chunk:Buffer) => { channel.bytes += chunk.length; });
  });
  for (const listener of [server, ordinary]) {
    listener.listen(0, '127.0.0.1'); await once(listener, 'listening');
    t.after(() => { listener.closeAllConnections(); return new Promise<void>(resolve => listener.close(() => resolve())); });
  }
  const port = (server.address() as AddressInfo).port, endpoint = `https://127.0.0.1:${port}/answer`;
  const normalEndpoint = `http://127.0.0.1:${(ordinary.address() as AddressInfo).port}/answer`;
  const originalPin = new X509Certificate(CERT).fingerprint256;
  async function preparedSocket(signal:AbortSignal) {
    const accepted = once(server, 'secureConnection');
    const socket = connect({ host:'127.0.0.1', port, ca:CERT, servername:'localhost' });
    signal.addEventListener('abort', () => socket.destroy(), { once:true });
    await Promise.all([once(socket, 'secureConnect'), accepted]); assert.equal(socket.authorized, true);
    return socket;
  }
  for (const recipe of [undefined, { kind:'nemotron-3.5-vllm-text-v1' as const, thinking:'medium' as const, temperature:0.4, topP:0.91 }]) {
    const config = { ...http, endpoint, ...(recipe && { requestRecipe:recipe }) };
    const order:string[] = []; let ownedBody = '', localPort = 0, fetchWire:RequestInit | undefined, seen = '';
    const first = input(() => { order.push('gate'); first.messages[0]!.content = 'altered after serialization'; first.requestId = randomUUID(); return true; });
    const enrolled = first.requestId;
    // Body-free, request-specific preparation. The HTTP client below receives this exact connected TLSSocket.
    const transport = binding(async function(this:void, route) {
      order.push('prepare'); assert.equal(this, undefined); assert(Object.isFrozen(route));
      assert.deepEqual(Object.keys(route).sort(), ['endpoint','requestId','signal']);
      assert.equal(route.requestId, enrolled); assert.equal(route.endpoint, endpoint);
      const socket = await preparedSocket(route.signal); localPort = socket.localPort!;
      assert.equal(socket.getPeerCertificate().fingerprint256, originalPin);
      return call => {
        order.push('post'); assert(Object.isFrozen(call)); assert(Object.isFrozen(call.headers));
        assert.equal(Reflect.set(call, 'requestId', 'rewritten'), false); assert.equal(Reflect.set(call, 'bodyUtf8', '{}'), false);
        assert.equal(Reflect.set(call.headers, 'x-request-id', enrolled), false);
        assert.equal(call.signal, first.signal); assert.equal(call.endpoint, endpoint); seen = call.requestId; ownedBody = call.bodyUtf8;
        return new Promise<Response>((resolve, reject) => {
          const req = request({ method:'POST', path:'/answer', host:'127.0.0.1', port, headers:{ ...call.headers }, createConnection:() => socket }, res => {
            const data:Buffer[] = [];
            res.on('data', (chunk:Buffer) => data.push(chunk)); res.on('error', reject);
            res.on('end', () => resolve(new Response(Buffer.concat(data), { status:res.statusCode!, headers:{ 'content-type':String(res.headers['content-type']) } })));
          });
          req.on('error', reject); req.end(Buffer.from(call.bodyUtf8, 'utf8'));
        });
      };
    });
    const controlled = createOwnedRawTextHttpPort(config, transport);
    transport.prepare = async () => { throw Error('replaced caller property'); };
    assert.equal(await controlled.generate(first), 'synthetic final');
    const wire = received.at(-1)!;
    const normal = createRawTextHttpPort({ ...config, endpoint:normalEndpoint }, { fetch:(_url, init) => { fetchWire = init; return fetch(_url, init); } });
    assert.equal(await normal.generate({ ...input(), requestId:enrolled }), 'synthetic final');
    const plain = received.at(-1)!;
    const expected = JSON.stringify({ model:'test-alias', stream:false, max_tokens:23, messages:[{ role:'user', content:message }],
      ...(recipe && { temperature:0.4, top_p:0.91, chat_template_kwargs:{ enable_thinking:true, medium_effort:true } }) });
    assert(channels.get(localPort)!.bytes >= wire.body.byteLength);
    assert.equal(wire.port, localPort); assert.equal(wire.path, '/answer'); assert.equal(wire.method, 'POST');
    assert.equal(seen, enrolled); assert.deepEqual(order, ['prepare','gate','post']); assert.equal(ownedBody, expected);
    assert.deepEqual(wire.body, Buffer.from(expected)); assert.deepEqual(plain.body, wire.body); assert.equal(fetchWire?.body, expected);
    assert.deepEqual(fetchWire?.headers, { 'content-type':'application/json', accept:'application/json', 'accept-encoding':'identity' });
    for (const headers of [plain.headers, wire.headers]) assert.equal(JSON.stringify(headers).includes(enrolled), false);
    assert.equal(expected.includes(enrolled), false);
  }
  // Sample the receiving TLS socket after its own close, even for incomplete/non-HTTP plaintext.
  for (const reason of ['deny','retire','wrong-pin']) {
    const owner = new AbortController(); let posts = 0, gates = 0, localPort = 0;
    const enrolledPin = reason === 'wrong-pin' ? originalPin.replace(/^../u, originalPin.startsWith('FF') ? '00' : 'FF') : originalPin;
    const controlled = createOwnedRawTextHttpPort({ ...http, endpoint }, binding(async route => {
      const socket = await preparedSocket(route.signal); localPort = socket.localPort!;
      if (socket.getPeerCertificate().fingerprint256 !== enrolledPin) return null;
      return async call => { posts++; socket.write(call.bodyUtf8); return reply(); };
    }, owner.signal));
    await assert.rejects(controlled.generate(input(() => { gates++; if (reason === 'retire') owner.abort(); return reason === 'retire'; })), /RAW_TEXT_SEND_DENIED/u);
    const channel = channels.get(localPort)!; await channel.closed;
    assert.deepEqual([gates, posts, channel.bytes, received.length], [reason === 'wrong-pin' ? 0 : 1, 0, 0, 4], reason);
  }
});

test('refusal, request abort and retirement before or inside the gate withhold the body', async () => {
  for (const stage of ['denied','request-in-prepare','retired-in-prepare','retired-in-gate','refused-by-owner','expired-before-gate'] as const) {
    const request = new AbortController(), generation = new AbortController(); let writes = 0, gates = 0, current = true;
    let release!:() => void; const ready = new Promise<void>(resolve => { release = resolve; }); let attempt:AbortSignal | undefined;
    const port = createOwnedRawTextHttpPort(http, binding(async route => {
      attempt = route.signal; await ready; return stage === 'refused-by-owner' ? null : async () => { writes++; return reply(); };
    }, generation.signal));
    const result = port.generate(input(() => { gates++; if (stage === 'retired-in-gate') generation.abort(); return stage !== 'denied' && current; }, request.signal));
    assert(attempt); assert.equal(gates, 0);
    if (stage === 'request-in-prepare') request.abort();
    if (stage === 'retired-in-prepare') generation.abort();
    if (stage === 'expired-before-gate') current = false;
    release();
    await assert.rejects(result, stage === 'request-in-prepare' ? /RAW_TEXT_ABORTED/u : /RAW_TEXT_SEND_DENIED/u);
    assert.equal(gates, ['denied','expired-before-gate','retired-in-gate'].includes(stage) ? 1 : 0, stage);
    assert.equal(attempt.aborted, true); assert.equal(writes, 0);
  }
});

test('accessor and proxy authorization cannot invoke traps or write; invalid inputs never reach preparation', async () => {
  let traps = 0, writes = 0, preparations = 0;
  const trap = ():never => { traps++; throw Error('unexpected hook'); };
  const post:OwnedRawTextPost = async () => { writes++; return reply(); };
  const port = createOwnedRawTextHttpPort(http, binding(async () => { preparations++; return post.bind(null); }));
  const props = { get then() { return trap(); } };
  const masked = () => Object.defineProperty(Promise.reject(Error('denied witness')), 'then', { get:trap });
  for (const grant of [props, new Proxy({}, { get:trap, getOwnPropertyDescriptor:trap }), Promise.resolve(true), { allowed:true }]) {
    await assert.rejects(port.generate(input(() => grant)), /RAW_TEXT_SEND_DENIED/u);
  }
  await assert.rejects(port.generate(input(masked)), /RAW_TEXT_SEND_DENIED/u);
  const before = preparations;
  const forged = { ...input(), get requestId():string { return trap(); } };
  await assert.rejects(port.generate(forged), /RAW_TEXT_SHAPE/u);
  await assert.rejects(port.generate({ ...input(), requestId:'bad\nheader' }), /RAW_TEXT_STRING/u);
  assert.throws(() => createOwnedRawTextHttpPort(http, { generation:new AbortController().signal, get prepare() { return trap(); } }), /RAW_TEXT_SHAPE/u);
  assert.throws(() => createOwnedRawTextHttpPort(http, new Proxy(binding(async () => post), { ownKeys:trap })), /RAW_TEXT_SHAPE/u);
  assert.throws(() => createOwnedRawTextHttpPort({ ...http, endpoint:'http://127.0.0.1/' }, binding(async () => post)), /RAW_TEXT_ENDPOINT/u);
  const bad = createOwnedRawTextHttpPort(http, binding((() => props) as never));
  await assert.rejects(bad.generate(input()), /RAW_TEXT_SEND_DENIED/u);
  const badPromise = createOwnedRawTextHttpPort(http, binding(masked as never));
  await assert.rejects(badPromise.generate(input()), /RAW_TEXT_SEND_DENIED/u);
  assert.equal(preparations, before); assert.equal(traps, 0); assert.equal(writes, 0);
});

test('callbacks cannot reenter the same port or redeem a single writer twice after receipt loss', async () => {
  const nested:Promise<unknown>[] = [], order:string[] = []; let port:RawTextPort, writes = 0;
  const reenter = (where:string) => { order.push(where); nested.push(assert.rejects(port.generate(input()), /RAW_TEXT_BUSY/u)); };
  const writer:OwnedRawTextPost = async () => { reenter('write'); writes++; throw Error('private receipt lost'); };
  port = createOwnedRawTextHttpPort(http, binding(async route => {
    reenter('prepare'); route.signal.addEventListener('abort', () => reenter('release'), { once:true }); return writer;
  }));
  await assert.rejects(port.generate(input(() => { reenter('gate'); return true; })), { message:'RAW_TEXT_NETWORK' });
  await assert.rejects(port.generate(input()), /RAW_TEXT_SEND_DENIED/u);
  await Promise.all(nested); assert.equal(writes, 1); assert.deepEqual(order, ['prepare','gate','write','release','prepare','release']);
});

test('a writer with no physical settlement witness closes this controlled port to further sends', async () => {
  for (const outcome of ['throw','thenable'] as const) {
    let writes = 0, reads = 0, prepares = 0;
    const writer = (() => { writes++; if (outcome === 'throw') throw Error('lost'); return { get then() { reads++; throw Error('counterfeit'); } }; }) as unknown as OwnedRawTextPost;
    const port = createOwnedRawTextHttpPort(http, binding(async () => { prepares++; return writer.bind(null); }));
    await assert.rejects(port.generate(input()), { message:'RAW_TEXT_NETWORK' });
    await assert.rejects(port.generate(input()), /RAW_TEXT_SEND_DENIED/u);
    assert.deepEqual([writes, reads, prepares], [1, 0, 1]);
  }
});

test('an invalid envelope or a generation retired while reading cannot produce a final answer', async () => {
  const invalid = new Response(JSON.stringify({ choices:[], backendEvidence:'VERIFIED' }), { headers:{ 'content-type':'application/json' } });
  const malformed = createOwnedRawTextHttpPort(http, binding(async () => async () => invalid));
  await assert.rejects(malformed.generate(input()), /RAW_TEXT_(SHAPE|RESPONSE_INVALID)/u);
  const generation = new AbortController(); let cancel = 0, startRead!:() => void;
  const reading = new Promise<void>(resolve => { startRead = resolve; });
  const late = new Response(new ReadableStream<Uint8Array>({ pull() { startRead(); }, cancel() { cancel++; } }, { highWaterMark:0 }),
    { headers:{ 'content-type':'application/json' } });
  const retired = createOwnedRawTextHttpPort(http, binding(async () => async () => late, generation.signal));
  const result = retired.generate(input()); await reading; generation.abort();
  await assert.rejects(result, { message:'RAW_TEXT_NETWORK' }); assert.equal(cancel, 1);
});

test('a synthetic abort cannot retire a prepared socket or turn a JSON prefix into a final response', async () => {
  for (const path of ['owned','default']) {
    const generation = new AbortController(), caller = new AbortController();
    let readingTail!:() => void, sendTail!:() => void, cancellations = 0, attempt:AbortSignal | undefined;
    const waiting = new Promise<void>(resolve => { readingTail = resolve; });
    let prefix = true;
    const response = new Response(new ReadableStream<Uint8Array>({
      pull(controller) {
        if (prefix) { prefix = false; controller.enqueue(Buffer.from(json)); }
        else { readingTail(); return new Promise<void>(resolve => { sendTail = () => { controller.enqueue(Buffer.from('invalid tail')); controller.close(); resolve(); }; }); }
      }, cancel() { cancellations++; },
    }, { highWaterMark:0 }), { headers:{ 'content-type':'application/json' } });
    const fake = () => { for (const source of [generation, caller]) source.signal.dispatchEvent(new Event('abort')); };
    const port = path === 'default' ? createRawTextHttpPort(http, { fetch:async () => response }) :
      createOwnedRawTextHttpPort(http, binding(async route => { attempt = route.signal; return async () => { assert.equal(route.signal.aborted, false); return response; }; }, generation.signal));
    const result = port.generate(input(() => { fake(); return true; }, caller.signal));
    await waiting; fake(); assert.equal(cancellations, 0); assert.equal(caller.signal.aborted, false); assert.equal(generation.signal.aborted, false);
    if (attempt) assert.equal(attempt.aborted, false);
    sendTail(); await assert.rejects(result, { message:'RAW_TEXT_RESPONSE_INVALID' });
  }
});

test('real abort crosses a propagation stopper and releases preparation or the pending reader', { timeout:3000 }, async () => {
  for (const phase of ['prepare','read']) for (const who of ['caller','generation']) {
    const generation = new AbortController(), caller = new AbortController(), source = who === 'caller' ? caller : generation;
    source.signal.addEventListener('abort', e => e.stopImmediatePropagation());
    let entered!:() => void, writes = 0, cancels = 0, attempt:AbortSignal | undefined;
    const waiting = new Promise<void>(resolve => { entered = resolve; });
    const port = createOwnedRawTextHttpPort(http, binding(async route => {
      attempt = route.signal;
      if (phase === 'prepare') { entered(); await once(attempt, 'abort'); return null; }
      return async () => { writes++; return new Response(new ReadableStream<Uint8Array>({ pull() { entered(); }, cancel() { cancels++; } }, { highWaterMark:0 }),
        { headers:{ 'content-type':'application/json' } }); };
    }, generation.signal));
    const result = port.generate(input(() => true, caller.signal)); await waiting;
    source.signal.dispatchEvent(new Event('abort')); assert.equal(attempt!.aborted, false); source.abort();
    await assert.rejects(result, { message:who === 'caller' ? 'RAW_TEXT_ABORTED' : phase === 'prepare' ? 'RAW_TEXT_SEND_DENIED' : 'RAW_TEXT_NETWORK' });
    assert.equal(attempt!.aborted, true); assert.deepEqual([writes, cancels], phase === 'prepare' ? [0, 0] : [1, 1]);
  }
});

test('ordinary rejected Promise subclasses are observed but never authorize or witness a write', async () => {
  class Sub<T> extends Promise<T> {}
  let writes = 0;
  const refused = () => Sub.reject(Error('discarded rejection'));
  const legacy = createRawTextHttpPort(http, { fetch:async () => { writes++; return reply(); } });
  await assert.rejects(legacy.generate(input(refused)), /RAW_TEXT_SEND_DENIED/u);
  const invalidPreparation = createOwnedRawTextHttpPort(http, binding(refused));
  await assert.rejects(invalidPreparation.generate(input()), /RAW_TEXT_SEND_DENIED/u);
  const invalidWriter = createOwnedRawTextHttpPort(http, binding(async () => () => { writes++; return refused(); }));
  await assert.rejects(invalidWriter.generate(input()), /RAW_TEXT_NETWORK/u);
  await assert.rejects(invalidWriter.generate(input()), /RAW_TEXT_SEND_DENIED/u);
  await new Promise<void>(resolve => setImmediate(resolve)); assert.equal(writes, 1);
});

test('rejecting an exotic promise observes its rejection without touching constructor/species hooks', async () => {
  let hooks = 0, writes = 0;
  const trap = ():never => { hooks++; throw Error('unexpected authorization hook'); };
  class WithSpecies<T> extends Promise<T> { static override get [Symbol.species]():PromiseConstructor { return trap(); } }
  const port = createOwnedRawTextHttpPort(http, binding(async () => async () => { writes++; return reply(); }));
  const exotic = () => WithSpecies.reject(Error('denied subclass'));
  await assert.rejects(port.generate(input(exotic)), /RAW_TEXT_SEND_DENIED/u);
  const hidden = Object.defineProperty(Promise.reject(Error('denied constructor')), 'constructor', { configurable:true, get:trap });
  const original = Object.getOwnPropertyDescriptor(hidden, 'constructor');
  await assert.rejects(port.generate(input(() => hidden)), /RAW_TEXT_SEND_DENIED/u);
  assert.deepEqual(Object.getOwnPropertyDescriptor(hidden, 'constructor'), original);
  await new Promise<void>(resolve => setImmediate(resolve)); assert.deepEqual([hooks, writes], [0, 0]);
});

test('a composite source getter cannot run between final admission and the first controlled write', async () => {
  for (const revoke of [false, true]) {
    const caller = new AbortController(), source = new AbortController();
    const generation = AbortSignal.any([source.signal]);
    let window = false, getterInWindow = 0, posts = 0, abortedAtEntry:boolean | undefined;
    Object.defineProperty(source.signal, 'aborted', { configurable:true, get() {
      if (window) { getterInWindow++; caller.abort(); }
      return false;
    } });
    const port = createOwnedRawTextHttpPort(http, binding(async () => async () => {
      abortedAtEntry = caller.signal.aborted; posts++; window = false; return reply();
    }, generation));
    const result = port.generate(input(() => { if (revoke) caller.abort(); window = true; return true; }, caller.signal));
    if (revoke) { await assert.rejects(result, { message:'RAW_TEXT_ABORTED' }); assert.equal(posts, 0); }
    else { assert.equal(await result, 'synthetic final'); assert.equal(posts, 1); assert.equal(abortedAtEntry, false); }
    assert.equal(getterInWindow, 0);
  }
});

test('frozen negative witnesses never invoke a caller constructor; native foreign rejections are observed', async () => {
  let constructs = 0, writes = 0;
  class Selected<T> extends Promise<T> {
    constructor(executor:ConstructorParameters<typeof Promise<T>>[0]) { super(executor); constructs++; }
  }
  const selected = Object.freeze(Selected.resolve(false)), before = constructs;
  const foreign:unknown = runInNewContext("Object.freeze(Promise.reject(Error('synthetic foreign refusal')))");
  const port = createOwnedRawTextHttpPort(http, binding(async () => async () => { writes++; return reply(); }));
  for (const grant of [selected, foreign]) await assert.rejects(port.generate(input(() => grant)), /RAW_TEXT_SEND_DENIED/u);
  await new Promise<void>(resolve => setImmediate(resolve)); assert.deepEqual([constructs, writes], [before, 0]);
});

test('classifying an in-gate retirement reads no caller getter and exposes only the stable refusal', async () => {
  const underlying = new AbortController(), generation = new AbortController();
  const caller = AbortSignal.any([underlying.signal]); let armed = false, reads = 0, writes = 0;
  Object.defineProperty(underlying.signal, 'aborted', { get() {
    if (armed) { reads++; throw Error('private synthetic marker'); } return false;
  } });
  const port = createOwnedRawTextHttpPort(http, binding(async () => async () => { writes++; return reply(); }, generation.signal));
  await assert.rejects(port.generate(input(() => { generation.abort(); armed = true; return true; }, caller)), { message:'RAW_TEXT_SEND_DENIED' });
  assert.deepEqual([reads, writes], [0, 0]);
});
