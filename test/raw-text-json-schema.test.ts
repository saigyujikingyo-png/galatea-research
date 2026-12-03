import assert from 'node:assert/strict';
import { createHash, X509Certificate } from 'node:crypto';
import { once } from 'node:events';
import { createServer, request } from 'node:http';
import { createServer as createTlsServer } from 'node:https';
import type { AddressInfo } from 'node:net';
import { connect } from 'node:tls';
import test from 'node:test';
import {
  captureRawTextJsonSchemaFormat, createOwnedRawTextHttpPort, createRawTextHttpPortWithDiagnostics,
  RAW_TEXT_HTTP_LIMITS, readRawTextRequestObservation, serializeRawTextRequest,
} from '../src/raw-text-http.ts';
import type { OwnedRawTextPost, RawTextJsonSchemaFormat, RawTextPort, RawTextRequestRecipe } from '../src/raw-text-http.ts';
import { CERT, KEY } from './fixtures/text-instance-launcher-child.ts';

// Only fresh synthetic loopback HTTP/TLS. No provider, model or old once artifacts.
const FINAL = '{"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"synthetic final"}}]}';
const LEGACY = '{"model":"synthetic-schema","stream":false,"max_tokens":128,"messages":[{"role":"user","content":"synthetic prompt"}]}';
const RECIPE_WIRE = '{"model":"synthetic-schema","stream":false,"max_tokens":128,"messages":[{"role":"user","content":"synthetic prompt"}],"temperature":0.6,"top_p":0.95,"chat_template_kwargs":{"enable_thinking":true,"medium_effort":true}}';
const recipe:RawTextRequestRecipe = { kind:'nemotron-3.5-vllm-text-v1', thinking:'medium', temperature:0.6, topP:0.95 };
const sha = (text:string) => createHash('sha256').update(text, 'utf8').digest('hex');
type Input = Parameters<RawTextPort['generate']>[0];
const input = ():Input => ({ requestId:'synthetic-request', messages:[{ role:'user', content:'synthetic prompt' }],
  signal:new AbortController().signal, validateBeforeSend:() => true });
const format = ():RawTextJsonSchemaFormat => ({ type:'json_schema', json_schema:{ name:'synthetic_schema', strict:true,
  schema:{ type:'object', properties:{ pageId:{ const:'page-1' } }, required:['pageId'], additionalProperties:false } } });
function observed(port:RawTextPort, raw:Promise<string>) {
  const snapshot = readRawTextRequestObservation(port, raw); assert(snapshot); return snapshot;
}
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve=yes; });
  return { promise, resolve };
}
async function loopback(status=200) {
  const bodies:string[] = [];
  const server = createServer(async (req, res) => {
    const chunks:Buffer[] = []; for await (const chunk of req) chunks.push(Buffer.from(chunk));
    bodies.push(Buffer.concat(chunks).toString('utf8'));
    res.writeHead(status, { 'content-type':'application/json' }); res.end(status === 200 ? FINAL : '{"error":"synthetic schema rejection"}');
  });
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  return { bodies, endpoint:`http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/chat/completions`,
    close:() => { server.closeAllConnections(); return new Promise<void>(resolve => server.close(() => resolve())); } };
}

test('default native HTTP bytes and recipe bytes remain exact and agree with the pure serializer', async t => {
  const server = await loopback(); t.after(server.close);
  for (const requestRecipe of [undefined, recipe]) {
    const optional = requestRecipe === undefined ? {} : { requestRecipe };
    const port = createRawTextHttpPortWithDiagnostics({ endpoint:server.endpoint, protocol:'openai-chat-completions',
      model:'synthetic-schema', maxTokens:128, ...optional }).port;
    const call = input(), raw = port.generate(call), expected = requestRecipe === undefined ? LEGACY : RECIPE_WIRE;
    assert(Object.isFrozen(raw)); assert.equal(await raw, 'synthetic final');
    assert.equal(server.bodies.at(-1), expected);
    assert.equal(serializeRawTextRequest({ model:'synthetic-schema', messages:call.messages, maxTokens:128, ...optional }), expected);
    assert.equal(observed(port, raw).actualBodyUtf8, expected);
    assert.equal(observed(port, raw).actualBodyUtf8Sha256, sha(expected));
    assert.equal(observed(port, raw).postInvocationCount, 1);
    assert.equal(observed(port, raw).settlement, 'OBSERVED');
    assert.equal(readRawTextRequestObservation(port, raw.then(value => value)), null);
  }
  assert.equal(server.bodies.length, 2);
});

test('native response_format appends exact JSON with escaped IDs and preserves schema keywords', async t => {
  const server = await loopback(); t.after(server.close);
  const responseFormat:RawTextJsonSchemaFormat = { type:'json_schema', json_schema:{ name:'synthetic_schema', strict:true,
    schema:{ type:'object', properties:{ pageId:{ const:'page/"字"\\1\n🌒' } }, required:['pageId'],
      additionalProperties:false, 'x-server-keyword':{ fraction:0.125, unspecified:null, empty:'', control:'\u0000' } } } };
  const expected = String.raw`{"model":"synthetic-schema","stream":false,"max_tokens":128,"messages":[{"role":"user","content":"synthetic prompt"}],"response_format":{"type":"json_schema","json_schema":{"name":"synthetic_schema","strict":true,"schema":{"type":"object","properties":{"pageId":{"const":"page/\"字\"\\1\n🌒"}},"required":["pageId"],"additionalProperties":false,"x-server-keyword":{"fraction":0.125,"unspecified":null,"empty":"","control":"\u0000"}}}}}`;
  const port = createRawTextHttpPortWithDiagnostics({ endpoint:server.endpoint, protocol:'openai-chat-completions', model:'synthetic-schema', maxTokens:128 }).port;
  const call = { ...input(), responseFormat }, raw = port.generate(call);
  assert.equal(await raw, 'synthetic final');
  assert.equal(server.bodies[0], expected);
  assert.equal(serializeRawTextRequest({ model:'synthetic-schema', messages:call.messages, maxTokens:128, responseFormat }), expected);
  const snapshot = observed(port, raw);
  assert.equal(snapshot.actualBodyUtf8, expected); assert.equal(snapshot.actualBodyUtf8Bytes, Buffer.byteLength(expected));
  assert.equal(snapshot.actualBodyUtf8Sha256, sha(expected)); assert.equal(snapshot.responseBodySha256, sha(FINAL));
});

test('capture owns and deeply freezes JSON values without sorting keys or confusing special property names', () => {
  const schema = JSON.parse('{"z":0.25,"__proto__":{"type":"string"},"a":[null,false,""]}') as Record<string,unknown>;
  const candidate = { type:'json_schema', json_schema:{ name:'capture', strict:true, schema } };
  const owned = captureRawTextJsonSchemaFormat(candidate), original = JSON.stringify(owned);
  assert.deepEqual(Object.keys(owned.json_schema.schema), ['z','__proto__','a']);
  assert.equal(Object.getPrototypeOf(owned.json_schema.schema), null);
  assert(Object.isFrozen(owned)); assert(Object.isFrozen(owned.json_schema)); assert(Object.isFrozen(owned.json_schema.schema));
  assert(Object.isFrozen(owned.json_schema.schema.a)); assert(Object.isFrozen(owned.json_schema.schema.__proto__));
  schema.z = 8; (schema.a as unknown[]).push('mutated'); candidate.json_schema.name = 'mutated';
  assert.equal(JSON.stringify(owned), original);
  assert.equal(Reflect.set(owned.json_schema.schema, 'z', 8), false);
});

test('non-JSON, accessors, proxies, cycles and invalid envelopes reject before a native POST without executing hooks', async t => {
  const server = await loopback(); t.after(server.close); let hooks=0, gates=0;
  const trap = ():never => { hooks++; throw Error('must not execute'); };
  const accessor = Object.defineProperty({}, 'type', { enumerable:true, get:trap });
  const cycle:Record<string,unknown> = {}; cycle.self=cycle;
  const hidden = Object.defineProperty({}, 'hidden', { value:1 });
  const sparse = new Array(1), extraArray = Object.assign([1], { extra:true });
  const proxy = new Proxy({}, { ownKeys:trap, getPrototypeOf:trap, get:trap });
  const revoked = Proxy.revocable({}, {}); revoked.revoke();
  const badSchemas:unknown[] = [null, [], accessor, proxy, revoked.proxy, cycle, hidden,
    { value:undefined }, { value:NaN }, { value:Infinity }, { value:1n }, { value:trap }, { value:'\ud800' },
    { toJSON:trap }, { value:new Date(0) }, { value:sparse }, { value:extraArray }, { [Symbol('extra')]:1 }];
  const badFormats:unknown[] = badSchemas.map(schema => ({ type:'json_schema', json_schema:{ name:'invalid', strict:true, schema } }));
  badFormats.push(undefined, { ...format(), extra:true }, { type:'json_schema', json_schema:{ name:'invalid', strict:false, schema:{} } });
  const port = createRawTextHttpPortWithDiagnostics({ endpoint:server.endpoint, protocol:'openai-chat-completions', model:'synthetic-schema' }).port;
  for (const bad of badFormats) {
    const raw = port.generate({ ...input(), responseFormat:bad as RawTextJsonSchemaFormat, validateBeforeSend:() => { gates++; return true; } });
    await assert.rejects(raw, /RAW_TEXT_(?:RESPONSE_FORMAT|SHAPE)/u);
    const snapshot = observed(port, raw);
    assert.equal(snapshot.postInvocationCount, 0); assert.equal(snapshot.sendGate, 'NOT_REACHED');
    assert.equal(snapshot.actualBodyUtf8, null); assert.equal(snapshot.settlement, 'OBSERVED');
  }
  assert.deepEqual(server.bodies, []); assert.equal(hooks, 0); assert.equal(gates, 0);
});

test('schema capture is bounded by container depth, value count and escaped UTF-8 bytes', () => {
  const wrap = (schema:unknown) => ({ type:'json_schema', json_schema:{ name:'bounded', strict:true, schema } });
  let schema:unknown = {};
  for (let index=0; index<31; index++) schema={ nested:schema };
  assert.doesNotThrow(() => captureRawTextJsonSchemaFormat(wrap(schema)));
  assert.throws(() => captureRawTextJsonSchemaFormat(wrap({ nested:schema })), /RAW_TEXT_RESPONSE_FORMAT/u);
  assert.throws(() => captureRawTextJsonSchemaFormat(wrap({ values:new Array(16384).fill(null) })), /RAW_TEXT_RESPONSE_FORMAT/u);
  assert.throws(() => captureRawTextJsonSchemaFormat(wrap({ description:'\u0000'.repeat(22000) })), /RAW_TEXT_REQUEST_TOO_LARGE/u);
  assert.throws(() => captureRawTextJsonSchemaFormat(wrap({ description:'字'.repeat(45000) })), /RAW_TEXT_REQUEST_TOO_LARGE/u);
  assert.throws(() => captureRawTextJsonSchemaFormat(wrap({ description:'x'.repeat(RAW_TEXT_HTTP_LIMITS.requestBytes+1) })), /RAW_TEXT_REQUEST_TOO_LARGE/u);
});

test('schema and attenuated effort share exact body accounting and cannot raise the original call caps', async t => {
  const server = await loopback(); t.after(server.close);
  const responseFormat = format(), call = { ...input(), responseFormat, effort:{ maxTokens:32, thinking:'off' as const } };
  const expected = serializeRawTextRequest({ model:'synthetic-schema', messages:call.messages, maxTokens:32,
    requestRecipe:{ ...recipe, thinking:'off' }, responseFormat });
  const config = { endpoint:server.endpoint, protocol:'openai-chat-completions' as const, model:'synthetic-schema',
    maxTokens:128, requestRecipe:recipe, maxRequestBytes:Buffer.byteLength(expected) };
  const port = createRawTextHttpPortWithDiagnostics(config).port, raw = port.generate(call);
  assert.equal(await raw, 'synthetic final'); assert.equal(server.bodies[0], expected);
  assert.equal(observed(port, raw).actualMaxTokens, 32);
  assert.equal(observed(port, raw).actualBodyUtf8Bytes, config.maxRequestBytes);
  assert.equal(JSON.parse(expected).chat_template_kwargs.enable_thinking, false);
  for (const effort of [{ maxTokens:129 }, { maxTokens:32, thinking:'high' as const }]) {
    const denied = port.generate({ ...input(), responseFormat, effort });
    await assert.rejects(denied, /RAW_TEXT_(?:LIMIT|REQUEST_RECIPE)/u);
    assert.equal(observed(port, denied).postInvocationCount, 0);
  }
  const small = createRawTextHttpPortWithDiagnostics({ ...config, maxRequestBytes:config.maxRequestBytes-1 }).port;
  const denied = small.generate(call); await assert.rejects(denied, /RAW_TEXT_REQUEST_TOO_LARGE/u);
  assert.equal(observed(small, denied).postInvocationCount, 0); assert.equal(observed(small, denied).sendGate, 'NOT_REACHED');
  assert.equal(server.bodies.length, 1);
  // The same original cap still admits a request with no schema.
  assert.equal(await small.generate({ ...input(), effort:{ maxTokens:32, thinking:'off' } }), 'synthetic final');
  assert.equal(server.bodies.length, 2);
});

test('schema cannot bypass the final gate, and HTTP 400 settles one original request with no automatic retry', async t => {
  const server = await loopback(400); t.after(server.close);
  const port = createRawTextHttpPortWithDiagnostics({ endpoint:server.endpoint, protocol:'openai-chat-completions',
    model:'synthetic-schema', maxTokens:128 }).port;
  const denied = port.generate({ ...input(), responseFormat:format(), validateBeforeSend:() => false });
  await assert.rejects(denied, /RAW_TEXT_SEND_DENIED/u);
  assert.equal(observed(port, denied).sendGate, 'REJECTED'); assert.equal(observed(port, denied).postInvocationCount, 0);
  assert.equal(server.bodies.length, 0);
  const raw = port.generate({ ...input(), responseFormat:format() });
  await assert.rejects(raw, /RAW_TEXT_HTTP_STATUS/u);
  const snapshot = observed(port, raw);
  assert.equal(server.bodies.length, 1); assert.equal(snapshot.postInvocationCount, 1);
  assert.equal(snapshot.settlement, 'OBSERVED'); assert.equal(snapshot.diagnostic?.settled, true);
  assert.equal(snapshot.diagnostic?.httpStatus, 400); assert.equal(snapshot.diagnostic?.cancelState, 'FULFILLED');
  assert.equal(snapshot.returnedContentUtf8Sha256, null); assert.equal(snapshot.diagnostic?.eofObserved, false);
  await assert.rejects(raw, /RAW_TEXT_HTTP_STATUS/u); assert.equal(server.bodies.length, 1);
});

test('owned TLS captures schema/messages/effort before preparation awaits and keeps the writer once-only after HTTP 400', async t => {
  const bodies:string[] = [];
  const server = createTlsServer({ key:KEY, cert:CERT }, async (req, res) => {
    const chunks:Buffer[] = []; for await (const chunk of req) chunks.push(Buffer.from(chunk));
    bodies.push(Buffer.concat(chunks).toString('utf8')); res.writeHead(400, { 'content-type':'application/json' }); res.end('{}');
  });
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  t.after(() => { server.closeAllConnections(); return new Promise<void>(resolve => server.close(() => resolve())); });
  const portNumber = (server.address() as AddressInfo).port, endpoint = `https://127.0.0.1:${portNumber}/v1/chat/completions`;
  const ready = deferred<void>(), release = deferred<void>(); let writer:OwnedRawTextPost | undefined, posts=0, gates=0, prepares=0;
  const responseFormat = { type:'json_schema' as const, json_schema:{ name:'mutable', strict:true as const,
    schema:{ type:'object', properties:{ pageId:{ const:'page/"one"' } }, required:['pageId'] } } };
  const call = { ...input(), messages:[{ role:'user' as const, content:'original prompt' }], responseFormat,
    effort:{ maxTokens:16, thinking:'off' as 'off' | 'medium' }, validateBeforeSend:() => { gates++; return true; } };
  const expected = serializeRawTextRequest({ model:'synthetic-schema', messages:call.messages, maxTokens:16,
    requestRecipe:{ ...recipe, thinking:'off' }, responseFormat });
  const port = createOwnedRawTextHttpPort({ endpoint, model:'synthetic-schema', protocol:'openai-chat-completions',
    maxTokens:128, requestRecipe:recipe }, { generation:new AbortController().signal, prepare:async route => {
    prepares++; if (writer !== undefined) return writer;
    const socket = connect({ host:'127.0.0.1', port:portNumber, ca:CERT, servername:'localhost' });
    route.signal.addEventListener('abort', () => socket.destroy(), { once:true });
    await once(socket, 'secureConnect'); assert.equal(socket.authorized, true);
    assert.equal(socket.getPeerCertificate().fingerprint256, new X509Certificate(CERT).fingerprint256);
    ready.resolve(); await release.promise;
    writer = owned => {
      posts++;
      return new Promise<Response>((resolve, reject) => {
        const req = request({ method:'POST', path:'/v1/chat/completions', host:'127.0.0.1', port:portNumber,
          headers:{ ...owned.headers }, createConnection:() => socket }, res => {
          const chunks:Buffer[] = [];
          res.on('data', (chunk:Buffer) => chunks.push(chunk)); res.on('error', reject);
          res.on('end', () => resolve(new Response(Buffer.concat(chunks), { status:res.statusCode!, headers:{ 'content-type':'application/json' } })));
        });
        req.on('error', reject); req.end(owned.bodyUtf8);
      });
    };
    return writer;
  } });
  const raw = port.generate(call); assert(Object.isFrozen(raw));
  await ready.promise;
  responseFormat.json_schema.name = 'changed'; responseFormat.json_schema.schema.properties.pageId.const = 'page-999';
  responseFormat.json_schema.schema.required.push('extra'); call.messages[0]!.content = 'changed prompt';
  call.effort.maxTokens = 128; call.effort.thinking = 'medium';
  release.resolve(); await assert.rejects(raw, /RAW_TEXT_HTTP_STATUS/u);
  assert.deepEqual(bodies, [expected]); assert.deepEqual([prepares,gates,posts], [1,1,1]);
  await assert.rejects(port.generate({ ...input(), responseFormat:format() }), /RAW_TEXT_SEND_DENIED/u);
  assert.deepEqual(bodies, [expected]); assert.deepEqual([prepares,gates,posts], [2,1,1]);
});
