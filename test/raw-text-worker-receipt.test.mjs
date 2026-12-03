import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { createHash, generateKeyPairSync, randomUUID, sign, X509Certificate } from 'node:crypto';
import { once } from 'node:events';
import { request } from 'node:http';
import { createServer } from 'node:https';
import { connect } from 'node:tls';
import test from 'node:test';
import { createOwnedRawTextHttpPort, createWorkerReceiptedRawTextHttpPort } from '../src/raw-text-http.ts';
import { CERT, KEY } from './fixtures/text-instance-launcher-child.ts';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const bodyText = 'synthetic body 字 / 🌒: "quoted"\nnext';
const input = (validateBeforeSend = () => true, requestId = randomUUID()) => ({
  requestId, messages:[{ role:'user', content:bodyText }], signal:new AbortController().signal, validateBeforeSend,
});
const limits = { timeout:15_000 };

async function worker(t, name) {
  const child = fork(new URL('./fixtures/raw-text-receipt-worker.mjs', import.meta.url), [name], {
    stdio:['ignore','ignore','ignore','ipc'], windowsHide:true,
    env:{ SystemRoot:process.env.SystemRoot ?? '', NODE_NO_WARNINGS:'1' },
  });
  t.after(async () => {
    if (child.exitCode !== null || child.signalCode !== null) return;
    const exited = once(child, 'exit');
    child.kill();
    await exited;
  });
  const [ready] = await once(child, 'message');
  assert.equal(ready.ready, true);
  assert.equal(ready.pid, child.pid);
  let next = 0;
  const pending = new Map();
  child.on('message', msg => {
    const cb = pending.get(msg.id);
    if (cb) { pending.delete(msg.id); cb.resolve(msg); }
  });
  child.on('exit', () => {
    for (const cb of pending.values()) cb.reject(Error('fixture worker exited'));
    pending.clear();
  });
  return { ...ready, call(message) {
    return new Promise((resolve, reject) => {
      const id = ++next;
      const timer = setTimeout(() => { pending.delete(id); reject(Error('fixture worker timeout')); }, 5000);
      pending.set(id, { resolve:v => { clearTimeout(timer); resolve(v); }, reject:e => { clearTimeout(timer); reject(e); } });
      child.send({ ...message, id }, error => {
        if (error) { pending.delete(id); clearTimeout(timer); reject(error); }
      });
    });
  } };
}

async function fixture(t) {
  // Separate real OS processes, separately generated keys, one unchanged TLS listener.
  const workers = await Promise.all([worker(t, 'A'), worker(t, 'B')]);
  assert.notEqual(workers[0].pid, workers[1].pid);
  assert.notEqual(workers[0].pid, process.pid);
  assert.notEqual(workers[1].pid, process.pid);
  assert.notEqual(workers[0].keyId, workers[1].keyId);
  const proxyKey = generateKeyPairSync('ed25519').privateKey;
  const wire = [], sockets = new Set();
  const state = { selected:0, mode:'normal', last:null, error:null, prepared:0, posts:0, gateCalls:0, tls:[] };
  let endpoint;
  const server = createServer({ key:KEY, cert:CERT }, (req, res) => {
    void (async () => {
      const chunks = [];
      for await (const chunk of req) chunks.push(Buffer.from(chunk));
      const bodyUtf8 = Buffer.concat(chunks).toString('utf8');
      const headers = { ...req.headers }, mode = state.mode, selected = state.selected;
      wire.push({ bodyUtf8, headers, socketPort:req.socket.remotePort, selected, mode });
      let reply;
      if (mode === 'replay') {
        assert(state.last);
        reply = { ...state.last };
      } else if (mode === 'proxy-signs') {
        const response = JSON.stringify({ choices:[{ index:0, finish_reason:'stop', message:{ role:'assistant', content:'proxy claim' } }] });
        const tuple = ['galatea-raw-text-worker-completed-v1', 'POST', endpoint,
          headers['x-galatea-worker-key-id'], headers['x-galatea-request-ref'], headers['x-galatea-request-nonce'],
          hash(Buffer.from(bodyUtf8)), 200, hash(Buffer.from(response))];
        reply = { status:200, bodyUtf8:response, signature:sign(null, Buffer.from(JSON.stringify(tuple)), proxyKey).toString('base64url') };
      } else {
        if (mode === 'rotate-and-rewrite') headers['x-galatea-worker-key-id'] = workers[selected].keyId;
        if (mode === 'alter-request-ref') headers['x-galatea-request-ref'] = hash('different logical request');
        if (mode === 'alter-nonce') headers['x-galatea-request-nonce'] = 'A'.repeat(43);
        reply = await workers[selected].call({ action:'complete', headers,
          bodyUtf8:mode === 'alter-request-bytes' ? `${bodyUtf8} ` : bodyUtf8,
          finalMode:mode === 'invalid-final' ? 'invalid' : 'normal' });
        if (mode === 'normal') state.last = { ...reply };
      }
      if (mode === 'lose-reply') { res.destroy(); return; }
      if (mode === 'alter-response-bytes') reply = { ...reply, bodyUtf8:reply.bodyUtf8.replace('synthetic worker A', 'proxy replaced final') };
      const responseHeaders = { 'content-type':'application/json', 'content-length':String(Buffer.byteLength(reply.bodyUtf8)) };
      if (reply.signature && mode !== 'missing-receipt') responseHeaders['x-galatea-worker-receipt'] = reply.signature;
      res.writeHead(reply.status, responseHeaders);
      res.end(reply.bodyUtf8);
    })().catch(error => { state.error = error; res.destroy(); });
  });
  server.on('connection', socket => { sockets.add(socket); socket.on('close', () => sockets.delete(socket)); });
  t.after(async () => {
    for (const socket of sockets) socket.destroy();
    await new Promise(resolve => server.close(resolve));
    assert.equal(state.error, null);
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const port = server.address().port;
  endpoint = `https://127.0.0.1:${port}/answer`;
  await Promise.all(workers.map(w => w.call({ action:'configure', audience:endpoint })));
  const generation = new AbortController();
  const transport = { generation:generation.signal, async prepare(route) {
    state.prepared++;
    assert.deepEqual(Object.keys(route).sort(), ['endpoint','requestId','signal']);
    assert.equal(route.endpoint, endpoint);
    const socket = connect({ host:'127.0.0.1', port, ca:CERT, servername:'localhost' });
    route.signal.addEventListener('abort', () => socket.destroy(), { once:true });
    await once(socket, 'secureConnect');
    assert.equal(socket.authorized, true);
    const fingerprint = socket.getPeerCertificate().fingerprint256;
    assert.equal(fingerprint, new X509Certificate(CERT).fingerprint256);
    state.tls.push({ fingerprint, localPort:socket.localPort });
    return call => {
      state.posts++;
      assert.equal(call.endpoint, endpoint);
      assert.equal(call.requestId, route.requestId);
      return new Promise((resolve, reject) => {
        const req = request({ method:'POST', host:'127.0.0.1', port, path:'/answer',
          headers:{ ...call.headers }, createConnection:() => socket }, res => {
          const chunks = [];
          res.on('data', chunk => chunks.push(Buffer.from(chunk)));
          res.on('error', reject);
          res.on('end', () => {
            const headers = {};
            for (const [k, v] of Object.entries(res.headers)) if (v !== undefined) headers[k] = Array.isArray(v) ? v.join(', ') : v;
            resolve(new Response(Buffer.concat(chunks), { status:res.statusCode, headers }));
          });
        });
        req.on('error', reject);
        req.end(Buffer.from(call.bodyUtf8, 'utf8'));
      });
    };
  } };
  const config = { endpoint, model:'synthetic-alias', protocol:'openai-chat-completions', maxTokens:23 };
  return { workers, state, wire, generation, transport, config,
    port:index => createWorkerReceiptedRawTextHttpPort(config, transport, workers[index].publicKeySpki),
    stats:() => Promise.all(workers.map(w => w.call({ action:'stats' }))),
  };
}

function expectedBody() {
  return JSON.stringify({ model:'synthetic-alias', stream:false, max_tokens:23, messages:[{ role:'user', content:bodyText }] });
}

test('counterexample: one pinned proxy connection does not identify a worker; legacy final remains unverified', limits, async t => {
  const f = await fixture(t);
  const port = createOwnedRawTextHttpPort(f.config, f.transport);
  assert.equal(await port.generate(input(() => { f.state.selected = 1; return true; })), 'synthetic worker B');
  assert.equal(f.wire[0].socketPort, f.state.tls[0].localPort);
  assert.equal(f.wire[0].bodyUtf8, expectedBody());
  assert.deepEqual((await f.stats()).map(s => s.accepted), [0,1]);
  assert.equal(f.state.posts, 1);
  for (const h of Object.keys(f.wire[0].headers)) assert(!h.startsWith('x-galatea-'));
});

test('enrolled worker signs its own received and completed bytes through the same proxy', limits, async t => {
  const f = await fixture(t), i = input();
  assert.equal(await f.port(0).generate(i), 'synthetic worker A');
  assert.equal(f.wire[0].bodyUtf8, expectedBody());
  assert.equal(f.wire[0].socketPort, f.state.tls[0].localPort);
  assert.equal(f.wire[0].headers['x-galatea-request-ref'], hash(i.requestId));
  assert.equal(f.wire[0].headers['x-galatea-worker-key-id'], f.workers[0].keyId);
  assert.equal(JSON.stringify(f.wire[0]).includes(i.requestId), false);
  assert.deepEqual((await f.stats()).map(s => s.accepted), [1,0]);
  assert.deepEqual([f.state.prepared, f.state.posts, f.wire.length], [1,1,1]);
});

test('rotation after TLS preparation cannot substitute worker B for enrolled A; new B enrollment uses a new request', limits, async t => {
  const f = await fixture(t), a = f.port(0), old = input(() => {
    f.state.selected = 1; f.state.mode = 'rotate-and-rewrite'; return true;
  });
  await assert.rejects(a.generate(old), /^CoreError: RAW_TEXT_WORKER_RECEIPT_UNKNOWN$/u);
  assert.deepEqual((await f.stats()).map(s => s.accepted), [0,1]);
  f.state.mode = 'normal';
  const next = input(); assert.notEqual(next.requestId, old.requestId);
  assert.equal(await f.port(1).generate(next), 'synthetic worker B');
  assert.deepEqual((await f.stats()).map(s => s.accepted), [0,2]);
  assert.equal(f.state.tls[0].fingerprint, f.state.tls[1].fingerprint);
  assert.equal(f.state.posts, 2);
  assert.equal(f.wire[0].socketPort, f.state.tls[0].localPort);
  assert.notEqual(f.wire[0].headers['x-galatea-request-ref'], f.wire[1].headers['x-galatea-request-ref']);
});

test('a conforming replacement worker refuses another generation before synthetic processing', limits, async t => {
  const f = await fixture(t);
  await assert.rejects(f.port(0).generate(input(() => { f.state.selected = 1; return true; })), /RAW_TEXT_HTTP_STATUS/u);
  const stats = await f.stats();
  assert.deepEqual(stats.map(s => s.received), [0,1]);
  assert.deepEqual(stats.map(s => s.accepted), [0,0]);
  assert.equal(f.state.posts, 1);
});

test('a saved valid A receipt cannot answer a different request with identical body bytes', limits, async t => {
  const f = await fixture(t), port = f.port(0);
  assert.equal(await port.generate(input()), 'synthetic worker A');
  f.state.mode = 'replay';
  await assert.rejects(port.generate(input()), /RAW_TEXT_WORKER_RECEIPT_UNKNOWN/u);
  assert.equal(f.wire[0].bodyUtf8, f.wire[1].bodyUtf8);
  assert.notEqual(f.wire[0].headers['x-galatea-request-ref'], f.wire[1].headers['x-galatea-request-ref']);
  assert.notEqual(f.wire[0].headers['x-galatea-request-nonce'], f.wire[1].headers['x-galatea-request-nonce']);
  assert.deepEqual((await f.stats()).map(s => s.accepted), [1,0]);
  assert.equal(f.state.posts, 2);
});

for (const mode of ['alter-request-bytes','alter-response-bytes','alter-request-ref','alter-nonce','missing-receipt','proxy-signs']) {
  test(`receipt mismatch stays unknown, without retry: ${mode}`, limits, async t => {
    const f = await fixture(t); f.state.mode = mode;
    await assert.rejects(f.port(0).generate(input()), /^CoreError: RAW_TEXT_WORKER_RECEIPT_UNKNOWN$/u);
    assert.deepEqual([f.state.prepared, f.state.posts, f.wire.length], [1,1,1]);
    assert.deepEqual((await f.stats()).map(s => s.accepted), mode === 'proxy-signs' ? [0,0] : [1,0]);
  });
}

test('lost reply after completion stays unknown; a consumed gate withholds every later copy of that ID', limits, async t => {
  const f = await fixture(t); f.state.mode = 'lose-reply';
  const port = f.port(0), consumed = new Set();
  const id = randomUUID();
  const gate = () => {
    f.state.gateCalls++;
    if (consumed.has(id)) return false;
    consumed.add(id); return true;
  };
  await assert.rejects(port.generate(input(gate, id)), /^CoreError: RAW_TEXT_NETWORK$/u);
  assert.deepEqual((await f.stats()).map(s => s.accepted), [1,0]);
  // Deliberate caller re-entry exercises the consuming gate; no second POST occurs.
  await assert.rejects(port.generate(input(gate, id)), /^CoreError: RAW_TEXT_SEND_DENIED$/u);
  assert.deepEqual([f.state.posts, f.wire.length, f.state.gateCalls], [1,1,2]);
  assert.deepEqual((await f.stats()).map(s => s.received), [1,0]);
});

test('a correct worker receipt never bypasses the existing final-only parser', limits, async t => {
  const f = await fixture(t); f.state.mode = 'invalid-final';
  await assert.rejects(f.port(0).generate(input()), /^CoreError: RAW_TEXT_RESPONSE_INVALID$/u);
  assert.equal(f.state.posts, 1);
  assert.deepEqual((await f.stats()).map(s => s.accepted), [1,0]);
});

test('receipt opt-in preserves preparation denial, generation retirement and payload bounds before POST', limits, async t => {
  const f = await fixture(t);
  const port = f.port(0);
  await assert.rejects(port.generate(input(() => false)), /RAW_TEXT_SEND_DENIED/u);
  await assert.rejects(port.generate(input(() => { f.generation.abort(); return true; })), /RAW_TEXT_SEND_DENIED/u);
  assert.equal(f.state.posts, 0); assert.equal(f.wire.length, 0);
  const bounded = createWorkerReceiptedRawTextHttpPort({ ...f.config, maxRequestBytes:16 },
    { ...f.transport, generation:new AbortController().signal }, f.workers[0].publicKeySpki);
  await assert.rejects(bounded.generate(input()), /RAW_TEXT_STRING|RAW_TEXT_REQUEST_TOO_LARGE/u);
  assert.equal(f.state.prepared, 2);
  assert.deepEqual((await f.stats()).map(s => s.received), [0,0]);
});

test('worker enrollment is explicit public Ed25519 SPKI, never a reply key or private key', limits, async () => {
  const transport = { generation:new AbortController().signal, async prepare() { throw Error('must not prepare'); } };
  const config = { endpoint:'https://localhost/answer', model:'synthetic', protocol:'openai-chat-completions' };
  for (const value of [undefined, null, '', 'A'.repeat(59), {}, new String('A'.repeat(59)), 'A'.repeat(60)]) {
    assert.throws(() => createWorkerReceiptedRawTextHttpPort(config, transport, value), /RAW_TEXT_WORKER_ENROLLMENT/u);
  }
  const pair = generateKeyPairSync('ed25519');
  const privateDer = pair.privateKey.export({ format:'der', type:'pkcs8' }).toString('base64url');
  assert.throws(() => createWorkerReceiptedRawTextHttpPort(config, transport, privateDer), /RAW_TEXT_WORKER_ENROLLMENT/u);
});
