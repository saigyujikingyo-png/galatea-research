import assert from 'node:assert/strict';
import { fork, spawnSync } from 'node:child_process';
import { createHash, randomUUID, sign, verify, X509Certificate } from 'node:crypto';
import { once } from 'node:events';
import { request as httpRequest } from 'node:http';
import { createServer, request as httpsRequest } from 'node:https';
import { join } from 'node:path';
import { Readable } from 'node:stream';
import { buffer } from 'node:stream/consumers';
import { test } from 'node:test';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { createUnboundVllm031Transport, refuseUnboundVllm031Write } from '../src/vllm031-engine-fence.ts';

const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const route = '/v1/chat/completions';
const bounded = () => ({ signal:AbortSignal.timeout(5000) });
const statement = (...fields) => Buffer.from(JSON.stringify(fields));
const childEnv = process.platform === 'win32' ? { SystemRoot:process.env.SystemRoot } : {};

function ephemeralTls() {
  const args = ['req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256', '-nodes',
    '-keyout', '-', '-out', '-', '-days', '1', '-subj', '/CN=localhost', '-addext', 'subjectAltName=IP:127.0.0.1'];
  const executable = process.platform === 'win32' ? join(process.env.ProgramFiles, 'Git', 'usr', 'bin', 'openssl.exe') : '/usr/bin/openssl';
  const result = spawnSync(executable, args, { env:childEnv, encoding:'utf8', timeout:5000, windowsHide:true });
  const cert = result.stdout?.match(/-----BEGIN CERTIFICATE-----[^-]+-----END CERTIFICATE-----/u)?.[0];
  const key = result.stdout?.match(/-----BEGIN PRIVATE KEY-----[^-]+-----END PRIVATE KEY-----/u)?.[0];
  if (result.status !== 0 || !key || !cert) throw new Error('OpenSSL with req -addext is required for the disposable loopback certificate');
  return { cert, key };
}

async function startWorker(context) {
  const child = fork(new URL('./fixtures/vllm031-queue-child.mjs', import.meta.url), [], {
    execArgv:[], env:childEnv,
    stdio:['ignore', 'ignore', 'ignore', 'ipc'],
  });
  context.after(async () => {
    if (child.exitCode !== null || child.signalCode !== null) return;
    const exited = once(child, 'exit', bounded());
    if (child.connected) child.disconnect();
    try { await exited; return; } catch (error) { if (error.name !== 'AbortError') throw error; }
    if (child.exitCode !== null || child.signalCode !== null) return;
    const forcedExit = once(child, 'exit', bounded());
    const sent = child.kill('SIGKILL');
    try { await forcedExit; } catch (error) { throw new Error(`fixture worker failed to exit (termination sent: ${sent})`, { cause:error }); }
  });
  const [enrollment] = await once(child, 'message', bounded());
  const control = async message => {
    const next = once(child, 'message', bounded());
    child.send(message);
    const [state] = await next;
    assert.equal(state.queueId, enrollment.queueId);
    return state;
  };
  return { ...enrollment, pid:child.pid, control, snapshot:() => control('snapshot') };
}

async function forward(port, requestId, bytes, nonce) {
  const reply = await new Promise((resolve, reject) => {
    const post = httpRequest({ host:'127.0.0.1', port, path:route, method:'POST', agent:false,
      headers:{ ...(requestId == null ? {} : { 'x-request-id':requestId }), 'content-type':'application/json', 'content-length':bytes.length,
        ...(nonce === undefined ? {} : { 'x-fixture-nonce':nonce }) },
      ...bounded() }, resolve);
    post.on('error', reject).end(bytes);
  });
  const result = await buffer(reply);
  assert.equal(reply.complete, true);
  return { status:reply.statusCode, bytes:result };
}

function observeHttps(cert, requestId, seen, nonce) {
  return (url, init) => new Promise((resolve, reject) => {
    const post = httpsRequest(url, { ca:cert, agent:false, method:init.method, signal:init.signal,
      headers:{ ...Object.fromEntries(new Headers(init.headers)), 'x-request-id':requestId,
        ...(nonce === undefined ? {} : { 'x-fixture-nonce':nonce }) } }, reply => {
      try {
        const leaf = new X509Certificate(reply.socket.getPeerCertificate().raw);
        const claimedQueue = reply.headers['x-fixture-queue'];
        const claimedHash = reply.headers['x-fixture-hash'];
        Object.assign(seen, { authorized:reply.socket.authorized, fingerprint:leaf.fingerprint256, declared:Number(reply.headers['content-length']),
          claimedQueue, claimedHash, requestHash:digest(init.body), validProxySignature:reply.statusCode === 200 && verify('sha256',
            statement(claimedQueue, requestId, digest(init.body), claimedHash), leaf.publicKey,
            Buffer.from(reply.headers['x-fixture-signature'], 'base64')) });
        reply.on('data', chunk => seen.chunks.push(chunk));
        resolve(new Response(Readable.toWeb(reply), { status:reply.statusCode, headers:{
          'content-length':reply.headers['content-length'], 'content-type':reply.headers['content-type'],
        } }));
      } catch (error) { reply.destroy(); reject(error); }
    });
    post.on('error', reject).end(init.body);
  });
}

test('one TLS frontend does not identify its execution queue', { timeout:35000 }, async context => {
  const [original, replacement] = await Promise.all([startWorker(context), startWorker(context)]);
  assert.notEqual(original.pid, replacement.pid);
  assert.notEqual(original.queueId, replacement.queueId);
  const workers = [original, replacement];
  const history = new Map(workers.map(worker => [worker, []]));
  const checkQueues = async (target, additions, reservedAt = null) => {
    if (target) history.get(target).push(...additions);
    for (const candidate of workers) {
      const state = await candidate.snapshot();
      assert.deepEqual(state.events, history.get(candidate));
      assert.equal(state.pending, 0);
      assert.equal(state.reserved, candidate === reservedAt);
    }
  };
  const tls = ephemeralTls();
  const fingerprint = new X509Certificate(tls.cert).fingerprint256;
  let target = original, truncated = false, posts = 0, completions = 0, connections = 0;
  const proxy = createServer(tls, (incoming, outgoing) => {
    const handle = async () => {
      assert.equal(incoming.method, 'POST');
      assert.equal(incoming.url, route);
      const received = await buffer(incoming);
      posts++;
      const id = incoming.headers['x-request-id'];
      const { status, bytes } = await forward(target.port, id, received, incoming.headers['x-fixture-nonce']);
      if (status !== 200) {
        outgoing.writeHead(status, { 'content-type':'application/json', 'content-length':bytes.length }).end(bytes);
        return;
      }
      completions++;
      const hash = digest(bytes);
      outgoing.writeHead(200, { 'content-type':'application/json', 'content-length':bytes.length, connection:'close',
        'x-fixture-queue':original.queueId, 'x-fixture-hash':hash,
        'x-fixture-signature':sign('sha256', statement(original.queueId, id, digest(received), hash), tls.key).toString('base64') });
      outgoing.end(truncated ? bytes.subarray(0, -1) : bytes);
    };
    void handle().catch(() => outgoing.destroy());
  });
  proxy.on('connection', () => { connections++; });
  proxy.listen(0, '127.0.0.1');
  context.after(() => new Promise(resolve => { proxy.close(resolve); proxy.closeAllConnections(); }));
  await once(proxy, 'listening', bounded());
  const config = { endpoint:`https://127.0.0.1:${proxy.address().port}${route}`, model:'fixture',
    protocol:'openai-chat-completions', responseProfile:'vllm-0.31-final-v1' };
  const messages = [{ role:'user', content:'public test input' }];
  let fullHash, bodyHash, fullBytes;
  for (const [label, worker, cut] of [['original/full', original, false], ['replacement/full', replacement, false],
    ['original/cut', original, true], ['replacement/cut', replacement, true]]) {
    await context.test(label, async () => {
      target = worker;
      truncated = cut;
      const requestId = randomUUID(), seen = { chunks:[] };
      const before = [connections, posts, completions];
      const raw = createRawTextHttpPortWithDiagnostics(config, { fetch:observeHttps(tls.cert, requestId, seen) });
      const attempt = raw.port.generate({ requestId, messages, signal:bounded().signal, validateBeforeSend:() => true });
      const accepted = cut ? await assert.rejects(attempt, { code:'RAW_TEXT_RESPONSE_INVALID' }) : await attempt;
      assert.deepEqual([connections, posts, completions], before.map(count => count + 1));
      assert.equal(seen.authorized, true);
      assert.equal(seen.fingerprint, fingerprint);
      assert.equal(seen.validProxySignature, true);
      assert.equal(seen.claimedQueue, original.queueId);
      bodyHash ??= seen.requestHash;
      assert.equal(seen.requestHash, bodyHash);
      fullHash ??= seen.claimedHash;
      assert.equal(seen.claimedHash, fullHash);
      const delivered = Buffer.concat(seen.chunks);
      if (!cut) fullBytes ??= delivered;
      assert.equal(fullBytes.at(-1), 10);
      assert.equal(seen.declared, fullBytes.length);
      assert.deepEqual(delivered, cut ? fullBytes.subarray(0, -1) : fullBytes);
      const content = JSON.parse(delivered).choices[0].message.content;
      assert.equal(content, `fixture-${bodyHash.slice(0, 16)}`);
      if (!cut) assert.equal(accepted, content);
      assert.equal(digest(delivered) === fullHash, !cut);
      assert.equal(raw.snapshot().eofObserved, !cut);
      assert.equal(raw.snapshot().outcome, cut ? 'REJECTED' : 'ACCEPTED');
      await checkQueues(worker, [{ phase:'enqueued', requestId, requestHash:seen.requestHash },
        { phase:'finished', requestId, requestHash:seen.requestHash, responseHash:fullHash }]);
    });
  }
  for (const candidate of workers) assert.equal((await candidate.control('fence')).fenced, true);
  for (const [label, worker] of [['original can consume its reservation', original], ['replacement sees bytes but cannot enqueue', replacement]]) {
    await context.test(label, async () => {
      const requestId = randomUUID(), seen = { chunks:[] };
      const before = [connections, posts, completions];
      const raw = createRawTextHttpPortWithDiagnostics(config, { fetch:async (url, init) => {
        const { nonce } = await original.control({ kind:'reserve', requestId, requestHash:digest(init.body) });
        assert.equal(typeof nonce, 'string');
        target = worker;
        truncated = false;
        return observeHttps(tls.cert, requestId, seen, nonce)(url, init);
      } });
      const attempt = raw.port.generate({ requestId, messages, signal:bounded().signal, validateBeforeSend:() => true });
      const originalRan = worker === original;
      if (originalRan) assert.match(await attempt, /^fixture-/u);
      else await assert.rejects(attempt, { code:'RAW_TEXT_HTTP_STATUS' });
      assert.deepEqual([connections, posts, completions], [before[0]+1, before[1]+1, before[2]+Number(originalRan)]);
      assert.equal(raw.snapshot().httpStatus, originalRan ? 200 : 409);
      assert.equal(seen.authorized, true);
      assert.equal(seen.fingerprint, fingerprint);
      const requestHash = seen.requestHash;
      await checkQueues(worker, originalRan ? [{ phase:'enqueued', requestId, requestHash },
        { phase:'finished', requestId, requestHash, responseHash:digest(Buffer.concat(seen.chunks)) }] :
        [{ phase:'refused', requestId, requestHash }], originalRan ? null : original);
      if (!originalRan) {
        assert.equal((await original.control({ kind:'retire', requestId })).retired, true);
        await checkQueues(null, []);
      }
    });
  }
  await context.test('incomplete control requests cannot reserve', async () => {
    for (const fields of [{ requestHash:digest('fixture') }, { requestId:randomUUID(), requestHash:'invalid' }]) {
      assert.deepEqual(await original.control({ kind:'reserve', ...fields }), { queueId:original.queueId, granted:false });
    }
    await checkQueues(null, []);
  });
  for (const fault of ['wrong ID', 'missing ID', 'wrong body', 'wrong nonce', 'retired reservation']) {
    await context.test(`original queue refuses ${fault}`, async () => {
      const requestId = randomUUID(), bytes = Buffer.from('fixture-only');
      const wireId = fault === 'wrong ID' ? randomUUID() : fault === 'missing ID' ? null : requestId;
      const wireBytes = fault === 'wrong body' ? Buffer.from('different-fixture') : bytes;
      const grant = await original.control({ kind:'reserve', requestId, requestHash:digest(bytes) });
      assert.equal(grant.granted, true);
      const retired = fault === 'retired reservation';
      if (retired) assert.equal((await original.control({ kind:'retire', requestId })).retired, true);
      const reply = await forward(original.port, wireId, wireBytes, fault === 'wrong nonce' ? randomUUID() : grant.nonce);
      assert.equal(reply.status, 409);
      await checkQueues(original, [{ phase:'refused', requestId:wireId, requestHash:digest(wireBytes) }], retired ? null : original);
      if (!retired) assert.equal((await original.control({ kind:'retire', requestId })).retired, true);
      await checkQueues(null, []);
    });
  }
  await context.test('stock-service fence refuses before any network write', async () => {
    const requestId = randomUUID();
    const before = [connections, posts, completions];
    const raw = createRawTextHttpPortWithDiagnostics(config, { fetch:observeHttps(tls.cert, requestId, { chunks:[] }) });
    const generation = new AbortController().signal;
    const transport = createUnboundVllm031Transport(generation);
    assert.equal(transport.generation, generation);
    assert.equal(await transport.prepare({ requestId, endpoint:config.endpoint, signal:generation }), null);
    await assert.rejects(raw.port.generate({ requestId, messages, signal:bounded().signal,
      validateBeforeSend:refuseUnboundVllm031Write }), { code:'RAW_TEXT_SEND_DENIED' });
    assert.equal(raw.snapshot().fetchStarted, false);
    assert.deepEqual([connections, posts, completions], before);
    await checkQueues(null, []);
  });
});
