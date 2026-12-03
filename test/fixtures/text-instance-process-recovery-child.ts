import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createServer, request } from 'node:http';
import type { Server, ServerResponse } from 'node:http';
import type { AddressInfo, Socket } from 'node:net';
import { join } from 'node:path';
import { createRawTextHttpPortWithDiagnostics } from '../../src/raw-text-http.ts';
import type { RawTextHttpDiagnosticHandle, RawTextPort } from '../../src/raw-text-http.ts';
import { launchTextInstance } from '../../src/text-instance-launcher.ts';
import type { TextInstance } from '../../src/text-instance-launcher.ts';
import { admission, configFor, emptySlots } from './text-instance-launcher-child.ts';
import type { Boot, Identity, Json } from './text-instance-process-recovery-driver.ts';

process.once('disconnect', () => process.exit(125));
setTimeout(() => process.exit(124), 70_000).unref();

function birth(): string {
  if (process.platform === 'linux') {
    const stat = readFileSync('/proc/self/stat', 'utf8');
    const ticks = stat.slice(stat.lastIndexOf(')') + 2).split(' ')[19];
    assert(ticks && /^\d+$/u.test(ticks));
    return `linux:${ticks}`;
  }
  if (process.platform === 'win32') {
    const windows = process.env.SystemRoot; assert(windows);
    const ticks = execFileSync(join(windows, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe'),
      ['-NoProfile', '-NonInteractive', '-Command', `[Console]::Write([Diagnostics.Process]::GetProcessById(${process.pid}).StartTime.ToUniversalTime().Ticks)`],
      { encoding: 'utf8', windowsHide: true, timeout: 5000, maxBuffer: 4096 }).trim();
    assert(/^\d+$/u.test(ticks));
    return `win32:${ticks}`;
  }
  if (process.platform === 'darwin') {
    const started = execFileSync('/bin/ps', ['-p', String(process.pid), '-o', 'lstart='],
      { encoding: 'utf8', timeout: 5000, maxBuffer: 4096 }).trim();
    assert(started); return `darwin:${started}`;
  }
  throw new Error('PROCESS_BIRTH_UNAVAILABLE');
}

const role = process.argv[2], nonce = process.argv[3];
assert((role === 'launcher' || role === 'provider') && nonce && process.send);
const identity: Identity = { nonce, incarnation: randomUUID(), pid: process.pid, ppid: process.ppid,
  birth: birth(), platform: process.platform, arch: process.arch };
const send = (message: unknown, done?: () => void): void => {
  if (!process.connected) return;
  process.send!(message, error => { if (error) process.exit(125); done?.(); });
};
const emit = (name: string, data: Json = {}): void => send({ kind: 'event', name, data });

let server: Server | undefined;
const sockets = new Set<Socket>();
const responses: { response: ServerResponse; remainder: string }[] = [];
const plans: { kind: 'hold' | 'reply'; content: string }[] = [];
let requests = 0, finished = 0, responseCloses = 0;
if (role === 'provider') {
  server = createServer((incoming, response) => {
    let bytes = 0;
    incoming.on('error', () => undefined);
    incoming.on('data', (chunk: Buffer) => { bytes += chunk.length; if (bytes > 131_072) incoming.destroy(); });
    incoming.once('end', () => {
      requests++;
      response.once('finish', () => { finished++; });
      response.once('close', () => { responseCloses++; emit('response-close', { requests, finished, responseCloses }); });
      const plan = plans.shift();
      if (!plan) { response.writeHead(503, { 'content-type': 'application/json' }); response.end('{}'); return; }
      const body = JSON.stringify({ id: 'synthetic-process', object: 'chat.completion', created: 0, model: 'synthetic-process-model',
        choices: [{ index: 0, message: { role: 'assistant', content: plan.content }, finish_reason: 'stop' }] });
      response.writeHead(200, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) });
      if (plan.kind === 'hold') {
        responses.push({ response, remainder: body.slice(12) });
        response.write(body.slice(0, 12), () => emit('held', { requests, bytes, sent: 12, expected: Buffer.byteLength(body) }));
      } else response.end(body);
    });
  });
  server.on('connection', socket => {
    sockets.add(socket); socket.once('close', () => sockets.delete(socket));
    socket.setTimeout(45_000, () => socket.destroy());
  });
  await new Promise<void>((resolveListen, reject) => { server!.once('error', reject); server!.listen(0, '127.0.0.1', resolveListen); });
}

let transportSequence = 0;
const withheldCancel = ((input: Parameters<typeof fetch>[0], init?: RequestInit) => new Promise<Response>((resolveFetch, reject) => {
  const transport = ++transportSequence;
  const url = new URL(String(input)); assert.equal(url.hostname, '127.0.0.1'); assert.equal(url.protocol, 'http:');
  assert.equal(typeof init?.body, 'string');
  let resolveClosed: () => void = () => undefined, socket: Socket | undefined;
  const physicallyClosed = new Promise<void>(resolveTransport => { resolveClosed = resolveTransport; });
  const outgoing = request(url, { method: 'POST', agent: false, headers: init!.headers as Record<string, string> }, incoming => {
    let cancelled = false, ended = false;
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        incoming.on('data', (chunk: Buffer) => { if (!cancelled && !ended) controller.enqueue(new Uint8Array(chunk)); });
        incoming.once('end', () => { if (!cancelled && !ended) controller.close(); ended = true; });
        incoming.once('error', () => { if (!cancelled && !ended) controller.error(new Error('SYNTHETIC_SOCKET_FAILURE')); ended = true; });
      },
      cancel() { cancelled = true; emit('cancel-wait', { socketDestroyed: socket?.destroyed ?? true }); return physicallyClosed; },
    });
    resolveFetch(new Response(stream, { status: incoming.statusCode ?? 500,
      headers: { 'content-type': String(incoming.headers['content-type']), 'content-length': String(incoming.headers['content-length']) } }));
  });
  outgoing.once('socket', connected => {
    socket = connected;
    connected.once('close', () => { emit(`transport-close-${transport}`); resolveClosed(); });
  });
  outgoing.once('error', () => reject(new Error('SYNTHETIC_CONNECT_FAILURE')));
  outgoing.setTimeout(45_000, () => outgoing.destroy(new Error('SYNTHETIC_TRANSPORT_TIMEOUT')));
  outgoing.end(init!.body as string);
})) as typeof fetch;

let instance: TextInstance | undefined, config: Boot | undefined, diagnostics: RawTextHttpDiagnosticHandle | undefined;
let raw: RawTextPort | undefined, rawCalls = 0;
const memory = admission();
async function openInstance(): Promise<{ scopeId: string }> {
  assert(config && raw);
  const launchConfig = configFor({ mode: config.scopeId === null ? 'create' : 'open', root: config.root,
    keys: { version: 2, keyEpoch: config.keys.keyEpoch, storageDEK: new Uint8Array(Buffer.from(config.keys.storageDEK, 'base64')),
      ingressKey: new Uint8Array(Buffer.from(config.keys.ingressKey, 'base64')) },
    scopeId: config.scopeId, port: config.port, raw, memory });
  instance = await launchTextInstance({ ...launchConfig, choice: { ...launchConfig.choice, timeoutMs: 30_000 } });
  config.scopeId = instance.descriptor.scopeId;
  return { scopeId: config.scopeId };
}

async function dispatch(operation: string, input: unknown): Promise<unknown> {
  if (role === 'provider') {
    if (operation === 'address') return { endpoint: `http://127.0.0.1:${(server!.address() as AddressInfo).port}/v1/chat/completions` };
    if (operation === 'enqueue') { plans.push(input as typeof plans[number]); return { queued: plans.length }; }
    if (operation === 'stats') return { requests, finished, responseCloses, sockets: sockets.size };
    if (operation === 'finish') { for (const held of responses.splice(0)) held.response.end(held.remainder); return { released: true }; }
  } else {
    if (operation === 'boot') {
      assert(!config); config = input as Boot;
      const endpoint = new URL(config.endpoint); assert.equal(endpoint.hostname, '127.0.0.1'); assert.equal(endpoint.protocol, 'http:');
      diagnostics = createRawTextHttpPortWithDiagnostics({ endpoint: config.endpoint, model: 'synthetic-process-model',
        protocol: 'openai-chat-completions' }, config.transport === 'native' ? {} : { fetch: withheldCancel });
      raw = Object.freeze({ generate: (requestInput: Parameters<RawTextPort['generate']>[0]) => {
        rawCalls++; return diagnostics!.port.generate(requestInput);
      } });
      return openInstance();
    }
    assert(instance);
    if (operation === 'reopen') return openInstance();
    if (operation === 'consider') return instance.consider({ requestId: String(input), selection: instance.select(emptySlots()) });
    if (operation === 'status') return { snapshot: instance.snapshot(), diagnostics: diagnostics!.snapshot(), rawCalls };
    if (operation === 'receipt') return instance.reconcileReceipt(String(input));
    if (operation === 'recall') return instance.recall(input as Parameters<TextInstance['recall']>[0]);
    if (operation === 'pair') return instance.issuePairingCode();
    if (operation === 'pause') { instance.pause(); return { paused: true }; }
    if (operation === 'resume') { instance.resume(); return { resumed: true }; }
    if (operation === 'close') return instance.close();
  }
  throw new Error('UNKNOWN_TEST_COMMAND');
}

process.on('message', (message: unknown) => {
  const command = message as { identity: Identity; sequence: number; operation: string; input: Json };
  void (async () => {
    assert.deepEqual(command.identity, identity);
    const reply = (value: unknown, done?: () => void) => send({ kind: 'reply', sequence: command.sequence, ok: true, value }, done);
    if (command.operation === 'fault') {
      assert.equal(birth(), identity.birth);
      const mode = command.input.mode; assert(mode === 'exit' || mode === 'SIGKILL');
      reply({ mode, birth: identity.birth }, () => {
        if (mode === 'exit') process.exit(73);
        try { if (!process.kill(process.pid, 'SIGKILL')) process.exit(126); }
        catch { process.exit(126); }
      });
    } else if (command.operation === 'shutdown') {
      await instance?.close(); memory.close();
      if (server) {
        server.closeAllConnections(); for (const socket of sockets) socket.destroy();
        await new Promise<void>(resolveClose => server!.close(() => resolveClose()));
      }
      reply({ shutdown: true }, () => process.exit(0));
    } else reply(await dispatch(command.operation, command.input));
  })().catch((error: unknown) => {
    const code = typeof error === 'object' && error !== null && 'code' in error ? String(error.code)
      : error instanceof Error ? error.message : 'SYNTHETIC_CHILD_FAILURE';
    send({ kind: 'reply', sequence: command.sequence, ok: false, code });
  });
});
send({ kind: 'ready', identity });
