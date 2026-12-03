import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import type { ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { mkdtempSync, realpathSync, rmSync } from 'node:fs';
import type { ClientRequest, OutgoingHttpHeaders } from 'node:http';
import { request } from 'node:https';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import type { TestContext } from 'node:test';
import type { TLSSocket } from 'node:tls';
import { generateKeySet } from '../../src/anchored-codec.ts';
import type { RawTextHttpDiagnostic } from '../../src/raw-text-http.ts';
import type { TextInstanceSnapshot } from '../../src/text-instance-launcher.ts';
import { CERT, FINGERPRINT, encodeKeys, freePort, provision } from './text-instance-launcher-child.ts';

export type Json = Record<string, unknown>;
export type Identity = { nonce: string; incarnation: string; pid: number; ppid: number; birth: string; platform: string; arch: string };
export type Boot = { root: string; keys: ReturnType<typeof encodeKeys>; port: number; endpoint: string;
  scopeId: string | null; transport: 'native' | 'withheld-cancel' };
export type Status = { snapshot: TextInstanceSnapshot; diagnostics: RawTextHttpDiagnostic | null; rawCalls: number };
export type Closed = { code: number | null; signal: NodeJS.Signals | null };
export type Session = { cookie: string; csrf: string; epoch: string };

export async function bounded<Value>(work: Promise<Value>, label: string, milliseconds = 15_000): Promise<Value> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([work, new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error(label)), milliseconds);
    })]);
  } finally { clearTimeout(timer); }
}

export async function eventually<Value>(read: () => Promise<Value>, accept: (value: Value) => boolean): Promise<Value> {
  const end = performance.now() + 15_000;
  while (performance.now() < end) {
    const value = await read();
    if (accept(value)) return value;
    await new Promise(resolveWait => setTimeout(resolveWait, 10));
  }
  throw new Error('RECOVERY_STATE_NOT_OBSERVED');
}

export class OwnedChild {
  readonly process: ChildProcess;
  readonly ready: Promise<Identity>;
  readonly closed: Promise<Closed>;
  identity: Identity | undefined;
  exited = false;
  #sequence = 0;
  #events: { name: string; data: Json }[] = [];
  #listeners = new Set<() => void>();
  #pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void }>();

  constructor(role: 'launcher' | 'provider') {
    const nonce = randomUUID();
    this.process = fork(new URL('./text-instance-process-recovery-child.ts', import.meta.url), [role, nonce], {
      execArgv: [], windowsHide: true, stdio: ['ignore', 'ignore', 'pipe', 'ipc'],
      env: { ...(process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {}), TEMP: tmpdir(), TMP: tmpdir() },
    });
    this.process.stderr?.resume();
    this.closed = new Promise(resolveClosed => this.process.once('close', (code, signal) => {
      this.exited = true;
      for (const waiter of this.#pending.values()) waiter.reject(new Error('OWNED_CHILD_CLOSED'));
      this.#pending.clear();
      for (const listener of this.#listeners) listener();
      resolveClosed({ code, signal });
    }));
    this.ready = bounded(new Promise<Identity>((resolveReady, reject) => {
      this.process.once('error', () => reject(new Error('OWNED_CHILD_SPAWN_FAILED')));
      this.process.on('message', (message: unknown) => {
        const reply = message as Json;
        if (reply.kind === 'ready') {
          try {
            const identity = reply.identity as Identity;
            assert.equal(identity.nonce, nonce);
            assert.equal(identity.pid, this.process.pid);
            assert.equal(identity.ppid, process.pid);
            assert.equal(identity.platform, process.platform);
            assert.equal(identity.arch, process.arch);
            assert.match(identity.birth, /^(linux|win32|darwin):.+/u);
            assert.match(identity.incarnation, /^[a-f0-9-]{36}$/u);
            this.identity = identity;
            resolveReady(identity);
          } catch { reject(new Error('OWNED_CHILD_IDENTITY_UNPROVEN')); }
        } else if (reply.kind === 'event') {
          if (this.#events.length < 128) this.#events.push({ name: reply.name as string, data: reply.data as Json });
          for (const listener of this.#listeners) listener();
        } else if (reply.kind === 'reply') {
          const waiter = this.#pending.get(reply.sequence as number);
          if (!waiter) return;
          this.#pending.delete(reply.sequence as number);
          if (reply.ok === true) waiter.resolve(reply.value);
          else waiter.reject(new Error(String(reply.code)));
        }
      });
      void this.closed.then(() => reject(new Error('OWNED_CHILD_EXITED_BEFORE_READY')));
    }), 'OWNED_CHILD_READY_UNKNOWN');
    void this.ready.catch(() => undefined);
  }

  call<Value = Json>(operation: string, input: unknown = null): Promise<Value> {
    const sequence = ++this.#sequence;
    const work = bounded(new Promise<Value>((resolveCall, reject) => {
      if (!this.identity || this.exited || !this.process.connected) return reject(new Error('OWNED_CHILD_UNAVAILABLE'));
      this.#pending.set(sequence, { resolve: value => resolveCall(value as Value), reject });
      this.process.send({ identity: this.identity, sequence, operation, input }, error => {
        if (error) { this.#pending.delete(sequence); reject(new Error('OWNED_CHILD_IPC_FAILED')); }
      });
    }), `OWNED_CHILD_${operation}_UNKNOWN`).finally(() => { this.#pending.delete(sequence); });
    void work.catch(() => undefined);
    return work;
  }

  async event(name: string): Promise<Json> {
    let inspect: () => void = () => undefined;
    try {
      return await bounded(new Promise<Json>((resolveEvent, reject) => {
        inspect = () => {
          const match = this.#events.find(event => event.name === name);
          if (match) resolveEvent(match.data);
          else if (this.exited) reject(new Error('OWNED_CHILD_EVENT_UNKNOWN'));
        };
        this.#listeners.add(inspect); inspect();
      }), `OWNED_CHILD_${name}_UNKNOWN`);
    } finally { this.#listeners.delete(inspect); }
  }

  async fault(mode: 'exit' | 'SIGKILL'): Promise<Closed> {
    assert(this.identity);
    const armed = await this.call('fault', { mode });
    assert.equal(armed.mode, mode);
    assert.equal(armed.birth, this.identity.birth);
    const result = await bounded(this.closed, 'OWNED_CHILD_TERMINATION_UNKNOWN');
    if (mode === 'exit') assert.deepEqual(result, { code: 73, signal: null });
    else if (process.platform === 'win32') assert(result.signal === 'SIGKILL' || (result.signal === null && result.code === 1));
    else assert.deepEqual(result, { code: null, signal: 'SIGKILL' });
    return result;
  }

  async dispose(): Promise<void> {
    if (!this.exited) {
      try {
        if (!this.identity) throw new Error('OWNED_CHILD_IDENTITY_UNPROVEN');
        await this.call('shutdown');
      } catch { if (this.process.connected) this.process.disconnect(); }
    }
    await bounded(this.closed, 'OWNED_CHILD_CLEANUP_UNKNOWN', 75_000);
  }
}

export function scenario(context: TestContext) {
  const parent = realpathSync(tmpdir());
  const root = mkdtempSync(join(parent, 'text-instance-process-recovery-'));
  const keys = encodeKeys(generateKeySet());
  const children: OwnedChild[] = [];
  context.after(async () => {
    const cleanup = await Promise.allSettled(children.map(child => child.dispose()));
    const failures = cleanup.filter(result => result.status === 'rejected');
    if (failures.length) throw new AggregateError(failures.map(result => result.reason), 'PROCESS_CLEANUP_UNKNOWN_TEMP_RETAINED');
    assert.equal(dirname(resolve(root)), parent);
    assert(root.startsWith(join(parent, 'text-instance-process-recovery-')));
    rmSync(root, { recursive: true, force: true });
  });
  provision(root);
  const spawn = async (role: 'launcher' | 'provider') => {
    const child = new OwnedChild(role); children.push(child); await child.ready; return child;
  };
  return { root, keys, spawn, async boot(provider: OwnedChild, scopeId: string | null = null,
    transport: Boot['transport'] = 'native', port?: number) {
    const instance = await spawn('launcher');
    const address = await provider.call<{ endpoint: string }>('address');
    const config: Boot = { root, keys, port: port ?? await freePort(), endpoint: address.endpoint, scopeId, transport };
    const launched = await instance.call<{ scopeId: string }>('boot', config);
    return { instance, scopeId: launched.scopeId, port: config.port, config };
  } };
}

export function tlsClient(context: TestContext, port: number) {
  const requests = new Set<ClientRequest>();
  const origin = `https://localhost:${port}`;
  context.after(() => { for (const active of requests) active.destroy(); });
  function open(method: 'GET' | 'POST', path: string, session?: Session, payload?: Buffer, extra: OutgoingHttpHeaders = {}) {
    const active = request({ hostname: '127.0.0.1', port, servername: 'localhost', ca: CERT, rejectUnauthorized: true,
      agent: false, method, path, headers: { Host: `localhost:${port}`, ...extra,
        ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': payload?.length ?? 0 } : {}),
        ...(session ? { Cookie: session.cookie, 'X-CSRF-Token': session.csrf } : {}) } });
    requests.add(active); active.once('close', () => requests.delete(active));
    active.once('socket', socket => (socket as TLSSocket).once('secureConnect', () => {
      if (!(socket as TLSSocket).authorized || (socket as TLSSocket).getPeerCertificate().fingerprint256 !== FINGERPRINT)
        active.destroy(new Error('SYNTHETIC_TLS_IDENTITY_MISMATCH'));
    }));
    active.setTimeout(15_000, () => active.destroy(new Error('SYNTHETIC_TLS_TIMEOUT')));
    return active;
  }
  const call = async (method: 'GET' | 'POST', path: string, session?: Session, body?: unknown) => {
    const payload = Buffer.from(body === undefined ? '' : JSON.stringify(body));
    const active = open(method, path, session, payload);
    return bounded(new Promise<{ status: number; body: Json; cookie: string }>((resolveCall, reject) => {
      active.once('error', reject);
      active.once('response', response => {
        let text = ''; response.setEncoding('utf8'); response.on('error', reject);
        response.on('data', (chunk: string) => { text += chunk; if (text.length > 65_536) active.destroy(new Error('SYNTHETIC_TLS_LIMIT')); });
        response.once('end', () => {
          try { resolveCall({ status: response.statusCode ?? 0, body: JSON.parse(text) as Json,
            cookie: response.headers['set-cookie']?.[0]?.split(';')[0] ?? '' }); } catch (error) { reject(error); }
        });
      });
      active.end(payload);
    }), 'SYNTHETIC_TLS_RESPONSE_UNKNOWN').finally(() => active.destroy());
  };
  return { call, async login(instance: OwnedChild): Promise<Session> {
    const anonymous = await call('GET', '/api/session'); assert.equal(anonymous.status, 200); assert(anonymous.cookie);
    const before: Session = { cookie: anonymous.cookie, csrf: String(anonymous.body.csrfToken), epoch: String(anonymous.body.serverEpoch) };
    const pairing = await instance.call<{ code: string }>('pair');
    const authenticated = await call('POST', '/api/session', before, { version: 1, pairingCode: pairing.code });
    assert.equal(authenticated.status, 200); assert(authenticated.cookie);
    return { cookie: authenticated.cookie, csrf: String(authenticated.body.csrfToken), epoch: String(authenticated.body.serverEpoch) };
  }, async events(session: Session) {
    const active = open('GET', `/api/live/events?serverEpoch=${session.epoch}`, session, undefined, { Accept: 'text/event-stream' });
    const frames: Json[] = [];
    let failure: Error | undefined, ended = false, endExpected = false;
    const healthy = () => { if (failure) throw failure; };
    const finish = (error?: Error) => {
      if (error && (!endExpected || (error as NodeJS.ErrnoException).code !== 'ECONNRESET')) failure ??= error;
      if (!endExpected) failure ??= new Error('SYNTHETIC_SSE_UNEXPECTED_CLOSE');
      ended = true;
    };
    active.on('error', finish);
    active.once('response', response => {
      response.on('error', finish); response.once('close', () => finish());
      if (response.statusCode !== 200) { failure = new Error('SYNTHETIC_SSE_STATUS'); active.destroy(); return; }
      let buffer = ''; response.setEncoding('utf8');
      response.on('data', (chunk: string) => {
        buffer += chunk;
        if (buffer.length > 65_536) { failure = new Error('SYNTHETIC_SSE_LIMIT'); active.destroy(); return; }
        for (let offset = buffer.indexOf('\n\n'); offset >= 0; offset = buffer.indexOf('\n\n')) {
          const frame = buffer.slice(0, offset); buffer = buffer.slice(offset + 2);
          try { if (frame.startsWith('data: ')) frames.push(JSON.parse(frame.slice(6)) as Json); }
          catch { failure = new Error('SYNTHETIC_SSE_JSON'); active.destroy(); }
        }
      });
    });
    active.end();
    return { get frames() { healthy(); return [...frames]; }, ended() { healthy(); return ended; },
      expectEnd() { healthy(); assert.equal(ended, false, 'SYNTHETIC_SSE_ALREADY_CLOSED'); endExpected = true; }, async next(kind: string) {
      return eventually(async () => { healthy(); return frames.find(frame => frame.kind === kind); },
        frame => frame !== undefined).then(frame => frame!);
    } };
  } };
}
