import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { lstatSync, mkdirSync, readdirSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import type { AddressInfo, Socket } from 'node:net';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { MockTracker, TestContext } from 'node:test';
import { generateKeySet } from '../../src/anchored-codec.ts';
import type { KeySet } from '../../src/anchored-codec.ts';
import type { TextInstance } from '../../src/text-instance-launcher.ts';
import { createTextInstanceOperator, TEXT_INSTANCE_MODEL_BASELINE } from '../../src/text-instance-operator.ts';
import type { TextInstanceOperatorConfig, TextInstanceOperatorLaunchConfig } from '../../src/text-instance-operator.ts';
import type { InboxIdentity } from '../../src/text-instance-inbox-journal.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, tempRoot, until } from './text-instance-launcher-child.ts';
import { tlsClient } from './text-instance-process-recovery-driver.ts';
import type { Session } from './text-instance-process-recovery-driver.ts';

export { tlsClient };
export type InboxCommitFaultEvidence = Readonly<{
  insertPreparations: number; injections: number; completedCommits: number; transactionAtFault: boolean | null;
}>;
export function injectInboxCommitResultLoss(mocks: MockTracker, afterCommit: boolean): () => InboxCommitFaultEvidence {
  const prepare = DatabaseSync.prototype.prepare, exec = DatabaseSync.prototype.exec;
  let database: DatabaseSync | undefined;
  const evidence = { insertPreparations: 0, injections: 0, completedCommits: 0, transactionAtFault: null as boolean | null };
  mocks.method(DatabaseSync.prototype, 'prepare', function(this: DatabaseSync, sql: string) {
    const statement = prepare.call(this, sql);
    if (sql === 'INSERT INTO inbox_events VALUES (?,?,?,?)') {
      assert.equal(database, undefined, 'fault must target exactly one inbox INSERT');
      database = this; evidence.insertPreparations++;
    }
    return statement;
  });
  mocks.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
    if (this === database && sql === 'COMMIT') {
      assert.equal(this.isTransaction, true, 'target inbox write must still be in a transaction');
      if (afterCommit) { exec.call(this, sql); evidence.completedCommits++; }
      evidence.transactionAtFault = this.isTransaction;
      evidence.injections++;
      throw new Error('SYNTHETIC_INBOX_COMMIT_RESULT_LOSS');
    }
    return exec.call(this, sql);
  });
  return () => ({ ...evidence });
}
export const operatorConfig = (endpoint: string): TextInstanceOperatorConfig => ({
  model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: 'unknown', adapter: { kind: 'unknown' as const } },
  backend: { kind: 'vllm' as const, version: 'unknown', precision: { weightStorage: 'nvfp4' as const,
    compute: 'unknown' as const, kvCache: 'unknown' as const, ssmState: 'unknown' as const } },
  http: { endpoint, model: 'synthetic-inbox-model', protocol: 'openai-chat-completions' as const },
});
export function launchConfig(root: string, keys: KeySet, port: number, memory: ReturnType<typeof admission>,
  scopeId: string | null = null): TextInstanceOperatorLaunchConfig {
  const { raw: _raw, ...config } = configFor({ root, keys, port, memory, scopeId,
    mode: scopeId === null ? 'create' : 'open', raw: { generate() { throw new Error('UNUSED_RAW'); } } });
  return { ...config, inbox: { mode: scopeId === null ? 'create' : 'open', directory: join(root, 'inbox'),
    journalId: 'synthetic-inbox', ttlMs: 60_000 } };
}
export async function login(client: ReturnType<typeof tlsClient>, pair: () => { code: string } | Promise<{ code: string }>): Promise<Session> {
  const anonymous = await client.call('GET', '/api/session');
  assert.equal(anonymous.status, 200);
  const before = { cookie: anonymous.cookie, csrf: String(anonymous.body.csrfToken), epoch: String(anonymous.body.serverEpoch) };
  const authenticated = await client.call('POST', '/api/session', before, { version: 1, pairingCode: (await pair()).code });
  assert.equal(authenticated.status, 200);
  return { cookie: authenticated.cookie, csrf: String(authenticated.body.csrfToken), epoch: String(authenticated.body.serverEpoch) };
}
export async function receive(client: ReturnType<typeof tlsClient>, session: Session, text: string,
  transport: 'inbox' | 'live' = 'inbox', ready?: Record<string, unknown>, clientMessageId = randomUUID()) {
  const body = { version: 1, serverEpoch: session.epoch, clientMessageId, text,
    ...(transport === 'live' ? { roomEpoch: ready!.roomEpoch, streamId: ready!.streamId } : {}) };
  const response = await client.call('POST', transport === 'inbox' ? '/api/inbox' : '/api/live/messages', session, body);
  assert.equal(response.status, 202); assert.equal(response.body.kind, 'ACCEPTED_VOLATILE');
  return { body, receipt: response.body };
}
export function disk(root: string): Record<string, string> {
  const files: Record<string, string> = {};
  for (const name of readdirSync(root, { recursive: true }) as string[]) {
    const path = join(root, name);
    if (lstatSync(path).isFile()) files[name] = createHash('sha256').update(readFileSync(path)).digest('hex');
  }
  return files;
}
export async function modelServer() {
  const bodies: Array<{ messages: Array<{ role: string; content: string }> }> = [];
  const plans: Array<{ choice: string; beforeReply?: () => void; hold?: boolean }> = [];
  const releases: Array<() => void> = [];
  const sockets = new Set<Socket>();
  const server = createServer((request, response) => {
    let body = '';
    request.setEncoding('utf8'); request.on('data', (chunk: string) => { body += chunk; assert(body.length < 131_072); });
    request.once('end', () => {
      bodies.push(JSON.parse(body));
      const plan = plans.shift();
      if (!plan) { response.writeHead(503); response.end(); return; }
      plan.beforeReply?.();
      const answer = () => { response.writeHead(200, { 'content-type': 'application/json' });
        response.end(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: decision(plan.choice) }, finish_reason: 'stop' }] })); };
      if (plan.hold) releases.push(answer); else answer();
    });
  });
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  const endpoint = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/chat/completions`;
  const guarded = ((url, init) => { assert.equal(String(url), endpoint); return fetch(url, init); }) as typeof fetch;
  return { endpoint, guarded, bodies, plans, releases,
    input(index: number): unknown { return JSON.parse(bodies[index]!.messages.find(message => message.role === 'user')!.content).input; },
    close: () => new Promise<void>(resolve => { for (const socket of sockets) socket.destroy(); server.close(() => resolve()); }),
  };
}
export async function fixture(t: TestContext) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), model = await modelServer();
  mkdirSync(join(root, 'inbox'), { mode: 0o700 }); provision(root);
  const operator = createTextInstanceOperator(operatorConfig(model.endpoint), { fetch: model.guarded });
  const instances: TextInstance[] = [];
  t.after(async () => { for (const instance of instances) await instance.close(); memory.close(); await model.close(); });
  const config = (scopeId: string | null = null) => freePort().then(port => launchConfig(root, keys, port, memory, scopeId));
  const launch = async (value: TextInstanceOperatorLaunchConfig) => { const instance = await operator.launch(value); instances.push(instance); return instance; };
  const cycle = async (instance: TextInstance, choice: string, identity?: InboxIdentity, requestId: string = randomUUID()) => {
    model.plans.push({ choice });
    const request = { requestId, selection: instance.select(emptySlots()) };
    const result = await (identity ? instance.considerInbox(request, identity) : instance.consider(request));
    await until(() => !instance.snapshot().live.actualPending);
    assert.equal(result.kind, 'DECIDED');
    return result;
  };
  return { root, keys, memory, model, operator, config, launch, cycle };
}
