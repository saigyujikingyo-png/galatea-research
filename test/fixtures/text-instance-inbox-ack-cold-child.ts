import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { tmpdir } from 'node:os';
import { test, type TestContext } from 'node:test';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import { createTextInstanceOperator } from '../../src/text-instance-operator.ts';
import { launchConfig, login, operatorConfig } from './text-instance-inbox-wiring.ts';
import { admission, authorityConfig, type encodeKeys, VAULT_ID } from './text-instance-launcher-child.ts';
import { eventually, tlsClient } from './text-instance-process-recovery-driver.ts';

type EncodedKeys = ReturnType<typeof encodeKeys>;
type ColdInput = { root: string; keys: EncodedKeys; port: number; scopeId: string; endpoint: string; enterId: string; replyId: string };

export const fixtureKeys = (keys: EncodedKeys) => ({ version: 2 as const, keyEpoch: keys.keyEpoch,
  storageDEK: Buffer.from(keys.storageDEK, 'base64'), ingressKey: Buffer.from(keys.ingressKey, 'base64') });

export function activeHead(root: string) {
  const authority = LocalSqliteAuthority.open(authorityConfig(root));
  try {
    const row = authority.inspect(VAULT_ID);
    assert(row?.status === 'ACTIVE' && row.head && row.pending === null); return row.head;
  } finally { authority.close(); }
}

async function observeCold(context: TestContext, input: ColdInput) {
  let calls = 0;
  assert.match(input.endpoint, /^http:\/\/127\.0\.0\.1:\d+\/v1\/chat\/completions$/u);
  const operator = createTextInstanceOperator(operatorConfig(input.endpoint), { fetch: (url, init) => {
    assert.equal(String(url), input.endpoint); calls++; return fetch(url, { ...init, redirect: 'error' });
  } });
  const memory = admission(); context.after(() => memory.close());
  const instance = await operator.launch(launchConfig(input.root, fixtureKeys(input.keys), input.port, memory, input.scopeId));
  try {
    assert.equal(instance.descriptor.mode, 'open'); assert.equal(instance.descriptor.scopeId, input.scopeId);
    const client = tlsClient(context, input.port), session = await login(client, () => instance.issuePairingCode());
    const stream = await client.events(session); await stream.next('READY');
    const records = instance.inbox!.inspect().records; assert.equal(records.length, 1);
    const { key, commitSequence, dispositionSequence, state, identity: { clientMessageId } } = records[0]!.receipt;
    const beforeRead = activeHead(input.root), receipt = instance.reconcileReceipt(input.replyId);
    assert.deepEqual(instance.reconcileReceipt(input.enterId), { kind: 'UNCHANGED',
      receipt: { state: 'completed_no_output', reserved: true, deliveryId: null } });
    assert.deepEqual(instance.reconcileReceipt(randomUUID()), { kind: 'UNCHANGED', receipt: null });
    assert.deepEqual(activeHead(input.root), beforeRead);
    const callsConsumed = instance.snapshot().live.callsConsumed;
    stream.expectEnd(); assert.equal((await instance.close()).physicalPendingAtClose, false);
    await eventually(async () => stream.ended(), Boolean); assert.deepEqual(stream.frames.map(frame => frame.kind), ['READY']);
    return { pid: process.pid, ppid: process.ppid, epoch: session.epoch, receipt, calls, callsConsumed,
      inbox: { key, commitSequence, dispositionSequence, state, clientMessageId }, publicFrames: stream.frames.length - 1 };
  } finally { await instance.close(); }
}

export async function coldRead(input: ColdInput) {
  const child = fork(new URL(import.meta.url), ['--read-cold-inbox'], { execArgv: [], windowsHide: true,
    timeout: 20_000, killSignal: 'SIGKILL', stdio: ['ignore', 'ignore', 'ignore', 'ipc'],
    env: { ...(process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {}), TEMP: tmpdir(), TMP: tmpdir() } });
  const reports: Awaited<ReturnType<typeof observeCold>>[] = [];
  child.on('message', report => reports.push(report as typeof reports[number]));
  const closed = once(child, 'close'); child.send(input);
  const [code, signal] = await closed; assert.equal(signal, null); assert.equal(code, 0, 'SYNTHETIC_COLD_PROBE_FAILED');
  assert.equal(reports.length, 1); const report = reports[0]!;
  assert.equal(report.pid, child.pid); assert.equal(report.ppid, process.pid); assert.notEqual(report.pid, process.pid);
  return report;
}

if (process.argv[2] === '--read-cold-inbox' && process.send) {
  const [input] = await once(process, 'message');
  try {
    await test('read the reopened application once', async context => {
      const report = await observeCold(context, input as ColdInput);
      await new Promise<void>((resolve, reject) => process.send!(report, error => error ? reject(error) : resolve()));
    });
  } finally { process.disconnect(); }
}
