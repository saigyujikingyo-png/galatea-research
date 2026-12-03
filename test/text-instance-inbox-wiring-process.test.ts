import assert from 'node:assert/strict';
import { fork } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import type { ChatReceivedMetadata } from '../src/chat-http-service.ts';
import type { InboxCommitResult, InboxRecovery } from '../src/text-instance-inbox-journal.ts';
import type { TextInstanceSnapshot } from '../src/text-instance-launcher.ts';
import { encodeKeys, freePort } from './fixtures/text-instance-launcher-child.ts';
import { bounded, eventually } from './fixtures/text-instance-process-recovery-driver.ts';
import { disk, fixture, login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import type { InboxCommitFaultEvidence } from './fixtures/text-instance-inbox-wiring.ts';

async function ownedChild(t: TestContext) {
  const nonce = randomUUID(), child = fork(new URL('./fixtures/text-instance-inbox-wiring-child.ts', import.meta.url), [nonce], {
    execArgv: [], windowsHide: true, stdio: ['ignore', 'ignore', 'pipe', 'ipc'],
    env: { ...(process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {}), TEMP: tmpdir(), TMP: tmpdir() },
  });
  child.stderr!.resume();
  let sequence = 0, exited = false;
  const waiters = new Map<number, { resolve(value: unknown): void; reject(error: Error): void }>();
  const closed = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>(resolve => child.once('close', (code, signal) => {
    exited = true; for (const waiter of waiters.values()) waiter.reject(new Error('SYNTHETIC_CHILD_EXIT')); waiters.clear(); resolve({ code, signal });
  }));
  const ready = bounded(new Promise<void>((resolve, reject) => {
    child.once('error', reject);
    child.on('message', (raw: unknown) => {
      const reply = raw as { ready?: boolean; nonce?: string; pid?: number; ppid?: number; sequence: number; ok: boolean; value: unknown; code: string };
      if (reply.ready) {
        try { assert.equal(reply.nonce, nonce); assert.equal(reply.pid, child.pid); assert.equal(reply.ppid, process.pid); resolve(); }
        catch (error) { reject(error); }
      } else {
        const waiter = waiters.get(reply.sequence); if (!waiter) return; waiters.delete(reply.sequence);
        if (reply.ok) waiter.resolve(reply.value); else waiter.reject(new Error(reply.code));
      }
    });
    void closed.then(() => reject(new Error('SYNTHETIC_CHILD_NOT_READY')));
  }), 'SYNTHETIC_CHILD_START_UNKNOWN');
  const call = <T>(operation: string, input: unknown = null): Promise<T> => {
    const id = ++sequence;
    return bounded(new Promise<T>((resolve, reject) => {
      if (exited || !child.connected) return reject(new Error('SYNTHETIC_CHILD_EXIT'));
      waiters.set(id, { resolve: value => resolve(value as T), reject });
      child.send({ sequence: id, operation, input }, error => { if (error) reject(error); });
    }), 'SYNTHETIC_CHILD_COMMAND_UNKNOWN').finally(() => { waiters.delete(id); });
  };
  t.after(async () => {
    if (!exited && child.connected) {
      try { await call('shutdown'); } catch { if (child.connected) child.disconnect(); }
    }
    await bounded(closed, 'SYNTHETIC_CHILD_CLEANUP_UNKNOWN');
  });
  await ready;
  return { call, closed, pid: child.pid };
}

for (const fault of ['exit', 'kill', 'before-commit-exit', 'after-commit-exit', 'commit-result-loss-before',
  'commit-result-loss-after', 'consumed-exit'] as const) test(`inbox wiring process: ${fault}, explicit reopen and no recovery dispatch`, async t => {
  const f = await fixture(t), port = await freePort(), first = await ownedChild(t);
  const boot = { root: f.root, keys: encodeKeys(f.keys), port, endpoint: f.model.endpoint, scopeId: null };
  const descriptor = await first.call<{ scopeId: string }>('boot', boot), client = tlsClient(t, port);
  const session = await login(client, () => first.call<{ code: string }>('pair'));
  const before = disk(f.root);
  const letter = await receive(client, session, `Synthetic process ${fault}\nOriginal body`);
  assert.deepEqual(disk(f.root), before); assert.equal(f.model.bodies.length, 0);
  const received = await first.call<ChatReceivedMetadata[]>('received'); assert.equal(received.length, 1);
  let saved: InboxCommitResult | undefined;
  if (fault.includes('commit')) {
    await first.call('arm', fault);
    await assert.rejects(first.call('save', received[0]!.reference), {
      message: fault.startsWith('commit-result-loss') ? 'COMMIT_UNKNOWN' : 'SYNTHETIC_CHILD_EXIT',
    });
    if (fault.startsWith('commit-result-loss')) {
      const status = await first.call<{ snapshot: TextInstanceSnapshot; commitFault: InboxCommitFaultEvidence | null }>('status');
      assert.equal(status.snapshot.state, 'RUN_ENDED');
      const settled = fault === 'commit-result-loss-after';
      assert.deepEqual(status.commitFault, {
        insertPreparations: 1, injections: 1, completedCommits: settled ? 1 : 0, transactionAtFault: !settled,
      });
      await assert.rejects(first.call('received'));
      await first.call('exit');
    }
  } else {
    saved = await first.call<InboxCommitResult>('save', received[0]!.reference);
    assert.equal(saved.receipt.state, 'COMMITTED');
    if (fault === 'consumed-exit') {
      f.model.plans.push({ choice: 'ENTER' });
      await first.call('consider', { requestId: 'process-enter' });
      await eventually(() => first.call<{ snapshot: TextInstanceSnapshot }>('status'), value => !value.snapshot.live.actualPending);
      await first.call('arm', fault);
      await assert.rejects(first.call('consider', { requestId: 'consumed-before-dispatch', identity: saved.receipt.identity }), /SYNTHETIC_CHILD_EXIT/);
    } else await first.call(fault);
  }
  const exit = await bounded(first.closed, 'SYNTHETIC_EXIT_UNKNOWN');
  if (fault === 'kill') assert(exit.signal === 'SIGKILL' || (process.platform === 'win32' && exit.code === 1));
  else assert.equal(exit.code, 73);
  const callsBefore = f.model.bodies.length;
  const second = await ownedChild(t), nextPort = await freePort();
  await second.call('boot', { ...boot, port: nextPort, scopeId: descriptor.scopeId });
  const status = await second.call<{ snapshot: TextInstanceSnapshot; calls: number }>('status');
  assert.equal(status.snapshot.live.state, 'AWAY'); assert.equal(status.calls, 0); assert.equal(f.model.bodies.length, callsBefore);
  const nextClient = tlsClient(t, nextPort), anonymous = await nextClient.call('GET', '/api/session', session);
  assert.equal(anonymous.body.state, 'anonymous'); assert.notEqual(anonymous.body.serverEpoch, session.epoch);
  const nextSession = await login(nextClient, () => second.call<{ code: string }>('pair'));
  assert.notEqual(nextSession.cookie, session.cookie); assert.notEqual(nextSession.csrf, session.csrf);
  const recovery = await second.call<InboxRecovery>('inspect');
  const absent = fault === 'before-commit-exit' || fault === 'commit-result-loss-before';
  assert.equal(recovery.records.length, absent ? 0 : 1);
  assert.deepEqual(await second.call('received'), []);
  if (!absent) {
    const record = recovery.records[0]!, identity = record.receipt.identity;
    assert.equal(identity.source.serverEpoch, session.epoch);
    assert(identity.source.sessionRef.includes(received[0]!.reference.sessionRef));
    assert(identity.source.sessionRef.includes(String(letter.receipt.messageId)));
    assert.equal(record.receipt.state, fault === 'consumed-exit' ? 'CONSUMED' : 'COMMITTED');
    assert.equal(record.input?.text ?? null, fault === 'consumed-exit' ? null : letter.body.text);
    f.model.plans.push({ choice: 'ENTER' });
    await second.call('consider', { requestId: 'reopen-enter', identity });
    await eventually(() => second.call<{ snapshot: TextInstanceSnapshot }>('status'), value => !value.snapshot.live.actualPending);
    assert.equal(f.model.input(callsBefore), null);
    if (fault === 'consumed-exit') {
      assert.equal(callsBefore, 1, 'crash occurred before any consuming model request');
      const denied = await second.call<{ kind: string }>('consider', { requestId: 'no-refund', identity });
      assert.equal(denied.kind, 'NOT_STARTED');
    } else {
      f.model.plans.push({ choice: 'SILENT' });
      const selected = await second.call<{ kind: string }>('consider', { requestId: 'explicit-recovered', identity });
      assert.equal(selected.kind, 'DECIDED');
      const body = f.model.input(callsBefore + 1) as { kind: string; input: { text: string } };
      assert.equal(body.kind, 'DURABLE_INBOX_INPUT'); assert.equal(body.input.text, letter.body.text);
      assert.equal((await second.call<InboxRecovery>('inspect')).records[0]!.receipt.state, 'CONSUMED');
    }
  }
  await second.call('shutdown'); await bounded(second.closed, 'SYNTHETIC_SECOND_EXIT_UNKNOWN');
});
