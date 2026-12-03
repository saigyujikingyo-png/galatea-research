import assert from 'node:assert/strict';
import { mock } from 'node:test';
import type { KeySet } from '../../src/anchored-codec.ts';
import type { TextInstance } from '../../src/text-instance-launcher.ts';
import { createTextInstanceOperator } from '../../src/text-instance-operator.ts';
import { TextInstanceInboxJournal } from '../../src/text-instance-inbox-journal.ts';
import type { InboxIdentity, InboxDisposition } from '../../src/text-instance-inbox-journal.ts';
import type { ChatInputReference } from '../../src/chat-http-service.ts';
import { admission, emptySlots } from './text-instance-launcher-child.ts';
import type { encodeKeys } from './text-instance-launcher-child.ts';
import { injectInboxCommitResultLoss, launchConfig, operatorConfig } from './text-instance-inbox-wiring.ts';

type Boot = { root: string; keys: ReturnType<typeof encodeKeys>; port: number; endpoint: string; scopeId: string | null };
type Command = { sequence: number; operation: string; input: unknown };
let instance: TextInstance | undefined, fault = '', calls = 0;
let commitFault: ReturnType<typeof injectInboxCommitResultLoss> | undefined;
const memory = admission(), nonce = process.argv[2];
assert(nonce && process.send);
process.once('disconnect', () => process.exit(125));
setTimeout(() => process.exit(124), 55_000).unref();
const commit = TextInstanceInboxJournal.prototype.commit, dispose = TextInstanceInboxJournal.prototype.dispose;
TextInstanceInboxJournal.prototype.commit = function(input) {
  if (fault === 'before-commit-exit') process.exit(73);
  const result = commit.call(this, input);
  if (fault === 'after-commit-exit') process.exit(73);
  return result;
};
TextInstanceInboxJournal.prototype.dispose = function(identity, disposition) {
  const result = dispose.call(this, identity, disposition);
  if (fault === 'consumed-exit' && disposition.kind === 'CONSUMED') process.exit(73);
  return result;
};

async function command(operation: string, input: unknown): Promise<unknown> {
  if (operation === 'boot') {
    const boot = input as Boot;
    assert.equal(instance, undefined); assert.match(boot.endpoint, /^http:\/\/127\.0\.0\.1:\d+\/v1\/chat\/completions$/);
    const keys: KeySet = { version: 2, keyEpoch: boot.keys.keyEpoch, storageDEK: Buffer.from(boot.keys.storageDEK, 'base64'),
      ingressKey: Buffer.from(boot.keys.ingressKey, 'base64') };
    const operator = createTextInstanceOperator(operatorConfig(boot.endpoint), { fetch: ((url, init) => {
      assert.equal(String(url), boot.endpoint); calls++; return fetch(url, init);
    }) as typeof fetch });
    instance = await operator.launch(launchConfig(boot.root, keys, boot.port, memory, boot.scopeId));
    return instance.descriptor;
  }
  assert(instance);
  if (operation === 'pair') return instance.issuePairingCode();
  if (operation === 'received') return instance.inbox!.received();
  if (operation === 'save') {
    try { return instance.inbox!.save(input as ChatInputReference); }
    finally { mock.restoreAll(); }
  }
  if (operation === 'inspect') return instance.inbox!.inspect();
  if (operation === 'status') return { snapshot: instance.snapshot(), calls, commitFault: commitFault?.() ?? null };
  if (operation === 'dispose') { const value = input as { identity: InboxIdentity; disposition: InboxDisposition };
    return instance.inbox!.dispose(value.identity, value.disposition); }
  if (operation === 'consider') {
    const value = input as { requestId: string; identity?: InboxIdentity };
    const request = { requestId: value.requestId, selection: instance.select(emptySlots()) };
    return value.identity ? instance.considerInbox(request, value.identity) : instance.consider(request);
  }
  if (operation === 'arm') {
    fault = String(input);
    if (fault.startsWith('commit-result-loss-')) {
      assert.equal(commitFault, undefined);
      commitFault = injectInboxCommitResultLoss(mock, fault === 'commit-result-loss-after');
    }
    return { armed: fault };
  }
  if (operation === 'close') return instance.close();
  if (operation === 'kill' || operation === 'exit') return { pid: process.pid };
  if (operation === 'shutdown') { await instance.close(); memory.close(); return { closed: true }; }
  throw new Error('INVALID_SYNTHETIC_COMMAND');
}
process.on('message', (request: Command) => {
  void command(request.operation, request.input).then(value => {
    process.send!({ sequence: request.sequence, ok: true, value }, () => {
      if (request.operation === 'shutdown') process.exit(0);
      if (request.operation === 'exit') process.exit(73);
      if (request.operation === 'kill') process.kill(process.pid, 'SIGKILL');
    });
  }, (error: unknown) => process.send!({ sequence: request.sequence, ok: false,
    code: typeof (error as { code?: unknown }).code === 'string' ? (error as { code: string }).code : 'SYNTHETIC_COMMAND_FAILED' }));
});
process.send({ ready: true, nonce, pid: process.pid, ppid: process.ppid });
