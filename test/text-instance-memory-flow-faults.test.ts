import assert from 'node:assert/strict';
import { createHmac, randomUUID } from 'node:crypto';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { ANCHORED_FORMAT, decodeStage, readBounded } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import type { TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
import { authorityConfig, assertDuplicateRefused, decision, emptySlots, until, VAULT_ID } from './fixtures/text-instance-launcher-child.ts';
import { authorityCommitFault, login, memoryFlowFixture, readMemoryFlowAuthority, tlsClient } from './fixtures/text-instance-memory-flow.ts';
import type { MemoryFlowCommitPhase } from './fixtures/text-instance-memory-flow.ts';

const quote = { nativeId: 'synthetic-fault-quote', exactText: 'Synthetic silver memory, explicitly approved.' };
const lookup = { query: 'silver', limit: 4 };

function assertFault(fault: ReturnType<typeof authorityCommitFault>, phase: MemoryFlowCommitPhase, afterCommit: boolean) {
  const evidence = fault.evidence();
  assert.equal(evidence.injections, 1); assert.equal(evidence.phaseAtFault, phase);
  assert.equal(evidence.transactionAtFault, !afterCommit);
  assert.equal(evidence.previewRollbacks, phase === 'READ' ? 0 : 1);
  const writes = ['PREPARED', 'FINALIZE', 'GUARD'];
  const phases = phase === 'READ' ? ['READ'] : writes.slice(0, writes.indexOf(phase) + 1);
  assert.deepEqual(evidence.phases.filter(value => phase === 'READ' || value !== 'READ'), phases);
  assert.deepEqual(evidence.nativeCommits.filter(value => phase === 'READ' || value !== 'READ'),
    afterCommit ? phases : phases.slice(0, -1));
  assert(evidence.durableAtFault);
  if (phase === 'READ') assert.equal(evidence.pending, null);
  else { assert(evidence.pending); assert.equal(evidence.pending.kind, 'write'); }
  return evidence;
}

function durableReceipt(config: TextInstanceOperatorLaunchConfig, requestId: string, operationId?: string) {
  const authority = readMemoryFlowAuthority(config.authority.directory, operationId), head = authority.row.head;
  assert(head); assert.equal(head.format, ANCHORED_FORMAT); assert.equal(head.vaultId, config.vault.vaultId);
  assert.equal(resolve(head.directory), resolve(config.vault.directory));
  const decoded = decodeStage(Buffer.from(JSON.stringify({ format: ANCHORED_FORMAT, head,
    checkpoint: readBounded(join(head.directory, `checkpoint-${head.sequence}.bin`)).toString('base64'),
    record: readBounded(join(head.directory, `record-${head.sequence}.bin`)).toString('base64') })),
  config.vault.keys, config.vault.maxCalls);
  try {
    const safety = decoded.state.safety;
    const key = createHmac('sha256', config.vault.keys.ingressKey).update(JSON.stringify(['ingress', requestId])).digest('hex');
    const entries = safety.ingress.filter(entry => entry.key === key);
    assert.equal(entries.length, 1);
    return { authority, operationId: decoded.record.operationId, entry: { ...entries[0]! }, reserved: safety.reserved,
      maxCalls: safety.maxCalls, ingressCount: safety.ingress.length, lastAcknowledgedDeliveryId: safety.lastAcknowledgedDeliveryId };
  } finally { decoded.image.fill(0); }
}

async function delivered(t: TestContext) {
  const f = await memoryFlowFixture(t, 'scripted'), config = await f.config(), instance = await f.launch(config);
  const client = tlsClient(t, config.tls.port), session = await login(client, instance.issuePairingCode);
  const stream = await client.events(session); await stream.next('READY');
  const requestId = 'synthetic-public-before-memory-close';
  f.raw.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter-before-public', selection: instance.select(emptySlots()) })).kind, 'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  f.raw.answer(decision('PUBLIC_TEXT', 'Synthetic public text.'));
  const delivery = await instance.consider({ requestId, selection: instance.select(emptySlots()) });
  assert.equal(delivery.kind, 'DECIDED');
  if (delivery.kind !== 'DECIDED') throw new Error('SYNTHETIC_PUBLIC_DELIVERY_MISSING');
  assert.equal(delivery.delivery?.kind, 'UNKNOWN');
  await until(() => !instance.snapshot().live.actualPending);
  const frame = await stream.next('PUBLIC_TEXT');
  const sourceRef = instance.admitSelected(quote), publication = approveTextInstanceMemory(instance, { ...quote, sourceRef }, lookup);
  assert.equal(publication.kind, 'PUBLISHED_REFERENCE');
  if (publication.kind !== 'PUBLISHED_REFERENCE') throw new Error('SYNTHETIC_MEMORY_MISSING');
  const authority = LocalSqliteAuthority.open(authorityConfig(f.root));
  try {
    const before = authority.inspect(VAULT_ID);
    const ack = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
      roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
    assert.equal(ack.status, 200);
    assert.deepEqual(authority.inspect(VAULT_ID), before, 'HTTP acceptance does not commit durable ACK');
  } finally { authority.close(); }
  return { ...f, launchConfig: config, instance, client, session, publication, delivery, stream, requestId, frame };
}

for (const reconcile of [false, true]) test(`memory flow: HTTP ACK then explicit close, durable reconciliation chosen=${reconcile}`, async t => {
  const f = await delivered(t);
  const acknowledged = { kind: 'ACKNOWLEDGED', receipt: { state: 'acknowledged', reserved: true, deliveryId: f.frame.operationId } };
  if (reconcile) assert.deepEqual(f.instance.reconcileReceipt(f.requestId), acknowledged);
  assert.equal(f.delivery.delivery?.kind, 'UNKNOWN');
  f.stream.expectEnd(); await f.instance.close();
  assert.deepEqual(f.instance.reconcileReceipt(f.requestId), { kind: 'UNKNOWN', code: 'DURABLE_UNAVAILABLE' });
  const next = await f.launch(await f.config(f.instance.descriptor.scopeId, [f.publication.memoryRef]));
  assert.equal(next.snapshot().live.state, 'AWAY');
  assert.deepEqual(next.reconcileReceipt(f.requestId), reconcile ? acknowledged : { kind: 'UNCHANGED',
    receipt: { state: 'unknown', reserved: true, deliveryId: f.frame.operationId } });
  assertDuplicateRefused(await next.consider({ requestId: f.requestId, selection: next.select(emptySlots()) }));
  assert.equal(f.raw.calls.length, 2); assert.equal(next.snapshot().live.callsConsumed, 2);
  assert.equal(f.delivery.delivery?.kind, 'UNKNOWN');
  f.complete();
});

for (const afterCommit of [false, true]) test(`memory flow: actual authority publication PREPARED COMMIT fault afterCommit=${afterCommit} ends dispatch`, async t => {
  const f = await memoryFlowFixture(t), config = await f.config(), instance = await f.launch(config);
  const sourceRef = instance.admitSelected(quote), selection = instance.select(emptySlots());
  let before: ReturnType<typeof readMemoryFlowAuthority> | undefined;
  const fault = authorityCommitFault(t.mock, config.authority.directory, 'PREPARED', afterCommit), publish = MemoryStore.prototype.publish;
  t.mock.method(MemoryStore.prototype, 'publish', function(this: MemoryStore, ...args: Parameters<MemoryStore['publish']>) {
    before = readMemoryFlowAuthority(config.authority.directory);
    fault.arm(); return publish.apply(this, args);
  });
  try {
    assert.throws(() => approveTextInstanceMemory(instance, { ...quote, sourceRef }, lookup), { code: 'OPERATION_REFUSED' });
  } finally { t.mock.restoreAll(); }
  const evidence = assertFault(fault, 'PREPARED', afterCommit);
  assert(before); assert.equal(before.row.status, 'ACTIVE');
  assert.deepEqual(evidence.durableAtFault, { row: afterCommit
    ? { status: 'PREPARED', head: before.row.head, pending: evidence.pending } : before.row, receipt: null });
  assert.deepEqual(readMemoryFlowAuthority(config.authority.directory, evidence.pending!.operationId), evidence.durableAtFault);
  assert.equal(instance.snapshot().state, 'RUN_ENDED');
  assert.deepEqual(await instance.consider({ requestId: 'after-publication-storage-fault', selection }), { kind: 'NOT_STARTED', code: 'CLOSED' });
  assert.equal(f.model.bodies.length, 0);
  f.complete();
});

test('memory flow: publication is preserved separately when the actual authority recall transaction fails', async t => {
  const f = await memoryFlowFixture(t), config = await f.config(), instance = await f.launch(config);
  const sourceRef = instance.admitSelected(quote), selection = instance.select(emptySlots());
  const fault = authorityCommitFault(t.mock, config.authority.directory, 'READ', false), search = MemoryStore.prototype.search;
  t.mock.method(MemoryStore.prototype, 'search', function(this: MemoryStore, ...args: Parameters<MemoryStore['search']>) {
    fault.arm(); return search.apply(this, args);
  });
  let publication: ReturnType<typeof approveTextInstanceMemory>;
  try { publication = approveTextInstanceMemory(instance, { ...quote, sourceRef }, lookup); }
  finally { t.mock.restoreAll(); }
  assert.equal(publication.kind, 'REFERENCE_UNAVAILABLE');
  if (publication.kind !== 'REFERENCE_UNAVAILABLE') throw new Error('SYNTHETIC_EXPECTED_RECALL_FAULT');
  assert.equal(publication.reason, 'RECALL_REFUSED'); assert.equal(publication.recallCode, 'OPERATION_REFUSED');
  assert.equal(publication.approval.currentStatus, 'active'); assert.equal(publication.memoryRef, null);
  const evidence = assertFault(fault, 'READ', false);
  assert.equal(evidence.durableAtFault!.row.status, 'ACTIVE');
  assert.deepEqual(readMemoryFlowAuthority(config.authority.directory), evidence.durableAtFault);
  assert.equal(instance.snapshot().state, 'RUN_ENDED');
  assert.deepEqual(await instance.consider({ requestId: 'after-recall-storage-fault', selection }), { kind: 'NOT_STARTED', code: 'CLOSED' });
  assert.equal(f.model.bodies.length, 0); await instance.close();
  const next = await f.launch(await f.config(instance.descriptor.scopeId));
  const recalled = next.recall(lookup);
  assert.equal(recalled.length, 1); assert.equal(recalled[0]!.id, publication.approval.id);
  assert.deepEqual(recalled[0]!.sourceRefs, [sourceRef]);
  f.complete();
});

for (const phase of ['PREPARED', 'FINALIZE', 'GUARD'] as const) for (const afterCommit of [false, true])
test(`memory flow: durable ACK ${phase} COMMIT fault afterCommit=${afterCommit} preserves UNKNOWN and stops new dispatch`, async t => {
  const f = await delivered(t), selection = f.instance.select(emptySlots());
  const before = durableReceipt(f.launchConfig, f.requestId);
  assert.equal(before.entry.state, 'taken'); assert.equal(before.entry.reserved, true);
  assert.equal(before.entry.deliveryId, f.frame.operationId); assert.equal(before.reserved, 2);
  assert.equal(f.instance.snapshot().live.callsConsumed, 2); assert.equal(f.raw.calls.length, 2);
  const fault = authorityCommitFault(t.mock, f.launchConfig.authority.directory, phase, afterCommit);
  let outcome: ReturnType<TextInstanceReceipt>;
  f.stream.expectEnd();
  try { fault.arm(); outcome = f.instance.reconcileReceipt(f.requestId); }
  finally { t.mock.restoreAll(); }
  const letter = phase === 'GUARD' ? await f.client.call('POST', '/api/inbox', f.session, { version: 1,
    serverEpoch: f.session.epoch, clientMessageId: randomUUID(), text: 'Synthetic letter after ACK guard fault.' }) : null;
  const evidence = assertFault(fault, phase, afterCommit), pending = evidence.pending!;
  assert.deepEqual(outcome, { kind: 'UNKNOWN', code: 'DURABLE_UNAVAILABLE' });
  const durable = durableReceipt(f.launchConfig, f.requestId, pending.operationId);
  assert.deepEqual(durable.authority, evidence.durableAtFault);
  const committedAck = phase === 'GUARD' || (phase === 'FINALIZE' && afterCommit);
  assert.equal(durable.authority.row.status, committedAck || (phase === 'PREPARED' && !afterCommit) ? 'ACTIVE' : 'PREPARED');
  assert.deepEqual(durable.authority.row.head, committedAck ? pending.newHead : before.authority.row.head);
  assert.deepEqual(durable.entry, { ...before.entry, state: committedAck ? 'acknowledged' : 'taken' });
  assert.equal(durable.reserved, before.reserved); assert.equal(durable.maxCalls, before.maxCalls);
  assert.equal(durable.ingressCount, before.ingressCount);
  assert.equal(durable.lastAcknowledgedDeliveryId, committedAck ? f.frame.operationId : before.lastAcknowledgedDeliveryId);
  if (committedAck) {
    assert.equal(durable.operationId, pending.operationId);
    assert.equal(durable.authority.row.pending, null);
    assert.equal(durable.authority.receipt?.operationId, pending.operationId);
    assert.deepEqual(durable.authority.receipt?.newHead, pending.newHead);
  } else {
    assert.equal(durable.operationId, before.operationId); assert.equal(durable.authority.receipt, null);
  }
  if (letter !== null) assert.deepEqual({ status: letter.status, body: letter.body },
    { status: 503, body: { version: 1, serverEpoch: f.session.epoch, error: { code: 'UNAVAILABLE' } } });
  assert.equal(f.delivery.delivery?.kind, 'UNKNOWN');
  assert.equal(f.raw.calls.length, 2); assert.equal(f.instance.snapshot().live.callsConsumed, 2);
  f.raw.answer(decision('SILENT'));
  const subsequent = await f.instance.consider({ requestId: `after-ack-${phase.toLowerCase()}-storage-fault`, selection });
  await until(() => !f.instance.snapshot().live.actualPending);
  const snapshot = f.instance.snapshot();
  assert.deepEqual({ subsequent, state: snapshot.state, calls: f.raw.calls.length, consumed: snapshot.live.callsConsumed,
    durable: durableReceipt(f.launchConfig, f.requestId, pending.operationId) },
  { subsequent: { kind: 'NOT_STARTED', code: 'CLOSED' }, state: 'RUN_ENDED', calls: 2, consumed: 2, durable });
  assert.equal(f.delivery.delivery?.kind, 'UNKNOWN'); assert.equal(outcome.kind, 'UNKNOWN');
  f.complete();
});

type TextInstanceReceipt = import('../src/text-instance-launcher.ts').TextInstance['reconcileReceipt'];
