import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { AnchoredLiveChoiceReceiptContext } from '../src/anchored-published-memory-live-choice-host.ts';
import type { SourceRef } from '../src/contracts.ts';
import { PublishedMemoryLiveChoiceHostError } from '../src/published-memory-live-choice-host.ts';
import type { PublishedMemoryLiveChoiceConfig } from '../src/published-memory-live-choice-host.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import { assertDuplicateRefused, decision, emptySlots, until } from './fixtures/text-instance-launcher-child.ts';
import { receive } from './fixtures/text-instance-inbox-wiring.ts';
import { login, memoryFlowFixture, tlsClient } from './fixtures/text-instance-memory-flow.ts';

// Independent public-instance acceptance. Synthetic storage, TEST-ONLY TLS, explicit choices and
// the original raw final-send gate only. No real model, user data, social message or device operation.
const grant = (refs: readonly SourceRef[]): PublishedMemoryLiveChoiceConfig['contextGrant'] => ({
  purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: 'BOUND_ROUTE',
});
const hostRefusal = (code: string) => (error: unknown) => error instanceof PublishedMemoryLiveChoiceHostError
  && error.code === code;

function publish(instance: TextInstance, nativeId: string, exactText: string): SourceRef {
  const sourceRef = instance.admitSelected({ nativeId, exactText });
  const publication = approveTextInstanceMemory(instance, { nativeId, sourceRef, exactText }, { query: exactText, limit: 4 });
  assert.equal(publication.kind, 'PUBLISHED_REFERENCE');
  if (publication.kind !== 'PUBLISHED_REFERENCE') throw new Error('SYNTHETIC_PUBLICATION_REFERENCE_REQUIRED');
  assert.notEqual(publication.memoryRef.id, sourceRef.id);
  return publication.memoryRef;
}
function available(context: AnchoredLiveChoiceReceiptContext) {
  const view = context.read();
  assert.equal(view.kind, 'AVAILABLE');
  if (view.kind !== 'AVAILABLE') throw new Error('SYNTHETIC_RECEIPT_VIEW_REQUIRED');
  return view;
}
function payloads(messages: string) {
  return (JSON.parse(messages) as Array<{ role: string; content: string }>)
    .filter(message => message.role === 'user').map(message => JSON.parse(message.content) as Record<string, unknown>);
}
function payload(messages: string, purpose: string) {
  const matching = payloads(messages).filter(value => value.purpose === purpose);
  assert.equal(matching.length, 1, purpose);
  return matching[0]!;
}

// A late ACK crosses the first replacement, then a byte-identical replacement starts another empty
// receipt generation. All cycles use the same instance, original stream and raw object without ENTER again.
test('grant replacement: one live instance keeps its stream, participation, durable receipts and consumed budget', async t => {
  const f = await memoryFlowFixture(t, 'scripted');
  t.diagnostic(`GRANT_VERTICAL_SYNTHETIC_ROOT: ${f.root}`);
  const config = await f.config(), instance = await f.launch(config), descriptor = instance.descriptor;
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const oldContext = instance.openReceiptContext(), oldSelection = instance.select(emptySlots());
  t.after(() => oldContext.close());
  f.raw.answer(decision('ENTER'));
  assert.deepEqual(await instance.consider({ requestId: 'grant-before-enter', selection: oldSelection }),
    { kind: 'DECIDED', cycleId: 'grant-before-enter', choice: 'ENTER', delivery: null });
  await until(() => !instance.snapshot().live.actualPending);
  assert.equal(available(oldContext).entries[0]?.choice, 'ENTER');
  const enteredReceipt = instance.reconcileReceipt('grant-before-enter');
  assert.deepEqual(enteredReceipt, { kind: 'UNCHANGED',
    receipt: { state: 'completed_no_output', reserved: true, deliveryId: null } });

  const firstText = 'Synthetic public text before the grant changes.';
  f.raw.answer(decision('PUBLIC_TEXT', firstText));
  const firstResult = await instance.consider({ requestId: 'grant-before-public', selection: oldSelection });
  await until(() => !instance.snapshot().live.actualPending);
  assert.equal(firstResult.kind, 'DECIDED');
  if (firstResult.kind !== 'DECIDED') throw new Error('SYNTHETIC_PUBLIC_DECISION_REQUIRED');
  assert.equal(firstResult.choice, 'PUBLIC_TEXT');
  assert.equal(firstResult.delivery?.kind, 'UNKNOWN');
  const firstFrame = await stream.next('PUBLIC_TEXT');
  assert.equal(firstFrame.text, firstText);
  assert.equal(available(oldContext).entries[0]?.choice, 'PUBLIC_TEXT');
  assert.deepEqual(instance.reconcileReceipt('grant-before-public'), { kind: 'UNCHANGED',
    receipt: { state: 'taken', reserved: true, deliveryId: firstFrame.operationId } });

  const privateText = 'Synthetic grantvertical jade memory approved during the same running instance.';
  const memoryRef = publish(instance, 'grantvertical-jade-source', privateText);
  // Do not attempt an out-of-grant select here: that deliberately fences a PWS forever (third case).
  const inboundText = 'Synthetic same-route input retained across the grant replacement.';
  await receive(client, session, inboundText, 'live', ready);
  const before = instance.snapshot();
  assert.equal(before.state, 'OPEN'); assert.equal(before.live.state, 'PARTICIPATING');
  assert.equal(before.live.callsConsumed, 2);
  instance.replaceContextGrant(grant([memoryRef]));
  assert.deepEqual(instance.snapshot(), before, 'grant replacement cannot reset or relabel the original engine');
  assert.strictEqual(instance.descriptor, descriptor);
  assert.equal(oldContext.read().kind, 'UNAVAILABLE');
  const currentContext = instance.openReceiptContext();
  t.after(() => currentContext.close());
  assert.deepEqual(available(currentContext).entries, [], 'old lastCycle must not become a new-generation receipt');
  assert.equal(stream.ended(), false);
  const sameSession = await client.call('GET', '/api/session', session);
  assert.equal(sameSession.status, 200); assert.equal(sameSession.body.serverEpoch, session.epoch);

  // The existing application ACK and original request reconcile successfully, without entering the new view.
  const ack = async (frame: Record<string, unknown>) => {
    const response = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
      roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
    assert.equal(response.status, 200);
  };
  await ack(firstFrame);
  const firstAcknowledged = { kind: 'ACKNOWLEDGED',
    receipt: { state: 'acknowledged', reserved: true, deliveryId: firstFrame.operationId } };
  assert.deepEqual(instance.reconcileReceipt('grant-before-public'), firstAcknowledged);
  assert.deepEqual(available(currentContext).entries, [], 'late original ACK cannot relabel the prior cycle');
  assert.deepEqual(instance.reconcileReceipt('grant-before-enter'), enteredReceipt);

  const selected = instance.select({ ...emptySlots(), goal: memoryRef });
  assert.deepEqual(await instance.consider({ requestId: 'grant-old-selection', selection: oldSelection }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.deepEqual(await instance.consider({ requestId: 'grant-old-context', selection: selected, receiptContext: oldContext }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  for (const id of ['grant-old-selection', 'grant-old-context'])
    assert.deepEqual(instance.reconcileReceipt(id), { kind: 'UNCHANGED', receipt: null });
  assert.equal(f.raw.calls.length, 2); assert.equal(instance.snapshot().live.callsConsumed, 2);

  const secondText = 'Synthetic public text after explicit grant replacement.';
  f.raw.answer(decision('PUBLIC_TEXT', secondText));
  const secondResult = await instance.consider({ requestId: 'grant-after-public', selection: selected, receiptContext: currentContext });
  await until(() => !instance.snapshot().live.actualPending);
  assert.equal(secondResult.kind, 'DECIDED');
  if (secondResult.kind !== 'DECIDED') throw new Error('SYNTHETIC_PUBLIC_DECISION_REQUIRED');
  assert.equal(secondResult.choice, 'PUBLIC_TEXT'); assert.equal(secondResult.delivery?.kind, 'UNKNOWN');
  await until(() => stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length === 2);
  const secondFrame = stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT')[1]!;
  assert.equal(secondFrame.text, secondText);
  for (const key of ['serverEpoch', 'roomEpoch', 'streamId']) assert.equal(secondFrame[key], firstFrame[key]);
  assert.notEqual(secondFrame.operationId, firstFrame.operationId);
  const messages = f.raw.calls[2]!.messages, input = payloads(messages)[0]!.input as Record<string, unknown>;
  assert.equal(input.text, inboundText); assert.deepEqual(input.sender, config.contact.sender);
  assert.deepEqual(input.channel, config.contact.channel); assert.equal(input.serverEpoch, ready.serverEpoch);
  assert.equal(input.roomEpoch, ready.roomEpoch);
  assert.deepEqual(payload(messages, 'published-working-memory-for-live-choice').slots, {
    goal: { ref: memoryRef, kind: 'episode', basis: 'quotation', statement: privateText, validFrom: null, validTo: null },
    adoptedConclusion: null, openQuestion: null, nextStep: null,
  });
  assert.equal(payload(messages, 'previous-live-choice-receipt').entry, null);
  assert.equal(JSON.stringify(stream.frames).includes(privateText), false);
  assert.equal(JSON.stringify(instance.snapshot()).includes(privateText), false);
  await ack(secondFrame);
  const secondAcknowledged = { kind: 'ACKNOWLEDGED',
    receipt: { state: 'acknowledged', reserved: true, deliveryId: secondFrame.operationId } };
  assert.deepEqual(instance.reconcileReceipt('grant-after-public'), secondAcknowledged);
  assert.equal(available(currentContext).entries[0]?.durableState, 'acknowledged');
  for (const requestId of ['grant-before-enter', 'grant-before-public', 'grant-after-public'])
    assertDuplicateRefused(await instance.consider({ requestId, selection: selected }));
  assert.equal(f.raw.calls.length, 3); assert.equal(instance.snapshot().live.callsConsumed, 3);

  const beforeIdentical = instance.snapshot();
  instance.replaceContextGrant(grant([memoryRef]));
  assert.deepEqual(instance.snapshot(), beforeIdentical);
  assert.equal(currentContext.read().kind, 'UNAVAILABLE');
  const nextContext = instance.openReceiptContext();
  t.after(() => nextContext.close());
  assert.deepEqual(available(nextContext).entries, []);
  assert.deepEqual(instance.reconcileReceipt('grant-after-public'), secondAcknowledged);
  assert.deepEqual(available(nextContext).entries, []);
  f.raw.answer(decision('SILENT'));
  assert.deepEqual(await instance.consider({ requestId: 'grant-identical-next',
    selection: instance.select({ ...emptySlots(), goal: memoryRef }), receiptContext: nextContext }),
  { kind: 'DECIDED', cycleId: 'grant-identical-next', choice: 'SILENT', delivery: null });
  await until(() => !instance.snapshot().live.actualPending);
  assert.equal(instance.snapshot().live.callsConsumed, 4); assert.equal(instance.snapshot().live.state, 'PARTICIPATING');
  assert.deepEqual(f.raw.gates, [true, true, true, true]); assert.equal(f.model.bodies.length, 0);
  oldContext.close(); currentContext.close(); nextContext.close(); stream.expectEnd();
  assert.equal((await instance.close()).physicalPendingAtClose, false);
  await until(() => stream.ended());
  f.complete();
});

// The operator uses its real RawText HTTP implementation. The fixture withholds the HTTP response
// and ignores abort: a logical timeout cannot settle that original native Promise or refund its budget.
test('grant replacement: original UNKNOWN raw hold blocks replacement and its settled request remains consumed', async t => {
  const f = await memoryFlowFixture(t, 'ignored-abort');
  t.diagnostic(`GRANT_VERTICAL_UNKNOWN_ROOT_RETAINED: ${f.root}`);
  const config = await f.config();
  const instance = await f.launch({ ...config, choice: { ...config.choice, timeoutMs: 1000, hourly: 2 } });
  const context = instance.openReceiptContext(), originalSelection = instance.select(emptySlots());
  t.after(() => context.close());
  f.model.plans.push({ choice: 'ENTER' });
  assert.deepEqual(await instance.consider({ requestId: 'grant-held-enter', selection: originalSelection }),
    { kind: 'DECIDED', cycleId: 'grant-held-enter', choice: 'ENTER', delivery: null });
  await until(() => !instance.snapshot().live.actualPending);
  const memoryRef = publish(instance, 'grantvertical-held-source', 'Synthetic grantvertical quartz approved before the held request.');
  f.model.plans.push({ choice: 'SILENT', hold: true });
  const pending = instance.consider({ requestId: 'grant-held-unknown', selection: originalSelection });
  await until(() => f.model.releases.length === 1);
  assert.equal(f.model.bodies.length, 2);
  const busy = instance.snapshot();
  assert.equal(busy.live.logicalPending, true); assert.equal(busy.live.actualPending, true);
  assert.equal(busy.live.callsConsumed, 2);
  assert.throws(() => instance.replaceContextGrant(grant([memoryRef])), hostRefusal('BUSY'));
  assert.deepEqual(instance.snapshot(), busy);

  const outcome = await pending;
  assert.deepEqual(outcome, { kind: 'UNKNOWN', cycleId: 'grant-held-unknown', code: 'TIMEOUT' });
  const held = instance.snapshot();
  assert.equal(held.live.logicalPending, false); assert.equal(held.live.actualPending, true);
  assert.equal(held.live.state, 'PARTICIPATING'); assert.equal(held.live.callsConsumed, 2);
  const originalReceipt = { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId: null } };
  assert.deepEqual(instance.reconcileReceipt('grant-held-unknown'), originalReceipt);
  assert.equal(available(context).entries[0]?.unknownCode, 'TIMEOUT');
  assert.throws(() => instance.replaceContextGrant(grant([memoryRef])), hostRefusal('BUSY'));
  assert.deepEqual(instance.snapshot(), held);
  assert.deepEqual(await instance.consider({ requestId: 'grant-during-physical-hold', selection: originalSelection }),
    { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.model.bodies.length, 2); assert.equal(instance.snapshot().live.callsConsumed, 2);

  // Only the original HTTP response completion releases the original raw permit.
  f.model.releases.shift()!();
  await until(() => !instance.snapshot().live.actualPending);
  const settled = instance.snapshot();
  assert.deepEqual(settled.live.lastCycle, held.live.lastCycle);
  assert.equal(settled.live.callsConsumed, 2);
  instance.replaceContextGrant(grant([memoryRef]));
  assert.deepEqual(instance.snapshot(), settled);
  assert.equal(context.read().kind, 'UNAVAILABLE');
  const fresh = instance.openReceiptContext();
  t.after(() => fresh.close());
  assert.deepEqual(available(fresh).entries, []);
  const selected = instance.select({ ...emptySlots(), goal: memoryRef });
  assertDuplicateRefused(await instance.consider({ requestId: 'grant-held-unknown', selection: selected }));
  assert.deepEqual(instance.reconcileReceipt('grant-held-unknown'), originalReceipt);
  assert.deepEqual(available(fresh).entries, []);
  assert.equal(f.model.bodies.length, 2); assert.equal(instance.snapshot().live.callsConsumed, 2);

  // Total capacity remains 16: this specifically exercises the already-consumed original hourly=2 budget.
  f.model.plans.push({ choice: 'SILENT' });
  assert.deepEqual(await instance.consider({ requestId: 'grant-hourly-not-reset', selection: selected }),
    { kind: 'UNKNOWN', cycleId: 'grant-hourly-not-reset', code: 'RAW_FAILURE' });
  await until(() => !instance.snapshot().live.actualPending);
  assert.equal(f.model.bodies.length, 2, 'no third HTTP request may pass the original final-send budget gate');
  assert.equal(instance.snapshot().live.callsConsumed, 2);
  assert.deepEqual(instance.reconcileReceipt('grant-hourly-not-reset'), { kind: 'UNCHANGED',
    receipt: { state: 'unknown', reserved: false, deliveryId: null } });
  assert.deepEqual(instance.reconcileReceipt('grant-held-unknown'), originalReceipt);
  assert.deepEqual(outcome, { kind: 'UNKNOWN', cycleId: 'grant-held-unknown', code: 'TIMEOUT' });
  context.close(); fresh.close();
  assert.equal((await instance.close()).physicalPendingAtClose, false);
  // Deliberately omit f.complete(): retain this case's original UNKNOWN evidence after owned handles close.
});

test('grant replacement: an approved memory outside the old grant cannot revive its permanently fenced PWS', async t => {
  const f = await memoryFlowFixture(t, 'scripted');
  t.diagnostic(`GRANT_VERTICAL_FENCE_ROOT: ${f.root}`);
  const instance = await f.launch(await f.config());
  const memoryRef = publish(instance, 'grantvertical-fenced-source', 'Synthetic grantvertical opal needs a new explicit grant.');
  assert.throws(() => instance.select({ ...emptySlots(), goal: memoryRef }), hostRefusal('SELECTION_REFUSED'));
  const fenced = instance.snapshot();
  assert.throws(() => instance.replaceContextGrant(grant([memoryRef])), hostRefusal('GRANT_REFUSED'));
  assert.deepEqual(instance.snapshot(), fenced);
  assert.throws(() => instance.select(emptySlots()), hostRefusal('SELECTION_REFUSED'));
  assert.equal(instance.snapshot().state, 'OPEN'); assert.equal(instance.snapshot().live.callsConsumed, 0);
  assert.equal(f.raw.calls.length, 0); assert.equal(f.model.bodies.length, 0);
  assert.equal((await instance.close()).physicalPendingAtClose, false);
  f.complete();
});
