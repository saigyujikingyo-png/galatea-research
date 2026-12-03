import assert from 'node:assert/strict';
import { createServer } from 'node:https';
import type { ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { test } from 'node:test';
import type { AnchoredLiveDeliveryResult } from '../src/anchored-published-memory-live-choice-host.ts';
import type { TextInstanceCloseReport } from '../src/text-instance-launcher.ts';
import { CERT, KEY, assertDuplicateRefused, decision } from './fixtures/text-instance-launcher-child.ts';
import { bounded, eventually, scenario, tlsClient } from './fixtures/text-instance-process-recovery-driver.ts';
import type { Status } from './fixtures/text-instance-process-recovery-driver.ts';

const limits = { timeout: 120_000 };
type Scenario = ReturnType<typeof scenario>;
type Launch = Awaited<ReturnType<Scenario['boot']>>;
const unknownReceipt = (deliveryId: unknown = null) => ({ kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId } });

async function fresh(fixture: Scenario, previous: Launch) {
  const instance = await fixture.spawn('launcher');
  assert.deepEqual(await instance.call('boot', { ...previous.config, scopeId: previous.scopeId }), { scopeId: previous.scopeId });
  assert.notEqual(instance.identity!.incarnation, previous.instance.identity!.incarnation);
  const opened = await instance.call<Status>('status');
  assert.equal(opened.snapshot.state, 'OPEN');
  assert.equal(opened.rawCalls, 0);
  assert.equal(opened.diagnostics, null);
  return instance;
}

for (const fault of ['exit', 'SIGKILL'] as const) {
  test(`owner ${fault} during native HTTP body read cold-opens the same scope without refund or retry`, limits, async context => {
    const fixture = scenario(context), provider = await fixture.spawn('provider');
    await provider.call('enqueue', { kind: 'hold', content: decision('REST') });
    const first = await fixture.boot(provider);
    const pending = first.instance.call('consider', 'crashed-request').then(
      () => 'UNEXPECTED_BUSINESS_RESULT', () => 'PROCESS_RESULT_UNKNOWN');
    const held = await provider.event('held'); assert.equal(held.requests, 1); assert(Number(held.bytes) > 0);
    const before = await eventually(() => first.instance.call<Status>('status'), status => status.diagnostics?.bytesRead === 12);
    assert.equal(before.snapshot.live.callsConsumed, 1);
    assert.equal(before.snapshot.live.actualPending, true);
    assert.equal(before.diagnostics?.settled, false);
    const exit = await first.instance.fault(fault);
    assert.equal(await pending, 'PROCESS_RESULT_UNKNOWN');
    await provider.event('response-close');
    const reopened = await fresh(fixture, first);
    assert.deepEqual(await reopened.call('receipt', 'crashed-request'), unknownReceipt());
    assertDuplicateRefused(await reopened.call<AnchoredLiveDeliveryResult>('consider', 'crashed-request'));
    const after = await reopened.call<Status>('status');
    assert.equal(after.snapshot.live.callsConsumed, 1); assert.equal(after.rawCalls, 0);
    const stats = await provider.call('stats'); assert.equal(stats.requests, 1); assert.equal(stats.finished, 0);
    context.diagnostic(JSON.stringify({ platform: process.platform, arch: process.arch, node: process.version, fault, exit,
      scopePreserved: true, business: 'UNKNOWN', rawRequests: 1 }));
  });
}

test('provider SIGKILL truncates native HTTP, settles RAW_FAILURE and preserves the consumed request on cold open', limits, async context => {
  const fixture = scenario(context), provider = await fixture.spawn('provider');
  await provider.call('enqueue', { kind: 'hold', content: decision('REST') });
  const first = await fixture.boot(provider);
  const pending = first.instance.call('consider', 'provider-failure');
  await provider.event('held');
  await eventually(() => first.instance.call<Status>('status'), status => status.diagnostics?.bytesRead === 12);
  await provider.fault('SIGKILL');
  assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: 'provider-failure', code: 'RAW_FAILURE' });
  const settled = await eventually(() => first.instance.call<Status>('status'), status => !status.snapshot.live.actualPending);
  assert.equal(settled.diagnostics?.settled, true); assert.equal(settled.diagnostics?.eofObserved, false);
  assert.equal(settled.snapshot.live.callsConsumed, 1); assert.equal(settled.rawCalls, 1);
  assert.deepEqual(await first.instance.call('receipt', 'provider-failure'), unknownReceipt());
  assertDuplicateRefused(await first.instance.call<AnchoredLiveDeliveryResult>('consider', 'provider-failure'));
  await first.instance.call('close');
  const reopened = await fresh(fixture, first);
  assert.deepEqual(await reopened.call('receipt', 'provider-failure'), unknownReceipt());
  assertDuplicateRefused(await reopened.call<AnchoredLiveDeliveryResult>('consider', 'provider-failure'));
  const status = await reopened.call<Status>('status');
  assert.equal(status.snapshot.live.callsConsumed, 1); assert.equal(status.rawCalls, 0);
});

test('pause and close retain a real unclosed HTTP socket and raw lease until cancellation physically settles', limits, async context => {
  const fixture = scenario(context), provider = await fixture.spawn('provider');
  await provider.call('enqueue', { kind: 'reply', content: decision('ENTER') });
  await provider.call('enqueue', { kind: 'hold', content: decision('PUBLIC_TEXT', 'SYNTHETIC_LATE_NEVER_PUBLISHED') });
  const first = await fixture.boot(provider, null, 'withheld-cancel');
  const client = tlsClient(context, first.port), session = await client.login(first.instance), stream = await client.events(session);
  await stream.next('READY');
  assert.equal((await first.instance.call('consider', 'enter-before-cancel')).kind, 'DECIDED');
  await eventually(() => first.instance.call<Status>('status'), status => !status.snapshot.live.actualPending);
  const pending = first.instance.call('consider', 'cancelled-public');
  await provider.event('held');
  await eventually(() => first.instance.call<Status>('status'), status => status.diagnostics?.bytesRead === 12);
  await first.instance.call('pause');
  assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: 'cancelled-public', code: 'PAUSED' });
  assert.deepEqual(await first.instance.event('cancel-wait'), { socketDestroyed: false });
  const paused = await first.instance.call<Status>('status');
  assert.equal(paused.snapshot.live.logicalPending, false); assert.equal(paused.snapshot.live.actualPending, true);
  assert.equal(paused.diagnostics?.abortObserved, true); assert.equal(paused.diagnostics?.settled, false);
  assert.equal(paused.diagnostics?.cancelState, 'PENDING');
  assert(Number((await provider.call('stats')).sockets) > 0);
  await first.instance.call('resume');
  await assert.rejects(first.instance.call('consider', 'not-reserved-while-busy'), /^Error: BUSY$/u);
  stream.expectEnd();
  const closed = await first.instance.call<TextInstanceCloseReport>('close');
  assert.equal(closed.physicalPendingAtClose, true); assert.equal(closed.live.actualPending, true);
  assert.equal((await first.instance.call<Status>('status')).snapshot.state, 'CLOSED');
  await assert.rejects(first.instance.call('reopen'), /^Error: RAW_HELD$/u);
  assert.equal((await provider.call('stats')).requests, 2);
  await provider.call('finish');
  await first.instance.event('transport-close-2');
  const settled = await eventually(() => first.instance.call<Status>('status'), status => !status.snapshot.live.actualPending);
  assert.equal(settled.diagnostics?.settled, true); assert.equal(settled.diagnostics?.cancelState, 'FULFILLED');
  assert.equal(settled.diagnostics?.eofObserved, false); assert.equal(settled.rawCalls, 2);
  assert.deepEqual(await first.instance.call('reopen'), { scopeId: first.scopeId });
  assert.deepEqual(await first.instance.call('receipt', 'cancelled-public'), unknownReceipt());
  assertDuplicateRefused(await first.instance.call<AnchoredLiveDeliveryResult>('consider', 'cancelled-public'));
  const after = await first.instance.call<Status>('status');
  assert.equal(after.snapshot.live.callsConsumed, 2); assert.equal(after.rawCalls, 2);
  await eventually(async () => stream.ended(), ended => ended);
  assert.deepEqual(stream.frames.map(frame => frame.kind), ['READY']);
  assert.equal((await provider.call('stats')).requests, 2);
});

for (const boundary of ['NO_ACK', 'HTTP_ACK_ONLY', 'RECONCILED_ACK'] as const) {
  test(`SIGKILL after PUBLIC at ${boundary} preserves the exact durable receipt and rejects old ACK after reopen`, limits, async context => {
    const fixture = scenario(context), provider = await fixture.spawn('provider');
    await provider.call('enqueue', { kind: 'reply', content: decision('ENTER') });
    await provider.call('enqueue', { kind: 'reply', content: decision('PUBLIC_TEXT', 'SYNTHETIC_PUBLIC_BEFORE_CRASH') });
    const first = await fixture.boot(provider), client = tlsClient(context, first.port);
    const session = await client.login(first.instance), stream = await client.events(session);
    await stream.next('READY');
    assert.equal((await first.instance.call('consider', 'enter-before-crash')).kind, 'DECIDED');
    await eventually(() => first.instance.call<Status>('status'), status => !status.snapshot.live.actualPending);
    assert.equal((await first.instance.call('consider', 'public-before-crash')).kind, 'DECIDED');
    const frame = await stream.next('PUBLIC_TEXT');
    assert.equal(frame.text, 'SYNTHETIC_PUBLIC_BEFORE_CRASH');
    await eventually(() => first.instance.call<Status>('status'), status => !status.snapshot.live.actualPending);
    const ack = { version: 1, serverEpoch: frame.serverEpoch, roomEpoch: frame.roomEpoch,
      streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce };
    if (boundary !== 'NO_ACK') {
      const accepted = await client.call('POST', '/api/live/acks', session, ack);
      assert.equal(accepted.status, 200); assert.equal(accepted.body.kind, 'CLIENT_REPORTED_RECEIVED');
    }
    if (boundary === 'RECONCILED_ACK') assert.deepEqual(await first.instance.call('receipt', 'public-before-crash'),
      { kind: 'ACKNOWLEDGED', receipt: { state: 'acknowledged', reserved: true, deliveryId: frame.operationId } });
    stream.expectEnd();
    await first.instance.fault('SIGKILL');
    await eventually(async () => stream.ended(), ended => ended);
    const reopened = await fresh(fixture, first), nextClient = tlsClient(context, first.port), nextSession = await nextClient.login(reopened);
    assert.notEqual(nextSession.epoch, session.epoch);
    const nextStream = await nextClient.events(nextSession); await nextStream.next('READY');
    const oldSession = await nextClient.call('POST', '/api/live/acks', session, ack);
    assert.equal(oldSession.status, 401);
    const stale = await nextClient.call('POST', '/api/live/acks', nextSession, ack);
    assert.equal(stale.status, 409); assert.deepEqual(stale.body.error, { code: 'EPOCH_CHANGED' });
    const expected = boundary === 'RECONCILED_ACK'
      ? { kind: 'ACKNOWLEDGED', receipt: { state: 'acknowledged', reserved: true, deliveryId: frame.operationId } }
      : unknownReceipt(frame.operationId);
    assert.deepEqual(await reopened.call('receipt', 'public-before-crash'), expected);
    assertDuplicateRefused(await reopened.call<AnchoredLiveDeliveryResult>('consider', 'public-before-crash'));
    const state = await reopened.call<Status>('status');
    assert.equal(state.rawCalls, 0); assert.equal(state.snapshot.live.callsConsumed, 2);
    assert.equal((await provider.call('stats')).requests, 2);
    nextStream.expectEnd();
    await reopened.call('close'); await eventually(async () => nextStream.ended(), ended => ended);
    assert.deepEqual(nextStream.frames.map(value => value.kind), ['READY']);
    assert.deepEqual(stream.frames.map(value => value.kind), ['READY', 'PUBLIC_TEXT']);
  });
}

test('SSE observer parse failures and premature EOF cannot pass absence-of-output assertions', limits, async context => {
  for (const failure of ['malformed', 'premature-end'] as const) {
    let response: ServerResponse | undefined;
    const server = createServer({ key: KEY, cert: CERT }, (_incoming, outgoing) => {
      response = outgoing;
      outgoing.writeHead(200, { 'content-type': 'text/event-stream' });
      outgoing.write('data: {"kind":"READY"}\n\n');
    });
    context.after(async () => {
      server.closeAllConnections();
      await bounded(new Promise<void>(resolveClose => server.close(() => resolveClose())), 'SSE_OBSERVER_CLEANUP_UNKNOWN');
    });
    await bounded(new Promise<void>((resolveListen, reject) => {
      server.once('error', reject); server.listen(0, '127.0.0.1', resolveListen);
    }), 'SSE_OBSERVER_LISTEN_UNKNOWN');
    const client = tlsClient(context, (server.address() as AddressInfo).port);
    const stream = await client.events({ cookie: 'synthetic', csrf: 'synthetic', epoch: 'synthetic' });
    await stream.next('READY'); assert(response);
    if (failure === 'malformed') response.write('data: {invalid-json}\n\n');
    else response.end();
    const expected = failure === 'malformed' ? /SYNTHETIC_SSE_JSON/u : /SYNTHETIC_SSE_UNEXPECTED_CLOSE/u;
    await assert.rejects(eventually(async () => stream.ended(), ended => ended), expected);
    assert.throws(() => stream.expectEnd(), expected);
    assert.throws(() => stream.frames, expected);
  }
});
