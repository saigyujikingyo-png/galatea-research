import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { test, type TestContext } from 'node:test';
import type { LiveChoiceContext } from '../src/live-choice-codec.ts';
import type { AnchoredLiveReceiptResult } from '../src/live-choice-host.ts';
import { createTextInstanceOperator } from '../src/text-instance-operator.ts';
import { activeHead, coldRead, fixtureKeys } from './fixtures/text-instance-inbox-ack-cold-child.ts';
import { launchConfig, login, operatorConfig, receive } from './fixtures/text-instance-inbox-wiring.ts';
import { admission, decision, emptySlots, freePort, until } from './fixtures/text-instance-launcher-child.ts';
import { bounded, eventually, scenario, tlsClient } from './fixtures/text-instance-process-recovery-driver.ts';

async function labelEndpoint(context: TestContext, observeBody: (body: string) => void) {
  const dispatches: LiveChoiceContext[] = [];
  let requests = 0, posts = 0, rejected = 0;
  const server = createServer(async (request, response) => {
    try {
      assert(++requests <= 2);
      assert.equal(request.method, 'POST'); assert.equal(request.url, '/v1/chat/completions');
      posts++;
      const chunks: Buffer[] = [];
      let bytes = 0;
      for await (const chunk of request) {
        bytes += chunk.length; assert(bytes <= 131_072); chunks.push(chunk);
      }
      const body = Buffer.concat(chunks).toString('utf8'); observeBody(body);
      const { messages } = JSON.parse(body) as { messages: { role: string; content: string }[] };
      const choices = messages.filter(message => message.role === 'user')
        .map(message => JSON.parse(message.content) as LiveChoiceContext & { purpose: string; version: number })
        .filter(envelope => envelope.purpose === 'live-participation-choice');
      assert.equal(choices.length, 1);
      const wire = choices[0]!; assert.equal(wire.version, 1);
      let content: string;
      if (wire.mode === 'AWAY') {
        assert.equal(wire.input, null); content = decision('ENTER');
      } else {
        assert.equal(wire.mode, 'PARTICIPATING'); assert(wire.input?.kind === 'DURABLE_INBOX_INPUT');
        const label = /^Synthetic parcel ([a-f0-9-]{36}) needs its label\.$/u.exec(wire.input.input.text);
        assert(label); content = decision('PUBLIC_TEXT', `Label received: ${label[1]}`);
      }
      dispatches.push(wire);
      response.writeHead(200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }] }));
    } catch { rejected++; response.writeHead(400); response.end(); }
  });
  context.after(() => bounded(new Promise<void>((resolve, reject) => {
    server.close(error => error ? reject(error) : resolve()); server.closeAllConnections();
  }), 'SYNTHETIC_LABEL_ENDPOINT_CLOSE'));
  await bounded(new Promise<void>((resolve, reject) => {
    server.once('error', reject); server.listen(0, '127.0.0.1', resolve);
  }), 'SYNTHETIC_LABEL_ENDPOINT_LISTEN');
  const address = server.address(); assert(address && typeof address !== 'string');
  const endpoint = `http://127.0.0.1:${address.port}/v1/chat/completions`;
  const guarded: typeof fetch = (url, init) => { assert.equal(String(url), endpoint); return fetch(url, { ...init, redirect: 'error' }); };
  return { endpoint, guarded, dispatches, get posts() { return posts; }, get requests() { return requests; }, get rejected() { return rejected; } };
}

for (const boundary of ['NO_ACK', 'ACK_ONLY', 'ACK_AND_RECONCILE'] as const) {
  test(`committed inbox letter to a native client and cold receipt: ${boundary}`, { timeout: 60_000 }, async context => {
    const fixture = scenario(context), challenge = randomUUID(), labelOccurrences: number[] = [];
    const wire = await labelEndpoint(context, body => { labelOccurrences.push(body.split(challenge).length - 1); });
    const memory = admission();
    context.after(() => memory.close());
    mkdirSync(join(fixture.root, 'inbox'), { mode: 0o700 });
    const config = launchConfig(fixture.root, fixtureKeys(fixture.keys), await freePort(), memory);
    const operator = createTextInstanceOperator(operatorConfig(wire.endpoint), { fetch: wire.guarded });
    const instance = await operator.launch(config), scopeId = instance.descriptor.scopeId;
    const enterId = randomUUID(), replyId = randomUUID();
    const durableAck = boundary === 'ACK_AND_RECONCILE';
    let clientMessageId: string, deliveryId: string, originalEpoch: string, publicFrames: number, headDelta: number;
    let consumed: Awaited<ReturnType<typeof coldRead>>['inbox'];
    let acceptedAcks = 0, original: AnchoredLiveReceiptResult | null = null;
    try {
      const client = tlsClient(context, config.tls.port), session = await login(client, () => instance.issuePairingCode());
      originalEpoch = session.epoch;
      const stream = await client.events(session), ready = await stream.next('READY');
      const sent = await receive(client, session, `Synthetic parcel ${challenge} needs its label.`);
      clientMessageId = sent.body.clientMessageId;
      const inbox = instance.inbox!; assert.equal(inbox.received().length, 1);
      const saved = inbox.save(inbox.received()[0]!.reference);
      assert.equal(saved.result, 'COMMITTED'); assert.equal(saved.receipt.state, 'COMMITTED');
      assert.equal(saved.receipt.identity.clientMessageId, clientMessageId); assert.equal(wire.posts, 0);
      const enter = await instance.consider({ requestId: enterId, selection: instance.select(emptySlots()) });
      assert.deepEqual(enter, { kind: 'DECIDED', cycleId: enterId, choice: 'ENTER', delivery: null });
      await until(() => !instance.snapshot().live.actualPending);
      const result = await instance.considerInbox({ requestId: replyId, selection: instance.select(emptySlots()) }, saved.receipt.identity);
      assert(result.kind === 'DECIDED' && result.choice === 'PUBLIC_TEXT' && result.delivery?.kind === 'UNKNOWN');
      const frame = await stream.next('PUBLIC_TEXT'); await until(() => !instance.snapshot().live.actualPending);
      assert.deepEqual(wire.dispatches.map(call => call.cycleId), [enterId, replyId]);
      const dispatch = wire.dispatches[1]!; assert.equal(result.cycleId, dispatch.cycleId);
      assert(dispatch.input?.kind === 'DURABLE_INBOX_INPUT'); assert.equal(dispatch.input.journalId, config.inbox!.journalId);
      const { scope, source, clientMessageId: dispatchedId, text } = dispatch.input.input;
      assert.deepEqual({ scope, source, clientMessageId: dispatchedId }, saved.receipt.identity); assert.equal(text, sent.body.text);
      const records = inbox.inspect().records; assert.equal(records.length, 1);
      assert.equal(records[0]!.receipt.key, saved.receipt.key); assert.equal(records[0]!.receipt.commitSequence, saved.receipt.commitSequence);
      const { key, commitSequence, dispositionSequence, state } = records[0]!.receipt;
      assert.equal(state, 'CONSUMED'); assert(dispositionSequence !== null && dispositionSequence > commitSequence);
      consumed = { key, commitSequence, dispositionSequence, state, clientMessageId };
      assert.equal(frame.text, `Label received: ${challenge}`); assert.equal(frame.serverEpoch, originalEpoch);
      assert.equal(frame.roomEpoch, ready.roomEpoch); assert.equal(frame.streamId, ready.streamId);
      deliveryId = result.delivery.operationId; assert.equal(frame.operationId, deliveryId);
      assert.equal(frame.serverEpoch, result.delivery.serverEpoch); assert.equal(frame.roomEpoch, result.delivery.roomEpoch);
      const beforeAck = activeHead(fixture.root);
      if (boundary !== 'NO_ACK') {
        const accepted = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
          roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
        assert.equal(accepted.status, 200); assert.deepEqual(accepted.body, { version: 1, kind: 'CLIENT_REPORTED_RECEIVED',
          serverEpoch: frame.serverEpoch, roomEpoch: frame.roomEpoch, operationId: deliveryId });
        acceptedAcks++;
      }
      assert.deepEqual(activeHead(fixture.root), beforeAck);
      if (boundary !== 'ACK_ONLY') {
        original = instance.reconcileReceipt(replyId);
        assert.deepEqual(original, { kind: durableAck ? 'ACKNOWLEDGED' : 'UNCHANGED',
          receipt: { state: durableAck ? 'acknowledged' : 'taken', reserved: true, deliveryId } });
      }
      const after = activeHead(fixture.root); headDelta = after.sequence - beforeAck.sequence;
      assert.equal(headDelta, durableAck ? 1 : 0); if (!durableAck) assert.deepEqual(after, beforeAck);
      stream.expectEnd(); assert.equal((await instance.close()).physicalPendingAtClose, false);
      await eventually(async () => stream.ended(), Boolean);
      assert.deepEqual(stream.frames.map(value => value.kind), ['READY', 'PUBLIC_TEXT']); publicFrames = stream.frames.length - 1;
    } finally { await instance.close(); memory.close(); }

    const cold = await coldRead({ root: fixture.root, keys: fixture.keys, port: config.tls.port, endpoint: wire.endpoint, scopeId, enterId, replyId });
    const receipt = cold.receipt; assert.notEqual(cold.epoch, originalEpoch); assert.deepEqual(cold.inbox, consumed);
    assert.deepEqual(receipt, { kind: durableAck ? 'ACKNOWLEDGED' : 'UNCHANGED',
      receipt: { state: durableAck ? 'acknowledged' : 'unknown', reserved: true, deliveryId } });
    assert.equal(cold.calls, 0); assert.equal(cold.callsConsumed, 2); assert.equal(cold.publicFrames, 0);
    assert.equal(wire.requests, 2); assert.equal(wire.posts, 2); assert.equal(wire.rejected, 0); assert.deepEqual(labelOccurrences, [0, 1]);
    context.diagnostic(JSON.stringify({ boundary, clientMessageId, requestId: replyId, deliveryId: receipt.receipt!.deliveryId,
      posts: wire.posts, inboxDispatches: wire.dispatches.filter(call => call.input !== null).length,
      publicFrames, acceptedAcks, originalReconcile: original?.kind ?? 'NOT_CALLED', headDelta, cold: receipt.receipt!.state,
      coldInbox: cold.inbox.state, coldCalls: cold.calls, coldPublicFrames: cold.publicFrames, rejected: wire.rejected, labelOccurrences }));
  });
}
