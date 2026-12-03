import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { DurableInboxInput, LiveChoiceInboxSelection } from '../src/chat-live-transport.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLiveChoiceHostWithAnchoredDelivery } from '../src/live-choice-host.ts';
import { CoreError } from '../src/validation.ts';
import { admission, decision, scriptedRaw, until } from './fixtures/text-instance-launcher-child.ts';

function cycleFixture(t: TestContext) {
  const actual = createChatHttpService({ publicOrigin: 'https://localhost', sender: { id: 'sender', displayName: 'Synthetic sender' },
    channel: { id: 'channel', displayName: 'Synthetic channel' } });
  const memory = admission(), raw = scriptedRaw(), selection = Object.freeze({ version: 1 as const });
  let ramTakes = 0, takes = 0, valid = true, takeAllowed = true, afterTake: (() => void) | undefined;
  const claimed = new Set<string>();
  const input: DurableInboxInput = { kind: 'DURABLE_INBOX_INPUT', journalId: 'synthetic-inbox', input: {
    scope: { tenantId: 'tenant', subjectId: 'subject', personaId: 'persona', relationshipId: 'relationship', scopeId: 'scope', generation: 0, consentRevision: 0 },
    source: { senderId: 'sender', channelId: 'channel', serverEpoch: randomUUID(), sessionRef: `inbox:${randomUUID()}:${randomUUID()}` },
    clientMessageId: randomUUID(), text: 'Synthetic durable cycle seam', receivedAt: 1000, expiresAt: 60_000,
  } };
  const service: ChatHttpService = { handler: actual.handler, owner: {
    issuePairingCode: actual.owner.issuePairingCode, revokeSessions: actual.owner.revokeSessions, close: actual.owner.close,
    bindLive(options) {
      const port = actual.owner.bindLive(options);
      return Object.freeze({ ...port, takeInput() { ramTakes++; return port.takeInput(); } });
    },
  } };
  const host = createLiveChoiceHostWithAnchoredDelivery({ service,
    run: { id: 'synthetic-run', generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null }, routeLease: 'synthetic-route',
    readCurrent: (binding, phase) => phase === 'TAKE_INPUT' && !takeAllowed
      ? { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' } : { kind: 'current', binding },
    raw: raw.raw, resources: new InteractionResources(new RequestBudget({ total: 16, hourly: 16, daily: 16 })), memory, timeoutMs: 5000,
  }, value => {
    if (value !== selection) throw new CoreError('INVALID_SYNTHETIC_SELECTION');
    return { memory: { payload: '{}', nonempty: false }, allowInput: true, allowOutput: false, validateCurrent: () => true };
  }, { claim(id) { if (claimed.has(id)) throw new CoreError('INTERACTION_TERMINATED'); claimed.add(id); },
    completeNoOutput() {}, unknown() {},
  }, { ready() {}, taken() {}, acknowledge() {}, requestReceipt: () => null });
  const inbox: LiveChoiceInboxSelection = Object.freeze({ validateCurrent: () => valid,
    takeInput() { assert.equal(takes, 0); takes++; afterTake?.(); return input; } });
  t.after(() => { host.close(); actual.owner.close(); memory.close(); });
  const ask = async (id: string, choice: string, useInbox = false) => {
    raw.answer(decision(choice));
    const result = await host.consider({ requestId: id, selection, ...(useInbox ? { inbox } : {}) });
    await until(() => !host.snapshot().actualPending);
    return result;
  };
  return { host, raw, selection, inbox, input, ask, get takes() { return takes; }, get ramTakes() { return ramTakes; },
    invalidate() { valid = false; }, denyTake() { takeAllowed = false; }, afterTake(fn: () => void) { afterTake = fn; },
    body(index: number): unknown { return JSON.parse(JSON.parse(raw.calls[index]!.messages)[1].content).input; } };
}

test('inbox wiring cycle unit seam: AWAY drops selection; participating selection never takes unselected RAM', async t => {
  const f = cycleFixture(t);
  assert.equal((await f.ask('enter', 'ENTER', true)).kind, 'DECIDED');
  assert.equal(f.takes, 0); assert.equal(f.ramTakes, 0); assert.equal(f.body(0), null);
  assert.equal((await f.ask('ordinary', 'SILENT')).kind, 'DECIDED');
  assert.equal(f.takes, 0); assert.equal(f.ramTakes, 1); assert.equal(f.body(1), null);
  assert.equal((await f.ask('selected', 'SILENT', true)).kind, 'DECIDED');
  assert.equal(f.takes, 1); assert.equal(f.ramTakes, 1); assert.deepEqual(f.body(2), f.input);
  f.invalidate();
  assert.equal((await f.host.consider({ requestId: 'invalidated', selection: f.selection, inbox: f.inbox })).kind, 'NOT_STARTED');
  assert.equal(f.takes, 1); assert.equal(f.raw.calls.length, 3);
});

test('inbox wiring cycle unit seam: invalid, duplicate and BUSY preflight do not consume; pause carries no choice', async t => {
  const f = cycleFixture(t); await f.ask('enter', 'ENTER');
  assert.equal((await f.host.consider({ requestId: '', selection: f.selection, inbox: f.inbox })).kind, 'NOT_STARTED');
  assert.equal((await f.host.consider({ requestId: 'bad-pws', selection: { version: 1 }, inbox: f.inbox })).kind, 'NOT_STARTED');
  assert.deepEqual(await f.host.consider({ requestId: 'enter', selection: f.selection, inbox: f.inbox }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  const hold = f.raw.hold(decision('SILENT'));
  const pending = f.host.consider({ requestId: 'held', selection: f.selection });
  await until(() => f.raw.calls.length === 2);
  assert.deepEqual(await f.host.consider({ requestId: 'busy', selection: f.selection, inbox: f.inbox }), { kind: 'NOT_STARTED', code: 'BUSY' });
  f.host.pause(); assert.equal((await pending).kind, 'UNKNOWN');
  assert.deepEqual(await f.host.consider({ requestId: 'paused', selection: f.selection, inbox: f.inbox }), { kind: 'NOT_STARTED', code: 'PAUSED' });
  assert.equal(f.takes, 0); hold.release(); await until(() => !f.host.snapshot().actualPending);
  f.host.resume(); await f.ask('new-enter', 'ENTER'); await f.ask('new-ordinary', 'SILENT');
  assert.equal(f.takes, 0); assert.equal(f.body(3), null);
  f.denyTake();
  assert.equal((await f.host.consider({ requestId: 'take-denied', selection: f.selection, inbox: f.inbox })).kind, 'UNKNOWN');
  assert.equal(f.takes, 0); assert.equal(f.raw.calls.length, 4);
});

for (const fault of ['pause', 'close', 'throw'] as const) test(`inbox wiring cycle unit seam: ${fault} after take cannot dispatch or stage for another cycle`, async t => {
  const f = cycleFixture(t); await f.ask('enter', 'ENTER');
  f.afterTake(() => {
    if (fault === 'throw') throw new Error('SYNTHETIC_CONSUMED_RESULT_LOSS');
    if (fault === 'pause') f.host.pause(); else f.host.close();
  });
  const result = await f.host.consider({ requestId: 'consumed', selection: f.selection, inbox: f.inbox });
  assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.takes, 1); assert.equal(f.raw.calls.length, 1);
  if (fault === 'close') assert.equal(f.host.snapshot().state, 'CLOSED');
  else {
    if (fault === 'pause') { f.host.resume(); await f.ask('new-enter', 'ENTER'); }
    await f.ask('ordinary', 'SILENT');
    assert.equal(f.body(f.raw.calls.length - 1), null); assert.equal(f.takes, 1);
  }
});
