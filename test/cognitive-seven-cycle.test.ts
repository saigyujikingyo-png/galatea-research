import assert from 'node:assert/strict';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { decodeSevenChoice } from '../src/cognitive-seven-choice.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { AuthorityTransaction } from '../src/local-sqlite-authority.ts';
import { RAW_TEXT_HTTP_LIMITS } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { admission, configFor, decision, emptySlots, freePort, launcher, provision, scriptedRaw, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

const seven = (option: string, text?: string) => JSON.stringify({ version: 1, option, ...(text === undefined ? {} : { text }) });

async function fixture(context: TestContext, rawOverride?: RawTextPort, ttlMs = 60_000) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), script = scriptedRaw();
  provision(root); mkdirSync(join(root, 'inbox'), { mode: 0o700 });
  const launch = launcher(context), port = await freePort();
  const config = configFor({ mode: 'create', root, keys, scopeId: null, port, raw: rawOverride ?? script.raw, memory });
  const instance = await launch({ ...config, inbox: { mode: 'create', directory: join(root, 'inbox'), journalId: 'seven-fixture', ttlMs } });
  context.after(() => memory.close());
  const request = (requestId: string) => ({ requestId, selection: instance.select(emptySlots()) });
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  const enter = async () => {
    script.answer(decision('ENTER'));
    assert.deepEqual(await instance.consider(request('enter')), { kind: 'DECIDED', cycleId: 'enter', choice: 'ENTER', delivery: null });
    await idle();
  };
  return { instance, script, port, request, idle, enter };
}

test('seven grammar: one unambiguous option, only public text has payload and only within the original bounds', () => {
  for (const option of ['REST', 'SILENT', 'THINK', 'RECALL', 'ACT']) assert.equal(decodeSevenChoice(seven(option))?.option, option);
  const text = 'quoted "option": with \\ and :';
  for (const option of ['ASK', 'SPEAK']) assert.deepEqual(decodeSevenChoice(seven(option, text)), { choice: 'PUBLIC_TEXT', option, text });
  assert.equal(decodeSevenChoice(seven('ASK', '界'.repeat(4096)))?.option, 'ASK');
  for (const invalid of [null, ['SPEAK'], '{}', 'not JSON', '[]', 'null', '"REST"', seven('ASK'), seven('ACT', 'tool'),
    seven('LEAVE'), seven('ENTER'), seven('PUBLIC_TEXT', 'text'), seven('toString'), seven('__proto__'), seven('SPEAK', '  '),
    seven('SPEAK', '\ud800'), seven('SPEAK', 'a'.repeat(4097)), ' '.repeat(RAW_TEXT_HTTP_LIMITS.finalBytes) + seven('REST'),
    '{"version":1,"option":["ACT","ASK"]}', '{"version":1,"option":"THINK","rationale":"private"}',
    String.raw`{"version":1,"option":"ACT","\u006fption":"SPEAK","text":"must not send"}`,
    '{"version":{"hidden":"no"},"version":1,"option":"REST"}', '{"option":"REST","option":"REST","version":1}',
    decision('SILENT'), '{"version":true,"option":"REST"}', '{"version":1,"option":"RECALL","query":"secret"}']) {
    assert.equal(decodeSevenChoice(invalid), null);
  }
});

test('seven at the launcher: admission, all non-public choices, receipts, no fallback, once and legacy compatibility', async context => {
  const { instance, script, request, idle, enter } = await fixture(context);
  const receipts = instance.openReceiptContext();
  assert.deepEqual(await instance.considerSeven(request('away')), { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' });
  assert.equal(script.calls.length, 0); await enter();
  for (const option of ['THINK', 'RECALL', 'ACT', 'REST', 'SILENT']) {
    const cycle = request(option), before: number = script.calls.length;
    script.answer(seven(option));
    const result = await instance.considerSeven(cycle);
    const noOutput = option === 'REST' || option === 'SILENT';
    assert.deepEqual(result, noOutput ? { kind: 'SELECTED', cycleId: option, option, delivery: null }
      : { kind: 'REFUSED', cycleId: option, option, code: 'NO_BOUND_ACTION' });
    await idle(); assert.equal(instance.snapshot().live.state, 'PARTICIPATING');
    const view = receipts.read(); assert.equal(view.kind, 'AVAILABLE');
    const entry = view.entries[0]!; assert.equal(entry.selection, result.kind); assert.equal(entry.choice, null);
    assert.equal(entry.option, option); assert.equal(entry.refusalCode, noOutput ? undefined : 'NO_BOUND_ACTION');
    assert.equal(entry.offer, 'NOT_APPLICABLE'); assert.equal(entry.durableState, 'completed_no_output');
    assert.deepEqual(await instance.considerSeven(cycle), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
    assert.deepEqual(await instance.consider(cycle), { kind: 'NOT_STARTED', code: 'INTERACTION_IDEMPOTENCY_CONFLICT' });
    assert.equal(script.calls.length, before + 1); assert.equal(instance.snapshot().live.callsConsumed, before + 1);
  }
  const invalid = request('invalid'), before = script.calls.length;
  script.answer(decision('PUBLIC_TEXT', 'legacy text must not escape'));
  assert.deepEqual(await instance.considerSeven(invalid), { kind: 'UNKNOWN', cycleId: 'invalid', code: 'INVALID_DECISION' });
  await idle(); const unknown = receipts.read(); assert.equal(unknown.kind, 'AVAILABLE');
  assert.equal(unknown.entries[0]?.durableState, 'unknown'); assert.equal(unknown.entries[0]?.option, undefined);
  assert.deepEqual(await instance.considerSeven(invalid), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(script.calls.length, before + 1);
  script.answer(seven('ASK', 'wrong grammar')); const legacy = await instance.consider(request('legacy'));
  assert.deepEqual(legacy, { kind: 'UNKNOWN', cycleId: 'legacy', code: 'INVALID_DECISION' }); await idle();
  script.answer(decision('LEAVE')); assert.deepEqual(await instance.consider(request('leave')),
    { kind: 'DECIDED', cycleId: 'leave', choice: 'LEAVE', delivery: null }); await idle();
  assert.equal(instance.snapshot().live.state, 'AWAY');
});

test('ASK and SPEAK use the original single TLS offer and ACK; classification comes from the decision, not punctuation', async context => {
  const { instance, script, port, request, idle, enter } = await fixture(context);
  const client = tlsClient(context, port), session = await login(client, () => instance.issuePairingCode());
  const receipts = instance.openReceiptContext();
  const stream = await client.events(session); await stream.next('READY'); await enter();
  for (const [index, option] of ['ASK', 'SPEAK'].entries()) {
    const text = option === 'ASK' ? 'Synthetic invitation.' : 'Synthetic rhetorical question?', cycle = request(option);
    script.answer(seven(option, text)); const selected = await instance.considerSeven(cycle); await idle();
    assert.equal(selected.kind, 'SELECTED'); assert.equal(selected.option, option); assert.equal(selected.delivery?.kind, 'UNKNOWN');
    const operationId = selected.delivery.operationId;
    await until(() => stream.frames.some(frame => frame.operationId === operationId));
    const frame = stream.frames.find(value => value.operationId === operationId)!; assert.equal(frame.kind, 'PUBLIC_TEXT'); assert.equal(frame.text, text);
    const observed = receipts.read(); assert.equal(observed.kind, 'AVAILABLE'); assert.equal(observed.entries[0]?.option, option);
    assert.equal(observed.entries[0]?.offerResult, 'UNKNOWN'); assert.equal(observed.entries[0]?.durableState, 'taken');
    const ack = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
      roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId, ackNonce: frame.ackNonce });
    assert.equal(ack.status, 200); assert.deepEqual(instance.reconcileReceipt(option), { kind: 'ACKNOWLEDGED',
      receipt: { state: 'acknowledged', reserved: true, deliveryId: operationId } });
    assert.deepEqual(await instance.considerSeven(cycle), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
    assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, index + 1);
    assert.equal(script.calls.length, index + 2);
  }
  script.answer(decision('SILENT'));
  assert.equal((await instance.consider({ ...request('resume-legacy'), receiptContext: receipts })).kind, 'DECIDED'); await idle();
  const messages = JSON.parse(script.calls.at(-1)!.messages) as { content: string }[];
  const previous = JSON.parse(messages.at(-1)!.content).entry;
  assert.equal(previous.option, 'SPEAK'); assert.equal(previous.durableState, 'acknowledged');
  assert.ok(!script.calls.at(-1)!.messages.includes('Synthetic rhetorical question?'));
  script.answer(seven('ASK', 'Blocked by existing disclosure policy'));
  const blocked = await instance.considerSeven({ ...request('no-disclosure'), receiptContext: receipts }); await idle();
  assert.deepEqual(blocked, { kind: 'UNKNOWN', cycleId: 'no-disclosure', code: 'CURRENTNESS' });
  const denied = receipts.read(); assert.equal(denied.kind, 'AVAILABLE'); assert.equal(denied.entries[0]?.offer, 'NOT_OBSERVED');
  assert.equal(stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 2);
  stream.expectEnd();
});

test('seven reuses explicit #98 intake; unselected letters stay saved and a consumed identity cannot dispatch again', async context => {
  const { instance, script, port, request, idle, enter } = await fixture(context);
  const client = tlsClient(context, port), session = await login(client, () => instance.issuePairingCode()), inbox = instance.inbox!;
  const save = async (text: string) => { await receive(client, session, text); return inbox.save(inbox.received()[0]!.reference).receipt.identity; };
  const first = await save('Synthetic selected letter'), other = 'Synthetic unselected letter'; await save(other);
  assert.deepEqual(await instance.considerSeven(request('away-saved'), first), { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' });
  const receipts = instance.openReceiptContext(); await enter();
  const selected = request('saved'); script.answer(seven('SILENT'));
  assert.equal((await instance.considerSeven({ ...selected, receiptContext: receipts }, first)).kind, 'SELECTED'); await idle();
  const prompt = JSON.parse(script.calls[1]!.messages) as { role: string; content: string }[];
  assert.ok(!script.calls[1]!.messages.includes(other)); const body = JSON.parse(prompt[1]!.content);
  assert.equal(body.purpose, 'cognitive-seven-choice'); assert.equal(body.input.kind, 'DURABLE_INBOX_INPUT');
  assert.equal(body.input.input.text, 'Synthetic selected letter'); assert.equal(JSON.parse(prompt.at(-1)!.content).entry.choice, 'ENTER');
  assert.deepEqual(inbox.inspect().records.map(record => record.receipt.state).sort(), ['COMMITTED', 'CONSUMED']);
  assert.equal((await instance.considerSeven(request('stale-saved'), first)).kind, 'NOT_STARTED'); assert.equal(script.calls.length, 2);
  script.answer(seven('SPEAK', 'Synthetic not sent')); const result = await instance.considerSeven(request('no-peer')); await idle();
  assert.equal(result.kind, 'SELECTED'); assert.deepEqual(result.delivery, { kind: 'NOT_SENT', code: 'NOT_CONNECTED' });
  const view = receipts.read(); assert.equal(view.kind, 'AVAILABLE'); assert.equal(view.entries[0]?.durableState, 'unknown');
  assert.equal(view.entries[0]?.offerResult, 'NOT_SENT');
});

test('seven without prior receipt: an inbox expiry inside the last authority read denies dispatch but does not restore input', async context => {
  const original = LocalSqliteAuthority.prototype.transaction;
  let insideGate = false, reads = 0, expireAt = Infinity, expires = 0, expired = false;
  context.mock.method(LocalSqliteAuthority.prototype, 'transaction', function<T>(this: LocalSqliteAuthority, body: (tx: AuthorityTransaction) => T): T {
    const result = Reflect.apply(original, this, [body]) as T;
    if (insideGate && ++reads === expireAt) {
      assert.ok(Date.now() < expires);
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, expires - Date.now() + 8); expired = true;
    }
    return result;
  });
  for (const slow of [false, true]) {
    const sent: string[] = [];
    const raw: RawTextPort = { generate(input) {
      insideGate = input.requestId === 'time-window';
      try { if (input.validateBeforeSend() === true) sent.push(input.requestId); }
      finally { insideGate = false; }
      return Object.freeze(Promise.resolve(input.requestId === 'enter' ? decision('ENTER') : seven('SILENT')));
    } };
    const { instance, request, idle, port } = await fixture(context, raw, 1800), inbox = instance.inbox!;
    assert.equal((await instance.consider(request('enter'))).kind, 'DECIDED'); await idle();
    const client = tlsClient(context, port), session = await login(client, () => instance.issuePairingCode());
    await receive(client, session, 'Synthetic expiring selection');
    const saved = inbox.save(inbox.received()[0]!.reference).receipt;
    expires = saved.expiresAt; reads = 0;
    const result = await instance.considerSeven(request('time-window'), saved.identity); await idle();
    assert.equal(inbox.inspect().records[0]?.receipt.state, 'CONSUMED');
    if (!slow) { assert.equal(result.kind, 'SELECTED'); assert.deepEqual(sent, ['enter', 'time-window']); assert.ok(reads > 0); expireAt = reads; }
    else { assert.ok(expired); assert.deepEqual(sent, ['enter']); assert.deepEqual(result, { kind: 'UNKNOWN', cycleId: 'time-window', code: 'CURRENTNESS' }); }
  }
});

test('replacing the working selection or revoking the run before the final gate never dispatches the seven request', async context => {
  const sent: string[] = [], gates: boolean[] = [];
  let beforeSend = (): void => {};
  const raw: RawTextPort = { generate(input) {
    beforeSend(); const admitted = input.validateBeforeSend() === true; gates.push(admitted);
    if (admitted) sent.push(input.requestId);
    return Object.freeze(Promise.resolve(input.requestId === 'enter' ? decision('ENTER') : seven('SPEAK', 'Must not be offered')));
  } };
  const { instance, request, idle } = await fixture(context, raw);
  assert.equal((await instance.consider(request('enter'))).kind, 'DECIDED'); await idle();
  const stale = request('replaced'); const current = request('revoke-before-send');
  assert.deepEqual(await instance.considerSeven(stale), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  const nativeId = 'synthetic-seven-ticket', sourceRef = instance.admitSelected({ nativeId, exactText: 'Synthetic revocation source' });
  beforeSend = () => instance.revokeSource({ nativeId, sourceRef });
  const outcome = await instance.considerSeven(current); assert.equal(outcome.kind, 'UNKNOWN'); await idle();
  assert.equal(instance.snapshot().state, 'RUN_ENDED'); assert.deepEqual(gates, [true, false]); assert.deepEqual(sent, ['enter']);
  assert.deepEqual(await instance.considerSeven(current), { kind: 'NOT_STARTED', code: 'CLOSED' });
  assert.deepEqual(sent, ['enter']); assert.equal(instance.snapshot().live.callsConsumed, 1);
});

test('revocation after a sent decision request keeps UNKNOWN and its physical hold; a late public decision cannot offer', async context => {
  const { instance, script, port, request, idle, enter } = await fixture(context);
  const client = tlsClient(context, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session); await stream.next('READY'); await enter();
  const nativeId = 'synthetic-late', sourceRef = instance.admitSelected({ nativeId, exactText: 'Synthetic late decision' });
  const cycle = request('late'), hold = script.hold(seven('ASK', 'Must not leave the revoked run'));
  const pending = instance.considerSeven(cycle); await until(() => script.gates.length === 2);
  assert.deepEqual(await instance.considerSeven(cycle), { kind: 'NOT_STARTED', code: 'BUSY' });
  stream.expectEnd(); instance.revokeSource({ nativeId, sourceRef });
  try { assert.equal((await pending).kind, 'UNKNOWN'); assert.equal(instance.snapshot().live.actualPending, true); }
  finally { hold.release(); }
  await idle(); await until(() => stream.ended());
  assert.deepEqual(stream.frames.map(frame => frame.kind), ['READY']);
  assert.deepEqual(await instance.considerSeven(cycle), { kind: 'NOT_STARTED', code: 'CLOSED' }); assert.equal(script.calls.length, 2);
});
