import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, ReadCommand } from '../src/edge-percept-contract.ts';
import type { CognitiveCycleRequest, CognitiveCycleResult } from '../src/live-choice-host.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import type { PerceptualDriverBindings, PerceptualDriverError, PerceptualDriverObservation } from '../src/perceptual-driver.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';

// These exercise the real journal/ingress and driver with a FAKE considerCognitive.
// They are not native Host authority, V5 model, physical settlement or device acceptance.
const BODY = 'synthetic-driver-body', SESSION = 'synthetic-driver-session', CLOCK = 'synthetic-edge-clock';
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
const quiet = (id: string): CognitiveCycleResult => ({ kind: 'SELECTED', cycleId: id, option: 'SILENT', delivery: null });
function heard(seq: number, patch: Partial<HeardRecord> = {}): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: '合成听觉', confidence: .8, alternatives: [], lang: 'zh', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 },
    retain: 'text', self_output: false, raw_ref: null, ...patch };
}
function arrival(seq: number) {
  return { iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq,
    device: 'chat', item: 'synthetic-item-' + seq, sender_label: 'Synthetic', t_arrival: 100, clock: CLOCK, size: 'short' };
}
function readResult(command: ReadCommand, seq: number) {
  return { iface: EDGE_IFACE, kind: 'read_result', body_id: BODY, session: SESSION, seq,
    action: command.action, nonce: command.nonce, device: command.device, item: command.item,
    sender_label: 'Synthetic', text: 'ABC', from: command.from, upto: command.from + 3, total: command.from + 3,
    complete: true, read_s: 1, interrupted_by: null, t_start: 100, t_end: 101, clock: CLOCK };
}
function fixture(t: TestContext, consider?: (request: CognitiveCycleRequest, owner: PerceptualCycle) => Promise<CognitiveCycleResult>, version2 = false,
  auditoryPreparation?: PerceptualDriverBindings['auditoryPreparation']) {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-driver-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000);
  const commands: EffectorCommand[] = [], requests: CognitiveCycleRequest[] = [], selections: WorkingStateSelection[] = [];
  const results: CognitiveCycleResult[] = [], errors: PerceptualDriverError[] = [], observations: PerceptualDriverObservation[] = [];
  const owner = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-driver-journal',
    body: { body_id: BODY, label: 'Synthetic' }, clock: wall.sample, monotonic: mono.sample,
    send: command => { commands.push(command); return 'handed_over'; }, ...(version2 ? { observationVersion: 'V2' as const } : {}) });
  let closeCalls = 0;
  const driver = createPerceptualDriver({ perception: owner, ...(auditoryPreparation && { auditoryPreparation }),
    ...(version2 ? { observationVersion: 'V2' as const } : {}), observe: event => observations.push(event),
    host: { async considerCognitive(request) {
      // Native V5 rejects the presence of inbox/deferInput even when false/undefined.
      assert.deepEqual(Object.keys(request).sort(), ['requestId', 'selection']);
      assert.equal(request.selection, selections.at(-1));
      requests.push(request);
      return consider === undefined ? quiet(request.requestId) : consider(request, owner);
    } },
    select: () => { const selection = Object.freeze({ version: 1 as const }); selections.push(selection); return selection; },
    close: () => { closeCalls++; },
  }, { onResult: (_id, result) => results.push(result), onError: error => errors.push(error) });
  t.after(() => driver.close());
  function connect() {
    const probe = driver.probe();
    assert.equal(driver.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION,
      seq: 0, nonce: probe.nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  }
  return { driver, owner, commands, requests, selections, results, errors, observations, connect, get closeCalls() { return closeCalls; } };
}

test('V2 triggers coalesce independently of actual journal coverage and never contain input text', async t => {
  const holds: ReturnType<typeof deferred<void>>[] = [];
  const cuts: Array<ReturnType<typeof readNativePerceptualCommit>> = [];
  const f = fixture(t, async (request, owner) => {
    const held = deferred<void>(); holds.push(held); await held.promise;
    owner.port.commit({ requestId: request.requestId, snapshot: owner.port.capture(), action: null, validateBeforeSend: () => true });
    cuts.push(readNativePerceptualCommit(owner.port, request.requestId));
    return quiet(request.requestId);
  }, true);
  f.connect(); f.driver.receive(heard(1)); await tick();
  for (const seq of [2, 3, 4, 5]) f.driver.receive(heard(seq));
  f.driver.receive(arrival(6));
  assert.equal(f.driver.receive(heard(5)).outcome, 'DUPLICATE');
  f.driver.receive(heard(7, { self_output: true }));
  f.driver.receive(heard(8, { stage: 'partial' }));
  assert.equal(f.driver.receive({ ...heard(9), extra: true }).outcome, 'REFUSED');
  holds[0]!.resolve(); await tick();
  assert.equal(f.requests.length, 2);
  holds[1]!.resolve(); await f.driver.idle();
  const before = f.observations.filter(o => o.phase === 'BEFORE_SELECT');
  assert.deepEqual(before.map(o => o.opportunity?.triggers.map(x => [x.kind, x.ref.seq])),
    [[['heard', 1]], [['heard', 2], ['heard', 3], ['heard', 4], ['heard', 5], ['arrival', 6]]]);
  for (const event of before) {
    assert.equal(event.opportunity?.root, event.requestId); assert.equal(event.opportunity?.request, event.requestId);
    assert.equal(event.opportunity?.call, 'ROOT'); assert.equal(event.opportunity?.covers, null);
  }
  assert(cuts[0] && cuts[1]);
  assert.equal(cuts[0].covers.history[0], 0); assert(cuts[0].covers.history[1] >= 5);
  assert.deepEqual(cuts[1].covers.history, [cuts[0].covers.history[1], cuts[0].covers.history[1]]);
  assert.equal(cuts[1].cycle, cuts[0].cycle + 1);
  assert.equal(readNativePerceptualCommit(f.owner.port, 'not-committed'), null);
  assert(!JSON.stringify(before).includes('content'));
  for (const event of f.observations.filter(o => o.phase === 'HOST_RETURN')) {
    assert(event.timing?.select); assert(event.timing.startedAtMs <= event.timing.select.startMs);
    assert(event.timing.select.endMs <= event.timing.returnedAtMs);
    assert.equal(event.opportunity?.covers, null, 'fake Host has no native diagnostic; do not invent coverage');
  }
});

test('V2 observation opt-in leaves default driver and ingress object shapes unchanged', async t => {
  const f = fixture(t); f.connect();
  assert.deepEqual(Object.keys(f.driver.receive(heard(1))).sort(), ['code', 'outcome', 'salient']);
  await f.driver.idle();
  assert.deepEqual(f.observations.map(o => Object.keys(o).sort()),
    [['phase', 'requestId'], ['phase', 'requestId'], ['phase', 'requestId', 'result']]);
  assert.equal(readNativePerceptualCommit(f.owner.port, f.requests[0]!.requestId), null);
});

test('no input, handshake, duplicates and refused salient records cannot call the fake Host', async t => {
  const f = fixture(t);
  await f.driver.idle(); f.connect(); await f.driver.idle();
  assert.equal(f.requests.length, 0);
  const first = heard(1);
  assert.equal(f.driver.receive(first).salient, 'heard'); await f.driver.idle();
  assert.equal(f.requests.length, 1);
  assert.equal(f.driver.receive(first).outcome, 'DUPLICATE');
  assert.equal(f.driver.receive({ ...heard(2), selection: { version: 1 } }).outcome, 'REFUSED');
  assert.equal(f.driver.receive(heard(3, { self_output: true })).salient, null);
  await f.driver.idle(); assert.equal(f.requests.length, 1);
  assert.equal(f.driver.receive(arrival(4)).salient, 'arrival'); await f.driver.idle();
  assert.equal(f.requests.length, 2); assert.equal(f.errors.length, 0);
});

test('busy external inputs coalesce once, then use a fresh selection and unique request id', async t => {
  const holds: ReturnType<typeof deferred<CognitiveCycleResult>>[] = [];
  const f = fixture(t, async () => { const held = deferred<CognitiveCycleResult>(); holds.push(held); return held.promise; });
  f.connect(); f.driver.receive(heard(1)); await tick();
  assert.equal(f.requests.length, 1);
  f.driver.receive(heard(2)); f.driver.receive(arrival(3)); f.driver.receive(heard(4));
  await tick(); assert.equal(f.requests.length, 1); assert.equal(f.selections.length, 1);
  holds[0]!.resolve(quiet(f.requests[0]!.requestId)); await tick();
  assert.equal(f.requests.length, 2); assert.equal(f.selections.length, 2);
  assert.notEqual(f.requests[0]!.requestId, f.requests[1]!.requestId);
  assert.notEqual(f.selections[0], f.selections[1]);
  holds[1]!.resolve(quiet(f.requests[1]!.requestId)); await f.driver.idle(); await tick();
  assert.equal(f.requests.length, 2); assert.equal(f.results.length, 2);
});

test('READ receipt completes the fake Host-owned continuation without another driver opportunity', async t => {
  let continuations = 0;
  const f = fixture(t, async (request, owner) => {
    const snapshot = owner.port.capture();
    const dispatch = owner.port.commit({ requestId: request.requestId, snapshot,
      action: { kind: 'read', item: snapshot.readableItems[0]! }, validateBeforeSend: () => true });
    const status = await owner.port.waitRead(dispatch.readActionId!, new AbortController().signal);
    assert.equal(status, 'COMPLETED'); continuations++;
    owner.port.commit({ requestId: 'synthetic-child-' + request.requestId, snapshot: owner.port.capture(),
      action: null, validateBeforeSend: () => true });
    return { kind: 'SELECTED', cycleId: request.requestId, option: 'ACT', delivery: null, perception: dispatch,
      readContinuation: { status, result: quiet('synthetic-child-' + request.requestId) } };
  });
  f.connect(); f.driver.receive(arrival(1)); await tick();
  assert.equal(f.commands.length, 1);
  const command = f.commands[0]!; assert.equal(command.kind, 'read');
  assert.equal(f.driver.receive(readResult(command as ReadCommand, 2)).salient, 'read');
  await f.driver.idle(); await tick();
  assert.equal(continuations, 1); assert.equal(f.requests.length, 1); assert.equal(f.selections.length, 1);
  assert.equal(f.results[0]!.readContinuation?.status, 'COMPLETED');
  assert.equal(f.driver.receive(readResult(command as ReadCommand, 2)).outcome, 'DUPLICATE');
  await f.driver.idle(); assert.equal(f.requests.length, 1);
});

test('close drops a pending opportunity and returns while idle still awaits a held fake Host', async t => {
  const held = deferred<CognitiveCycleResult>();
  const f = fixture(t, async () => held.promise);
  f.connect(); f.driver.receive(heard(1)); await tick(); f.driver.receive(heard(2));
  let idle = false;
  const waiting = f.driver.idle().then(() => { idle = true; });
  await f.driver.close();
  assert.equal(idle, false); assert.equal(f.closeCalls, 1);
  assert.equal(f.driver.receive(heard(3)).code, 'DRIVER_CLOSED');
  assert.throws(() => f.driver.probe(), /DRIVER_CLOSED/);
  held.resolve({ kind: 'UNKNOWN', cycleId: f.requests[0]!.requestId, code: 'CLOSED' }); await waiting;
  assert.equal(f.requests.length, 1); assert.equal(f.results.length, 0);
  await f.driver.close(); assert.equal(f.closeCalls, 1);
});

test('closing the original perception releases a pending READ as UNKNOWN without continuation', async t => {
  let readStatus: string | null = null;
  const f = fixture(t, async (request, owner) => {
    const snapshot = owner.port.capture();
    const dispatch = owner.port.commit({ requestId: request.requestId, snapshot,
      action: { kind: 'read', item: snapshot.readableItems[0]! }, validateBeforeSend: () => true });
    readStatus = await owner.port.waitRead(dispatch.readActionId!, new AbortController().signal);
    return { kind: 'UNKNOWN', cycleId: request.requestId, code: 'CLOSED' };
  });
  f.connect(); f.driver.receive(arrival(1)); await tick();
  assert.equal(f.commands.length, 1); await f.driver.close(); await f.driver.idle();
  assert.equal(readStatus, 'UNKNOWN'); assert.equal(f.requests.length, 1); assert.equal(f.results.length, 0);
});

test('UNKNOWN returns once and an exception fences instead of retrying a consumed opportunity', async t => {
  const unknown = fixture(t, async request => ({ kind: 'UNKNOWN', cycleId: request.requestId, code: 'RAW_FAILURE' }));
  unknown.connect(); unknown.driver.receive(heard(1)); await unknown.driver.idle(); await tick();
  assert.equal(unknown.requests.length, 1); assert.equal(unknown.results[0]!.kind, 'UNKNOWN');
  const failed = fixture(t, async () => { throw new Error('SYNTHETIC_PRIVATE_ERROR_MUST_NOT_ESCAPE'); });
  failed.connect(); failed.driver.receive(heard(1)); await failed.driver.idle();
  assert.equal(failed.requests.length, 1); assert.deepEqual(failed.errors.map(e => e.code), ['CONSIDER_FAILED']);
  assert.equal(failed.driver.receive(heard(2)).code, 'DRIVER_CLOSED');
  await failed.driver.idle(); assert.equal(failed.requests.length, 1); assert.equal(failed.closeCalls, 1);
});

test('first-reply matching distinguishes a single heard record from a mixed batch with either diagnostic version', async t => {
  for (const version2 of [false, true]) await t.test(version2 ? 'V2' : 'V1', async st => {
    const batches: (number[] | undefined)[] = [];
    const f = fixture(st, undefined, version2, { firstReply: true, advisory() {}, afterReceive() {}, close() {},
      interrupt(_id, triggers) { batches.push(triggers?.map(trigger => trigger.ref.seq)); } });
    f.connect();
    assert.equal(f.driver.receive(heard(1)).salient, 'heard');
    assert.equal(f.driver.receive(arrival(2)).salient, 'arrival');
    await f.driver.idle();
    assert.deepEqual(batches, [undefined]);
    f.driver.receive(heard(3));
    await f.driver.idle();
    f.driver.receive(heard(4));
    f.driver.receive(heard(5));
    await f.driver.idle();
    assert.deepEqual(batches, [undefined, [3], [4, 5]]);
    assert.equal(f.requests.length, 3);
  });
});
