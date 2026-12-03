import assert from 'node:assert/strict';
import { test } from 'node:test';
import { isCurrentNativeBudgetView, readNativeBudgetView } from '../src/native-budget-view.ts';
import type { NativeBudgetViewSource } from '../src/native-budget-view.ts';
import { emptySlots, until, withWakeFixture } from './fixtures/wake-opportunity-independent.ts';

// Cross-module cases missing from the separate native-budget and wake suites.
// Existing fixture: real anchored Store/owner/worker/permits, synthetic raw decisions
// passing the original final gate. No new authority seam or production wiring.
const completed = { state: 'completed_no_output', reserved: true, deliveryId: null };
const unknown = { state: 'unknown', reserved: true, deliveryId: null };
function observed(source: NativeBudgetViewSource) {
  const result = readNativeBudgetView(source);
  assert.equal(result.kind, 'OBSERVED');
  return result.observation;
}

test('native wake and ordinary consider retire observations while charging the same anchored budget', async context => {
  await withWakeFixture(context, async fixture => {
    const host = fixture.mount(), selection = host.select(emptySlots()), source = host.openBudgetView();
    const before = observed(source), original = JSON.stringify(before);
    assert.equal(before.calls.total.used, 0);
    assert.equal(isCurrentNativeBudgetView(source, before), true);
    fixture.plan('REST');
    assert.deepEqual(await host.wakeOnce({ requestId: 'budget-wake-rest', selection }),
      { kind: 'DECIDED', cycleId: 'budget-wake-rest', choice: 'REST', delivery: null });
    await fixture.idle();
    const headAfterWake = fixture.native.vault.head;
    assert.equal(isCurrentNativeBudgetView(source, before), false);
    const afterWake = observed(source);
    assert.deepEqual([afterWake.calls.total.used, afterWake.calls.hour.used, afterWake.calls.day.used], [1, 1, 1]);
    assert.ok(before.calls.mode !== 'UNLIMITED');
    assert.equal(afterWake.calls.total.remaining, before.calls.total.remaining - 1);
    assert.equal(afterWake.hostState, 'AWAY'); assert.equal(afterWake.logicalPending, false);
    assert.equal(afterWake.physical.calls, false); assert.equal(afterWake.lastCycleResult, 'DECIDED');
    assert.equal(isCurrentNativeBudgetView(source, afterWake), true);
    assert.equal(JSON.stringify(before), original, 'retirement does not rewrite the old observation');
    assert.deepEqual(fixture.native.vault.head, headAfterWake, 'observations cannot reserve or change the durable owner');
    assert.equal(fixture.native.vault.reserved, 1);
    assert.deepEqual(fixture.native.stats, { dispatches: 1, offers: 0, takes: 0 });

    fixture.plan('REST');
    assert.deepEqual(await host.consider({ requestId: 'ordinary-after-budget-wake', selection }),
      { kind: 'DECIDED', cycleId: 'ordinary-after-budget-wake', choice: 'REST', delivery: null });
    await fixture.idle();
    const headAfterOrdinary = fixture.native.vault.head;
    assert.equal(isCurrentNativeBudgetView(source, afterWake), false);
    const afterOrdinary = observed(source);
    assert.deepEqual([afterOrdinary.calls.total.used, afterOrdinary.calls.hour.used, afterOrdinary.calls.day.used], [2, 2, 2]);
    assert.ok(before.calls.mode !== 'UNLIMITED');
    assert.equal(afterOrdinary.calls.total.remaining, before.calls.total.remaining - 2);
    assert.equal(afterOrdinary.calls.total.used, fixture.native.vault.reserved);
    assert.equal(afterOrdinary.calls.total.used, host.snapshot().callsConsumed);
    assert.equal(isCurrentNativeBudgetView(source, afterOrdinary), true);
    assert.deepEqual(fixture.native.vault.head, headAfterOrdinary);
    assert.deepEqual(fixture.native.rawCalls.map(call => call.requestId), ['budget-wake-rest', 'ordinary-after-budget-wake']);
    assert.deepEqual(fixture.gates, [true, true]);
    for (const id of ['budget-wake-rest', 'ordinary-after-budget-wake'])
      assert.deepEqual(fixture.native.vault.requestReceipt(id), completed);
    assert.deepEqual(fixture.native.stats, { dispatches: 2, offers: 0, takes: 0 });
  });
});

test('a canceled native wake keeps observed spend and the original hold against wake and ordinary consider until settlement', async context => {
  await withWakeFixture(context, async fixture => {
    fixture.retain('EXPECTED_WAKE_UNKNOWN_AND_NATIVE_BUDGET_HOLD');
    const host = fixture.mount(), request = fixture.request(host, 'held-budget-wake');
    const source = host.openBudgetView(), before = observed(source);
    const held = fixture.plan('ENTER', { hold: true }), pending = host.wakeOnce(request);
    await until(() => fixture.native.stats.dispatches === 1);
    assert.equal(isCurrentNativeBudgetView(source, before), false);
    const inFlight = observed(source);
    assert.deepEqual([inFlight.logicalPending, inFlight.physical.calls, inFlight.calls.total.used], [true, true, 1]);
    host.pause();
    assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: request.requestId, code: 'PAUSED' });
    host.resume();
    assert.equal(isCurrentNativeBudgetView(source, inFlight), false);
    assert.deepEqual(readNativeBudgetView(source), { kind: 'UNAVAILABLE', reason: 'STALE_SOURCE' });
    const currentSource = host.openBudgetView(), canceled = observed(currentSource);
    assert.deepEqual([canceled.hostState, canceled.logicalPending, canceled.physical.calls, canceled.lastCycleResult],
      ['AWAY', false, true, 'UNKNOWN']);
    assert.deepEqual(canceled.calls, inFlight.calls);
    assert.ok(canceled.calls.mode !== 'UNLIMITED');
    assert(canceled.calls.total.remaining > 0, 'positive quota is not permission to bypass the native hold');
    assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), unknown);
    const headWhileHeld = fixture.native.vault.head;

    // Pause retires selection too; the original physical BUSY gate must win before
    // any new selection/claim. After settlement we explicitly select again below.
    const wakeId = 'wake-while-budget-held', ordinaryId = 'ordinary-while-budget-held';
    assert.deepEqual(await host.wakeOnce({ requestId: wakeId, selection: request.selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.deepEqual(await host.consider({ requestId: ordinaryId, selection: request.selection }), { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.equal(fixture.native.vault.requestReceipt(wakeId), null);
    assert.equal(fixture.native.vault.requestReceipt(ordinaryId), null);
    const stillHeld = observed(currentSource);
    assert.equal(stillHeld.physical.calls, true); assert.equal(stillHeld.logicalPending, false);
    assert.equal(isCurrentNativeBudgetView(currentSource, stillHeld), true);
    assert.deepEqual(stillHeld.calls, canceled.calls);
    assert.deepEqual(fixture.native.vault.head, headWhileHeld);
    assert.equal(host.snapshot().actualPending, true);
    assert.equal(fixture.native.vault.reserved, 1);
    assert.deepEqual(fixture.native.stats, { dispatches: 1, offers: 0, takes: 0 });
    assert.equal(fixture.native.rawCalls.length, 1);

    held.release(); await fixture.idle();
    assert.equal(isCurrentNativeBudgetView(currentSource, stillHeld), false);
    const settled = observed(currentSource);
    assert.deepEqual([settled.hostState, settled.logicalPending, settled.physical.calls, settled.lastCycleResult],
      ['AWAY', false, false, 'UNKNOWN']);
    assert.deepEqual(settled.calls, canceled.calls, 'physical settlement never refunds the original wake');
    assert.equal(fixture.native.vault.reserved, 1);
    assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), unknown);
    assert.deepEqual(fixture.native.stats, { dispatches: 1, offers: 0, takes: 0 });

    // The previously BUSY ordinary ID was not consumed. Only actual settlement plus
    // a new explicit selection lets its original native operation proceed.
    const freshSelection = host.select(emptySlots());
    fixture.plan('REST');
    assert.deepEqual(await host.consider({ requestId: ordinaryId, selection: freshSelection }),
      { kind: 'DECIDED', cycleId: ordinaryId, choice: 'REST', delivery: null });
    await fixture.idle();
    assert.equal(isCurrentNativeBudgetView(currentSource, settled), false);
    const after = observed(currentSource);
    assert.equal(after.calls.total.used, 2); assert.equal(after.physical.calls, false);
    assert.equal(after.calls.total.used, fixture.native.vault.reserved);
    assert.deepEqual(fixture.native.vault.requestReceipt(ordinaryId), completed);
    assert.deepEqual(fixture.native.vault.requestReceipt(request.requestId), unknown);
    assert.equal(fixture.native.vault.requestReceipt(wakeId), null);
    assert.deepEqual(fixture.native.rawCalls.map(call => call.requestId), [request.requestId, ordinaryId]);
    assert.deepEqual(fixture.gates, [true, true]);
    assert.deepEqual(fixture.native.stats, { dispatches: 2, offers: 0, takes: 0 });
  });
});
