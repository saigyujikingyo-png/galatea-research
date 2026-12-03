import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import test from 'node:test';
import { isCurrentNativeBudgetView, readNativeBudgetView } from '../src/native-budget-view.ts';
import type { NativeBudgetObservation, NativeBudgetViewSource } from '../src/native-budget-view.ts';
import { completed, nativeFixture, unknown, within } from './fixtures/image-native-independent.ts';
import type { NativeFixture } from './fixtures/image-native-independent.ts';

// Root froze these two observer expectations before the production candidate. Reuse
// stream11's original host/vault/worker/manual clocks; no second owner or native run on import.
// Private transport frames and native Scene bind activity are not directly observed.
// The probes cover only the fixture's original public state and forwarding traces.
const boundedTest = { timeout: 60_000, concurrency: false } as const;
const mutatingMethods = new Set(['claim', 'reserve', 'completeNoOutput', 'terminal', 'close']);

function capture(f: NativeFixture, ids: readonly string[]) {
  const receipts = ids.map(id => [id, f.vault.requestReceipt(id)] as const);
  return {
    head: f.vault.head, reserved: f.vault.reserved, status: f.vault.status, receipts,
    storeSha256: createHash('sha256').update(f.store.snapshot()).digest('hex'),
    live: f.live(),
    writes: f.trace.writes.map(write => ({ ...write })),
    operations: f.trace.operations.filter(operation => mutatingMethods.has(operation.method))
      .map(operation => ({ ...operation })),
    late: [...f.trace.late],
    textCalls: f.text.calls.map(call => call.requestId), textGates: [...f.text.gates],
    imageCalls: f.image.calls.map(call => ({ requestId: call.requestId, requestDigest: call.requestDigest })),
    authorizations: f.authorizations.map(context => JSON.stringify(context)),
  };
}

function readOnly<T>(f: NativeFixture, ids: readonly string[], label: string, operation: () => T): T {
  const before = capture(f, ids);
  try { return operation(); }
  finally {
    const after = capture(f, ids);
    assert.strictEqual(after.live.lastCycle, before.live.lastCycle, label + ' replaced original choice metadata');
    assert.deepEqual(after, before, label + ' changed native state or dispatched work');
  }
}

function observed(f: NativeFixture, ids: readonly string[], source: NativeBudgetViewSource, label: string): NativeBudgetObservation {
  const result = readOnly(f, ids, label + ':read', () => readNativeBudgetView(source));
  if (result.kind !== 'OBSERVED') assert.fail(label + ' unavailable: ' + result.reason);
  return result.observation;
}

function current(f: NativeFixture, ids: readonly string[], source: NativeBudgetViewSource,
  observation: NativeBudgetObservation, expected: boolean, label: string): void {
  const before = JSON.stringify(observation);
  const result = readOnly(f, ids, label + ':current', () => isCurrentNativeBudgetView(source, observation));
  assert.equal(result, expected, label);
  assert.equal(JSON.stringify(observation), before, label + ' rewrote the old observation');
}

function afterTransition(f: NativeFixture, ids: readonly string[], source: NativeBudgetViewSource,
  prior: NativeBudgetObservation, label: string): NativeBudgetObservation {
  // Check the old pin before read can replace it. The later asOf proves this failure
  // occurred inside the old budget-clock validity window, not because its TTL elapsed.
  current(f, ids, source, prior, false, label + ':old-invalid');
  const next = observed(f, ids, source, label);
  assert(next.asOfBudgetClockMs >= prior.asOfBudgetClockMs, label + ': same original clock must not regress');
  assert(next.asOfBudgetClockMs < prior.validUntilBudgetClockMs, label + ': old observation must not have expired');
  return next;
}

function choicePin(f: NativeFixture, enterId: string) {
  const choice = f.live().lastCycle;
  assert(choice);
  assert.equal(choice.cycleId, enterId);
  assert.deepEqual(choice.result, { kind: 'DECIDED', cycleId: enterId, choice: 'ENTER', delivery: null });
  return { choice, json: JSON.stringify(choice) };
}

function stage(f: NativeFixture, observation: NativeBudgetObservation, pin: ReturnType<typeof choicePin>,
  logicalPending: boolean, physicalPending: boolean): void {
  const native = f.live(), reserved = f.vault.reserved;
  assert.equal(native.state, 'PARTICIPATING');
  assert.equal(observation.hostState, native.state);
  assert.equal(native.logicalPending, logicalPending);
  assert.equal(observation.logicalPending, native.logicalPending);
  assert.equal(native.actualPending, physicalPending);
  assert.equal(observation.physical.calls, native.actualPending);
  assert.equal(observation.calls.total.used, native.callsConsumed);
  // This fresh fixture keeps its original budget clock fixed: all native reservations
  // still belong to both rolling windows. Counts come from this original vault only.
  assert.deepEqual([observation.calls.total.used, observation.calls.hour.used, observation.calls.day.used],
    [reserved, reserved, reserved]);
  assert.equal(observation.asOfBudgetClockMs, f.budgetClock.read());
  assert.strictEqual(native.lastCycle, pin.choice, 'image must not replace choice-only lastCycle');
  assert.equal(JSON.stringify(native.lastCycle), pin.json, 'image must not rewrite choice-only lastCycle');
  assert.equal(observation.lastCycleResult, pin.choice.result.kind);
  assert.equal(observation.lastDeliveryState, null);
  // No new numerical contract for transport/neural is inferred from calls ownership.
}

test('native budget observes one successful image cycle without changing the original choice or owner', boundedTest, async t => {
  const f = await nativeFixture(t, { entry: 'host' });
  assert(f.host && f.service); assert.strictEqual(f.client, f.host); assert.equal(f.instance, null);
  const host = f.host, enterId = 'budget-image-enter-' + randomUUID(), imageId = 'budget-image-complete-' + randomUUID();
  await f.choose(enterId, 'ENTER');
  const pin = choicePin(f, enterId), request = f.request(imageId), ids = [enterId, imageId];
  const source = host.openBudgetView(), before = observed(f, ids, source, 'idle');
  stage(f, before, pin, false, false); current(f, ids, source, before, true, 'idle-current');

  const held = f.image.hold(), pending = host.imageOnce(request);
  await within(held.entered, 'BUDGET_IMAGE_ENTERED');
  // Awaiting the original entered signal resumes outside authorize/process callbacks.
  const inFlight = afterTransition(f, ids, source, before, 'image-in-flight');
  stage(f, inFlight, pin, true, true);
  assert.equal(inFlight.calls.total.used, before.calls.total.used + 1);
  assert.equal(f.image.calls.length, 1); assert.equal(f.image.calls[0]!.requestId, imageId);
  current(f, ids, source, inFlight, true, 'image-in-flight-current');

  held.release();
  const result = await within(pending, 'BUDGET_IMAGE_COMPLETED');
  assert.equal(result.status, 'COMPLETED');
  assert.deepEqual(f.vault.requestReceipt(imageId), completed);
  await f.idle();
  const settled = afterTransition(f, ids, source, inFlight, 'image-completed');
  stage(f, settled, pin, false, false);
  assert.deepEqual(settled.calls, inFlight.calls);
  current(f, ids, source, settled, true, 'image-completed-current');
});

test('native budget retires image observations at logical generation cancellation and at late physical settlement', boundedTest, async t => {
  const f = await nativeFixture(t, { entry: 'host' });
  assert(f.host && f.service); assert.strictEqual(f.client, f.host); assert.equal(f.instance, null);
  const host = f.host, enterId = 'budget-image-enter-' + randomUUID(), imageId = 'budget-image-cancel-' + randomUUID();
  await f.choose(enterId, 'ENTER');
  const pin = choicePin(f, enterId), request = f.request(imageId), ids = [enterId, imageId];
  const source = host.openBudgetView(), before = observed(f, ids, source, 'idle');
  stage(f, before, pin, false, false); current(f, ids, source, before, true, 'idle-current');

  const held = f.image.hold(), pending = host.imageOnce(request);
  await within(held.entered, 'BUDGET_CANCEL_IMAGE_ENTERED');
  const inFlight = afterTransition(f, ids, source, before, 'image-in-flight');
  stage(f, inFlight, pin, true, true);
  assert.equal(inFlight.calls.total.used, before.calls.total.used + 1);
  assert.equal(f.image.calls.length, 1); assert.equal(f.image.calls[0]!.requestId, imageId);
  current(f, ids, source, inFlight, true, 'image-in-flight-current');

  f.image.generation.abort();
  const result = await within(pending, 'BUDGET_IMAGE_LOGICAL_UNKNOWN');
  assert.equal(result.status, 'UNKNOWN');
  assert.deepEqual(f.vault.requestReceipt(imageId), unknown);
  const canceled = afterTransition(f, ids, source, inFlight, 'image-logically-canceled');
  stage(f, canceled, pin, false, true);
  assert.deepEqual(canceled.calls, inFlight.calls);
  current(f, ids, source, canceled, true, 'image-logically-canceled-current');

  held.release();
  await f.idle();
  const settled = afterTransition(f, ids, source, canceled, 'image-late-settlement');
  stage(f, settled, pin, false, false);
  assert.deepEqual(settled.calls, canceled.calls);
  assert.deepEqual(f.vault.requestReceipt(imageId), unknown);
  current(f, ids, source, settled, true, 'image-late-settlement-current');
});
