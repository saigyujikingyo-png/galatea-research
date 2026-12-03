import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isCurrentNativeBudgetView, NATIVE_BUDGET_VIEW_MAX_AGE_MS, readNativeBudgetView,
} from '../src/native-budget-view.ts';
import type {
  NativeBudgetObservation, NativeBudgetUnavailableReason, NativeBudgetViewResult,
} from '../src/native-budget-view.ts';
import { nativeBudgetFixture, waitForNativeBudgetFixture } from './fixtures/native-budget-view-independent.ts';

// Independent synthetic coverage of the new native observation, not the closed grant
// matrix or a modulation/choice adapter. Full G4 and seven-prior cues remain unconnected.
type Fixture = ReturnType<typeof nativeBudgetFixture>;
const permitNames = ['calls', 'transport', 'neural'] as const;
const noTokens = { status: 'UNAVAILABLE', reason: 'NO_NATIVE_TOKEN_QUOTA' } as const;

function observed(source: unknown): NativeBudgetObservation {
  const result = readNativeBudgetView(source);
  assert.equal(result.kind, 'OBSERVED');
  assert(result.kind === 'OBSERVED');
  return result.observation;
}
function unavailable(source: unknown, reason?: NativeBudgetUnavailableReason) {
  const result = readNativeBudgetView(source);
  assert.equal(result.kind, 'UNAVAILABLE');
  assert(result.kind === 'UNAVAILABLE');
  if (reason !== undefined) assert.equal(result.reason, reason);
  assert.deepEqual(Object.keys(result).sort(), ['kind', 'reason'], 'refusal must not carry a fallback balance');
  return result;
}
function effects(fixture: Fixture) {
  const snapshot = fixture.host.snapshot();
  return {
    reserveAttempts: fixture.observed.reserveAttempts.length,
    rawInvocations: fixture.observed.rawInvocations.length,
    admittedDispatches: fixture.observed.admittedDispatches.length,
    memoryReads: fixture.observed.memoryReads,
    totalUsed: fixture.budget.usage.total,
    state: snapshot.state, logicalPending: snapshot.logicalPending, lastCycle: snapshot.lastCycle,
    physical: Object.fromEntries(permitNames.map(name => [name, fixture.resources[name].active])),
  };
}
function validHorizon(view: NativeBudgetObservation): void {
  assert(view.validUntilBudgetClockMs > view.asOfBudgetClockMs);
  assert(view.validUntilBudgetClockMs <= view.asOfBudgetClockMs + 1000);
  for (const expiry of [view.calls.hour.nextExpiryAtMs, view.calls.day.nextExpiryAtMs]) {
    if (expiry !== null) assert(view.validUntilBudgetClockMs <= expiry);
  }
}

test('native observation reports real call dimensions, unavailable tokens and zero execution effects', context => {
  const fixture = nativeBudgetFixture(context);
  const before = effects(fixture);
  const source = fixture.host.openBudgetView();
  const view = observed(source);
  assert.equal(NATIVE_BUDGET_VIEW_MAX_AGE_MS, 1000);
  assert.equal(view.version, 1);
  assert.equal(view.semantics, 'NATIVE_CALLS_ONLY_AS_OF_NOT_ADMISSION');
  assert.equal(view.asOfBudgetClockMs, 1000);
  validHorizon(view);
  assert.deepEqual(view.calls, {
    total: { limit: 5, used: 0, remaining: 5 },
    hour: { limit: 2, used: 0, remaining: 2, windowMs: 3_600_000, nextExpiryAtMs: null },
    day: { limit: 3, used: 0, remaining: 3, windowMs: 86_400_000, nextExpiryAtMs: null },
  });
  assert.deepEqual(view.tokens, noTokens);
  assert.deepEqual(view.physical, { calls: false, transport: false, neural: false });
  assert.deepEqual([view.hostState, view.logicalPending, view.lastCycleResult, view.lastDeliveryState],
    ['AWAY', false, null, null]);
  assert.equal(isCurrentNativeBudgetView(source, view), true);
  assert.deepEqual(effects(fixture), before);
  assert(fixture.observed.authorityPhases.length > 0, 'native source must consult original authority');
});

test('each native source retains only its latest observation without mutating the old value', context => {
  const fixture = nativeBudgetFixture(context);
  const source = fixture.host.openBudgetView();
  const first = observed(source), original = JSON.stringify(first);
  assert.equal(isCurrentNativeBudgetView(source, first), true);
  const second = observed(source);
  assert.notEqual(first, second);
  assert.equal(isCurrentNativeBudgetView(source, second), true);
  assert.equal(isCurrentNativeBudgetView(source, first), false);
  assert.equal(JSON.stringify(first), original);
  // Obtain a fresh source: a failed current check is not a promise to retain another observation.
  const freshSource = fixture.host.openBudgetView(), fresh = observed(freshSource);
  assert.equal(isCurrentNativeBudgetView(freshSource, fresh), true);
  assert.deepEqual(effects(fixture).physical, { calls: false, transport: false, neural: false });
  assert.equal(fixture.observed.reserveAttempts.length, 0);
});

test('read uses the current budget clock and individual rolling expiries without another reservation', context => {
  const fixture = nativeBudgetFixture(context);
  fixture.budget.reserve('synthetic-first');
  fixture.time.budget = 2000;
  fixture.budget.reserve('synthetic-second');
  const source = fixture.host.openBudgetView();
  const initial = observed(source), saved = JSON.stringify(initial);
  assert.deepEqual(initial.calls.total, { limit: 5, used: 2, remaining: 3 });
  assert.deepEqual(initial.calls.hour, {
    limit: 2, used: 2, remaining: 0, windowMs: 3_600_000, nextExpiryAtMs: 3_601_000,
  });
  assert.deepEqual(initial.calls.day, {
    limit: 3, used: 2, remaining: 1, windowMs: 86_400_000, nextExpiryAtMs: 86_401_000,
  });

  fixture.time.budget = 3_600_999;
  validHorizon(observed(source));
  fixture.time.budget = 3_601_000;
  const hour = observed(source);
  assert.equal(hour.asOfBudgetClockMs, fixture.time.budget);
  assert.deepEqual(hour.calls.total, { limit: 5, used: 2, remaining: 3 });
  assert.deepEqual(hour.calls.hour, {
    limit: 2, used: 1, remaining: 1, windowMs: 3_600_000, nextExpiryAtMs: 3_602_000,
  });
  assert.deepEqual(hour.calls.day, initial.calls.day);
  validHorizon(hour);

  fixture.time.budget = 86_401_000;
  const day = observed(source);
  assert.deepEqual(day.calls.total, { limit: 5, used: 2, remaining: 3 });
  assert.deepEqual(day.calls.hour, {
    limit: 2, used: 0, remaining: 2, windowMs: 3_600_000, nextExpiryAtMs: null,
  });
  assert.deepEqual(day.calls.day, {
    limit: 3, used: 1, remaining: 2, windowMs: 86_400_000, nextExpiryAtMs: 86_402_000,
  });
  validHorizon(day);
  assert.deepEqual(day.tokens, noTokens);
  assert.equal(JSON.stringify(initial), saved);
  assert.equal(fixture.observed.reserveAttempts.length, 2);
  assert.equal(fixture.observed.rawInvocations.length, 0);
});

test('currentness expires by the frozen 1000 ms cap and invalid budget clocks expose no balance', context => {
  const fixture = nativeBudgetFixture(context);
  const source = fixture.host.openBudgetView(), view = observed(source);
  fixture.time.budget = view.asOfBudgetClockMs + 1000;
  assert.equal(isCurrentNativeBudgetView(source, view), false);
  assert.equal(isCurrentNativeBudgetView(source, view), false);

  for (const clock of [999, Number.NaN, Number.POSITIVE_INFINITY]) {
    const invalid = nativeBudgetFixture(context);
    const invalidSource = invalid.host.openBudgetView(), prior = observed(invalidSource);
    invalid.time.budget = clock;
    unavailable(invalidSource, 'CLOCK_INVALID');
    assert.equal(isCurrentNativeBudgetView(invalidSource, prior), false);
    assert.equal(invalid.observed.reserveAttempts.length, 0);
    assert.equal(invalid.observed.rawInvocations.length, 0);
  }
});

test('pause then resume retires the old source and requires an explicit new native source', context => {
  const fixture = nativeBudgetFixture(context);
  const oldSource = fixture.host.openBudgetView(), old = observed(oldSource);
  fixture.host.pause();
  unavailable(oldSource);
  fixture.host.resume();
  unavailable(oldSource, 'STALE_SOURCE');
  assert.equal(isCurrentNativeBudgetView(oldSource, old), false);
  const currentSource = fixture.host.openBudgetView(), current = observed(currentSource);
  assert.equal(current.hostState, 'AWAY');
  assert.equal(isCurrentNativeBudgetView(currentSource, current), true);
  fixture.host.close();
  unavailable(currentSource, 'CLOSED');
  assert.equal(fixture.observed.reserveAttempts.length, 0);
  assert.equal(fixture.observed.rawInvocations.length, 0);
});

test('a failed native authority check cannot revive the same observation when authority returns', context => {
  const fixture = nativeBudgetFixture(context);
  const source = fixture.host.openBudgetView(), original = observed(source);
  fixture.hooks.authority = () => ({ kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' });
  assert.equal(isCurrentNativeBudgetView(source, original), false);
  delete fixture.hooks.authority;
  assert.equal(isCurrentNativeBudgetView(source, original), false);
  const newSource = fixture.host.openBudgetView();
  assert.equal(isCurrentNativeBudgetView(newSource, observed(newSource)), true);
  assert.equal(fixture.observed.reserveAttempts.length, 0);
});

test('changed run or route binding and explicit revocation cannot be laundered by budget reads', context => {
  for (const change of ['run', 'route', 'revoke'] as const) {
    const fixture = nativeBudgetFixture(context);
    const source = fixture.host.openBudgetView(), prior = observed(source);
    fixture.hooks.authority = binding => change === 'revoke'
      ? { kind: 'denied', reason: 'SCOPE_REVOKED' }
      : { kind: 'current', binding: change === 'route'
        ? { ...binding, routeLease: 'synthetic-other-route' }
        : { ...binding, run: { ...binding.run, runtimeEpoch: binding.run.runtimeEpoch + 1 } } };
    unavailable(source);
    assert.equal(isCurrentNativeBudgetView(source, prior), false);
    assert.equal(fixture.observed.reserveAttempts.length, 0);
    assert.equal(fixture.observed.rawInvocations.length, 0);
  }
});

test('JSON, cross-owner observations and hostile property hooks cannot create native provenance', context => {
  const fixture = nativeBudgetFixture(context), other = nativeBudgetFixture(context);
  const source = fixture.host.openBudgetView(), view = observed(source);
  const otherSource = other.host.openBudgetView(), otherView = observed(otherSource);
  let hooks = 0;
  const hostile = { get observation() { hooks++; throw new Error('SYNTHETIC_GETTER_MUST_NOT_RUN'); } };
  const handler: ProxyHandler<object> = {
    get() { hooks++; throw new Error('SYNTHETIC_PROXY_MUST_NOT_RUN'); },
    getPrototypeOf() { hooks++; throw new Error('SYNTHETIC_PROXY_MUST_NOT_RUN'); },
    ownKeys() { hooks++; throw new Error('SYNTHETIC_PROXY_MUST_NOT_RUN'); },
    getOwnPropertyDescriptor() { hooks++; throw new Error('SYNTHETIC_PROXY_MUST_NOT_RUN'); },
  };
  for (const invalid of [null, {}, JSON.parse(JSON.stringify(source)) as unknown, hostile, new Proxy(source, handler)]) {
    unavailable(invalid, 'INVALID_SOURCE');
    assert.equal(isCurrentNativeBudgetView(invalid, view), false);
  }
  for (const invalid of [
    JSON.parse(JSON.stringify(view)) as unknown,
    { ...view, version: 2 },
    hostile, new Proxy(view, handler), otherView,
  ]) assert.equal(isCurrentNativeBudgetView(source, invalid), false);
  assert.equal(isCurrentNativeBudgetView(otherSource, view), false);
  assert.equal(hooks, 0);
  assert.deepEqual([fixture.observed.reserveAttempts.length, other.observed.reserveAttempts.length], [0, 0]);
  assert.deepEqual([fixture.observed.rawInvocations.length, other.observed.rawInvocations.length], [0, 0]);
});

test('reentrant clock callbacks cannot hide host fencing or an independent reservation', context => {
  for (const change of ['host-fence', 'external-spend'] as const) {
    const fixture = nativeBudgetFixture(context);
    const source = fixture.host.openBudgetView(), prior = observed(source);
    fixture.hooks.budgetClock = () => {
      delete fixture.hooks.budgetClock;
      if (change === 'host-fence') { fixture.host.pause(); fixture.host.resume(); }
      else fixture.budget.reserve('synthetic-read-interposer');
    };
    unavailable(source);
    assert.equal(isCurrentNativeBudgetView(source, prior), false);
    const freshSource = fixture.host.openBudgetView(), fresh = observed(freshSource);
    assert.equal(fresh.calls.total.used, change === 'external-spend' ? 1 : 0);
    assert.equal(fixture.observed.reserveAttempts.length, change === 'external-spend' ? 1 : 0);
    assert.equal(fixture.observed.rawInvocations.length, 0);
  }
});

test('each physical permit remains held through logical cancellation and repeated native reads', async context => {
  for (const name of permitNames) {
    const fixture = nativeBudgetFixture(context);
    const held = fixture.holdPermit(name);
    const source = fixture.host.openBudgetView();
    const active = observed(source);
    assert.deepEqual(active.physical, {
      calls: name === 'calls', transport: name === 'transport', neural: name === 'neural',
    });
    held.controller.abort();
    await assert.rejects(held.logical);
    const cancelled = observed(source);
    assert.equal(cancelled.physical[name], true);
    assert.equal(fixture.resources[name].active, true);
    assert.deepEqual(await fixture.host.consider(), { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.deepEqual(observed(source).calls.total, { limit: 5, used: 0, remaining: 5 });
    assert.equal(fixture.observed.rawInvocations.length, 0);
    assert.equal(fixture.observed.reserveAttempts.length, 0);
    held.settle();
    await waitForNativeBudgetFixture(() => !fixture.resources[name].active);
    const settled = observed(source);
    assert.equal(settled.physical[name], false);
    assert.deepEqual(settled.tokens, noTokens);
    assert.equal(fixture.budget.usage.total, 0);
  }
});

test('permit false-to-true-to-false transitions invalidate an unexpired observation', async context => {
  for (const name of permitNames) {
    const fixture = nativeBudgetFixture(context);
    const source = fixture.host.openBudgetView(), before = observed(source);
    const held = fixture.holdPermit(name);
    held.settle(); await held.logical;
    await waitForNativeBudgetFixture(() => !fixture.resources[name].active);
    assert.equal(fixture.time.budget, before.asOfBudgetClockMs);
    assert.deepEqual(before.physical, { calls: false, transport: false, neural: false });
    assert.equal(isCurrentNativeBudgetView(source, before), false, name + ' version must observe the completed operation');
    assert.equal(fixture.observed.reserveAttempts.length, 0);
  }
});

test('the original last allowed call succeeds while its old observation retires and total stays a hard cap', async context => {
  const fixture = nativeBudgetFixture(context, { limits: { total: 1, hourly: 1, daily: 1 } });
  const source = fixture.host.openBudgetView(), before = observed(source);
  assert.equal(isCurrentNativeBudgetView(source, before), true);
  fixture.answer('REST');
  const result = await fixture.host.consider();
  assert.equal(result.kind, 'DECIDED');
  assert(result.kind === 'DECIDED'); assert.equal(result.choice, 'REST');
  await waitForNativeBudgetFixture(() => !fixture.resources.calls.active);
  assert.equal(isCurrentNativeBudgetView(source, before), false);
  assert.deepEqual([fixture.observed.reserveAttempts.length, fixture.observed.admittedDispatches.length], [1, 1]);
  fixture.time.budget = 86_401_001;
  const after = observed(fixture.host.openBudgetView());
  assert.deepEqual(after.calls.total, { limit: 1, used: 1, remaining: 0 });
  assert.equal(after.calls.hour.remaining, 1);
  assert.equal(after.calls.day.remaining, 1);
  fixture.answer('REST');
  const exhausted = await fixture.host.consider();
  assert.notEqual(exhausted.kind, 'DECIDED');
  await waitForNativeBudgetFixture(() => !fixture.resources.calls.active);
  assert.deepEqual([fixture.observed.reserveAttempts.length, fixture.observed.admittedDispatches.length], [1, 1]);
  assert.equal(observed(fixture.host.openBudgetView()).calls.total.remaining, 0);
});

test('an independent actual spend invalidates the captured observation without dispatching', context => {
  const fixture = nativeBudgetFixture(context);
  const source = fixture.host.openBudgetView(), before = observed(source);
  fixture.budget.reserve('synthetic-external-spend');
  assert.equal(isCurrentNativeBudgetView(source, before), false);
  const after = observed(fixture.host.openBudgetView());
  assert.deepEqual(after.calls.total, { limit: 5, used: 1, remaining: 4 });
  assert.equal(fixture.observed.reserveAttempts.length, 1);
  assert.equal(fixture.observed.rawInvocations.length, 0);
});

test('logical UNKNOWN keeps its consumed call and physical hold observable until actual settlement', async context => {
  const fixture = nativeBudgetFixture(context, {
    limits: { total: 3, hourly: 3, daily: 3 }, timeoutMs: 250,
  });
  fixture.answer('ENTER');
  const enter = await fixture.host.consider();
  assert.equal(enter.kind, 'DECIDED');
  await waitForNativeBudgetFixture(() => !fixture.resources.calls.active);
  const held = fixture.holdChoice('PUBLIC_TEXT', 'Synthetic late text must never be offered');
  const pending = fixture.host.consider();
  await waitForNativeBudgetFixture(() => held.started);
  const inFlight = observed(fixture.host.openBudgetView());
  assert.equal(inFlight.logicalPending, true);
  assert.equal(inFlight.physical.calls, true);
  const result = await pending;
  assert.equal(result.kind, 'UNKNOWN');
  assert(result.kind === 'UNKNOWN'); assert.equal(result.code, 'TIMEOUT');
  const source = fixture.host.openBudgetView(), unknown = observed(source);
  assert.deepEqual([unknown.logicalPending, unknown.physical.calls, unknown.lastCycleResult], [false, true, 'UNKNOWN']);
  assert.deepEqual(unknown.calls.total, { limit: 3, used: 2, remaining: 1 });
  assert.equal(unknown.lastDeliveryState, null);
  assert.deepEqual(await fixture.host.consider(), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(observed(source).physical.calls, true);
  assert.deepEqual([fixture.observed.reserveAttempts.length, fixture.observed.admittedDispatches.length], [2, 2]);
  held.settle();
  await waitForNativeBudgetFixture(() => !fixture.resources.calls.active);
  const settled = observed(fixture.host.openBudgetView());
  assert.deepEqual([settled.logicalPending, settled.physical.calls, settled.lastCycleResult], [false, false, 'UNKNOWN']);
  assert.deepEqual(settled.calls.total, unknown.calls.total);
  assert.equal(settled.hostState, 'PARTICIPATING');
  assert.equal(fixture.observed.authorityPhases.includes('OUTPUT'), false);
  assert.deepEqual([fixture.observed.reserveAttempts.length, fixture.observed.admittedDispatches.length], [2, 2]);
});

test('a read inside successful durable reservation reports in-progress without spending again', context => {
  const fixture = nativeBudgetFixture(context);
  const source = fixture.host.openBudgetView();
  const during: NativeBudgetViewResult[] = [];
  fixture.hooks.reserve = () => { during.push(readNativeBudgetView(source)); };
  fixture.budget.reserve('synthetic-reserve-in-progress');
  assert.deepEqual(during, [{ kind: 'UNAVAILABLE', reason: 'RESERVATION_IN_PROGRESS' }]);
  delete fixture.hooks.reserve;
  assert.deepEqual(observed(fixture.host.openBudgetView()).calls.total, { limit: 5, used: 1, remaining: 4 });
  assert.equal(fixture.observed.reserveAttempts.length, 1);
  assert.equal(fixture.observed.rawInvocations.length, 0);
});

test('before-commit and after-commit throws cannot turn unchanged RAM counts into authoritative availability', context => {
  for (const committed of [false, true]) {
    const fixture = nativeBudgetFixture(context);
    const source = fixture.host.openBudgetView(), before = observed(source);
    const during: NativeBudgetViewResult[] = [];
    let durableCommits = 0;
    fixture.hooks.reserve = () => {
      during.push(readNativeBudgetView(source));
      if (committed) durableCommits++;
      throw new Error('SYNTHETIC_DURABLE_RESERVATION_THROW');
    };
    assert.throws(() => fixture.budget.reserve('synthetic-ambiguous-reserve'), /SYNTHETIC_DURABLE_RESERVATION_THROW/);
    assert.deepEqual(during, [{ kind: 'UNAVAILABLE', reason: 'RESERVATION_IN_PROGRESS' }]);
    assert.equal(durableCommits, committed ? 1 : 0);
    assert.equal(fixture.budget.usage.total, 0, 'the original RAM counter behavior must remain unchanged');
    assert.equal(fixture.observed.reserveAttempts.length, 1);
    unavailable(source, 'RESERVATION_UNCERTAIN');
    assert.equal(isCurrentNativeBudgetView(source, before), false);
    delete fixture.hooks.reserve;
    fixture.time.budget = 86_401_001;
    unavailable(fixture.host.openBudgetView(), 'RESERVATION_UNCERTAIN');
    assert.equal(fixture.observed.reserveAttempts.length, 1, 'observation must not retry either ambiguous branch');
    assert.equal(fixture.observed.rawInvocations.length, 0);
  }
});

test('nested durable reservations report the earliest timestamp rather than callback return order', context => {
  // R's author reported this counterexample before the first independent execution.
  // The test is an independent regression oracle, not an independently discovered defect.
  const fixture = nativeBudgetFixture(context);
  fixture.hooks.reserve = requestId => {
    if (requestId === 'synthetic-outer-reserve') {
      fixture.time.budget = 2000;
      fixture.budget.reserve('synthetic-inner-reserve');
    }
  };
  fixture.budget.reserve('synthetic-outer-reserve');
  delete fixture.hooks.reserve;
  assert.deepEqual(fixture.observed.reserveAttempts, ['synthetic-outer-reserve', 'synthetic-inner-reserve']);
  const source = fixture.host.openBudgetView(), initial = observed(source);
  assert.deepEqual(initial.calls.total, { limit: 5, used: 2, remaining: 3 });
  assert.equal(initial.calls.hour.nextExpiryAtMs, 3_601_000);
  assert.equal(initial.calls.day.nextExpiryAtMs, 86_401_000);
  fixture.time.budget = 3_600_999;
  validHorizon(observed(source));
  fixture.time.budget = 3_601_000;
  const hour = observed(source);
  assert.equal(hour.calls.hour.used, 1);
  assert.equal(hour.calls.hour.nextExpiryAtMs, 3_602_000);
  fixture.time.budget = 86_400_999;
  validHorizon(observed(source));
  fixture.time.budget = 86_401_000;
  const day = observed(source);
  assert.equal(day.calls.day.used, 1);
  assert.equal(day.calls.day.nextExpiryAtMs, 86_402_000);
  assert.equal(fixture.observed.reserveAttempts.length, 2);
  assert.equal(fixture.observed.rawInvocations.length, 0);
});

for (const stage of ['read', 'current'] as const) {
  test('native ' + stage + ' rejects authority revoked solely by the budget-clock callback', context => {
    // Root reported this authority-order counterexample before this independent regression.
    // The callback changes no native quota, host fence, cycle or physical permit.
    const fixture = nativeBudgetFixture(context);
    let allowed = true, clockReads = 0;
    fixture.hooks.authority = binding => allowed
      ? { kind: 'current', binding }
      : { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' };
    const source = fixture.host.openBudgetView(), prior = observed(source);
    assert.equal(isCurrentNativeBudgetView(source, prior), true);
    const before = effects(fixture);
    fixture.hooks.budgetClock = () => { clockReads++; allowed = false; };

    if (stage === 'read') unavailable(source);
    else assert.equal(isCurrentNativeBudgetView(source, prior), false);

    assert(clockReads > 0, 'the authority change must occur inside the original budget clock');
    assert.equal(allowed, false);
    assert.equal(fixture.time.budget, prior.asOfBudgetClockMs, 'time alone does not invalidate this observation');
    assert.deepEqual(effects(fixture), before, 'the counterexample must not rely on a native state transition');
  });
}
