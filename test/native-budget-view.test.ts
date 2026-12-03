import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLiveChoiceHost } from '../src/live-choice-host.ts';
import { readNativeBudgetView, isCurrentNativeBudgetView, NATIVE_BUDGET_VIEW_MAX_AGE_MS } from '../src/native-budget-view.ts';
import type { NativeBudgetViewSource } from '../src/native-budget-view.ts';
import { admission, decision, scriptedRaw, until } from './fixtures/text-instance-launcher-child.ts';

function fixture(t: TestContext, limits = { total: 8, hourly: 4, daily: 6 },
  durable?: { initialTotal: number; reserve(requestId?: string): void }) {
  let at = 0, clockHook: (() => void) | undefined, authorityHook: (() => void) | undefined, allowed = true;
  const budget = new RequestBudget(limits, () => { const hook = clockHook; clockHook = undefined; hook?.(); return at; }, durable);
  const resources = new InteractionResources(budget), memory = admission(), raw = scriptedRaw();
  const service = createChatHttpService({ publicOrigin: 'https://localhost:7777',
    sender: { id: 'synthetic', displayName: 'Synthetic sender' }, channel: { id: 'synthetic', displayName: 'Synthetic channel' } });
  const host = createLiveChoiceHost({ service, resources, memory, raw: raw.raw, timeoutMs: 5000,
    run: { id: 'synthetic-budget-run', generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null },
    routeLease: 'synthetic-budget-route', readCurrent: binding => {
      const hook = authorityHook; authorityHook = undefined; hook?.();
      return allowed ? { kind: 'current', binding } : { kind: 'denied', reason: 'TEMPORARILY_UNAVAILABLE' };
    } });
  t.after(async () => { host.close(); await until(() => !host.snapshot().actualPending); service.owner.close(); memory.close(); });
  const source = host.openBudgetView();
  return { budget, resources, raw, host, source,
    at: (value: number) => { at = value; }, clockHook: (hook: () => void) => { clockHook = hook; },
    authorityHook: (hook: () => void) => { authorityHook = hook; }, allowed: (value: boolean) => { allowed = value; },
  };
}
function observed(source: NativeBudgetViewSource) {
  const result = readNativeBudgetView(source); assert.equal(result.kind, 'OBSERVED'); return result.observation;
}

test('native observation recomputes the original rolling windows without reserving or inventing tokens or a full reset', t => {
  const f = fixture(t), first = observed(f.source);
  assert.deepEqual(first.calls.total, { limit: 8, used: 0, remaining: 8 });
  assert.deepEqual(first.tokens, { status: 'UNAVAILABLE', reason: 'NO_NATIVE_TOKEN_QUOTA' });
  assert.equal(first.calls.hour.nextExpiryAtMs, null); assert.equal(first.calls.day.nextExpiryAtMs, null);
  assert.equal(first.validUntilBudgetClockMs, NATIVE_BUDGET_VIEW_MAX_AGE_MS);
  assert(isCurrentNativeBudgetView(f.source, first));
  f.budget.reserve(); f.at(1000); f.budget.reserve();
  f.at(3_600_000); const afterHour = observed(f.source);
  assert.deepEqual(afterHour.calls.total, { limit: 8, used: 2, remaining: 6 });
  assert.deepEqual(afterHour.calls.hour, { limit: 4, used: 1, remaining: 3, windowMs: 3_600_000, nextExpiryAtMs: 3_601_000 });
  assert.equal(afterHour.calls.day.used, 2); assert.equal(afterHour.calls.day.nextExpiryAtMs, 86_400_000);
  f.at(86_400_000); const afterDay = observed(f.source);
  assert.equal(afterDay.calls.hour.used, 0); assert.equal(afterDay.calls.day.used, 1);
  assert.equal(afterDay.calls.day.nextExpiryAtMs, 86_401_000); assert.equal(afterDay.calls.total.used, 2);
  assert.equal(f.raw.calls.length, 0); assert.equal(f.budget.usage.total, 2);
  assert(Object.isFrozen(afterDay)); assert(Object.isFrozen(afterDay.calls)); assert(Object.isFrozen(afterDay.calls.hour));
});

test('native source and observation provenance reject JSON, foreign owners, accessors and proxies without invoking them', t => {
  const a = fixture(t), b = fixture(t), view = observed(a.source); let hooks = 0;
  const fake = { get read() { hooks++; return () => view; }, get kind() { hooks++; return 'OBSERVED'; } };
  const proxy = new Proxy(a.source, { get() { hooks++; return undefined; }, ownKeys() { hooks++; return []; } });
  for (const value of [null, {}, fake, proxy, JSON.parse(JSON.stringify(a.source))])
    assert.deepEqual(readNativeBudgetView(value), { kind: 'UNAVAILABLE', reason: 'INVALID_SOURCE' });
  for (const value of [fake, new Proxy(view, { get() { hooks++; return undefined; } }), { ...view }])
    assert.equal(isCurrentNativeBudgetView(a.source, value), false);
  assert.equal(isCurrentNativeBudgetView(b.source, view), false); assert.equal(hooks, 0);
  assert(isCurrentNativeBudgetView(a.source, view));
  observed(a.source); assert.equal(isCurrentNativeBudgetView(a.source, view), false, 'a new read retires the prior observation');
});

test('age, rolling expiry, external spend and complete permit transitions invalidate an old observation', async t => {
  const f = fixture(t), initial = observed(f.source);
  f.at(999); assert(isCurrentNativeBudgetView(f.source, initial));
  f.at(1000); assert.equal(isCurrentNativeBudgetView(f.source, initial), false);
  const beforeSpend = observed(f.source); f.budget.reserve(); assert.equal(isCurrentNativeBudgetView(f.source, beforeSpend), false);
  f.at(3_600_999); const nearlyExpired = observed(f.source);
  assert.equal(nearlyExpired.validUntilBudgetClockMs, 3_601_000);
  f.at(3_601_000); assert.equal(isCurrentNativeBudgetView(f.source, nearlyExpired), false);
  const beforePermit = observed(f.source);
  await f.resources.transport.run(new AbortController().signal, () => Promise.resolve('synthetic'));
  assert.equal(f.resources.transport.active, false);
  assert.equal(isCurrentNativeBudgetView(f.source, beforePermit), false, 'false -> true -> false is still a native transition');
  assert.equal(f.budget.usage.total, 1); assert.equal(f.raw.calls.length, 0);
});

test('the legitimate last-call reservation proceeds through the original gate and is not vetoed by its own stale observation', async t => {
  const f = fixture(t, { total: 1, hourly: 1, daily: 1 }), before = observed(f.source);
  assert.equal(before.calls.total.remaining, 1);
  f.raw.answer(decision('ENTER'));
  assert.equal((await f.host.consider()).kind, 'DECIDED'); await until(() => !f.host.snapshot().actualPending);
  assert.deepEqual(f.raw.gates, [true]); assert.equal(f.budget.usage.total, 1);
  assert.equal(isCurrentNativeBudgetView(f.source, before), false);
  const spent = observed(f.source); assert.equal(spent.calls.total.remaining, 0);
  f.raw.answer(decision('SILENT'));
  assert.equal((await f.host.consider()).kind, 'UNKNOWN'); await until(() => !f.host.snapshot().actualPending);
  assert.deepEqual(f.raw.gates, [true, false]); assert.equal(f.budget.usage.total, 1);
});

for (const afterCommit of [false, true]) test(`durable reserve throw (${afterCommit ? 'after' : 'before'} commit) cannot certify old RAM remaining`, t => {
  let writes = 0;
  const f = fixture(t, { total: 4, hourly: 4, daily: 4 }, { initialTotal: 0, reserve() {
    if (afterCommit) writes++; throw new Error('SYNTHETIC_DURABLE_RETURN_FAILURE');
  } });
  const before = observed(f.source);
  assert.throws(() => f.budget.reserve('synthetic-once'));
  assert.equal(writes, afterCommit ? 1 : 0); assert.equal(f.budget.usage.total, 0);
  assert.equal(isCurrentNativeBudgetView(f.source, before), false);
  assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'RESERVATION_UNCERTAIN' });
  assert.equal(f.raw.calls.length, 0);
});

test('a reserve-in-progress read stays unavailable while a successful native reservation remains intact', t => {
  let source!: NativeBudgetViewSource;
  let during: ReturnType<typeof readNativeBudgetView> | undefined;
  const f = fixture(t, { total: 4, hourly: 4, daily: 4 }, { initialTotal: 0, reserve() { during = readNativeBudgetView(source); } });
  source = f.source; f.budget.reserve('synthetic');
  assert.deepEqual(during, { kind: 'UNAVAILABLE', reason: 'RESERVATION_IN_PROGRESS' });
  assert.equal(observed(source).calls.total.used, 1); assert.equal(f.raw.calls.length, 0);
});

test('UNKNOWN after pause keeps the physical permit and spent budget through reads and resume', async t => {
  const f = fixture(t), held = f.raw.hold(decision('ENTER')), pending = f.host.consider();
  await until(() => f.raw.gates.length === 1);
  try {
    const during = observed(f.source); assert.equal(during.physical.calls, true); assert.equal(during.logicalPending, true);
    f.host.pause(); assert.equal((await pending).kind, 'UNKNOWN'); f.host.resume();
    assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'STALE_SOURCE' });
    const fresh = f.host.openBudgetView(), after = observed(fresh);
    assert.equal(after.lastCycleResult, 'UNKNOWN'); assert.equal(after.physical.calls, true); assert.equal(after.logicalPending, false);
    assert.equal(after.calls.total.used, 1); assert.equal(f.resources.calls.active, true);
    assert(isCurrentNativeBudgetView(fresh, after)); assert.equal(f.resources.calls.active, true);
  } finally { held.release(); await until(() => !f.host.snapshot().actualPending); }
  const settled = observed(f.host.openBudgetView()); assert.equal(settled.physical.calls, false); assert.equal(settled.calls.total.used, 1);
});

for (const callback of ['spend', 'pause-resume', 'reentry'] as const)
  test(`the original clock ${callback} callback defeats a read before it returns`, t => {
    const f = fixture(t); observed(f.source);
    let hits = 0;
    f.clockHook(() => {
      hits++;
      if (callback === 'spend') f.budget.reserve();
      else if (callback === 'pause-resume') { f.host.pause(); f.host.resume(); }
      else assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'REENTRANT' });
    });
    assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'CHANGED_DURING_READ' });
    assert.equal(hits, 1); assert.equal(f.raw.calls.length, 0);
  });

test('authority failure and clock rollback never return a cached available observation', t => {
  const f = fixture(t); f.at(1000); const old = observed(f.source);
  f.allowed(false); assert.equal(isCurrentNativeBudgetView(f.source, old), false);
  assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'AUTHORITY_UNAVAILABLE' });
  f.allowed(true); const replacement = observed(f.source); assert.equal(isCurrentNativeBudgetView(f.source, old), false);
  f.at(999); assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'CLOCK_INVALID' });
  assert.equal(isCurrentNativeBudgetView(f.source, replacement), false); assert.equal(f.raw.calls.length, 0);
});


test('rolling expiry uses the earliest original reservation even when a durable callback completes out of timestamp order', t => {
  let nested = false;
  const f = fixture(t, { total: 8, hourly: 4, daily: 6 }, { initialTotal: 0, reserve() {
    if (!nested) { nested = true; f.at(1000); f.budget.reserve('synthetic-inner'); }
  } });
  f.budget.reserve('synthetic-outer');
  const view = observed(f.source);
  assert.equal(view.calls.total.used, 2); assert.equal(view.calls.hour.nextExpiryAtMs, 3_600_000);
  assert.equal(view.calls.day.nextExpiryAtMs, 86_400_000);
  f.at(3_600_000); const next = observed(f.source);
  assert.equal(next.calls.hour.used, 1); assert.equal(next.calls.hour.nextExpiryAtMs, 3_601_000);
  assert.equal(f.raw.calls.length, 0);
});

for (const operation of ['read', 'current'] as const)
  test(`authority revoked by the budget clock defeats a ${operation} result`, t => {
    const f = fixture(t), before = observed(f.source); let hits = 0;
    f.clockHook(() => { hits++; f.allowed(false); });
    if (operation === 'read')
      assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'AUTHORITY_UNAVAILABLE' });
    else assert.equal(isCurrentNativeBudgetView(f.source, before), false);
    assert.equal(hits, 1); assert.equal(f.raw.calls.length, 0); assert.equal(f.budget.usage.total, 0);
    f.allowed(true); assert.equal(isCurrentNativeBudgetView(f.source, before), false, 'failed validation cannot revive its old result');
  });

for (const callback of ['spend', 'pause-resume', 'reentry'] as const)
  test(`the final authority ${callback} callback is followed by native version and runtime checks`, t => {
    const f = fixture(t), before = observed(f.source); let hits = 0;
    f.clockHook(() => f.authorityHook(() => {
      hits++;
      if (callback === 'spend') f.budget.reserve();
      else if (callback === 'pause-resume') { f.host.pause(); f.host.resume(); }
      else assert.deepEqual(readNativeBudgetView(f.source), { kind: 'UNAVAILABLE', reason: 'REENTRANT' });
    }));
    assert.equal(isCurrentNativeBudgetView(f.source, before), false);
    assert.equal(hits, 1); assert.equal(f.raw.calls.length, 0);
    assert.equal(f.budget.usage.total, callback === 'spend' ? 1 : 0);
    assert.equal(isCurrentNativeBudgetView(f.source, before), false);
  });
