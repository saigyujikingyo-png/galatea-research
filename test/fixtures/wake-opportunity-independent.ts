import assert from 'node:assert/strict';
import { appendFileSync, mkdirSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, resolve } from 'node:path';
import type { TestContext } from 'node:test';
import { createAnchoredPublishedMemoryLiveDeliveryHost } from '../../src/anchored-published-memory-live-choice-host.ts';
import { createManualLiveChoiceClock } from '../../src/live-choice-host.ts';
import type { WorkingStateSelection } from '../../src/private-working-state.ts';
import { deferred, emptySlots, encoded, harness, tick } from './anchored-live-choice-durable-child.ts';
import type { Harness, RawRequest } from './anchored-live-choice-durable-child.ts';

export { emptySlots, encoded, tick };
export type WakeHost = ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>;

export async function until(predicate: () => boolean): Promise<void> {
  const deadline = performance.now() + 5000;
  while (!predicate()) {
    assert(performance.now() < deadline, 'WAKE_FIXTURE_BOUNDARY_NOT_OBSERVED');
    await tick();
  }
}

export async function withWakeFixture(context: TestContext, body: (fixture: WakeFixture) => Promise<void>): Promise<void> {
  const parent = resolve(process.env.GALATEA_TEST_ROOT ?? tmpdir());
  const root = join(parent, 'wake-independent-' + randomUUID());
  const journal = process.env.GALATEA_TEST_ROOT === undefined ? null : join(parent, 'wake-fixtures.jsonl');
  if (journal) appendFileSync(journal, JSON.stringify({ event: 'CREATE', directory: root }) + '\n');
  mkdirSync(root, { mode: 0o700 });
  const native = harness({ root });
  const fixture = createFixture(native);
  const errors: unknown[] = [];
  let networkAttempts = 0;
  context.mock.method(globalThis, 'fetch', () => { networkAttempts++; throw Error('WAKE_NETWORK_FORBIDDEN'); });
  try {
    await body(fixture);
    assert.deepEqual(fixture.callbackErrors, []);
    assert.equal(networkAttempts, 0);
  } catch (error) { errors.push(error); }
  let closed = false;
  try { await fixture.close(); closed = true; }
  catch (error) { errors.push(error); }
  finally {
    const passed = errors.length === 0;
    const retained = !passed || fixture.retention.length > 0;
    const result = { passed, retained, closed, reasons: fixture.retention,
      errors: errors.map(error => error instanceof Error ? { name: error.name, message: error.message } : { thrown: typeof error }),
      rawCalls: native.rawCalls.length,
      dispatches: native.stats.dispatches, takes: native.stats.takes, offers: native.stats.offers, networkAttempts };
    writeFileSync(join(root, 'fixture-result.json'), JSON.stringify(result, null, 2) + '\n', { flag: 'wx' });
    if (journal) appendFileSync(journal, JSON.stringify({ event: closed ? 'CLOSED' : 'CLOSE_FAILED', directory: root, ...result }) + '\n');
    context.diagnostic(JSON.stringify({ fixture: root, ...result }));
    if (!retained) {
      const actualParent = realpathSync(parent), actualRoot = realpathSync(root);
      const child = relative(actualParent, actualRoot);
      assert(child !== '' && !isAbsolute(child) && !child.startsWith('..') && actualRoot === resolve(root));
      rmSync(actualRoot, { recursive: true });
    }
  }
  if (errors.length > 0) throw new AggregateError(errors, 'WAKE_FIXTURE_FAILED_WITH_RETAINED_EVIDENCE');
}

function createFixture(native: Harness) {
  const worker = native.worker();
  const hosts: WakeHost[] = [];
  const releases: (() => void)[] = [];
  const callbackErrors: unknown[] = [];
  const retention: string[] = [];
  const gates: boolean[] = [];
  const clock = createManualLiveChoiceClock(native.time.mono, () => native.hooks.hostClock?.());
  let closed = false;
  const mount = (options: { decide?: boolean } = {}) => {
    const config = native.configFor(worker);
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ ...config,
      route: { ...config.route, decide: options.decide ?? true, express: true }, clock: clock.sample });
    hosts.push(host);
    return host;
  };
  const plan = (choice: 'ENTER' | 'REST', options: { hold?: boolean; beforeGate?: () => void } = {}) => {
    const settlement = deferred<string>();
    if (options.hold) releases.push(() => settlement.resolve(encoded(choice)));
    else settlement.resolve(encoded(choice));
    native.steps.push((request: RawRequest) => {
      try {
        options.beforeGate?.();
        const admitted = native.gate(request);
        gates.push(admitted);
        return admitted ? settlement.promise : Object.freeze(Promise.reject(Error('WAKE_SEND_REFUSED')));
      } catch (error) {
        callbackErrors.push(error);
        return Object.freeze(Promise.reject(error));
      }
    });
    return { release: () => settlement.resolve(encoded(choice)) };
  };
  const close = async () => {
    if (closed) return;
    for (const release of releases) release();
    await until(() => hosts.every(host => !host.snapshot().actualPending));
    for (const host of hosts) host.close();
    native.close();
    closed = true;
  };
  return { native, hosts, clock, gates, callbackErrors, retention, mount, plan, close,
    request(host: WakeHost, requestId: string) { return { requestId, selection: host.select(emptySlots()) }; },
    retain(reason: string) { retention.push(reason); },
    async idle() { await until(() => hosts.every(host => !host.snapshot().actualPending)); },
  };
}

export type WakeFixture = ReturnType<typeof createFixture>;

if (process.argv.includes('--wake-cold-observe')) {
  let networkAttempts = 0;
  globalThis.fetch = () => { networkAttempts++; throw Error('WAKE_COLD_NETWORK_FORBIDDEN'); };
  const chunks: Buffer[] = [];
  for await (const chunk of process.stdin) chunks.push(Buffer.from(chunk));
  const input = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
    root: string; scopeId: string; keys: { version: 2; keyEpoch: number; storageDEK: string; ingressKey: string };
  };
  const native = harness({ root: input.root, create: false, scopeId: input.scopeId,
    keys: { version: 2, keyEpoch: input.keys.keyEpoch, storageDEK: Buffer.from(input.keys.storageDEK, 'base64'),
      ingressKey: Buffer.from(input.keys.ingressKey, 'base64') } });
  const fixture = createFixture(native);
  try {
    const host = fixture.mount();
    const before = native.vault.head;
    await tick();
    host.select(emptySlots());
    host.resume();
    await tick();
    const rejected = await host.wakeOnce({ requestId: 'cold-forged-selection', selection: {} as WorkingStateSelection });
    await fixture.idle();
    assert.deepEqual(rejected, { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
    assert.deepEqual(native.vault.head, before);
    process.stdout.write(JSON.stringify({ state: host.snapshot().state, logicalPending: host.snapshot().logicalPending,
      actualPending: host.snapshot().actualPending, rawCalls: native.rawCalls.length, takes: native.stats.takes,
      offers: native.stats.offers, consumed: native.vault.reserved,
      networkAttempts,
      rest: native.vault.requestReceipt('cold-rest'), unknown: native.vault.requestReceipt('cold-unknown'),
      rejected, temporaryDirectory: tmpdir(), testRoot: process.env.GALATEA_TEST_ROOT }) + '\n');
  } finally { await fixture.close(); }
}
