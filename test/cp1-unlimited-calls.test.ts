import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';

function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-unlimited-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory);
  const config: Cp1LocalBindingsConfig = { ...base, vault: { ...base.vault, maxCalls: 32 },
    limits: { total: 32, hourly: 32, daily: 32 }, perception: { journalId: base.perception.journalId, body: base.perception.body } };
  const starts = () => readdirSync(runDirectory).filter(name => name.endsWith('.ndjson'))
    .flatMap(name => readFileSync(join(runDirectory, name), 'utf8').trim().split('\n').map(line => JSON.parse(line)))
    .filter(row => row.phase === 'START').sort((a, b) => a.run.runtimeEpoch - b.run.runtimeEpoch);
  return { config, root, runDirectory, starts };
}

test('actual CP1 converts the same finite vault explicitly, crosses 32 calls and retains cumulative use on reopen', async t => {
  const f = fixture(t), workerLimits: unknown[] = [];
  class Counter extends EventEmitter {
    control: Int32Array;
    constructor(options: WorkerOptions) { super(); this.control = new Int32Array(options.workerData.control);
      workerLimits.push(options.workerData.maxMissAttempts); }
    ref() { return this; } unref() { return this; }
    postMessage(message: { kind: string; id?: number }) {
      if (message.kind === 'close') { queueMicrotask(() => this.emit('exit', 0)); return; }
      assert.equal(message.kind, 'count');
      Atomics.store(this.control, 1, 100); Atomics.store(this.control, 2, message.id!);
      Atomics.store(this.control, 0, 1); Atomics.notify(this.control, 0);
    }
  }
  const counter = t.mock.method(workerThreads, 'Worker', function (_filename: string | URL, options: WorkerOptions) { return new Counter(options); });
  syncBuiltinESMExports();
  const oldFetch = globalThis.fetch; let requests = 0;
  globalThis.fetch = async () => { requests++;
    const final = { version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === 'SILENT' ? 2 : -2])), payloads: {} };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(final) } }] }),
      { headers: { 'content-type': 'application/json' } }); };
  t.after(() => { globalThis.fetch = oldFetch; counter.mock.restore(); syncBuiltinESMExports(); });
  const ports = { send: () => 'not_sent' as const };
  const finite = createCp1LocalBindings(f.config, ports); await finite.close();
  const before = f.starts()[0];
  assert.equal(before.callBudget, undefined); assert.equal(before.limits.vaultLifetimeCalls, 32);
  const config: Cp1LocalBindingsConfig = { ...f.config, mode: 'open', run: before.run,
    authority: { ...f.config.authority, mode: 'open' }, callBudget: 'unlimited', limits: { total: null, hourly: null, daily: null } };
  const bindings = createCp1LocalBindings(config, ports); t.after(() => bindings.close());
  const echo = bindings.perception.probe();
  assert.equal(bindings.perception.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: 'synthetic-body',
    session: 'synthetic-session', seq: 1, nonce: echo.nonce, clocks: { 'synthetic-monotonic': 100 } }).outcome, 'ADMITTED');
  for (let i = 0; i < 34; i++) {
    const result = await bindings.host.considerCognitive({ requestId: 'synthetic-unlimited-' + i, selection: bindings.select() });
    for (let n = 0; n < 100 && bindings.host.snapshot().actualPending; n++) await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(result.kind, 'SELECTED', JSON.stringify({ i, result }));
    assert.equal('option' in result && result.option, 'SILENT');
    assert.equal(bindings.host.snapshot().actualPending, false);
  }
  const used = requests;
  const duplicate = await bindings.host.considerCognitive({ requestId: 'synthetic-unlimited-33', selection: bindings.select() });
  assert.equal(duplicate.kind, 'NOT_STARTED'); assert.equal('code' in duplicate && duplicate.code, 'INTERACTION_TERMINATED');
  assert.equal(duplicate.observation?.callsBefore, 34); assert.equal(duplicate.observation?.callsAfter, 34);
  assert.equal(requests, used); assert.equal(used, 34);
  await bindings.close();
  const converted = f.starts().find(row => row.callBudget === 'unlimited');
  assert(converted); assert.equal(converted.run.id, before.run.id); assert.equal(converted.vaultReserved, 0);
  assert.equal(converted.limits.callQuota, 'UNLIMITED'); assert.equal(converted.limits.vaultLifetimeCalls, null);
  assert.equal(converted.limits.vaultConfiguredCalls, null); assert.equal(converted.limits.vaultOriginalConfiguredCalls, 32);
  assert.equal(converted.limits.counterDistinctCounts, null);
  assert.deepEqual([converted.limits.total, converted.limits.hourly, converted.limits.daily], [null, null, null]);
  assert.equal(converted.tokenizer.mode, 'PERSISTENT_EXACT_V1'); assert.deepEqual(workerLimits, [null]);
  const reopened = createCp1LocalBindings({ ...config, run: converted.run }, ports);
  try { const last = f.starts().at(-1); assert.equal(last.vaultReserved, 34); assert.equal(last.run.id, before.run.id);
    assert.equal(last.callBudget, 'unlimited'); assert.equal(requests, 34); }
  finally { await reopened.close(); }
});

for (const variant of ['missing-opt-in', 'finite-with-opt-in', 'mixed', 'nested', 'accessor'] as const)
  test('CP1 rejects invalid unlimited configuration before opening storage: ' + variant, t => {
    const f = fixture(t);
    const config: Cp1LocalBindingsConfig = { ...f.config, callBudget: 'unlimited', limits: { total: null, hourly: null, daily: null } };
    if (variant === 'missing-opt-in') delete (config as { callBudget?: string }).callBudget;
    if (variant === 'finite-with-opt-in') Object.assign(config, { limits: { total: 32, hourly: 32, daily: 32 } });
    if (variant === 'mixed') Object.assign(config, { limits: { total: null, hourly: 32, daily: null } });
    if (variant === 'nested') Object.assign(config.vault, { callBudget: 'unlimited' });
    let reads = 0;
    if (variant === 'accessor') Object.defineProperty(config, 'callBudget', { enumerable: true, get() { reads++; return 'unlimited'; } });
    assert.throws(() => createCp1LocalBindings(config, { send: () => 'not_sent' }), /CP1_(CALL_BUDGET|CONFIG_LIMIT)/);
    assert.equal(reads, 0); assert.equal(existsSync(join(f.root, 'authority')), false); assert.equal(existsSync(join(f.runDirectory, 'vault')), false);
  });
