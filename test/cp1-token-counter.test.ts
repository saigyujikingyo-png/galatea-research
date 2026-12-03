import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import workerThreads from 'node:worker_threads';
import type { WorkerOptions } from 'node:worker_threads';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createExactCounter } from '../scripts/cognitive-eval.ts';
import type { TokenizerConfig } from '../scripts/cognitive-eval.ts';
import { createPersistentExactCounter } from '../src/cp1-token-counter.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';

// Native items require an explicitly supplied, existing official tokenizer environment.
// No install, asset discovery/download, model request or copied tokenizer implementation.
const envNames = ['CP1_COUNTER_PYTHON', 'CP1_COUNTER_ASSET_ROOT', 'CP1_COUNTER_RUNTIME_JSON'] as const;
const configured = envNames.some(name => process.env[name] !== undefined);
function nativeConfig(): TokenizerConfig {
  for (const name of envNames) assert(process.env[name], `${name} must be explicitly supplied`);
  const runtime = JSON.parse(process.env.CP1_COUNTER_RUNTIME_JSON!);
  assert.deepEqual(Object.keys(runtime).sort(), ['jinja2', 'markupsafe', 'python', 'tokenizers']);
  for (const value of Object.values(runtime)) assert.equal(typeof value, 'string');
  return { pythonPath: process.env.CP1_COUNTER_PYTHON!, assetRoot: process.env.CP1_COUNTER_ASSET_ROOT!, runtime };
}
const nativeOptions = { skip: configured ? false : 'NOT_RUN: explicit Python, official assets and runtime versions are absent' };
const messages = (index: number): readonly RawTextMessage[] => [
  { role: 'system', content: 'Synthetic exact tokenizer parity. No tools.' },
  { role: 'user', content: `Synthetic observation ${index}: Unicode \u4f60\u597d \u65e5\u672c\u8a9e \ud83d\ude42, quote " and slash \\.\nSecond line.` },
];
function fixture(t: TestContext, label: string) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-counter-'));
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ label, synthetic: true, retained: true }) + '\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const unavailable: TokenizerConfig = { pythonPath: join(root, 'missing-python'), assetRoot: join(root, 'missing-assets'),
    runtime: { python: 'unavailable', tokenizers: 'unavailable', jinja2: 'unavailable', markupsafe: 'unavailable' } };
  return { root, unavailable };
}
type ChildEvent = { event: 'spawn' | 'close'; pid: number | null; code?: number | null; signal?: string | null };
function observeOwnedChild(t: TestContext, root: string) {
  const log = join(root, 'owned-python.ndjson'), preload = join(root, 'observe-spawn.mjs');
  writeFileSync(log, '', { flag: 'wx' });
  // This Worker preload observes the actual spawn/close; it never supplies a count or an IPC reply.
  writeFileSync(preload, `import childProcess from 'node:child_process';
import { appendFileSync } from 'node:fs';
import { basename } from 'node:path';
import { syncBuiltinESMExports } from 'node:module';
const original = childProcess.spawn, path = ${JSON.stringify(log)};
childProcess.spawn = function (...args) {
  const child = Reflect.apply(original, this, args);
  if (Array.isArray(args[1]) && args[1].some(value => typeof value === 'string' && basename(value) === 'token-counter.py')) {
    const pid = child.pid ?? null;
    appendFileSync(path, JSON.stringify({ event: 'spawn', pid }) + '\\n');
    child.once('close', (code, signal) => appendFileSync(path, JSON.stringify({ event: 'close', pid, code, signal }) + '\\n'));
  }
  return child;
};
syncBuiltinESMExports();
`, { flag: 'wx' });
  const OriginalWorker = workerThreads.Worker;
  let starts = 0;
  class ObservedWorker extends OriginalWorker {
    constructor(filename: string | URL, options?: WorkerOptions) {
      starts++;
      super(filename, { ...options, execArgv: [...(options?.execArgv ?? []), '--import', pathToFileURL(preload).href] });
    }
  }
  const replacement = t.mock.method(workerThreads, 'Worker', ObservedWorker);
  syncBuiltinESMExports();
  t.after(() => { replacement.mock.restore(); syncBuiltinESMExports(); });
  return { starts: () => starts, events: (): ChildEvent[] => readFileSync(log, 'utf8').trim().split('\n').filter(Boolean).map(line => JSON.parse(line)) };
}
function assertSingleClosedChild(events: ChildEvent[], realPid: boolean): void {
  assert.equal(events.length, 2); assert.equal(events[0]!.event, 'spawn'); assert.equal(events[1]!.event, 'close');
  assert.equal(events[1]!.pid, events[0]!.pid);
  if (realPid) {
    assert(Number.isSafeInteger(events[0]!.pid) && events[0]!.pid! > 0);
    assert.equal(events[1]!.code, 0); assert.equal(events[1]!.signal, null);
  }
}

test('resident counter validates finite caps and accepts only explicit null for unlimited misses before any worker', async t => {
  const f = fixture(t, 'options'), observed = observeOwnedChild(t, f.root);
  for (const value of [0, -1, 1.5, 4097, NaN, Infinity, false, '1081']) {
    assert.throws(() => createPersistentExactCounter(f.unavailable, 'off', { maxMissAttempts: value as number }), /TOKENIZER_LIMIT/);
  }
  for (const value of [1, 192, 1081, 4096, null]) {
    const counter = createPersistentExactCounter(f.unavailable, 'off', { maxMissAttempts: value });
    assert(Object.isFrozen(counter)); assert.equal(counter.missAttempts(), 0); await counter.close();
  }
  assert.equal(observed.starts(), 0); assert.deepEqual(observed.events(), []);
});

test('resident counter is lazy and repeated close never creates or revives a worker', async t => {
  const f = fixture(t, 'lazy close'), observed = observeOwnedChild(t, f.root);
  const counter = createPersistentExactCounter(f.unavailable, 'off');
  assert.equal(counter.missAttempts(), 0); assert.equal(observed.starts(), 0);
  await counter.close(); await counter.close();
  assert.throws(() => counter.countMessages(messages(0)), /TOKENIZER_UNAVAILABLE/);
  assert.equal(counter.missAttempts(), 0); assert.equal(observed.starts(), 0); assert.deepEqual(observed.events(), []);
});

test('resident counter retains the rejected size attempt and then stays failed closed', async t => {
  const f = fixture(t, 'size rejection'), observed = observeOwnedChild(t, f.root);
  const counter = createPersistentExactCounter(f.unavailable, 'off', { maxMissAttempts: 1081 });
  try {
    assert.throws(() => counter.countMessages([{ role: 'user', content: 'a'.repeat(524289) }]), /TOKENIZER_LIMIT/);
    assert.equal(counter.missAttempts(), 1);
    assert.throws(() => counter.countMessages(messages(0)), /TOKENIZER_UNAVAILABLE/);
    assert.equal(counter.missAttempts(), 1); assert.equal(observed.starts(), 0);
  } finally { await counter.close(); }
  assert.equal(counter.missAttempts(), 1); assert.deepEqual(observed.events(), []);
});

test('resident counter failed Python startup settles close and never restarts', async t => {
  const f = fixture(t, 'failed startup'), observed = observeOwnedChild(t, f.root);
  const counter = createPersistentExactCounter(f.unavailable, 'off', { maxMissAttempts: 1081 });
  try {
    assert.throws(() => counter.countMessages(messages(0)), /TOKENIZER_UNAVAILABLE/);
    assert.equal(counter.missAttempts(), 1);
    assert.throws(() => counter.countMessages(messages(1)), /TOKENIZER_UNAVAILABLE/);
    assert.equal(counter.missAttempts(), 1);
  } finally { await counter.close(); }
  await counter.close(); assert.equal(observed.starts(), 1); assertSingleClosedChild(observed.events(), false);
});

test('native resident counter reuses one real Python PID beyond 192 misses and matches the original exact counter', nativeOptions, async t => {
  const config = nativeConfig(), f = fixture(t, 'native 200 misses'), observed = observeOwnedChild(t, f.root);
  const options = { maxMissAttempts: 1081 }, counter = createPersistentExactCounter(config, 'off', options);
  options.maxMissAttempts = 1; // Both worker and Python must use the value captured at construction.
  const reference = createExactCounter(config, 'off'), counts: number[] = [];
  try {
    assert.equal(observed.starts(), 0);
    for (let index = 0; index < 200; index++) {
      counts.push(counter.countMessages(messages(index)));
      assert.equal(counter.missAttempts(), index + 1);
    }
    for (const index of [0, 79, 199]) {
      assert.equal(counts[index], reference(messages(index)));
      assert.equal(counter.countMessages(messages(index)), counts[index]);
      assert.equal(counter.missAttempts(), 200);
    }
    assert.equal(observed.starts(), 1);
    assert.deepEqual(observed.events().map(event => event.event), ['spawn']);
  } finally { await counter.close(); }
  assertSingleClosedChild(observed.events(), true);
  assert.throws(() => counter.countMessages(messages(0)), /TOKENIZER_UNAVAILABLE/);
  assert.equal(counter.missAttempts(), 200); await counter.close(); assert.equal(observed.starts(), 1);
});

test('native resident counter preserves the default 192 cap and records the refused 193rd miss without a restart', nativeOptions, async t => {
  const config = nativeConfig(), f = fixture(t, 'native original cap'), observed = observeOwnedChild(t, f.root);
  const counter = createPersistentExactCounter(config, 'off');
  try {
    let first = 0;
    for (let index = 0; index < 192; index++) {
      const value = counter.countMessages(messages(index)); if (index === 0) first = value;
    }
    assert.equal(counter.missAttempts(), 192); assert.equal(counter.countMessages(messages(0)), first);
    assert.equal(counter.missAttempts(), 192);
    assert.throws(() => counter.countMessages(messages(192)), /TOKENIZER_LIMIT/);
    assert.equal(counter.missAttempts(), 193);
    assert.throws(() => counter.countMessages(messages(0)), /TOKENIZER_UNAVAILABLE/);
    assert.equal(counter.missAttempts(), 193);
  } finally { await counter.close(); }
  assertSingleClosedChild(observed.events(), true); assert.equal(observed.starts(), 1);
});


test('native unlimited resident counter crosses 1081 misses with a bounded FIFO and exact recounts after eviction', nativeOptions, async t => {
  const config = nativeConfig(), f = fixture(t, 'native unlimited 1082 misses'), observed = observeOwnedChild(t, f.root);
  const options: { maxMissAttempts: number | null } = { maxMissAttempts: null };
  const counter = createPersistentExactCounter(config, 'off', options), reference = createExactCounter(config, 'off');
  options.maxMissAttempts = 1; // null is captured once, including the real Python initialization.
  const counts: number[] = [];
  try {
    for (let index = 0; index < 1082; index++) counts.push(counter.countMessages(messages(index)));
    assert.equal(counter.missAttempts(), 1082);
    for (const index of [0, 890, 1081]) assert.equal(counts[index], reference(messages(index)));
    // Only the last 192 distinct successes remain. Hits do not reorder this FIFO.
    assert.equal(counter.countMessages(messages(890)), counts[890]);
    assert.equal(counter.countMessages(messages(1081)), counts[1081]);
    assert.equal(counter.missAttempts(), 1082);
    assert.equal(counter.countMessages(messages(0)), counts[0]);
    assert.equal(counter.missAttempts(), 1083);
    assert.equal(counter.countMessages(messages(890)), counts[890]);
    assert.equal(counter.missAttempts(), 1084);
    assert.equal(counter.countMessages(messages(890)), counts[890]);
    assert.equal(counter.missAttempts(), 1084);
    assert.equal(observed.starts(), 1);
  } finally { await counter.close(); }
  assertSingleClosedChild(observed.events(), true);
  assert.throws(() => counter.countMessages(messages(0)), /TOKENIZER_UNAVAILABLE/);
  assert.equal(counter.missAttempts(), 1084); await counter.close(); assert.equal(observed.starts(), 1);
});

test('native explicit 1081 cap remains finite and rejects miss 1082 before sending it', nativeOptions, async t => {
  const config = nativeConfig(), f = fixture(t, 'native finite 1081'), observed = observeOwnedChild(t, f.root);
  const counter = createPersistentExactCounter(config, 'off', { maxMissAttempts: 1081 });
  try {
    for (let index = 0; index < 1081; index++) counter.countMessages(messages(index));
    assert.equal(counter.missAttempts(), 1081);
    assert.throws(() => counter.countMessages(messages(1081)), /TOKENIZER_LIMIT/);
    assert.equal(counter.missAttempts(), 1082);
    assert.throws(() => counter.countMessages(messages(0)), /TOKENIZER_UNAVAILABLE/);
    assert.equal(counter.missAttempts(), 1082);
  } finally { await counter.close(); }
  assertSingleClosedChild(observed.events(), true); assert.equal(observed.starts(), 1);
});
