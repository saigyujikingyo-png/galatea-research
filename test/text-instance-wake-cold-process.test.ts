import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import type { ChildProcess } from 'node:child_process';
import { lstatSync, mkdtempSync, readFileSync, readdirSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, resolve, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { KeySet } from '../src/anchored-codec.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { admission, configFor, decision, emptySlots, encodeKeys, freePort, provision, scriptedRaw, tick, until } from './fixtures/text-instance-launcher-child.ts';

// One vertical case; the same-file driver does not register node:test cases. Every instance below is
// the actual launcher, with its public synthetic TLS certificate, loopback listener and NO clients.
// Parent uses process-only GALATEA_TEST_ROOT when supplied, otherwise the OS temporary directory.
// Retain every fixture, including failures: UNKNOWN is evidence, never permission to replay.
const CHILD_FLAG = '--wake-cold-launcher-child';
const SELF = fileURLToPath(import.meta.url);
const INPUT_LIMIT = 4096, OUTPUT_LIMIT = 16_384, CHILD_TIMEOUT_MS = 45_000;
const MAX_CALLS = 4;
const REST_ID = 'warm-completed', UNKNOWN_ID = 'warm-unknown';
const ENTER_ID = 'cold-enter', HOUR_ID = 'cold-hour-denied', DAY_ID = 'cold-day-denied';
const FRESH_REST_ID = 'cold-rest', TOTAL_ID = 'cold-total-denied';
const TRANSFER_FILE = 'synthetic-selection-transfer.json';
const STAGES = ['STDIN', 'CREATE', 'BOOT', 'WARM_REST', 'WARM_HOLD', 'WARM_UNKNOWN', 'WARM_SETTLED',
  'TRANSFER', 'CLOSE', 'COLD_OPEN', 'COLD_BOOT', 'DUPLICATES', 'AUTHORITY_REFUSALS', 'COLD_ENTER',
  'ENTER_IDLE', 'HOUR_DENIED', 'DAY_OPEN', 'DAY_BOOT', 'DAY_DENIED', 'TOTAL_OPEN', 'TOTAL_BOOT',
  'COLD_REST', 'TOTAL_DENIED', 'COLD_RECEIPTS', 'CLEANUP', 'DONE'] as const;
type Stage = typeof STAGES[number];
type Phase = 'WARM' | 'COLD';
type Input = { phase: Phase; root: string; keys: ReturnType<typeof encodeKeys> };
type Observation = { code: Stage; raw: number; admitted: number; denied: number; consumed: number };
type Report = { status: 'PASS' | 'FAIL'; phase: Phase | 'UNREAD'; step: Stage; pid: number;
  opened: number; closed: number; admissionsClosed: number; fetchAttempts: number; observations: Observation[] };
type Owned = { raw: ReturnType<typeof scriptedRaw>; memory: ReturnType<typeof admission>;
  instance: TextInstance | null; closed: boolean; admissionClosed: boolean };
type Running = Owned & { instance: TextInstance };

function inside(parent: string, child: string): boolean {
  const r = relative(parent, child);
  return r !== '' && !isAbsolute(r) && r !== '..' && !r.startsWith('..' + sep);
}

/** Explicit roots bind process-only TEMP/TMP; ordinary test runs use the OS temporary directory. */
function environmentRoot(): string {
  const explicit = process.env.GALATEA_TEST_ROOT;
  const configured = explicit === undefined ? tmpdir() : explicit;
  assert(typeof configured === 'string' && isAbsolute(configured), 'EXPLICIT_TEST_PARENT_REQUIRED');
  assert(lstatSync(configured).isDirectory() && !lstatSync(configured).isSymbolicLink(), 'TEST_PARENT_DIRECTORY_REQUIRED');
  const root = realpathSync(configured);
  if (explicit !== undefined) {
    for (const key of ['TEMP', 'TMP'] as const) {
      const value = process.env[key];
      assert(typeof value === 'string' && isAbsolute(value), 'PROCESS_ONLY_TEMP_REQUIRED');
      assert.equal(realpathSync(value), root, 'PROCESS_ONLY_TEMP_MUST_MATCH');
    }
  }
  assert(!root.toLowerCase().includes('onedrive'), 'SYNTHETIC_DATA_OUTSIDE_ONEDRIVE');
  const source = realpathSync(fileURLToPath(new URL('..', import.meta.url)));
  assert(root !== source && !inside(source, root), 'SYNTHETIC_DATA_OUTSIDE_SOURCE');
  return root;
}

async function readInput(): Promise<Input> {
  const chunks: Buffer[] = []; let bytes = 0;
  const timeout = setTimeout(() => process.stdin.destroy(new Error('STDIN_TIMEOUT')), 3000);
  try {
    for await (const chunk of process.stdin) {
      const part = Buffer.from(chunk); bytes += part.length;
      if (bytes > INPUT_LIMIT) { part.fill(0); throw new Error('STDIN_LIMIT'); }
      chunks.push(part);
    }
    const encoded = Buffer.concat(chunks);
    try {
      // Any JSON/schema error is caught by childMain; never print its error or the input.
      const input = JSON.parse(encoded.toString('utf8')) as Input;
      assert(input && typeof input === 'object' && Object.keys(input).sort().join(',') === 'keys,phase,root', 'INPUT_SCHEMA');
      assert(input.phase === 'WARM' || input.phase === 'COLD', 'INPUT_PHASE');
      assert(typeof input.root === 'string' && realpathSync(input.root) === environmentRoot(), 'CHILD_ROOT_BINDING');
      assert(input.keys && Object.keys(input.keys).sort().join(',') === 'ingressKey,keyEpoch,storageDEK', 'KEY_SCHEMA');
      assert(Number.isSafeInteger(input.keys.keyEpoch) && input.keys.keyEpoch > 0, 'KEY_EPOCH');
      for (const key of [input.keys.storageDEK, input.keys.ingressKey])
        assert(typeof key === 'string' && /^[A-Za-z0-9+/]{43}=$/.test(key) && Buffer.from(key, 'base64').length === 32, 'KEY_ENCODING');
      return input;
    } finally { encoded.fill(0); }
  } finally {
    clearTimeout(timeout); for (const chunk of chunks) chunk.fill(0); process.stdin.destroy();
  }
}

function totals(owned: Owned[]) {
  return { raw: owned.reduce((n, o) => n + o.raw.calls.length, 0),
    admitted: owned.reduce((n, o) => n + o.raw.gates.filter(Boolean).length, 0),
    denied: owned.reduce((n, o) => n + o.raw.gates.filter(gate => !gate).length, 0) };
}

function receipt(instance: TextInstance, id: string, state: 'completed_no_output' | 'unknown', reserved: boolean): void {
  assert.deepEqual(instance.reconcileReceipt(id), { kind: 'UNCHANGED', receipt: { state, reserved, deliveryId: null } });
}
function originalReceipts(instance: TextInstance): void {
  receipt(instance, REST_ID, 'completed_no_output', true);
  receipt(instance, UNKNOWN_ID, 'unknown', true);
}
function noReceipt(instance: TextInstance, id: string): void {
  assert.deepEqual(instance.reconcileReceipt(id), { kind: 'UNCHANGED', receipt: null });
}
async function idle(o: Running, state: 'AWAY' | 'PARTICIPATING', consumed: number): Promise<void> {
  const before = o.instance.snapshot(), calls = o.raw.calls.length, gates = [...o.raw.gates];
  assert.equal(before.state, 'OPEN'); assert.equal(before.live.state, state);
  assert.equal(before.live.callsConsumed, consumed);
  assert.equal(before.live.logicalPending, false); assert.equal(before.live.actualPending, false);
  await delay(50); await tick(); // Bounded idle observation, not an infinite/no-future-timer claim.
  assert.deepEqual(o.instance.snapshot(), before);
  assert.equal(o.raw.calls.length, calls); assert.deepEqual(o.raw.gates, gates);
}

async function duplicate(o: Running, requestId: string, selection: WorkingStateSelection): Promise<void> {
  const before = o.instance.snapshot(), calls = o.raw.calls.length, gates = [...o.raw.gates];
  assert.deepEqual(await o.instance.wakeOnce({ requestId, selection }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.deepEqual(o.instance.snapshot(), before);
  assert.equal(o.raw.calls.length, calls); assert.deepEqual(o.raw.gates, gates);
  originalReceipts(o.instance);
}
async function authorityRefused(o: Running, requestId: string, selection: WorkingStateSelection): Promise<void> {
  const before = o.instance.snapshot(), calls = o.raw.calls.length, gates = [...o.raw.gates];
  assert.deepEqual(await o.instance.wakeOnce({ requestId, selection }), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  noReceipt(o.instance, requestId);
  assert.deepEqual(o.instance.snapshot(), before);
  assert.equal(o.raw.calls.length, calls); assert.deepEqual(o.raw.gates, gates);
}

async function decide(o: Running, requestId: string, choice: 'ENTER' | 'REST', consumed: number): Promise<void> {
  const calls = o.raw.calls.length, gates = [...o.raw.gates];
  const selection = o.instance.select(emptySlots());
  o.raw.answer(decision(choice));
  assert.deepEqual(await o.instance.wakeOnce({ requestId, selection }), { kind: 'DECIDED', cycleId: requestId, choice, delivery: null });
  await until(() => !o.instance.snapshot().live.actualPending);
  assert.equal(o.raw.calls.length, calls + 1); assert.equal(o.raw.calls[calls]!.requestId, requestId);
  assert.deepEqual(o.raw.gates, [...gates, true]);
  assert.equal(o.instance.snapshot().live.callsConsumed, consumed);
  assert.equal(o.instance.snapshot().live.lastCycle?.inputTaken, false);
  assert.equal(o.instance.snapshot().live.lastCycle?.mode, 'AWAY');
  receipt(o.instance, requestId, 'completed_no_output', true);
}

async function budgetDenied(o: Running, requestId: string, consumed: number): Promise<void> {
  const calls = o.raw.calls.length, gates = [...o.raw.gates];
  // Source contract: a NEW request is claimed and raw.generate is invoked BEFORE its final gate
  // rejects budget. This UNKNOWN is intentionally created here; reserved=false, no refund/retry.
  o.raw.answer(decision('REST'));
  assert.deepEqual(await o.instance.wakeOnce({ requestId, selection: o.instance.select(emptySlots()) }),
    { kind: 'UNKNOWN', cycleId: requestId, code: 'RAW_FAILURE' });
  await until(() => !o.instance.snapshot().live.actualPending);
  assert.equal(o.raw.calls.length, calls + 1); assert.equal(o.raw.calls[calls]!.requestId, requestId);
  assert.deepEqual(o.raw.gates, [...gates, false]);
  assert.equal(o.instance.snapshot().live.callsConsumed, consumed);
  receipt(o.instance, requestId, 'unknown', false); originalReceipts(o.instance);
  await idle(o, 'AWAY', consumed);
}

function readTransfer(root: string): { scopeId: string; selection: WorkingStateSelection } {
  const path = join(root, TRANSFER_FILE), stat = lstatSync(path);
  assert(stat.isFile() && !stat.isSymbolicLink() && stat.size <= 512, 'TRANSFER_BOUND');
  const value = JSON.parse(readFileSync(path, 'utf8')) as { scopeId: string; selection: WorkingStateSelection };
  assert(value && Object.keys(value).sort().join(',') === 'scopeId,selection', 'TRANSFER_SCHEMA');
  assert(typeof value.scopeId === 'string' && /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/.test(value.scopeId), 'SYNTHETIC_SCOPE_ID');
  assert(JSON.stringify(value.selection) === '{"version":1}', 'INERT_SERIALIZED_SELECTION');
  return value;
}

async function childMain(): Promise<void> {
  let phase: Report['phase'] = 'UNREAD', step: Stage = 'STDIN', failure: Stage | null = null;
  let keys: KeySet | undefined, opened = 0, closed = 0, admissionsClosed = 0, fetchAttempts = 0;
  const owned: Owned[] = [], observations: Observation[] = [], releases: Array<() => void> = [];
  const originalFetch = globalThis.fetch;
  // This guards fetch only. It is not a claim about every possible network API.
  globalThis.fetch = (() => { fetchAttempts++; throw new Error('SYNTHETIC_FETCH_FORBIDDEN'); }) as typeof fetch;
  const observe = (code: Stage, o: Running): void => {
    observations.push({ code, ...totals(owned), consumed: o.instance.snapshot().live.callsConsumed });
  };
  async function close(o: Owned): Promise<void> {
    try {
      if (o.instance !== null && !o.closed) {
        const report = await o.instance.close(); o.closed = true; closed++;
        assert.equal(report.physicalPendingAtClose, false, 'SETTLE_RAW_BEFORE_CLOSE');
        assert.equal(report.live.actualPending, false); assert.equal(report.live.logicalPending, false);
        assert.equal(o.instance.snapshot().state, 'CLOSED');
      }
    } finally {
      if (!o.admissionClosed) { o.memory.close(); o.admissionClosed = true; admissionsClosed++; }
    }
  }
  try {
    const input = await readInput(); phase = input.phase;
    keys = { version: 2, keyEpoch: input.keys.keyEpoch,
      storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
    async function launch(mode: 'create' | 'open', scopeId: string | null, hourly: number, daily: number): Promise<Running> {
      assert(owned.every(o => o.closed && o.admissionClosed), 'PREVIOUS_INSTANCE_MUST_CLOSE');
      const o: Owned = { raw: scriptedRaw(), memory: admission(), instance: null, closed: false, admissionClosed: false };
      owned.push(o);
      const config = configFor({ mode, root: input.root, keys: keys!, scopeId, maxCalls: MAX_CALLS,
        raw: o.raw.raw, memory: o.memory, port: await freePort() });
      o.instance = await launchTextInstance({ ...config, choice: { ...config.choice, hourly, daily } }); opened++;
      assert.equal(o.instance.descriptor.mode, mode);
      if (scopeId !== null) assert.equal(o.instance.descriptor.scopeId, scopeId);
      assert.equal(o.instance.snapshot().live.lastCycle, null);
      return o as Running;
    }
    if (phase === 'WARM') {
      step = 'CREATE';
      assert.equal(readdirSync(input.root).length, 0, 'WARM_ROOT_MUST_BE_FRESH');
      provision(input.root);
      const o = await launch('create', null, 3, 4);
      step = 'BOOT'; await idle(o, 'AWAY', 0); assert.deepEqual(totals(owned), { raw: 0, admitted: 0, denied: 0 }); observe(step, o);
      step = 'WARM_REST'; await decide(o, REST_ID, 'REST', 1); observe(step, o);
      step = 'WARM_HOLD';
      const held = o.raw.hold(decision('ENTER')); let released = false;
      const release = (): void => {
        if (!released && o.raw.gates[1] === true) { held.release(); released = true; }
      };
      releases.push(release);
      const pending = o.instance.wakeOnce({ requestId: UNKNOWN_ID, selection: o.instance.select(emptySlots()) });
      void pending.catch(() => {}); // An assertion before await must not expose a later rejection payload.
      await until(() => o.raw.gates.length === 2);
      assert.deepEqual(o.raw.gates, [true, true]); assert.equal(o.instance.snapshot().live.actualPending, true);
      o.instance.pause();
      step = 'WARM_UNKNOWN';
      assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: UNKNOWN_ID, code: 'PAUSED' });
      assert.equal(o.instance.snapshot().live.logicalPending, false);
      assert.equal(o.instance.snapshot().live.actualPending, true);
      originalReceipts(o.instance); observe(step, o);
      step = 'WARM_SETTLED'; release(); await until(() => !o.instance.snapshot().live.actualPending);
      o.instance.resume(); await idle(o, 'AWAY', 2); originalReceipts(o.instance); observe(step, o);
      // No keys, input, messages, grant capability or run ticket is written to this transfer file.
      step = 'TRANSFER';
      // Serialize a genuinely current warm handle immediately before close, not an already retired one.
      const serialized = JSON.stringify(o.instance.select(emptySlots()));
      assert.equal(serialized, '{"version":1}');
      writeFileSync(join(input.root, TRANSFER_FILE), JSON.stringify({ scopeId: o.instance.descriptor.scopeId,
        selection: JSON.parse(serialized) as WorkingStateSelection }) + '\n', { flag: 'wx' });
      step = 'CLOSE'; await close(o);
    } else {
      const transfer = readTransfer(input.root);
      step = 'COLD_OPEN'; const o = await launch('open', transfer.scopeId, 3, 4);
      step = 'COLD_BOOT'; await idle(o, 'AWAY', 2); originalReceipts(o.instance);
      assert.deepEqual(totals(owned), { raw: 0, admitted: 0, denied: 0 }); observe(step, o);
      step = 'DUPLICATES'; const local = o.instance.select(emptySlots());
      await duplicate(o, REST_ID, local); await duplicate(o, UNKNOWN_ID, local); observe(step, o);
      step = 'AUTHORITY_REFUSALS';
      await authorityRefused(o, 'cold-unissued', Object.freeze({ version: 1 }));
      await authorityRefused(o, 'cold-serialized', transfer.selection);
      const retired = o.instance.select(emptySlots());
      o.instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'NONE' });
      await authorityRefused(o, 'cold-retired-grant', retired); observe(step, o);
      step = 'COLD_ENTER'; await decide(o, ENTER_ID, 'ENTER', 3); originalReceipts(o.instance); observe(step, o);
      step = 'ENTER_IDLE'; await idle(o, 'PARTICIPATING', 3); observe(step, o);
      o.instance.pause(); o.instance.resume(); await idle(o, 'AWAY', 3);
      // Historic spend=2 was seeded into the cold hour. After ENTER, hour=3 while total<4/day<4.
      step = 'HOUR_DENIED'; await budgetDenied(o, HOUR_ID, 3); observe(step, o);
      step = 'CLOSE'; await close(o);

      // Public launcher has no clock/window counter seam. A closed/reopened worker with independent
      // caps isolates daily reseeding from hourly and total limits; do not invent persisted timestamps.
      step = 'DAY_OPEN'; const day = await launch('open', transfer.scopeId, 5, 3);
      step = 'DAY_BOOT'; await idle(day, 'AWAY', 3); originalReceipts(day.instance);
      receipt(day.instance, ENTER_ID, 'completed_no_output', true); receipt(day.instance, HOUR_ID, 'unknown', false); observe(step, day);
      step = 'DAY_DENIED'; await budgetDenied(day, DAY_ID, 3); observe(step, day);
      step = 'CLOSE'; await close(day);

      step = 'TOTAL_OPEN'; const total = await launch('open', transfer.scopeId, 5, 5);
      step = 'TOTAL_BOOT'; await idle(total, 'AWAY', 3); originalReceipts(total.instance);
      receipt(total.instance, HOUR_ID, 'unknown', false); receipt(total.instance, DAY_ID, 'unknown', false); observe(step, total);
      step = 'COLD_REST'; await decide(total, FRESH_REST_ID, 'REST', 4); await idle(total, 'AWAY', 4); observe(step, total);
      // Both reconstructed windows are below 5; the unchanged lifetime maxCalls=4 is now binding.
      step = 'TOTAL_DENIED'; await budgetDenied(total, TOTAL_ID, 4); observe(step, total);
      step = 'COLD_RECEIPTS'; originalReceipts(total.instance);
      for (const id of [ENTER_ID, FRESH_REST_ID]) receipt(total.instance, id, 'completed_no_output', true);
      for (const id of [HOUR_ID, DAY_ID, TOTAL_ID]) receipt(total.instance, id, 'unknown', false);
      for (const id of ['cold-unissued', 'cold-serialized', 'cold-retired-grant']) noReceipt(total.instance, id);
      assert.deepEqual(owned.flatMap(entry => entry.raw.gates), [true, false, false, true, false]); observe(step, total);
      step = 'CLOSE'; await close(total);
    }
  } catch { failure = step; }
  finally {
    // On any failed assertion, fence logical work before releasing the owned synthetic hold.
    for (const o of owned) if (o.instance !== null && !o.closed) {
      try { o.instance.pause(); } catch { failure ??= 'CLEANUP'; }
    }
    for (const release of releases) { try { release(); } catch { failure ??= 'CLEANUP'; } }
    for (const o of owned) {
      try { if (o.instance !== null && !o.closed) await until(() => !o.instance!.snapshot().live.actualPending); }
      catch { failure ??= 'CLEANUP'; }
      try { await close(o); } catch { failure ??= 'CLEANUP'; }
    }
    keys?.storageDEK.fill(0); keys?.ingressKey.fill(0); globalThis.fetch = originalFetch;
  }
  if (fetchAttempts !== 0 || closed !== opened || admissionsClosed !== owned.length) failure ??= 'CLEANUP';
  const report: Report = { status: failure === null ? 'PASS' : 'FAIL', phase, step: failure ?? 'DONE', pid: process.pid,
    opened, closed, admissionsClosed, fetchAttempts, observations };
  // Only fixed codes/counts. No caught error, input, root, selection, messages or keys can be emitted.
  process.stdout.write(JSON.stringify(report) + '\n');
  if (failure !== null) process.exitCode = 1;
}

/** Validate before preserving output: unexpected bytes are redacted and fail, never echoed as errors. */
function safeReport(stdout: string): Report | null {
  try {
    const r = JSON.parse(stdout) as Report;
    if (!r || Object.keys(r).sort().join(',') !== 'admissionsClosed,closed,fetchAttempts,observations,opened,phase,pid,status,step'
      || !['PASS', 'FAIL'].includes(r.status) || !['WARM', 'COLD', 'UNREAD'].includes(r.phase) || !STAGES.includes(r.step)
      || ![r.pid, r.opened, r.closed, r.admissionsClosed, r.fetchAttempts].every(n => Number.isSafeInteger(n) && n >= 0)
      || !Array.isArray(r.observations) || r.observations.length > 32) return null;
    for (const o of r.observations)
      if (!o || Object.keys(o).sort().join(',') !== 'admitted,code,consumed,denied,raw' || !STAGES.includes(o.code)
        || ![o.raw, o.admitted, o.denied, o.consumed].every(n => Number.isSafeInteger(n) && n >= 0 && n <= 32)) return null;
    return stdout === JSON.stringify(r) + '\n' ? r : null;
  } catch { return null; }
}

function childEnvironment(root: string): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { TEMP: root, TMP: root, GALATEA_TEST_ROOT: root };
  // No inherited NODE_OPTIONS/debug/coverage/test-runner injection, and no synthetic keys in env.
  for (const key of ['SystemRoot', 'WINDIR', 'PATH', 'PATHEXT', 'ComSpec']) {
    const value = process.env[key]; if (value !== undefined) env[key] = value;
  }
  return env;
}

function childRunner(t: TestContext, root: string) {
  let order = 0;
  let runnerStopped = false;
  const STOP_GRACE_MS = 5000, STOP_FORCE_MS = 5000;
  const active = new Map<ChildProcess, { stop: () => Promise<void>; finalized: Promise<boolean> }>();
  t.after(async () => {
    runnerStopped = true;
    const results = await Promise.all([...active.values()].map(async owned => {
      await owned.stop();
      return owned.finalized;
    }));
    assert(results.every(Boolean), 'CHILD_CLEANUP_OR_FINALIZATION_FAILED');
  });
  return async (phase: Phase, keys: KeySet) => {
    assert(!t.signal.aborted, 'TEST_ABORTED_NO_NEW_CHILD');
    assert(!runnerStopped, 'RUNNER_STOPPED_NO_NEW_CHILD');
    const input = Buffer.from(JSON.stringify({ phase, root, keys: encodeKeys(keys) } satisfies Input), 'utf8');
    assert(input.length <= INPUT_LIMIT, 'PARENT_STDIN_LIMIT');
    let child: ChildProcess;
    try {
      child = spawn(process.execPath, ['--no-warnings', SELF, CHILD_FLAG], {
        stdio: 'pipe', windowsHide: true, env: childEnvironment(root),
      });
    } catch {
      input.fill(0); runnerStopped = true;
      const evidence = { terminal: 'FAILED_SPAWN_UNCONFIRMED', pid: 0, spawned: 0, exits: 0, closes: 0, processError: true };
      try { writeFileSync(join(root, phase.toLowerCase() + '.process.json'), JSON.stringify(evidence, null, 2) + '\n', { flag: 'wx' }); }
      catch { t.diagnostic('CHILD_EVIDENCE_WRITE_FAILED ' + JSON.stringify(evidence)); }
      throw new Error('CHILD_SPAWN_FAILED');
    }
    let spawned = 0, exits = 0, closes = 0, spawnOrder = 0, exitOrder = 0, closeOrder = 0;
    let exitCode: number | null = null, closeCode: number | null = null;
    let exitSignal: NodeJS.Signals | null = null, closeSignal: NodeJS.Signals | null = null;
    let processError = false, ioError = false, timedOut = false, overflow = false, outBytes = 0, errBytes = 0;
    let stdioMissing = false;
    let aborted = false, cleanupRequested = false, stopRequested = false, completed = false;
    let termRequested = false, termSent = false, forceRequested = false, forceSent = false;
    const out: Buffer[] = [], err: Buffer[] = [];
    let resolveClosed!: () => void, resolveStopped!: () => void, resolveFinalized!: (success: boolean) => void;
    const closing = new Promise<void>(resolve => { resolveClosed = resolve; });
    const stopped = new Promise<void>(resolve => { resolveStopped = resolve; });
    const finalized = new Promise<boolean>(resolve => { resolveFinalized = resolve; });
    let stopping: Promise<void> | undefined;
    const closureObserved = (): boolean => exits === 1 && closes === 1;
    const waitForClosure = async (ms: number): Promise<boolean> => {
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([closing, new Promise<void>(resolve => { timer = setTimeout(resolve, ms); })]);
        return closureObserved();
      } finally { clearTimeout(timer); }
    };
    const terminate = (force: boolean): void => {
      // Use only this owned ChildProcess handle, never a numeric/global PID kill or a retry loop.
      if (child.pid === undefined || exits !== 0 || closes !== 0) return;
      try {
        if (force) { forceRequested = true; forceSent = child.kill('SIGKILL'); }
        else { termRequested = true; termSent = child.kill('SIGTERM'); }
      } catch { processError = true; }
    };
    const stop = (): Promise<void> => {
      stopRequested = true; runnerStopped = true;
      // Defer signalling until stopping is assigned: synchronous kill errors cannot re-enter it.
      return stopping ??= Promise.resolve().then(async () => {
        if (closureObserved()) return;
        terminate(false);
        if (await waitForClosure(STOP_GRACE_MS)) return;
        terminate(true);
        await waitForClosure(STOP_FORCE_MS);
      }).finally(resolveStopped);
    };
    child.once('spawn', () => { spawned++; spawnOrder = ++order; });
    child.on('error', () => { processError = true; void stop(); });
    child.once('exit', (code, signal) => {
      exits++; exitOrder = ++order; exitCode = code; exitSignal = signal;
      if (closureObserved()) resolveClosed();
    });
    child.once('close', (code, signal) => {
      closes++; closeOrder = ++order; closeCode = code; closeSignal = signal;
      if (closureObserved()) resolveClosed();
    });
    const bounded = (parts: Buffer[], chunk: Buffer, bytes: number): void => {
      if (bytes <= OUTPUT_LIMIT) parts.push(Buffer.from(chunk)); else { overflow = true; void stop(); }
    };
    const onAbort = (): void => { aborted = true; void stop(); };
    let timeout: ReturnType<typeof setTimeout> | undefined;
    active.set(child, { stop: () => { cleanupRequested = true; return stop(); }, finalized });
    try {
      try {
        const { stdin, stdout, stderr } = child;
        // Native spawn failures can return before assigning any or all of the pipes.
        stdioMissing = stdin == null || stdout == null || stderr == null;
        if (stdioMissing) { ioError = true; void stop(); }
        for (const stream of [stdin, stdout, stderr])
          stream?.on('error', () => { ioError = true; void stop(); });
        stdout?.on('data', (chunk: Buffer) => { outBytes += chunk.length; bounded(out, chunk, outBytes); });
        stderr?.on('data', (chunk: Buffer) => { errBytes += chunk.length; bounded(err, chunk, errBytes); });
        t.signal.addEventListener('abort', onAbort, { once: true });
        timeout = setTimeout(() => { timedOut = true; void stop(); }, CHILD_TIMEOUT_MS);
        if (t.signal.aborted) onAbort();
        if (!stopRequested) stdin?.end(input, () => input.fill(0));
      } catch { ioError = true; void stop(); }
      // Deadline/abort/error settles stopped even when neither exit nor close ever arrives.
      await Promise.race([closing, stopped]);
      if (stopping !== undefined) await stopping;
      const stdout = Buffer.concat(out).toString('utf8'), stderr = Buffer.concat(err).toString('utf8');
      const report = overflow ? null : safeReport(stdout);
      // The child normally has empty stderr (--no-warnings); even malformed startup/fatal output
      // cannot smuggle stdin into retained logs or assertion diagnostics.
      const safeStderr = stderr === '' || stderr === 'CHILD_FATAL_FAILURE\n';
      const prefix = phase.toLowerCase();
      let logWriteError = false;
      try { writeFileSync(join(root, prefix + '.stdout.log'), report !== null || stdout === '' ? stdout : 'CHILD_STDOUT_REDACTED\n', { flag: 'wx' }); }
      catch { logWriteError = true; }
      try { writeFileSync(join(root, prefix + '.stderr.log'), safeStderr ? stderr : 'CHILD_STDERR_REDACTED\n', { flag: 'wx' }); }
      catch { logWriteError = true; }
      const terminal = stdioMissing ? 'FAILED_STDIO_UNAVAILABLE'
        : closureObserved() ? 'EXIT_CLOSE_OBSERVED' : 'FAILED_EXIT_CLOSE_UNCONFIRMED';
      const evidence = { terminal, pid: child.pid ?? 0, spawned, exits, closes, spawnOrder, exitOrder, closeOrder, exitCode, closeCode,
        exitSignal, closeSignal, processError, ioError, stdioMissing, timedOut, overflow, aborted, cleanupRequested, stopRequested,
        termRequested, termSent, forceRequested, forceSent, logWriteError, outBytes, errBytes,
        stdoutAccepted: report !== null, stderrAccepted: safeStderr };
      try { writeFileSync(join(root, prefix + '.process.json'), JSON.stringify(evidence, null, 2) + '\n', { flag: 'wx' }); }
      catch {
        t.diagnostic('CHILD_EVIDENCE_WRITE_FAILED ' + JSON.stringify(evidence));
        throw new Error('CHILD_EVIDENCE_WRITE_FAILED');
      }
      assert(!stdioMissing, 'CHILD_STDIO_UNAVAILABLE');
      assert(closureObserved(), 'CHILD_EXIT_CLOSE_UNCONFIRMED');
      assert(!logWriteError, 'CHILD_LOG_WRITE_FAILED');
      assert(!processError && !ioError && !timedOut && !overflow && !stopRequested && !aborted, 'CHILD_PROCESS_BOUNDARY_FAILED');
      assert.equal(spawned, 1); assert.equal(exits, 1); assert.equal(closes, 1);
      assert(spawnOrder < exitOrder && exitOrder < closeOrder, 'SPAWN_EXIT_CLOSE_ORDER');
      assert.equal(exitCode, 0, 'CHILD_EXIT_FAILED'); assert.equal(closeCode, 0, 'CHILD_CLOSE_FAILED');
      assert.equal(exitSignal, null); assert.equal(closeSignal, null);
      assert(safeStderr && stderr === '', 'CHILD_STDERR_FAILED'); assert(report !== null, 'CHILD_REPORT_REJECTED');
      assert.equal(report.status, 'PASS', 'CHILD_ASSERTION_FAILED_SEE_SAFE_STAGE'); assert.equal(report.step, 'DONE');
      assert.equal(report.phase, phase); assert.equal(report.pid, child.pid);
      assert(report.pid > 0 && report.pid !== process.pid, 'NATIVE_CHILD_PID_REQUIRED');
      assert.equal(report.fetchAttempts, 0);
      assert.equal(report.opened, phase === 'WARM' ? 1 : 3);
      assert.equal(report.closed, report.opened); assert.equal(report.admissionsClosed, report.opened);
      completed = true;
      return { report, evidence };
    } finally {
      try {
        clearTimeout(timeout); t.signal.removeEventListener('abort', onAbort); input.fill(0);
        // Unconfirmed termination is a failure. Release only our handles after retaining that evidence;
        // destroying pipes/unref must never be counted as an observed process exit or close.
        if (!closureObserved()) {
          child.stdin?.destroy(); child.stdout?.destroy(); child.stderr?.destroy(); child.unref();
        }
      } catch {
        completed = false;
        throw new Error('CHILD_CLEANUP_FAILED');
      } finally {
        if (!completed) runnerStopped = true;
        active.delete(child); resolveFinalized(completed);
      }
    }
  };
}

if (process.argv[2] === CHILD_FLAG) {
  // Never let an input-related parse/assertion error reach Node's default stack/source printer.
  await childMain().catch(() => { process.stderr.write('CHILD_FATAL_FAILURE\n'); process.exitCode = 1; });
} else {
  test('wake cold launcher: fresh explicit authority, retained UNKNOWN and reconstructed budgets across OS processes', { timeout: 120_000 }, async t => {
    const parent = environmentRoot(), root = mkdtempSync(join(parent, 'wake-cold-process-'));
    assert(inside(parent, realpathSync(root)), 'FRESH_FIXTURE_CONTAINMENT');
    t.diagnostic('WAKE_COLD_SYNTHETIC_ROOT: ' + root);
    const runChild = childRunner(t, root), keys = generateKeySet();
    const expected = (code: Stage, raw: number, admitted: number, denied: number, consumed: number): Observation =>
      ({ code, raw, admitted, denied, consumed });
    try {
      const warm = await runChild('WARM', keys);
      assert.deepEqual(warm.report.observations, [expected('BOOT', 0, 0, 0, 0), expected('WARM_REST', 1, 1, 0, 1),
        expected('WARM_UNKNOWN', 2, 2, 0, 2), expected('WARM_SETTLED', 2, 2, 0, 2)]);
      // runChild resolves only on close, after exit and pipe drain. Never start cold on a warm ACK.
      const cold = await runChild('COLD', keys);
      assert.notEqual(warm.report.pid, cold.report.pid, 'DISTINCT_OS_CHILDREN');
      assert(warm.evidence.closeOrder < cold.evidence.spawnOrder, 'WARM_FULLY_CLOSED_BEFORE_COLD');
      assert.deepEqual(cold.report.observations, [expected('COLD_BOOT', 0, 0, 0, 2), expected('DUPLICATES', 0, 0, 0, 2),
        expected('AUTHORITY_REFUSALS', 0, 0, 0, 2), expected('COLD_ENTER', 1, 1, 0, 3), expected('ENTER_IDLE', 1, 1, 0, 3),
        expected('HOUR_DENIED', 2, 1, 1, 3), expected('DAY_BOOT', 2, 1, 1, 3), expected('DAY_DENIED', 3, 1, 2, 3),
        expected('TOTAL_BOOT', 3, 1, 2, 3), expected('COLD_REST', 4, 2, 2, 4), expected('TOTAL_DENIED', 5, 2, 3, 4),
        expected('COLD_RECEIPTS', 5, 2, 3, 4)]);
    } finally { keys.storageDEK.fill(0); keys.ingressKey.fill(0); }
    // No rm/rmdir: both native storage and safe OS-process evidence deliberately remain for review.
  });
}
