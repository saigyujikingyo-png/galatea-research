import assert from 'node:assert/strict';
import { randomBytes, randomUUID } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredConfig, AnchoredFault } from '../src/anchored-vault.ts';
import { generateKeySet, validateSafetyState } from '../src/anchored-codec.ts';
import type { StorageProfile } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { DurableMemory } from '../src/durable-memory.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveChoiceHost } from '../src/anchored-published-memory-live-choice-host.ts';
import type { AnchoredPublishedMemoryLiveChoiceHost, AnchoredPublishedMemoryLiveChoiceConfig } from '../src/anchored-published-memory-live-choice-host.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveBinding, LivePort } from '../src/chat-live-transport.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import type { WorkingStateSlots } from '../src/private-working-state.ts';
import { COLD_SAFETY_PROFILE } from '../src/safety-format.ts';
import { sealSafetySegment } from '../src/safety-segment.ts';
import { claim, publish } from './retrieval-fixtures.ts';

const who = { tenantId: 'synthetic-anchored-choice', subjectId: 'subject', personaId: 'synthetic', relationshipId: 'test' };
const slots = (patch: Partial<WorkingStateSlots> = {}): WorkingStateSlots => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null, ...patch });
const choice = (value: string, text?: string) => JSON.stringify({ version: 1, choice: value, ...(text === undefined ? {} : { text }) });
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
type RawInput = Parameters<RawTextPort['generate']>[0];

function fixture(t: TestContext, options: { profile?: StorageProfile; timeoutMs?: number; takeInput?: boolean } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'galatea-anchored-choice-author-'));
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic', custodyDomain: 'authority' });
  const keys = generateKeySet(); let wall = 100_000, mono = 100, wallReads = 0;
  let fault: ((point: AnchoredFault) => void) | undefined;
  const config: AnchoredConfig = { directory: join(directory, 'vault'), vaultId: 'synthetic', identity: 'synthetic', storageDomain: 'vault', authority, keys,
    ...(options.profile === undefined ? {} : { storageProfile: options.profile }) };
  const vaultOptions = { clock: { wall: () => { wallReads++; return wall; }, monotonic: () => mono }, fault: (point: AnchoredFault) => fault?.(point) };
  let vault = AnchoredVault.create(config, 16, vaultOptions);
  const scope = vault.store.ensureScope(who);
  const root = vault.store.acceptEvent(scope, { source: 'synthetic', eventKey: 'source', evidence: { speakerId: who.subjectId,
    speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_ANCESTOR', occurredAt: null } });
  const ref = publish(vault.store, scope, [root], { ...claim, statement: 'SYNTHETIC_SELECTED_PRIVATE' });
  const other = publish(vault.store, scope, [root], { ...claim, statement: 'SYNTHETIC_SECOND_PRIVATE' });
  let run = vault.store.beginRun(scope), answer = choice('REST'), rawHook: ((input: RawInput) => unknown) | undefined;
  let fetches = 0, takes = 0, offers = 0, sharedCloses = 0;
  const requests: RawInput[] = [], takeReceipts: ReturnType<AnchoredVault['requestReceipt']>[] = [];
  const raw: RawTextPort = { generate(input) {
    requests.push(input);
    assert.equal(vault.requestReceipt(input.requestId)?.state, 'pending');
    assert.equal(vault.requestReceipt(input.requestId)?.reserved, false);
    if (input.validateBeforeSend() !== true) return Promise.reject(Error('SYNTHETIC_REFUSAL'));
    fetches++; assert.equal(vault.requestReceipt(input.requestId)?.reserved, true);
    return rawHook ? rawHook(input) as Promise<string> : Promise.resolve(answer);
  } };
  const admission = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => mono, readMeminfo: () => 'MemTotal: 100000 kB\nMemAvailable: 100000 kB\n',
  });
  const memory = { check: admission.check, snapshot: admission.snapshot, close: () => { sharedCloses++; admission.close(); } };
  const hosts: AnchoredPublishedMemoryLiveChoiceHost[] = [];
  const makeWorker = () => createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 16, hourly: 16, daily: 16 }, clock: () => mono });
  let worker = makeWorker();
  const makeConfig = (selectedWorker = worker): AnchoredPublishedMemoryLiveChoiceConfig => {
    const serverEpoch = randomUUID(), roomEpoch = randomUUID();
    const service: ChatHttpService = { handler: () => {}, owner: {
      issuePairingCode: () => ({ code: 'synthetic', validForMs: 1 }), revokeSessions: () => {}, close: () => { sharedCloses++; },
      bindLive(input): LivePort {
        const binding: LiveBinding = Object.freeze({ run: input.run, routeLease: input.routeLease, serverEpoch, roomEpoch, senderId: 'sender', channelId: 'channel' });
        return Object.freeze({ binding: () => binding,
          takeInput: () => { takes++; assert.equal(input.readCurrent(binding, 'TAKE_INPUT').kind, 'current');
            takeReceipts.push(vault.requestReceipt('silent')); return null; },
          offerPublicText: () => { offers++; throw Error('OUTPUT_MUST_NOT_BE_OFFERED'); },
          receipt: () => null, fence: () => {}, close: () => {},
        });
      },
    } };
    return { worker: selectedWorker, run, identity: who, service,
      route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: options.takeInput ?? false, express: false },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref, other], read: true, choiceUse: true },
      timeoutMs: options.timeoutMs ?? 1000, clock: () => mono };
  };
  const makeHost = (selectedWorker = worker) => { const host = createAnchoredPublishedMemoryLiveChoiceHost(makeConfig(selectedWorker)); hosts.push(host); return host; };
  const host = makeHost();
  t.after(() => { for (const item of hosts) item.close(); admission.close(); vault.close(); authority.close(); });
  return { directory, authority, keys, config, raw, memory, host, ref, other, requests, takeReceipts, makeHost, makeConfig, makeWorker,
    get worker() { return worker; }, get vault() { return vault; }, get run() { return run; }, get wallReads() { return wallReads; },
    get fetches() { return fetches; }, get takes() { return takes; }, get offers() { return offers; }, get sharedCloses() { return sharedCloses; },
    answer: (value: string, text?: string) => { answer = choice(value, text); },
    rawHook: (value: (input: RawInput) => unknown) => { rawHook = value; },
    fault: (value: ((point: AnchoredFault) => void) | undefined) => { fault = value; },
    advance: (value: number) => { wall += value; mono += value; },
    reopen: (directoryOverride = config.directory) => {
      for (const item of hosts) item.close(); vault.close(); fault = undefined;
      vault = AnchoredVault.open({ ...config, directory: directoryOverride }, 16, vaultOptions);
      run = vault.store.beginRun(vault.store.scope(scope.id)); worker = makeWorker(); return makeHost();
    },
  };
}

test('four strict no-output decisions commit before reporting and never offer or ACK', async t => {
  const f = fixture(t, { takeInput: true }), selected = f.host.select(slots({ goal: f.ref }));
  for (const [id, decision] of [['rest', 'REST'], ['enter', 'ENTER'], ['silent', 'SILENT'], ['leave', 'LEAVE']] as const) {
    f.answer(decision); const result = await f.host.consider({ requestId: id, selection: selected });
    assert.deepEqual(result, { kind: 'DECIDED', cycleId: id, choice: decision, delivery: null });
    assert.deepEqual(f.vault.requestReceipt(id), { state: 'completed_no_output', reserved: true, deliveryId: null });
  }
  assert.equal(f.host.snapshot().state, 'AWAY'); assert.equal(f.vault.reserved, 4); assert.equal(f.offers, 0);
  assert.equal(f.takeReceipts[0]?.state, 'pending'); assert.equal(f.takeReceipts[0]?.reserved, false);
  assert.equal(f.vault.status.lastAcknowledgedDeliveryId, null);
  assert.throws(() => f.vault.consumeFeedback('rest'), /FEEDBACK_REQUIRES_DELIVERED_RECEIPT/);
});

test('same semantic selection is idempotently consumed despite a new handle/time; changed roles conflict', async t => {
  const f = fixture(t); let selected = f.host.select(slots({ goal: f.ref }));
  await f.host.consider({ requestId: 'stable-request', selection: selected }); f.advance(5);
  selected = f.host.select(slots({ goal: f.ref }));
  assert.deepEqual(await f.host.consider({ requestId: 'stable-request', selection: selected }), { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  selected = f.host.select(slots({ nextStep: f.other }));
  assert.deepEqual(await f.host.consider({ requestId: 'stable-request', selection: selected }), { kind: 'NOT_STARTED', code: 'INTERACTION_IDEMPOTENCY_CONFLICT' });
  assert.equal(f.fetches, 1); assert.equal(f.vault.reserved, 1);
});

test('requestReceipt and completed terminal idempotence do not tick wall or change head', async t => {
  const f = fixture(t), selection = f.host.select(slots());
  await f.host.consider({ requestId: 'receipt', selection });
  const head = f.vault.head, reads = f.wallReads;
  const receipt = f.vault.requestReceipt('receipt'); assert.equal(Object.isFrozen(receipt), true);
  assert.deepEqual(Object.keys(receipt!).sort(), ['deliveryId', 'reserved', 'state']);
  assert.equal(f.vault.requestReceipt('missing'), null); f.vault.completeNoOutput('receipt');
  assert.deepEqual(f.vault.head, head); assert.equal(f.wallReads, reads);
});

test('factory configs are closed and worker copies cannot forge identity', t => {
  const f = fixture(t), config = f.makeConfig();
  assert.equal(Object.isFrozen(f.worker), true); assert.deepEqual(Reflect.ownKeys(f.worker), []);
  for (const bad of [{ ...config, worker: {} }, { ...config, raw: f.raw }, { ...config, resources: {} },
    { ...config, route: { ...config.route, express: true } }])
    assert.throws(() => createAnchoredPublishedMemoryLiveChoiceHost(bad as never), /INVALID_CONFIG/);
  let getter = 0;
  assert.throws(() => createAnchoredLiveChoiceWorker({ get vault() { getter++; return f.vault; }, raw: f.raw, memory: f.memory,
    limits: { total: 16, hourly: 16, daily: 16 } }), /INVALID_CONFIG/);
  assert.equal(getter, 0); assert.equal(f.sharedCloses, 0);
});

test('closed consider shape and invalid opaque selection refuse before claim or raw', async t => {
  const f = fixture(t), selection = f.host.select(slots()); let getter = 0;
  for (const request of [{ requestId: '', selection }, { requestId: 'x\n', selection }, { requestId: 'x'.repeat(129), selection },
    { requestId: '\ud800', selection }, { requestId: 'x', selection, extra: 1 },
    { get requestId() { getter++; return 'x'; }, selection }])
    assert.deepEqual(await f.host.consider(request as never), { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  assert.equal(getter, 0);
  assert.equal((await f.host.consider({ requestId: 'unowned-selection', selection: { version: 1 } })).kind, 'NOT_STARTED');
  assert.equal(f.vault.requestReceipt('unowned-selection'), null); assert.equal(f.requests.length, 0);
});

test('PUBLIC_TEXT is legal wire but OUTPUT_DISABLED, unknown and never offered', async t => {
  const f = fixture(t), selection = f.host.select(slots({ goal: f.ref })); f.answer('ENTER');
  await f.host.consider({ requestId: 'enter', selection }); f.answer('PUBLIC_TEXT', 'SYNTHETIC_PUBLIC_CANDIDATE');
  assert.deepEqual(await f.host.consider({ requestId: 'disabled', selection }), { kind: 'UNKNOWN', cycleId: 'disabled', code: 'OUTPUT_DISABLED' });
  assert.deepEqual(f.vault.requestReceipt('disabled'), { state: 'unknown', reserved: true, deliveryId: null });
  assert.equal(f.offers, 0); assert.equal(f.host.snapshot().state, 'PARTICIPATING');
});

test('shared worker survives host close and keeps physical busy until the original late settlement', async t => {
  const f = fixture(t), second = f.makeHost(), selection = f.host.select(slots()), next = second.select(slots());
  let settle!: (value: string) => void;
  f.rawHook(() => new Promise<string>(resolve => { settle = resolve; }));
  const pending = f.host.consider({ requestId: 'pending', selection }); await tick(); f.host.close();
  assert.equal((await pending).kind, 'UNKNOWN'); assert.equal(f.host.snapshot().actualPending, true);
  assert.deepEqual(await second.consider({ requestId: 'later', selection: next }), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.vault.requestReceipt('later'), null); assert.equal(f.sharedCloses, 0);
  settle(choice('REST')); await tick(); await tick();
  assert.deepEqual(f.vault.requestReceipt('pending'), { state: 'unknown', reserved: true, deliveryId: null });
  f.rawHook(() => Promise.resolve(choice('REST')));
  assert.equal((await second.consider({ requestId: 'later', selection: next })).kind, 'DECIDED');
  assert.equal(f.vault.reserved, 2); assert.equal(second.snapshot().callsConsumed, 2);
});

test('unsupported settlement witness stays held and cannot be laundered by the worker facade', async t => {
  const f = fixture(t, { timeoutMs: 20 }), second = f.makeHost(), selected = f.host.select(slots()), other = second.select(slots());
  f.rawHook(() => ({ then(resolve: (value: string) => void) { resolve(choice('REST')); } }));
  const result = await f.host.consider({ requestId: 'unsupported', selection: selected });
  assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.host.snapshot().actualPending, true);
  assert.equal(f.vault.requestReceipt('unsupported')?.state, 'unknown');
  assert.deepEqual(await second.consider({ requestId: 'blocked', selection: other }), { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(f.vault.requestReceipt('blocked'), null);
});

test('commit callback close returns UNKNOWN while a finalized no-output receipt remains truthful', async t => {
  const f = fixture(t), selection = f.host.select(slots()); f.answer('ENTER');
  f.rawHook(() => { f.fault(point => { if (point === 'stage-written') f.host.close(); }); return Promise.resolve(choice('ENTER')); });
  const result = await f.host.consider({ requestId: 'commit-close', selection });
  assert.deepEqual(result, { kind: 'UNKNOWN', cycleId: 'commit-close', code: 'CLOSED' });
  assert.equal(f.host.snapshot().state, 'CLOSED');
  assert.deepEqual(f.vault.requestReceipt('commit-close'), { state: 'completed_no_output', reserved: true, deliveryId: null });
  f.fault(undefined); const reopened = f.reopen();
  assert.equal(reopened.snapshot().state, 'AWAY'); assert.equal(reopened.snapshot().callsConsumed, 1);
  const next = reopened.select(slots()); assert.equal((await reopened.consider({ requestId: 'commit-close', selection: next })).kind, 'NOT_STARTED');
  assert.equal(f.fetches, 1);
});

test('a PREPARED completion failure reports UNKNOWN and only explicit original reconciliation reveals the terminal', async t => {
  const f = fixture(t), selection = f.host.select(slots());
  f.rawHook(() => { f.fault(point => { if (point === 'prepared') throw Error('SYNTHETIC_COMMIT_FAILURE'); }); return Promise.resolve(choice('REST')); });
  const result = await f.host.consider({ requestId: 'prepared', selection });
  assert.equal(result.kind, 'UNKNOWN'); assert.equal(f.host.snapshot().state, 'AWAY');
  assert.throws(() => f.vault.requestReceipt('prepared'), /ANCHOR_UNAVAILABLE/); f.host.close(); f.vault.close();
  const row = f.authority.inspect(f.config.vaultId)!; assert.equal(row.status, 'PREPARED');
  AnchoredVault.reconcile({ authority: f.authority, vaultId: f.config.vaultId, operationId: row.pending!.operationId, keys: f.keys, maxCalls: 16 });
  const reopened = f.reopen(); assert.equal(reopened.snapshot().state, 'AWAY');
  assert.deepEqual(f.vault.requestReceipt('prepared'), { state: 'completed_no_output', reserved: true, deliveryId: null });
  assert.equal(f.fetches, 1);
});

test('pending boot becomes UNKNOWN and cannot upgrade or refund; completed survives restart', async t => {
  const f = fixture(t), selection = f.host.select(slots());
  await f.host.consider({ requestId: 'complete', selection });
  f.vault.claim('crash-before-result', 'synthetic'); f.vault.reserve('crash-before-result');
  const reopened = f.reopen(); assert.equal(reopened.snapshot().state, 'AWAY');
  assert.equal(f.vault.requestReceipt('complete')?.state, 'completed_no_output');
  assert.equal(f.vault.requestReceipt('crash-before-result')?.state, 'unknown');
  assert.throws(() => f.vault.completeNoOutput('crash-before-result'), /INTERACTION_TERMINATED/);
  assert.equal(f.vault.reserved, 2); assert.equal(reopened.snapshot().callsConsumed, 2);
});

test('cold archive, read-only receipt, backup and restore retain the no-output terminal', async t => {
  const f = fixture(t, { profile: COLD_SAFETY_PROFILE }), selection = f.host.select(slots());
  await f.host.consider({ requestId: 'cold-complete', selection }); f.host.close(); f.vault.close();
  const cold = join(f.directory, 'cold');
  AnchoredVault.archiveTerminalSafety({ authority: f.authority, vaultId: f.config.vaultId, keys: f.keys, maxCalls: 16,
    targetDirectory: cold, storageDomain: 'vault', operationId: 'archive-completed' });
  const coldHost = f.reopen(cold); assert.equal(coldHost.snapshot().callsConsumed, 1); assert.equal(f.vault.status.coldIngressCount, 1);
  const before = f.vault.head, reads = f.wallReads;
  assert.deepEqual(f.vault.requestReceipt('cold-complete'), { state: 'completed_no_output', reserved: true, deliveryId: null });
  f.vault.completeNoOutput('cold-complete'); assert.deepEqual(f.vault.head, before); assert.equal(f.wallReads, reads);
  const backup = join(f.directory, 'backup'); f.vault.exportBackup(backup); coldHost.close(); f.vault.close();
  const target = join(f.directory, 'restored');
  AnchoredVault.restoreBackup({ backupDirectory: backup, targetDirectory: target, storageDomain: 'vault',
    authority: f.authority, keys: f.keys, maxCalls: 16, operationId: 'restore-completed' });
  const restored = f.reopen(target); assert.equal(restored.snapshot().state, 'AWAY');
  assert.equal(f.vault.requestReceipt('cold-complete')?.state, 'completed_no_output');
  assert.equal(f.vault.reserved, 1); assert.equal(f.fetches, 1);
});

test('no-output invariants are checked in anchored hot and cold decoders', t => {
  const f = fixture(t, { profile: COLD_SAFETY_PROFILE });
  const identity = f.vault.head, base = { key: 'a'.repeat(64), fingerprint: 'b'.repeat(64), state: 'completed_no_output' as const,
    reserved: true, deliveryId: null, feedbackConsumed: false };
  for (const patch of [{ reserved: false }, { deliveryId: 'forged-delivery' }, { feedbackConsumed: true }]) {
    const entry = { ...base, ...patch };
    const safety = { version: 1 as const, identity: identity.identity, maxCalls: 16, reserved: entry.reserved ? 1 : 0,
      ingress: [entry], lastWall: 100_000, lastSourceRef: null, lastAcknowledgedDeliveryId: null };
    assert.throws(() => validateSafetyState(safety, identity, 16), /ANCHOR_CORRUPT/);
    assert.throws(() => sealSafetySegment([{ ordinal: 0, entry }], identity, randomBytes(32)), /SAFETY_COLD_ROWS/);
  }
});

test('completeNoOutput rejects unreserved/failed/ready/taken/acknowledged and M2 refuses the new state', t => {
  const f = fixture(t);
  f.vault.claim('unreserved', 'synthetic'); assert.throws(() => f.vault.completeNoOutput('unreserved'), /INTERACTION_TERMINATED/);
  f.vault.claim('failed', 'synthetic'); f.vault.terminal('failed', 'failed'); assert.throws(() => f.vault.completeNoOutput('failed'), /INTERACTION_TERMINATED/);
  f.vault.claim('delivery', 'synthetic'); f.vault.reserve('delivery');
  for (const state of ['ready', 'taken', 'acknowledged'] as const) {
    f.vault.terminal('delivery', state, 'synthetic-delivery');
    assert.throws(() => f.vault.completeNoOutput('delivery'), /INTERACTION_TERMINATED/);
  }
  const legacyDirectory = join(f.directory, 'legacy'); mkdirSync(legacyDirectory);
  const legacy = new DurableMemory({ directory: legacyDirectory, identity: 'synthetic', keyBase64: randomBytes(32).toString('base64') }, 2);
  t.after(() => legacy.close()); legacy.claim('legacy', 'synthetic'); legacy.reserve('legacy');
  assert.throws(() => legacy.terminal('legacy', 'completed_no_output' as never), /INVALID_INPUT/);
});
