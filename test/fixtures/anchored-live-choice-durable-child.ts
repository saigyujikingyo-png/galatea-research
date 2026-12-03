import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { generateKeySet } from '../../src/anchored-codec.ts';
import type { KeySet, StorageProfile } from '../../src/anchored-codec.ts';
import { AnchoredVault } from '../../src/anchored-vault.ts';
import type { AnchoredFault } from '../../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveChoiceHost } from '../../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../../src/chat-http-service.ts';
import type { ChatHttpService } from '../../src/chat-http-service.ts';
import type { SourceRef } from '../../src/contracts.ts';
import { createLinuxMemoryAdmission } from '../../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import type { WorkingStateSlots } from '../../src/private-working-state.ts';
import type { RawTextPort } from '../../src/raw-text-http.ts';
import { COLD_SAFETY_PROFILE } from '../../src/safety-format.ts';
import { publish } from '../retrieval-fixtures.ts';

// Independent fixture: public API handoff on c2ac2c1, without reading author source/tests.
// Real temporary encrypted storage; synthetic data/keys only. Retain every directory.
// Child keys arrive on stdin, never argv/environment/files. No model or network.
export const WHO = { tenantId: 'synthetic-durable-choice', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
export const PRIVATE = 'SYNTHETIC_PRIVATE_CHOICE_TEXT_MUST_NOT_ESCAPE';
export const MAX_CALLS = 16;
export type Host = ReturnType<typeof createAnchoredPublishedMemoryLiveChoiceHost>;
export type HostConfig = Parameters<typeof createAnchoredPublishedMemoryLiveChoiceHost>[0];
export type Worker = ReturnType<typeof createAnchoredLiveChoiceWorker>;
export type RawRequest = Parameters<RawTextPort['generate']>[0];
export const emptySlots = (): WorkingStateSlots => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
export const encoded = (choice: string, text?: string): string =>
  JSON.stringify({ version: 1, choice, ...(text === undefined ? {} : { text }) });
export const tick = (): Promise<void> => new Promise(resolve => setImmediate(resolve));
export async function idle(host: Host): Promise<void> {
  const deadline = performance.now() + 3000;
  while (host.snapshot().actualPending) { assert(performance.now() < deadline, 'physical fixture did not settle'); await tick(); }
}
export function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = Object.freeze(new Promise<T>(yes => { resolve = yes; }));
  return { promise, resolve };
}
export function harness(input: { root?: string; create?: boolean; keys?: KeySet; scopeId?: string;
  vaultDirectory?: string; storageProfile?: StorageProfile } = {}) {
  const root = input.root ?? mkdtempSync(join(tmpdir(), 'anchored-choice-independent-'));
  assert(!root.toLowerCase().includes('onedrive'));
  const hooks: { wall?: () => void; fault?: (point: AnchoredFault) => void; hostClock?: () => void } = {};
  const time = { wall: 100_000, mono: 1000 };
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-choice-authority',
    custodyDomain: 'synthetic-independent-custody' };
  const creating = input.create !== false;
  const authority = creating ? LocalSqliteAuthority.create(authorityConfig) : LocalSqliteAuthority.open(authorityConfig);
  const config = { directory: input.vaultDirectory ?? join(root, 'vault'), vaultId: 'synthetic-choice-vault',
    identity: 'synthetic-choice-instance', storageDomain: 'synthetic-payload', authority,
    keys: input.keys ?? generateKeySet(), ...(input.storageProfile === undefined ? {} : { storageProfile: input.storageProfile }) };
  const clock = { wall: () => { hooks.wall?.(); return time.wall; }, monotonic: () => time.mono };
  const options = { clock, fault: (point: AnchoredFault) => hooks.fault?.(point) };
  const vault = creating ? AnchoredVault.create(config, MAX_CALLS, options) : AnchoredVault.open(config, MAX_CALLS, options);
  const store = vault.store, scope = creating ? store.ensureScope(WHO) : store.scope(input.scopeId!);
  const hosts: Host[] = [], services: ChatHttpService[] = [];
  const rawCalls: RawRequest[] = [], steps: Array<(request: RawRequest) => Promise<string>> = [];
  const stats = { dispatches: 0, offers: 0, takes: 0 };
  const raw: RawTextPort = Object.freeze({ generate(request: RawRequest): Promise<string> {
    rawCalls.push(request);
    const step = steps.shift();
    if (step === undefined) return Object.freeze(Promise.reject(new Error('UNEXPECTED_SYNTHETIC_RAW')));
    return step(request); // Preserve the original physical Promise, without async/then assimilation.
  } });
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: () => time.mono,
      readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const worker = () => createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: MAX_CALLS, hourly: MAX_CALLS, daily: MAX_CALLS }, clock: () => time.mono });
  const configFor = (owner: Worker, refs: SourceRef[] = []): HostConfig => {
    const actual = createChatHttpService({ publicOrigin: 'https://synthetic-durable-choice.invalid',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, clock });
    services.push(actual);
    const service: ChatHttpService = Object.freeze({ handler: actual.handler, owner: Object.freeze({
      ...actual.owner,
      bindLive(options: Parameters<typeof actual.owner.bindLive>[0]) {
        const port = actual.owner.bindLive(options);
        return Object.freeze({ ...port,
          takeInput() { stats.takes++; return port.takeInput(); },
          offerPublicText(value: Parameters<typeof port.offerPublicText>[0]) { stats.offers++; return port.offerPublicText(value); },
        });
      },
    }) });
    return { worker: owner, run: store.beginRun(store.scope(scope.id)), identity: { ...WHO }, service,
      route: { lease: 'synthetic-fixed-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
        decide: true, takeInput: true, express: false },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: refs.map(ref => ({ ...ref })),
        read: true, choiceUse: true }, timeoutMs: 1000, clock: () => { hooks.hostClock?.(); return time.mono; } };
  };
  const mount = (value: HostConfig) => { const host = createAnchoredPublishedMemoryLiveChoiceHost(value); hosts.push(host); return host; };
  const gate = (request: RawRequest): boolean => {
    const allowed = request.validateBeforeSend() === true;
    if (allowed) stats.dispatches++;
    return allowed;
  };
  const choose = (choice: string, text?: string) => {
    steps.push(request => gate(request) ? Object.freeze(Promise.resolve(encoded(choice, text)))
      : Object.freeze(Promise.reject(new Error('SYNTHETIC_SEND_REFUSED'))));
  };
  const seed = (key: string, validTo: number | null = null) => {
    const event = store.acceptEvent(store.scope(scope.id), { source: 'synthetic-choice-source', eventKey: key,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: PRIVATE, occurredAt: null } });
    const source = { id: event.id, revision: event.revision };
    return { source, memory: publish(store, store.scope(scope.id), [source],
      { kind: 'claim', statement: PRIVATE + '-' + key, basis: 'self_report', validFrom: null, validTo }) };
  };
  const close = () => {
    delete hooks.wall; delete hooks.fault; delete hooks.hostClock;
    for (const host of hosts) host.close();
    for (const service of services) service.owner.close();
    memory.close(); vault.close(); authority.close();
  };
  return { root, hooks, time, authorityConfig, authority, config, clock, vault, store, scope, raw, memory,
    rawCalls, steps, stats, worker, configFor, mount, gate, choose, seed, close, hosts };
}
export type Harness = ReturnType<typeof harness>;
export const completed = Object.freeze({ state: 'completed_no_output', reserved: true, deliveryId: null });
export async function decide(f: Harness, host: Host, requestId: string, choice: 'REST' | 'ENTER' | 'SILENT' | 'LEAVE',
  selection = host.select(emptySlots())) {
  f.choose(choice);
  const result = await host.consider({ requestId, selection }); await idle(host);
  assert.equal(result.kind, 'DECIDED');
  if (result.kind === 'DECIDED') assert.deepEqual(result, { kind: 'DECIDED', cycleId: requestId, choice, delivery: null });
  assert.deepEqual(f.vault.requestReceipt(requestId), completed);
  return result;
}

type ChildInput = { phase: 'A' | 'B' | 'C' | 'D' | 'FAULT' | 'RECOVER'; root: string; scopeId?: string;
  vaultDirectory?: string; faultCase?: string; keys: { version: 2; keyEpoch: number; storageDEK: string; ingressKey: string } };
const IDS = ['rest-A', 'enter-A', 'silent-A', 'leave-A'];
async function childMain(): Promise<void> {
  let f: Harness | undefined, phase = 'UNREAD', step = 'READ_STDIN', networkCalls = 0;
  globalThis.fetch = (() => { networkCalls++; throw new Error('NETWORK_FORBIDDEN'); }) as typeof fetch;
  try {
    const chunks: Buffer[] = []; let bytes = 0;
    for await (const chunk of process.stdin) { const data = Buffer.from(chunk); bytes += data.length; assert(bytes <= 65_536); chunks.push(data); }
    const input = JSON.parse(Buffer.concat(chunks).toString('utf8')) as ChildInput;
    phase = input.phase;
    const keys: KeySet = { version: 2, keyEpoch: input.keys.keyEpoch,
      storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
    if (phase === 'RECOVER') {
      step = 'EXPLICIT_RECONCILE';
      const authority = LocalSqliteAuthority.open({ directory: join(input.root, 'authority'),
        authorityId: 'synthetic-choice-authority', custodyDomain: 'synthetic-independent-custody' });
      try {
        const row = authority.inspect('synthetic-choice-vault');
        if (row?.status === 'PREPARED') {
          assert(row.pending);
          assert.throws(() => AnchoredVault.open({ directory: join(input.root, 'vault'), vaultId: 'synthetic-choice-vault',
            identity: 'synthetic-choice-instance', storageDomain: 'synthetic-payload', authority, keys,
            storageProfile: COLD_SAFETY_PROFILE }, MAX_CALLS), /ANCHOR_PENDING/);
          AnchoredVault.reconcile({ authority, vaultId: 'synthetic-choice-vault',
            operationId: row.pending.operationId, keys, maxCalls: MAX_CALLS });
        }
      } finally { authority.close(); }
    }
    step = 'OPEN';
    f = harness({ root: input.root, keys, create: phase === 'A' || phase === 'FAULT',
      ...(input.scopeId === undefined ? {} : { scopeId: input.scopeId }),
      ...(input.vaultDirectory === undefined ? {} : { vaultDirectory: input.vaultDirectory }),
      storageProfile: COLD_SAFETY_PROFILE });
    const result: Record<string, unknown> = { status: 'PASS', phase, scopeId: f.scope.id };
    if (phase === 'A') {
      step = 'FOUR_CHOICES';
      f.vault.claim('old-unknown', 'fixed'); f.vault.reserve('old-unknown'); f.vault.terminal('old-unknown', 'unknown');
      const host = f.mount(f.configFor(f.worker()));
      for (const [index, choice] of (['REST', 'ENTER', 'SILENT', 'LEAVE'] as const).entries()) await decide(f, host, IDS[index]!, choice);
      assert.equal(host.snapshot().state, 'AWAY');
      assert.equal(host.snapshot().callsConsumed, 5);
      result.consumed = f.vault.reserved; result.unknown = f.vault.status.unknownRequests;
    } else if (phase === 'B' || phase === 'D') {
      step = 'NO_REPLAY_AFTER_REOPEN';
      const host = f.mount(f.configFor(f.worker()));
      assert.equal(host.snapshot().state, 'AWAY');
      for (const id of IDS) {
        assert.deepEqual(f.vault.requestReceipt(id), completed);
        const answer = await host.consider({ requestId: id, selection: host.select(emptySlots()) });
        assert.equal(answer.kind, 'NOT_STARTED');
        assert.deepEqual(f.vault.requestReceipt(id), completed);
      }
      assert.deepEqual(f.vault.requestReceipt('old-unknown'), { state: 'unknown', reserved: true, deliveryId: null });
      assert.throws(() => f!.vault.completeNoOutput('old-unknown'));
      assert.equal(f.rawCalls.length, 0); assert.equal(f.stats.takes, 0);
      assert.equal(f.vault.reserved, 5); assert.equal(f.vault.status.unknownRequests, 1);
      result.consumed = f.vault.reserved; result.unknown = f.vault.status.unknownRequests;
    } else if (phase === 'C') {
      step = 'COLD_ARCHIVE_BACKUP_RESTORE';
      const archived = AnchoredVault.archiveTerminalSafety({ authority: f.authority, vaultId: f.config.vaultId,
        keys, maxCalls: MAX_CALLS, targetDirectory: join(input.root, 'archived'), storageDomain: f.config.storageDomain, operationId: 'archive-once' });
      f.vault.close();
      const current = AnchoredVault.open({ ...f.config, directory: archived.newHead.directory }, MAX_CALLS, { clock: f.clock });
      try {
        assert.equal(current.status.coldIngressCount, 5);
        for (const id of IDS) assert.deepEqual(current.requestReceipt(id), completed);
        const head = current.head;
        current.completeNoOutput(IDS[0]!); assert.deepEqual(current.head, head);
        const backupDirectory = join(input.root, 'backup');
        current.exportBackup(backupDirectory);
        assert.deepEqual(AnchoredVault.verifyBackup({ backupDirectory, authority: f.authority, keys, maxCalls: MAX_CALLS }).head, head);
        assert.equal(current.status.lastAcknowledgedDeliveryId, null);
        const restored = AnchoredVault.restoreBackup({ backupDirectory, authority: f.authority, keys, maxCalls: MAX_CALLS,
          targetDirectory: join(input.root, 'restored'), storageDomain: f.config.storageDomain, operationId: 'restore-once' });
        result.vaultDirectory = restored.newHead.directory; result.cold = 5;
      } finally { current.close(); }
    } else if (phase === 'FAULT') {
      step = 'CLAIM_RESERVE_COMPLETE_FAULT';
      const host = f.mount(f.configFor(f.worker())), selection = host.select(emptySlots());
      const target = input.faultCase!.startsWith('claim-') ? 1 : input.faultCase!.startsWith('reserve-') ? 2 : 3;
      const point: AnchoredFault = input.faultCase!.endsWith('-prepared') ? 'prepared'
        : input.faultCase!.endsWith('-finalized') ? 'finalized' : 'stage-written';
      let commits = 0, faulted = false;
      f.hooks.fault = current => {
        if (current === 'stage-written') commits++;
        if (commits === target && current === point) { faulted = true; throw new Error(PRIVATE); }
      };
      f.choose('ENTER');
      const answer = await host.consider({ requestId: 'fault-R', selection });
      assert(faulted); assert.equal(answer.kind, 'UNKNOWN'); assert.notEqual(host.snapshot().state, 'PARTICIPATING');
      assert(!JSON.stringify(answer).includes(PRIVATE));
      const row = f.authority.inspect(f.config.vaultId);
      assert.equal(row?.status, point === 'prepared' ? 'PREPARED' : 'ACTIVE');
      result.authorityState = row?.status; result.dispatches = f.stats.dispatches;
      assert.equal(f.stats.dispatches, target === 3 ? 1 : 0);
    } else if (phase === 'RECOVER') {
      step = 'RECOVER_ACTUAL_FACT_NO_REPLAY';
      const isComplete = ['complete-prepared', 'complete-finalized'].includes(input.faultCase!);
      const reserved = !input.faultCase!.startsWith('claim-');
      const expected = { state: isComplete ? 'completed_no_output' : 'unknown', reserved, deliveryId: null };
      assert.deepEqual(f.vault.requestReceipt('fault-R'), expected);
      const host = f.mount(f.configFor(f.worker()));
      const answer = await host.consider({ requestId: 'fault-R', selection: host.select(emptySlots()) });
      assert.equal(answer.kind, 'NOT_STARTED'); assert.equal(f.rawCalls.length, 0);
      assert.deepEqual(f.vault.requestReceipt('fault-R'), expected);
      if (!isComplete) assert.throws(() => f!.vault.completeNoOutput('fault-R'));
      result.receipt = expected; result.consumed = f.vault.reserved;
    }
    step = 'FINAL_METADATA';
    assert.equal(f.stats.offers, 0); assert.equal(networkCalls, 0);
    if (phase !== 'FAULT' && phase !== 'C') assert.equal(f.vault.status.lastAcknowledgedDeliveryId, null);
    result.networkCalls = networkCalls; result.rawStarts = f.rawCalls.length;
    process.stdout.write(JSON.stringify(result) + '\n');
  } catch {
    process.stdout.write(JSON.stringify({ status: 'FAIL', phase, step }) + '\n');
    process.exitCode = 1;
  } finally { f?.close(); }
}
if (process.argv[2] === '--child') await childMain();
