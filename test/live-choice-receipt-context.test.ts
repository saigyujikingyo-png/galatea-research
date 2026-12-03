import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveChoiceHost, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import type { AnchoredPublishedMemoryLiveDeliveryConfig } from '../src/anchored-published-memory-live-choice-host.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveBinding, LiveOfferResult, LivePort } from '../src/chat-live-transport.ts';
import type { AnchoredLiveDeliverySnapshot } from '../src/live-choice-host.ts';
import { createLiveChoiceReceiptContext, LiveChoiceReceiptContextError, LIVE_CHOICE_RECEIPT_CONTEXT_LIMITS } from '../src/live-choice-receipt-context.ts';
import type { LiveChoiceReceiptContextConfig, ReceiptContextAssociation, ReceiptContextBinding, ReceiptContextResult, ReceiptContextView } from '../src/live-choice-receipt-context.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { claim, publish } from './retrieval-fixtures.ts';

const who = { tenantId: 'synthetic-context', subjectId: 'subject', personaId: 'test', relationshipId: 'test' };
const PRIVATE = 'SYNTHETIC_PRIVATE_BODY_NEVER_CONTEXT';
const INPUT_PRIVATE = 'SYNTHETIC_INPUT_BODY_NEVER_CONTEXT';
const choice = (value: string) => JSON.stringify({ version: 1, choice: value, ...(value === 'PUBLIC_TEXT' ? { text: PRIVATE } : {}) });
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
function available(result: ReceiptContextResult): ReceiptContextView {
  assert.equal(result.kind, 'AVAILABLE');
  if (result.kind !== 'AVAILABLE') throw Error('SYNTHETIC_UNAVAILABLE');
  return result;
}
function last(result: ReceiptContextResult) {
  const entry = available(result).entries.at(-1); assert(entry); return entry;
}
/** Shape-adversary tests deliberately substitute BOTH trusted inputs. This is not host authentication. */
function withSyntheticSnapshot(config: LiveChoiceReceiptContextConfig, host: LiveChoiceReceiptContextConfig['host']): LiveChoiceReceiptContextConfig {
  return { ...config, host, readAssociation(requestId) {
    const original = config.readAssociation?.(requestId);
    return original ? { ...original, host } : null;
  } };
}

/** Native Store, Safety and anchored host, with synthetic composition, transport and model-port seams.
 * No sockets, real messages, product API or existing vaults are used. New temp directories are retained. */
function fixture(t: TestContext, limits: Pick<LiveChoiceReceiptContextConfig, 'capacity' | 'maxEntries' | 'maxBytes'> = {},
  options: { takeInput?: boolean; activeArtifact?: boolean } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'galatea-receipt-context-'));
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic', custodyDomain: 'authority' });
  let wall = 100_000, mono = 100, grantActive = true, grantExpires = 101_000;
  let onWall: (() => void) | undefined;
  const vaultConfig = { directory: join(directory, 'vault'), vaultId: 'synthetic', identity: 'synthetic', storageDomain: 'vault', authority, keys: generateKeySet() };
  const vault = AnchoredVault.create(vaultConfig, 32, { clock: { wall: () => { onWall?.(); return wall; }, monotonic: () => mono } });
  const store = vault.store;
  const initialScope = store.ensureScope(who), scope = options.activeArtifact ? store.setLearningConsent(initialScope, true) : initialScope;
  const root = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'root', evidence: {
    speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: PRIVATE, occurredAt: null,
  } });
  const ref = publish(store, scope, [root], { ...claim, statement: PRIVATE, validTo: 100_500 });
  let run = store.beginRun(scope);
  if (options.activeArtifact) {
    // Synthetic Store metadata only; no artifact file, training, model or worker execution.
    const short = publish(store, scope, [root], { ...claim, statement: 'SYNTHETIC_ARTIFACT_SOURCE', validTo: 100_010 });
    const job = store.beginJob(scope, [short], 'training'), lease = store.claimLease(scope, job.id);
    const artifact = store.registerArtifact(scope, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-never-executed' });
    run = store.activateArtifact(scope, artifact.id);
  }
  let answer = choice('ENTER'), rawCalls = 0, offerCalls = 0, receiptCalls = 0;
  let inputPending = false, takeCalls = 0, inputsConsumed = 0, cycleDeliveryId: string | null = null;
  let rawHook: ((input: Parameters<RawTextPort['generate']>[0]) => Promise<string>) | undefined;
  let offerHook: ((offer: Parameters<LivePort['offerPublicText']>[0]) => LiveOfferResult) | undefined;
  let ack = false, binding: LiveBinding | null = null, operationId: string | null = null;
  const raw: RawTextPort = { generate(input) {
    assert.equal(input.validateBeforeSend(), true); rawCalls++;
    return rawHook ? rawHook(input) : Promise.resolve(answer);
  } };
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => mono, readMeminfo: () => 'MemTotal: 100000 kB\nMemAvailable: 100000 kB\n',
  });
  const service: ChatHttpService = { handler: () => {}, owner: {
    issuePairingCode: () => ({ code: 'synthetic', validForMs: 1 }), revokeSessions: () => {}, close: () => {},
    bindLive(options) {
      binding = Object.freeze({ run: options.run, routeLease: options.routeLease, serverEpoch: randomUUID(), roomEpoch: randomUUID(), senderId: 'sender', channelId: 'channel' });
      const original = binding;
      const fact = (id: string) => ({ kind: ack ? 'CLIENT_REPORTED_RECEIVED' as const : 'UNKNOWN' as const,
        serverEpoch: original.serverEpoch, roomEpoch: original.roomEpoch, operationId: id });
      return Object.freeze({ binding: () => original, takeInput() {
          takeCalls++;
          assert.equal(options.readCurrent(original, 'TAKE_INPUT').kind, 'current');
          if (!inputPending) return null;
          inputPending = false; inputsConsumed++;
          return Object.freeze({ kind: 'LIVE_INPUT_VOLATILE' as const, serverEpoch: original.serverEpoch, roomEpoch: original.roomEpoch,
            clientMessageId: randomUUID(), messageId: randomUUID(), text: INPUT_PRIVATE, acceptedAt: wall,
            sender: { id: 'sender', displayName: 'synthetic sender' }, channel: { id: 'channel', displayName: 'synthetic channel' } });
        },
        offerPublicText(offer: Parameters<LivePort['offerPublicText']>[0]) {
          offerCalls++; operationId = offer.operationId; cycleDeliveryId = offer.operationId;
          assert.equal(options.readCurrent(original, 'OUTPUT').kind, 'current');
          return offerHook ? offerHook(offer) : fact(offer.operationId);
        },
        receipt(id: string) { receiptCalls++; return id === operationId ? fact(id) : null; }, fence: () => {}, close: () => {},
      });
    },
  } };
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory, limits: { total: 32, hourly: 32, daily: 32 }, clock: () => mono });
  const hostConfig: AnchoredPublishedMemoryLiveDeliveryConfig = { worker, run, identity: who, service,
    route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: options.takeInput ?? false, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 1000, clock: () => mono,
  };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost(hostConfig);
  const selection = host.select({ goal: ref, adoptedConclusion: null, openQuestion: null, nextStep: null });
  let policyHook: ((binding: ReceiptContextBinding) => unknown) | undefined;
  // Synthetic launcher knows the actual wiring and grant deadline. Neither is inferred from receipts.
  const validateCurrent = (b: ReceiptContextBinding): unknown => policyHook ? policyHook(b) : grantActive && wall < grantExpires
    && JSON.stringify(b.run) === JSON.stringify(run) && b.contextGrant.refs[0]?.id === ref.id
    && b.contextGrant.refs[0]?.revision === ref.revision && b.route.lease === hostConfig.route.lease;
  const original: ReceiptContextAssociation = Object.freeze({ vault, host, run, identity: who,
    route: hostConfig.route, contextGrant: hostConfig.contextGrant, requestId: null, deliveryId: null });
  // Test-only capture from original consider/offer, never reconstructed from requestReceipt.
  const associations = new Map<string, ReceiptContextAssociation>();
  let associationHook: ((requestId: string | null, original: ReceiptContextAssociation | null) => ReceiptContextAssociation | null) | undefined;
  const readAssociation = (requestId: string | null): ReceiptContextAssociation | null => {
    const evidence = requestId === null ? original : associations.get(requestId) ?? null;
    return associationHook ? associationHook(requestId, evidence) : evidence;
  };
  const config: LiveChoiceReceiptContextConfig = { vault, host, run, identity: who,
    route: hostConfig.route, contextGrant: hostConfig.contextGrant, validateCurrent, readAssociation, ...limits };
  const context = createLiveChoiceReceiptContext(config);
  t.after(() => { context.close(); host.close(); memory.close(); vault.close(); authority.close(); });
  return { context, config, host, store, vault, root, ref, run, scope, selection, hostConfig,
    get rawCalls() { return rawCalls; }, get offerCalls() { return offerCalls; }, get receiptCalls() { return receiptCalls; },
    get takeCalls() { return takeCalls; }, get inputsConsumed() { return inputsConsumed; }, queueInput() { inputPending = true; },
    get binding() { assert(binding); return binding; },
    async cycle(id: string, value: string) {
      answer = choice(value); cycleDeliveryId = null;
      const result = await host.consider({ requestId: id, selection });
      if (result.kind !== 'NOT_STARTED' && !associations.has(id))
        associations.set(id, Object.freeze({ ...original, requestId: id, deliveryId: cycleDeliveryId }));
      return result;
    },
    setRaw(fn: typeof rawHook) { rawHook = fn; }, setOffer(fn: typeof offerHook) { offerHook = fn; },
    ack() { ack = true; }, revokeGrant() { grantActive = false; }, restoreGrant() { grantActive = true; },
    setGrantExpiry(value: number) { grantExpires = value; }, setWall(value: number) { wall = value; },
    setPolicy(fn: typeof policyHook) { policyHook = fn; }, setWallHook(fn: typeof onWall) { onWall = fn; },
    setAssociation(fn: typeof associationHook) { associationHook = fn; },
  };
}

test('explicit choices, attempt, client ACK and durable reconcile remain separate native facts', async t => {
  const f = fixture(t);
  assert.equal(available(f.context.read()).provenance, 'TRUSTED_COMPOSITION_INPUT');
  assert.deepEqual(available(f.context.read()).entries, []); assert.equal(f.rawCalls, 0);
  assert.equal((await f.cycle('enter', 'ENTER')).kind, 'DECIDED');
  const enter = last(f.context.read());
  assert.equal(enter.choice, 'ENTER'); assert.equal(enter.offer, 'NOT_APPLICABLE');
  assert.equal(enter.durableState, 'completed_no_output'); assert.equal(enter.clientAck, 'NOT_OBSERVED');
  await f.cycle('public', 'PUBLIC_TEXT');
  const head = f.vault.head, reserved = f.vault.reserved;
  const sent = last(f.context.read());
  assert.equal(sent.selection, 'DECIDED'); assert.equal(sent.choice, 'PUBLIC_TEXT');
  assert.equal(sent.offer, 'RETURNED'); assert.equal(sent.offerResult, 'UNKNOWN');
  assert.equal(sent.durableState, 'taken'); assert.equal(sent.durableReconcile, 'NOT_RECORDED');
  assert.equal(sent.physicalSettlement, 'NOT_EXPOSED'); assert.equal(sent.readByPersonOrSubject, 'NOT_ESTABLISHED');
  f.ack(); // Late ACK is deliberately not observable through lastCycle or requestReceipt alone.
  assert.deepEqual(last(f.context.read()), sent); assert.equal(f.receiptCalls, 0);
  assert.deepEqual(f.vault.head, head); assert.equal(f.vault.reserved, reserved);
  assert.equal(f.host.reconcileReceipt('public').kind, 'ACKNOWLEDGED');
  const reconciled = last(f.context.read());
  assert.equal(reconciled.offerResult, 'UNKNOWN'); assert.equal(reconciled.clientAck, 'RECORDED_DURABLY');
  assert.equal(reconciled.durableReconcile, 'ACKNOWLEDGED_RECORDED');
  assert.equal(reconciled.reconcileCallerResult, 'NOT_OBSERVED');
  assert.equal(reconciled.physicalSettlement, 'NOT_EXPOSED'); assert.equal(reconciled.readByPersonOrSubject, 'NOT_ESTABLISHED');
  assert.equal(f.rawCalls, 2); assert.equal(f.offerCalls, 1); assert.equal(f.vault.reserved, 2);
  assert.equal(available(f.context.read()).entries.length, 2);
});

test('an ACK in the offer result never performs or implies durable reconciliation', async t => {
  const f = fixture(t); await f.cycle('enter', 'ENTER'); f.context.read(); f.ack();
  await f.cycle('public', 'PUBLIC_TEXT');
  const entry = last(f.context.read());
  assert.equal(entry.clientAck, 'REPORTED_IN_OFFER'); assert.equal(entry.durableState, 'taken');
  assert.equal(entry.durableReconcile, 'NOT_RECORDED'); assert.equal(f.receiptCalls, 0);
});

test('entered-then-thrown output stays UNKNOWN even if the original ACK is later reconciled', async t => {
  const f = fixture(t); await f.cycle('enter', 'ENTER'); f.context.read();
  f.setOffer(() => { throw Error(PRIVATE); });
  assert.equal((await f.cycle('uncertain', 'PUBLIC_TEXT')).kind, 'UNKNOWN');
  const unknown = last(f.context.read());
  assert.equal(unknown.selection, 'UNKNOWN'); assert.equal(unknown.choice, null);
  assert.equal(unknown.offer, 'NOT_OBSERVED'); assert.equal(unknown.offerResult, null);
  assert.equal(unknown.durableState, 'taken'); // Consumption is not an observed offer or settlement.
  f.ack(); assert.equal(f.host.reconcileReceipt('uncertain').kind, 'ACKNOWLEDGED');
  const later = last(f.context.read());
  assert.equal(later.selection, 'UNKNOWN'); assert.equal(later.choice, null); assert.equal(later.unknownCode, 'DELIVERY_UNAVAILABLE');
  assert.equal(later.durableReconcile, 'ACKNOWLEDGED_RECORDED'); assert.equal(later.reconcileCallerResult, 'NOT_OBSERVED');
  assert.equal(later.physicalSettlement, 'NOT_EXPOSED'); assert.equal(later.readByPersonOrSubject, 'NOT_ESTABLISHED');
});

test('NOT_SENT and CONFLICT do not become delivery or retry permission', async t => {
  for (const kind of ['NOT_SENT', 'CONFLICT'] as const) await t.test(kind, async t => {
    const f = fixture(t); await f.cycle('enter', 'ENTER'); f.context.read();
    f.setOffer(offer => kind === 'NOT_SENT' ? { kind, code: 'NOT_CONNECTED' }
      : { kind, operationId: offer.operationId, serverEpoch: f.binding.serverEpoch, roomEpoch: f.binding.roomEpoch });
    await f.cycle('refused', 'PUBLIC_TEXT');
    const entry = last(f.context.read());
    assert.equal(entry.offer, 'RETURNED'); assert.equal(entry.offerResult, kind); assert.equal(entry.durableState, 'unknown');
    assert.equal(entry.clientAck, 'NOT_OBSERVED'); assert.equal(entry.durableReconcile, 'NOT_RECORDED');
    assert.equal((await f.cycle('refused', 'PUBLIC_TEXT')).kind, 'NOT_STARTED');
    assert.deepEqual(last(f.context.read()), entry); assert.equal(f.offerCalls, 1); assert.equal(f.rawCalls, 2);
  });
});

test('RAW_HELD survives logical timeout, receipt reads and view close until original raw settlement', async t => {
  const f = fixture(t);
  let finish!: (value: string) => void;
  const original = new Promise<string>(resolve => { finish = resolve; });
  f.setRaw(() => original);
  // The host has a bounded one-second timeout; the synthetic raw deliberately ignores abort.
  assert.equal((await f.cycle('held', 'ENTER')).kind, 'UNKNOWN');
  const view = available(f.context.read());
  assert.equal(view.rawOccupancy, 'RAW_HELD'); assert.equal(view.logicalPending, false);
  assert.equal(view.entries[0]?.selection, 'UNKNOWN'); assert.equal(view.entries[0]?.durableState, 'unknown');
  const reserved = f.vault.reserved;
  f.context.close(); assert.equal(f.host.snapshot().actualPending, true);
  assert.equal((await f.cycle('blocked', 'ENTER')).kind, 'NOT_STARTED');
  finish(choice('ENTER')); await tick(); await tick();
  assert.equal(f.host.snapshot().actualPending, false); assert.equal(f.vault.reserved, reserved);
  assert.equal(f.vault.requestReceipt('held')?.state, 'unknown');
  assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'CLOSED' });
});

test('source TTL, ancestor revocation, correction and consent/run changes fence the original view', async t => {
  const cases = ['ttl', 'ancestor', 'correction', 'consent', 'rollback'] as const;
  for (const kind of cases) await t.test(kind, async t => {
    const f = fixture(t); await f.cycle('one', 'REST'); f.context.read();
    if (kind === 'ttl') f.setWall(100_500);
    if (kind === 'ancestor') f.store.revoke(f.scope, f.root);
    if (kind === 'correction') f.store.reviseEvent(f.scope, f.root, { speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'NEW_SYNTHETIC', occurredAt: null });
    if (kind === 'consent') f.store.setLearningConsent(f.scope, true);
    if (kind === 'rollback') f.setWall(99_999);
    assert.equal(f.context.read().kind, 'UNAVAILABLE');
    f.setWall(100_000); assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'FENCED' });
    if (kind === 'rollback') assert.throws(() => f.vault.requestReceipt('one'), /ANCHOR_UNAVAILABLE/);
    else assert.equal(f.vault.requestReceipt('one')?.state, 'completed_no_output');
  });
});

test('grant expiry and revocation come from the required trusted gate and cannot revive cached context', async t => {
  for (const kind of ['expired', 'revoked'] as const) await t.test(kind, async t => {
    const f = fixture(t); await f.cycle('one', 'REST'); f.context.read();
    if (kind === 'expired') f.setGrantExpiry(100_000); else f.revokeGrant();
    assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'CURRENTNESS' });
    f.restoreGrant(); f.setGrantExpiry(200_000);
    assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'FENCED' });
  });
});

test('final source clock cannot return retained context after pause, close or source invalidation', async t => {
  for (const action of ['pause', 'host-close', 'context-close', 'source-expiry', 'source-mutation'] as const) await t.test(action, async t => {
    const f = fixture(t); await f.cycle('one', 'REST');
    assert.equal(last(f.context.read()).choice, 'REST');
    const head = f.vault.head, receipt = f.vault.requestReceipt('one'), reserved = f.vault.reserved;
    let samples = 0;
    f.setWallHook(() => {
      if (++samples !== 2) return;
      if (action === 'pause') f.host.pause();
      if (action === 'host-close') f.host.close();
      if (action === 'context-close') f.context.close();
      if (action === 'source-expiry') f.setWall(100_500);
      // The native Store rejects this reentrant mutation; the view must preserve that refusal.
      if (action === 'source-mutation') f.store.revoke(f.scope, f.root);
    });
    const result = f.context.read();
    assert.deepEqual(result, { kind: 'UNAVAILABLE', code: action === 'context-close' ? 'CLOSED' : 'CURRENTNESS' });
    assert.equal(samples, 2, 'the final native source clock is the adversarial boundary');
    assert(!('entries' in result)); f.setWallHook(undefined);
    if (action === 'pause') { assert.equal(f.host.snapshot().state, 'PAUSED'); f.host.resume(); }
    if (action === 'host-close') assert.equal(f.host.snapshot().state, 'CLOSED');
    assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: action === 'context-close' ? 'CLOSED' : 'FENCED' });
    assert.deepEqual(f.vault.head, head); assert.deepEqual(f.vault.requestReceipt('one'), receipt);
    assert.equal(f.vault.reserved, reserved); assert.equal(f.rawCalls, 1); assert.equal(f.offerCalls, 0);
  });
});

test('construction also samples the host after its final source clock', t => {
  const f = fixture(t); let samples = 0;
  f.setWallHook(() => { if (++samples === 2) f.host.pause(); });
  assert.throws(() => createLiveChoiceReceiptContext(f.config), /CURRENTNESS/);
  assert.equal(samples, 2); assert.equal(f.host.snapshot().state, 'PAUSED');
  f.setWallHook(undefined); assert.equal(f.rawCalls, 0);
});

test('takeInput:true records actual single-input consumption without consuming on a context read', async t => {
  const f = fixture(t, {}, { takeInput: true }); f.queueInput();
  available(f.context.read()); assert.equal(f.takeCalls, 0);
  await f.cycle('enter', 'ENTER'); assert.equal(last(f.context.read()).input, 'NOT_TAKEN');
  assert.equal(f.takeCalls, 0, 'AWAY choice does not consume queued input');
  f.setRaw(input => {
    assert(JSON.stringify(input.messages).includes(INPUT_PRIVATE), 'original host receives the synthetic input');
    return Promise.resolve(choice('SILENT'));
  });
  assert.equal((await f.cycle('with-input', 'SILENT')).kind, 'DECIDED');
  const view = f.context.read(), entry = last(view);
  assert.equal(entry.input, 'TAKEN'); assert.equal(entry.choice, 'SILENT');
  assert.equal(entry.readByPersonOrSubject, 'NOT_ESTABLISHED'); assert.equal(entry.clientAck, 'NOT_OBSERVED');
  assert(!JSON.stringify(view).includes(INPUT_PRIVATE)); assert(!JSON.stringify(view).includes(PRIVATE));
  assert.deepEqual(f.context.read(), view); assert.equal(f.takeCalls, 1); assert.equal(f.inputsConsumed, 1);
  f.setRaw(undefined);
  await f.cycle('empty-input', 'SILENT'); assert.equal(last(f.context.read()).input, 'NOT_TAKEN');
  assert.equal(f.takeCalls, 2); assert.equal(f.inputsConsumed, 1); assert.equal(f.offerCalls, 0);
});

test('valid active artifact expires at the final source boundary while the selected grant source stays valid', async t => {
  const f = fixture(t, {}, { activeArtifact: true }); assert.notEqual(f.run.artifactId, null);
  f.store.validateRun(f.run);
  assert.equal((await f.cycle('artifact-cycle', 'REST')).kind, 'DECIDED');
  assert.equal(last(f.context.read()).choice, 'REST');
  const head = f.vault.head, receipt = f.vault.requestReceipt('artifact-cycle'); let samples = 0;
  f.setWallHook(() => { if (++samples === 2) f.setWall(100_010); });
  assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'CURRENTNESS' });
  assert.equal(samples, 2); f.setWallHook(undefined);
  assert.doesNotThrow(() => f.store.retrievalSnapshot(f.run, [f.ref]), 'the selected memory still passes its own closure');
  assert.throws(() => f.store.validateRun(f.run), /STALE_SOURCE/);
  assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'FENCED' });
  assert.deepEqual(f.vault.head, head); assert.deepEqual(f.vault.requestReceipt('artifact-cycle'), receipt);
  assert.equal(f.rawCalls, 1); assert.equal(f.offerCalls, 0);
});

test('a constant true policy cannot supply missing association or authenticate a replacement snapshot', t => {
  const f = fixture(t);
  const { readAssociation: ignored, ...withoutAssociation } = f.config; void ignored;
  assert.throws(() => createLiveChoiceReceiptContext({ ...withoutAssociation, validateCurrent: () => true }), /PROVENANCE_UNAVAILABLE/);
  assert.throws(() => createLiveChoiceReceiptContext({ ...f.config, validateCurrent: () => true,
    readAssociation: () => null }), /PROVENANCE_UNAVAILABLE/);
  assert.throws(() => createLiveChoiceReceiptContext({ ...f.config, validateCurrent: () => true,
    readAssociation: () => true as never }), /INVALID_METADATA/);
  let snapshots = 0;
  const host = { snapshot: () => { snapshots++; return f.host.snapshot(); } };
  assert.throws(() => createLiveChoiceReceiptContext({ ...f.config, host, validateCurrent: () => true }), /PROVENANCE_UNAVAILABLE/);
  assert.equal(snapshots, 0); assert.equal(f.rawCalls, 0);
});

test('native receipt state and a true policy cannot replace the original per-request association', async t => {
  for (const fault of ['missing', 'run', 'identity', 'route', 'grant', 'source-revision', 'request', 'delivery', 'host'] as const)
    await t.test(fault, async t => {
      const f = fixture(t); await f.cycle('one', 'REST'); assert.equal(last(f.context.read()).choice, 'REST');
      const receipt = f.vault.requestReceipt('one'); assert.equal(receipt?.state, 'completed_no_output');
      f.setPolicy(() => true);
      f.setAssociation((id, original) => {
        if (id === null) return original;
        assert(original);
        if (fault === 'missing') return null;
        if (fault === 'run') return { ...original, run: { ...original.run, runtimeEpoch: original.run.runtimeEpoch + 1 } };
        if (fault === 'identity') return { ...original, identity: { ...original.identity, subjectId: 'foreign' } };
        if (fault === 'route') return { ...original, route: { ...original.route, lease: 'foreign' } };
        if (fault === 'grant') return { ...original, contextGrant: { ...original.contextGrant, disclosure: 'NONE' } };
        if (fault === 'source-revision') return { ...original, contextGrant: { ...original.contextGrant,
          refs: [{ ...f.ref, revision: f.ref.revision + 1 }] } };
        if (fault === 'request') return { ...original, requestId: 'foreign' };
        if (fault === 'delivery') return { ...original, deliveryId: randomUUID() };
        return { ...original, host: { snapshot: () => f.host.snapshot() } };
      });
      assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'PROVENANCE_UNAVAILABLE' });
      f.setAssociation(undefined);
      assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'FENCED' });
      assert.deepEqual(f.vault.requestReceipt('one'), receipt); assert.equal(f.rawCalls, 1);
    });
});

test('a missing association in an omitted retained row still refuses the complete view', async t => {
  const f = fixture(t, { capacity: 3, maxEntries: 1 });
  for (const id of ['first', 'second']) { await f.cycle(id, 'REST'); f.context.read(); }
  assert.equal(available(f.context.read()).omitted, 1);
  f.setAssociation((id, original) => id === 'first' ? null : original);
  assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'PROVENANCE_UNAVAILABLE' });
});

test('old run, wrong identity, foreign grant and unpublished sources fail at construction', t => {
  const f = fixture(t);
  const variants = [
    { ...f.config, run: { ...f.run, runtimeEpoch: f.run.runtimeEpoch + 1 }, validateCurrent: () => true },
    { ...f.config, identity: { ...who, subjectId: 'other' } },
    { ...f.config, contextGrant: { ...f.config.contextGrant, refs: [{ ...f.ref, revision: f.ref.revision + 1 }] } },
    { ...f.config, contextGrant: { ...f.config.contextGrant, refs: [f.root] }, validateCurrent: () => true },
    { ...f.config, run: { ...f.run, artifactId: 'unavailable' }, validateCurrent: () => true },
  ];
  for (const config of variants) assert.throws(() => createLiveChoiceReceiptContext(config), LiveChoiceReceiptContextError);
  assert.throws(() => createLiveChoiceReceiptContext({ ...f.config, validateCurrent: undefined } as never), /INVALID_CONFIG/);
  assert.equal(f.rawCalls, 0);
});

test('no historical import: an already-used host cannot be rebound under a new context declaration', async t => {
  const f = fixture(t); await f.cycle('old', 'REST');
  assert.throws(() => createLiveChoiceReceiptContext(f.config), /HISTORY_UNAVAILABLE/);
});

test('capacity, full retained scan, duplicate sampling, order and row/byte truncation are deterministic', async t => {
  const f = fixture(t, { capacity: 3, maxEntries: 2 });
  for (let i = 1; i <= 5; i++) {
    await f.cycle(`private-request-${i}`, 'REST');
    const view = available(f.context.read()), again = f.context.read();
    assert.deepEqual(again, view);
    assert.equal(view.scanned, Math.min(i, 3)); assert.equal(view.evicted, Math.max(0, i - 3));
    assert.deepEqual(view.entries.map(entry => entry.ordinal), i === 1 ? [1] : [i - 1, i]);
    assert.equal(view.omitted, Math.max(0, Math.min(i, 3) - 2));
    assert(Object.isFrozen(view)); assert(Object.isFrozen(view.entries)); assert(view.entries.every(Object.isFrozen));
  }
  const bytes = fixture(t, { capacity: 4, maxEntries: 4, maxBytes: 1024 });
  for (let i = 1; i <= 4; i++) { await bytes.cycle(String(i), 'REST'); bytes.context.read(); }
  const view = available(bytes.context.read());
  const retained = view.entries.length;
  assert(Buffer.byteLength(JSON.stringify(view)) <= 1024); assert(retained >= 1 && retained < 4);
  assert.deepEqual(view.entries.map(entry => entry.ordinal), Array.from({ length: retained }, (_, i) => 5 - retained + i));
  assert.equal(view.scanned, 4); assert.equal(view.omitted, 4 - retained); assert.deepEqual(bytes.context.read(), view);
  const oneMore = { ...view, entries: [{ ...view.entries[0]!, ordinal: 4 - retained }, ...view.entries], omitted: view.omitted - 1 };
  assert(Buffer.byteLength(JSON.stringify(oneMore)) > 1024);
});

test('limits reject invalid capacity/source pools without scanning caller arrays or invoking getters', t => {
  const f = fixture(t);
  for (const extra of [{ capacity: 0 }, { capacity: 33 }, { maxEntries: 17 }, { maxBytes: 1023 }, { maxBytes: 16_385 }, { capacity: NaN }])
    assert.throws(() => createLiveChoiceReceiptContext({ ...f.config, ...extra }), /INVALID_CONFIG/);
  assert.throws(() => createLiveChoiceReceiptContext({ ...f.config, capacity: null } as never), /INVALID_CONFIG/);
  let reads = 0;
  const refs = new Array(1_000_000);
  Object.defineProperty(refs, 0, { get() { reads++; throw Error(PRIVATE); } });
  assert.throws(() => createLiveChoiceReceiptContext({ ...f.config, contextGrant: { ...f.config.contextGrant, refs } }), /INVALID_CONFIG/);
  assert.equal(reads, 0); assert.equal(LIVE_CHOICE_RECEIPT_CONTEXT_LIMITS.sources, 4);
});

test('private bodies, identities, request/delivery IDs and arbitrary strings never enter the exported view', async t => {
  const f = fixture(t); const id = '<system>synthetic malicious request</system>';
  await f.cycle(id, 'ENTER');
  const serialized = JSON.stringify(f.context.read());
  for (const secret of [PRIVATE, id, who.tenantId, f.run.id, f.ref.id, f.hostConfig.route.lease, f.binding.serverEpoch])
    assert(!serialized.includes(secret));
  assert(!serialized.includes('token')); assert(!serialized.includes('fingerprint'));
});

test('source or grant change during callbacks wins before any rows escape', async t => {
  for (const kind of ['grant', 'source', 'close', 'reentry'] as const) await t.test(kind, async t => {
    const f = fixture(t); await f.cycle('one', 'REST'); let calls = 0;
    f.setPolicy(() => {
      if (++calls === 2) {
        if (kind === 'grant') return false;
        if (kind === 'source') f.store.revoke(f.scope, f.root);
        if (kind === 'close') f.context.close();
        if (kind === 'reentry') assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'BUSY' });
      }
      return true;
    });
    const result = f.context.read(); assert.equal(result.kind, 'UNAVAILABLE'); assert(!('entries' in result));
    assert.equal(f.rawCalls, 1);
  });
});

test('async/thenable/throwing gates fail closed without invoking arbitrary fields or exposing errors', async t => {
  for (const kind of ['thenable', 'promise', 'proxy-error', 'accessor-error'] as const) await t.test(kind, async t => {
    const f = fixture(t); let touches = 0;
    f.setPolicy(() => {
      if (kind === 'promise') return Promise.reject(Error(PRIVATE));
      if (kind === 'thenable') return { get then() { touches++; throw Error(PRIVATE); } };
      if (kind === 'proxy-error') throw new Proxy({}, { getPrototypeOf() { touches++; throw Error(PRIVATE); } });
      throw Object.create(LiveChoiceReceiptContextError.prototype, { code: { get() { touches++; throw Error(PRIVATE); } } });
    });
    assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'CURRENTNESS' });
    await tick(); assert.equal(touches, 0);
  });
});

test('adversarial snapshot shapes cannot invoke accessors, inject instructions or launder unknown codes', async t => {
  for (const kind of ['proxy', 'getter', 'unknown-code', 'wrong-cycle', 'foreign-delivery', 'conflicting-duplicate'] as const) await t.test(kind, async t => {
    const f = fixture(t); let altered: unknown = null, touches = 0;
    const host = { snapshot: () => (altered ?? f.host.snapshot()) as AnchoredLiveDeliverySnapshot };
    const context = createLiveChoiceReceiptContext(withSyntheticSnapshot(f.config, host)); t.after(() => context.close());
    await f.cycle('one', 'ENTER'); context.read();
    const original = f.host.snapshot(), cycle = original.lastCycle!;
    if (kind === 'proxy') altered = new Proxy({}, { getPrototypeOf() { touches++; throw Error(PRIVATE); } });
    if (kind === 'getter') altered = { ...original, get lastCycle() { touches++; throw Error(PRIVATE); } };
    if (kind === 'unknown-code') altered = { ...original, lastCycle: { ...cycle, result: { kind: 'UNKNOWN', cycleId: 'one', code: PRIVATE } } };
    if (kind === 'wrong-cycle') altered = { ...original, lastCycle: { ...cycle, cycleId: 'different' } };
    if (kind === 'conflicting-duplicate') altered = { ...original, lastCycle: { ...cycle, result: { kind: 'DECIDED', cycleId: 'one', choice: 'REST', delivery: null } } };
    if (kind === 'foreign-delivery') {
      await f.cycle('public', 'PUBLIC_TEXT'); const next = f.host.snapshot();
      assert(next.lastCycle?.result.kind === 'DECIDED');
      altered = { ...next, lastCycle: { ...next.lastCycle, result: { ...next.lastCycle.result,
        delivery: { ...next.lastCycle.result.delivery, operationId: randomUUID() } } } };
    }
    assert.deepEqual(context.read(), { kind: 'UNAVAILABLE', code: 'INVALID_METADATA' });
    assert.equal(touches, 0);
  });
});

test('only fixed fields are inspected; extra getters, toJSON and untrusted payloads are never traversed', async t => {
  const f = fixture(t); let touches = 0;
  const host = { snapshot: () => ({ ...f.host.snapshot(), get body() { touches++; return PRIVATE; },
    toJSON() { touches++; throw Error(PRIVATE); }, ignored: new Array(1_000_000) }) };
  const context = createLiveChoiceReceiptContext(withSyntheticSnapshot(f.config, host)); t.after(() => context.close());
  await f.cycle('one', 'REST'); assert.equal(last(context.read()).choice, 'REST'); assert.equal(touches, 0);
});

test('snapshot callbacks cannot change the observed cycle during the read or replace the captured method', async t => {
  const f = fixture(t); let reads = 0, drift = false;
  const host = { snapshot: () => { const value = f.host.snapshot(); reads++;
    return drift && reads % 2 === 0 ? { ...value, actualPending: !value.actualPending } : value;
  } };
  const context = createLiveChoiceReceiptContext(withSyntheticSnapshot(f.config, host)); t.after(() => context.close());
  host.snapshot = () => { throw Error('REPLACED_METHOD_MUST_NOT_RUN'); };
  await f.cycle('one', 'REST'); assert.equal(last(context.read()).choice, 'REST');
  reads = 0; drift = true;
  assert.deepEqual(context.read(), { kind: 'UNAVAILABLE', code: 'CURRENTNESS' });
});

test('the existing no-output host keeps silence/leave distinct and OUTPUT_DISABLED unknown', async t => {
  const f = fixture(t); f.host.close();
  const route = { ...f.hostConfig.route, express: false as const };
  const host = createAnchoredPublishedMemoryLiveChoiceHost({ ...f.hostConfig, route });
  const observed = new Set<string>();
  const context = createLiveChoiceReceiptContext({ ...f.config, host, route, readAssociation: requestId =>
    requestId === null || observed.has(requestId) ? { vault: f.vault, host, run: f.run, identity: who,
      route, contextGrant: f.hostConfig.contextGrant, requestId, deliveryId: null } : null });
  t.after(() => { context.close(); host.close(); });
  const selection = host.select({ goal: f.ref, adoptedConclusion: null, openQuestion: null, nextStep: null });
  for (const value of ['REST', 'ENTER', 'SILENT', 'LEAVE', 'ENTER', 'PUBLIC_TEXT']) {
    f.setRaw(() => Promise.resolve(choice(value)));
    const requestId = `no-output-${value}-${f.rawCalls}`;
    const result = await host.consider({ requestId, selection });
    assert.notEqual(result.kind, 'NOT_STARTED'); observed.add(requestId);
    const entry = last(context.read());
    if (value === 'PUBLIC_TEXT') {
      assert.equal(entry.selection, 'UNKNOWN'); assert.equal(entry.unknownCode, 'OUTPUT_DISABLED');
      assert.equal(entry.choice, null); assert.equal(entry.durableState, 'unknown');
    } else {
      assert.equal(entry.choice, value); assert.equal(entry.durableState, 'completed_no_output');
      assert.equal(entry.offer, 'NOT_APPLICABLE');
    }
    assert.equal(entry.clientAck, 'NOT_OBSERVED');
  }
  assert.equal(f.offerCalls, 0);
});

test('paused/closed host metadata is not reusable after resume or a later read', async t => {
  for (const action of ['pause', 'close'] as const) await t.test(action, async t => {
    const f = fixture(t); await f.cycle('one', 'REST'); f.context.read();
    f.host[action](); assert.equal(f.context.read().kind, 'UNAVAILABLE');
    f.host.resume(); assert.deepEqual(f.context.read(), { kind: 'UNAVAILABLE', code: 'FENCED' });
    assert.equal(f.rawCalls, 1); assert.equal(f.offerCalls, 0);
  });
});
