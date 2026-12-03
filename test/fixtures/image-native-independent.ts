import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join } from 'node:path';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../../src/anchored-codec.ts';
import { AnchoredVault } from '../../src/anchored-vault.ts';
import type { AnchoredConfig, AnchoredFault } from '../../src/anchored-vault.ts';
import {
  createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost,
} from '../../src/anchored-published-memory-live-choice-host.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from '../../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../../src/chat-http-service.ts';
import type { ChatHttpService, LiveBinding, LivePort } from '../../src/chat-http-service.ts';
import type { Scope } from '../../src/contracts.ts';
import type { AnchoredImageOnceRequest, AnchoredLiveDeliveryResult, WakeOpportunityResult } from '../../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../../src/passive-time.ts';
import type { WorkingStateSlots } from '../../src/private-working-state.ts';
import type { RawTextPort } from '../../src/raw-text-http.ts';
import type {
  ImageAuthorizationContext, StaticImagePerceptionConfig, StaticImageRequest,
  StaticImageWorker, StaticImageWorkerCall, StaticImageWorkerReceipt,
} from '../../src/static-image-perception.ts';
import { MemoryStore } from '../../src/store.ts';
import { launchTextInstance } from '../../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig } from '../../src/text-instance-launcher.ts';
import { scene } from '../scene-authority-fixtures.ts';
import { publish } from '../retrieval-fixtures.ts';
import { CERT, KEY, freePort } from './text-instance-launcher-child.ts';

// Independent synthetic fixture for the frozen imageOnce API. No test runs on import.
// The old public TEST-ONLY TLS pair is used only by the real local launcher listener.
// No outbound connection, model, custom permit, fake vault or manufactured participation.
export const BASE = 'b650ba1699e9c2071df64f07c44c98464e25db64';
export const MODEL = Object.freeze({ id: 'synthetic-independent-image-model', version: 'v1' });
export const WORKER_ID = 'synthetic-independent-image-worker';
export const LITERAL = 'SYNTHETIC_IMAGE_NATIVE_CLAIM';
export const WHO = Object.freeze({ tenantId: 'synthetic-image-native', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' });
export const completed = Object.freeze({ state: 'completed_no_output', reserved: true, deliveryId: null });
export const unknown = Object.freeze({ state: 'unknown', reserved: true, deliveryId: null });
export const emptySlots = (): WorkingStateSlots =>
  ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
export const decision = (choice: 'ENTER' | 'REST' | 'SILENT' | 'LEAVE'): string => JSON.stringify({ version: 1, choice });
const now = performance.now.bind(performance);

export function deferred<T>() {
  let resolveValue!: (value: T) => void;
  const promise = Object.freeze(new Promise<T>(yes => { resolveValue = yes; }));
  return { promise, resolve: resolveValue };
}
/** Independent real-clock watchdog; never aborts the request and never supplies a settlement witness. */
export async function within<T>(promise: Promise<T>, label: string, ms = 2500): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([promise, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('WATCHDOG_' + label)), ms);
    })]);
  } finally { if (timer !== undefined) clearTimeout(timer); }
}
export async function until(predicate: () => boolean, label: string, ms = 2500): Promise<void> {
  const deadline = now() + ms;
  while (!predicate()) {
    assert(now() < deadline, 'WATCHDOG_' + label);
    await within(new Promise<void>(done => setImmediate(done)), label, Math.max(1, deadline - now()));
  }
}
function directory(t: TestContext): string {
  // Local D-drive and child-only TEMP/TMP/TMPDIR policy belongs to the independent runner.
  // Nullish selection deliberately rejects an explicit empty override instead of silently falling back.
  const root = process.env.GALATEA_TEST_ROOT ?? process.env.GALATEA_SYNTHETIC_TEST_ROOT ?? tmpdir();
  assert(root.length > 0 && isAbsolute(root), 'SYNTHETIC_TEST_ROOT_MUST_BE_ABSOLUTE');
  assert(!root.toLowerCase().includes('onedrive'), 'SYNTHETIC_RUNTIME_MUST_STAY_OUTSIDE_ONEDRIVE');
  const env = Object.fromEntries(['TEMP', 'TMP', 'TMPDIR', 'GALATEA_TEST_ROOT', 'GALATEA_SYNTHETIC_TEST_ROOT']
    .map(key => [key, process.env[key]]));
  const result = mkdtempSync(join(root, 'image-native-'));
  const index = { project: 'companion-core', worktree: process.cwd(), revision: BASE,
    owner: 'image-native-independent', startedAt: new Date().toISOString(), endedAt: null,
    state: 'SYNTHETIC_FIXTURE_RETAINED', root: result,
    ownedDirectories: [result, join(result, 'authority'), join(result, 'vault')], env };
  writeFileSync(join(result, 'fixture-index.json'), JSON.stringify(index, null, 2) + '\n',
    { encoding: 'utf8', flag: 'wx', mode: 0o600 });
  t.diagnostic('Synthetic fixture retained: ' + result);
  // The runner owns outcome/cleanup after child exit. Failed and UNKNOWN directories stay intact.
  return result;
}
export function imageReceipt(call: StaticImageWorkerCall, status: 'COMPLETED' | 'FAILED' = 'COMPLETED'): string {
  const common = { version: 1 as const, kind: 'static_image_worker_receipt' as const, workerId: WORKER_ID,
    requestId: call.requestId, requestDigest: call.requestDigest, mediaSha256: call.mediaSha256,
    model: { ...call.model }, question: call.question };
  const receipt: StaticImageWorkerReceipt = status === 'COMPLETED'
    ? { ...common, status, literalText: LITERAL } : { ...common, status };
  return JSON.stringify(receipt);
}
export function scriptedImage() {
  const calls: StaticImageWorkerCall[] = [], steps: Array<StaticImageWorker['process']> = [], releases: Array<() => void> = [];
  const generation = new AbortController();
  const worker: StaticImageWorker = Object.freeze({ id: WORKER_ID, model: MODEL, generation: generation.signal,
    process(call) {
      calls.push(call);
      const step = steps.shift();
      if (!step) throw new Error('UNSCRIPTED_IMAGE_PROCESS');
      return step(call); // Exact native Promise or deliberate throw/thenable: no async wrapper.
    } });
  const answer = (validations = 1, status: 'COMPLETED' | 'FAILED' = 'COMPLETED') => {
    steps.push(call => {
      for (let i = 0; i < validations; i++) call.validateBeforeUse();
      return Object.freeze(Promise.resolve(imageReceipt(call, status)));
    });
  };
  const hold = (validations = 1) => {
    const raw = deferred<string>(), entered = deferred<StaticImageWorkerCall>();
    let original: StaticImageWorkerCall | undefined;
    steps.push(call => {
      for (let i = 0; i < validations; i++) call.validateBeforeUse();
      original = call; entered.resolve(call); return raw.promise;
    });
    const release = () => { if (original) raw.resolve(imageReceipt(original)); };
    releases.push(release);
    return { promise: raw.promise, entered: entered.promise, release };
  };
  return { worker, generation, calls, steps, answer, hold, releaseAll: () => { for (const release of releases) release(); } };
}
export function scriptedText() {
  type Call = Parameters<RawTextPort['generate']>[0];
  const calls: Call[] = [], gates: boolean[] = [], steps: Array<(call: Call) => Promise<string>> = [], releases: Array<() => void> = [];
  const gate = (call: Call) => { const allowed = call.validateBeforeSend() === true; gates.push(allowed); assert(allowed, 'NATIVE_TEXT_GATE_REFUSED'); };
  const raw: RawTextPort = Object.freeze({ generate(call: Call) {
    calls.push(call); const step = steps.shift();
    assert(step, 'UNSCRIPTED_TEXT_GENERATE'); return step(call);
  } });
  const answer = (choice: Parameters<typeof decision>[0]) => steps.push(call => {
    gate(call); return Object.freeze(Promise.resolve(decision(choice)));
  });
  const hold = (choice: Parameters<typeof decision>[0]) => {
    const raw = deferred<string>(), entered = deferred<Call>();
    steps.push(call => { gate(call); entered.resolve(call); return raw.promise; });
    const release = () => raw.resolve(decision(choice)); releases.push(release);
    return { promise: raw.promise, entered: entered.promise, release };
  };
  return { raw, calls, gates, steps, answer, hold, releaseAll: () => { for (const release of releases) release(); } };
}
type WriteMethod = 'claim' | 'reserve' | 'completeNoOutput';
export type NativeWrite = Readonly<{ method: WriteMethod; requestId: string; fingerprint?: string }>;
export type NativeFixtureOptions = Readonly<{
  entry?: 'launcher' | 'host'; maxCalls?: number; timeoutMs?: number; enabled?: boolean; validTo?: number | null;
  captureNativeBinding?: boolean;
}>;
/** Minimal native observation, scoped by object identity. Every wrapper forwards to the original.
 * Only original-vault write/fault context is observable; no method is replaced by synthetic success. */
function observeNatives(t: TestContext) {
  const vaults = new Set<AnchoredVault>(), closed = new Set<AnchoredVault>(), stores = new Set<MemoryStore>();
  const writes: NativeWrite[] = [], late: string[] = [], sceneStores: MemoryStore[] = [];
  const operations: Array<Readonly<{ method: string; requestId: string | null }>> = [];
  const reads = { pws: 0, scene: 0, sceneBinds: 0 };
  let active: NativeWrite | null = null;
  const hooks: { afterWrite?: (write: NativeWrite) => void } = {};
  for (const method of ['claim', 'reserve', 'completeNoOutput', 'terminal', 'requestReceipt', 'close'] as const) {
    const original = AnchoredVault.prototype[method];
    const descriptor = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, method)!;
    Object.defineProperty(AnchoredVault.prototype, method, { ...descriptor, value: function(this: AnchoredVault, ...args: unknown[]) {
      const owned = vaults.has(this), before = active;
      if (owned) operations.push({ method, requestId: typeof args[0] === 'string' ? args[0] : null });
      if (owned && closed.has(this) && method !== 'close') late.push(method);
      const write: NativeWrite | null = owned && ['claim', 'reserve', 'completeNoOutput'].includes(method)
        ? { method: method as WriteMethod, requestId: String(args[0]),
            ...(method === 'claim' ? { fingerprint: String(args[1]) } : {}) } : null;
      if (write) { active = write; writes.push(write); }
      try {
        const result: unknown = Reflect.apply(original, this, args);
        if (owned && method === 'close') closed.add(this);
        if (write) hooks.afterWrite?.(write);
        return result;
      } finally { active = before; }
    } });
    t.after(() => Object.defineProperty(AnchoredVault.prototype, method, descriptor));
  }
  for (const field of ['head', 'reserved', 'status', 'store'] as const) {
    const descriptor = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, field)!;
    const getter = descriptor.get!;
    Object.defineProperty(AnchoredVault.prototype, field, { ...descriptor, get: function(this: AnchoredVault) {
      if (vaults.has(this) && closed.has(this)) late.push(field);
      return Reflect.apply(getter, this, []);
    } });
    t.after(() => Object.defineProperty(AnchoredVault.prototype, field, descriptor));
  }
  for (const method of ['retrievalSnapshotForRun', 'sceneSourceSnapshot'] as const) {
    const descriptor = Object.getOwnPropertyDescriptor(MemoryStore.prototype, method)!;
    const original = MemoryStore.prototype[method];
    Object.defineProperty(MemoryStore.prototype, method, { ...descriptor, value: function(this: MemoryStore, ...args: unknown[]) {
      if (method === 'sceneSourceSnapshot') sceneStores.push(this);
      if (stores.has(this)) {
        if (method === 'retrievalSnapshotForRun') reads.pws++; else reads.scene++;
      }
      return Reflect.apply(original, this, args);
    } });
    t.after(() => Object.defineProperty(MemoryStore.prototype, method, descriptor));
  }
  return { writes, operations, late, reads, sceneStores, hooks,
    get active() { return active; },
    attach(vault: AnchoredVault) { vaults.add(vault); stores.add(vault.store); },
    isClosed: (vault: AnchoredVault) => closed.has(vault),
  };
}
export async function nativeFixture(t: TestContext, options: NativeFixtureOptions = {}) {
  const entry = options.entry ?? 'launcher', maxCalls = options.maxCalls ?? 16, timeoutMs = options.timeoutMs ?? 30_000;
  assert(!options.captureNativeBinding || entry === 'host', 'BINDING_CAPTURE_REQUIRES_ORIGINAL_HOST');
  let nativeBinding: LiveBinding | null = null;
  const root = directory(t), trace = observeNatives(t), keys = generateKeySet();
  const hooks: { wall?: () => void; hostClock?: () => void; budgetClock?: () => void;
    fault?: (point: AnchoredFault) => void; authorize?: StaticImagePerceptionConfig['authorize'] } = {};
  // These original APIs register both sample and callback-free read with passiveTimeReader.
  const wall = createManualLiveChoiceClock(100_000, () => hooks.wall?.());
  const hostClock = createManualLiveChoiceClock(1000, () => hooks.hostClock?.());
  const budgetClock = createManualLiveChoiceClock(1000, () => hooks.budgetClock?.());
  const text = scriptedText(), image = scriptedImage(), authorizations: ImageAuthorizationContext[] = [];
  const authorize: StaticImagePerceptionConfig['authorize'] = context => {
    authorizations.push(context); return hooks.authorize ? hooks.authorize(context) : true;
  };
  const imageConfig = Object.freeze({ worker: image.worker, authorize });
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-image-authority',
    custodyDomain: 'synthetic-image-custody' };
  const baseVaultConfig = { directory: join(root, 'vault'), vaultId: 'synthetic-image-vault',
    identity: 'synthetic-image-instance', storageDomain: 'synthetic-image-payload', keys };
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  let authority: LocalSqliteAuthority | undefined, vault: AnchoredVault | undefined;
  let instance: TextInstance | null = null, host: AnchoredPublishedMemoryLiveDeliveryHost | null = null;
  let service: ChatHttpService | null = null;
  let closed = false;
  const close = async () => {
    if (closed) return;
    if (instance) await within(instance.close(), 'INSTANCE_CLOSE');
    else { host?.close(); service?.owner.close(); vault?.close(); authority?.close(); }
    closed = true;
  };
  t.after(async () => {
    delete hooks.wall; delete hooks.hostClock; delete hooks.budgetClock; delete hooks.fault;
    delete hooks.authorize; delete trace.hooks.afterWrite;
    try { await close(); }
    finally { text.releaseAll(); image.releaseAll(); memory.close(); }
  });
  const fault = (point: AnchoredFault) => hooks.fault?.(point);
  const nativeCreate = AnchoredVault.create, nativeOpen = AnchoredVault.open;
  let capturedConfig: AnchoredConfig | undefined;
  // Only capture the real launcher's vault at this exact new directory. Original construction/fault
  // semantics stay intact. Launcher uses original system clocks; the direct owner uses native manual clocks.
  const createDescriptor = Object.getOwnPropertyDescriptor(AnchoredVault, 'create')!;
  Object.defineProperty(AnchoredVault, 'create', { ...createDescriptor, value:
    function(config: AnchoredConfig, limit: number, nativeOptions?: Parameters<typeof nativeCreate>[2]) {
      const result = nativeCreate(config, limit, config.directory === baseVaultConfig.directory
        ? { ...nativeOptions, fault } : nativeOptions);
      if (config.directory === baseVaultConfig.directory) { vault = result; capturedConfig = config; trace.attach(result); }
      return result;
    } });
  let config: TextInstanceConfig | null = null;
  try {
    authority = LocalSqliteAuthority.create(authorityConfig);
    if (entry === 'launcher') {
      authority.close(); authority = undefined;
      const port = await within(freePort(), 'LOOPBACK_PORT');
      config = {
        mode: 'create', authority: authorityConfig, vault: { ...baseVaultConfig, maxCalls },
        scope: { identity: WHO, scopeId: null },
        contact: { publicOrigin: 'https://localhost:' + port, sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
          channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, routeLease: 'synthetic-image-route', takeInput: true },
        tls: { key: KEY, cert: CERT, host: '127.0.0.1', port },
        quotation: { namespace: 'synthetic-image-quote', speakerId: 'synthetic-third-party',
          permissions: { admit: true, publishQuote: true, recall: true, correct: true, revoke: true } },
        choice: { refs: [], disclosure: 'NONE', timeoutMs, hourly: maxCalls, daily: maxCalls },
        raw: text.raw, memory, ...(options.enabled === false ? {} : { image: imageConfig }),
      };
      instance = await within(launchTextInstance(config), 'LAUNCH', 10_000);
    } else {
      vault = AnchoredVault.create({ ...baseVaultConfig, authority }, maxCalls,
        { clock: { wall: wall.sample, monotonic: hostClock.sample } });
    }
  } finally { Object.defineProperty(AnchoredVault, 'create', createDescriptor); }
  assert(vault && capturedConfig); const originalVault = vault, store = vault.store;
  assert.equal(Object.getPrototypeOf(originalVault), AnchoredVault.prototype);
  assert.equal(Object.getPrototypeOf(store), MemoryStore.prototype);
  const scope = instance ? store.scope(instance.descriptor.scopeId) : store.ensureScope(WHO);
  const seed = (name: string, validTo: number | null = null) => {
    const current = store.scope(scope.id);
    const event = store.acceptEvent(current, { source: 'synthetic-native-image', eventKey: name,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'observation',
        selectedText: 'SYNTHETIC_SOURCE_' + name, occurredAt: null } });
    const source = { id: event.id, revision: event.revision };
    const memory = publish(store, current, [source], { kind: 'claim', basis: 'observation',
      statement: 'SYNTHETIC_PUBLISHED_' + name, validFrom: null, validTo });
    return { source, memory, ...scene(current, source, 'observation') };
  };
  const selected = seed('selected', options.validTo ?? null), unselected = seed('unselected');
  if (entry === 'host') {
    assert(authority);
    service = createChatHttpService({ publicOrigin: 'https://synthetic-image.invalid',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
      clock: { wall: wall.sample, monotonic: hostClock.sample } });
    const run = store.beginRun(store.scope(scope.id));
    const worker = createAnchoredLiveChoiceWorker({ vault: originalVault, raw: text.raw, memory,
      limits: { total: maxCalls, hourly: maxCalls, daily: maxCalls }, clock: budgetClock.sample,
      ...(options.enabled === false ? {} : { image: imageConfig }) });
    const mount = () => createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service: service!,
      route: { lease: 'synthetic-image-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
        decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [selected.memory, unselected.memory],
        read: true, choiceUse: true, disclosure: 'NONE' }, timeoutMs, clock: hostClock.sample });
    if (!options.captureNativeBinding) host = mount();
    else {
      // Observe only the original bind call's return during synchronous construction.
      // Do not replace the service, owner, reader, arguments or native port, or bind a second room.
      const owner = service.owner, bind = owner.bindLive, apply = Reflect.apply;
      const descriptor = Object.getOwnPropertyDescriptor(Reflect, 'apply')!;
      let captures = 0;
      Object.defineProperty(Reflect, 'apply', { ...descriptor,
        value(target: Function, receiver: unknown, args: ArrayLike<unknown>): unknown {
          const result: unknown = apply(target, receiver, args);
          if (target === bind && receiver === owner) {
            captures++; nativeBinding = (result as LivePort).binding();
          }
          return result;
        },
      });
      try { host = mount(); }
      finally { Object.defineProperty(Reflect, 'apply', descriptor); }
      assert.equal(captures, 1, 'CAPTURE_EXACTLY_ONE_ORIGINAL_BIND_RETURN');
      assert(nativeBinding && Object.isFrozen(nativeBinding));
    }
  } else {
    instance!.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',
      refs: [selected.memory, unselected.memory], read: true, choiceUse: true, disclosure: 'NONE' });
  }
  const client = instance ?? host!;
  const select = () => client.select({ ...emptySlots(), goal: selected.memory, nextStep: selected.memory });
  const live = () => instance ? instance.snapshot().live : host!.snapshot();
  const idle = () => until(() => !live().actualPending, 'PHYSICAL_IDLE');
  const choose = async (requestId: string, choice: Parameters<typeof decision>[0], wake = false) => {
    text.answer(choice);
    const request = { requestId, selection: select() };
    const result = await within<AnchoredLiveDeliveryResult | WakeOpportunityResult>(
      wake ? client.wakeOnce(request) : client.consider(request), 'NATIVE_' + choice);
    assert.deepEqual(result, { kind: 'DECIDED', cycleId: requestId, choice, delivery: null });
    await idle(); assert.deepEqual(originalVault.requestReceipt(requestId), completed);
    return result;
  };
  const request = (requestId: string, selection = select()): AnchoredImageOnceRequest => {
    const bytes = Uint8Array.from(Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64'));
    const current: Scope = store.scope(scope.id), at = entry === 'host' ? wall.read() : Date.now();
    const declaration: StaticImageRequest = { version: 1, kind: 'static_image_request', id: requestId,
      epoch: { id: current.id, generation: current.generation, consentRevision: current.consentRevision },
      sourceRefs: [selected.source], media: { sha256: createHash('sha256').update(bytes).digest('hex'),
        modality: 'image', acquisition: 'synthetic', sourceRef: selected.source, capturedAt: at, acquiredAt: at },
      validUntil: at + 60_000, model: MODEL, question: 'Describe the synthetic pixel.', task: 'caption', normalization: null };
    return { requestId, selection, requestJson: JSON.stringify(declaration), bytes,
      catalogJson: JSON.stringify(selected.catalog), packetJson: JSON.stringify(selected.packet) };
  };
  const coldRead = (ids: readonly string[]) => {
    assert(trace.isClosed(originalVault), 'COLD_READ_REQUIRES_ORIGINAL_OWNER_CLOSED');
    const coldAuthority = LocalSqliteAuthority.open(authorityConfig);
    try {
      const anchor = coldAuthority.inspect(baseVaultConfig.vaultId);
      const cold = nativeOpen({ ...baseVaultConfig, authority: coldAuthority }, maxCalls,
        entry === 'host' ? { clock: { wall: wall.read, monotonic: hostClock.read } } : {});
      try {
        return { anchorStatus: anchor?.status, reserved: cold.reserved, status: cold.status,
          receipts: Object.fromEntries(ids.map(id => [id, cold.requestReceipt(id)])) };
      } finally { cold.close(); }
    } finally { coldAuthority.close(); }
  };
  const faultAt = (method: WriteMethod, id: string, point: AnchoredFault, effect: () => void) => {
    let hits = 0;
    hooks.fault = actual => {
      if (actual !== point || trace.active?.method !== method || trace.active.requestId !== id) return;
      hits++; assert.equal(hits, 1, 'NATIVE_FAULT_MUST_HIT_EXACTLY_ONCE'); effect();
    };
    return { get hits() { return hits; } };
  };
  return { root, entry, maxCalls, timeoutMs, client, instance, host, service, config, keys, authorityConfig, nativeBinding: nativeBinding as LiveBinding | null,
    vault: originalVault, store, scope, memory, text, image, imageConfig, authorizations, hooks, trace,
    wall, hostClock, budgetClock, selected, unselected, seed, select, live, idle, choose,
    request, close, coldRead, faultAt };
}
export type NativeFixture = Awaited<ReturnType<typeof nativeFixture>>;
