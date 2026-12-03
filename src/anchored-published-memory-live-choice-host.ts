import type { NativeExpressionBinding } from './live-choice-host.ts';
/** Opt-in bounded durable choices and explicit delivery receipts. Trusted launcher wiring, not backend authentication. */
import { isProxy } from 'node:util/types';
import { AnchoredVault } from './anchored-vault.ts';
import { MemoryStore } from './store.ts';
import { InteractionResources, RequestBudget } from './interaction.ts';
import type { RequestCallLimits } from './interaction.ts';
import type { LinuxMemoryAdmission } from './linux-memory-admission.ts';
import { createAnchoredPublishedMemoryComposition, createAnchoredPublishedMemoryDeliveryComposition } from './published-memory-live-choice-host.ts';
import type { PublishedMemoryLiveChoiceConfig, AnchoredPublishedMemoryComposition, AnchoredReceiptComposition,
  AnchoredPublishedMemoryDeliveryComposition } from './published-memory-live-choice-host.ts';
import type { RawTextFirstClauseTiming, RawTextPort } from './raw-text-http.ts';
import { readRawTextFirstClauseTiming, readRawTextRequestObservation } from './raw-text-http.ts';
import type { RawTextRequestObservation } from './native-seven-observation-types.ts';
import { bindSelectedTextRecall } from './anchored-selected-text-control.ts';
import type { AnchoredSelectedTextControl } from './anchored-selected-text-control.ts';
import { createLiveChoiceReceiptContext, LiveChoiceReceiptContextError } from './live-choice-receipt-context.ts';
import type { ReceiptContextEntry, ReceiptContextResult, ReceiptContextView } from './live-choice-receipt-context.ts';
import type { AnchoredReceiptEpisode } from './live-choice-host.ts';
import { bindAnchoredImageWorker } from './static-image-perception.ts';
import type { AnchoredImageWorkerBinding, StaticImageWorker, StaticImagePerceptionConfig } from './static-image-perception.ts';
import { inspectVoiceAssetCollection } from './voice-asset-contract.ts';
import type { HostVoiceCollection } from './voice-asset-contract.ts';
export type { AnchoredLiveChoiceRequest, AnchoredLiveChoiceResult, AnchoredLiveChoiceSnapshot } from './live-choice-host.ts';
export type { AnchoredLiveDeliveryResult, AnchoredLiveDeliverySnapshot, AnchoredLiveReceiptResult } from './live-choice-host.ts';
export type { AnchoredImageOnceRequest } from './live-choice-host.ts';

declare const workerBrand: unique symbol;
/** Runtime identity, not a serialized declaration. No resources or lifecycle capability is exposed. */
export type AnchoredLiveChoiceWorker = Readonly<{ [workerBrand]: true }>;
export type AnchoredLiveChoiceWorkerConfig = Readonly<{
  vault: AnchoredVault; raw: RawTextPort; memory: LinuxMemoryAdmission;
  limits: RequestCallLimits; clock?: () => number;
  image?:Readonly<{worker:StaticImageWorker;authorize:StaticImagePerceptionConfig['authorize']}>;
}>;
export type AnchoredPublishedMemoryLiveChoiceConfig = Omit<PublishedMemoryLiveChoiceConfig,
  'vault' | 'raw' | 'resources' | 'memory' | 'route'> & Readonly<{
  worker: AnchoredLiveChoiceWorker;
  route: Omit<PublishedMemoryLiveChoiceConfig['route'], 'express'> & Readonly<{ express: false }>;
}>;
export type AnchoredPublishedMemoryLiveChoiceHost = AnchoredPublishedMemoryComposition;
export type AnchoredPublishedMemoryLiveDeliveryConfig = Omit<AnchoredPublishedMemoryLiveChoiceConfig, 'route'> & Readonly<{
  route: Omit<PublishedMemoryLiveChoiceConfig['route'], 'express'> & Readonly<{ express: true }>;
}>;
export type AnchoredPublishedMemoryLiveDeliveryHost = AnchoredPublishedMemoryDeliveryComposition;
export class AnchoredLiveChoiceHostError extends Error {
  readonly code = 'INVALID_CONFIG' as const;
  constructor() { super('INVALID_CONFIG'); this.name = 'AnchoredLiveChoiceHostError'; }
}

type Worker = Readonly<{
  vault: AnchoredVault; raw: RawTextPort; memory: LinuxMemoryAdmission; resources: InteractionResources;
  limits: AnchoredLiveChoiceWorkerConfig['limits'];
  claim(requestId: string, fingerprint: string): void;
  completeNoOutput(requestId: string): void;
  unknown(requestId: string): void;
  ready(requestId: string, deliveryId: string): void;
  taken(requestId: string, deliveryId: string): void;
  acknowledge(requestId: string, deliveryId: string): void;
  requestReceipt: AnchoredVault['requestReceipt'];
  image:AnchoredImageWorkerBinding|undefined;
}>;
const workers = new WeakMap<object, Worker>();
// Only this factory's borrowed view is associated with its originally captured raw port.
// No module-initialization call crosses the existing anchored/composition/host import cycle.
const originalObservationPorts = new WeakMap<object, RawTextPort>();
export function readAnchoredRawTextFirstClauseTiming(port: RawTextPort,
  originalPromise: Promise<string>): RawTextFirstClauseTiming | null {
  return readRawTextFirstClauseTiming(originalObservationPorts.get(port) ?? port, originalPromise);
}
export function readAnchoredRawTextRequestObservation(port: RawTextPort,
  originalPromise: Promise<string>): RawTextRequestObservation | null {
  const original = originalObservationPorts.get(port) ?? port;
  return readRawTextRequestObservation(original, originalPromise);
}
declare const receiptBrand: unique symbol;
export type AnchoredReceiptContextEntry = Omit<ReceiptContextEntry, 'clientAck'> & Readonly<{
  clientAck: ReceiptContextEntry['clientAck'] | 'REPORTED_BY_ORIGINAL_TRANSPORT';
}>;
type NativeResult = Exclude<ReceiptContextResult, ReceiptContextView> | (Omit<ReceiptContextView, 'entries'> &
  Readonly<{ entries: readonly AnchoredReceiptContextEntry[] }>);
export type AnchoredLiveChoiceReceiptContext = Readonly<{ read(): NativeResult; close(): void; [receiptBrand]: true }>;
const receiptOpeners = new WeakMap<object, () => AnchoredLiveChoiceReceiptContext>();
type SourceWindow = ReturnType<MemoryStore['receiptSourceWindow']>;
const readers = new WeakMap<object, { episode: AnchoredReceiptEpisode; hasTimeDependencies: boolean;
  wall: (() => number) | null; window(): SourceWindow; current(): boolean; head(): string; payload(): string }>();
/** The engine can use only its own issued handle. Pin a full rescan and its expiry window
 * between matching authority observations. Neither pin nor raw delivery ID leaves the host. */
export function captureAnchoredReceiptUse(handle: AnchoredLiveChoiceReceiptContext, episode: AnchoredReceiptEpisode | null) {
  const source = readers.get(handle);
  if (!source || source.episode !== episode) throw new LiveChoiceReceiptContextError('PROVENANCE_UNAVAILABLE');
  const payload = source.payload();
  if (source.hasTimeDependencies && source.wall === null) throw new LiveChoiceReceiptContextError('CURRENTNESS');
  let head: string | null = null, window: SourceWindow | null = null, ack = false;
  return Object.freeze({ payload, refresh() {
    head = null;
    const before = source.head(), beforeAck = source.episode.lastClientAck();
    if (source.payload() !== payload) return false;
    if (source.hasTimeDependencies) window = source.window();
    head = source.head(); ack = source.episode.lastClientAck();
    return before === head && beforeAck === ack && source.current();
  }, pinned() {
    return head !== null && source.current() && source.head() === head && source.episode.lastClientAck() === ack && source.current();
  }, timeCurrent() {
    if (!source.hasTimeDependencies) return true;
    const now = source.wall!();
    return window !== null && Number.isSafeInteger(now) && now >= window.asOf && (window.expiresAt === null || now < window.expiresAt);
  } });
}
/** Open before the original host's first cycle. Only the two worker-backed factories register here. */
export function createAnchoredLiveChoiceReceiptContext(host: AnchoredPublishedMemoryLiveChoiceHost | AnchoredPublishedMemoryLiveDeliveryHost):
    AnchoredLiveChoiceReceiptContext {
  const open = receiptOpeners.get(host);
  if (!open) throw new LiveChoiceReceiptContextError('PROVENANCE_UNAVAILABLE');
  return open();
}

function receiptComposition(vault: AnchoredVault): AnchoredReceiptComposition {
  const readHead = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'head')!.get!;
  const wall = Reflect.apply(Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'receiptWallTime')!.get!, vault, []) as AnchoredVault['receiptWallTime'];
  const store = Reflect.apply(Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!.get!, vault, []) as MemoryStore;
  const readWindow = MemoryStore.prototype.receiptSourceWindow;
  return {
    open(host) { return createAnchoredLiveChoiceReceiptContext(host as AnchoredPublishedMemoryLiveDeliveryHost); },
    bind(host, binding, episode) {
      const origin = Object.freeze({ host, vault, ...binding });
      receiptOpeners.set(host, () => {
        const projection = createLiveChoiceReceiptContext({ ...origin, capacity: 1, validateCurrent: episode.current,
          readAssociation(requestId) {
            if (!episode.current()) return null;
            const deliveryId = requestId === null ? null : episode.deliveryFor(requestId);
            return deliveryId === undefined ? null : { ...origin, requestId, deliveryId };
          },
        }, episode.snapshot);
        // The final Store clock can pause AND resume, leaving the same public snapshot. Check the
        // callback-free native pin after that clock, both at construction and at every use.
        if (!episode.current()) { projection.close(); throw new LiveChoiceReceiptContextError('FENCED'); }
        let open = true;
        const context: Pick<AnchoredLiveChoiceReceiptContext, 'read' | 'close'> = Object.freeze({
          read(): NativeResult {
            if (this !== context) return Object.freeze({ kind: 'UNAVAILABLE', code: 'PROVENANCE_UNAVAILABLE' });
            const result = projection.read();
            if (!episode.current()) { open = false; projection.close(); return Object.freeze({ kind: 'UNAVAILABLE', code: 'FENCED' }); }
            if (result.kind !== 'AVAILABLE') { open = false; return result; }
            const entry = result.entries[0];
            if (!entry) return result;
            const offer = episode.lastOffer();
            const clientAck = offer?.kind === 'CLIENT_REPORTED_RECEIVED' ? 'REPORTED_IN_OFFER'
              : episode.lastClientAck() ? 'REPORTED_BY_ORIGINAL_TRANSPORT' : entry.clientAck;
            // A classified return is independent of a subsequent timeout/commit failure. It cannot establish a choice or a read.
            const updated: AnchoredReceiptContextEntry = Object.freeze({ ...entry, clientAck,
              ...(offer ? { offer: 'RETURNED' as const, offerResult: offer.kind, notSentCode: offer.kind === 'NOT_SENT' ? offer.code : null } : {}) });
            return Object.freeze({ ...result, entries: Object.freeze([updated]) });
          },
          close() { open = false; projection.close(); },
        });
        readers.set(context, { episode, hasTimeDependencies: binding.contextGrant.refs.length !== 0 || binding.run.artifactId !== null,
          wall, window: () => Reflect.apply(readWindow, store, [binding.run, binding.contextGrant.refs]),
          current: () => open && episode.current(),
          head: () => (Reflect.apply(readHead, vault, []) as AnchoredVault['head']).digest,
          payload() {
            const view = context.read();
            if (view.kind !== 'AVAILABLE') throw new LiveChoiceReceiptContextError(view.code);
            return JSON.stringify({ version: 1, purpose: 'previous-live-choice-receipt', entry: view.entries[0] ?? null });
          },
        });
        return context as AnchoredLiveChoiceReceiptContext;
      });
    },
  };
}
function invalid(): never { throw new AnchoredLiveChoiceHostError(); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  if (required.some(key => !Object.hasOwn(descriptors, key))) invalid();
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    if (typeof key !== 'string' || ![...required, ...optional].includes(key)) invalid();
    const descriptor = descriptors[key]!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
    copy[key] = descriptor.value;
  }
  return copy;
}
function ownFunction(value: unknown, key: string): (...args: never[]) => unknown {
  if (value === null || typeof value !== 'object' || isProxy(value)) invalid();
  const descriptor = Object.getOwnPropertyDescriptor(value, key);
  if (!descriptor || !Object.hasOwn(descriptor, 'value') || typeof descriptor.value !== 'function' || isProxy(descriptor.value)) invalid();
  return descriptor.value as (...args: never[]) => unknown;
}

export function createAnchoredLiveChoiceWorker(config: AnchoredLiveChoiceWorkerConfig): AnchoredLiveChoiceWorker {
  try {
    const c = record(config, ['vault', 'raw', 'memory', 'limits'], ['clock','image']);
    const image=c.image===undefined?undefined:bindAnchoredImageWorker(c.image as NonNullable<AnchoredLiveChoiceWorkerConfig['image']>);
    if (c.vault === null || typeof c.vault !== 'object' || isProxy(c.vault)
      || Object.getPrototypeOf(c.vault) !== AnchoredVault.prototype) invalid();
    if (c.clock !== undefined && (typeof c.clock !== 'function' || isProxy(c.clock))) invalid();
    const l = record(c.limits, ['total', 'hourly', 'daily']);
    const limits = Object.freeze({ total: l.total, hourly: l.hourly, daily: l.daily }) as RequestCallLimits;
    const vault = c.vault as AnchoredVault, raw = c.raw as RawTextPort, memory = c.memory as LinuxMemoryAdmission;
    // Fix original functions before the caller clock or any Store/service callback can replace them.
    const generate = ownFunction(raw, 'generate'), check = ownFunction(memory, 'check'), snapshot = ownFunction(memory, 'snapshot');
    ownFunction(memory, 'close');
    const reserve = AnchoredVault.prototype.reserve, claim = AnchoredVault.prototype.claim;
    const complete = AnchoredVault.prototype.completeNoOutput, terminal = AnchoredVault.prototype.terminal;
    const requestReceipt = AnchoredVault.prototype.requestReceipt;
    const reserved = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'reserved')!.get!;
    const initialTotal = Reflect.apply(reserved, vault, []) as number;
    const callLimit = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'callLimit')!.get!;
    const nativeLimit = Reflect.apply(callLimit, vault, []) as number | null;
    // All-null local limits cannot authorize a durable policy conversion.
    if (limits.total === null && nativeLimit !== null) invalid();
    const resources = new InteractionResources(new RequestBudget(limits, c.clock as (() => number) | undefined, {
      initialTotal, reserve: requestId => Reflect.apply(reserve, vault, [requestId]),
    }));
    // A constructor clock that closed/poisoned or spent from the vault cannot mint a stale budget.
    if (Reflect.apply(reserved, vault, []) !== initialTotal || Reflect.apply(callLimit, vault, []) !== nativeLimit) invalid();
    const rawView: RawTextPort = Object.freeze({
      generate: (input: Parameters<RawTextPort['generate']>[0]): Promise<string> =>
        Reflect.apply(generate, raw, [input]) as Promise<string>, // Original witness; no async/assimilation wrapper.
    });
    originalObservationPorts.set(rawView, raw);
    const memoryView: LinuxMemoryAdmission = Object.freeze({
      check: (current: () => unknown): unknown => Reflect.apply(check, memory, [current]),
      snapshot: () => Reflect.apply(snapshot, memory, []) as ReturnType<LinuxMemoryAdmission['snapshot']>,
      close: () => {}, // Borrowed view deliberately carries no close capability.
    });
    const handle = Object.freeze(Object.create(null)) as AnchoredLiveChoiceWorker;
    workers.set(handle, Object.freeze({ vault, raw: rawView, memory: memoryView, resources, limits,image,
      claim: (id: string, fingerprint: string) => Reflect.apply(claim, vault, [id, fingerprint]),
      completeNoOutput: (id: string) => Reflect.apply(complete, vault, [id]),
      unknown: (id: string) => Reflect.apply(terminal, vault, [id, 'unknown']),
      ready: (id: string, deliveryId: string) => Reflect.apply(terminal, vault, [id, 'ready', deliveryId]),
      taken: (id: string, deliveryId: string) => Reflect.apply(terminal, vault, [id, 'taken', deliveryId]),
      acknowledge: (id: string, deliveryId: string) => Reflect.apply(terminal, vault, [id, 'acknowledged', deliveryId]),
      requestReceipt: (id: string) => Reflect.apply(requestReceipt, vault, [id]) as ReturnType<AnchoredVault['requestReceipt']>,
    }));
    return handle;
  } catch { invalid(); }
}

export function createAnchoredPublishedMemoryLiveChoiceHost(config: AnchoredPublishedMemoryLiveChoiceConfig): AnchoredPublishedMemoryLiveChoiceHost {
  return createAnchoredHost(config, false) as AnchoredPublishedMemoryLiveChoiceHost;
}

export function createAnchoredPublishedMemoryLiveDeliveryHost(config: AnchoredPublishedMemoryLiveDeliveryConfig,
  control?: AnchoredSelectedTextControl, expression?: NativeExpressionBinding): AnchoredPublishedMemoryLiveDeliveryHost {
  return createAnchoredHost(config, true, control, expression) as AnchoredPublishedMemoryLiveDeliveryHost;
}

function createAnchoredHost(config: AnchoredPublishedMemoryLiveChoiceConfig | AnchoredPublishedMemoryLiveDeliveryConfig,
  publicDelivery: boolean, control?: AnchoredSelectedTextControl, expression?: NativeExpressionBinding) {
  try {
    const c = record(config, ['worker', 'run', 'identity', 'service', 'route', 'contextGrant', 'timeoutMs'], ['clock', 'hostVoiceCollection', 'bodyChoice', 'cognitiveCycle']);
    let hostVoiceCollection: HostVoiceCollection | null = null;
    const i = record(c.identity, ['tenantId', 'subjectId', 'personaId', 'relationshipId']);
    for (const value of Object.values(i)) {
      if (typeof value !== 'string' || value.trim() === '' || value.length > 128 || value.includes('\0')
        || Buffer.byteLength(value, 'utf8') > 512 || Buffer.from(value, 'utf8').toString('utf8') !== value) invalid();
    }
    const identity = Object.freeze({ tenantId: i.tenantId as string, subjectId: i.subjectId as string,
      personaId: i.personaId as string, relationshipId: i.relationshipId as string });
    if (Object.hasOwn(c, 'hostVoiceCollection')) {
      const inspected = inspectVoiceAssetCollection(c.hostVoiceCollection);
      if (inspected.status !== 'DECLARATION_VALID_ONLY' || inspected.collection === null) invalid();
      hostVoiceCollection = inspected.collection;
      if ((['tenantId', 'subjectId', 'personaId'] as const).some(key => hostVoiceCollection!.identity[key] !== identity[key])) invalid();
    }
    if (c.worker === null || typeof c.worker !== 'object' || isProxy(c.worker)) invalid();
    const worker = workers.get(c.worker);
    if (!worker) invalid();
    const composition = {
      vault: worker.vault, raw: worker.raw, resources: worker.resources, memory: worker.memory,
      run: c.run as PublishedMemoryLiveChoiceConfig['run'], identity,
      service: c.service as PublishedMemoryLiveChoiceConfig['service'], route: c.route as PublishedMemoryLiveChoiceConfig['route'],
      contextGrant: c.contextGrant as PublishedMemoryLiveChoiceConfig['contextGrant'], timeoutMs: c.timeoutMs as number,
      ...(c.clock === undefined ? {} : { clock: c.clock as () => number }),
      ...(hostVoiceCollection === null ? {} : { hostVoiceCollection }),
      ...(Object.hasOwn(c, 'bodyChoice') ? { bodyChoice: c.bodyChoice as NonNullable<PublishedMemoryLiveChoiceConfig['bodyChoice']> } : {}),
      ...(Object.hasOwn(c, 'cognitiveCycle') ? { cognitiveCycle: c.cognitiveCycle as NonNullable<PublishedMemoryLiveChoiceConfig['cognitiveCycle']> } : {}),
    };
    const lifecycle = Object.freeze({ limits: worker.limits, claim: worker.claim, completeNoOutput: worker.completeNoOutput, unknown: worker.unknown });
    const receipts = receiptComposition(worker.vault);
    return publicDelivery ? createAnchoredPublishedMemoryDeliveryComposition(composition, lifecycle, Object.freeze({
      ready: worker.ready, taken: worker.taken, acknowledge: worker.acknowledge, requestReceipt: worker.requestReceipt,
    }), receipts, control === undefined ? undefined : bindSelectedTextRecall(control, worker.vault, composition.run, composition.identity),worker.image,expression)
      : createAnchoredPublishedMemoryComposition(composition, lifecycle, receipts);
  } catch { invalid(); }
}
