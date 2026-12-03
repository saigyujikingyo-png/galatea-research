import { isProxy } from 'node:util/types';
import { AnchoredVault } from './anchored-vault.ts';
import { MemoryStore } from './store.ts';
import type { RunTicket, ScopeIdentity, SourceRef } from './contracts.ts';
import { passiveTimeReader, processClock, systemWall } from './passive-time.ts';
import { createAffectNetwork, inspectAffectWeights } from './affect-network.ts';
import { createAffectBodySource } from './affect-body-source.ts';
import type { AffectBodyConfig, AffectBodyObservation } from './affect-body-source.ts';
import {
  AFFECT_CHANNEL_SLOTS, AFFECT_FEATURE_LIMITS, AFFECT_FEATURE_SCHEMA, affectInvalid, affectLabel,
  affectNormalizedAge, affectRecord, affectTime, copyAffectFeatureEvent, copyAffectRefs,
} from './affect-feature-contract.ts';
import type { AffectChannel, AffectFeatureEvent, AffectOrigin } from './affect-feature-contract.ts';

type Weights = Parameters<typeof createAffectNetwork>[0];
type Network = ReturnType<typeof createAffectNetwork>;
type Scene = ReturnType<MemoryStore['sceneSourceSnapshot']>;
type Window = ReturnType<MemoryStore['receiptSourceWindow']>;
export type AffectFeatureShadowConfig = Readonly<{
  vault: AnchoredVault; run: RunTicket; identity: ScopeIdentity; refs: readonly SourceRef[];
  weights: Weights; expectedSha256: string; clockDomain: string; clock?: () => number; maxFeatureAgeMs?: number;
  body?: AffectBodyConfig;
}>;
export type AffectFeatureProvenance = Readonly<{
  channel: AffectChannel; origin: AffectOrigin; private: boolean; gain: 1 | 0.1;
  scope: Readonly<RunTicket>; refs: readonly Readonly<SourceRef>[]; rootEventRefs: readonly Readonly<SourceRef>[];
  observedAtWallMs: number; expiresAtWallMs: number;
}>;
export type AffectShadowReason = 'no-features' | 'paused' | 'closed' | 'fenced' | 'reentry'
  | 'source-unavailable' | 'feature-expired' | 'clock-fault' | 'network-fault' | 'consumed-capacity'
  | 'body-unbound' | 'body-unavailable' | 'body-expired' | 'interaction-unbound' | 'generation-exhausted';
/** Private engineering observation only. Predictions are not source facts or learned emotion labels. */
export type AffectShadowSnapshot = Readonly<{
  visibility: 'PRIVATE_SHADOW_ONLY'; schema: typeof AFFECT_FEATURE_SCHEMA;
  status: 'available' | 'unavailable'; reason: AffectShadowReason | null;
  evidence: 'source-bound' | 'none'; stateSemantics: 'LEARNED_PREDICTOR_NOT_EMOTION_SEMANTICS';
  attribution: 'NOT_ESTIMATED'; modelDigest: string; parameterCount: number; stateGeneration: number;
  asOfMonotonicMs: number; clockDomain: string; observedWallMs: number | null;
  values: readonly number[]; mask: readonly boolean[]; agesMs: readonly number[]; normalizedAges: readonly number[];
  missingReasons: readonly (string | null)[];
  predictions: readonly number[] | null; provenance: readonly (AffectFeatureProvenance | null)[];
  contributions: readonly Readonly<{ source: AffectFeatureProvenance; values: readonly number[]; mask: readonly boolean[] }>[];
  consumedRootsAndChannels: number;
  /** Separate native provenance: never a memory SourceRef or a source authorization grant. */
  body: AffectBodyObservation | null; consumedBodySequence: number | null; bodyContributionsExpireAtMonotonicMs: number | null;
}>;
export type AffectFeatureIngestResult = Readonly<{
  status: 'accepted' | 'duplicate' | 'unavailable'; snapshot: AffectShadowSnapshot;
}>;
export type AffectFeatureShadow = Readonly<{
  ingest(event: AffectFeatureEvent): AffectFeatureIngestResult;
  ingestBody(): AffectFeatureIngestResult;
  tick(): AffectShadowSnapshot;
  readPrivate(): AffectShadowSnapshot;
  pause(): AffectShadowSnapshot;
  resume(): AffectShadowSnapshot;
  reset(): AffectShadowSnapshot;
  replaceWeights(input: Readonly<{ weights: Weights; expectedSha256: string }>): AffectShadowSnapshot;
  close(): void;
}>;
export type AffectFeatureReadIdentity = Readonly<Pick<AffectShadowSnapshot,
  'modelDigest' | 'stateGeneration' | 'asOfMonotonicMs'>>;
export type AffectFeatureCurrent = Readonly<{ current(): boolean; timeCurrent(): boolean }>;
const hosts = new WeakMap<object, Readonly<{
  read(): AffectShadowSnapshot;
  capture(expected: AffectFeatureReadIdentity): AffectFeatureCurrent | null;
}>>();
/** Private composition registry: clones, fake snapshots and caller read callbacks confer no identity. */
export function readAffectFeatureShadow(host: unknown): AffectShadowSnapshot | null {
  if (host === null || typeof host !== 'object' || isProxy(host)) return null;
  return hosts.get(host)?.read() ?? null;
}
/** Capture the just-completed native read without another network step or a caller validator.
 * Ordinary current may sample the original clock/Body/Store; timeCurrent uses only their original
 * native RAM/passive tail. Neither changes this capture to the host's later policy values.
 */
export function captureAffectFeatureShadowCurrent(host: unknown, expected: AffectFeatureReadIdentity): AffectFeatureCurrent | null {
  if (host === null || typeof host !== 'object' || isProxy(host)) return null;
  const native = hosts.get(host);
  if (!native) return null;
  try {
    const value = affectRecord(expected, ['modelDigest', 'stateGeneration', 'asOfMonotonicMs']);
    if (!Number.isSafeInteger(value.stateGeneration) || Number(value.stateGeneration) < 0 || !finiteClock(value.asOfMonotonicMs)) return null;
    return native.capture(Object.freeze({ modelDigest: digest(value.modelDigest),
      stateGeneration: Number(value.stateGeneration), asOfMonotonicMs: value.asOfMonotonicMs }));
  } catch { return null; }
}
const IDENTITY = ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const;
const RUN = ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId'] as const;
const nativeStore = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!.get!;
const nativeWall = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'receiptWallTime')!.get!;
const nativeValidate = MemoryStore.prototype.validateRun, nativeScope = MemoryStore.prototype.scope;
const nativeScene = MemoryStore.prototype.sceneSourceSnapshot, nativeWindow = MemoryStore.prototype.receiptSourceWindow;
const sameRef = (a: SourceRef, b: SourceRef) => a.id === b.id && a.revision === b.revision;
const finiteClock = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
  && value >= 0 && value <= Number.MAX_SAFE_INTEGER;
function digest(value: unknown): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/u.test(value)) affectInvalid();
  return value;
}

/** One process-local owner. No timer, persistence, model call, public projection or live-choice hook. */
export function createAffectFeatureShadow(config: AffectFeatureShadowConfig): AffectFeatureShadow {
  // Every caller-owned declaration is copied before any native getter, clock or Store callback.
  const c = affectRecord(config, ['vault', 'run', 'identity', 'refs', 'weights', 'expectedSha256', 'clockDomain'],
    ['clock', 'maxFeatureAgeMs', 'body']);
  const r = affectRecord(c.run, RUN), i = affectRecord(c.identity, IDENTITY);
  const run = Object.freeze({ id: affectLabel(r.id), generation: affectTime(r.generation),
    consentRevision: affectTime(r.consentRevision), runtimeEpoch: affectTime(r.runtimeEpoch), artifactId: r.artifactId });
  // The fixed memory binding must not silently admit a training-artifact run.
  if (run.artifactId !== null) affectInvalid('AFFECT_HOST_INVALID');
  const ticket: Readonly<RunTicket> = { ...run, artifactId: null };
  Object.freeze(ticket);
  const identity = Object.freeze(Object.fromEntries(IDENTITY.map(key => [key, affectLabel(i[key])])) as ScopeIdentity);
  const refs = copyAffectRefs(c.refs), expected = digest(c.expectedSha256), clockDomain = affectLabel(c.clockDomain);
  const maxAge = c.maxFeatureAgeMs === undefined ? AFFECT_FEATURE_LIMITS.defaultMaxAgeMs : affectTime(c.maxFeatureAgeMs);
  if (maxAge < 1 || maxAge > AFFECT_FEATURE_LIMITS.maxAgeMs) affectInvalid('AFFECT_HOST_INVALID');
  const clock = c.clock === undefined ? processClock : c.clock;
  if (typeof clock !== 'function' || isProxy(clock) || clock === systemWall) affectInvalid('AFFECT_HOST_INVALID');
  const peek = passiveTimeReader(clock as () => number);
  if (!peek || c.vault === null || typeof c.vault !== 'object' || isProxy(c.vault)
    || Object.getPrototypeOf(c.vault) !== AnchoredVault.prototype) affectInvalid('AFFECT_HOST_INVALID');
  // Construction only copies the trusted native configuration; no clock or owner read occurs here.
  const bodySource = c.body === undefined ? null : createAffectBodySource(c.body, clock as () => number, clockDomain);
  let info = inspectAffectWeights(c.weights as Weights);
  if (info.sha256 !== expected || info.featureSchema !== AFFECT_FEATURE_SCHEMA) affectInvalid('AFFECT_HOST_INVALID');
  let network: Network = createAffectNetwork(c.weights as Weights);
  const store = Reflect.apply(nativeStore, c.vault, []) as MemoryStore;
  const wall = Reflect.apply(nativeWall, c.vault, []) as (() => number) | null;
  if (!wall || isProxy(store) || Object.getPrototypeOf(store) !== MemoryStore.prototype) {
    network.close(); affectInvalid('AFFECT_HOST_INVALID');
  }
  let busy = false, closed = false, paused = false, fence: AffectShadowReason | null = null;
  let highWater: number | null = null, lastAdvance: number | null = null, wallHighWater = -1;
  let currentWindow: Window | null = null, currentScene: Scene | null = null, metadataIdentity: string | null = null;
  let values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  let provenance = Array<AffectFeatureProvenance | null>(16).fill(null);
  let contributions: Array<AffectShadowSnapshot['contributions'][number]> = [];
  let predictions: readonly number[] | null = null;
  let stateGeneration = 0;
  let body: AffectBodyObservation | null = null, consumedBodySequence: number | null = null;
  let bodyExpiry: number | null = null;
  let checkedBody: AffectBodyObservation | null = null;
  // This sole bounded set is lifetime consumption, not a second durable request ledger.
  // Root identity deliberately excludes revision: a correction does not create another event.
  const consumed = new Set<string>();
  const clear = (): void => {
    if (stateGeneration === Number.MAX_SAFE_INTEGER) fence ??= 'generation-exhausted';
    else stateGeneration++;
    values = Array<number>(16).fill(0); mask = Array<boolean>(16).fill(false);
    provenance = Array<AffectFeatureProvenance | null>(16).fill(null); contributions = []; predictions = null;
    body = null; checkedBody = null; bodyExpiry = null; // Consumption and native high waters survive reset and replacement.
    try { network.reset(); } catch { fence ??= 'network-fault'; }
  };
  const invalidate = (reason: AffectShadowReason): void => {
    fence ??= reason; clear(); currentScene = null; currentWindow = null;
  };
  const unavailable = (): AffectShadowReason | null => closed ? 'closed' : fence ?? (paused ? 'paused' : null);
  const agesAt = (atMono: number, atWall: number | null): number[] => provenance.map((p, slot) =>
    slot < 2 && body !== null ? atMono - body.observedAtMs : p === null || atWall === null ? 0 : atWall - p.observedAtWallMs);
  const view = (): AffectShadowSnapshot => {
    const reason = unavailable() ?? (mask.some(Boolean) ? null : 'no-features');
    const atWall = wallHighWater < 0 ? null : wallHighWater;
    const ages = agesAt(highWater ?? 0, atWall);
    return Object.freeze({ visibility: 'PRIVATE_SHADOW_ONLY', schema: AFFECT_FEATURE_SCHEMA,
      status: reason === null ? 'available' : 'unavailable', reason,
      // source-bound is the independently required fixed memory authorization, including for Body-only input.
      evidence: mask.some(Boolean) ? 'source-bound' : 'none', stateSemantics: 'LEARNED_PREDICTOR_NOT_EMOTION_SEMANTICS',
      attribution: 'NOT_ESTIMATED', modelDigest: info.sha256, parameterCount: info.parameterCount, stateGeneration,
      asOfMonotonicMs: lastAdvance ?? 0, clockDomain, observedWallMs: atWall,
      values: Object.freeze([...values]), mask: Object.freeze([...mask]), agesMs: Object.freeze(ages),
      missingReasons: Object.freeze(mask.map((known, slot) => known ? null : slot < 2
        ? bodySource === null ? 'native-body-unbound' : 'native-body-not-retained'
        : slot < 4 ? 'interaction-unbound' : 'feature-unavailable')),
      normalizedAges: Object.freeze(ages.map(affectNormalizedAge)), predictions,
      provenance: Object.freeze([...provenance]), contributions: Object.freeze([...contributions]), consumedRootsAndChannels: consumed.size,
      body, consumedBodySequence, bodyContributionsExpireAtMonotonicMs: bodyExpiry });
  };
  const enter = (): boolean => {
    if (busy) { invalidate('reentry'); return false; }
    if (closed || fence !== null) return false;
    busy = true; return true;
  };
  const passive = (): boolean => {
    if (closed || fence !== null) return false;
    // After Store callbacks and after the GRU, only the original native RAM/passive clocks may run.
    const bodyRead = bodySource?.peek();
    if (bodyRead?.status === 'unavailable') {
      invalidate(bodyRead.reason === 'expired' ? 'body-expired' : 'body-unavailable'); return false;
    }
    const at = peek(), wallAt = wall();
    if (!finiteClock(at) || (highWater !== null && at < highWater) || (lastAdvance !== null && at < lastAdvance)
      || (bodyRead?.status === 'available' && at < bodyRead.now)
      || !Number.isSafeInteger(wallAt) || wallAt < wallHighWater) { invalidate('clock-fault'); return false; }
    if (currentWindow === null || currentScene === null || wallAt < currentWindow.asOf || wallAt < currentScene.asOf
      || (currentWindow.expiresAt !== null && wallAt >= currentWindow.expiresAt)) {
      invalidate('source-unavailable'); return false;
    }
    highWater = at; wallHighWater = wallAt;
    if (bodyRead?.status === 'available') {
      const latest = bodyRead.observation;
      if (at >= latest.expiresAtMs || (bodyExpiry !== null && at >= bodyExpiry)) { invalidate('body-expired'); return false; }
      if (body !== null && (at < body.capturedAtMonotonicMs || latest.sequence < body.sequence
        || latest.asOfMonotonicMs < body.asOfMonotonicMs)) { invalidate('body-unavailable'); return false; }
    }
    // Hidden state still depends on superseded input slots. A newer event cannot renew their life.
    if (contributions.some(item => wallAt >= item.source.expiresAtWallMs)) { invalidate('feature-expired'); return false; }
    return true;
  };
  const current = (): boolean => {
    if (closed || fence !== null) return false;
    checkedBody = null;
    try {
      // Body's callbackful ordinary clock/read must precede every Store/authority callback.
      const bodyRead = bodySource?.current();
      if (bodyRead?.status === 'unavailable') {
        invalidate(bodyRead.reason === 'expired' ? 'body-expired' : 'body-unavailable'); return false;
      }
      const sampled: unknown = bodyRead?.status === 'available' ? bodyRead.now : Reflect.apply(clock, undefined, []);
      if (!finiteClock(sampled) || (highWater !== null && sampled < highWater)) { invalidate('clock-fault'); return false; }
      highWater = sampled;
      if (closed || fence !== null) return false;
      nativeValidate.call(store, ticket);
      const scope = nativeScope.call(store, ticket.id);
      if (IDENTITY.some(key => scope[key] !== identity[key])) { invalidate('source-unavailable'); return false; }
      const scene = nativeScene.call(store, ticket, refs.map(ref => ({ ...ref })));
      if (scene.authority.id !== ticket.id || scene.authority.generation !== ticket.generation
        || scene.authority.consentRevision !== ticket.consentRevision || scene.authority.runtimeEpoch !== ticket.runtimeEpoch
        || scene.selected.length !== refs.length || scene.selected.some((item, n) => !sameRef(item.ref, refs[n]!))
        || (metadataIdentity !== null && scene.metadataIdentity !== metadataIdentity)) {
        invalidate('source-unavailable'); return false;
      }
      const window = nativeWindow.call(store, ticket, refs.map(ref => ({ ...ref })));
      currentScene = scene; currentWindow = window;
      if (!passive()) return false;
      metadataIdentity ??= scene.metadataIdentity;
      checkedBody = bodyRead?.status === 'available' ? bodyRead.observation : null;
      return true;
    } catch { invalidate('source-unavailable'); return false; }
  };
  const advance = (event: boolean): boolean => {
    if (!passive()) return false;
    const at = highWater!, elapsedMs = lastAdvance === null ? 0 : at - lastAdvance;
    const agesMs = agesAt(at, wallHighWater);
    try {
      const result = network.step({ values: Object.freeze([...values]), mask: Object.freeze([...mask]),
        agesMs: Object.freeze(agesMs), elapsedMs, event });
      // The network's brand/validation belongs to its native loader. Retain no caller arrays.
      if (result.status !== 'available' || result.modelDigest !== info.sha256 || result.parameterCount !== info.parameterCount || result.predictions.length !== 16
        || result.predictions.some((v, n) => !Number.isFinite(v) || v < (n === 5 || n === 11 ? -1 : 0) || v > 1)) {
        invalidate('network-fault'); return false;
      }
      lastAdvance = at; predictions = Object.freeze([...result.predictions]);
      return passive(); // Pure clocks only, after potentially expensive matrix arithmetic.
    } catch { invalidate('network-fault'); return false; }
  };
  // Construction also binds the complete original source closure, with no later grant replacement.
  busy = true;
  try {
    if (!current()) affectInvalid('AFFECT_HOST_INVALID');
    lastAdvance = highWater;
  } catch (error) { network.close(); throw error; }
  finally { busy = false; }

  const read = (): AffectShadowSnapshot => {
    if (!enter()) return view();
    try { if (current() && !paused) advance(false); return view(); }
    finally { busy = false; }
  };
  const capture = (expected: AffectFeatureReadIdentity): AffectFeatureCurrent | null => {
    if (busy || unavailable() !== null || !mask.some(Boolean) || predictions === null
      || info.sha256 !== expected.modelDigest || stateGeneration !== expected.stateGeneration
      || lastAdvance !== expected.asOfMonotonicMs) return null;
    // consumed is append-only; equality of its count binds the same complete root/channel set.
    const roots = consumed.size, bodySequence = consumedBodySequence;
    const featureExpiry = Math.min(currentWindow?.expiresAt ?? Infinity,
      ...contributions.map(item => item.source.expiresAtWallMs));
    const originalBodyExpiry = bodyExpiry;
    const same = (): boolean => unavailable() === null && info.sha256 === expected.modelDigest
      && stateGeneration === expected.stateGeneration && consumed.size === roots && consumedBodySequence === bodySequence;
    const time = (): boolean => same() && passive() && same() && highWater! >= expected.asOfMonotonicMs
      && wallHighWater < featureExpiry && (originalBodyExpiry === null || highWater! < originalBodyExpiry);
    if (!time()) return null;
    return Object.freeze({
      current(): boolean {
        if (!same() || !enter()) return false;
        try { return current() && time(); } finally { busy = false; }
      },
      timeCurrent: () => !busy && time(),
    });
  };
  const host: AffectFeatureShadow = Object.freeze({
    ingest(input: AffectFeatureEvent): AffectFeatureIngestResult {
      if (busy) { invalidate('reentry'); return Object.freeze({ status: 'unavailable', snapshot: view() }); }
      if (unavailable() !== null) return Object.freeze({ status: 'unavailable', snapshot: view() });
      const event = copyAffectFeatureEvent(input);
      // No native interaction producer is bound. Keep the offline schema, but never feed caller outcome labels to the network.
      if (event.channel === 'interaction') return Object.freeze({ status: 'unavailable', snapshot: Object.freeze({ ...view(),
        status: 'unavailable', reason: 'interaction-unbound', predictions: null }) });
      if (!enter()) return Object.freeze({ status: 'unavailable', snapshot: view() });
      try {
        if (!current()) return Object.freeze({ status: 'unavailable', snapshot: view() });
        if (event.refs.some(ref => !refs.some(granted => sameRef(granted, ref)))) affectInvalid();
        const roots = new Map<string, Readonly<SourceRef>>();
        for (const ref of event.refs) {
          const selected = currentScene!.selected.find(item => sameRef(item.ref, ref))!;
          for (const root of selected.rootEventRefs) roots.set(root.id, Object.freeze({ ...root }));
        }
        if (roots.size === 0 || (event.origin === 'external' && [...roots.values()].some(root => {
          const native = currentScene!.roots.find(item => sameRef(item.ref, root));
          return !native || native.mode !== 'self_report' || native.speakerRole !== 'subject';
        }))) affectInvalid();
        const rootTime = Math.max(...[...roots.values()].map(root => {
          const native = currentScene!.roots.find(item => sameRef(item.ref, root))!;
          return Math.max(native.recordedAt, native.occurredAt ?? 0);
        }));
        if (event.observedAtWallMs < rootTime || event.observedAtWallMs > wallHighWater || event.observedAtWallMs + maxAge > Number.MAX_SAFE_INTEGER
          || wallHighWater >= event.observedAtWallMs + maxAge) affectInvalid();
        const keys = [...roots.keys()].map(id => JSON.stringify([ticket.id, ticket.generation, ticket.consentRevision, id, event.channel]));
        if (keys.some(key => consumed.has(key))) {
          advance(false); return Object.freeze({ status: unavailable() === null ? 'duplicate' : 'unavailable', snapshot: view() });
        }
        if (consumed.size + keys.length > AFFECT_FEATURE_LIMITS.consumed) {
          invalidate('consumed-capacity'); return Object.freeze({ status: 'unavailable', snapshot: view() });
        }
        const gain = event.origin === 'self-generated' ? 0.1 : 1;
        const source: AffectFeatureProvenance = Object.freeze({ channel: event.channel, origin: event.origin, private: event.private,
          gain, scope: ticket, refs: event.refs, rootEventRefs: Object.freeze([...roots.values()]), observedAtWallMs: event.observedAtWallMs,
          expiresAtWallMs: Math.min(event.observedAtWallMs + maxAge, currentWindow!.expiresAt ?? Number.MAX_SAFE_INTEGER) });
        // Consume before the model transition. Fault/UNKNOWN/reset cannot make this evidence new again.
        for (const key of keys) consumed.add(key);
        contributions.push(Object.freeze({ source, values: Object.freeze(event.values.map(v => v * gain)), mask: event.mask }));
        for (const slot of AFFECT_CHANNEL_SLOTS[event.channel]) {
          values[slot] = event.mask[slot] ? event.values[slot]! * gain : 0;
          mask[slot] = event.mask[slot]!; provenance[slot] = event.mask[slot] ? source : null;
        }
        const accepted = advance(true);
        return Object.freeze({ status: accepted ? 'accepted' : 'unavailable', snapshot: view() });
      } finally { busy = false; }
    },
    ingestBody(...args: unknown[]): AffectFeatureIngestResult {
      if (busy) { invalidate('reentry'); return Object.freeze({ status: 'unavailable', snapshot: view() }); }
      // No caller reading, snapshot, context source or capture may enter this route.
      if (args.length !== 0) affectInvalid('AFFECT_BODY_INVALID');
      if (unavailable() !== null) return Object.freeze({ status: 'unavailable', snapshot: view() });
      if (bodySource === null) return Object.freeze({ status: 'unavailable', snapshot: Object.freeze({ ...view(),
        status: 'unavailable', reason: 'body-unbound', predictions: null }) });
      if (!enter()) return Object.freeze({ status: 'unavailable', snapshot: view() });
      try {
        if (!current()) return Object.freeze({ status: 'unavailable', snapshot: view() });
        // Retain the exact pre-Store observation. A newer reading in a Store callback may validate
        // this capture, but must never redirect its values, sequence, observation time or expiry.
        const observation = checkedBody;
        if (observation === null || highWater! >= observation.expiresAtMs) {
          invalidate(observation === null ? 'body-unavailable' : 'body-expired');
          return Object.freeze({ status: 'unavailable', snapshot: view() });
        }
        if (consumedBodySequence !== null && observation.sequence <= consumedBodySequence) {
          advance(false); return Object.freeze({ status: unavailable() === null ? 'duplicate' : 'unavailable', snapshot: view() });
        }
        // Consume before the recurrent update; no reset/pause/weight rollback renews an observed event.
        consumedBodySequence = observation.sequence;
        body = observation; bodyExpiry = Math.min(bodyExpiry ?? observation.expiresAtMs, observation.expiresAtMs);
        values[0] = observation.normalized.fast; values[1] = observation.normalized.slow;
        mask[0] = true; mask[1] = true;
        const accepted = advance(true);
        return Object.freeze({ status: accepted ? 'accepted' : 'unavailable', snapshot: view() });
      } finally { busy = false; }
    },
    tick: read, readPrivate: read,
    pause(): AffectShadowSnapshot {
      if (!enter()) return view();
      try { if (current()) { clear(); paused = true; lastAdvance = highWater; } return view(); }
      finally { busy = false; }
    },
    resume(): AffectShadowSnapshot {
      if (!enter()) return view();
      try {
        if (current()) {
          if (paused) { paused = false; lastAdvance = highWater; }
          else advance(false); // Active resume must account for elapsed time, just like a tick.
        }
        return view();
      }
      finally { busy = false; }
    },
    reset(): AffectShadowSnapshot {
      if (!enter()) return view();
      try { if (current()) { clear(); lastAdvance = highWater; } return view(); }
      finally { busy = false; }
    },
    replaceWeights(input: Readonly<{ weights: Weights; expectedSha256: string }>): AffectShadowSnapshot {
      if (busy) { invalidate('reentry'); return view(); }
      if (closed || fence !== null) return view();
      const replacement = affectRecord(input, ['weights', 'expectedSha256']), expectedDigest = digest(replacement.expectedSha256);
      const nextInfo = inspectAffectWeights(replacement.weights as Weights);
      if (nextInfo.sha256 !== expectedDigest || nextInfo.featureSchema !== AFFECT_FEATURE_SCHEMA) affectInvalid();
      if (!enter()) return view();
      let next: Network | null = null;
      try {
        if (!current()) return view();
        next = createAffectNetwork(replacement.weights as Weights);
        if (!passive()) return view();
        const previous = network; network = next; next = null; info = nextInfo;
        clear(); lastAdvance = highWater; previous.close(); return view();
      } finally { next?.close(); busy = false; }
    },
    close(): void {
      if (closed) return;
      closed = true; clear(); network.close(); currentWindow = null; currentScene = null;
    },
  });
  hosts.set(host, Object.freeze({ read, capture }));
  return host;
}
