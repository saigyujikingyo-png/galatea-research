import { isPromise, isProxy } from 'node:util/types';
import type { ContactPercept } from './cognitive-loop-contracts.ts';
import type { RunTicket } from './contracts.ts';
import type { CuePolicy } from './self-model-contracts.ts';
import { fail } from './validation.ts';

export type InboxCue = Readonly<Extract<ContactPercept, { kind: 'inbox_cue' }>>;
export type InboxCueBinding = Readonly<{ run: Readonly<RunTicket>; channelId: string; routeLease: string }>;
export type InboxCuePolicySelection = Readonly<{ policy: readonly CuePolicy[]; policyRevision: number }>;
export type InboxCueAuthority =
  | ({ kind: 'current'; binding: InboxCueBinding } & InboxCuePolicySelection)
  | { kind: 'denied'; reason: 'TEMPORARILY_UNAVAILABLE' | 'SCOPE_REVOKED' | 'ROUTE_REVOKED' };
export type InboxCueLimits = Readonly<{
  maxQueued: number; maxSeen: number; maxQueueBytes: number; maxSeenBytes: number;
}>;
export type InboxCuePublisher = Readonly<{ receive(input: unknown): 'QUEUED' | 'SUPPRESSED' | 'DUPLICATE' }>;
export type InboxCueConsumer = Readonly<{ take(): InboxCue | null; validateCurrent(): void }>;
export type InboxCueSnapshot = Readonly<{
  state: 'PAUSED' | 'ACTIVE' | 'CLOSED'; epoch: number; policyRevision: number | null;
  queued: number; seen: number; queueBytes: number; seenBytes: number;
}>;
export type InboxCueOwner = Readonly<{
  resume(selection: InboxCuePolicySelection): InboxCuePublisher;
  pause(): void; close(): void; snapshot(): InboxCueSnapshot;
}>;

const ID_BYTES = 128, MAX_POLICIES = 64;
function record(input: unknown, keys: readonly string[]): Record<string, unknown> {
  if (input === null || typeof input !== 'object' || isProxy(input)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(input))) fail('INBOX_CUE_INVALID');
  const descriptors = Object.getOwnPropertyDescriptors(input);
  if (Reflect.ownKeys(descriptors).length !== keys.length) fail('INBOX_CUE_INVALID');
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    const descriptor = descriptors[key];
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail('INBOX_CUE_INVALID');
    copy[key] = descriptor.value;
  }
  return copy;
}
function identifier(input: unknown): string {
  if (typeof input !== 'string' || !input.trim() || input.length > ID_BYTES || input.includes('\0')
    || Buffer.byteLength(input, 'utf8') > ID_BYTES || Buffer.from(input, 'utf8').toString('utf8') !== input)
    fail('INBOX_CUE_INVALID');
  return input;
}
function integer(input: unknown, minimum = 0, maximum = Number.MAX_SAFE_INTEGER): number {
  if (typeof input !== 'number' || !Number.isSafeInteger(input) || input < minimum || input > maximum)
    fail('INBOX_CUE_INVALID');
  return input;
}
/** Closed metadata boundary. No upstream object, accessors or extra content survive. */
export function decodeInboxCue(input: unknown): InboxCue {
  const r = record(input, ['kind', 'channelId', 'sender', 'messageId', 'at']);
  if (r.kind !== 'inbox_cue') fail('INBOX_CUE_INVALID');
  return Object.freeze({ kind: 'inbox_cue', channelId: identifier(r.channelId),
    sender: r.sender === null ? null : identifier(r.sender), messageId: identifier(r.messageId), at: integer(r.at) });
}
function binding(input: unknown): InboxCueBinding {
  const r = record(input, ['run', 'channelId', 'routeLease']);
  const run = record(r.run, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
  return Object.freeze({ channelId: identifier(r.channelId), routeLease: identifier(r.routeLease),
    run: Object.freeze({ id: identifier(run.id), generation: integer(run.generation),
      consentRevision: integer(run.consentRevision), runtimeEpoch: integer(run.runtimeEpoch),
      artifactId: run.artifactId === null ? null : identifier(run.artifactId) }) });
}
function policies(input: unknown, channelId: string): readonly CuePolicy[] {
  if (isProxy(input) || !Array.isArray(input) || Object.getPrototypeOf(input) !== Array.prototype
    || input.length > MAX_POLICIES) fail('INBOX_CUE_INVALID');
  const descriptors = Object.getOwnPropertyDescriptors(input);
  if (Reflect.ownKeys(descriptors).length !== input.length + 1) fail('INBOX_CUE_INVALID');
  const result: CuePolicy[] = [], contacts = new Set<string | null>();
  for (let i = 0; i < input.length; i++) {
    const descriptor = descriptors[String(i)];
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) fail('INBOX_CUE_INVALID');
    const r = record(descriptor.value, ['channelId', 'contact', 'mode', 'setBy', 'ref', 'setAt']);
    const channel = identifier(r.channelId), contact = r.contact === null ? null : identifier(r.contact);
    const ref = record(r.ref, ['id', 'revision']);
    if (channel !== channelId || contacts.has(contact) || (r.mode !== 'off' && r.mode !== 'cue_only') || r.setBy !== 'self')
      fail('INBOX_CUE_INVALID');
    contacts.add(contact);
    result.push(Object.freeze({ channelId: channel, contact, mode: r.mode, setBy: 'self',
      ref: Object.freeze({ id: identifier(ref.id), revision: integer(ref.revision, 1) }), setAt: integer(r.setAt) }));
  }
  // Canonical order treats a reordered declaration as the same policy, without retaining upstream arrays.
  result.sort((a, b) => a.contact === b.contact ? 0 : a.contact === null ? -1 : b.contact === null ? 1 : a.contact < b.contact ? -1 : 1);
  return Object.freeze(result);
}
function selection(input: unknown, channel: string): InboxCuePolicySelection {
  const r = record(input, ['policy', 'policyRevision']);
  return Object.freeze({ policy: policies(r.policy, channel), policyRevision: integer(r.policyRevision, 1) });
}
function allowed(policy: readonly CuePolicy[], cue: InboxCue): boolean {
  return policy.find(p => p.contact === null)?.mode === 'cue_only'
    && (cue.sender === null || policy.find(p => p.contact === cue.sender)?.mode !== 'off');
}
function observeDenied(value: unknown): void {
  try {
    if (isPromise(value)) { void Promise.prototype.then.call(value, () => undefined, () => undefined); return; }
    if ((typeof value === 'object' && value !== null) || typeof value === 'function') {
      const then: unknown = Reflect.get(value, 'then');
      if (typeof then === 'function') {
        const returned: unknown = then.call(value, () => undefined, () => undefined);
        if (isPromise(returned)) void Promise.prototype.then.call(returned, () => undefined, () => undefined);
      }
    }
  } catch { /* A denied host value never becomes authorization or an exposed error. */ }
}

/** One trusted Host binding and one local consumer, for this owner's RAM lifetime only.
 * The Host must check Store run, route lease and authoritative self policy together.
 * Creating another owner is not recovery of this stream: there is no durable dedupe. */
export function createInboxCueIngress(options: {
  binding: InboxCueBinding; limits: InboxCueLimits;
  readCurrentCueAuthority(binding: InboxCueBinding): unknown;
}): Readonly<{ owner: InboxCueOwner; consumer: InboxCueConsumer }> {
  const opts = record(options, ['binding', 'limits', 'readCurrentCueAuthority']);
  const original = binding(opts.binding), originalKey = JSON.stringify(original);
  const l = record(opts.limits, ['maxQueued', 'maxSeen', 'maxQueueBytes', 'maxSeenBytes']);
  const limits = Object.freeze({ maxQueued: integer(l.maxQueued, 1, 1024), maxSeen: integer(l.maxSeen, 1, 8192),
    maxQueueBytes: integer(l.maxQueueBytes, 1, 1_048_576), maxSeenBytes: integer(l.maxSeenBytes, 1, 8_388_608) });
  const reader = opts.readCurrentCueAuthority;
  if (typeof reader !== 'function') fail('INBOX_CUE_INVALID');
  const read = (bound: InboxCueBinding): unknown => reader(bound);
  let state: InboxCueSnapshot['state'] = 'PAUSED', epoch = 0, busy = false;
  let selected: InboxCuePolicySelection | null = null, highRevision = 0, highPolicy = '';
  const seen = new Map<string, string>(), queue: { cue: InboxCue; bytes: number }[] = [];
  let queueBytes = 0, seenBytes = 0;
  function invalidate(closed = false): void {
    if (closed || epoch >= Number.MAX_SAFE_INTEGER) state = 'CLOSED';
    else if (state !== 'CLOSED') state = 'PAUSED';
    if (epoch < Number.MAX_SAFE_INTEGER) epoch++;
    selected = null; queue.length = 0; queueBytes = 0;
  }
  function refuse(code: string, closed = false): never { invalidate(closed); return fail(code); }
  function operate<T>(body: () => T): T {
    if (busy) return refuse('INBOX_CUE_REENTRY');
    if (state === 'CLOSED') fail('INBOX_CUE_CLOSED');
    busy = true;
    try { return body(); } finally { busy = false; }
  }
  function current(expected: InboxCuePolicySelection): void {
    const before = epoch;
    let raw: unknown;
    try { raw = read(original); }
    catch { return refuse('INBOX_CUE_AUTHORITY_UNAVAILABLE'); }
    // Still observe an async denial even if the callback has closed/reentered this owner.
    let parsed: { kind: 'current'; binding: InboxCueBinding; policy: unknown; policyRevision: unknown }
      | Extract<InboxCueAuthority, { kind: 'denied' }>;
    try {
      if (raw === null || typeof raw !== 'object' || isProxy(raw)) fail('INBOX_CUE_INVALID');
      const descriptor = Object.getOwnPropertyDescriptor(raw, 'kind');
      if (!descriptor || !Object.hasOwn(descriptor, 'value')) fail('INBOX_CUE_INVALID');
      if (descriptor.value === 'current') {
        const r = record(raw, ['kind', 'binding', 'policy', 'policyRevision']);
        parsed = { kind: 'current', binding: binding(r.binding), policy: r.policy, policyRevision: r.policyRevision };
      } else {
        const r = record(raw, ['kind', 'reason']);
        if (r.kind !== 'denied' || (r.reason !== 'TEMPORARILY_UNAVAILABLE' && r.reason !== 'SCOPE_REVOKED' && r.reason !== 'ROUTE_REVOKED'))
          fail('INBOX_CUE_INVALID');
        parsed = { kind: 'denied', reason: r.reason };
      }
    } catch { observeDenied(raw); return refuse('INBOX_CUE_AUTHORITY_UNAVAILABLE'); }
    // A verified permanent refusal survives callback reentry. Likewise, a new
    // binding closes this owner before its policy is interpreted for our channel.
    if (parsed.kind === 'denied' && parsed.reason !== 'TEMPORARILY_UNAVAILABLE') return refuse('INBOX_CUE_AUTHORITY_DENIED', true);
    if (parsed.kind === 'current' && JSON.stringify(parsed.binding) !== originalKey) return refuse('INBOX_CUE_BINDING_REVOKED', true);
    if (epoch !== before || state === 'CLOSED') return refuse('INBOX_CUE_AUTHORITY_CHANGED');
    if (parsed.kind === 'denied') return refuse('INBOX_CUE_AUTHORITY_DENIED');
    let observed: InboxCuePolicySelection;
    try { observed = selection({ policy: parsed.policy, policyRevision: parsed.policyRevision }, original.channelId); }
    catch { return refuse('INBOX_CUE_AUTHORITY_UNAVAILABLE'); }
    const encodedPolicy = JSON.stringify(observed.policy);
    if (observed.policyRevision < highRevision || (observed.policyRevision === highRevision && encodedPolicy !== highPolicy))
      return refuse('INBOX_CUE_POLICY_REVISION');
    // Even an observed policy change that pauses delivery advances this high water.
    highRevision = observed.policyRevision; highPolicy = encodedPolicy;
    if (observed.policyRevision !== expected.policyRevision || encodedPolicy !== JSON.stringify(expected.policy))
      return refuse('INBOX_CUE_POLICY_CHANGED');
  }
  function active(publisherEpoch?: number): InboxCuePolicySelection {
    if (publisherEpoch !== undefined && publisherEpoch !== epoch) fail('INBOX_CUE_STALE_PUBLISHER');
    if (state !== 'ACTIVE' || selected === null) fail('INBOX_CUE_PAUSED');
    return selected;
  }
  const consumer: InboxCueConsumer = Object.freeze({ validateCurrent: () => operate(() => current(active())), take: () => operate(() => {
    current(active());
    const item = queue.shift();
    if (!item) return null;
    queueBytes -= item.bytes;
    return item.cue;
  }) });
  const owner: InboxCueOwner = Object.freeze({
    resume: (input: InboxCuePolicySelection) => operate(() => {
      invalidate();
      if (state === 'CLOSED') fail('INBOX_CUE_CLOSED');
      const next = selection(input, original.channelId), encoded = JSON.stringify(next.policy);
      if (next.policyRevision < highRevision || (next.policyRevision === highRevision && encoded !== highPolicy))
        fail('INBOX_CUE_POLICY_REVISION');
      current(next);
      highRevision = next.policyRevision; highPolicy = encoded; selected = next; state = 'ACTIVE';
      const publisherEpoch = epoch;
      return Object.freeze({ receive: (input: unknown) => operate(() => {
        const policy = active(publisherEpoch), cue = decodeInboxCue(input);
        if (cue.channelId !== original.channelId) fail('INBOX_CUE_CHANNEL');
        current(policy);
        const key = JSON.stringify([original.run.id, original.channelId, cue.messageId]), encoded = JSON.stringify(cue);
        const prior = seen.get(key);
        if (prior !== undefined) {
          if (prior !== encoded) fail('INBOX_CUE_CONFLICT');
          return 'DUPLICATE';
        }
        const enqueue = allowed(policy.policy, cue), bytes = Buffer.byteLength(encoded, 'utf8');
        const seenCost = Buffer.byteLength(key, 'utf8') + bytes;
        if (seen.size >= limits.maxSeen || seenCost > limits.maxSeenBytes - seenBytes
          || (enqueue && (queue.length >= limits.maxQueued || bytes > limits.maxQueueBytes - queueBytes)))
          fail('INBOX_CUE_CAPACITY');
        // All authority and capacity checks finish before either bounded collection changes.
        seen.set(key, encoded); seenBytes += seenCost;
        if (enqueue) { queue.push({ cue, bytes }); queueBytes += bytes; return 'QUEUED'; }
        return 'SUPPRESSED';
      }) });
    }),
    pause: () => { if (busy) return refuse('INBOX_CUE_REENTRY'); invalidate(); },
    close: () => invalidate(true),
    snapshot: () => Object.freeze({ state, epoch, policyRevision: highRevision || null,
      queued: queue.length, seen: seen.size, queueBytes, seenBytes }),
  });
  return Object.freeze({ owner, consumer });
}
