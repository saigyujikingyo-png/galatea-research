import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { mkdtempSync, readFileSync, readdirSync, realpathSync } from 'node:fs';
import { IncomingMessage } from 'node:http';
import type { OutgoingHttpHeaders, ServerResponse } from 'node:http';
import https from 'node:https';
import { syncBuiltinESMExports } from 'node:module';
import { Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join, relative, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { TLSSocket } from 'node:tls';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import type { AnchoredPublishedMemoryLiveChoiceConfig } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveBinding } from '../src/chat-live-transport.ts';
import type { ScopeIdentity, SourceRef } from '../src/contracts.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createPublishedMemoryLiveChoiceHost } from '../src/published-memory-live-choice-host.ts';
import type { PublishedMemoryLiveChoiceConfig, PublishedMemoryLiveChoiceHost } from '../src/published-memory-live-choice-host.ts';
import { PUBLISHED_MEMORY_CONTEXT_MAX_BYTES } from '../src/published-memory-live-choice-codec.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import { captureHostVoiceDeclaration, appendHostVoiceDeclaration, projectHostVoiceDeclaration, projectSubjectContext }
  from '../src/subject-context-projection.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import { inspectVoiceAssetCollection, voiceAssetDigest } from '../src/voice-asset-contract.ts';
import type { HostVoiceCollection, SyntheticVoiceAsset, VoiceCollectionEntry } from '../src/voice-asset-contract.ts';
import { canonical } from '../src/wf1-json.ts';
import { harness, WHO, MAX_CALLS, emptySlots, encoded, deferred, tick } from './fixtures/anchored-live-choice-durable-child.ts';
import { admission, closeInstance, configFor as launcherConfig, freePort, provision, syntheticRaw }
  from './fixtures/text-instance-launcher-independent-child.ts';
import { publish } from './retrieval-fixtures.ts';

// Independent expectations frozen before importing the production host-readout commit.
// Base: 0e101d8f4a7f5a714f8eb40cb6fab625169ffec3. Only public, pre-existing synthetic fixtures.
// No readout helper, author test, real model/audio/device, production identity or private input.
// The harness owns real synthetic Store/Vault/authority and original capture/send/claim paths.
// Each fixture gets a unique temporary directory; an explicit root is optional. Retain failures.
type Json = Record<string, unknown>;
type Mutable<T> = { -readonly [K in keyof T]: Mutable<T[K]> };
type VoiceConfig = PublishedMemoryLiveChoiceConfig & { hostVoiceCollection?: HostVoiceCollection };
type AnchoredConfig = AnchoredPublishedMemoryLiveChoiceConfig & { hostVoiceCollection?: HostVoiceCollection };
const PURPOSE = 'published-working-memory-for-live-choice';
const OUTPUT = 'SYNTHETIC_PUBLIC_VOICE_METADATA_TEST';
const sha = (value: string) => createHash('sha256').update(value, 'utf8').digest('hex');
const clone = <T>(value: T): Mutable<T> => JSON.parse(JSON.stringify(value)) as Mutable<T>;
const slots = (ref?: SourceRef) => ({ ...emptySlots(), ...(ref === undefined ? {} : { goal: ref }) });
const oldPayload = (selected = emptySlots()) => JSON.stringify({ version: 1, purpose: PURPOSE, selectedBy: 'host', slots: selected });
const isCode = (code: string) => (error: unknown): boolean =>
  error instanceof Error && 'code' in error && error.code === code;
function object(value: unknown): Json {
  assert(value !== null && typeof value === 'object' && !Array.isArray(value));
  return value as Json;
}
async function until(predicate: () => boolean): Promise<void> {
  const deadline = performance.now() + 5000;
  while (!predicate()) { assert(performance.now() < deadline, 'SYNTHETIC_SETTLEMENT_TIMEOUT'); await tick(); }
}
function evidenceRoot(t: TestContext): string {
  const root = realpathSync(process.env.HOST_VOICE_READOUT_TEST_ROOT ?? tmpdir());
  t.diagnostic(JSON.stringify({ root, TEMP: process.env.TEMP, TMP: process.env.TMP, tmpdir: tmpdir() }));
  return root;
}
function childDirectory(t: TestContext, label: string): string {
  const root = evidenceRoot(t), directory = mkdtempSync(join(root, `${label}-`));
  const inside = relative(root, realpathSync(directory));
  assert(inside !== '' && inside !== '..' && !inside.startsWith('..' + sep));
  return directory;
}
function fixture(t: TestContext, label: string) {
  const f = harness({ root: childDirectory(t, label) });
  const published: PublishedMemoryLiveChoiceHost[] = [];
  const resources: InteractionResources[] = [];
  t.after(async () => {
    for (const host of published) host.close();
    for (const host of f.hosts) host.close();
    await until(() => [...published, ...f.hosts].every(host => !host.snapshot().actualPending)
      && resources.every(owner => !owner.calls.active && !owner.transport.active && !owner.neural.active));
    f.close(); // Original fixture retains every directory, including failures.
  });
  function config(collection?: HostVoiceCollection, refs: SourceRef[] = []): VoiceConfig {
    const base = f.configFor(f.worker(), refs);
    const owner = new InteractionResources(new RequestBudget({ total: 32, hourly: 32, daily: 32 }, () => f.time.mono));
    resources.push(owner);
    return { vault: f.vault, run: base.run, identity: base.identity, service: base.service,
      route: { ...base.route, express: true }, contextGrant: base.contextGrant,
      raw: f.raw, resources: owner, memory: f.memory, timeoutMs: 1000, clock: () => f.time.mono,
      ...(collection === undefined ? {} : { hostVoiceCollection: collection }) };
  }
  function mount(config: VoiceConfig) {
    const host = createPublishedMemoryLiveChoiceHost(config); published.push(host); return host;
  }
  async function choose(host: PublishedMemoryLiveChoiceHost, choice: string, selected = host.select(emptySlots()), text?: string) {
    const before = f.rawCalls.length;
    f.choose(choice, text);
    const result = await host.consider(selected);
    await until(() => !host.snapshot().actualPending);
    assert.equal(result.kind, 'DECIDED'); assert.equal(f.rawCalls.length, before + 1);
    return result;
  }
  return { ...f, config, mountPublished: mount, choosePublished: choose };
}
type Fixture = ReturnType<typeof fixture>;
function asset(id: string, design = 'SYNTHETIC_TEXT_DESIGN_ONLY'): SyntheticVoiceAsset {
  const model = { modelId: 'synthetic-voice-model', revision: 'a'.repeat(40), manifestSha256: 'b'.repeat(64) };
  const body: Omit<SyntheticVoiceAsset, 'digest'> = { version: 'SyntheticVoiceAsset/0.1', assetId: id, revision: 1,
    provenance: 'TEXT_DESIGNED_SYNTHETIC', design: { text: design, model },
    referenceAudioSha256: 'c'.repeat(64), synthesisModel: { ...model } };
  return { ...body, digest: voiceAssetDigest(body) };
}
function tuple(value: SyntheticVoiceAsset) { return { assetId: value.assetId, revision: value.revision, digest: value.digest }; }
function collection(identity: Pick<ScopeIdentity, 'tenantId' | 'subjectId' | 'personaId'> = WHO): Mutable<HostVoiceCollection> {
  return clone({ version: 'HostVoiceCollection/0.1',
    identity: { tenantId: identity.tenantId, subjectId: identity.subjectId, personaId: identity.personaId },
    generation: 73, entries: [
      { role: 'CANDIDATE', asset: asset('synthetic-candidate') },
      { role: 'ALTERNATE', asset: asset('synthetic-alternate') },
      { role: 'REFERENCE', asset: asset('synthetic-reference') },
    ], current: { state: 'UNSELECTED' } } satisfies HostVoiceCollection);
}
function selectedCollection(): Mutable<HostVoiceCollection> {
  const value = collection();
  value.current = { state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: 'd'.repeat(64), asset: tuple(value.entries[2]!.asset) };
  return value;
}
function normalized(value: HostVoiceCollection): HostVoiceCollection {
  const inspected = inspectVoiceAssetCollection(value);
  assert.equal(inspected.status, 'DECLARATION_VALID_ONLY'); assert(inspected.collection);
  return inspected.collection;
}
function expectedVoice(value: HostVoiceCollection) {
  const full = normalized(value);
  return {
    status: 'DECLARATION_VALID_ONLY',
    authentication: 'NOT_AUTHENTICATED', authorization: 'NOT_AUTHORIZED',
    audio: 'NOT_VERIFIED', models: 'NOT_VERIFIED', activation: 'NOT_PERFORMED',
    identity: full.identity, declaredGeneration: full.generation,
    entries: full.entries.map(entry => ({ role: entry.role, asset: tuple(entry.asset) })),
    current: full.current, collectionSha256: sha(canonical(full)),
  };
}
function memoryMessage(messages: readonly RawTextMessage[]): string {
  const found = messages.filter(message => message.role === 'user').flatMap(message => {
    assert.ok(typeof message.content === 'string');
    try { return object(JSON.parse(message.content)).purpose === PURPOSE ? [message.content] : []; }
    catch { return []; }
  });
  assert.equal(found.length, 1, 'ONE_COMPLETE_QUOTED_MEMORY_PAYLOAD'); return found[0]!;
}
function lastPayload(f: Fixture): string { assert(f.rawCalls.length); return memoryMessage(f.rawCalls.at(-1)!.messages); }
function assertView(payload: string, value: HostVoiceCollection): Json {
  const parsed = object(JSON.parse(payload)), view = object(parsed.hostVoice);
  assert.deepEqual(view, expectedVoice(value));
  // Only the public tuple directory is exposed. Full descriptions/model/audio declarations are committed by SHA256.
  for (const entry of value.entries) assert(!payload.includes(entry.asset.design.text));
  return view;
}
function observeBinding(service: ChatHttpService, observations: LiveBinding[]): ChatHttpService {
  return Object.freeze({ handler: service.handler, owner: Object.freeze({ ...service.owner,
    bindLive(input: Parameters<ChatHttpService['owner']['bindLive']>[0]) {
      const port = service.owner.bindLive(input); observations.push(port.binding()); return port;
    },
  }) });
}
function originalFingerprint(config: AnchoredConfig, binding: LiveBinding, payload: string): string {
  const purpose = 'anchored-published-memory-no-output';
  // Frozen baseline object ordering; no new readout helper or production fingerprint function is used.
  return purpose + '-v1:' + sha(JSON.stringify({ version: 1, purpose, run: config.run,
    identity: config.identity, route: config.route, binding, mode: 'AWAY',
    contextGrant: { ...config.contextGrant, disclosure: config.contextGrant.disclosure ?? 'NONE' },
    publishedMemory: payload, limits: { total: MAX_CALLS, hourly: MAX_CALLS, daily: MAX_CALLS }, timeoutMs: config.timeoutMs }));
}
async function anchoredRead(f: Fixture, value: HostVoiceCollection | undefined, requestId: string) {
  const bindings: LiveBinding[] = [], base = f.configFor(f.worker());
  const config: AnchoredConfig = { ...base, service: observeBinding(base.service, bindings),
    ...(value === undefined ? {} : { hostVoiceCollection: value }) };
  const host = f.mount(config), selection = host.select(emptySlots());
  const before = f.rawCalls.length; f.choose('REST');
  const result = await host.consider({ requestId, selection }); await until(() => !host.snapshot().actualPending);
  assert.equal(result.kind, 'DECIDED'); assert.equal(f.rawCalls.length, before + 1); assert.equal(bindings.length, 1);
  const payload = lastPayload(f), binding = bindings[0]!;
  assert.deepEqual(f.vault.requestReceipt(requestId), { state: 'completed_no_output', reserved: true, deliveryId: null });
  assert.throws(() => f.vault.claim(requestId, originalFingerprint(config, binding, payload)), isCode('INTERACTION_TERMINATED'));
  host.close(); return { config, binding, payload, requestId };
}

test('omission preserves original bytes/claim; declaration selection never fills self voice', async t => {
  const f = fixture(t, 'semantics');
  const original = await anchoredRead(f, undefined, 'voice-independent-omitted');
  assert.equal(original.payload, oldPayload());
  assert.equal(Object.hasOwn(object(JSON.parse(original.payload)), 'hostVoice'), false);
  const undecided = collection(), declined = collection(), one = collection(), empty = collection();
  declined.current = { state: 'DECLINED', choiceReceiptSha256: 'e'.repeat(64) };
  one.entries = [clone(undecided.entries[2]!)]; empty.entries = [];
  const reordered = collection(); reordered.entries.reverse();
  for (const entry of reordered.entries) entry.role = 'REFERENCE';
  for (const value of [empty, one, undecided, reordered, declined, selectedCollection()]) {
    const host = f.mountPublished(f.config(value)); await f.choosePublished(host, 'REST');
    const payload = lastPayload(f); assertView(payload, value);
    assert.equal(projectHostVoiceDeclaration(value, f.store.scope(f.scope.id), { payload: oldPayload(), nonempty: false }).nonempty, true);
    const { hostVoice: _voice, ...unchanged } = object(JSON.parse(payload));
    assert.deepEqual(unchanged, JSON.parse(oldPayload()));
    assert.equal(Object.hasOwn(unchanged, 'self'), false);
    host.close();
  }
  // SelfModel.voice is a separate existing contract, not an input that this host may replace.
  const selfSource = readFileSync(new URL('../src/self-model-contracts.ts', import.meta.url), 'utf8').replace(/\r\n/g, '\n');
  assert.equal(sha(selfSource), '245741b0b6b9de0dc28b25e06a4bea8c61414955daca2595e62fcabfc9d1c114');
});

test('constructor rejects bad declarations and forged owners but accepts unequal declaration generation', async t => {
  const f = fixture(t, 'identity');
  for (const field of ['tenantId', 'subjectId', 'personaId'] as const) {
    const value = collection(); value.identity[field] = 'synthetic-foreign';
    assert.throws(() => f.mountPublished(f.config(value)), isCode('INVALID_CONFIG'));
  }
  const malformed = collection(); malformed.entries[0]!.asset.digest = '0'.repeat(64);
  assert.equal(inspectVoiceAssetCollection(malformed).status, 'REJECTED');
  assert.throws(() => f.mountPublished(f.config(malformed)), isCode('INVALID_CONFIG'));
  const pointer = selectedCollection(); pointer.current = { state: 'HOST_DECLARED_SELECTED',
    choiceReceiptSha256: 'd'.repeat(64), asset: { ...tuple(pointer.entries[2]!.asset), revision: 99 } };
  assert.throws(() => f.mountPublished(f.config(pointer)), isCode('INVALID_CONFIG'));
  const publicBad = f.config(malformed), anchoredBase = f.configFor(f.worker());
  const foreign = collection(); foreign.identity.tenantId = 'synthetic-foreign';
  const storeGetter = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!;
  let storeReads = 0;
  Object.defineProperty(AnchoredVault.prototype, 'store', { ...storeGetter,
    get() { storeReads++; throw new Error('SYNTHETIC_STORE_MUST_NOT_BE_ACQUIRED'); } });
  try {
    for (const invalid of [malformed, foreign, null]) {
      const value = invalid as HostVoiceCollection;
      assert.throws(() => f.mountPublished({ ...publicBad, hostVoiceCollection: value }), isCode('INVALID_CONFIG'));
      assert.throws(() => f.mount({ ...anchoredBase, hostVoiceCollection: value } as AnchoredConfig), isCode('INVALID_CONFIG'));
      const deliveryConfig = { ...anchoredBase, route: { ...anchoredBase.route, express: true as const }, hostVoiceCollection: value };
      assert.throws(() => createAnchoredPublishedMemoryLiveDeliveryHost(deliveryConfig), isCode('INVALID_CONFIG'));
    }
    assert.equal(storeReads, 0, 'invalid declarations must precede borrowed native Store acquisition');
  } finally { Object.defineProperty(AnchoredVault.prototype, 'store', storeGetter); }
  for (const field of ['generation', 'consentRevision', 'runtimeEpoch'] as const) {
    const config = f.config(collection()), forged = { ...config.run, [field]: config.run[field] + 1 };
    // Matching the declared collection number to a forged owner must not launder that owner.
    const value = collection(); value.generation = forged[field];
    assert.throws(() => f.mountPublished({ ...config, run: forged, hostVoiceCollection: value }), isCode('INVALID_CONFIG'));
  }
  assert.equal(f.rawCalls.length, 0); assert.equal(f.stats.dispatches, 0);
  const value = selectedCollection(), config = f.config(value);
  assert.notEqual(value.generation, config.run.generation);
  assert.notEqual(value.generation, config.run.consentRevision);
  assert.notEqual(value.generation, config.run.runtimeEpoch);
  const host = f.mountPublished(config); await f.choosePublished(host, 'REST'); assertView(lastPayload(f), value);

  const root = childDirectory(t, 'launcher-rejected'), memory = admission(), raw = syntheticRaw();
  const launcherBase = launcherConfig({ mode: 'create', root, keys: generateKeySet(), scopeId: null,
    port: await freePort(), raw: raw.raw, memory });
  const badLauncher = collection(launcherBase.scope.identity); badLauncher.entries[0]!.asset.digest = '0'.repeat(64);
  const foreignLauncher = collection(launcherBase.scope.identity); foreignLauncher.identity.personaId = 'synthetic-foreign';
  const serverFactory = https.createServer, openAuthority = LocalSqliteAuthority.open;
  let tlsStarts = 0, storageOpens = 0;
  https.createServer = () => { tlsStarts++; throw new Error('SYNTHETIC_TLS_MUST_NOT_START'); };
  LocalSqliteAuthority.open = () => { storageOpens++; throw new Error('SYNTHETIC_STORAGE_MUST_NOT_OPEN'); };
  syncBuiltinESMExports();
  try {
    for (const invalid of [badLauncher, foreignLauncher, null]) {
      const rejectedConfig = { ...launcherBase, hostVoiceCollection: invalid as HostVoiceCollection };
      await assert.rejects(() => launchTextInstance(rejectedConfig), isCode('INVALID_CONFIG'));
    }
    assert.equal(tlsStarts, 0); assert.equal(storageOpens, 0); assert.equal(raw.calls.length, 0);
    assert.deepEqual(readdirSync(root), [], 'rejected launch must create no storage');
  } finally { https.createServer = serverFactory; LocalSqliteAuthority.open = openAuthority; syncBuiltinESMExports(); memory.close(); }

  // Public pure-helper boundary only; main behavioral assertions above use actual host/capture/raw.
  const owner = f.store.scope(f.scope.id), existing = { payload: oldPayload(), nonempty: false };
  const declaration = captureHostVoiceDeclaration(value), appended = appendHostVoiceDeclaration(declaration, owner, existing);
  assert.equal(appended.nonempty, true); assertView(appended.payload, value);
  assert.deepEqual(projectHostVoiceDeclaration(value, owner, existing), appended);
  const undecided = { state: 'undecided' as const };
  const projectionInput = { binding: owner, sourceScope: owner, asOf: f.time.wall, previousAsOf: null, serviceGeneration: null,
    language: 'en' as const, sources: [], self: { name: undecided, pronoun: undecided, gender: undecided, appearance: undecided, voice: undecided },
    body: { declaration: null, ownerObservation: null }, state: null };
  const oldProjection = projectSubjectContext(projectionInput, existing);
  assert.deepEqual(oldProjection.subjectContext.self.choices.voice, undecided);
  assert.throws(() => projectSubjectContext(projectionInput, appended), 'old self projection remains four-base-key only');
  for (const extension of [{ subjectContext: oldProjection.subjectContext }, { hostVoice: expectedVoice(value) }, { unrelatedExtension: true }]) {
    const extra = { payload: JSON.stringify({ ...object(JSON.parse(existing.payload)), ...extension }), nonempty: true };
    const before = extra.payload;
    assert.throws(() => appendHostVoiceDeclaration(declaration, owner, extra));
    assert.throws(() => projectHostVoiceDeclaration(value, owner, extra));
    assert.equal(extra.payload, before, 'closed composition refuses without removing or overwriting extensions');
  }
});

test('closed input never executes hooks; constructor owns a detached immutable snapshot', async t => {
  const f = fixture(t, 'copy'); let hooks = 0;
  const hit = () => { hooks++; throw new Error('SYNTHETIC_UNTRUSTED_HOOK'); };
  const badTop = f.config(collection()); Object.defineProperty(badTop, 'hostVoiceCollection', { enumerable: true, get: hit });
  assert.throws(() => f.mountPublished(badTop), isCode('INVALID_CONFIG'));
  const badNested = collection(); Object.defineProperty(badNested.entries[0]!.asset.design, 'text', { enumerable: true, get: hit });
  assert.throws(() => f.mountPublished(f.config(badNested)), isCode('INVALID_CONFIG'));
  const proxy = new Proxy(collection(), { get: hit, ownKeys: hit, getPrototypeOf: hit, getOwnPropertyDescriptor: hit });
  assert.throws(() => f.mountPublished(f.config(proxy)), isCode('INVALID_CONFIG'));
  const nestedProxy = collection(); nestedProxy.entries = new Proxy(nestedProxy.entries, { get: hit, ownKeys: hit });
  assert.throws(() => f.mountPublished(f.config(nestedProxy)), isCode('INVALID_CONFIG'));
  const provider = () => { hooks++; return collection(); };
  assert.throws(() => f.mountPublished(f.config(provider as unknown as HostVoiceCollection)), isCode('INVALID_CONFIG'));
  assert.equal(hooks, 0); assert.equal(f.rawCalls.length, 0);
  const supplied = selectedCollection(), frozenExpectation = clone(supplied), host = f.mountPublished(f.config(supplied));
  supplied.identity.subjectId = 'synthetic-retargeted'; supplied.generation++;
  supplied.entries[2]!.asset.design.text = 'SYNTHETIC_CHANGED_AFTER_CONSTRUCTION';
  supplied.entries.reverse(); supplied.current = { state: 'UNSELECTED' };
  await f.choosePublished(host, 'REST'); const first = lastPayload(f); assertView(first, frozenExpectation);
  await f.choosePublished(host, 'REST'); assert.equal(lastPayload(f), first);
  assert.equal(supplied.identity.subjectId, 'synthetic-retargeted', 'host must not freeze/mutate caller storage');
  host.close();
  const replacement = clone(frozenExpectation); replacement.generation++; replacement.current = { state: 'UNSELECTED' };
  const next = f.mountPublished(f.config(replacement)); await f.choosePublished(next, 'REST');
  assertView(lastPayload(f), replacement); assert.notEqual(lastPayload(f), first);
});

test('complete canonical snapshot including noncurrent assets is in the actual anchored claim', async t => {
  const f = fixture(t, 'digest'), original = selectedCollection();
  const first = await anchoredRead(f, original, 'voice-independent-full-original');
  const firstView = assertView(first.payload, original);
  const design = clone(original); design.entries[0]!.asset = asset('synthetic-candidate', 'SYNTHETIC_NEW_NONCURRENT_DESIGN');
  const role = clone(original); role.entries[1]!.role = 'CANDIDATE';
  const order = clone(original); order.entries.reverse();
  const receipt = clone(original);
  assert.equal(receipt.current.state, 'HOST_DECLARED_SELECTED');
  if (receipt.current.state === 'HOST_DECLARED_SELECTED') receipt.current.choiceReceiptSha256 = 'f'.repeat(64);
  let index = 0;
  for (const next of [design, role, order, receipt]) {
    const row = await anchoredRead(f, next, `voice-independent-full-${++index}`);
    const view = assertView(row.payload, next);
    assert.notEqual(view.collectionSha256, firstView.collectionSha256);
    if (next !== receipt) assert.deepEqual(view.current, firstView.current);
    // Hold THIS request's exact original owner/run/route/room fixed, substitute only hostVoice.
    const counterfactual = JSON.stringify({ ...object(JSON.parse(row.payload)), hostVoice: firstView });
    assert.throws(() => f.vault.claim(row.requestId, originalFingerprint(row.config, row.binding, counterfactual)),
      isCode('INTERACTION_IDEMPOTENCY_CONFLICT'));
    assert.deepEqual(f.vault.requestReceipt(row.requestId), { state: 'completed_no_output', reserved: true, deliveryId: null });
  }
  const reorderKeys = (value: unknown): unknown => Array.isArray(value) ? value.map(reorderKeys)
    : value !== null && typeof value === 'object'
      ? Object.fromEntries(Object.entries(value).reverse().map(([key, child]) => [key, reorderKeys(child)])) : value;
  const same = reorderKeys(original) as HostVoiceCollection;
  const reorderedKeys = await anchoredRead(f, same, 'voice-independent-key-order');
  assert.deepEqual(assertView(reorderedKeys.payload, same), firstView, 'object insertion order is not a new digest protocol');
  for (const field of ['id', 'generation', 'consentRevision', 'runtimeEpoch'] as const) {
    const forgedRun = { ...first.config.run, [field]: field === 'id' ? 'synthetic-other-scope' : Number(first.config.run[field]) + 1 };
    assert.throws(() => f.vault.claim(first.requestId,
      originalFingerprint({ ...first.config, run: forgedRun }, first.binding, first.payload)), isCode('INTERACTION_IDEMPOTENCY_CONFLICT'));
  }
  assert.equal(f.rawCalls.length, 6, 'claim comparisons never replay a completed or UNKNOWN request');
});

// Real service.handler + unconnected native TLS socket, as in the frozen independent host fixture.
// This exercises original pairing/stream/output gates, without a remote server, browser or TLS-acceptance claim.
class Sink extends EventEmitter {
  statusCode = 0; headers: OutgoingHttpHeaders = {}; headersSent = false;
  writableEnded = false; destroyed = false; readonly chunks: string[] = []; readonly socket: TLSSocket;
  constructor(socket: TLSSocket) { super(); this.socket = socket; }
  writeHead(status: number, headers: OutgoingHttpHeaders): this {
    this.statusCode = status; this.headers = headers; this.headersSent = true; return this;
  }
  write(chunk: string | Uint8Array): boolean {
    assert(!this.destroyed && !this.writableEnded);
    this.chunks.push(typeof chunk === 'string' ? chunk : Buffer.from(chunk).toString('utf8')); return true;
  }
  end(chunk?: string | Uint8Array): this {
    if (chunk !== undefined) this.write(chunk); this.writableEnded = true; this.emit('finish'); return this;
  }
  destroy(): this { if (!this.destroyed) { this.destroyed = true; this.emit('close'); this.socket.destroy(); } return this; }
  json(): Json { return object(JSON.parse(this.chunks.join(''))); }
  frames(): Json[] { return this.chunks.join('').split('\n\n').filter(block => block.startsWith('data: '))
    .map(block => object(JSON.parse(block.slice(6)))); }
  publications(): Json[] { return this.frames().filter(frame => frame.kind === 'PUBLIC_TEXT'); }
}
async function connectSyntheticClient(t: TestContext, service: ChatHttpService): Promise<Sink> {
  type Session = { cookie: string; csrf: string; epoch: string };
  const sockets = new Set<Socket>(), responses: Sink[] = [];
  const track = (socket: Socket) => {
    sockets.add(socket); socket.on('error', () => {}); socket.once('close', () => sockets.delete(socket));
  };
  t.after(async () => {
    for (const response of responses) response.destroy();
    for (const socket of sockets) socket.destroy();
    await until(() => sockets.size === 0);
  });
  function start(path: string, session?: Session, value?: unknown) {
    const underlying = new Socket(); track(underlying);
    const socket = new TLSSocket(underlying); track(socket);
    const request = new IncomingMessage(socket), response = new Sink(socket); responses.push(response);
    const body = value === undefined ? null : Buffer.from(JSON.stringify(value));
    request.method = body === null ? 'GET' : 'POST'; request.url = path;
    request.rawHeaders = ['Host', 'synthetic-durable-choice.invalid',
      ...(session ? ['Cookie', session.cookie, 'X-CSRF-Token', session.csrf] : []),
      ...(body ? ['Origin', 'https://synthetic-durable-choice.invalid', 'Content-Type', 'application/json', 'Content-Length', String(body.length)] : [])];
    service.handler(request, response as unknown as ServerResponse);
    request.complete = true; if (body) request.emit('data', body); request.emit('end'); return response;
  }
  async function request(path: string, session?: Session, value?: unknown) {
    const response = start(path, session, value); await until(() => response.writableEnded || response.destroyed);
    assert(response.writableEnded); assert.equal(response.statusCode, 200); response.destroy(); return response;
  }
  function sessionFrom(response: Sink): Session {
    const body = response.json(), header = response.headers['Set-Cookie'] ?? response.headers['set-cookie'];
    const first = Array.isArray(header) ? header[0] : header;
    assert.equal(typeof first, 'string'); assert.equal(typeof body.csrfToken, 'string'); assert.equal(typeof body.serverEpoch, 'string');
    return { cookie: (first as string).split(';')[0]!, csrf: body.csrfToken as string, epoch: body.serverEpoch as string };
  }
  const anonymous = await request('/api/session');
  const paired = await request('/api/session', sessionFrom(anonymous), { version: 1, pairingCode: service.owner.issuePairingCode().code });
  const session = sessionFrom(paired), stream = start(`/api/live/events?serverEpoch=${session.epoch}`, session);
  assert.equal(stream.statusCode, 200); assert.equal(stream.frames()[0]!.kind, 'READY'); return stream;
}

test('original capture fences revoked/consent/runtime inputs and honors NONE versus BOUND_ROUTE', async t => {
  for (const mutation of ['source', 'consent', 'runtime'] as const) {
    const f = fixture(t, `fence-${mutation}`), selected = f.seed('selected'), unrelated = f.seed('unrelated');
    const host = f.mountPublished(f.config(collection(), [selected.memory]));
    const handle = host.select(slots(selected.memory)), before = f.store.scope(f.scope.id);
    if (mutation === 'source') f.store.revoke(before, selected.source);
    else if (mutation === 'consent') f.store.setLearningConsent(before, !before.learningAllowed);
    else f.store.revoke(before, unrelated.source); // Advances runtime while preserving the selected source and consent.
    const after = f.store.scope(f.scope.id);
    assert.notEqual(after.runtimeEpoch, before.runtimeEpoch);
    if (mutation === 'runtime') {
      assert.equal(after.consentRevision, before.consentRevision); assert.equal(after.generation, before.generation);
    }
    assert.deepEqual(await host.consider(handle), { kind: 'NOT_STARTED', code: 'CLOSED' });
    assert.equal(f.rawCalls.length, 0); assert.equal(f.stats.dispatches, 0);
    assert.throws(() => host.select(emptySlots()));
  }
  for (const disclosure of ['NONE', 'BOUND_ROUTE'] as const) {
    const f = fixture(t, `disclosure-${disclosure}`), base = f.config(collection());
    const config: VoiceConfig = { ...base, contextGrant: { ...base.contextGrant, disclosure } };
    const host = f.mountPublished(config), stream = await connectSyntheticClient(t, config.service);
    const selection = host.select(emptySlots());
    await f.choosePublished(host, 'ENTER', selection);
    const result = await f.choosePublished(host, 'PUBLIC_TEXT', selection, OUTPUT);
    assertView(lastPayload(f), config.hostVoiceCollection!);
    assert.equal(stream.publications().length, disclosure === 'NONE' ? 0 : 1);
    if (result.kind === 'DECIDED') {
      if (disclosure === 'NONE') assert.deepEqual(result.delivery, { kind: 'NOT_SENT', code: 'UNAVAILABLE' });
      else { assert.equal(result.delivery?.kind, 'UNKNOWN'); assert.equal(stream.publications()[0]!.text, OUTPUT); }
    }
  }
  const f = fixture(t, 'inflight-revocation'), source = f.seed('pending');
  const base = f.config(selectedCollection(), [source.memory]);
  const config: VoiceConfig = { ...base, contextGrant: { ...base.contextGrant, disclosure: 'BOUND_ROUTE' } };
  const host = f.mountPublished(config), stream = await connectSyntheticClient(t, config.service);
  const selection = host.select(slots(source.memory)); await f.choosePublished(host, 'ENTER', selection);
  const pending = deferred<string>();
  f.steps.push(request => { assert.equal(f.gate(request), true); return pending.promise; });
  const work = host.consider(selection);
  try {
    await until(() => f.rawCalls.length === 2);
    f.store.revoke(f.store.scope(f.scope.id), source.source);
    // The raw step already consumed the once send gate. Only the real return/output path may reject this result.
    pending.resolve(encoded('PUBLIC_TEXT', OUTPUT));
    assert.equal((await work).kind, 'UNKNOWN'); await until(() => !host.snapshot().actualPending);
    assert.equal(stream.publications().length, 0);
    assert.deepEqual(await host.consider(selection), { kind: 'NOT_STARTED', code: 'CLOSED' });
    assert.equal(f.rawCalls.length, 2);
  } finally { pending.resolve(encoded('PUBLIC_TEXT', OUTPUT)); await work; }

  // Positive seven control: this real launcher owns a valid native wall/window, unlike the negative harness below.
  const launcherRoot = childDirectory(t, 'launcher-seven'); provision(launcherRoot);
  const launcherMemory = admission(), launcherRaw = syntheticRaw([encoded('ENTER'), JSON.stringify({ version: 1, option: 'REST' })]);
  const launcherPort = await freePort();
  const launchConfig = launcherConfig({ mode: 'create', root: launcherRoot, keys: generateKeySet(), scopeId: null,
    port: launcherPort, raw: launcherRaw.raw, memory: launcherMemory });
  const launcherDeclaration = collection(launchConfig.scope.identity);
  launcherDeclaration.current = { state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: 'd'.repeat(64),
    asset: tuple(launcherDeclaration.entries[2]!.asset) };
  let launched: Awaited<ReturnType<typeof launchTextInstance>> | undefined;
  try {
    launched = await launchTextInstance({ ...launchConfig, hostVoiceCollection: launcherDeclaration });
    const selection = launched.select(emptySlots()), enterId = 'voice-independent-launcher-enter', sevenId = 'voice-independent-launcher-seven';
    const enter = await launched.consider({ requestId: enterId, selection });
    assert.equal(enter.kind, 'DECIDED'); if (enter.kind === 'DECIDED') assert.equal(enter.choice, 'ENTER');
    await until(() => !launched!.snapshot().live.actualPending);
    assert.equal(launcherRaw.calls.length, 1); assert.equal(launcherRaw.calls[0]!.requestId, enterId);
    const result = await launched.considerSeven({ requestId: sevenId, selection });
    assert.equal(result.kind, 'SELECTED'); if (result.kind === 'SELECTED') assert.equal(result.option, 'REST');
    await until(() => !launched!.snapshot().live.actualPending);
    assert.equal(launcherRaw.calls.length, 2); assert.deepEqual(launcherRaw.gates, [true, true]);
    assert.equal(launcherRaw.settled, 2);
    const sevenCall = launcherRaw.calls[1]!; assert.equal(sevenCall.requestId, sevenId);
    const sevenMessages = JSON.parse(sevenCall.prompt) as RawTextMessage[];
    const sevenContexts = sevenMessages.filter(message => message.role === 'user')
      .map(message => {
        assert.ok(typeof message.content === 'string');
        return object(JSON.parse(message.content));
      }).filter(value => value.purpose === 'cognitive-seven-choice');
    assert.deepEqual(sevenContexts, [{ version: 1, purpose: 'cognitive-seven-choice', cycleId: sevenId,
      mode: 'PARTICIPATING', input: null }]);
    assertView(memoryMessage(sevenMessages), launcherDeclaration);
  } finally { try { if (launched) await closeInstance(launched, launcherPort); } finally { launcherMemory.close(); } }

  const seven = fixture(t, 'seven-window'), withEntries = collection(), empty = collection(), declined = collection();
  empty.entries = []; declined.current = { state: 'DECLINED', choiceReceiptSha256: 'e'.repeat(64) };
  // This pre-existing fixture uses an ordinary callback clock, not a passive native wall reader.
  // A valid service/host clock cannot substitute for the original vault's missing window clock.
  assert.equal(seven.vault.receiptWallTime, null);
  let sequence = 0;
  for (const declared of [undefined, withEntries, empty, declined]) {
    const base = seven.configFor(seven.worker()), manual = createManualLiveChoiceClock(seven.time.mono);
    const wall = createManualLiveChoiceClock(seven.time.wall);
    const service = createChatHttpService({ publicOrigin: 'https://synthetic-durable-choice.invalid',
      sender: { id: base.route.senderId, displayName: 'Synthetic sender' },
      channel: { id: base.route.channelId, displayName: 'Synthetic channel' }, clock: { monotonic: manual.sample, wall: wall.sample } });
    const config = { ...base, service, clock: manual.sample, route: { ...base.route, express: true as const },
      ...(declared === undefined ? {} : { hostVoiceCollection: declared }) };
    const host = createAnchoredPublishedMemoryLiveDeliveryHost(config), selection = host.select(emptySlots());
    const id = `voice-independent-seven-${++sequence}`;
    try {
      seven.choose('ENTER');
      assert.equal((await host.consider({ requestId: id + '-enter', selection })).kind, 'DECIDED');
      await until(() => !host.snapshot().actualPending);
      const before = seven.rawCalls.length;
      if (declared === undefined) {
        seven.steps.push(request => seven.gate(request) ? Object.freeze(Promise.resolve(JSON.stringify({ version: 1, option: 'REST' })))
          : Object.freeze(Promise.reject(new Error('SYNTHETIC_SEVEN_SEND_REFUSED'))));
        const result = await host.considerSeven({ requestId: id + '-legacy', selection });
        assert.equal(result.kind, 'SELECTED'); if (result.kind === 'SELECTED') assert.equal(result.option, 'REST');
        await until(() => !host.snapshot().actualPending); assert.equal(seven.rawCalls.length, before + 1);
        assert.equal(lastPayload(seven), oldPayload());
      } else {
        // No new payload exists on this refusal; the actual voice-bearing seven payload was checked above.
        assert.deepEqual(await host.considerSeven({ requestId: id + '-no-wall', selection }),
          { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
        assert.equal(seven.rawCalls.length, before); assert.equal(seven.vault.requestReceipt(id + '-no-wall'), null);
      }
    } finally { host.close(); service.owner.close(); await until(() => !host.snapshot().actualPending); }
  }
});

test('complete UTF8 view shares the original budget without partial requests', async t => {
  const f = fixture(t, 'budget'), voices = collection();
  voices.entries = Array.from({ length: 16 }, (_, index): VoiceCollectionEntry => ({ role: 'REFERENCE', asset: asset(`synthetic-budget-${index}`) }));
  const seed = f.seed('budget-source'), statement = '界'.repeat(2500);
  const large = publish(f.store, f.store.scope(f.scope.id), [seed.source],
    { kind: 'claim', statement, basis: 'self_report', validFrom: null, validTo: null });
  const summary = { ref: large, kind: 'claim', basis: 'self_report', statement, validFrom: null, validTo: null };
  const baseBody = { version: 1, purpose: PURPOSE, selectedBy: 'host',
    slots: { goal: summary, adoptedConclusion: summary, openQuestion: summary, nextStep: summary } };
  assert(Buffer.byteLength(JSON.stringify(baseBody), 'utf8') < PUBLISHED_MEMORY_CONTEXT_MAX_BYTES);
  assert(Buffer.byteLength(JSON.stringify({ ...baseBody, hostVoice: expectedVoice(voices) }), 'utf8') > PUBLISHED_MEMORY_CONTEXT_MAX_BYTES);
  const host = f.mountPublished(f.config(voices, [large]));
  await f.choosePublished(host, 'REST'); assertView(lastPayload(f), voices);
  const allSlots = { goal: large, adoptedConclusion: large, openQuestion: large, nextStep: large };
  const before = f.rawCalls.length, dispatches = f.stats.dispatches;
  assert.deepEqual(await host.consider(host.select(allSlots)), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.rawCalls.length, before, 'no partial catalog reaches raw'); assert.equal(f.stats.dispatches, dispatches);
  host.close();
  const legacy = f.mountPublished(f.config(undefined, [large]));
  await f.choosePublished(legacy, 'REST', legacy.select(allSlots));
  assert.equal(lastPayload(f), JSON.stringify(baseBody), 'same memories fit before the full voice view is added');
});
