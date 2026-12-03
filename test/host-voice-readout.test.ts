import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveChoiceHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { LiveBinding } from '../src/chat-live-transport.ts';
import type { Scope } from '../src/contracts.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPublishedMemoryLiveChoiceHost } from '../src/published-memory-live-choice-host.ts';
import type { PublishedMemoryLiveChoiceConfig } from '../src/published-memory-live-choice-host.ts';
import { PUBLISHED_MEMORY_CONTEXT_MAX_BYTES } from '../src/published-memory-live-choice-codec.ts';
import type { PublishedMemoryContext } from '../src/published-memory-live-choice-codec.ts';
import { appendHostVoiceDeclaration, captureHostVoiceDeclaration, projectHostVoiceDeclaration,
  projectSubjectContext } from '../src/subject-context-projection.ts';
import type { HostVoiceDeclaration } from '../src/subject-context-projection.ts';
import { MemoryStore } from '../src/store.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstanceConfig } from '../src/text-instance-launcher.ts';
import { inspectVoiceAssetCollection, voiceAssetDigest } from '../src/voice-asset-contract.ts';
import type { HostVoiceCollection, SyntheticVoiceAsset } from '../src/voice-asset-contract.ts';
import { canonical } from '../src/wf1-json.ts';
import { publish } from './retrieval-fixtures.ts';
import { admission, configFor, decision, emptySlots, freePort, launcher, provision, scriptedRaw, WHO } from './fixtures/text-instance-launcher-child.ts';

// All metadata and storage are newly invented. The runner owns TEMP/TMP and retains failed artifacts.
const owner: Scope = { ...WHO, id: 'synthetic-owner', generation: 0, consentRevision: 0, runtimeEpoch: 0, learningAllowed: false };
const blank: PublishedMemoryContext = Object.freeze({ payload: JSON.stringify({ version: 1,
  purpose: 'published-working-memory-for-live-choice', selectedBy: 'host', slots: emptySlots() }), nonempty: false });
const sha = (value: string) => createHash('sha256').update(value, 'utf8').digest('hex');
type Mutable<T> = T extends object ? { -readonly [K in keyof T]: Mutable<T[K]> } : T;
const mutable = <T>(value: T): Mutable<T> => structuredClone(value) as Mutable<T>;

function asset(assetId: string): SyntheticVoiceAsset {
  const body: Omit<SyntheticVoiceAsset, 'digest'> = { version: 'SyntheticVoiceAsset/0.1', assetId, revision: 1,
    provenance: 'TEXT_DESIGNED_SYNTHETIC', design: { text: 'SYNTHETIC_DESIGN_BODY_NEVER_PROJECT',
      model: { modelId: 'SYNTHETIC_DESIGN_MODEL_NEVER_PROJECT', revision: 'a'.repeat(40), manifestSha256: 'b'.repeat(64) } },
    referenceAudioSha256: 'c'.repeat(64), synthesisModel: { modelId: 'SYNTHETIC_SYNTH_MODEL_NEVER_PROJECT',
      revision: 'd'.repeat(40), manifestSha256: 'e'.repeat(64) } };
  return { ...body, digest: voiceAssetDigest(body) };
}
function collection(state: HostVoiceCollection['current']['state'] = 'HOST_DECLARED_SELECTED'): HostVoiceCollection {
  const entries = (['CANDIDATE', 'ALTERNATE', 'REFERENCE'] as const).map((role, index) => ({ role, asset: asset('synthetic-' + index) }));
  const selected = entries[2]!.asset;
  return { version: 'HostVoiceCollection/0.1', identity: { tenantId: WHO.tenantId, subjectId: WHO.subjectId, personaId: WHO.personaId },
    generation: 7, entries, current: state === 'UNSELECTED' ? { state } : state === 'DECLINED'
      ? { state, choiceReceiptSha256: 'f'.repeat(64) } : { state, choiceReceiptSha256: 'f'.repeat(64),
        asset: { assetId: selected.assetId, revision: selected.revision, digest: selected.digest } } };
}
function view(memory: PublishedMemoryContext): HostVoiceDeclaration { return JSON.parse(memory.payload).hostVoice as HostVoiceDeclaration; }
function sentMemory(messages: string): PublishedMemoryContext {
  const sent = JSON.parse(messages) as { role: string; content: string }[];
  const found = sent.find(message => message.role === 'user'
    && JSON.parse(message.content).purpose === 'published-working-memory-for-live-choice');
  assert(found); return { payload: found.content, nonempty: true };
}
function freshRoot(): string { return mkdtempSync(join(tmpdir(), 'host-voice-readout-')); }

test('three states retain the full ordered catalogue, original receipt/pointer and fixed unverified claims', () => {
  for (const state of ['UNSELECTED', 'DECLINED', 'HOST_DECLARED_SELECTED'] as const) {
    const input = collection(state), result = projectHostVoiceDeclaration(input, owner, blank), projected = view(result);
    assert.equal(result.nonempty, true); assert(Object.isFrozen(result));
    assert.deepEqual(projected.current, input.current);
    assert.deepEqual(projected.entries, input.entries.map(({ role, asset }) => ({ role,
      asset: { assetId: asset.assetId, revision: asset.revision, digest: asset.digest } })));
    assert.deepEqual(projected.identity, input.identity); assert.equal(projected.declaredGeneration, 7);
    assert.equal(projected.status, 'DECLARATION_VALID_ONLY');
    assert.equal(projected.authentication, 'NOT_AUTHENTICATED'); assert.equal(projected.authorization, 'NOT_AUTHORIZED');
    assert.equal(projected.audio, 'NOT_VERIFIED'); assert.equal(projected.models, 'NOT_VERIFIED'); assert.equal(projected.activation, 'NOT_PERFORMED');
    assert.equal(projected.collectionSha256, sha(canonical(inspectVoiceAssetCollection(input).collection)));
    assert.doesNotMatch(result.payload, /SYNTHETIC_.*_NEVER_PROJECT|referenceAudioSha256|synthesisModel|manifestSha256|SpeechProfile/);
    assert.deepEqual(Object.keys(projected).sort(), ['status', 'authentication', 'authorization', 'audio', 'models', 'activation',
      'identity', 'declaredGeneration', 'entries', 'current', 'collectionSha256'].sort());
    if (state !== 'HOST_DECLARED_SELECTED') assert.equal(Object.hasOwn(projected.current, 'asset'), false);
    else assert.equal(projected.entries[2]!.role, 'REFERENCE');
  }
  const empty = { ...collection('UNSELECTED'), entries: [] };
  assert.deepEqual(view(projectHostVoiceDeclaration(empty, owner, blank)).entries, []);
});

test('the complete snapshot digest includes noncurrent design/models, roles, order, generation and receipt', () => {
  const original = collection(), previous = view(projectHostVoiceDeclaration(original, owner, blank));
  const changes: Array<(input: Mutable<HostVoiceCollection>) => void> = [
    input => { input.entries[0]!.asset.design.text += ' changed'; },
    input => { input.entries[0]!.asset.synthesisModel.revision = '1'.repeat(40); },
    input => { input.entries[0]!.role = 'REFERENCE'; },
    input => { input.entries.reverse(); },
    input => { input.generation++; },
    input => { if (input.current.state !== 'UNSELECTED') input.current.choiceReceiptSha256 = '2'.repeat(64); },
  ];
  for (const change of changes) {
    const next = mutable(original); change(next);
    for (const entry of next.entries) { const { digest: ignored, ...body } = entry.asset; entry.asset.digest = voiceAssetDigest(body); }
    const projected = view(projectHostVoiceDeclaration(next, owner, blank));
    assert.notEqual(projected.collectionSha256, previous.collectionSha256);
    assert.equal(projected.collectionSha256, sha(canonical(inspectVoiceAssetCollection(next).collection)));
  }
});

test('constructor declaration is detached and deeply frozen without freezing the caller', () => {
  const input = mutable(collection()), captured = captureHostVoiceDeclaration(input), before = canonical(captured);
  assert(Object.isFrozen(captured)); assert(Object.isFrozen(captured.identity)); assert(Object.isFrozen(captured.entries));
  assert(Object.isFrozen(captured.entries[0]!.asset)); assert(Object.isFrozen(captured.current));
  input.generation++; input.entries[0]!.asset.design.text = 'changed'; input.current = { state: 'UNSELECTED' };
  assert.equal(canonical(captured), before); assert.equal(Object.isFrozen(input), false);
  assert.equal(view(appendHostVoiceDeclaration(captured, owner, blank)).collectionSha256, captured.collectionSha256);
});

test('malformed snapshots, accessors, proxies, missing owner and exact identity conflicts refuse without fallback', () => {
  let invoked = 0;
  const getter = Object.defineProperty(mutable(collection()), 'generation', { enumerable: true, get() { invoked++; return 7; } });
  const proxy = new Proxy(collection(), { ownKeys() { invoked++; return []; }, get() { invoked++; return undefined; } });
  for (const input of [undefined, null, getter, proxy, { ...collection(), verified: true },
    { ...collection(), current: { state: 'HOST_DECLARED_SELECTED', choiceReceiptSha256: 'f'.repeat(64), asset: { assetId: 'missing', revision: 1, digest: 'a'.repeat(64) } } }])
    assert.throws(() => projectHostVoiceDeclaration(input as HostVoiceCollection, owner, blank));
  assert.equal(invoked, 0);
  for (const key of ['tenantId', 'subjectId', 'personaId'] as const)
    assert.throws(() => projectHostVoiceDeclaration(collection(), { ...owner, [key]: owner[key] + '-other' }, blank));
  assert.throws(() => projectHostVoiceDeclaration(collection(), null as unknown as Scope, blank));
});

test('extension composition is refused without modifying the old subject projector or any existing payload', () => {
  const subjectInput = { binding: owner, sourceScope: owner, asOf: 100, previousAsOf: null,
    serviceGeneration: null, language: 'zh', sources: [], self: { name: { state: 'undecided' }, pronoun: { state: 'undecided' },
      gender: { state: 'undecided' }, appearance: { state: 'undecided' }, voice: { state: 'undecided' } },
    body: { declaration: null, ownerObservation: null }, state: null } as const;
  const old = projectSubjectContext(subjectInput, blank).memory, before = old.payload;
  assert.throws(() => projectHostVoiceDeclaration(collection(), owner, old));
  assert.equal(old.payload, before);
  assert.deepEqual(JSON.parse(before).subjectContext.self.choices.voice, { state: 'undecided' });
  const extended = projectHostVoiceDeclaration(collection(), owner, blank);
  assert.throws(() => projectSubjectContext(subjectInput, extended));
  assert.throws(() => projectHostVoiceDeclaration(collection(), owner, extended));
  assert.throws(() => projectHostVoiceDeclaration(collection(), owner,
    { payload: JSON.stringify({ ...JSON.parse(blank.payload), unknownExtension: {} }), nonempty: true }));
  const { hostVoice, ...retained } = JSON.parse(extended.payload);
  assert.deepEqual(retained, JSON.parse(blank.payload)); assert.equal(hostVoice.current.state, 'HOST_DECLARED_SELECTED');
});

test('the total UTF-8 budget includes the original payload and entire declaration with no truncation', () => {
  const input = collection();
  const summary = { ref: { id: 'synthetic-memory', revision: 1 }, kind: 'claim', basis: 'self_report',
    statement: '', validFrom: null, validTo: null };
  const slots = Object.fromEntries(Object.keys(emptySlots()).map(role => [role, { ...summary }]));
  const base = { ...JSON.parse(blank.payload), slots };
  const overhead = Buffer.byteLength(projectHostVoiceDeclaration(input, owner,
    { payload: JSON.stringify(base), nonempty: true }).payload, 'utf8');
  let remaining = PUBLISHED_MEMORY_CONTEXT_MAX_BYTES - overhead;
  const entries = Object.values(slots);
  entries.forEach((entry, index) => {
    const bytes = Math.floor(remaining / (entries.length - index));
    entry.statement = '界'.repeat(Math.floor(bytes / 3)) + 'x'.repeat(bytes % 3); remaining -= bytes;
  });
  const atLimit = { payload: JSON.stringify(base), nonempty: true };
  assert.equal(Buffer.byteLength(projectHostVoiceDeclaration(input, owner, atLimit).payload, 'utf8'), 32_768);
  entries[0]!.statement += 'x';
  assert.throws(() => projectHostVoiceDeclaration(input, owner, { payload: JSON.stringify(base), nonempty: true }), /MEMORY_LIMIT/);
});

function native(t: TestContext, learning = false) {
  const root = freshRoot(), authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-authority' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic', storageDomain: 'synthetic-vault',
    authority, keys: generateKeySet() }, 16);
  const store = vault.store, initial = store.ensureScope(WHO), scope = learning ? store.setLearningConsent(initial, true) : initial;
  const run = store.beginRun(scope), raw = scriptedRaw(), memory = admission();
  const service = createChatHttpService({ publicOrigin: 'https://localhost:43129', sender: { id: 'sender', displayName: 'Synthetic' },
    channel: { id: 'channel', displayName: 'Synthetic' } });
  const hosts: Array<{ close(): void }> = [];
  t.after(() => { for (const host of hosts) host.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  const config: PublishedMemoryLiveChoiceConfig = { vault, run, identity: WHO, service,
    route: { lease: 'synthetic-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: false, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true },
    raw: raw.raw, resources: new InteractionResources(new RequestBudget({ total: 16, hourly: 16, daily: 16 })), memory, timeoutMs: 5000 };
  return { config, scope, store, vault, raw, memory,
    open(patch: Partial<PublishedMemoryLiveChoiceConfig> = {}) {
      const host = createPublishedMemoryLiveChoiceHost({ ...config, ...patch }); hosts.push(host); return host;
    },
    anchored(input?: HostVoiceCollection, duringConstruction?: () => void) {
      const fingerprints: string[] = [], original = AnchoredVault.prototype.claim;
      let worker: ReturnType<typeof createAnchoredLiveChoiceWorker>;
      try {
        AnchoredVault.prototype.claim = function (...args: Parameters<AnchoredVault['claim']>) {
          fingerprints.push(args[1]); return Reflect.apply(original, this, args);
        };
        worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.raw, memory, limits: { total: 16, hourly: 16, daily: 16 } });
      } finally { AnchoredVault.prototype.claim = original; }
      // Deterministic exposed binding for recomputing the original fingerprint; no output capability.
      let binding!: LiveBinding;
      const fingerprintService: ChatHttpService = { handler() {}, owner: { issuePairingCode: () => ({ code: 'synthetic', validForMs: 1 }),
        revokeSessions() {}, close() {}, bindLive: options => {
          binding = Object.freeze({ run: options.run, routeLease: config.route.lease, serverEpoch: randomUUID(),
            roomEpoch: randomUUID(), senderId: config.route.senderId, channelId: config.route.channelId });
          return Object.freeze({ binding: () => binding, takeInput: () => null,
            offerPublicText: () => { throw new Error('NO_PUBLIC_OUTPUT'); }, receipt: () => null, fence() {}, close() {} });
        } } };
      const descriptor = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'receiptWallTime')!;
      let constructionHook = duringConstruction;
      try {
        if (constructionHook) Object.defineProperty(AnchoredVault.prototype, 'receiptWallTime', { ...descriptor, get() {
          const hook = constructionHook; constructionHook = undefined; hook?.(); return Reflect.apply(descriptor.get!, this, []);
        } });
        const host = createAnchoredPublishedMemoryLiveChoiceHost({ worker, run, identity: WHO, service: fingerprintService,
          route: { ...config.route, express: false }, contextGrant: config.contextGrant, timeoutMs: 5000,
          ...(input === undefined ? {} : { hostVoiceCollection: input }) });
        hosts.push(host); return { host, fingerprints, binding };
      } finally { Object.defineProperty(AnchoredVault.prototype, 'receiptWallTime', descriptor); }
    } };
}

test('actual native capture keeps legacy payload bytes when omitted and freezes explicit configuration', async t => {
  const f = native(t), legacy = f.open(); f.raw.answer(decision('REST'));
  assert.equal((await legacy.consider(legacy.select(emptySlots()))).kind, 'DECIDED');
  assert.equal(sentMemory(f.raw.calls[0]!.messages).payload, blank.payload); legacy.close();
  const next = native(t), input = mutable(collection()), expected = captureHostVoiceDeclaration(input), host = next.open({ hostVoiceCollection: input });
  input.generation++; input.identity.subjectId = 'changed'; input.entries.length = 0; input.current = { state: 'UNSELECTED' };
  next.raw.answer(decision('REST'));
  assert.equal((await host.consider(host.select(emptySlots()))).kind, 'DECIDED');
  assert.deepEqual(view(sentMemory(next.raw.calls[0]!.messages)), expected);
});

test('native host rejects malformed config, identity conflicts and accessor snapshots before any raw call', t => {
  const f = native(t); let reads = 0, stores = 0;
  const descriptor = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!;
  try {
    Object.defineProperty(AnchoredVault.prototype, 'store', { ...descriptor, get() { stores++; return Reflect.apply(descriptor.get!, this, []); } });
    for (const input of [undefined, null, { ...collection(), identity: { ...collection().identity, subjectId: 'other' } },
      Object.defineProperty(mutable(collection()), 'entries', { enumerable: true, get() { reads++; return []; } })])
      assert.throws(() => f.open({ hostVoiceCollection: input as HostVoiceCollection }), /INVALID_CONFIG/);
    assert.throws(() => createPublishedMemoryLiveChoiceHost(Object.defineProperty({ ...f.config }, 'hostVoiceCollection',
      { enumerable: true, get() { reads++; return collection(); } })), /INVALID_CONFIG/);
    assert.equal(reads, 0); assert.equal(stores, 0); assert.equal(f.raw.calls.length, 0);
  } finally { Object.defineProperty(AnchoredVault.prototype, 'store', descriptor); }
});

for (const state of ['UNSELECTED', 'DECLINED'] as const) for (const disclosure of ['NONE', 'BOUND_ROUTE'] as const)
test(`voice-only ${state} obeys disclosure ${disclosure}`, async t => {
  const f = native(t); let granted = 0;
  const service: ChatHttpService = { handler() {}, owner: { issuePairingCode: () => ({ code: 'synthetic', validForMs: 1 }),
    revokeSessions() {}, close() {}, bindLive(options) {
      const binding = Object.freeze({ run: options.run, routeLease: options.routeLease, serverEpoch: randomUUID(),
        roomEpoch: randomUUID(), senderId: 'sender', channelId: 'channel' });
      return Object.freeze({ binding: () => binding, takeInput: () => null, receipt: () => null, fence() {}, close() {},
        offerPublicText: () => {
          if (options.readCurrent(binding, 'OUTPUT').kind !== 'current') return { kind: 'NOT_SENT' as const, code: 'UNAVAILABLE' as const };
          granted++; return { kind: 'UNKNOWN' as const, serverEpoch: binding.serverEpoch, roomEpoch: binding.roomEpoch, operationId: randomUUID() };
        } });
    } } };
  const host = f.open({ service, hostVoiceCollection: { ...collection(state), entries: [] },
    contextGrant: { ...f.config.contextGrant, disclosure } }), selection = host.select(emptySlots());
  f.raw.answer(decision('ENTER')); assert.equal((await host.consider(selection)).kind, 'DECIDED');
  f.raw.answer(decision('PUBLIC_TEXT', 'Synthetic public text'));
  const result = await host.consider(selection); assert.equal(result.kind, 'DECIDED');
  if (result.kind === 'DECIDED') {
    if (disclosure === 'NONE') { assert.equal(granted, 0); assert.deepEqual(result.delivery, { kind: 'NOT_SENT', code: 'UNAVAILABLE' }); }
    else { assert.equal(granted, 1); assert.equal(result.delivery?.kind, 'UNKNOWN'); }
  }
});

test('anchored wrapper detaches before native receipt/recall composition can mutate caller data', async t => {
  const f = native(t), input = mutable(collection()), expected = captureHostVoiceDeclaration(input);
  const { host } = f.anchored(input, () => { input.identity.subjectId = 'changed'; input.entries.length = 0; });
  f.raw.answer(decision('REST')); assert.equal((await host.consider({ requestId: 'early-copy', selection: host.select(emptySlots()) })).kind, 'DECIDED');
  assert.deepEqual(view(sentMemory(f.raw.calls[0]!.messages)), expected);
});

for (const change of ['purge', 'consent', 'runtime', 'source'] as const) test(`voice capture inherits the original ${change} fence`, async t => {
  const f = native(t, change === 'runtime'), source = f.store.acceptEvent(f.scope, { source: 'synthetic', eventKey: 'one', evidence: {
    speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_SOURCE', occurredAt: null } });
  const ref = publish(f.store, f.scope, [source]);
  const host = f.open({ hostVoiceCollection: collection(), contextGrant: { ...f.config.contextGrant, refs: [ref] } });
  const selected = host.select({ ...emptySlots(), goal: ref }); f.raw.answer(decision('REST'));
  assert.equal((await host.consider(selected)).kind, 'DECIDED');
  if (change === 'purge') f.store.purge(f.scope);
  if (change === 'consent') f.store.setLearningConsent(f.scope, true);
  if (change === 'runtime') {
    const job = f.store.beginJob(f.scope, [source], 'training'), lease = f.store.claimLease(f.scope, job.id);
    const artifact = f.store.registerArtifact(f.scope, job.id, lease.token, { sha256: '0'.repeat(64), implementation: 'synthetic-only' });
    f.store.activateArtifact(f.scope, artifact.id);
  }
  if (change === 'source') f.store.revoke(f.scope, source);
  assert.equal((await host.consider(selected)).kind, 'NOT_STARTED'); assert.equal(f.raw.calls.length, 1);
});

test('actual capture refuses the entire oversized combination before raw delegation', async t => {
  const f = native(t), statement = '汉'.repeat(2600), source = f.store.acceptEvent(f.scope, { source: 'synthetic', eventKey: 'large', evidence: {
    speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'SYNTHETIC_LARGE_SOURCE', occurredAt: null } });
  const ref = publish(f.store, f.scope, [source], { kind: 'claim', basis: 'self_report', statement, validFrom: null, validTo: null });
  const summary = { ref, kind: 'claim', basis: 'self_report', statement, validFrom: null, validTo: null };
  const original = { payload: JSON.stringify({ ...JSON.parse(blank.payload), slots: {
    goal: summary, adoptedConclusion: summary, openQuestion: summary, nextStep: summary } }), nonempty: true };
  assert(Buffer.byteLength(original.payload, 'utf8') <= 32_768);
  assert.throws(() => projectHostVoiceDeclaration(collection(), f.scope, original), /MEMORY_LIMIT/);
  const host = f.open({ hostVoiceCollection: collection(), contextGrant: { ...f.config.contextGrant, refs: [ref] } });
  const result = await host.consider(host.select({ goal: ref, adoptedConclusion: ref, openQuestion: ref, nextStep: ref }));
  assert.equal(result.kind, 'NOT_STARTED'); assert.equal(f.raw.calls.length, 0);
});

test('anchored claim fingerprints contain complete voice metadata and preserve the omitted legacy fingerprint', async t => {
  for (const input of [undefined, collection(), { ...collection(), entries: [...collection().entries].reverse() }]) {
    const f = native(t), { host, fingerprints, binding } = f.anchored(input), requestId = 'synthetic-fingerprint';
    f.raw.answer(decision('REST')); assert.equal((await host.consider({ requestId, selection: host.select(emptySlots()) })).kind, 'DECIDED');
    const messages = JSON.parse(f.raw.calls.at(-1)!.messages) as { role: string; content: string }[];
    const choice = JSON.parse(messages.find(m => m.role === 'user')!.content);
    const payload = sentMemory(f.raw.calls.at(-1)!.messages).payload;
    const expected = sha(JSON.stringify({ version: 1, purpose: 'anchored-published-memory-no-output', run: f.config.run,
      identity: f.config.identity, route: { ...f.config.route, express: false }, binding, mode: choice.mode,
      contextGrant: { ...f.config.contextGrant, disclosure: 'NONE' }, publishedMemory: payload,
      limits: { total: 16, hourly: 16, daily: 16 }, timeoutMs: 5000 }));
    assert.equal(fingerprints[0], 'anchored-published-memory-no-output-v1:' + expected);
    if (input === undefined) assert.equal(payload, blank.payload);
    else assert.equal(view({ payload, nonempty: true }).collectionSha256, sha(canonical(inspectVoiceAssetCollection(input).collection)));
    host.close();
  }
});

test('launcher refuses invalid collection and identity before opening storage or taking the raw holder', async t => {
  const root = freshRoot(), raw = scriptedRaw(), memory = admission(); t.after(() => memory.close());
  const base = configFor({ root, keys: generateKeySet(), mode: 'create', scopeId: null, port: 43129, raw: raw.raw, memory });
  let reads = 0;
  for (const input of [undefined, null, { ...collection(), identity: { ...collection().identity, tenantId: 'other' } },
    Object.defineProperty(mutable(collection()), 'generation', { enumerable: true, get() { reads++; return 1; } })])
    await assert.rejects(launchTextInstance({ ...base, hostVoiceCollection: input as HostVoiceCollection }), /INVALID_CONFIG/);
  assert.equal(reads, 0); assert.equal(existsSync(base.vault.directory), false); assert.equal(existsSync(base.authority.directory), false);
  assert.equal(raw.calls.length, 0);
});

test('launcher fixes the caller snapshot before its first await and passes it through the real anchored host', async t => {
  const root = freshRoot(), raw = scriptedRaw(), memory = admission(); t.after(() => memory.close()); provision(root);
  const input = mutable(collection()), expected = captureHostVoiceDeclaration(input);
  const config: TextInstanceConfig = { ...configFor({ root, keys: generateKeySet(), mode: 'create', scopeId: null,
    port: await freePort(), raw: raw.raw, memory }), hostVoiceCollection: input };
  let windowReads = 0, futureWindow = false;
  const originalWindow = MemoryStore.prototype.receiptSourceWindow;
  let instance: Awaited<ReturnType<typeof launchTextInstance>>;
  try {
    MemoryStore.prototype.receiptSourceWindow = function (...args: Parameters<MemoryStore['receiptSourceWindow']>) {
      windowReads++;
      const observed = Reflect.apply(originalWindow, this, args) as ReturnType<MemoryStore['receiptSourceWindow']>;
      return futureWindow ? Object.freeze({ ...observed, asOf: Number.MAX_SAFE_INTEGER }) : observed;
    };
    const pending = launcher(t)(config);
    input.identity.subjectId = 'changed'; input.generation++; input.entries.length = 0; input.current = { state: 'UNSELECTED' };
    instance = await pending;
  } finally { MemoryStore.prototype.receiptSourceWindow = originalWindow; }
  raw.answer(decision('REST'));
  assert.equal((await instance.consider({ requestId: 'voice', selection: instance.select(emptySlots()) })).kind, 'DECIDED');
  assert.deepEqual(view(sentMemory(raw.calls[0]!.messages)), expected);
  raw.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'enter', selection: instance.select(emptySlots()) })).kind, 'DECIDED');
  windowReads = 0; raw.answer(JSON.stringify({ version: 1, option: 'SILENT' }));
  assert.equal((await instance.considerSeven({ requestId: 'voice-seven', selection: instance.select(emptySlots()) })).kind, 'SELECTED');
  assert(windowReads > 0, 'voice-only seven capture must use the original source-window clock gate');
  futureWindow = true;
  const before = raw.calls.length;
  assert.equal((await instance.considerSeven({ requestId: 'future-window', selection: instance.select(emptySlots()) })).kind, 'NOT_STARTED');
  assert.equal(raw.calls.length, before);
  await instance.close();
});
