import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { existsSync, mkdirSync } from 'node:fs';
import { createServer } from 'node:net';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { captureHostVoiceDeclaration } from '../src/subject-context-projection.ts';
import { prepareInboxQuoteReplacement } from '../src/text-instance-inbox-quote-replacement.ts';
import type { InboxQuoteReplacementConfig } from '../src/text-instance-inbox-quote-replacement.ts';
import type { InboxQuoteSelection } from '../src/text-instance-inbox-quote.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { createTextInstanceOperator, TextInstanceOperatorError } from '../src/text-instance-operator.ts';
import type { TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
import { voiceAssetDigest } from '../src/voice-asset-contract.ts';
import type { HostVoiceCollection, SyntheticVoiceAsset } from '../src/voice-asset-contract.ts';
import { disk, launchConfig, login, operatorConfig, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { admission, decision, emptySlots, freePort, provision, tempRoot, until, WHO } from './fixtures/text-instance-launcher-child.ts';

function voice(count = 1, state: HostVoiceCollection['current']['state'] = 'HOST_DECLARED_SELECTED'): HostVoiceCollection {
  const entries = Array.from({ length: count }, (_, index) => {
    const body: Omit<SyntheticVoiceAsset, 'digest'> = {
      version: 'SyntheticVoiceAsset/0.1', assetId: 'synthetic-media-' + index, revision: 1,
      provenance: 'TEXT_DESIGNED_SYNTHETIC', design: { text: 'Invented voice declaration, no audio or execution.',
        model: { modelId: 'synthetic/design', revision: 'a'.repeat(40), manifestSha256: 'b'.repeat(64) } },
      referenceAudioSha256: 'c'.repeat(64),
      synthesisModel: { modelId: 'synthetic/synthesis', revision: 'd'.repeat(40), manifestSha256: 'e'.repeat(64) },
    };
    return { role: index % 2 === 0 ? 'CANDIDATE' as const : 'REFERENCE' as const,
      asset: { ...body, digest: voiceAssetDigest(body) } };
  });
  const selected = entries.at(-1)?.asset;
  assert(state !== 'HOST_DECLARED_SELECTED' || selected);
  return { version: 'HostVoiceCollection/0.1',
    identity: { tenantId: WHO.tenantId, subjectId: WHO.subjectId, personaId: WHO.personaId }, generation: 7, entries,
    current: state === 'UNSELECTED' ? { state } : state === 'DECLINED' ? { state, choiceReceiptSha256: 'f'.repeat(64) }
      : { state, choiceReceiptSha256: 'f'.repeat(64),
        asset: { assetId: selected!.assetId, revision: selected!.revision, digest: selected!.digest } } };
}

function imageCapability() {
  const calls = { process: 0, authorize: 0 }, generation = new AbortController();
  const image: NonNullable<TextInstanceOperatorLaunchConfig['image']> = {
    worker: { id: 'synthetic-media-worker', model: { id: 'synthetic/image', version: '1' }, generation: generation.signal,
      process() { calls.process++; throw new Error('IMAGE_PROCESS_MUST_NOT_RUN'); } },
    authorize() { calls.authorize++; throw new Error('IMAGE_AUTHORIZE_MUST_NOT_RUN'); },
  };
  return { image, calls, generation };
}

function lab(t: TestContext, provisioned = true) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), hosts: TextInstance[] = [];
  const requests: Array<Array<{ role: string; content: string }>> = [];
  const endpoint = 'http://127.0.0.1:1/v1/chat/completions';
  const operator = createTextInstanceOperator(operatorConfig(endpoint), {
    fetch: (async (url, init) => {
      assert.equal(String(url), endpoint);
      requests.push((JSON.parse(String(init?.body)) as { messages: Array<{ role: string; content: string }> }).messages);
      return new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: decision('REST') },
        finish_reason: 'stop' }] }), { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch,
  });
  if (provisioned) { provision(root); mkdirSync(join(root, 'inbox'), { mode: 0o700 }); }
  t.diagnostic('new synthetic fixture retained: ' + root);
  t.after(async () => { for (const host of hosts) await host.close(); memory.close(); });
  async function config(scopeId: string | null = null): Promise<InboxQuoteReplacementConfig> {
    // This existing fixture never supplies image capabilities.
    return launchConfig(root, keys, await freePort(), memory, scopeId) as InboxQuoteReplacementConfig;
  }
  async function open(config: TextInstanceOperatorLaunchConfig) {
    const host = await operator.launch(config); hosts.push(host); return host;
  }
  async function readVoice(host: TextInstance) {
    const result = await host.consider({ requestId: randomUUID(), selection: host.select(emptySlots()) });
    assert.equal(result.kind, 'DECIDED');
    await until(() => !host.snapshot().live.actualPending);
    const message = requests.at(-1)!.find(value => value.role === 'user'
      && JSON.parse(value.content).purpose === 'published-working-memory-for-live-choice');
    assert(message); return JSON.parse(message.content).hostVoice;
  }
  return { root, memory, operator, hosts, requests, config, open, readVoice };
}

async function portAvailable(port: number) {
  const server = createServer();
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(port, '127.0.0.1', resolve); });
  await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
}

test('operator media: real launch preserves image worker identity and the voice snapshot together', async t => {
  const x = lab(t), other = lab(t, false), capability = imageCapability();
  const input = voice(), expected = captureHostVoiceDeclaration(input);
  const config = { ...await x.config(), image: capability.image, hostVoiceCollection: input };
  const launching = x.open(config);
  Object.assign(input, { generation: 99, entries: [], current: { state: 'DECLINED', choiceReceiptSha256: '1'.repeat(64) } });
  const host = await launching;
  assert.equal(x.requests.length, 0); assert.deepEqual(capability.calls, { process: 0, authorize: 0 });
  assert.deepEqual(await x.readVoice(host), expected);
  mkdirSync(join(other.root, 'inbox'), { mode: 0o700 });
  const competing = { ...await other.config(), image: capability.image, hostVoiceCollection: voice(0, 'UNSELECTED') };
  await assert.rejects(other.open(competing), { code: 'RAW_HELD' });
  assert.equal(existsSync(competing.vault.directory), false); assert.equal(existsSync(competing.authority.directory), false);
  await portAvailable(competing.tls.port);
  assert.deepEqual(capability.calls, { process: 0, authorize: 0 }); assert.equal(other.requests.length, 0);
});

test('operator media: invalid field values reach native validation with no storage, listener or callback effects', async t => {
  const x = lab(t, false), base = await x.config(), capability = imageCapability();
  let checks = 0, reads = 0;
  const memory = { ...x.memory, check() { checks++; throw new Error('MEMORY_MUST_NOT_RUN'); } };
  const getterVoice = Object.defineProperty(voice(), 'entries', { enumerable: true, get() { reads++; return []; } });
  const getterImage = Object.defineProperty({ ...capability.image }, 'worker', { enumerable: true, get() { reads++; return capability.image.worker; } });
  const aborted = imageCapability(); aborted.generation.abort();
  const patches = [
    { image: undefined }, { image: null }, { image: getterImage }, { image: aborted.image },
    { image: { ...capability.image, worker: { ...capability.image.worker, process: 1 } } },
    { image: { ...capability.image, worker: { ...capability.image.worker, generation: {} } } },
    { image: { ...capability.image, authorize: undefined } },
    { hostVoiceCollection: undefined }, { hostVoiceCollection: null }, { hostVoiceCollection: getterVoice },
    { hostVoiceCollection: voice(17) },
    { hostVoiceCollection: { ...voice(), identity: { ...voice().identity, tenantId: 'wrong-owner' } } },
  ];
  for (const patch of patches) {
    await assert.rejects(x.open({ ...base, memory, ...patch } as TextInstanceOperatorLaunchConfig), { code: 'INVALID_CONFIG' });
    assert.equal(existsSync(base.vault.directory), false); assert.equal(existsSync(base.authority.directory), false);
  }
  for (const key of ['image', 'hostVoiceCollection']) {
    const config = Object.defineProperty({ ...base, memory }, key, { enumerable: true, get() { reads++; throw new Error('GETTER'); } });
    await assert.rejects(x.open(config), TextInstanceOperatorError);
  }
  assert.deepEqual({ checks, reads, requests: x.requests.length, ...capability.calls }, { checks: 0, reads: 0, requests: 0, process: 0, authorize: 0 });
  assert.deepEqual(aborted.calls, { process: 0, authorize: 0 }); await portAvailable(base.tls.port);
});

async function replacementLab(t: TestContext) {
  const x = lab(t), base = await x.config();
  const quotation = { ...base.quotation, speakerId: base.contact.sender.id };
  const seed = await x.open({ ...base, quotation }), scopeId = seed.descriptor.scopeId;
  const inbox = seed.inbox!, client = tlsClient(t, base.tls.port);
  const session = await login(client, () => seed.issuePairingCode());
  async function letter(exactText: string): Promise<InboxQuoteSelection> {
    const sent = await receive(client, session, exactText);
    const received = inbox.received().find(row => row.reference.clientMessageId === sent.body.clientMessageId)!;
    const receipt = inbox.save(received.reference).receipt;
    return { identity: receipt.identity,
      original: { journalId: base.inbox!.journalId, key: receipt.key, commitSequence: receipt.commitSequence },
      range: { unit: 'UTF8_BYTES', startInclusive: 0, endExclusive: Buffer.byteLength(exactText) }, exactText };
  }
  const old = await letter('synthetic previous quote'), candidate = await letter('synthetic replacement quote');
  const seen = inbox.previewQuote(old); assert.equal(seen.status, 'MATCH_AT_THIS_READ');
  const admitted = seen.admit(); assert.equal(admitted.status, 'ADMITTED_AFTER_MATCH_AT_READ');
  const published = admitted.approveQuote(); assert.equal(published.status, 'APPROVED_AFTER_MATCH_AT_READ');
  const locator = { identity: old.identity, original: old.original, range: old.range, sourceRef: admitted.sourceRef };
  await seed.close();
  const opened: TextInstance[] = [], configs: TextInstanceOperatorLaunchConfig[] = [];
  const operator = { binding: x.operator.binding, async launch(config: TextInstanceOperatorLaunchConfig) {
    configs.push(config); const host = await x.open(config); opened.push(host); return host;
  } };
  const config = { ...await x.config(scopeId), quotation };
  return { ...x, operator, opened, configs, locator, candidate, config };
}

function deeplyFrozen(value: unknown): void {
  if (value === null || typeof value !== 'object') return;
  assert(Object.isFrozen(value));
  for (const child of Object.values(value)) deeplyFrozen(child);
}

for (const [count, state] of [[0, 'UNSELECTED'], [0, 'DECLINED'], [16, 'HOST_DECLARED_SELECTED']] as const) {
  test('replacement media: real reopen preserves frozen voice ' + state + ' with ' + count + ' entries', async t => {
    const x = await replacementLab(t), input = voice(count, state), expected = captureHostVoiceDeclaration(input);
    const config = { ...x.config, hostVoiceCollection: input };
    const flow = await prepareInboxQuoteReplacement(x.operator, config, x.locator, x.candidate);
    t.after(() => flow.close());
    assert.equal(flow.snapshot().next, 'WITHDRAW_OLD'); assert.equal(x.opened.length, 1);
    const fixed = x.configs[0]!;
    deeplyFrozen(fixed.hostVoiceCollection); deeplyFrozen(fixed.choice.refs);
    assert(Object.isFrozen(fixed)); assert.notEqual(fixed.hostVoiceCollection, input);
    assert.equal(fixed.memory, config.memory); assert.equal(fixed.vault.keys.storageDEK, config.vault.keys.storageDEK);
    assert.equal(fixed.vault.keys.ingressKey, config.vault.keys.ingressKey);
    if (count) {
      const model = fixed.hostVoiceCollection!.entries[0]!.asset.design.model;
      assert.equal(model.modelId, 'synthetic/design'); assert(Object.isFrozen(model));
      Object.assign(input.entries[0]!.asset.design.model, { modelId: 'changed-after-pin' });
    }
    Object.assign(input, { generation: 88, entries: [], current: { state: 'UNSELECTED' } });
    assert.deepEqual(await x.readVoice(x.opened[0]!), expected);
    assert.equal(flow.withdrawOld().withdrawal, 'CONFIRMED');
    assert.equal((await flow.admitNew()).admission, 'CONFIRMED');
    assert.equal(x.opened.length, 2); assert.equal(x.configs[1], fixed);
    assert.deepEqual(await x.readVoice(x.opened[1]!), expected);
    assert.equal(flow.approveNew().approval, 'CONFIRMED');
    assert.equal(x.requests.length, 2);
    await flow.close(); assert.equal(x.opened.every(host => host.snapshot().state === 'CLOSED'), true);
  });
}

test('replacement media: exact array limits, descriptors and depth still reject before any open or write', async t => {
  const x = await replacementLab(t), before = disk(x.root);
  let reads = 0;
  const changes: Array<[string, (config: InboxQuoteReplacementConfig) => void]> = [
    ['17 voice entries', config => Object.assign(config, { hostVoiceCollection: voice(17) })],
    ['5 choice refs', config => Object.assign(config.choice, { refs: Array.from({ length: 5 }, () => ({ id: 'unused', revision: 1 })) })],
    ['array elsewhere', config => Object.assign(config.quotation, { unexpected: [] })],
    ['lookalike path', config => Object.assign(config, { 'hostVoiceCollection/entries': [] })],
    ['sparse entries', config => Object.assign(config.hostVoiceCollection!, { entries: Array(1) })],
    ['extra array key', config => Object.assign(config.hostVoiceCollection!.entries, { extra: 1 })],
    ['symbol', config => Object.defineProperty(config.hostVoiceCollection!.entries[0]!, Symbol('extra'), { value: 1, enumerable: true })],
    ['hidden field', config => Object.defineProperty(config.hostVoiceCollection!, 'generation', { value: 7, enumerable: false })],
    ['entries getter', config => Object.defineProperty(config.hostVoiceCollection!, 'entries',
      { enumerable: true, get() { reads++; return []; } })],
    ['array getter', config => Object.defineProperty(config.hostVoiceCollection!.entries, '0',
      { enumerable: true, get() { reads++; return voice().entries[0]; } })],
    ['nested getter', config => Object.defineProperty(config.hostVoiceCollection!.entries[0]!.asset.design.model, 'modelId',
      { enumerable: true, get() { reads++; return 'synthetic/design'; } })],
    ['callback', config => Object.assign(config.hostVoiceCollection!.entries[0]!.asset.design, { text() { reads++; } })],
    ['native object', config => Object.assign(config.hostVoiceCollection!.entries[0]!.asset.design, { model: new AbortController().signal })],
    ['object at depth seven', config => Object.assign(config.hostVoiceCollection!.entries[0]!.asset.design.model, { revision: {} })],
    ['proxy', config => Object.assign(config, { hostVoiceCollection: new Proxy(voice(), {
      get() { reads++; throw new Error('GET'); }, ownKeys() { reads++; throw new Error('KEYS'); },
      getPrototypeOf() { reads++; throw new Error('PROTOTYPE'); },
      getOwnPropertyDescriptor() { reads++; throw new Error('DESCRIPTOR'); },
    }) })],
  ];
  for (const [label, change] of changes) {
    const config = { ...x.config, quotation: { ...x.config.quotation }, choice: { ...x.config.choice, refs: [] }, hostVoiceCollection: voice() };
    change(config);
    await assert.rejects(prepareInboxQuoteReplacement(x.operator, config, x.locator, x.candidate),
      { name: 'TypeError', message: 'ORIGINAL_OPEN_CONFIG_REQUIRED' }, label);
    assert.equal(x.configs.length, 0, label); assert.deepEqual(disk(x.root), before, label);
  }
  assert.equal(reads, 0); assert.equal(x.requests.length, 0); assert.equal(x.opened.length, 0);
  await portAvailable(x.config.tls.port);
});

test('replacement media: native voice validation still refuses invalid declarations without quotation writes', async t => {
  const x = await replacementLab(t), before = disk(x.root);
  const invalid: unknown[] = [
    undefined, null,
    { ...voice(), identity: { ...voice().identity, subjectId: 'other-subject' } },
    { ...voice(), extra: true },
    { ...voice(), entries: [{ ...voice().entries[0]!, asset: { ...voice().entries[0]!.asset, digest: '0'.repeat(64) } }] },
  ];
  for (const value of invalid) {
    const config = { ...x.config, hostVoiceCollection: value } as InboxQuoteReplacementConfig;
    const flow = await prepareInboxQuoteReplacement(x.operator, config, x.locator, x.candidate);
    try {
      assert.deepEqual([flow.snapshot().reason, flow.snapshot().withdrawal, flow.snapshot().admission, flow.snapshot().approval],
        ['OPEN_FAILED', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED', 'NOT_ATTEMPTED']);
      assert.equal(x.opened.length, 0); assert.deepEqual(disk(x.root), before);
    } finally { await flow.close(); }
  }
  assert.equal(x.configs.length, invalid.length); assert.equal(x.requests.length, 0);
  await portAvailable(x.config.tls.port);
});

test('replacement media: own image is explicitly unsupported even when undefined or an unread getter', async t => {
  const x = await replacementLab(t), before = disk(x.root), capability = imageCapability();
  let reads = 0;
  for (const image of [capability.image, undefined, null, {}]) {
    const config = { ...x.config, image } as unknown as InboxQuoteReplacementConfig;
    await assert.rejects(prepareInboxQuoteReplacement(x.operator, config, x.locator, x.candidate),
      { name: 'TypeError', message: 'ORIGINAL_OPEN_CONFIG_REQUIRED' });
  }
  for (const enumerable of [false, true]) {
    const config = Object.defineProperty({ ...x.config }, 'image',
      { enumerable, get() { reads++; return capability.image; } });
    await assert.rejects(prepareInboxQuoteReplacement(x.operator, config, x.locator, x.candidate),
      { name: 'TypeError', message: 'ORIGINAL_OPEN_CONFIG_REQUIRED' });
  }
  assert.deepEqual({ reads, opens: x.configs.length, requests: x.requests.length, ...capability.calls },
    { reads: 0, opens: 0, requests: 0, process: 0, authorize: 0 });
  assert.deepEqual(disk(x.root), before); await portAvailable(x.config.tls.port);

  type PublicConfig = Parameters<typeof prepareInboxQuoteReplacement>[1];
  const supported: PublicConfig = { ...x.config, hostVoiceCollection: voice(0, 'UNSELECTED') };
  // @ts-expect-error Replacement must not promise image capability support.
  const unsupported: PublicConfig = { ...x.config, image: capability.image };
  // @ts-expect-error exactOptionalPropertyTypes also excludes an own undefined image.
  const unsupportedUndefined: PublicConfig = { ...x.config, image: undefined };
  void supported; void unsupported; void unsupportedUndefined;
});
