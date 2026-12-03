import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { SourceRef } from '../src/contracts.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionV4 } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { bindCognitiveCycleHttpBudget, captureCognitiveCycleSetupConfig } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig, CognitiveCycleSetupConfig, CognitiveEvaluationContext,
  CognitiveSelfFactory, CognitiveSelfFactoryInput } from '../src/cognitive-cycle-runtime.ts';
import { createNativeCognitiveSelf } from '../src/native-cognitive-self.ts';
import type { NativeChoiceInput } from '../src/native-cognitive-self.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createTextInstanceOperatorWithDiagnostics } from '../src/text-instance-operator.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { publish } from './retrieval-fixtures.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until, WHO } from './fixtures/text-instance-launcher-child.ts';
import { login, operatorConfig, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

// Synthetic original Store/launcher/HTTP/TLS mechanics only, not real-model or device acceptance.
const wire = (option: DecisionOption, payloads: DecisionV4['payloads'] = {}) => JSON.stringify({ version: 4,
  z: Object.fromEntries(DECISION_OPTIONS.map(item => [item, item === option ? 4 : -4])), payloads });
const setup = (selfFactory: CognitiveSelfFactory): CognitiveCycleSetupConfig => ({ selfFactory,
  context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
    tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
  decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 7, read: () => ({ initiative: false,
    modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }) },
  diagnostics: { maxBytes: 131072 },
});
const grant = (refs: readonly SourceRef[], disclosure: 'NONE' | 'BOUND_ROUTE' = 'NONE') => ({
  purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const, refs, read: true as const, choiceUse: true as const, disclosure,
});
const code = (expected: string) => (error: unknown) => (error as { code?: unknown }).code === expected;

function nativeProbe() {
  const inputs: CognitiveSelfFactoryInput[] = [], adapters: ReturnType<typeof createNativeCognitiveSelf>[] = [];
  const choices = new Map<string, NativeChoiceInput>();
  const factory: CognitiveSelfFactory = input => {
    inputs.push(input);
    assert(Object.isFrozen(input) && Object.isFrozen(input.run) && Object.isFrozen(input.identity));
    assert(Object.isFrozen(input.grantedRefs) && Object.isFrozen(input.dependencyRefs));
    const adapter = createNativeCognitiveSelf({ vault: input.vault, run: input.run, identity: input.identity,
      choices: input.grantedRefs.flatMap(ref => choices.has(ref.id) ? [choices.get(ref.id)!] : []) });
    adapters.push(adapter);
    return { self: adapter.self, dependencyRefs: adapter.self().sourceRefs };
  };
  function name(value: string): SourceRef {
    const input = inputs.at(-1)!;
    const store = input.vault.store, scope = store.scope(input.run.id);
    const parent = store.acceptEvent(scope, { source: 'synthetic-assembly-choice', eventKey: value,
      evidence: { speakerId: input.identity.subjectId, speakerRole: 'subject', mode: 'self_report',
        selectedText: 'Synthetic explicit choice record.', occurredAt: 100_000 } });
    const ref = publish(store, scope, [parent], { kind: 'claim', basis: 'self_report',
      statement: 'Synthetic explicit choice, not a prose-to-identity inference.', validFrom: null, validTo: null });
    choices.set(ref.id, { attribute: 'name', choice: { state: 'chosen', value, chosenAt: 100_000, ref }, memoryRef: ref });
    return ref;
  }
  return { factory, inputs, adapters, name };
}

async function nativeLauncher(t: TestContext, factory: CognitiveSelfFactory) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), script = scriptedRaw();
  provision(root); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const instances: TextInstance[] = [];
  t.after(async () => { for (const instance of instances) await instance.close(); memory.close(); });
  async function launch(scopeId: string | null = null, refs: SourceRef[] = []) {
    const config = configFor({ root, keys, memory, raw: script.raw, port: await freePort(), scopeId,
      mode: scopeId === null ? 'create' : 'open', refs });
    const instance = await launchTextInstance({ ...config, cognitiveCycle: setup(factory) });
    instances.push(instance); return instance;
  }
  async function enter(instance: TextInstance, requestId = 'enter') {
    const selection = instance.select(emptySlots()); script.answer(decision('ENTER'));
    assert.equal((await instance.consider({ requestId, selection })).kind, 'DECIDED');
    await until(() => !instance.snapshot().live.actualPending); return selection;
  }
  return { root, script, launch, enter };
}

test('setup capture and HTTP budget binding pin but never invoke the trusted factory', () => {
  let calls = 0;
  const factory: CognitiveSelfFactory = () => { calls++; throw new Error('CONSTRUCTION_ONLY'); };
  const original = setup(factory), captured = captureCognitiveCycleSetupConfig(original);
  const http = { ...operatorConfig('http://127.0.0.1:1/synthetic').http, maxRequestBytes: 65536 };
  const bound = bindCognitiveCycleHttpBudget(original, http);
  assert.equal(calls, 0); assert.equal(captured.selfFactory, factory); assert.equal(bound.selfFactory, factory);
  assert.equal('self' in captured, false); assert(Object.isFrozen(captured.context));
  assert(bound.context.maxMessageBytes > original.context.maxMessageBytes);
  for (const malformed of [{ ...original, self: () => null }, { ...original, selfFactory: undefined },
    { ...original, evaluationDisclosure: 'USE_EXISTING_BOUND_ROUTE' },
    { ...original, get selfFactory() { throw new Error('GETTER_MUST_NOT_RUN'); } }]) {
    assert.throws(() => captureCognitiveCycleSetupConfig(malformed as unknown as CognitiveCycleSetupConfig),
      error => (error as Error).message !== 'GETTER_MUST_NOT_RUN');
  }
  assert.equal(calls, 0);
});

test('original create/open run and grant replacement bind native Self records to actual V4 messages', async t => {
  const probe = nativeProbe(), f = await nativeLauncher(t, probe.factory), instance = await f.launch();
  assert.equal(probe.inputs.length, 1); assert.equal('vault' in instance, false); assert.equal('run' in instance, false);
  const initial = probe.adapters[0]!.self(); assert.equal(initial.sourceRefs.length, 0);
  assert(initial.unknowns.some(item => item.target === 'inference'));
  assert(initial.unknowns.some(item => item.target === 'speech.output'));
  const oldSelection = await f.enter(instance), ref = probe.name('Rowan');
  instance.replaceContextGrant(grant([ref]));
  assert.equal(probe.inputs.length, 2); assert.deepEqual(probe.inputs[1]!.run, probe.inputs[0]!.run);
  assert.equal(probe.inputs[1]!.vault, probe.inputs[0]!.vault);
  assert(probe.inputs[1]!.dependencyRefs.length > 1);
  assert.equal((await instance.considerCognitive({ requestId: 'retired-selection', selection: oldSelection })).kind, 'NOT_STARTED');
  assert.equal(f.script.calls.length, 1);
  const selection = instance.select(emptySlots()); f.script.answer(wire('THINK', { THINK: { note: 'OLD_GRANT_PRIVATE_NOTE' } }));
  const thought = await instance.considerCognitive({ requestId: 'native-self', selection });
  assert.equal(thought.kind, 'SELECTED'); assert.equal(thought.option, 'THINK');
  assert.match(f.script.calls.at(-1)!.messages, /Rowan/);
  instance.replaceContextGrant(grant([ref]));
  f.script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'new-grant', selection: instance.select(emptySlots()) })).kind, 'SELECTED');
  assert(!f.script.calls.at(-1)!.messages.includes('OLD_GRANT_PRIVATE_NOTE'));
  const priorRun = probe.inputs.at(-1)!.run, priorAdapter = probe.adapters.at(-1)!;
  const scopeId = instance.descriptor.scopeId; await instance.close();
  const reopened = await f.launch(scopeId, [ref]);
  assert.notDeepEqual(probe.inputs.at(-1)!.run, priorRun);
  assert.notEqual(probe.inputs.at(-1)!.vault, probe.inputs[0]!.vault);
  assert.throws(() => priorAdapter.self());
  const reopenedSelection = await f.enter(reopened, 'reopen-enter'); f.script.answer(wire('SILENT'));
  assert.equal((await reopened.considerCognitive({ requestId: 'reopen-self', selection: reopenedSelection })).kind, 'SELECTED');
  assert.match(f.script.calls.at(-1)!.messages, /Rowan/);
});

test('a factory dependency outside the original grant refuses replacement and preserves the old binding', async t => {
  const probe = nativeProbe(); let escape = false;
  const f = await nativeLauncher(t, input => {
    const binding = probe.factory(input);
    return escape ? { ...binding, dependencyRefs: [{ id: 'ungranted-synthetic-source', revision: 1 }] } : binding;
  });
  const instance = await f.launch(), oldRef = probe.name('Rowan');
  instance.replaceContextGrant(grant([oldRef])); const selection = await f.enter(instance);
  const newRef = probe.name('Willow'); escape = true;
  assert.throws(() => instance.replaceContextGrant(grant([newRef])), code('GRANT_REFUSED'));
  f.script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'old-binding-still-current', selection })).kind, 'SELECTED');
  assert.match(f.script.calls.at(-1)!.messages, /Rowan/); assert(!f.script.calls.at(-1)!.messages.includes('Willow'));
  assert.throws(() => instance.select({ ...emptySlots(), goal: newRef }), code('SELECTION_REFUSED'));
});

test('a self return outside its declared dependencies cannot borrow the wider native grant', async t => {
  const probe = nativeProbe(), f = await nativeLauncher(t, input => ({ ...probe.factory(input), dependencyRefs: [] }));
  const instance = await f.launch(), ref = probe.name('Rowan'); instance.replaceContextGrant(grant([ref]));
  const selection = await f.enter(instance);
  const result = await instance.considerCognitive({ requestId: 'undeclared-self-ref', selection });
  assert.notEqual(result.kind, 'SELECTED'); assert.equal(f.script.calls.length, 1);
});

test('Store clock callback cannot replace the already checked Self snapshot with another granted source', async t => {
  const root = tempRoot(); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  let mutate: (() => void) | undefined, mutations = 0;
  const wall = createManualLiveChoiceClock(100_000, () => mutate?.()), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'assembly-authority', custodyDomain: 'assembly-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'assembly-vault', identity: 'assembly-instance',
    storageDomain: 'assembly-payload', authority, keys: generateKeySet() }, 16, { clock: { wall: wall.sample, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(scope), memory = admission(), script = scriptedRaw();
  const seed = (key: string) => {
    const epoch = store.scope(run.id), parent = store.acceptEvent(epoch, { source: 'synthetic-assembly', eventKey: key,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'Synthetic source.', occurredAt: 100_000 } });
    return publish(store, epoch, [parent]);
  };
  const first = seed('A'), second = seed('B');
  const worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://assembly.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const factory: CognitiveSelfFactory = input => {
    const adapter = createNativeCognitiveSelf({ ...input, choices: [{ attribute: 'name',
      choice: { state: 'chosen', value: 'Rowan', chosenAt: 100_000, ref: first }, memoryRef: first }] });
    const declared = adapter.self().sourceRefs;
    assert(input.dependencyRefs.some(ref => ref.id === second.id)); assert(!declared.some(ref => ref.id === second.id));
    return { dependencyRefs: declared, self() {
      mutate = undefined;
      const value = { ...adapter.self(), factCard: 'DECLARED_A_ONLY', selectedFacts: [], unknowns: [] };
      mutate = () => { mutations++; value.factCard = 'CALLBACK_REPLACED_WITH_UNDECLARED_B'; value.sourceRefs = [second]; };
      return value;
    } };
  };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'assembly-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
    contextGrant: grant([first, second]), timeoutMs: 1000, clock: mono.read, cognitiveCycle: setup(factory) });
  t.after(() => { mutate = undefined; host.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });
  const selection = host.select(emptySlots()); script.answer(decision('ENTER'));
  assert.equal((await host.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  await until(() => !host.snapshot().actualPending); script.answer(wire('SILENT'));
  const result = await host.considerCognitive({ requestId: 'self-snapshot-window', selection });
  assert.equal(result.kind, 'SELECTED'); assert(mutations > 0);
  assert.match(script.calls[1]!.messages, /DECLARED_A_ONLY/);
  assert(!script.calls[1]!.messages.includes('CALLBACK_REPLACED_WITH_UNDECLARED_B'));
});

test('factory callback reentry invalidates the original grant operation before commit', async t => {
  const probe = nativeProbe(); let reenter: (() => void) | undefined;
  const f = await nativeLauncher(t, input => { const result = probe.factory(input); reenter?.(); return result; });
  const instance = await f.launch(), first = probe.name('Rowan'); instance.replaceContextGrant(grant([first]));
  const second = probe.name('Willow');
  reenter = () => assert.throws(() => instance.select(emptySlots()), code('BUSY'));
  assert.throws(() => instance.replaceContextGrant(grant([second])), code('GRANT_REFUSED')); reenter = undefined;
  const selection = await f.enter(instance); f.script.answer(wire('SILENT'));
  assert.equal((await instance.considerCognitive({ requestId: 'after-reentry', selection })).kind, 'SELECTED');
  assert.match(f.script.calls.at(-1)!.messages, /Rowan/);
  // A policy-denied select permanently fences the original PWS; check it only after the old binding.
  assert.throws(() => instance.select({ ...emptySlots(), goal: second }), code('SELECTION_REFUSED'));
});

test('native revocation inside the factory is checked again before replacement commit', async t => {
  const probe = nativeProbe(); let revoke = false;
  const f = await nativeLauncher(t, input => {
    const result = probe.factory(input);
    if (revoke) input.vault.store.revoke(input.vault.store.scope(input.run.id), input.grantedRefs[0]!);
    return result;
  });
  const instance = await f.launch(), ref = probe.name('Rowan'); revoke = true;
  assert.throws(() => instance.replaceContextGrant(grant([ref])), code('GRANT_REFUSED'));
  assert.equal(instance.snapshot().live.state, 'CLOSED'); assert.equal(f.script.calls.length, 0);
});

test('ignored abort retains original physical occupancy and cannot invoke a replacement factory', async t => {
  const probe = nativeProbe(), f = await nativeLauncher(t, probe.factory), instance = await f.launch();
  const selection = await f.enter(instance), held = f.script.hold(wire('SILENT'));
  const pending = instance.considerCognitive({ requestId: 'held-original-call', selection });
  await until(() => f.script.calls.length === 2);
  try {
    assert.throws(() => instance.replaceContextGrant(grant([])), code('BUSY'));
    instance.pause(); instance.resume(); assert.equal((await pending).kind, 'UNKNOWN');
    assert.equal(instance.snapshot().live.actualPending, true);
    assert.throws(() => instance.replaceContextGrant(grant([])), code('BUSY')); assert.equal(probe.inputs.length, 1);
  } finally { held.release(); }
  await until(() => !instance.snapshot().live.actualPending);
  instance.replaceContextGrant(grant([])); assert.equal(probe.inputs.length, 2);
});

const supplied = (): CognitiveEvaluationContext => ({ kind: 'SUPPLIED_EVALUATION_CONTEXT_V1', setting: null,
  privateContext: [{ kind: 'her_note', text: '完整的合成私有评测文本 SYNTHETIC_CANARY_7Q.' }],
  turns: [], recent: [], state: null });

async function evaluationLauncher(t: TestContext, disclosure: 'NONE' | 'BOUND_ROUTE',
  evaluationDisclosure?: CognitiveCycleConfig['evaluationDisclosure']) {
  const root = tempRoot(), memory = admission(), probe = nativeProbe(); provision(root);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const bodies: string[] = [], answers: string[] = [decision('ENTER')];
  const server = createServer((request, response) => {
    let body = ''; request.setEncoding('utf8'); request.on('data', part => { body += part; });
    request.once('end', () => {
      bodies.push(body); const answer = answers.shift();
      response.writeHead(answer === undefined ? 503 : 200, { 'content-type': 'application/json' });
      response.end(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: answer } }] }));
    });
  });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  t.after(() => new Promise<void>(resolve => { server.closeAllConnections(); server.close(() => resolve()); }));
  t.after(() => memory.close());
  const endpoint = 'http://127.0.0.1:' + (server.address() as AddressInfo).port + '/v1/chat/completions';
  const operator = createTextInstanceOperatorWithDiagnostics(operatorConfig(endpoint), { fetch: ((url, init) => {
    assert.equal(String(url), endpoint); return fetch(url, init);
  }) as typeof fetch });
  const port = await freePort(), { raw: _unused, ...config } = configFor({ root, keys: generateKeySet(), memory,
    raw: scriptedRaw().raw, port, scopeId: null, mode: 'create', disclosure });
  const context = supplied();
  const instance = await operator.launch({ ...config, choice: { ...config.choice, timeoutMs: 1500 },
    cognitiveCycle: { ...setup(probe.factory), evaluationContext: context,
      ...(evaluationDisclosure === undefined ? {} : { evaluationDisclosure }) } });
  t.after(() => instance.close());
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session); await stream.next('READY');
  const selection = instance.select(emptySlots());
  assert.equal((await instance.consider({ requestId: 'enter', selection })).kind, 'DECIDED');
  await until(() => !instance.snapshot().live.actualPending);
  return { instance, selection, probe, bodies, answers, context, stream };
}

for (const variant of [
  { name: 'default private evaluation suppresses public output even on BOUND_ROUTE', route: 'BOUND_ROUTE', mode: undefined, public: false },
  { name: 'explicit evaluation cannot use the empty-grant default to bypass BOUND_ROUTE', route: 'NONE', mode: 'USE_EXISTING_BOUND_ROUTE', public: false },
  { name: 'explicit evaluation on BOUND_ROUTE emits an actual TLS public frame with full supplied context', route: 'BOUND_ROUTE', mode: 'USE_EXISTING_BOUND_ROUTE', public: true },
] as const) {
  test(variant.name, async t => {
    const f = await evaluationLauncher(t, variant.route, variant.mode);
    f.answers.push(wire('SPEAK', { SPEAK: { text: 'Synthetic public reply.' } }));
    const result = await f.instance.considerCognitive({ requestId: 'evaluation-reply', selection: f.selection });
    assert.equal(result.kind, 'SELECTED'); assert.equal(f.bodies.length, 2); assert.equal(f.probe.inputs.length, 1);
    const diagnostic = result.observation!.diagnostic!;
    assert.equal(diagnostic.status, 'AVAILABLE'); assert.equal(diagnostic.raw?.actualBodyUtf8, f.bodies[1]);
    assert.equal(diagnostic.decision?.mask.SPEAK, variant.public); assert.equal(diagnostic.decision?.mask.ASK, variant.public);
    assert.equal(result.observation!.callsAfter! - result.observation!.callsBefore!, 1);
    const messages = JSON.parse(f.bodies[1]!).messages as Array<{ content: string }>;
    const payloads = messages.map(message => { try { return JSON.parse(message.content); } catch { return null; } });
    assert.deepEqual(payloads.find(item => item?.purpose === 'supplied-evaluation-context').context, f.context);
    assert(!f.bodies[1]!.includes('USE_EXISTING_BOUND_ROUTE'));
    if (variant.public) {
      assert.equal(result.option, 'SPEAK'); assert.equal(diagnostic.publicOffer?.text, 'Synthetic public reply.');
      const frame = await f.stream.next('PUBLIC_TEXT'); assert(JSON.stringify(frame).includes('Synthetic public reply.'));
    } else {
      assert.equal(result.delivery, null); assert.equal(diagnostic.publicOffer, null);
      assert.equal(f.stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
    }
  });
}

test('explicit evaluation disclosure never clears the original native THINK private-output mask', async t => {
  const f = await evaluationLauncher(t, 'BOUND_ROUTE', 'USE_EXISTING_BOUND_ROUTE');
  f.answers.push(wire('THINK', { THINK: { note: 'NATIVE_PRIVATE_THINK_MUST_STAY_PRIVATE' } }));
  const thought = await f.instance.considerCognitive({ requestId: 'private-thought', selection: f.selection });
  assert.equal(thought.kind, 'SELECTED'); assert.equal(thought.option, 'THINK');
  f.answers.push(wire('SPEAK', { SPEAK: { text: 'NATIVE_PRIVATE_THINK_MUST_STAY_PRIVATE' } }));
  const result = await f.instance.considerCognitive({ requestId: 'thought-consumer', selection: f.instance.select(emptySlots()) });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.observation?.diagnostic?.decision?.mask.SPEAK, false);
  assert.equal(result.delivery, null); assert.match(f.bodies.at(-1)!, /NATIVE_PRIVATE_THINK_MUST_STAY_PRIVATE/);
  assert.equal(f.stream.frames.filter(frame => frame.kind === 'PUBLIC_TEXT').length, 0);
});
