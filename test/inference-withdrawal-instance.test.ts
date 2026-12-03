import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { KeySet } from '../src/anchored-codec.ts';
import { createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceCommittedSpeechConfig, TextInstanceConfig } from '../src/text-instance-launcher.ts';
import { admission, configFor, decision, emptySlots, encodeKeys, freePort, provision, scriptedRaw, tempRoot, until }
  from './fixtures/text-instance-launcher-child.ts';
import { login, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';
import { FakeAuthority, FakeBackend, FakeGate, profile } from './fixtures/speech-synthetic.ts';

// Independent manual-test source for the frozen revokeInference API. It deliberately requires the real
// control + launcher integration: no substitute implementation, missing-API skip or candidate copied here.
// Storage, custody, TLS, instance lifecycle and the cold child are native. Only text answers, speech ports,
// identities, clocks used to seed an expired record, and all input data are synthetic. Keep every TEMP root.
const COLD = '--inference-withdrawal-cold';
const code = (expected: string) => (error: unknown) => (error as { code?: unknown }).code === expected;
const ref = (value: SourceRef): SourceRef => ({ id: value.id, revision: value.revision });
const seven = (option: string, text?: string) => JSON.stringify({ version: 1, option,
  ...(text === undefined ? {} : { text }) });
const VALID_TO = Number.MAX_SAFE_INTEGER - 10_000;
const E = { nativeId: 'withdraw-event-e', exactText: 'Synthetic observation E describes collected rainwater.' };
const F = { nativeId: 'withdraw-event-f', exactText: 'Synthetic observation F describes a second basin.' };
const G = { nativeId: 'withdraw-event-g', exactText: 'Synthetic observation G concerns an unrelated greenhouse.' };
const A_TEXT = 'WITHDRAWALPHA suggests water storage, as an explicitly approved inference.';
const C_TEXT = 'WITHDRAWCHARLIE combines the new observation with the earlier inference.';
const B_TEXT = 'WITHDRAWBRAVO concerns the independent greenhouse observation.';
const enabled = { publishInference: true, publishReinterpretation: true, revokeInference: true };
type Permissions = TextInstanceConfig['quotation']['permissions'];
type Graph = { E: SourceRef; F: SourceRef; G: SourceRef; A: SourceRef; B: SourceRef; C: SourceRef };

function publishGraph(instance: TextInstance): Graph {
  const e = instance.admitSelected(E);
  const a = instance.approveInference({ ...E, sourceRef: e, statement: A_TEXT, validTo: VALID_TO });
  const f = instance.admitSelected(F);
  const c = instance.approveReinterpretation({ ...F, sourceRef: f, priorInferenceRef: ref(a),
    statement: C_TEXT, validTo: VALID_TO + 1 });
  // G has its own selected-v1 slot. E is never used a second time to manufacture independent B.
  const g = instance.admitSelected(G);
  const b = instance.approveInference({ ...G, sourceRef: g, statement: B_TEXT, validTo: VALID_TO });
  return { E: e, F: f, G: g, A: ref(a), B: ref(b), C: ref(c) };
}

function nativeVault<T>(base: TextInstanceConfig, body: (vault: AnchoredVault) => T): T {
  const authority = LocalSqliteAuthority.open(base.authority);
  let vault: AnchoredVault | undefined;
  try {
    vault = AnchoredVault.open({ directory: base.vault.directory, vaultId: base.vault.vaultId,
      identity: base.vault.identity, storageDomain: base.vault.storageDomain, keys: base.vault.keys, authority }, base.vault.maxCalls);
    return body(vault);
  } finally { try { vault?.close(); } finally { authority.close(); } }
}

/** Read a native, decrypted RAM snapshot after all live owners close. Never edit it or probe a once slot. */
function audit(base: TextInstanceConfig, scopeId: string) {
  return nativeVault(base, vault => {
    const db = new DatabaseSync(':memory:');
    try {
      db.deserialize(vault.store.snapshot());
      return {
        nodes: db.prepare('SELECT id,type,revision,status,body,search_text,projection_visible,valid_to FROM nodes WHERE scope_id=? ORDER BY id')
          .all(scopeId).map(row => ({ ...row })),
        jobs: db.prepare("SELECT id,refs,result_id FROM jobs WHERE scope_id=? AND id LIKE 'selected-v1:%' ORDER BY id")
          .all(scopeId).map(row => ({ ...row })),
        revocations: db.prepare('SELECT target_id,reason FROM revocations WHERE scope_id=? ORDER BY id')
          .all(scopeId).map(row => ({ ...row })),
        fts: db.prepare('SELECT node_id FROM memory_fts WHERE node_id IN (SELECT id FROM nodes WHERE scope_id=?) ORDER BY node_id')
          .all(scopeId).map(row => row.node_id),
      };
    } finally { db.close(); }
  });
}
type Facts = ReturnType<typeof audit>;
function node(facts: Facts, wanted: SourceRef) {
  const found = facts.nodes.find(row => row.id === wanted.id); assert(found); return found;
}
function assertWithdrawal(before: Facts, after: Facts, graph: Graph) {
  for (const target of [graph.A, graph.C]) {
    assert.equal(node(before, target).status, 'active');
    const row = node(after, target);
    assert.equal(row.status, 'revoked'); assert.equal(row.revision, target.revision);
    assert.equal(row.body, null); assert.equal(row.search_text, ''); assert.equal(row.projection_visible, 0);
    assert(!after.fts.includes(target.id));
  }
  for (const kept of [graph.E, graph.F, graph.G, graph.B])
    assert.deepEqual(node(after, kept), node(before, kept), 'retained event or independent B changed');
  assert.deepEqual(after.jobs, before.jobs, 'selected-v1 identity, original refs and result_id must survive');
  assert.equal(after.jobs.length, 3);
  assert.deepEqual(after.revocations, [...before.revocations, { target_id: graph.A.id, reason: 'source_revoked' }]);
}

async function fixture(t: TestContext) {
  const root = tempRoot(), keys = generateKeySet(), raw = scriptedRaw(), memory = admission();
  const instances: TextInstance[] = [], releases: Array<() => void> = [];
  t.diagnostic('INFERENCE_WITHDRAWAL_TEMP_RETAINED=' + root);
  t.after(async () => {
    try {
      for (const release of releases) release();
      for (const instance of instances) await instance.close();
      for (const instance of instances) await until(() => !instance.snapshot().live.actualPending);
    } finally { memory.close(); }
  });
  provision(root);
  const base = configFor({ root, keys, raw: raw.raw, memory, mode: 'create', scopeId: null, port: await freePort() });
  const permissions: Permissions = { ...base.quotation.permissions, ...enabled };
  async function open(mode: 'create' | 'open', scopeId: string | null, options: {
    permissions?: Permissions; refs?: SourceRef[]; speech?: TextInstanceCommittedSpeechConfig } = {}) {
    const next = configFor({ root, keys, raw: raw.raw, memory, mode, scopeId, port: await freePort(),
      refs: options.refs ?? [], disclosure: 'BOUND_ROUTE' });
    const instance = await launchTextInstance({ ...next, quotation: { ...next.quotation,
      permissions: options.permissions ?? permissions }, ...(options.speech ? { committedSpeech: options.speech } : {}) });
    instances.push(instance); return { instance, config: next };
  }
  return { root, keys, raw, memory, base, permissions, open, releases };
}

function speechPorts() {
  const authority = new FakeAuthority(), backend = new FakeBackend(), gate = new FakeGate();
  backend.startHook = worker => { worker.stopSettles = false; };
  const config: TextInstanceCommittedSpeechConfig = { mode: 'synthetic-test',
    ports: { authority, backend, gate, sink: { forward() {} }, controllerBindingId: 'withdraw-speech' },
    fixed: { effectNamespaceId: 'withdraw-expression', hostId: 'synthetic-host', hostGeneration: 0,
      permissionId: 'synthetic-permission', permissionEpoch: 0, contextRevision: 0, profile,
      dispatchWithinMs: 20_000, maxUtteranceMs: 5000 } };
  return { authority, backend, config };
}

type ColdInput = { root: string; scopeId: string; keys: ReturnType<typeof encodeKeys>; graph: Graph; before: Facts };
function cold(input: ColdInput) {
  const result = spawnSync(process.execPath, [fileURLToPath(import.meta.url), COLD], {
    input: JSON.stringify(input), encoding: 'utf8', timeout: 120_000, maxBuffer: 65_536, windowsHide: true,
    env: { ...(process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {}), TEMP: tmpdir(), TMP: tmpdir() },
  });
  assert.equal(result.error, undefined, 'cold process did not start or timed out');
  assert.equal(result.signal, null);
  assert.equal(result.status, 0, result.stdout + result.stderr);
  const lines = result.stdout.trim().split(/\r?\n/); assert.equal(lines.length, 1);
  assert.deepEqual(JSON.parse(lines[0]!), { status: 'PASS', closure: 'revoked-with-once-retained', nativeColdOpen: true });
}

async function coldMain() {
  const memory = admission(), raw = scriptedRaw(), opened: TextInstance[] = [];
  let step = 'input';
  try {
    const chunks: Buffer[] = []; let bytes = 0;
    for await (const part of process.stdin) { const chunk = Buffer.from(part); bytes += chunk.length;
      assert(bytes <= 65_536); chunks.push(chunk); }
    const input = JSON.parse(Buffer.concat(chunks).toString('utf8')) as ColdInput;
    const keys: KeySet = { version: 2, keyEpoch: input.keys.keyEpoch,
      storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
    const base = configFor({ root: input.root, keys, raw: raw.raw, memory, mode: 'open', scopeId: input.scopeId, port: await freePort() });
    const open = async () => {
      const port = await freePort();
      const instance = await launchTextInstance({ ...base, contact: { ...base.contact, publicOrigin: 'https://localhost:' + port },
        tls: { ...base.tls, port },
        quotation: { ...base.quotation, permissions: { ...base.quotation.permissions, ...enabled } } });
      opened.push(instance); return instance;
    };
    step = 'native durable state';
    assertWithdrawal(input.before, audit(base, input.scopeId), input.graph);
    step = 'cold initial open';
    const instance = await open(), g = input.graph;
    step = 'cold initial state';
    assert.equal(instance.snapshot().live.state, 'AWAY');
    step = 'cold withdrawn A recall';
    assert.deepEqual(instance.recall({ query: 'WITHDRAWALPHA', limit: 4 }), []);
    step = 'cold descendant C recall';
    assert.deepEqual(instance.recall({ query: 'WITHDRAWCHARLIE', limit: 4 }), []);
    step = 'cold unrelated B recall';
    assert.equal(instance.recall({ query: 'WITHDRAWBRAVO', limit: 4 })[0]!.id, g.B.id);
    step = 'cold ancestor E retained';
    assert.deepEqual(instance.admitSelected(E), g.E);
    step = 'cold ancestor F retained';
    assert.deepEqual(instance.admitSelected(F), g.F);
    step = 'cold unrelated event G retained';
    assert.deepEqual(instance.admitSelected(G), g.G);
    step = 'ungranted selection refused';
    assert.throws(() => instance.select({ ...emptySlots(), goal: g.B }), code('SELECTION_REFUSED'));
    // The denied selection permanently fences this native PWS. Grant replacement cannot repair it.
    step = 'fenced run grant refused';
    assert.throws(() => instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [g.B],
      read: true, choiceUse: true, disclosure: 'NONE' }), code('GRANT_REFUSED'));
    assert.equal(raw.calls.length, 0, 'denied selection and grant must not start inference');
    step = 'fenced run close';
    await instance.close();

    // Exercise the positive explicit-grant path on a new run, retaining the same vault and once ledger.
    step = 'fresh granted run open';
    const granted = await open();
    assert.equal(granted.snapshot().live.state, 'AWAY');
    step = 'fresh explicit B grant';
    granted.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [g.B],
      read: true, choiceUse: true, disclosure: 'NONE' });
    step = 'fresh granted B selection';
    const selection = granted.select({ ...emptySlots(), goal: g.B });
    raw.answer(decision('ENTER'));
    step = 'fresh granted B choice';
    assert.equal((await granted.consider({ requestId: 'cold-enter-b', selection })).kind, 'DECIDED');
    step = 'fresh granted raw settlement';
    await until(() => !granted.snapshot().live.actualPending);
    step = 'fresh granted B payload';
    assert(raw.calls[0]!.messages.includes(B_TEXT));
    step = 'fresh withdrawn payload excluded';
    assert(!raw.calls[0]!.messages.includes(A_TEXT)); assert(!raw.calls[0]!.messages.includes(C_TEXT));
    step = 'fresh granted run close';
    await granted.close();

    // Every attempt uses a fresh native run, so CLOSED from an earlier refusal cannot mask a once violation.
    const attempts: Array<(i: TextInstance) => unknown> = [
      i => i.approveInference({ ...E, sourceRef: g.E, statement: A_TEXT, validTo: VALID_TO }),
      i => i.approveInference({ ...E, sourceRef: g.E, statement: 'CHANGED INFERENCE', validTo: VALID_TO }),
      i => i.approveInference({ ...E, sourceRef: g.E, statement: A_TEXT, validTo: VALID_TO + 2 }),
      i => i.approveQuote({ ...E, sourceRef: g.E }),
      i => i.approveQuote({ ...F, sourceRef: g.F }),
      i => i.approveInference({ ...F, sourceRef: g.F, statement: 'CHANGED CHILD KIND', validTo: VALID_TO + 3 }),
      i => i.approveReinterpretation({ ...E, sourceRef: g.E, priorInferenceRef: g.B, statement: 'CHANGED SINGLE SOURCE KIND', validTo: VALID_TO + 4 }),
      i => i.approveReinterpretation({ ...F, sourceRef: g.F, priorInferenceRef: g.A, statement: C_TEXT, validTo: VALID_TO + 1 }),
      i => i.approveReinterpretation({ ...F, sourceRef: g.F, priorInferenceRef: g.B, statement: 'CHANGED PRIOR', validTo: VALID_TO + 4 }),
    ];
    for (const [index, attempt] of attempts.entries()) {
      step = 'original once slot ' + index;
      const fresh = await open();
      assert.equal(fresh.snapshot().state, 'OPEN');
      assert.throws(() => attempt(fresh), error => ['OPERATION_REFUSED', 'APPROVAL_MISMATCH', 'IDEMPOTENCY_CONFLICT']
        .includes(String((error as { code?: unknown }).code)));
      await fresh.close();
    }
    step = 'repeat withdrawn ref';
    const repeated = await open();
    assert.throws(() => repeated.revokeInference({ inferenceRef: g.A }), code('OPERATION_REFUSED'));
    assert.equal(repeated.snapshot().state, 'RUN_ENDED'); await repeated.close();
    step = 'final native durable state';
    assertWithdrawal(input.before, audit(base, input.scopeId), g);
    assert.equal(raw.calls.length, 1, 'withdrawal and refused publication do not start inference');
    process.stdout.write(JSON.stringify({ status: 'PASS', closure: 'revoked-with-once-retained', nativeColdOpen: true }) + '\n');
  } catch {
    // Only fixed phase labels / attempt indexes leave the child, never errors, assertion values, bodies or keys.
    process.stdout.write(JSON.stringify({ status: 'FAIL', step }) + '\n'); process.exitCode = 1;
  } finally {
    try { for (const instance of opened) await instance.close(); } finally { memory.close(); }
  }
}

if (process.argv.includes(COLD)) {
  await coldMain();
} else {
  // Cases are registered only in the parent. The same file is the cold child, within the single-file write scope.

  test('withdrawal permission is strictly copied before custody and never inherited from legacy revoke', async t => {
    const root = tempRoot(), raw = scriptedRaw(), memory = admission();
    t.diagnostic('INFERENCE_WITHDRAWAL_CONFIG_TEMP_RETAINED=' + root); t.after(() => memory.close());
    const base = configFor({ root, keys: generateKeySet(), raw: raw.raw, memory, mode: 'create', scopeId: null, port: await freePort() });
    let reads = 0;
    const invalid: unknown[] = [
      ...[undefined, null, 1, 'true'].map(revokeInference => ({ ...base.quotation.permissions, revokeInference })),
      { ...base.quotation.permissions, revokeInference: true, extra: true },
      { ...base.quotation.permissions, get revokeInference() { reads++; return true; } },
      new Proxy({ ...base.quotation.permissions, revokeInference: true }, { ownKeys() { reads++; throw new Error('PROXY_READ'); } }),
    ];
    const opened = t.mock.method(LocalSqliteAuthority, 'open', () => { assert.fail('malformed config opened custody'); });
    try {
      for (const permissions of invalid) await assert.rejects(launchTextInstance({ ...base,
        quotation: { ...base.quotation, permissions: permissions as Permissions } }), code('INVALID_CONFIG'));
      assert.equal(opened.mock.callCount(), 0);
    } finally { opened.mock.restore(); }
    assert.equal(reads, 0); assert(!existsSync(base.vault.directory)); assert(!existsSync(base.authority.directory));
    assert.equal(raw.calls.length, 0);

    const f = await fixture(t), seeded = await f.open('create', null);
    const graph = publishGraph(seeded.instance), scopeId = seeded.instance.descriptor.scopeId;
    await seeded.instance.close();
    const before = audit(f.base, scopeId);
    const choices: Permissions[] = [
      { ...f.base.quotation.permissions },
      { ...f.base.quotation.permissions, publishInference: true, publishReinterpretation: true },
      { ...f.permissions, revokeInference: false },
    ];
    for (const permissions of choices) {
      const { instance } = await f.open('open', scopeId, { permissions });
      // A post-launch mutation cannot grant the permission the launcher copied as absent/false.
      Object.assign(permissions, { revokeInference: true });
      let touched = 0;
      const hostile = new Proxy({}, { ownKeys() { touched++; throw new Error('DENIED_INPUT_READ'); } });
      assert.throws(() => Reflect.apply(instance.revokeInference, instance, [hostile]), code('NOT_ALLOWED'));
      assert.throws(() => instance.revokeInference({ inferenceRef: graph.A }), code('NOT_ALLOWED'));
      assert.equal(touched, 0); assert.equal(instance.snapshot().state, 'OPEN');
      assert.equal(instance.recall({ query: 'WITHDRAWALPHA', limit: 4 })[0]!.id, graph.A.id);
      await instance.close();
    }
    assert.deepEqual(audit(f.base, scopeId), before);
    assert.equal(f.raw.calls.length, 0);
  });

  test('only an exact reference is accepted; explicit withdrawal needs no RECALL grant or permission', async t => {
    const f = await fixture(t), seed = await f.open('create', null), graph = publishGraph(seed.instance);
    const scopeId = seed.instance.descriptor.scopeId; await seed.instance.close();
    const before = audit(f.base, scopeId);
    const permissions = { ...f.permissions, recall: false };
    const { instance } = await f.open('open', scopeId, { permissions });
    permissions.revokeInference = false;
    assert.throws(() => instance.recall({ query: 'WITHDRAWALPHA', limit: 4 }), code('NOT_ALLOWED'));
    let reads = 0;
    const receipt = { ...graph.A, currentStatus: 'active' };
    const malformed: unknown[] = [
      undefined, null, {}, graph.A, { inferenceRef: receipt }, { inferenceRef: graph.A, statement: 'extra' },
      { inferenceRef: graph.A, nativeId: E.nativeId }, { inferenceRef: { id: graph.A.id } },
      { inferenceRef: { ...graph.A, revision: '1' } }, { inferenceRef: { ...graph.A, revision: 0 } },
      { inferenceRef: { ...graph.A, revision: -1 } }, { inferenceRef: { ...graph.A, revision: 1.5 } },
      { inferenceRef: { ...graph.A, revision: Number.NaN } },
      { inferenceRef: { ...graph.A, id: '' } },
      { get inferenceRef() { reads++; return graph.A; } },
      { inferenceRef: { get id() { reads++; return graph.A.id; }, revision: graph.A.revision } },
      new Proxy({ inferenceRef: graph.A }, { ownKeys() { reads++; throw new Error('OUTER_PROXY_READ'); } }),
      { inferenceRef: new Proxy(graph.A, { getPrototypeOf() { reads++; throw new Error('INNER_PROXY_READ'); } }) },
      Object.create({ inferenceRef: graph.A }),
      Object.defineProperty({}, 'inferenceRef', { value: graph.A, enumerable: false }),
      { inferenceRef: graph.A, [Symbol('extra')]: true },
    ];
    for (const input of malformed) {
      assert.throws(() => Reflect.apply(instance.revokeInference, instance, [input]), code('INVALID_INPUT'));
      assert.equal(instance.snapshot().state, 'OPEN');
    }
    assert.equal(reads, 0); assert.equal(f.raw.calls.length, 0);
    assert.equal(instance.revokeInference({ inferenceRef: graph.A }), undefined);
    assert.equal(instance.snapshot().state, 'RUN_ENDED');
    assert.throws(() => instance.revokeInference({ inferenceRef: graph.A }), code('CLOSED'));
    await instance.close();
    assertWithdrawal(before, audit(f.base, scopeId), graph);
  });

  test('native withdrawal fences speech, service, live and prior recall/PWS handles while retaining physical holds and receipts', async t => {
    const f = await fixture(t), seed = await f.open('create', null), graph = publishGraph(seed.instance);
    const scopeId = seed.instance.descriptor.scopeId; await seed.instance.close();
    const before = audit(f.base, scopeId), speech = speechPorts();
    const { instance, config } = await f.open('open', scopeId, { refs: [graph.C, graph.B], speech: speech.config });
    assert(instance.committedSpeech);
    const facade = instance.committedSpeech, receipts = instance.openReceiptContext();
    f.raw.answer(decision('ENTER'));
    assert.equal((await instance.consider({ requestId: 'withdraw-enter', selection: instance.select(emptySlots()) })).kind, 'DECIDED');
    await until(() => !instance.snapshot().live.actualPending);
    f.raw.answer(seven('RECALL'));
    const recalled = await instance.considerSeven({ requestId: 'withdraw-recall', selection: instance.select(emptySlots()),
      recall: { query: 'WITHDRAWCHARLIE', limit: 1 } });
    await until(() => !instance.snapshot().live.actualPending);
    if (recalled.kind !== 'SELECTED' || recalled.option !== 'RECALL') assert.fail('native RECALL candidate required');
    const candidate = recalled.candidates;
    assert.deepEqual(instance.readRecallCandidates(candidate), [graph.C]);
    assert.equal(instance.inspectRecallCandidates(candidate).candidates[0]!.memory.statement, C_TEXT);
    const selection = instance.select({ ...emptySlots(), openQuestion: graph.C });
    const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
    const stream = await client.events(session); await stream.next('READY');
    f.raw.answer(seven('SPEAK', 'Synthetic approved expression before withdrawal.'));
    const expression = await facade.considerSevenWithExpression({ requestId: 'withdraw-expression', selection });
    await until(() => !instance.snapshot().live.actualPending);
    assert(expression.expression); assert.equal(expression.nativeResult.kind, 'SELECTED');
    const frame = await stream.next('PUBLIC_TEXT');
    const retained = instance.reconcileReceipt('withdraw-expression');
    assert.deepEqual(retained, { kind: 'UNCHANGED', receipt: { state: 'taken', reserved: true, deliveryId: frame.operationId } });
    const operation = facade.submitCommittedSpeech(expression.expression);
    await until(() => speech.backend.workers[0]?.dispatches.length === 1);
    const worker = speech.backend.workers[0]!;
    let speechSettled = false;
    const settleSpeech = () => {
      if (speechSettled) return;
      speechSettled = true; worker.event('stopped'); worker.exit();
    };
    f.releases.push(settleSpeech);
    assert.equal(speech.authority.leases.size, 1); assert.equal(speech.authority.claimCalls, 1);
    // The old candidate remains readable until the actual withdrawal, not merely until the next text cycle.
    assert.deepEqual(instance.readRecallCandidates(candidate), [graph.C]);
    const hold = f.raw.hold(seven('SILENT'));
    const pending = instance.considerSeven({ requestId: 'withdraw-held', selection });
    await until(() => f.raw.calls.length === 4);
    f.releases.push(() => hold.release());
    stream.expectEnd();
    assert.equal(instance.revokeInference({ inferenceRef: graph.A }), undefined);
    assert.equal(instance.snapshot().state, 'RUN_ENDED'); assert.equal(instance.snapshot().live.state, 'CLOSED');
    assert.equal(instance.snapshot().live.actualPending, true);
    assert.equal(worker.stops, 1); assert.equal(operation.snapshot().workerExited, false);
    assert.equal(speech.authority.releases, 0); assert.equal(speech.authority.leases.size, 1);
    // Settle only the synthetic speech worker before asynchronous checks can reach its stop timeout.
    // The separate raw text operation remains physically held through listener and close assertions.
    settleSpeech();
    assert.equal((await operation.result).outcome, 'stopped_reported');
    await until(() => speech.authority.releases === 1);
    assert.equal(operation.snapshot().deviceSilenceObserved, false);
    assert.deepEqual(worker.dispatches, ['Synthetic approved expression before withdrawal.']);
    assert.throws(() => instance.recall({ query: 'WITHDRAWBRAVO', limit: 4 }), code('CLOSED'));
    assert.throws(() => instance.inspectRecallCandidates(candidate), code('CLOSED'));
    assert.throws(() => instance.readRecallCandidates(candidate), code('CLOSED'));
    assert.throws(() => instance.select({ ...emptySlots(), goal: graph.B }), code('CLOSED'));
    assert.throws(() => instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [graph.B],
      read: true, choiceUse: true, disclosure: 'NONE' }), code('CLOSED'));
    assert.throws(() => instance.revokeInference({ inferenceRef: graph.A }), code('CLOSED'));
    assert.throws(() => instance.issuePairingCode(), code('SERVICE_CLOSED'));
    assert.throws(() => facade.submitCommittedSpeech(expression.expression!), code('INVALID_OR_CONSUMED_EXPRESSION'));
    assert.equal((await instance.consider({ requestId: 'old-selection', selection })).kind, 'NOT_STARTED');
    assert.equal(receipts.read().kind, 'UNAVAILABLE');
    const unavailable = await client.call('GET', '/api/session');
    assert.equal(unavailable.status, 503); assert.deepEqual(unavailable.body.error, { code: 'UNAVAILABLE' });
    const staleAck = await client.call('POST', '/api/live/acks', session, { version: 1, serverEpoch: frame.serverEpoch,
      roomEpoch: frame.roomEpoch, streamId: frame.streamId, operationId: frame.operationId, ackNonce: frame.ackNonce });
    assert.equal(staleAck.status, 503); assert.deepEqual(staleAck.body.error, { code: 'UNAVAILABLE' });
    assert.deepEqual(instance.reconcileReceipt('withdraw-expression'), retained, 'old receipt is not rewritten as an ACK');
    assert.equal((await pending).kind, 'UNKNOWN');
    assert.deepEqual(instance.reconcileReceipt('withdraw-held'),
      { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId: null } });
    const calls = f.raw.calls.length;
    const closed = await instance.close();
    assert.equal(closed.physicalPendingAtClose, true); assert.equal(closed.live.actualPending, true);
    await assert.rejects(f.open('open', scopeId), code('RAW_HELD'));
    assert.equal(f.raw.calls.length, calls);
    hold.release(); await until(() => !instance.snapshot().live.actualPending);

    const fresh = (await f.open('open', scopeId)).instance;
    // Withdrawal leaves the original handle's taken receipt intact (asserted above).
    // AnchoredVault.open invokes SafetyLedger.boot: unresolved taken becomes unknown,
    // retaining the reservation and delivery ID, without reconstructing an ACK.
    const recovered = { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId: frame.operationId } };
    assert.deepEqual(fresh.reconcileReceipt('withdraw-expression'), recovered);
    assert.throws(() => fresh.inspectRecallCandidates(candidate), code('CANDIDATE_REFUSED'));
    assert.throws(() => fresh.readRecallCandidates(candidate), code('CANDIDATE_REFUSED'));
    assert.throws(() => fresh.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [graph.C],
      read: true, choiceUse: true, disclosure: 'NONE' }), code('GRANT_REFUSED'));
    fresh.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [graph.B],
      read: true, choiceUse: true, disclosure: 'NONE' });
    assert.equal((await fresh.consider({ requestId: 'foreign-old-selection', selection })).kind, 'NOT_STARTED');
    assert.equal(f.raw.calls.length, calls);
    assert.equal(fresh.snapshot().state, 'OPEN');
    assert.deepEqual(fresh.reconcileReceipt('withdraw-expression'), recovered);
    assert.deepEqual(fresh.reconcileReceipt('withdraw-held'),
      { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId: null } });
    await fresh.close();
    cold({ root: f.root, scopeId, keys: encodeKeys(f.keys), graph, before });
  });

  test('wrong kind, stale revision and foreign scope cannot be mistaken for a successful withdrawal', async t => {
    const f = await fixture(t), seed = await f.open('create', null), graph = publishGraph(seed.instance);
    const q = { nativeId: 'withdraw-quote', exactText: 'Synthetic quotation, not an inference.' };
    const qEvent = seed.instance.admitSelected(q), quote = seed.instance.approveQuote({ ...q, sourceRef: qEvent });
    const scopeId = seed.instance.descriptor.scopeId; await seed.instance.close();
    const foreign = nativeVault(f.base, vault => {
      const identity = { ...f.base.scope.identity, relationshipId: 'synthetic-foreign-relationship' };
      const scope = vault.store.ensureScope(identity), run = vault.store.beginRun(scope);
      const control = createAnchoredSelectedTextControl({ vault, run, identity, permissions: f.permissions,
        sourceBinding: { namespace: f.base.quotation.namespace, speakerId: f.base.quotation.speakerId,
          speakerRole: 'third_party', mode: 'quotation' } });
      try {
        const sourceRef = control.admitSelected({ nativeId: 'foreign-e', exactText: 'Foreign synthetic observation.' });
        return { scopeId: scope.id, memory: ref(control.approveInference({ nativeId: 'foreign-e', sourceRef,
          exactText: 'Foreign synthetic observation.', statement: 'FOREIGNDELTA approved inference.', validTo: VALID_TO })) };
      } finally { control.close(); }
    });
    const before = audit(f.base, scopeId), foreignBefore = audit(f.base, foreign.scopeId);
    const wrongKind = (await f.open('open', scopeId)).instance;
    assert.throws(() => wrongKind.revokeInference({ inferenceRef: { id: quote.id, revision: 1 } }), code('APPROVAL_MISMATCH'));
    assert.equal(wrongKind.snapshot().state, 'OPEN'); await wrongKind.close();
    for (const target of [{ id: graph.A.id, revision: graph.A.revision + 1 }, foreign.memory]) {
      const instance = (await f.open('open', scopeId)).instance;
      assert.throws(() => instance.revokeInference({ inferenceRef: target }), code('OPERATION_REFUSED'));
      assert.equal(instance.snapshot().state, 'RUN_ENDED'); await instance.close();
    }
    assert.deepEqual(audit(f.base, scopeId), before);
    assert.deepEqual(audit(f.base, foreign.scopeId), foreignBefore);
    assert.equal(f.raw.calls.length, 0);
  });

  test('an expired inference is refused and remains distinguishable from a recorded revocation', async t => {
    const f = await fixture(t), authority = LocalSqliteAuthority.open(f.base.authority);
    let vault: AnchoredVault | undefined, expired: SourceRef | undefined, scopeId: string | undefined;
    try {
      vault = AnchoredVault.create({ directory: f.base.vault.directory, vaultId: f.base.vault.vaultId,
        identity: f.base.vault.identity, storageDomain: f.base.vault.storageDomain, keys: f.keys, authority }, f.base.vault.maxCalls,
      { clock: { wall: () => 1000, monotonic: () => 100 } });
      const scope = vault.store.ensureScope(f.base.scope.identity); scopeId = scope.id;
      const control = createAnchoredSelectedTextControl({ vault, run: vault.store.beginRun(scope), identity: f.base.scope.identity,
        permissions: f.permissions, sourceBinding: { namespace: f.base.quotation.namespace, speakerId: f.base.quotation.speakerId,
          speakerRole: 'third_party', mode: 'quotation' } });
      try {
        const sourceRef = control.admitSelected(E);
        expired = ref(control.approveInference({ ...E, sourceRef, statement: A_TEXT, validTo: 1001 }));
      } finally { control.close(); }
    } finally { try { vault?.close(); } finally { authority.close(); } }
    assert(expired); assert(scopeId);
    const expiredRef = expired, before = audit(f.base, scopeId);
    assert.equal(node(before, expiredRef).status, 'active'); assert.equal(node(before, expiredRef).valid_to, 1001);
    const { instance } = await f.open('open', scopeId);
    assert.deepEqual(instance.recall({ query: 'WITHDRAWALPHA', limit: 4 }), []);
    assert.throws(() => instance.revokeInference({ inferenceRef: expiredRef }), code('OPERATION_REFUSED'));
    assert.equal(instance.snapshot().state, 'RUN_ENDED'); await instance.close();
    assert.deepEqual(audit(f.base, scopeId), before, 'an unreadable expired row is not a revocation receipt');
    assert.equal(f.raw.calls.length, 0);
  });
}
