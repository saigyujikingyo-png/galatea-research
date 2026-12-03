import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { lstatSync, realpathSync, rmSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import type { SQLInputValue } from 'node:sqlite';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createPublishedMemoryLiveChoiceHost } from '../src/published-memory-live-choice-host.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import type { SourceRef } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until, WHO } from './fixtures/text-instance-launcher-child.ts';
import { claim, publish } from './retrieval-fixtures.ts';

const grant = (refs: readonly SourceRef[]) => ({
  purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const, refs, read: true as const, choiceUse: true as const,
  disclosure: 'NONE' as const,
});
const code = (expected: string) => (error: unknown) => error instanceof Error && 'code' in error && error.code === expected;

function cleanup(t: TestContext, root: string, close: () => Promise<void>) {
  const owned = realpathSync(root), parent = realpathSync(tmpdir()), inode = lstatSync(root);
  let completed = false;
  t.after(async () => {
    try {
      await close();
      if (!completed || t.signal.aborted) { t.diagnostic(`CONTINUATION_TEMP_RETAINED: ${owned}`); return; }
      assert.equal(realpathSync(root), owned); assert.equal(dirname(owned), parent);
      assert.match(basename(owned), /^text-instance-launcher-[A-Za-z0-9]+$/u);
      const current = lstatSync(root);
      assert(current.isDirectory() && !current.isSymbolicLink());
      assert.equal(current.dev, inode.dev); assert.equal(current.ino, inode.ino);
      rmSync(owned, { recursive: true });
    } catch (error) { t.diagnostic(`CONTINUATION_TEMP_RETAINED: ${owned}`); throw error; }
  });
  return () => { completed = true; };
}

async function fixture(t: TestContext) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), script = scriptedRaw(), instances: TextInstance[] = [];
  const complete = cleanup(t, root, async () => {
    for (const instance of instances) { await instance.close(); await until(() => !instance.snapshot().live.actualPending); }
    memory.close();
  });
  provision(root);
  const open = async (scopeId: string | null, refs: SourceRef[] = []) => {
    const instance = await launchTextInstance(configFor({ mode: scopeId === null ? 'create' : 'open',
      root, keys, scopeId, refs, port: await freePort(), memory, raw: script.raw }));
    instances.push(instance); return instance;
  };
  const instance = await open(null);
  const publish = (id: string, text: string) => {
    const sourceRef = instance.admitSelected({ nativeId: id, exactText: text });
    const receipt = instance.approveQuote({ nativeId: id, sourceRef, exactText: text });
    return { sourceRef, ref: { id: receipt.id, revision: 1 } };
  };
  const idle = (owner = instance) => until(() => !owner.snapshot().live.actualPending);
  return { instance, script, open, publish, idle, complete };
}

test('launcher explicitly retains, inspects and clears roles using the current grant without selecting or calling a model', async t => {
  const f = await fixture(t), text = 'Synthetic retained amber goal', ref = f.publish('goal', text).ref;
  assert.equal(f.instance.inspectWorkingStateContinuation().status, 'ABSENT');
  f.instance.replaceContextGrant({ ...grant([ref]), disclosure: 'BOUND_ROUTE' });
  const selection = f.instance.select(emptySlots()), before = f.instance.snapshot();
  const slots = { ...emptySlots(), goal: ref };
  assert.equal(f.instance.retainWorkingStateContinuation(slots).status, 'RETAINED');
  assert.equal(f.instance.retainWorkingStateContinuation(slots).status, 'UNCHANGED');
  const saved = f.instance.inspectWorkingStateContinuation();
  assert.equal(saved.status, 'RESELECTABLE'); assert.deepEqual(saved.slots, slots);
  assert(Object.isFrozen(saved)); assert(Object.isFrozen(saved.slots)); assert(Object.isFrozen(saved.slots.goal));
  assert.deepEqual(f.instance.snapshot(), before); assert.equal(f.script.calls.length, 0);
  f.script.answer(decision('ENTER'));
  assert.equal((await f.instance.consider({ requestId: 'still-empty', selection })).kind, 'DECIDED'); await f.idle();
  assert(!f.script.calls[0]!.messages.includes(text), 'retain/inspect must not replace the original empty selection');
  assert.equal(f.instance.clearWorkingStateContinuation().status, 'CLEARED');
  assert.equal(f.instance.clearWorkingStateContinuation().status, 'ABSENT');
  assert.equal(f.instance.inspectWorkingStateContinuation().status, 'ABSENT');
  assert.equal(f.script.calls.length, 1); f.complete();
});

test('grant replacement affects the next continuation operation and missing permission returns role reasons only', async t => {
  const f = await fixture(t), a = f.publish('first', 'Synthetic retained first').ref, b = f.publish('second', 'Synthetic retained second').ref;
  f.instance.replaceContextGrant(grant([a, b]));
  const slots = { ...emptySlots(), goal: a, nextStep: b };
  f.instance.retainWorkingStateContinuation(slots);
  f.instance.replaceContextGrant(grant([a]));
  const limited = f.instance.inspectWorkingStateContinuation();
  assert.equal(limited.status, 'NEEDS_RESELECT');
  assert.deepEqual(limited.roles, [{ role: 'nextStep', reason: 'NOT_GRANTED' }]);
  assert.deepEqual(Object.keys(limited).sort(), ['asOf', 'roles', 'status']);
  assert(!JSON.stringify(limited).includes(a.id)); assert(!JSON.stringify(limited).includes(b.id));
  assert.throws(() => f.instance.retainWorkingStateContinuation(slots), code('CONTINUATION_NOT_GRANTED'));
  f.instance.replaceContextGrant(grant([a, b]));
  const restored = f.instance.inspectWorkingStateContinuation();
  assert.equal(restored.status, 'RESELECTABLE'); assert.deepEqual(restored.slots, slots);
  assert.equal(f.script.calls.length, 0); f.complete();
});

test('cold launcher open needs a new explicit grant and selection and never restores handles or starts a cycle', async t => {
  const f = await fixture(t), text = 'Synthetic cold amber goal', ref = f.publish('cold', text).ref;
  f.instance.replaceContextGrant(grant([ref]));
  const oldContext = f.instance.openReceiptContext(), oldSelection = f.instance.select({ ...emptySlots(), goal: ref });
  f.instance.retainWorkingStateContinuation({ ...emptySlots(), goal: ref });
  f.script.answer(decision('ENTER'));
  await f.instance.consider({ requestId: 'before-close', selection: oldSelection }); await f.idle();
  f.script.answer(JSON.stringify({ version: 1, option: 'RECALL' }));
  const recalled = await f.instance.considerSeven({ requestId: 'old-recall', selection: oldSelection, recall: { query: 'amber', limit: 1 } });
  await f.idle(); assert.equal(recalled.kind, 'SELECTED'); assert.equal(recalled.option, 'RECALL');
  await f.instance.close();
  const fresh = await f.open(f.instance.descriptor.scopeId), before = fresh.snapshot();
  assert.equal(before.live.state, 'AWAY'); assert.equal(before.live.lastCycle, null);
  const missing = fresh.inspectWorkingStateContinuation();
  assert.equal(missing.status, 'NEEDS_RESELECT'); assert.deepEqual(missing.roles, [{ role: 'goal', reason: 'NOT_GRANTED' }]);
  assert.deepEqual(fresh.snapshot(), before); assert.equal(f.script.calls.length, 2);
  assert.equal(oldContext.read().kind, 'UNAVAILABLE');
  assert.throws(() => fresh.readRecallCandidates(recalled.candidates), code('CANDIDATE_REFUSED'));
  fresh.replaceContextGrant(grant([ref]));
  const inspected = fresh.inspectWorkingStateContinuation();
  assert.equal(inspected.status, 'RESELECTABLE'); assert.deepEqual(inspected.slots, { ...emptySlots(), goal: ref });
  assert.equal(fresh.snapshot().live.state, 'AWAY'); assert.equal(f.script.calls.length, 2);
  assert.deepEqual(await fresh.consider({ requestId: 'foreign-handle', selection: oldSelection }), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  const context = fresh.openReceiptContext().read(); assert.equal(context.kind, 'AVAILABLE'); assert.deepEqual(context.entries, []);
  const selection = fresh.select(inspected.slots);
  f.script.answer(decision('ENTER'));
  assert.equal((await fresh.consider({ requestId: 'explicit-cold-enter', selection })).kind, 'DECIDED'); await f.idle(fresh);
  assert(f.script.calls[2]!.messages.includes(text)); assert.equal(f.script.calls.length, 3);
  assert.deepEqual(await fresh.considerSeven({ requestId: 'old-recall', selection, recall: { query: 'amber', limit: 1 } }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(f.script.calls.length, 3); f.complete();
});

test('cold inspection after revocation returns no surviving partial slots and explicit clear remains available', async t => {
  const f = await fixture(t), a = f.publish('revoked', 'Synthetic revoked role'), b = f.publish('valid', 'Synthetic valid role');
  f.instance.replaceContextGrant(grant([a.ref, b.ref]));
  f.instance.retainWorkingStateContinuation({ ...emptySlots(), goal: a.ref, nextStep: b.ref });
  f.instance.revokeSource({ nativeId: 'revoked', sourceRef: a.sourceRef });
  assert.equal(f.instance.snapshot().state, 'RUN_ENDED');
  assert.throws(() => f.instance.inspectWorkingStateContinuation(), code('CLOSED'));
  await f.instance.close();
  const fresh = await f.open(f.instance.descriptor.scopeId, [a.ref, b.ref]), report = fresh.inspectWorkingStateContinuation();
  assert.equal(report.status, 'NEEDS_RESELECT'); assert.deepEqual(report.roles, [{ role: 'goal', reason: 'SOURCE_UNAVAILABLE' }]);
  assert.deepEqual(Object.keys(report).sort(), ['asOf', 'roles', 'status']);
  assert(!JSON.stringify(report).includes(a.ref.id)); assert(!JSON.stringify(report).includes(b.ref.id));
  assert.equal(fresh.clearWorkingStateContinuation().status, 'CLEARED');
  assert.equal(fresh.inspectWorkingStateContinuation().status, 'ABSENT');
  assert.equal(fresh.snapshot().live.state, 'AWAY'); assert.equal(f.script.calls.length, 0); f.complete();
});

test('continuation refuses paused, logical-busy, held-after-abort and closed hosts without touching its Store seam', async t => {
  const f = await fixture(t), ref = f.publish('held', 'Synthetic held goal').ref;
  f.instance.replaceContextGrant(grant([ref]));
  const methods = [
    () => f.instance.retainWorkingStateContinuation({ ...emptySlots(), goal: ref }),
    () => f.instance.inspectWorkingStateContinuation(), () => f.instance.clearWorkingStateContinuation(),
  ];
  const spies = ['retainWorkingStateContinuation', 'inspectWorkingStateContinuation', 'clearWorkingStateContinuation']
    .map(name => t.mock.method(MemoryStore.prototype, name as 'inspectWorkingStateContinuation'));
  const refused = (reason: string) => { for (const method of methods) assert.throws(method, code(reason)); };
  f.instance.pause(); refused('PAUSED'); f.instance.resume();
  const held = f.script.hold(decision('ENTER'));
  const pending = f.instance.consider({ requestId: 'held', selection: f.instance.select(emptySlots()) });
  await until(() => f.script.gates.length === 1);
  try {
    refused('BUSY'); f.instance.pause(); assert.equal((await pending).kind, 'UNKNOWN');
    refused('PAUSED'); f.instance.resume(); refused('BUSY');
    assert.equal(f.instance.snapshot().live.actualPending, true);
    assert.equal(f.instance.snapshot().live.callsConsumed, 1);
    assert(spies.every(spy => spy.mock.callCount() === 0));
  } finally { held.release(); await f.idle(); }
  assert.equal(f.instance.inspectWorkingStateContinuation().status, 'ABSENT');
  await f.instance.close(); refused('CLOSED'); assert.equal(f.script.calls.length, 1); f.complete();
});

for (const operation of ['retainWorkingStateContinuation', 'inspectWorkingStateContinuation', 'clearWorkingStateContinuation'] as const)
  for (const callback of ['reentry', 'pause-resume'] as const)
    test(`continuation ${operation} refuses a ${callback} callback after native return without inventing rollback`, async t => {
      const f = await fixture(t), ref = f.publish('callback', 'Synthetic callback role').ref, slots = { ...emptySlots(), goal: ref };
      f.instance.replaceContextGrant(grant([ref])); f.instance.retainWorkingStateContinuation(slots);
      const native = MemoryStore.prototype[operation];
      let armed = true, hits = 0;
      t.mock.method(MemoryStore.prototype, operation, function(this: MemoryStore, input: never) {
        const result = Reflect.apply(native, this, [input]);
        if (armed) {
          armed = false; hits++;
          if (callback === 'reentry') assert.throws(() => f.instance.replaceContextGrant(grant([])), code('BUSY'));
          else { f.instance.pause(); f.instance.resume(); }
        }
        return result;
      });
      assert.throws(() => operation === 'retainWorkingStateContinuation'
        ? f.instance.retainWorkingStateContinuation({ ...emptySlots(), nextStep: ref })
        : f.instance[operation](), code('CONTINUATION_REFUSED'));
      assert.equal(hits, 1); assert.equal(f.script.calls.length, 0);
      const durable = f.instance.inspectWorkingStateContinuation();
      if (operation === 'clearWorkingStateContinuation') assert.equal(durable.status, 'ABSENT');
      else {
        assert.equal(durable.status, 'RESELECTABLE');
        assert.deepEqual(durable.slots, operation === 'retainWorkingStateContinuation' ? { ...emptySlots(), nextStep: ref } : slots);
      }
      assert.equal(f.instance.snapshot().live.state, 'AWAY'); f.complete();
    });

test('continuation inspection does not repair a permanently fenced private working state', async t => {
  const f = await fixture(t), ref = f.publish('inside', 'Synthetic retained role').ref, outside = f.publish('outside', 'Synthetic excluded role').ref;
  f.instance.replaceContextGrant(grant([ref]));
  f.instance.retainWorkingStateContinuation({ ...emptySlots(), goal: ref });
  assert.throws(() => f.instance.select({ ...emptySlots(), goal: outside }), code('SELECTION_REFUSED'));
  const intent = f.instance.inspectWorkingStateContinuation(); assert.equal(intent.status, 'RESELECTABLE');
  assert.throws(() => f.instance.select(intent.slots), code('SELECTION_REFUSED'));
  assert.equal(f.instance.snapshot().state, 'OPEN'); assert.equal(f.script.calls.length, 0); f.complete();
});

for (const operation of ['retain', 'inspect', 'inspect-ungranted', 'clear'] as const)
  test(`native host continuation ${operation} does not materialize artifact-only bodies and still rejects expiry`, async t => {
    const root = tempRoot(), script = scriptedRaw(), memory = admission(), wall = createManualLiveChoiceClock(100_000);
    const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-authority' });
    const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
      storageDomain: 'synthetic-storage', authority, keys: generateKeySet() }, 8, { clock: { wall: wall.read, monotonic: wall.read } });
    const store = vault.store, scope = store.setLearningConsent(store.ensureScope(WHO), true);
    const marker = 'SYNTHETIC_HOST_ARTIFACT_ONLY_BODY';
    const event = (id: string, text: string) => store.acceptEvent(scope, { source: 'synthetic', eventKey: id,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: text, occurredAt: null } });
    const a = publish(store, scope, [event('a', 'Synthetic granted role')]);
    const b = publish(store, scope, [event('b', marker)], { ...claim, statement: marker, validTo: 100_010 });
    const job = store.beginJob(scope, [b], 'training'), lease = store.claimLease(scope, job.id);
    const artifact = store.registerArtifact(scope, job.id, lease.token, { sha256: 'e'.repeat(64), implementation: 'synthetic-only' });
    const run = store.activateArtifact(scope, artifact.id), slots = { ...emptySlots(), goal: a };
    store.retainWorkingStateContinuation({ run, identity: WHO, grantedRefs: [a], slots });
    const service = createChatHttpService({ publicOrigin: 'https://localhost:7777',
      sender: { id: 'sender', displayName: 'Synthetic sender' }, channel: { id: 'channel', displayName: 'Synthetic channel' } });
    const host = createPublishedMemoryLiveChoiceHost({ vault, run, identity: WHO, service,
      route: { lease: 'synthetic', senderId: 'sender', channelId: 'channel', decide: true, takeInput: false, express: true },
      contextGrant: grant(operation === 'inspect-ungranted' ? [] : [a]), raw: script.raw, memory,
      resources: new InteractionResources(new RequestBudget({ total: 8, hourly: 8, daily: 8 })), timeoutMs: 5000 });
    const complete = cleanup(t, root, async () => {
      host.close(); service.owner.close(); await until(() => !host.snapshot().actualPending);
      vault.close(); authority.close(); memory.close();
    });
    const prepare = DatabaseSync.prototype.prepare; let bodyRows = 0;
    const observe = (row: unknown) => {
      if (row !== null && typeof row === 'object' && 'body' in row && typeof row.body === 'string' && row.body.includes(marker)) bodyRows++;
    };
    t.mock.method(DatabaseSync.prototype, 'prepare', function(this: DatabaseSync, sql: string) {
      const statement = prepare.call(this, sql), get = statement.get.bind(statement), all = statement.all.bind(statement), iterate = statement.iterate.bind(statement);
      statement.get = ((...parameters: SQLInputValue[]) => { const row = get(...parameters); observe(row); return row; }) as typeof statement.get;
      statement.all = ((...parameters: SQLInputValue[]) => { const rows = all(...parameters); rows.forEach(observe); return rows; }) as typeof statement.all;
      statement.iterate = (function* (...parameters: SQLInputValue[]) { for (const row of iterate(...parameters)) { observe(row); yield row; } }) as typeof statement.iterate;
      return statement;
    });
    assert.equal(store.read(scope, b)?.statement, marker); const positiveControl = bodyRows;
    assert(positiveControl > 0); bodyRows = 0;
    const invoke = () => operation === 'retain' ? host.retainWorkingStateContinuation(slots)
      : operation === 'clear' ? host.clearWorkingStateContinuation() : host.inspectWorkingStateContinuation();
    const result = invoke();
    assert.equal(result.status, operation === 'retain' ? 'UNCHANGED' : operation === 'clear' ? 'CLEARED'
      : operation === 'inspect-ungranted' ? 'NEEDS_RESELECT' : 'RESELECTABLE');
    t.diagnostic(`HOST_BODY_OBSERVER ${JSON.stringify({ operation, positiveControl, limitedOperation: bodyRows })}`);
    assert.equal(bodyRows, 0, 'host precheck must not read artifact-only bodies before the restricted native module');
    wall.advanceTo(100_010); bodyRows = 0;
    if (operation.startsWith('inspect')) {
      const expired = host.inspectWorkingStateContinuation(); assert.equal(expired.status, 'REFUSED'); assert.equal(expired.reason, 'RUN_UNAVAILABLE');
    } else assert.throws(invoke, code('STALE_SOURCE'));
    assert.equal(bodyRows, 0); assert.equal(script.calls.length, 0); complete();
  });
