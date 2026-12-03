import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { AuthorityTransaction } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { MemoryStore } from '../src/store.ts';
import { createSleepSyntheticIngress } from '../src/sleep-synthetic-ingress.ts';
import type { SleepSyntheticBinding, SleepSyntheticIngress, SleepSyntheticIngressConfig } from '../src/sleep-synthetic-ingress.ts';
import { SLEEP_TASK_NOTICE, validateSleepTaskContract } from '../src/sleep-task-contract.ts';
import type { SleepTaskContract, SleepTaskDestination, SleepTaskDisclosure } from '../src/sleep-task-contract.ts';
import { canonical, hash } from '../src/wf1-json.ts';
import { claim, publish } from './retrieval-fixtures.ts';
import type { SourceRef } from '../src/contracts.ts';

const identity = { tenantId:'synthetic-sleep', subjectId:'synthetic-subject', personaId:'synthetic-persona', relationshipId:'synthetic-contact' };
const epochWall = 100_000;
const evidence = { speakerId:identity.subjectId, speakerRole:'subject' as const, mode:'self_report' as const,
  selectedText:'SYNTHETIC SOURCE: a fixture, not a real experience.', occurredAt:null };

function disclosure(task:SleepTaskContract):SleepTaskDisclosure {
  return { version:1, kind:'sleep_task_disclosure', taskId:task.taskId, instanceId:task.instanceId,
    taskDigest:task.taskDigest, rulesVersion:task.rules.version, rulesDigest:hash(canonical(task.rules)), notice:SLEEP_TASK_NOTICE };
}
function seal(task:SleepTaskContract):void {
  const { taskDigest:previous, ...body } = task;
  assert.equal(typeof previous, 'string'); task.taskDigest = hash(canonical(body));
}
function taskOf():SleepTaskContract {
  const task:SleepTaskContract = { version:1, kind:'sleep_task_contract', taskId:'synthetic-task', instanceId:'synthetic-instance',
    mode:'synthetic-prototype', replayPurpose:'dream-regularization', memory_write:'forbidden',
    rules:{ version:'synthetic-v1', implementationDigest:hash('synthetic implementation'), configurationDigest:hash('synthetic fixed configuration') },
    samples:[{ id:'synthetic-sample', contentKind:'dream', generatorInstanceId:'synthetic-instance',
      text:'SYNTHETIC DREAM: a blue moon made of paper; never a factual memory.' }], taskDigest:'0'.repeat(64) };
  seal(task); return task;
}
type ExpiryPath = 'none'|'source'|'ancestor'|'artifact';
function fixture(context:TestContext, options:{ expiryPath?:ExpiryPath; passive?:boolean; learning?:boolean } = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'galatea-sleep-synthetic-ingress-'));
  context.diagnostic('Synthetic fixture retained: ' + directory);
  const authority = LocalSqliteAuthority.create({ directory:join(directory, 'authority'), authorityId:'synthetic', custodyDomain:'authority' });
  const wall = createManualLiveChoiceClock(epochWall), monotonic = createManualLiveChoiceClock(0);
  const vault = AnchoredVault.create({ directory:join(directory, 'vault'), vaultId:'synthetic', identity:'synthetic',
    storageDomain:'vault', authority, keys:generateKeySet() }, 8,
  { clock:{ wall:options.passive === false ? () => wall.sample() : wall.sample, monotonic:monotonic.read } });
  const store = vault.store, path = options.expiryPath ?? 'none';
  let scope = store.ensureScope(identity);
  if (path === 'artifact' || options.learning) scope = store.setLearningConsent(scope, true);
  const rootReceipt = store.acceptEvent(scope, { source:'synthetic', eventKey:'root', evidence });
  const root:SourceRef = { id:rootReceipt.id, revision:rootReceipt.revision };
  const short = publish(store, scope, [root], { ...claim, validTo:epochWall + 100 });
  const ref = path === 'source' ? short : publish(store, scope, [path === 'ancestor' ? short : root], claim);
  const activate = (source:SourceRef) => {
    const job = store.beginJob(scope, [source], 'training'), lease = store.claimLease(scope, job.id);
    const artifact = store.registerArtifact(scope, job.id, lease.token, { sha256:'a'.repeat(64), implementation:'synthetic metadata only' });
    return store.activateArtifact(scope, artifact.id);
  };
  const run = path === 'artifact' ? activate(publish(store, scope, [short], claim)) : store.beginRun(scope);
  const task = taskOf(), rawTask = JSON.stringify(task), rawDisclosure = JSON.stringify(disclosure(task));
  const head = vault.head, controller = new AbortController();
  let calls = 0, permitted = true, expiresAt = epochWall + 500;
  let hook:((binding:SleepSyntheticBinding) => void) | undefined;
  let latestBinding:SleepSyntheticBinding | undefined;
  const config:SleepSyntheticIngressConfig = {
    vault, run, identity:{ ...identity },
    instance:{ id:task.instanceId, vaultInstanceId:head.instanceId, ownerEpoch:head.ownerEpoch },
    task:{ id:task.taskId, digest:task.taskDigest, sampleId:task.samples[0]!.id, source:{ ...ref } },
    readCurrent(binding) { calls++; latestBinding = binding; hook?.(binding); return { binding, probeAllowed:permitted, signal:controller.signal, expiresAt }; },
  };
  context.after(() => { vault.close(); authority.close(); });
  return { directory, authority, vault, store, scope, root, ref, short, run, task, rawTask, rawDisclosure, config, controller, wall,
    activate, open:(patch:Partial<SleepSyntheticIngressConfig> = {}) => createSleepSyntheticIngress({ ...config, ...patch }),
    calls:() => calls, binding:() => latestBinding,
    permit:(value:boolean) => { permitted = value; }, expires:(value:number) => { expiresAt = value; },
    hook:(value:(binding:SleepSyntheticBinding) => void) => { hook = value; },
  };
}
function watchWrites(context:TestContext) {
  const writes:string[] = [];
  for (const name of ['acceptEvent','beginJob','beginSelectedExtraction','claimLease','propose','publish','registerArtifact',
    'activateArtifact','beginRun','ensureScope','reviseEvent','revoke','purge','setLearningConsent','abandonJob'] as const) {
    const original = MemoryStore.prototype[name];
    context.mock.method(MemoryStore.prototype, name, function(this:MemoryStore, ...args:unknown[]) {
      writes.push(name); return Reflect.apply(original, this, args);
    });
  }
  return writes;
}
function receive(ingress:SleepSyntheticIngress, setup:ReturnType<typeof fixture>) {
  return ingress.receive(setup.rawTask, setup.rawDisclosure, 'dream-replay');
}
function rejected(result:ReturnType<SleepSyntheticIngress['receive']>, code?:string) {
  assert.equal(result.kind, 'REFUSED');
  if (code !== undefined) assert.equal(result.code, code);
}

test('one fixed task reaches only the RAM probe; repeated explicit checks are not durable once or learning', context => {
  const setup = fixture(context), ingress = setup.open(), before = setup.store.snapshot(), writes = watchWrites(context);
  const result = receive(ingress, setup);
  assert.deepEqual(result, { kind:'PROBE_ACCEPTED', ordinal:1, destination:'dream-replay', memory_write:'forbidden',
    assurance:'NOT_AUTHENTICATED', disclosureDelivery:'NOT_VERIFIED', permissions:'UNKNOWN',
    execution:'NOT_AUTHORIZED', learningEffect:'NOT_EVALUATED', factAuthority:'NONE',
    data:{ contract:setup.task, disclosure:disclosure(setup.task), source:setup.ref } });
  assert.ok(Object.isFrozen(result)); assert.ok(Object.isFrozen(setup.binding()!.task.source));
  assert.deepEqual(ingress.snapshot(), { state:'OPEN', accepted:1 });
  assert.equal(receive(ingress, setup).kind, 'PROBE_ACCEPTED');
  assert.equal(ingress.snapshot().accepted, 2);
  assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  assert.equal(result.kind, 'PROBE_ACCEPTED');
  assert.ok(Object.isFrozen(result.data)); assert.ok(Object.isFrozen(result.data.contract.samples[0]));
  assert.ok(Object.isFrozen(result.data.disclosure)); assert.ok(Object.isFrozen(result.data.source));
  assert.equal(JSON.stringify(result).includes(setup.task.samples[0]!.text), true);
  assert.equal(JSON.stringify(result).includes(evidence.selectedText), false);
  assert.equal(JSON.stringify(result).includes(claim.statement), false);
});

test('origin and instance binding: another native vault, borrowed methods, and an unrelated scope cannot transplant a task', async context => {
  for (const scenario of ['vault-map','foreign-run','logical-instance','scope-identity','borrowed-method'] as const) await context.test(scenario, child => {
    const first = fixture(child), second = fixture(child);
    const before = second.store.snapshot(), writes = watchWrites(child);
    if (scenario === 'vault-map') {
      assert.throws(() => second.open({ instance:first.config.instance }), /SLEEP_INGRESS_CONFIG/u);
    } else {
      const ingress = scenario === 'foreign-run' ? second.open({ run:first.run })
        : scenario === 'logical-instance' ? second.open({ instance:{ ...second.config.instance, id:'different-instance' } })
          : scenario === 'scope-identity' ? second.open({ identity:{ ...identity, relationshipId:'different-relationship' } }) : second.open();
      const result = scenario === 'borrowed-method'
        ? ingress.receive.call(first.open(), second.rawTask, second.rawDisclosure, 'dream-replay') : receive(ingress, second);
      rejected(result); assert.equal(ingress.snapshot().accepted, 0);
    }
    assert.deepEqual(second.store.snapshot(), before); assert.deepEqual(writes, []);
  });
});

test('task, rules, disclosure and sample identities stay pinned even when untrusted JSON is validly rehashed', async context => {
  for (const changed of ['task','text','rules','instance','sample','extra-sample','stale-disclosure','delivered-label'] as const) await context.test(changed, child => {
    const setup = fixture(child), ingress = setup.open(), candidate = structuredClone(setup.task);
    if (changed === 'task') candidate.taskId = 'replacement-task';
    if (changed === 'text') candidate.samples[0]!.text += ' New synthetic assertion.';
    if (changed === 'rules' || changed === 'stale-disclosure') candidate.rules.configurationDigest = hash('other configuration');
    if (changed === 'instance') { candidate.instanceId = 'other-instance'; candidate.samples[0]!.generatorInstanceId = 'other-instance'; }
    if (changed === 'sample') candidate.samples[0]!.id = 'replacement-sample';
    if (changed === 'extra-sample') candidate.samples.push({ ...candidate.samples[0]!, id:'second-sample' });
    seal(candidate);
    const notice = changed === 'stale-disclosure' ? JSON.parse(setup.rawDisclosure) as SleepTaskDisclosure : disclosure(candidate);
    const encodedNotice = JSON.stringify(changed === 'delivered-label' ? { ...notice, delivered:true } : notice);
    if (changed !== 'stale-disclosure' && changed !== 'delivered-label')
      assert.equal(validateSleepTaskContract(JSON.stringify(candidate), encodedNotice, 'dream-replay').status, 'DECLARATION_VALID_ONLY');
    const before = setup.store.snapshot(), writes = watchWrites(child);
    rejected(ingress.receive(JSON.stringify(candidate), encodedNotice, 'dream-replay'));
    assert.equal(ingress.snapshot().accepted, 0); assert.equal(setup.calls(), 0);
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  });
});

test('sample-to-source mapping is copied at bind; event-only refs do not satisfy the published-memory boundary', async context => {
  for (const scenario of ['caller-replaces-ref','event-only','unpublished','wrong-revision','other-scope','cross-store-ref'] as const) await context.test(scenario, child => {
    const setup = fixture(child), other = fixture(child);
    let source = setup.ref;
    if (scenario === 'event-only') source = setup.root;
    if (scenario === 'cross-store-ref') source = other.ref;
    if (scenario === 'wrong-revision') source = { ...setup.ref, revision:setup.ref.revision + 1 };
    if (scenario === 'unpublished') {
      const job = setup.store.beginJob(setup.scope, [setup.root]), lease = setup.store.claimLease(setup.scope, job.id);
      setup.store.propose(setup.scope, job.id, lease.token, claim); source = { id:job.id, revision:1 };
    }
    if (scenario === 'other-scope') {
      const scope = setup.store.ensureScope({ ...identity, relationshipId:'another-contact' });
      const event = setup.store.acceptEvent(scope, { source:'synthetic', eventKey:'other-root', evidence });
      source = publish(setup.store, scope, [event]);
    }
    const ingress = setup.open({ task:{ ...setup.config.task, source } });
    if (scenario === 'caller-replaces-ref') {
      (setup.config.task.source as SourceRef).id = setup.short.id;
      setup.store.revoke(setup.scope, setup.ref);
    }
    const before = setup.store.snapshot(), writes = watchWrites(child);
    rejected(receive(ingress, setup)); assert.equal(ingress.snapshot().accepted, 0);
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  });
});

test('fact destinations deny the entire ingress before parsing, authority or Store access, including stripped derivatives', context => {
  const setup = fixture(context), ingress = setup.open(), before = setup.store.snapshot(), writes = watchWrites(context);
  let reads = 0;
  const original = setup.authority.transaction.bind(setup.authority);
  context.mock.method(setup.authority, 'transaction', <Value>(body:(tx:AuthorityTransaction) => Value):Value => { reads++; return original(body); });
  for (const body of [setup.rawTask, 'malformed JSON', JSON.stringify({ selectedText:'SYNTHETIC derived fact', mode:'self_report' }),
    JSON.stringify({ text:'SYNTHETIC derived observation', contentKind:'observation' })]) {
    rejected(ingress.receive(body, 'malformed disclosure', 'external-factual-memory'), 'FACT_MEMORY_FORBIDDEN');
  }
  rejected(ingress.receive(setup.rawTask, setup.rawDisclosure, 'training' as SleepTaskDestination), 'INVALID_DESTINATION');
  assert.equal(reads, 0); assert.equal(setup.calls(), 0); assert.equal(ingress.snapshot().accepted, 0);
  assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
});

test('revocation, correction, purge, consent, runtime and active artifact changes cannot renew the original run', async context => {
  for (const change of ['source','ancestor','correction','purge','consent','runtime','artifact'] as const) await context.test(change, child => {
    const setup = fixture(child, { learning:true, expiryPath:change === 'ancestor' ? 'ancestor' : change === 'artifact' ? 'artifact' : 'none' });
    const unrelated = setup.store.acceptEvent(setup.scope, { source:'synthetic', eventKey:'unrelated', evidence });
    const ingress = setup.open(); assert.equal(receive(ingress, setup).kind, 'PROBE_ACCEPTED');
    if (change === 'source') setup.store.revoke(setup.scope, setup.ref);
    if (change === 'ancestor') setup.store.revoke(setup.scope, setup.short);
    if (change === 'correction') setup.store.reviseEvent(setup.scope, setup.root, { ...evidence, selectedText:'SYNTHETIC corrected source' });
    if (change === 'purge') setup.store.purge(setup.scope);
    if (change === 'consent') setup.store.setLearningConsent(setup.scope, false);
    if (change === 'runtime') setup.store.revoke(setup.scope, unrelated);
    if (change === 'artifact') setup.activate(setup.ref);
    const before = setup.store.snapshot(), writes = watchWrites(child);
    rejected(receive(ingress, setup)); assert.equal(ingress.snapshot().accepted, 1);
    assert.equal(ingress.snapshot().state, 'FENCED');
    rejected(receive(ingress, setup), 'FENCED'); assert.equal(ingress.snapshot().accepted, 1);
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  });
});

test('the actual final authority read is charged to permission, source, ancestor and active-artifact expiry', async context => {
  const run = (child:TestContext, timer:'permission'|Exclude<ExpiryPath, 'none'>|'abort'|'pause', tripAt:number) => {
    const path:ExpiryPath = timer === 'source' || timer === 'ancestor' || timer === 'artifact' ? timer : 'none';
    const setup = fixture(child, { expiryPath:path }), ingress = setup.open();
    const before = setup.store.snapshot(), writes = watchWrites(child);
    let reads = 0, watching = true, tripped = false;
    const original = setup.authority.transaction.bind(setup.authority);
    child.mock.method(setup.authority, 'transaction', <Value>(body:(tx:AuthorityTransaction) => Value):Value => {
      const value = original(body);
      if (watching && ++reads === tripAt) {
        tripped = true;
        if (timer === 'abort') setup.controller.abort();
        else if (timer === 'pause') ingress.pause();
        else setup.wall.advanceTo(epochWall + (timer === 'permission' ? 500 : 100));
      }
      return value;
    });
    const result = receive(ingress, setup); watching = false;
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
    return { result, reads, tripped, accepted:ingress.snapshot().accepted };
  };
  for (const timer of ['permission','source','ancestor','artifact','abort','pause'] as const) await context.test(timer, async child => {
    let lastRead = 0;
    await child.test('control', control => {
      const value = run(control, timer, Infinity);
      assert.equal(value.result.kind, 'PROBE_ACCEPTED'); assert.equal(value.accepted, 1);
      assert.ok(value.reads > 0); lastRead = value.reads;
    });
    await child.test('last-read refusal', negative => {
      const value = run(negative, timer, lastRead);
      assert.equal(value.tripped, true); rejected(value.result); assert.equal(value.accepted, 0);
    });
  });
});

test('permission is explicit, bound to the current ingress and cancellable without callbacks after Store reads', async context => {
  for (const denial of ['missing','true-only','not-permitted','binding-copy','aborted','promise','throws'] as const) await context.test(denial, child => {
    const setup = fixture(child);
    if (denial === 'missing') {
      assert.throws(() => setup.open({ readCurrent:undefined as never }), /SLEEP_INGRESS_CONFIG/u); return;
    }
    const ingress = setup.open({ readCurrent(binding) {
      if (denial === 'true-only') return true;
      if (denial === 'throws') throw Error('SYNTHETIC_PRIVATE_FAILURE');
      if (denial === 'promise') return Promise.reject(Error('SYNTHETIC_ASYNC_PERMISSION'));
      if (denial === 'aborted') setup.controller.abort();
      return { binding:denial === 'binding-copy' ? structuredClone(binding) : binding,
        probeAllowed:denial !== 'not-permitted', signal:setup.controller.signal, expiresAt:epochWall + 500 };
    } });
    const before = setup.store.snapshot(), writes = watchWrites(child);
    const result = receive(ingress, setup); rejected(result, 'AUTHORITY_DENIED');
    assert.equal(ingress.snapshot().accepted, 0); assert.equal(JSON.stringify(result).includes('PRIVATE'), false);
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  });
});

test('withdrawal, native pause, reentry, close and copied results cannot authorize another acceptance', async context => {
  for (const scenario of ['withdraw','pause','reentry','close','copied-result'] as const) await context.test(scenario, child => {
    const setup = fixture(child), ingress = setup.open();
    const first = receive(ingress, setup); assert.equal(first.kind, 'PROBE_ACCEPTED');
    if (scenario === 'withdraw') { setup.permit(false); setup.controller.abort(); }
    if (scenario === 'pause') ingress.pause();
    if (scenario === 'close') ingress.close();
    let nested = 0;
    if (scenario === 'reentry') setup.hook(() => { nested++; rejected(receive(ingress, setup), 'BUSY'); });
    const before = setup.store.snapshot(), writes = watchWrites(child);
    const result = scenario === 'copied-result'
      ? ingress.receive(first as unknown as string, setup.rawDisclosure, 'dream-replay') : receive(ingress, setup);
    rejected(result); assert.equal(ingress.snapshot().accepted, 1);
    if (scenario === 'reentry') assert.equal(nested, 1);
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  });
});

test('original native time and methods are mandatory; facade clock/getter substitutions grant no authority', context => {
  const opaque = fixture(context, { passive:false });
  assert.throws(() => opaque.open(), /SLEEP_INGRESS_CONFIG/u);
  const setup = fixture(context), before = setup.store.snapshot();
  let substitutions = 0;
  Object.defineProperty(setup.vault, 'store', { configurable:true, get() { substitutions++; throw Error('SHADOW_STORE_GETTER'); } });
  Object.defineProperty(setup.vault, 'receiptWallTime', { get() { substitutions++; return () => 0; } });
  Object.defineProperty(setup.vault, 'head', { get() { substitutions++; throw Error('SHADOW_HEAD'); } });
  for (const method of ['scope','retrievalSnapshotForRun','receiptSourceWindow'] as const)
    Object.defineProperty(setup.store, method, { value:() => { substitutions++; throw Error('SHADOW_STORE'); } });
  try {
    const ingress = setup.open(), writes = watchWrites(context);
    assert.equal(receive(ingress, setup).kind, 'PROBE_ACCEPTED'); assert.equal(substitutions, 0);
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  } finally { Reflect.deleteProperty(setup.vault, 'store'); }
});


test('already expired selected-source and active-artifact closure cannot be revived by a later permit', async context => {
  for (const expiryPath of ['source','ancestor','artifact'] as const) await context.test(expiryPath, child => {
    const setup = fixture(child, { expiryPath }), ingress = setup.open();
    setup.wall.advanceTo(epochWall + 100);
    const before = setup.store.snapshot(), writes = watchWrites(child);
    rejected(receive(ingress, setup));
    assert.equal(ingress.snapshot().accepted, 0); assert.equal(ingress.snapshot().state, 'FENCED');
    assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
  });
});

test('an old acceptance and copied validation do not renew an expired permission', context => {
  const setup = fixture(context), ingress = setup.open();
  const first = receive(ingress, setup); assert.equal(first.kind, 'PROBE_ACCEPTED');
  const validation = structuredClone(validateSleepTaskContract(setup.rawTask, setup.rawDisclosure, 'dream-replay'));
  rejected(ingress.receive(validation as unknown as string, setup.rawDisclosure, 'dream-replay'), 'INVALID_DECLARATION');
  assert.equal(setup.calls(), 1);
  setup.wall.advanceTo(epochWall + 500);
  const before = setup.store.snapshot(), writes = watchWrites(context);
  rejected(receive(ingress, setup), 'EXPIRED');
  assert.equal(ingress.snapshot().accepted, 1); assert.equal(setup.calls(), 2);
  assert.equal(first.ordinal, 1); assert.equal(first.factAuthority, 'NONE');
  assert.deepEqual(setup.store.snapshot(), before); assert.deepEqual(writes, []);
});

test('mutable host callback changes are observed before any successful acceptance', async context => {
  for (const mutation of ['abort','pause','close','revoke','expire'] as const) await context.test(mutation, child => {
    const setup = fixture(child), ingress = setup.open();
    setup.hook(() => {
      if (mutation === 'abort') setup.controller.abort();
      if (mutation === 'pause') ingress.pause();
      if (mutation === 'close') ingress.close();
      if (mutation === 'revoke') setup.store.revoke(setup.scope, setup.ref);
      if (mutation === 'expire') setup.wall.advanceTo(epochWall + 500);
    });
    rejected(receive(ingress, setup)); assert.equal(ingress.snapshot().accepted, 0);
  });
});


test('clock regression is refused from construction and from an earlier successful receive', context => {
  // Fault injection replaces the process wall only before project modules capture it in a fresh child.
  // The public ingress still has no injected-clock option; no production process or clock is changed.
  const url = (relative:string) => JSON.stringify(new URL(relative, import.meta.url).href);
  const code = `
    import assert from 'node:assert/strict';
    import { mkdtempSync } from 'node:fs';
    import { tmpdir } from 'node:os';
    import { join } from 'node:path';
    let at = ${epochWall};
    const originalNow = Date.now;
    Date.now = () => at;
    const [{ AnchoredVault }, { LocalSqliteAuthority }, { generateKeySet }, { createSleepSyntheticIngress }] = await Promise.all([
      import(${url('../src/anchored-vault.ts')}), import(${url('../src/local-sqlite-authority.ts')}),
      import(${url('../src/anchored-codec.ts')}), import(${url('../src/sleep-synthetic-ingress.ts')})
    ]);
    Date.now = originalNow;
    const directories = [];
    for (const previousAcceptance of [false, true]) {
      at = ${epochWall};
      const directory = mkdtempSync(join(tmpdir(), 'galatea-sleep-ingress-clock-fault-'));
      directories.push(directory);
      const authority = LocalSqliteAuthority.create({ directory:join(directory, 'authority'), authorityId:'synthetic', custodyDomain:'authority' });
      const vault = AnchoredVault.create({ directory:join(directory, 'vault'), vaultId:'synthetic', identity:'synthetic',
        storageDomain:'vault', authority, keys:generateKeySet() }, 8);
      try {
        const store = vault.store, identity = ${JSON.stringify(identity)}, task = ${JSON.stringify(taskOf())};
        const scope = store.ensureScope(identity);
        const root = store.acceptEvent(scope, { source:'synthetic', eventKey:'root', evidence:${JSON.stringify(evidence)} });
        const job = store.beginJob(scope, [root]), lease = store.claimLease(scope, job.id);
        store.propose(scope, job.id, lease.token, ${JSON.stringify(claim)});
        const source = { id:store.publish(scope, job.id, lease.token).id, revision:1 }, run = store.beginRun(scope), head = vault.head;
        const controller = new AbortController();
        const ingress = createSleepSyntheticIngress({ vault, run, identity,
          instance:{ id:task.instanceId, vaultInstanceId:head.instanceId, ownerEpoch:head.ownerEpoch },
          task:{ id:task.taskId, digest:task.taskDigest, sampleId:task.samples[0].id, source },
          readCurrent(binding) { return { binding, probeAllowed:true, signal:controller.signal, expiresAt:${epochWall + 500} }; }
        });
        const receive = () => ingress.receive(JSON.stringify(task), ${JSON.stringify(JSON.stringify(disclosure(taskOf())))}, 'dream-replay');
        if (previousAcceptance) {
          at += 5;
          assert.equal(receive().kind, 'PROBE_ACCEPTED');
        }
        at -= 1;
        assert.deepEqual(receive(), { kind:'REFUSED', code:'CLOCK_UNAVAILABLE' });
        assert.deepEqual(ingress.snapshot(), { state:'FENCED', accepted:previousAcceptance ? 1 : 0 });
      } finally { vault.close(); authority.close(); }
    }
    process.stdout.write(JSON.stringify(directories));
  `;
  const child = spawnSync(process.execPath, ['--input-type=module', '--eval', code], { encoding:'utf8', timeout:20_000 });
  assert.equal(child.error, undefined); assert.equal(child.status, 0, child.stderr);
  const directories:unknown = JSON.parse(child.stdout);
  assert.ok(Array.isArray(directories)); assert.equal(directories.length, 2);
  context.diagnostic('Retained clock-fault fixtures: ' + child.stdout);
});

test('unsafe original passive time is refused at binding and use', async context => {
  for (const phase of ['binding','receive'] as const) await context.test(phase, child => {
    const setup = fixture(child);
    const ingress = phase === 'receive' ? setup.open() : null;
    setup.wall.advanceTo(epochWall + 0.5);
    if (ingress === null) assert.throws(() => setup.open(), /SLEEP_INGRESS_CONFIG/u);
    else { rejected(receive(ingress, setup), 'CLOCK_UNAVAILABLE'); assert.equal(ingress.snapshot().accepted, 0); }
  });
});
