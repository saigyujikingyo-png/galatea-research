import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { MemoryStore } from '../src/store.ts';
import type { Epoch, Evidence, Proposal, ScopeIdentity, SourceRef } from '../src/contracts.ts';
import { createPrivateWorkingState } from '../src/private-working-state.ts';
import type { PrivateWorkingState, WorkingStateContext, WorkingStateSelection, WorkingStateSlots } from '../src/private-working-state.ts';
import { claim, graph, identity, publish } from './retrieval-fixtures.ts';

// All bodies, identities, permissions and execution callbacks in this file are synthetic.
// A true fixture validator is not an implementation of a production permission source.
const who: ScopeIdentity = { ...identity, tenantId: 'synthetic-private-working-state' };
const epoch = ({ id, generation, consentRevision }: Epoch): Epoch => ({ id, generation, consentRevision });
const slots = (patch: Partial<WorkingStateSlots> = {}): WorkingStateSlots => ({
  goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null, ...patch,
});
type Validator = (context: WorkingStateContext) => unknown;
type HookPoint = 'access-before' | 'access-after' | 'clock';

function fixture(t: TestContext, schemaVersion: 1 | 2 = 1) {
  let wall = 100_000, accesses = 0, clockReads = 0, persisted = 0, closed = false;
  const hooks = new Map<HookPoint, { when: () => boolean; action: () => void }>();
  function interrupt(point: HookPoint): void {
    const hook = hooks.get(point);
    if (hook?.when()) { hooks.delete(point); hook.action(); }
  }
  const store = new MemoryStore(':memory:', {
    schemaVersion,
    clock: { wall: () => { clockReads++; interrupt('clock'); return wall; }, monotonic: () => 0 },
    aroundAccess: operation => {
      accesses++; interrupt('access-before');
      const result = operation(); interrupt('access-after'); return result;
    },
    persist: () => { persisted++; },
  });
  const scope = store.ensureScope(who), owners: PrivateWorkingState[] = [];
  const closeStore = (): void => { if (!closed) { closed = true; store.close(); } };
  t.after(() => { hooks.clear(); for (const owner of owners) owner.close(); closeStore(); });
  const event = (key: string, patch: Partial<Evidence> = {}) => store.acceptEvent(scope, {
    source: 'synthetic-working-state', eventKey: key,
    evidence: { speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report',
      selectedText: 'ANCESTOR_ONLY_SYNTHETIC_BODY', occurredAt: null, ...patch },
  });
  return {
    store, scope, event, closeStore,
    memory: (refs: SourceRef[], proposal: Proposal = claim) => publish(store, scope, refs, proposal),
    setWall: (value: number) => { wall = value; },
    counts: () => ({ accesses, clockReads, persisted }),
    interrupt: (point: HookPoint, action: () => void, when = () => true) => hooks.set(point, { when, action }),
    clearInterrupts: () => hooks.clear(),
    owner: (validateCurrent: Validator = () => true, selectedEpoch: Epoch = scope, selectedIdentity: ScopeIdentity = who) => {
      const owner = createPrivateWorkingState({ store, epoch: epoch(selectedEpoch), identity: selectedIdentity, validateCurrent });
      owners.push(owner); return owner;
    },
  };
}

test('four explicitly selected roles retain original bodies, inference basis and roots without ancestor disclosure', t => {
  const f = fixture(t), root = f.event('roles');
  const goal = f.memory([root], { ...claim, kind: 'commitment', statement: 'synthetic chosen goal' });
  const conclusion = f.memory([root], { kind: 'belief', statement: 'synthetic uncertain conclusion',
    basis: 'inference', validFrom: null, validTo: 100_050 });
  const question = f.memory([root], { ...claim, statement: 'synthetic open question?' });
  const next = f.memory([root], { ...claim, kind: 'status', statement: 'synthetic next step', validTo: 100_040 });
  const outsider = f.memory([root], { ...claim, statement: 'UNSELECTED_SYNTHETIC_BODY' });
  const owner = f.owner(), selected = owner.select(slots({ goal, adoptedConclusion: conclusion, openQuestion: question, nextStep: next }));
  const view = owner.read(selected);
  assert.equal(f.scope.learningAllowed, false);
  assert.equal(view.asOf, 100_000);
  assert.deepEqual(view.authority, { ...epoch(f.scope), runtimeEpoch: f.scope.runtimeEpoch });
  for (const [role, ref] of Object.entries({ goal, adoptedConclusion: conclusion, openQuestion: question, nextStep: next })) {
    const item = view.slots[role as keyof WorkingStateSlots]!;
    assert.deepEqual(item.memory, f.store.read(f.scope, ref));
    assert.deepEqual(item.rootEventRefs, [{ id: root.id, revision: root.revision }]);
    assert(Object.isFrozen(item)); assert(Object.isFrozen(item.memory));
    assert(Object.isFrozen(item.memory.sourceRefs)); assert(Object.isFrozen(item.rootEventRefs[0]));
  }
  assert.equal(view.slots.adoptedConclusion!.memory.kind, 'belief');
  assert.equal(view.slots.adoptedConclusion!.memory.basis, 'inference');
  assert.equal(view.slots.adoptedConclusion!.memory.validTo, 100_050);
  assert(Object.isFrozen(view)); assert(Object.isFrozen(view.slots)); assert(Object.isFrozen(view.authority));
  assert.doesNotMatch(JSON.stringify(view), /ANCESTOR_ONLY|UNSELECTED_SYNTHETIC|selectedText|occurredAt/);
  assert(!JSON.stringify(view).includes(outsider.id));
  assert.deepEqual(Object.keys(selected), ['version']);
  assert(Object.isFrozen(selected));
  assert.equal(Reflect.set(view.slots.goal!.memory, 'statement', 'replacement'), false);
});

test('one memory may fill several roles while source reads remain valid and detached from caller mutation', t => {
  const f = fixture(t), ref = f.memory([f.event('shared')]);
  const seen: WorkingStateContext[] = [];
  const suppliedEpoch = epoch(f.scope), suppliedIdentity = { ...who };
  const options = { store: f.store, epoch: suppliedEpoch, identity: suppliedIdentity,
    validateCurrent: (context: WorkingStateContext) => { seen.push(context); return true; } };
  const owner = createPrivateWorkingState(options); t.after(() => owner.close());
  const input = { goal: { ...ref }, adoptedConclusion: { ...ref }, openQuestion: null, nextStep: { ...ref } };
  const selected = owner.select(input);
  input.goal.revision = 999; input.nextStep.id = 'foreign';
  suppliedEpoch.generation++; suppliedIdentity.subjectId = 'foreign'; options.validateCurrent = () => false;
  const view = owner.read(selected);
  for (const role of ['goal', 'adoptedConclusion', 'nextStep'] as const) assert.equal(view.slots[role]!.memory.id, ref.id);
  assert.equal(view.slots.openQuestion, null);
  assert(seen.some(c => c.phase === 'bind')); assert(seen.some(c => c.phase === 'select')); assert(seen.some(c => c.phase === 'read'));
  for (const context of seen) {
    assert.equal(context.purpose, 'private-working-state');
    assert.deepEqual(context.epoch, epoch(f.scope)); assert.deepEqual(context.identity, who);
    assert(Object.isFrozen(context)); assert(Object.isFrozen(context.epoch)); assert(Object.isFrozen(context.identity));
    if (context.slots) { assert(Object.isFrozen(context.slots)); if (context.slots.goal) assert(Object.isFrozen(context.slots.goal)); }
  }
});

test('a read-only bridge cannot tick endogenous mutation, fanout or persistence even with a live control cell', t => {
  let writes = 0, mutations = 0, controlWriter: ((expected: string | null, next: string) => void) | undefined;
  const store = new MemoryStore(':memory:', { schemaVersion: 2, clock: { wall: () => 100_000, monotonic: () => 0 },
    persist: () => { writes++; }, bindEndogenousWriter: writer => { controlWriter = writer; },
    endogenousMutation: encoded => { mutations++; return `${encoded}.changed`; } });
  t.after(() => store.close());
  const scope = store.ensureScope(who);
  const event = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'readonly', evidence: {
    speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'synthetic source', occurredAt: null } });
  const memory = publish(store, scope, [event]);
  assert(controlWriter); controlWriter(null, 'synthetic-control');
  const before = store.snapshot(), controlBefore = store.endogenousControl(), writesBefore = writes, mutationsBefore = mutations;
  const owner = createPrivateWorkingState({ store, epoch: epoch(scope), identity: who, validateCurrent: () => true });
  try {
    const first = owner.select(slots({ goal: memory })); owner.read(first); owner.pause();
    owner.read(owner.select(slots())); owner.close();
    assert.equal(mutations, mutationsBefore, 'validateRun/write transactions would invoke the existing mutation hook');
    assert.equal(writes, writesBefore); assert.equal(store.endogenousControl(), controlBefore);
    assert.deepEqual(store.snapshot(), before, 'no memory, job, FTS, outbox, fanout or control writes');
  } finally { owner.close(); }
});

test('empty state still performs permission and authority checks and never represents a grant', t => {
  const f = fixture(t); let allowed = true;
  const owner = f.owner(() => allowed), selected = owner.select(slots());
  assert.deepEqual(owner.read(selected).slots, slots());
  allowed = false; assert.throws(() => owner.read(selected)); allowed = true;
  assert.throws(() => owner.select(slots()), 'observed denial permanently closes the old owner');
  const other = f.owner(), empty = other.select(slots());
  f.store.purge(f.scope);
  assert.throws(() => other.read(empty)); assert.throws(() => other.select(slots()));
});

test('all scope identity components must match an existing scope; construction never creates one', t => {
  const f = fixture(t), before = f.store.snapshot();
  for (const field of ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const)
    assert.throws(() => f.owner(() => true, f.scope, { ...who, [field]: `foreign-${field}` }));
  assert.throws(() => f.owner(() => true, { ...epoch(f.scope), id: 'absent-scope' }));
  assert.deepEqual(f.store.snapshot(), before);
});

test('replacement, pause and permanent close fence opaque selections without pretending to recall returned copies', t => {
  const f = fixture(t), ref = f.memory([f.event('lifecycle')]), owner = f.owner();
  const first = owner.select(slots({ goal: ref })), retained = owner.read(first);
  const replacement = owner.select(slots({ nextStep: ref }));
  assert.throws(() => owner.read(first)); assert.equal(owner.read(replacement).slots.goal, null);
  assert.throws(() => owner.read({ ...replacement }));
  assert.throws(() => owner.read(JSON.parse(JSON.stringify(replacement)) as WorkingStateSelection));
  const foreign = f.owner(); assert.throws(() => foreign.read(replacement));
  owner.pause(); assert.throws(() => owner.read(replacement));
  const resumed = owner.select(slots({ goal: ref })); assert.equal(owner.read(resumed).slots.goal!.memory.id, ref.id);
  assert.throws(() => owner.read(replacement));
  owner.close(); owner.pause(); owner.close();
  assert.throws(() => owner.select(slots())); assert.throws(() => owner.read(resumed));
  assert.equal(retained.slots.goal!.memory.id, ref.id, 'already returned copies are historical data, not physically recallable capabilities');
});

test('a new Store boot and owner require a new selection; old handles cannot be imported', t => {
  const f = fixture(t), ref = f.memory([f.event('restart')]), owner = f.owner();
  const old = owner.select(slots({ goal: ref })), oldView = owner.read(old), image = f.store.snapshot();
  owner.close(); f.closeStore();
  const reopened = new MemoryStore(':memory:', { image, clock: { wall: () => 100_000, monotonic: () => 0 } });
  t.after(() => reopened.close());
  const scope = reopened.scope(f.scope.id);
  const fresh = createPrivateWorkingState({ store: reopened, epoch: epoch(scope), identity: who, validateCurrent: () => true });
  t.after(() => fresh.close());
  assert.throws(() => fresh.read(old)); assert.throws(() => fresh.read({ version: 1 }));
  const view = fresh.read(fresh.select(slots({ goal: ref })));
  assert(view.authority.runtimeEpoch > oldView.authority.runtimeEpoch);
  assert.equal(view.slots.goal!.memory.statement, oldView.slots.goal!.memory.statement);
});

for (const change of ['revoke', 'revise', 'purge'] as const)
test(`an observed ${change} of the selected memory's root permanently invalidates the old owner`, t => {
  const f = fixture(t), root = f.event(change), parent = f.memory([root]), leaf = f.memory([parent]);
  const owner = f.owner(), selected = owner.select(slots({ goal: leaf })); owner.read(selected);
  if (change === 'revoke') f.store.revoke(f.scope, root);
  else if (change === 'revise') f.store.reviseEvent(f.scope, root, { speakerId: who.subjectId, speakerRole: 'subject',
    mode: 'self_report', selectedText: 'synthetic corrected source', occurredAt: null });
  else f.store.purge(f.scope);
  assert.throws(() => owner.read(selected)); assert.throws(() => owner.select(slots()));
});

test('ancestor TTL is exclusive and expiry observed once cannot be undone by rolling the clock back', t => {
  const f = fixture(t), parent = f.memory([f.event('ttl')], { ...claim, validTo: 100_010 });
  const leaf = f.memory([parent]), owner = f.owner(), selected = owner.select(slots({ adoptedConclusion: leaf }));
  f.setWall(100_009); assert.equal(owner.read(selected).asOf, 100_009);
  f.setWall(100_010); assert.throws(() => owner.read(selected));
  f.setWall(100_000); assert.throws(() => owner.select(slots({ goal: leaf }))); assert.throws(() => owner.read(selected));
});

test('clock rollback alone is latched even if the same sources later become readable at a later time', t => {
  const f = fixture(t), ref = f.memory([f.event('clock')]), owner = f.owner(), selected = owner.select(slots({ goal: ref }));
  f.setWall(99_999); assert.throws(() => owner.read(selected));
  f.setWall(100_100); assert.throws(() => owner.read(selected)); assert.throws(() => owner.select(slots()));
});

test('learning consent off-on-off does not revive an old private read, while a fresh ordinary read still needs no learning grant', t => {
  const f = fixture(t), ref = f.memory([f.event('consent')]), owner = f.owner(), selected = owner.select(slots({ goal: ref }));
  const enabled = f.store.setLearningConsent(f.scope, true), disabled = f.store.setLearningConsent(enabled, false);
  assert.equal(disabled.learningAllowed, false);
  assert.throws(() => owner.read(selected)); assert.throws(() => owner.select(slots()));
  const fresh = f.owner(() => true, disabled);
  assert.equal(fresh.read(fresh.select(slots({ goal: ref }))).slots.goal!.memory.id, ref.id);
});

test('a runtime-only authority change invalidates private reads without using RunTicket execution checks', t => {
  const f = fixture(t), root = f.event('runtime'), ref = f.memory([root]);
  const enabled = f.store.setLearningConsent(f.scope, true), owner = f.owner(() => true, enabled);
  const selected = owner.select(slots({ goal: ref })), before = owner.read(selected).authority;
  // A synthetic metadata artifact exercises the public runtime-epoch transition; no trainer or model runs.
  const job = f.store.beginJob(enabled, [root], 'training'), lease = f.store.claimLease(enabled, job.id);
  const artifact = f.store.registerArtifact(enabled, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-metadata-only' });
  f.store.activateArtifact(enabled, artifact.id);
  const current = f.store.scope(enabled.id);
  assert.equal(current.generation, before.generation); assert.equal(current.consentRevision, before.consentRevision);
  assert(current.runtimeEpoch > before.runtimeEpoch);
  assert.throws(() => owner.read(selected)); assert.throws(() => owner.select(slots()));
});

test('raw events, pending jobs, foreign memory and stale refs cannot be silently dropped from a mixed selection', t => {
  for (const invalid of ['event', 'pending', 'foreign', 'revision'] as const) {
    const f = fixture(t), root = f.event(invalid), ref = f.memory([root]); let bad: SourceRef;
    if (invalid === 'event') bad = { id: root.id, revision: root.revision };
    else if (invalid === 'pending') bad = { id: f.store.beginJob(f.scope, [root]).id, revision: 1 };
    else if (invalid === 'revision') {
      const another = f.memory([root]);
      bad = { ...another, revision: another.revision + 1 };
    }
    else {
      const scope = f.store.ensureScope({ ...who, subjectId: 'synthetic-other-subject' });
      const event = f.store.acceptEvent(scope, { source: 'synthetic', eventKey: 'foreign', evidence: {
        speakerId: scope.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: 'synthetic foreign body', occurredAt: null } });
      bad = publish(f.store, scope, [event]);
    }
    const owner = f.owner();
    assert.throws(() => owner.select(slots({ goal: ref, nextStep: bad })));
    assert.throws(() => owner.select(slots()), 'a Store failure cannot be repaired by dropping its offending source');
  }
});

test('the bridge keeps the existing full-closure bound instead of substituting an unbounded single-record read', t => {
  const f = graph(t); f.node('n0', 'event');
  for (let i = 1; i < 129; i++) f.node(`n${i}`, 'memory', [`n${i - 1}`]);
  const owner = createPrivateWorkingState({ store: f.store, epoch: epoch(f.scope), identity, validateCurrent: () => true });
  t.after(() => owner.close());
  assert.throws(() => owner.select(slots({ goal: f.ref('n128') })));
  assert.throws(() => owner.select(slots()));
});

test('nonliteral, throwing and asynchronous permission results deny and latch without unhandled rejections', async t => {
  const bad: (() => unknown)[] = [() => false, () => 1, () => ({}), () => { throw Error('SYNTHETIC_PERMISSION'); },
    () => Promise.resolve(true), () => Promise.reject(Error('SYNTHETIC_REJECTED_PERMISSION')),
    () => ({ then(_yes: unknown, no: (reason: Error) => void) {
      no(Error('SYNTHETIC_THENABLE')); return Promise.reject(Error('SYNTHETIC_THENABLE_RETURN')); } })];
  for (const phase of ['bind', 'select', 'read'] as const) for (const denial of bad) {
    const f = fixture(t); let active = phase === 'bind';
    const validator: Validator = context => active && context.phase === phase ? denial() : true;
    if (phase === 'bind') { assert.throws(() => f.owner(validator)); continue; }
    const owner = f.owner(validator), selected = phase === 'read' ? owner.select(slots()) : undefined;
    active = true;
    assert.throws(() => phase === 'read' ? owner.read(selected!) : owner.select(slots()));
    active = false; assert.throws(() => owner.select(slots()));
  }
  await new Promise<void>(resolve => setImmediate(resolve));
});

test('a transient Store access error is latched after the external guard becomes healthy again', t => {
  const f = fixture(t), ref = f.memory([f.event('store-error')]), owner = f.owner(), selected = owner.select(slots({ goal: ref }));
  f.interrupt('access-before', () => { throw Error('SYNTHETIC_STORE_FAILURE'); });
  assert.throws(() => owner.read(selected)); f.clearInterrupts();
  assert.equal(f.store.retrievalSnapshot(f.scope, [ref]).selected.length, 1);
  assert.throws(() => owner.read(selected)); assert.throws(() => owner.select(slots()));
});

test('configuration and slot accessors or proxies are refused before their code, validators or Store are touched', t => {
  const f = fixture(t), ref = f.memory([f.event('input')]); let effects = 0, gates = 0;
  const validator: Validator = () => { gates++; return true; };
  const base = { store: f.store, epoch: epoch(f.scope), identity: { ...who }, validateCurrent: validator };
  const getter = () => { effects++; return ref; };
  const trap: ProxyHandler<object> = { get: () => { effects++; throw Error('SYNTHETIC_PROXY'); },
    getPrototypeOf: () => { effects++; return Object.prototype; }, ownKeys: () => { effects++; return []; } };
  const revoked = Proxy.revocable({ ...base }, trap); revoked.revoke();
  const invalidOptions: unknown[] = [new Proxy(base, trap), revoked.proxy,
    Object.defineProperty({ ...base }, 'epoch', { get: getter }),
    { ...base, epoch: Object.defineProperty(epoch(f.scope), 'id', { get: getter }) },
    { ...base, identity: Object.defineProperty({ ...who }, 'subjectId', { get: getter }) },
    { ...base, purpose: 'export' }];
  for (const invalid of invalidOptions) {
    const before = f.counts(), gatesBefore = gates;
    assert.throws(() => createPrivateWorkingState(invalid as Parameters<typeof createPrivateWorkingState>[0]));
    assert.deepEqual(f.counts(), before); assert.equal(gates, gatesBefore); assert.equal(effects, 0);
  }
  const invalidSlots: unknown[] = [new Proxy(slots({ goal: ref }), trap),
    Object.defineProperty(slots(), 'goal', { get: getter }),
    slots({ goal: new Proxy<SourceRef>({ ...ref }, trap) }),
    slots({ goal: Object.defineProperty({ ...ref }, 'revision', { get: getter }) }),
    { ...slots(), reasoning: 'SYNTHETIC_HIDDEN_BODY' }, { ...slots(), goal: 'arbitrary free text' },
    { goal: ref }, { ...slots(), [Symbol('extra')]: true },
    slots({ goal: { ...ref, revision: 0 } }), slots({ goal: { ...ref, revision: NaN } })];
  for (const invalid of invalidSlots) {
    const owner = f.owner(validator), before = f.counts(), gatesBefore = gates;
    assert.throws(() => owner.select(invalid as WorkingStateSlots));
    assert.deepEqual(f.counts(), before); assert.equal(gates, gatesBefore); assert.equal(effects, 0);
  }
});

for (const outer of ['read', 'select'] as const)
for (const point of ['access-before', 'access-after', 'clock'] as const)
test(`${outer} cannot deliver after a ${point} callback swallows pause, close or data-operation reentry`, t => {
  for (const intrusion of ['pause', 'close', 'read', 'select'] as const) {
    const f = fixture(t), ref = f.memory([f.event(`${outer}-${point}-${intrusion}`)]);
    const owner = f.owner(), input = slots({ goal: ref }), selected = owner.select(input); let called = 0;
    f.interrupt(point, () => {
      called++;
      try {
        if (intrusion === 'pause') owner.pause();
        else if (intrusion === 'close') owner.close();
        else if (intrusion === 'read') owner.read(selected);
        else owner.select(input);
      } catch { /* A trusted callback swallowing the inner error must not rescue the original operation. */ }
    });
    assert.throws(() => outer === 'read' ? owner.read(selected) : owner.select(input));
    assert.equal(called, 1); f.clearInterrupts(); assert.throws(() => owner.read(selected));
    if (intrusion !== 'pause') assert.throws(() => owner.select(slots()), 'close and data-operation reentry must remain fenced');
  }
});

test('permission callback reentry remains fenced even when the callback catches the error and returns true', t => {
  for (const intrusion of ['pause', 'close', 'read', 'select'] as const) {
    const f = fixture(t), ref = f.memory([f.event(`permission-${intrusion}`)]); let armed = false;
    let owner: PrivateWorkingState, selected: WorkingStateSelection;
    owner = f.owner(context => {
      if (armed && context.phase === 'read') {
        armed = false;
        try {
          if (intrusion === 'pause') owner.pause();
          else if (intrusion === 'close') owner.close();
          else if (intrusion === 'read') owner.read(selected);
          else owner.select(slots({ goal: ref }));
        } catch { /* Swallowed intentionally. */ }
      }
      return true;
    });
    selected = owner.select(slots({ goal: ref })); armed = true;
    assert.throws(() => owner.read(selected)); assert.equal(armed, false);
    assert.throws(() => owner.read(selected));
    if (intrusion !== 'pause') assert.throws(() => owner.select(slots()));
  }
});

for (const mutation of ['revoke', 'expire', 'consent', 'clock-back'] as const)
test(`a post-snapshot permission callback cannot ${mutation} sources and then authorize the captured old body`, t => {
  const f = fixture(t), root = f.event(`post-${mutation}`), ref = f.memory([root], { ...claim, validTo: 100_010 });
  let armed = false, applied = false, readsBefore = 0;
  const owner = f.owner(context => {
    if (armed && !applied && context.phase === 'read' && f.counts().clockReads > readsBefore) {
      applied = true;
      if (mutation === 'revoke') f.store.revoke(f.scope, root);
      else if (mutation === 'expire') f.setWall(100_010);
      else if (mutation === 'consent') f.store.setLearningConsent(f.scope, true);
      else f.setWall(99_999);
    }
    return true;
  });
  const selected = owner.select(slots({ goal: ref })); readsBefore = f.counts().clockReads; armed = true;
  assert.throws(() => owner.read(selected));
  assert(applied, 'the tested denial occurs after an actual snapshot, not merely at the initial gate');
  armed = false; f.setWall(100_000);
  assert.throws(() => owner.read(selected)); assert.throws(() => owner.select(slots()));
});

for (const phase of ['bind', 'select', 'read'] as const)
test(`${phase} permission denial happens before any Store access, even for otherwise valid source pointers`, t => {
  const f = fixture(t), ref = f.memory([f.event(`pre-denial-${phase}`)]);
  let denied = phase === 'bind';
  const validate: Validator = context => !(denied && context.phase === phase);
  let owner: PrivateWorkingState | undefined, selected: WorkingStateSelection | undefined;
  if (phase !== 'bind') owner = f.owner(validate);
  if (phase === 'read') selected = owner!.select(slots({ goal: ref }));
  denied = true;
  const before = f.counts();
  assert.throws(() => phase === 'bind' ? f.owner(validate)
    : phase === 'select' ? owner!.select(slots({ goal: ref })) : owner!.read(selected!));
  const after = f.counts();
  t.diagnostic(JSON.stringify({ phase, storeAccessesAfterDenial: after.accesses - before.accesses,
    sourceClockReadsAfterDenial: after.clockReads - before.clockReads }));
  assert.deepEqual(after, before, 'a private-read permission refusal must precede the authority/body reads it guards');
  if (owner) { denied = false; assert.throws(() => owner!.select(slots())); }
});

for (const point of ['access-before', 'access-after'] as const)
test(`a subsequent Store ${point} callback cannot revoke the final source snapshot and still deliver the old body`, t => {
  const f = fixture(t), root = f.event('late-store-callback'), ref = f.memory([root]);
  let armed = false, consultedAfterSnapshot = false, readsAtStart = 0, readsAtConsult = 0, revoked = false;
  const owner = f.owner(context => {
    if (armed && context.phase === 'read' && f.counts().clockReads > readsAtStart) {
      consultedAfterSnapshot = true;
      readsAtConsult = f.counts().clockReads;
    }
    return true;
  });
  const selected = owner.select(slots({ goal: ref }));
  readsAtStart = f.counts().clockReads; armed = true;
  // A legitimate Store guard may update authority before or after a subsequent operation.
  // The after case returns the already-captured result of that operation after revocation.
  // If the bridge has no extra operation after its final snapshot, neither hook fires.
  f.interrupt('access-before', () => {
    const revoke = () => {
      revoked = true;
      f.store.revoke(f.scope, { id: root.id, revision: root.revision });
    };
    if (point === 'access-before') revoke(); else f.interrupt('access-after', revoke);
  }, () => consultedAfterSnapshot && f.counts().clockReads > readsAtConsult);
  let returned: ReturnType<PrivateWorkingState['read']> | undefined, rejected = false;
  try { returned = owner.read(selected); } catch { rejected = true; }
  f.clearInterrupts();
  assert(consultedAfterSnapshot); assert(f.counts().clockReads > readsAtConsult);
  t.diagnostic(JSON.stringify({ point, revokedAfterFinalSnapshot: revoked, returnedBody: returned !== undefined, rejected }));
  if (revoked) {
    assert(rejected, 'a callback revoked the selected root after the snapshot, but old private plaintext was delivered');
    assert.equal(returned, undefined); assert.throws(() => owner.select(slots()));
  } else {
    assert.equal(rejected, false); assert.equal(returned!.slots.goal!.memory.id, ref.id);
  }
});
