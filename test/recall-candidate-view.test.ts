import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import type { RecallCandidates } from '../src/cognitive-seven-choice.ts';
import type { SourceRef } from '../src/contracts.ts';
import type { PublishedMemoryLiveChoiceConfig } from '../src/published-memory-live-choice-host.ts';
import type { RetrievalSnapshot } from '../src/retrieval-types.ts';
import { MemoryStore } from '../src/store.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import { memoryFlowFixture } from './fixtures/text-instance-memory-flow.ts';
import { decision, emptySlots, until } from './fixtures/text-instance-launcher-child.ts';

// Synthetic mechanism cases for explicit manual execution; no production model or data.
const seven = (option: string) => JSON.stringify({ version: 1, option });
const code = (expected: string) => (error: unknown) => (error as { code?: unknown }).code === expected;
const grant = (refs: readonly SourceRef[]): PublishedMemoryLiveChoiceConfig['contextGrant'] => ({
  purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs, read: true, choiceUse: true, disclosure: 'NONE',
});
const memoryRef = (item: RetrievalSnapshot['selected'][number]) => ({ id: item.memory.id, revision: item.memory.revision });

async function fixture(t: TestContext) {
  const f = await memoryFlowFixture(t, 'scripted'), instance = await f.launch(await f.config());
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  f.raw.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'inspect-enter', selection: instance.select(emptySlots()) })).kind, 'DECIDED');
  await idle();
  const publish = (nativeId: string, exactText: string) => {
    const sourceRef = instance.admitSelected({ nativeId, exactText });
    const result = approveTextInstanceMemory(instance, { nativeId, sourceRef, exactText }, { query: exactText, limit: 20 });
    if (result.kind !== 'PUBLISHED_REFERENCE') assert.fail('Synthetic publication did not resolve its exact reference');
    return { ref: result.memoryRef, sourceRef, exactText };
  };
  let sequence = 0;
  const recall = async (query = 'amber') => {
    const selection = instance.select(emptySlots());
    f.raw.answer(seven('RECALL'));
    const result = await instance.considerSeven({ requestId: `inspect-recall-${++sequence}`, selection, recall: { query, limit: 4 } });
    await idle();
    if (result.kind !== 'SELECTED' || result.option !== 'RECALL') assert.fail('Synthetic RECALL did not return candidates');
    return { handle: result.candidates, selection };
  };
  return { ...f, instance, idle, publish, recall };
}

test('inspection projects only original candidates, with current roots and one frozen full-grant snapshot', async t => {
  const f = await fixture(t);
  const outside = f.publish('outside', 'Synthetic amber outside the fixed grant');
  const first = f.publish('first', 'Synthetic amber first granted memory');
  const second = f.publish('second', 'Synthetic amber second granted memory');
  const ordered = f.instance.recall({ query: 'amber', limit: 20 })
    .filter(record => record.id === first.ref.id || record.id === second.ref.id)
    .map(({ id, revision }) => ({ id, revision }));
  assert.equal(ordered.length, 2);
  const granted = [...ordered].reverse();
  f.instance.replaceContextGrant(grant(granted));
  const { handle, selection } = await f.recall();
  assert.deepEqual(f.instance.readRecallCandidates(handle), ordered);
  const before = f.instance.snapshot(), calls = f.raw.calls.length;
  const snapshots: RetrievalSnapshot[] = [], nativeSnapshot = MemoryStore.prototype.retrievalSnapshotForRun;
  const snapshotMock = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore,
    ...args: Parameters<typeof nativeSnapshot>) {
    assert.deepEqual(args[1], granted, 'the complete original grant is revalidated');
    const snapshot = Reflect.apply(nativeSnapshot, this, args) as RetrievalSnapshot;
    snapshots.push(snapshot); return snapshot;
  });
  const search = t.mock.method(MemoryStore.prototype, 'search', () => { assert.fail('inspection must not search the scope'); });
  const boundedSearch = t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', () => { assert.fail('inspection must not rerun RECALL'); });
  const view = f.instance.inspectRecallCandidates(handle);
  assert.equal(snapshots.length, 1);
  assert.equal(view.version, 1); assert.equal(view.asOf, snapshots[0]!.asOf);
  assert.deepEqual(view.candidates.map(memoryRef), ordered);
  assert(!view.candidates.some(item => item.memory.id === outside.ref.id));
  assert(Object.isFrozen(view) && Object.isFrozen(view.candidates));
  for (const item of view.candidates) {
    const expected = item.memory.id === first.ref.id ? first : second;
    assert.equal(item.memory.statement, expected.exactText);
    assert.deepEqual(item.memory.sourceRefs, [expected.sourceRef]);
    assert.deepEqual(item.rootEventRefs, [expected.sourceRef]);
    assert.equal(item, snapshots[0]!.selected.find(entry => entry.memory.id === item.memory.id));
    assert(Object.isFrozen(item) && Object.isFrozen(item.memory));
    assert(Object.isFrozen(item.memory.sourceRefs) && Object.isFrozen(item.memory.sourceRefs[0]));
    assert(Object.isFrozen(item.rootEventRefs) && Object.isFrozen(item.rootEventRefs[0]));
    assert.equal(Reflect.set(item.memory, 'statement', 'tampered'), false);
  }
  assert.equal(f.raw.calls.length, calls); assert.deepEqual(f.instance.snapshot(), before);
  assert.deepEqual(f.instance.readRecallCandidates(handle), ordered, 'the old refs reader is unchanged');
  assert(!JSON.stringify(f.instance.snapshot()).includes(first.exactText));
  snapshotMock.mock.restore(); search.mock.restore(); boundedSearch.mock.restore();
  f.raw.answer(seven('SILENT'));
  const next = await f.instance.considerSeven({ requestId: 'inspect-original-selection', selection });
  await f.idle();
  if (next.kind !== 'SELECTED' || next.option !== 'SILENT') assert.fail('Inspection retired the original selection');
  f.complete();
});

test('a valid empty candidate remains distinct from refusal and still validates the full grant', async t => {
  const f = await fixture(t), item = f.publish('empty', 'Synthetic amber existing memory');
  f.instance.replaceContextGrant(grant([item.ref]));
  const { handle } = await f.recall('violet');
  const nativeSnapshot = MemoryStore.prototype.retrievalSnapshotForRun;
  let reads = 0;
  const snapshotMock = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore,
    ...args: Parameters<typeof nativeSnapshot>) {
    reads++; assert.deepEqual(args[1], [item.ref]);
    return Reflect.apply(nativeSnapshot, this, args) as RetrievalSnapshot;
  });
  const view = f.instance.inspectRecallCandidates(handle);
  assert.equal(reads, 1); assert.equal(view.version, 1); assert(Number.isSafeInteger(view.asOf));
  assert.deepEqual(view.candidates, []); assert(Object.isFrozen(view.candidates));
  snapshotMock.mock.restore();
  assert.deepEqual(f.instance.readRecallCandidates(handle), []);
  f.complete();
});

test('foreign, copied and grant-retired handles are rejected before body access', async t => {
  const f = await fixture(t), other = await fixture(t);
  const item = f.publish('identity', 'Synthetic amber candidate identity');
  f.instance.replaceContextGrant(grant([item.ref]));
  const { handle } = await f.recall();
  const snapshotMock = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', () => {
    assert.fail('invalid candidate must be rejected before body access');
  });
  const copied = Object.freeze({}) as RecallCandidates;
  assert.throws(() => f.instance.inspectRecallCandidates(copied), code('CANDIDATE_REFUSED'));
  assert.throws(() => other.instance.inspectRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  assert.equal(snapshotMock.mock.callCount(), 0);
  snapshotMock.mock.restore();
  f.instance.replaceContextGrant(grant([item.ref]));
  const retiredMock = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', () => {
    assert.fail('grant retirement must be checked before body access');
  });
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  assert.equal(retiredMock.mock.callCount(), 0); retiredMock.mock.restore();
  f.complete(); other.complete();
});

test('busy, pause and close preserve the existing refusal order without resolving bodies', async t => {
  const f = await fixture(t), item = f.publish('state', 'Synthetic amber state candidate');
  f.instance.replaceContextGrant(grant([item.ref]));
  const { handle } = await f.recall();
  const calls = f.raw.calls.length, hold = f.raw.hold(seven('SILENT'));
  const pending = f.instance.considerSeven({ requestId: 'inspect-busy', selection: f.instance.select(emptySlots()) });
  try {
    await until(() => f.raw.calls.length === calls + 1);
    const snapshotMock = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', () => {
      assert.fail('busy inspection must not read bodies');
    });
    try {
      assert.throws(() => f.instance.inspectRecallCandidates(handle), code('BUSY'));
      assert.equal(snapshotMock.mock.callCount(), 0);
    } finally { snapshotMock.mock.restore(); }
  } finally { hold.release(); await pending; await f.idle(); }
  f.instance.pause();
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('PAUSED'));
  f.instance.resume();
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  await f.instance.close();
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('CLOSED'));
  f.complete();
});

test('a full-grant source refusal returns no partial view and retires the candidate', async t => {
  const f = await fixture(t);
  const hit = f.publish('hit', 'Synthetic amber selected source');
  const unmatched = f.publish('unmatched', 'Synthetic violet other granted source');
  const refs = [hit.ref, unmatched.ref];
  f.instance.replaceContextGrant(grant(refs));
  const { handle } = await f.recall();
  assert.deepEqual(f.instance.readRecallCandidates(handle), [hit.ref]);
  let reads = 0;
  let observedRefs: readonly SourceRef[] | undefined;
  const fault = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', (...args: Parameters<MemoryStore['retrievalSnapshotForRun']>) => {
    reads++; observedRefs = args[1]; throw new Error('SYNTHETIC_FULL_GRANT_SOURCE_REFUSAL');
  });
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  assert.equal(reads, 1); assert.deepEqual(observedRefs, refs); fault.mock.restore();
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  assert.throws(() => f.instance.readRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  f.complete();
});

test('pause during the original snapshot prevents a view from escaping after invalidation', async t => {
  const f = await fixture(t), item = f.publish('reentry', 'Synthetic amber snapshot reentry');
  f.instance.replaceContextGrant(grant([item.ref]));
  const { handle } = await f.recall();
  const nativeSnapshot = MemoryStore.prototype.retrievalSnapshotForRun;
  let reads = 0;
  const fault = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore,
    ...args: Parameters<typeof nativeSnapshot>) {
    reads++;
    const snapshot = Reflect.apply(nativeSnapshot, this, args) as RetrievalSnapshot;
    f.instance.pause(); return snapshot;
  });
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  assert.equal(reads, 1); assert.equal(f.instance.snapshot().live.state, 'PAUSED'); fault.mock.restore();
  f.instance.resume();
  assert.throws(() => f.instance.inspectRecallCandidates(handle), code('CANDIDATE_REFUSED'));
  f.complete();
});
