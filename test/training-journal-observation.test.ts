import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { appendFileSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { TrainingJournal, TJ_DISK } from '../src/training-journal.ts';
import { authority, event, freshDirectory } from './fixtures/training-journal-fixture.ts';

const code = (wanted: string) => (error: unknown) => (error as { code?: string }).code === wanted;
function fixture(t: TestContext) {
  const current = authority(), directory = freshDirectory();
  let calls = 0, onAuthority: (() => void) | undefined;
  const options = { directory, journalId: 'synthetic-observation', authority() { calls++; onAuthority?.(); return current; } };
  const journal = TrainingJournal.create(options); t.after(() => journal.close());
  journal.append(event('INTENT', 1));
  return { journal, directory, current, options, calls: () => calls,
    onAuthority: (fn: (() => void) | undefined) => { onAuthority = fn; } };
}

test('observation retains original read gates; exact identity checking invokes no authority or input getters', t => {
  const f = fixture(t), foreign = fixture(t), beforeCalls = f.calls();
  const path = join(f.directory, TJ_DISK.archiveName), archive = readFileSync(path);
  const observation = f.journal.observeCurrentness(), foreignObservation = foreign.journal.observeCurrentness();
  assert.equal(f.calls() - beforeCalls, 2); assert.equal(observation.events, 1); assert.ok(Object.isFrozen(observation));
  let getters = 0;
  const accessor = { get events() { getters++; throw Error('no field reads'); } };
  const proxy = new Proxy(observation, { get() { getters++; throw Error('no proxy access'); } });
  const revoked = Proxy.revocable(observation, {}); revoked.revoke();
  const calls = f.calls();
  for (const forged of [null, undefined, 1, accessor, proxy, revoked.proxy, foreignObservation,
    structuredClone(observation), { ...observation }]) assert.equal(f.journal.isCurrentObservation(forged), false);
  assert.equal(f.journal.isCurrentObservation(observation), true);
  assert.equal(f.journal.isCurrentObservation(observation), true);
  assert.equal(f.calls(), calls); assert.equal(getters, 0); assert.deepEqual(readFileSync(path), archive);
});

test('a new observation is published after both callbacks and invalidates its predecessor before either callback', t => {
  const f = fixture(t), previous = f.journal.observeCurrentness(), seen: boolean[] = [];
  f.onAuthority(() => { seen.push(f.journal.isCurrentObservation(previous)); });
  const observation = f.journal.observeCurrentness(); f.onAuthority(undefined);
  assert.deepEqual(seen, [false, false]); assert.notEqual(observation, previous);
  assert.equal(f.journal.isCurrentObservation(previous), false); assert.equal(f.journal.isCurrentObservation(observation), true);
});

const operations: Array<{ name: string; run: (journal: TrainingJournal) => unknown }> = [
  { name: 'status read', run: journal => journal.status() },
  { name: 'event read', run: journal => journal.readEvent(1) },
  { name: 'attempt read', run: journal => journal.readAttempt('run-1', 'attempt-1') },
  { name: 'canonical export', run: journal => journal.exportCanonical() },
  { name: 'duplicate append', run: journal => journal.append(event('INTENT', 1)) },
  { name: 'new append', run: journal => journal.append(event('STARTED', 2)) },
  { name: 'failed event read', run: journal => assert.throws(() => journal.readEvent(999), code('TJ_NOT_FOUND')) },
  { name: 'failed append', run: journal => assert.throws(() => journal.append('{}'), code('TJ_INVALID')) },
];
for (const operation of operations) {
  test(operation.name + ' invalidates the original observation before authority, even without a committed change', t => {
    const f = fixture(t), observation = f.journal.observeCurrentness(), seen: boolean[] = [];
    f.onAuthority(() => { seen.push(f.journal.isCurrentObservation(observation)); });
    operation.run(f.journal); f.onAuthority(undefined);
    assert.ok(seen.length >= 1); assert.ok(seen.every(value => value === false));
    assert.equal(f.journal.isCurrentObservation(observation), false);
    const next = f.journal.observeCurrentness();
    assert.equal(f.journal.isCurrentObservation(next), true); assert.equal(f.journal.isCurrentObservation(observation), false);
  });
}

for (const phase of ['entry', 'exit'] as const) {
  test('authority refusal at ' + phase + ' cannot publish a new observation or restore an old one', t => {
    const f = fixture(t), previous = f.journal.observeCurrentness(); let calls = 0;
    f.onAuthority(() => { if (++calls === (phase === 'entry' ? 1 : 2)) f.current.read = false; });
    assert.throws(() => f.journal.observeCurrentness(), code('TJ_AUTHORITY')); f.onAuthority(undefined);
    assert.equal(calls, phase === 'entry' ? 1 : 2); assert.equal(f.journal.isCurrentObservation(previous), false);
    f.current.read = true;
    assert.throws(() => f.journal.observeCurrentness(), code('TJ_FENCED'));
    assert.equal(f.journal.isCurrentObservation(previous), false);
  });
}

test('authority reentry remains fenced and cannot publish an observation after a caught nested refusal', t => {
  const f = fixture(t), previous = f.journal.observeCurrentness(); let injections = 0;
  f.onAuthority(() => {
    f.onAuthority(undefined); injections++;
    assert.equal(f.journal.isCurrentObservation(previous), false);
    assert.throws(() => f.journal.status(), code('TJ_REENTRANT'));
  });
  assert.throws(() => f.journal.observeCurrentness(), code('TJ_AUTHORITY'));
  assert.equal(injections, 1); assert.equal(f.journal.isCurrentObservation(previous), false);
  assert.throws(() => f.journal.observeCurrentness(), code('TJ_FENCED'));
});

test('close and reopen cannot revive an observation from the original instance', t => {
  const f = fixture(t), original = f.journal.observeCurrentness(); f.journal.close();
  assert.equal(f.journal.isCurrentObservation(original), false);
  const reopened = TrainingJournal.open(f.options); t.after(() => reopened.close());
  const current = reopened.observeCurrentness();
  assert.equal(reopened.isCurrentObservation(original), false); assert.equal(f.journal.isCurrentObservation(current), false);
  assert.equal(reopened.isCurrentObservation(current), true);
});

test('observing still detects external file changes through the original file checks', t => {
  const f = fixture(t), previous = f.journal.observeCurrentness(), path = join(f.directory, TJ_DISK.archiveName);
  appendFileSync(path, Buffer.from('SYNTHETIC external corruption'));
  assert.throws(() => f.journal.observeCurrentness(), code('TJ_CHANGED'));
  assert.equal(f.journal.isCurrentObservation(previous), false);
  assert.throws(() => f.journal.observeCurrentness(), code('TJ_FENCED'));
});
