// "The default path did not change" - Host-layer check, run by the normal test suite.
//
// What it does: runs one fixed scripted session twice (default-path-host-session.ts), requires the two
// runs to be identical once the ids that really changed are numbered (default-path-compare.ts), and
// compares the result with the capture recorded on main (fixtures/default-path-host-baseline.v1.json).
// Compared, entry by entry: every request handed to the model port, every frame sent to the body, every
// perceptual journal row, and the vault's request receipts.
//
// When it fails with DEFAULT_PATH_CHANGED, the message names the first differing entry (left = recorded
// baseline, right = this checkout). A change behind a version or a switch must not move the default path.
// If a change to the default path is intended and approved, regenerate the baseline in the same PR, so the
// reviewer sees exactly what moved:
//   DEFAULT_PATH_BASELINE=write node --test test/default-path.test.ts
//
// Limits: this is the Host layer only (synthetic body, scripted model, manual clocks). It does not go
// through createCp1LocalBindings, real tokenizer assets or a real model; the CP1-layer comparison is a
// separate run by whoever owns those assets, and the comparison functions here can be reused for it.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import test from 'node:test';
import { DEFAULT_PATH_STREAMS, DefaultPathError, findUnmappedDifference, firstDifference, onlyStream, reconcileRuns, toPlain } from './default-path-compare.ts';
import type { DefaultPathCapture } from './default-path-compare.ts';
import { DEFAULT_PATH_HOST_SESSION, runDefaultPathHostSession } from './default-path-host-session.ts';

const BASELINE = new URL('./fixtures/default-path-host-baseline.v1.json', import.meta.url);
const BASELINE_FORMAT = 'default-path-host-baseline/v1';

const capture = (model: unknown[], edge: unknown[] = [], journal: unknown[] = [], receipts: unknown[] = []): DefaultPathCapture =>
  ({ model, edge, journal, receipts });
const uuid = (digit: string) => `${digit.repeat(8)}-${digit.repeat(4)}-4${digit.repeat(3)}-8${digit.repeat(3)}-${digit.repeat(12)}`;
const failure = (code: string, path: string, reason: string) => (error: unknown): boolean =>
  error instanceof DefaultPathError && error.code === code && error.difference?.path === path && error.difference.reason === reason;

test('ids that changed between two runs are numbered by first appearance; everything else stays verbatim', () => {
  const digest = 'c'.repeat(64);
  const run = (id: string, nonce: string): DefaultPathCapture => capture(
    [{ requestId: id, text: 'say-' + id + '-' + nonce + ' then ' + id, digest }],
    [{ nonce, [nonce]: 1 }], [{ payload: JSON.stringify({ action: 'read-' + id, nonce }) }], [{ requestId: id }]);
  const { capture: mapped, mapped: count } = reconcileRuns(run(uuid('1'), 'a'.repeat(32)), run(uuid('2'), 'b'.repeat(32)));
  assert.equal(count, 2);
  assert.deepEqual(mapped, capture(
    [{ requestId: '<id:1>', text: 'say-<id:1>-<id:2> then <id:1>', digest }],
    [{ nonce: '<id:2>', '<id:2>': 1 }], [{ payload: '{"action":"read-<id:1>","nonce":"<id:2>"}' }], [{ requestId: '<id:1>' }]));
  // The same run twice maps nothing, and a digest equal on both sides is never treated as an id.
  const same = run(uuid('1'), 'a'.repeat(32));
  assert.deepEqual(reconcileRuns(same, same), { capture: same, mapped: 0 });
});

test('a difference that is not an id is reported with its path instead of being mapped away', () => {
  const base = { role: 'user', content: 'heard blue triangle', count: 2, nested: { a: 1, b: 2 } };
  const against = (other: unknown, path: string, reason: string, stream: 'model' | 'journal' = 'model') => assert.throws(
    () => reconcileRuns(capture(stream === 'model' ? [base] : [], [], stream === 'journal' ? [base] : []),
      capture(stream === 'model' ? [other] : [], [], stream === 'journal' ? [other] : [])),
    failure('RUNS_DIFFER_OUTSIDE_IDS', path, reason));
  against({ ...base, content: 'heard blue trial' }, '/model/0/content', 'TEXT');
  against({ ...base, count: 3 }, '/model/0/count', 'VALUE');
  against({ ...base, count: '2' }, '/model/0/count', 'TYPE');
  against({ role: 'user', content: base.content, count: 2 }, '/model/0', 'KEY');                       // a deleted field
  against({ ...base, nested: { b: 2, a: 1 } }, '/model/0/nested/#key0', 'KEY');                         // reordered fields
  against({ ...base, extra: null }, '/model/0', 'KEY');                                                 // an added field
  against({ ...base, content: 'heard blue triangle 0123456789abcdef' }, '/journal/0/content', 'TEXT', 'journal');
  assert.throws(() => reconcileRuns(capture([base]), capture([base, base])), failure('RUNS_DIFFER_OUTSIDE_IDS', '/model', 'LENGTH'));
  // An id that one run reuses and the other does not is caught after mapping.
  assert.throws(() => reconcileRuns(capture([{ a: uuid('1'), b: uuid('1') }]), capture([{ a: uuid('2'), b: uuid('3') }])),
    failure('RUNS_DISAGREE_AFTER_MAPPING', '/model/0/b', 'TEXT'));
});

test('captures are plain data: undefined properties are absent, anything else JSON cannot carry is refused', () => {
  assert.deepEqual(toPlain({ kept: 1, absent: undefined, list: [null, 'x'], bytes: new Uint8Array([1, 255]) }),
    { kept: 1, list: [null, 'x'], bytes: { $hex: '01ff' } });
  for (const value of [{ f() { /* not data */ } }, { n: Number.NaN }, { d: new Date(0) }, { b: 1n }]) {
    assert.throws(() => toPlain(value), (error: unknown) => error instanceof DefaultPathError && error.code === 'CAPTURE_NOT_PLAIN_DATA');
  }
});

test('Host layer: the scripted session is reproducible, equals the recorded default path, and a one-field change is caught', async t => {
  const first = await runDefaultPathHostSession(t), second = await runDefaultPathHostSession(t);
  const { capture: current, mapped } = reconcileRuns(first, second);
  t.diagnostic(DEFAULT_PATH_STREAMS.map(stream => stream + '=' + current[stream].length).join(' ') + ' ids=' + mapped);
  assert(mapped > 0, 'RANDOM_IDS_EXPECTED');

  const mode = process.env.DEFAULT_PATH_BASELINE;
  assert(mode === undefined || mode === 'write', 'DEFAULT_PATH_BASELINE accepts only "write"');
  if (mode === 'write') {
    writeFileSync(BASELINE, JSON.stringify({ format: BASELINE_FORMAT, session: DEFAULT_PATH_HOST_SESSION, capture: current }, null, 1) + '\n');
    t.diagnostic('BASELINE_WRITTEN');
  }
  const baseline = JSON.parse(readFileSync(BASELINE, 'utf8')) as { format: unknown; session: unknown; capture: unknown };
  assert.equal(baseline.format, BASELINE_FORMAT); assert.equal(baseline.session, DEFAULT_PATH_HOST_SESSION);
  const moved = firstDifference(baseline.capture, current);
  assert.equal(moved, null, moved === null ? undefined
    : 'DEFAULT_PATH_CHANGED at ' + moved.path + ' (' + moved.reason + '): baseline ' + moved.left + ' <> now ' + moved.right);

  // Deliberately change one field of one scripted reply (the spoken text). The comparison must see it in
  // the frame sent to the body, in the journal and in the next request to the model; receipts are unaffected.
  const changed = await runDefaultPathHostSession(t, { sayText: 'Hi there!' });
  assert.deepEqual(findUnmappedDifference(onlyStream(first, 'edge'), onlyStream(changed, 'edge')),
    { path: '/edge/2/command/text', reason: 'TEXT', left: '@8 "Hi there"', right: '@8 "Hi there!"' });
  const inJournal = findUnmappedDifference(onlyStream(first, 'journal'), onlyStream(changed, 'journal'));
  const inModel = findUnmappedDifference(onlyStream(first, 'model'), onlyStream(changed, 'model'));
  t.diagnostic('one-field change first seen at ' + inJournal?.path + ' and ' + inModel?.path);
  assert.match(inJournal?.path ?? '', /^\/journal\/\d+\//);
  assert.match(inModel?.path ?? '', /^\/model\/3\/messages\/\d+\/content$/);
  assert.equal(findUnmappedDifference(onlyStream(first, 'receipts'), onlyStream(changed, 'receipts')), null);
  assert.throws(() => reconcileRuns(first, changed), (error: unknown) => error instanceof DefaultPathError && error.code === 'RUNS_DIFFER_OUTSIDE_IDS');
});
