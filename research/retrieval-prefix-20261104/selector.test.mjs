import test from 'node:test';
import assert from 'node:assert/strict';
import { selectCoveragePlateauPrefix, PrefixInputError } from './selector.mjs';

// Original in-memory declarations test the frozen mechanism only.
// They make no claim about semantic support or measured serialized bodies.
const row = (id, score, prefixCoverage, serializedRecordBytes = 100) => ({
  id, score, prefixCoverage, serializedRecordBytes,
});
const packet = (items) => ({ version: 1, items });
const selected = (ids, declaredPackageBytes) => ({
  status: 'SELECTED', prefixCount: ids.length, ids, declaredPackageBytes,
});
const unselected = (status) => ({
  status, prefixCount: 0, ids: [], declaredPackageBytes: null,
});
const validInput = () => packet([row('a', 0.8, 0.4)]);
const rejects = (value, label) => assert.throws(
  () => selectCoveragePlateauPrefix(value), PrefixInputError, label,
);
const checkCases = (cases) => {
  for (const [label, items, expected] of cases) {
    assert.deepEqual(selectCoveragePlateauPrefix(packet(items)), expected, label);
  }
};

test('trims the final coverage plateau only at the end of an in-window score tie', () => {
  checkCases([
    ['immediate plateau', [
      row('a', 0.9, 0.6), row('b', 0.8, 0.6),
      row('c', 0.7, 0.6), row('d', 0.6, 0.6),
    ], selected(['a'], 102)],
    ['leading tie', [
      row('a', 0.9, 0.6), row('b', 0.9, 0.6),
      row('c', 0.8, 0.6), row('d', 0.7, 0.6),
    ], selected(['a', 'b'], 203)],
    ['plateau starts inside a tie', [
      row('a', 0.9, 0.2), row('b', 0.8, 0.6),
      row('c', 0.8, 0.6), row('d', 0.7, 0.6),
    ], selected(['a', 'b', 'c'], 304)],
    ['entire window tied', [
      row('a', 0.9, 0.6), row('b', 0.9, 0.6),
      row('c', 0.9, 0.6), row('d', 0.9, 0.6),
    ], selected(['a', 'b', 'c', 'd'], 405)],
    ['temporary plateau followed by an increase', [
      row('a', 0.9, 0.6), row('b', 0.8, 0.6),
      row('c', 0.7, 0.6), row('d', 0.6, 0.7),
    ], selected(['a', 'b', 'c', 'd'], 405)],
  ]);
});

test('uses only the capped feasible window and permits a boundary to clip a tie', () => {
  checkCases([
    ['four-record cap clips a tie', [
      row('a', 0.9, 0.1), row('b', 0.8, 0.2), row('c', 0.8, 0.3),
      row('d', 0.8, 0.4), row('e', 0.8, 0.5),
    ], selected(['a', 'b', 'c', 'd'], 405)],
    ['coverage beyond the cap does not set the plateau target', [
      row('a', 0.9, 0.4), row('b', 0.8, 0.4), row('c', 0.7, 0.4),
      row('d', 0.6, 0.4), row('e', 0.5, 0.9),
    ], selected(['a'], 102)],
    ['positive coverage beyond the cap does not prevent abstention', [
      row('a', 0.9, 0), row('b', 0.8, 0), row('c', 0.7, 0),
      row('d', 0.6, 0), row('e', 0.5, 0.9),
    ], unselected('ABSTAIN_ZERO_COVERAGE')],
    ['budget boundary clips a tie', [
      row('a', 0.8, 0.4, 1023), row('b', 0.8, 0.8, 1023),
    ], selected(['a'], 1025)],
  ]);
});

test('accounts for brackets and commas, stops at first overflow, and never backfills', () => {
  checkCases([
    ['single-record exact fit', [row('a', 0.8, 0.4, 2046)], selected(['a'], 2048)],
    ['single-record one-byte overflow', [
      row('a', 0.8, 0.4, 2047),
    ], unselected('BUDGET_BLOCKED')],
    ['two-record exact fit', [
      row('a', 0.9, 0.4, 1023), row('b', 0.8, 0.8, 1022),
    ], selected(['a', 'b'], 2048)],
    ['two-record one-byte overflow', [
      row('a', 0.9, 0.4, 1023), row('b', 0.8, 0.8, 1023),
    ], selected(['a'], 1025)],
    ['small later item cannot replace an overflowing middle item', [
      row('a', 0.9, 0.4), row('b', 0.8, 0.6, 2048), row('c', 0.7, 0.8, 2),
    ], selected(['a'], 102)],
    ['small later item cannot replace an overflowing first item', [
      row('a', 0.9, 0.4, 2047), row('b', 0.8, 0.8, 2),
    ], unselected('BUDGET_BLOCKED')],
    ['maximum valid declaration is budget-blocked, not malformed', [
      row('a', 0.8, 0.4, 32768),
    ], unselected('BUDGET_BLOCKED')],
  ]);
});

test('keeps abstention states and budget precedence distinct without cross-metric assumptions', () => {
  checkCases([
    ['empty', [], unselected('ABSTAIN_EMPTY')],
    ['zero score with positive coverage', [
      row('a', 0, 0.4), row('b', 0, 0.8),
    ], unselected('ABSTAIN_ZERO_SCORE')],
    ['positive score with zero coverage', [
      row('a', 0.9, 0), row('b', 0.8, 0),
    ], unselected('ABSTAIN_ZERO_COVERAGE')],
    ['both zero chooses score reason', [row('a', 0, 0)], unselected('ABSTAIN_ZERO_SCORE')],
    ['overflow wins over both zero reasons', [
      row('a', 0, 0, 2047),
    ], unselected('BUDGET_BLOCKED')],
    ['coverage after overflow does not prevent abstention', [
      row('a', 0.9, 0), row('b', 0.8, 0.6, 2048),
    ], unselected('ABSTAIN_ZERO_COVERAGE')],
    ['negative zero score is zero', [
      row('a', -0, 0.4),
    ], unselected('ABSTAIN_ZERO_SCORE')],
    ['negative zero coverage is zero', [
      row('a', 0.8, -0),
    ], unselected('ABSTAIN_ZERO_COVERAGE')],
  ]);
});

test('compares supplied binary64 numbers exactly and admits tiny positives', () => {
  checkCases([
    ['smallest positive score and coverage', [
      row('a', 5e-324, 5e-324), row('b', 0, 5e-324),
    ], selected(['a'], 102)],
    ['one representable coverage step prevents trimming', [
      row('a', 0.9, 0.5), row('b', 0.8, 0.5000000000000001),
    ], selected(['a', 'b'], 203)],
    ['one representable score step is a strict gap', [
      row('a', 0.5000000000000001, 0.6), row('b', 0.5, 0.6),
    ], selected(['a'], 102)],
  ]);
});

test('validates malformed tails before deciding, including tails outside the cap or budget', () => {
  const cappedItems = () => [
    row('a', 0.9, 0.1), row('b', 0.8, 0.2), row('c', 0.7, 0.3),
    row('d', 0.6, 0.4), row('e', 0.5, 0.5),
  ];
  for (const [label, replacement] of [
    ['fractional bytes beyond cap', row('e', 0.5, 0.5, 1.5)],
    ['increasing score beyond cap', row('e', 0.7, 0.5)],
    ['decreasing coverage beyond cap', row('e', 0.5, 0.3)],
    ['duplicate ID beyond cap', row('a', 0.5, 0.5)],
  ]) {
    const items = cappedItems();
    items[4] = replacement;
    rejects(packet(items), label);
  }
  rejects(packet([
    row('a', 0, 0, 2047), row('b', 0, 0, 1.5),
  ]), 'invalid tail wins over first overflow and zero metadata');
});

test('enforces numeric, identifier, and item-count limits', () => {
  for (const [field, invalidValues] of [
    ['score', [-5e-324, 1.0000000000000002, NaN, Infinity, -Infinity, '0.8', null, true]],
    ['prefixCoverage', [-5e-324, 1.0000000000000002, NaN, Infinity, '0.4', null, false]],
    ['serializedRecordBytes', [1, 32769, 2.5, NaN, Infinity, '100', null, true]],
  ]) {
    for (const value of invalidValues) {
      rejects(packet([{ ...row('a', 0.8, 0.4), [field]: value }]), field + ': ' + String(value));
    }
  }
  for (const id of ['', ' \t\n', '\u00a0', '\uD800', '\uDC00', 'x'.repeat(129),
    '\uD83D\uDE00'.repeat(64) + 'x', 1, null, true]) {
    rejects(packet([row(id, 0.8, 0.4)]), 'invalid identifier');
  }
  for (const id of ['x'.repeat(128), '\uD83D\uDE00'.repeat(64)]) {
    assert.deepEqual(selectCoveragePlateauPrefix(packet([row(id, 1, 1, 2)])), selected([id], 4));
  }
  const items = Array.from({ length: 32 }, (_, index) => row('i' + index, 1, 1, 2));
  assert.deepEqual(selectCoveragePlateauPrefix(packet(items)), selected(['i0', 'i1', 'i2', 'i3'], 13));
  rejects(packet([...items, row('i32', 1, 1, 2)]), '33 items');
});

test('preserves opaque IDs, their order, and the input without normalization', () => {
  checkCases([
    ['case and Unicode normalization remain distinct', [
      row('a', 0.9, 0.1), row('A', 0.8, 0.2),
      row('\u00e9', 0.7, 0.3), row('e\u0301', 0.6, 0.4),
    ], selected(['a', 'A', '\u00e9', 'e\u0301'], 405)],
  ]);
  const input = packet([
    row('z', 0.9, 0.1), row('A', 0.8, 0.2), row('a', 0.7, 0.3), row(' e ', 0.6, 0.4),
  ]);
  const snapshot = JSON.parse(JSON.stringify(input));
  input.items.forEach(Object.freeze);
  Object.freeze(input.items);
  Object.freeze(input);
  assert.deepEqual(selectCoveragePlateauPrefix(input), selected(['z', 'A', 'a', ' e '], 405));
  assert.deepEqual(input, snapshot);
});

test('rejects non-closed root and row shapes, including hidden or symbol fields', () => {
  for (const [label, value] of [
    ['null root', null],
    ['scalar root', 1],
    ['array root', []],
    ['null-prototype root', Object.assign(Object.create(null), validInput())],
    ['missing version', { items: [] }],
    ['missing items', { version: 1 }],
    ['string version', { version: '1', items: [] }],
    ['wrong version', { version: 2, items: [] }],
    ['non-array items', { version: 1, items: {} }],
    ['extra root field even when empty', { version: 1, items: [], extra: 0 }],
    ['null row', packet([null])],
    ['array row', packet([[]])],
    ['null-prototype row', packet([Object.assign(Object.create(null), row('a', 0.8, 0.4))])],
    ['extra row field', packet([{ ...row('a', 0.8, 0.4), extra: 0 }])],
  ]) {
    rejects(value, label);
  }
  for (const field of ['id', 'score', 'prefixCoverage', 'serializedRecordBytes']) {
    const item = row('a', 0.8, 0.4);
    delete item[field];
    rejects(packet([item]), 'missing row field: ' + field);
  }
  for (const locate of [(value) => value, (value) => value.items[0]]) {
    for (const key of ['hidden', Symbol('extra')]) {
      const value = validInput();
      Object.defineProperty(locate(value), key, { value: 0, enumerable: false });
      rejects(value, 'additional non-enumerable string or symbol field');
    }
  }
  for (const [locate, key] of [
    [(value) => value, 'version'],
    [(value) => value.items[0], 'id'],
  ]) {
    const value = validInput();
    Object.defineProperty(locate(value), key, { enumerable: false });
    rejects(value, 'required data field must be enumerable');
  }
});

test('requires dense ordinary arrays with no additional fields', () => {
  rejects(packet(new Array(1)), 'array hole');
  const derived = [row('a', 0.8, 0.4)];
  Object.setPrototypeOf(derived, Object.create(Array.prototype));
  rejects(packet(derived), 'non-ordinary array prototype');
  for (const [key, enumerable] of [['extra', true], ['hidden', false], [Symbol('extra'), false]]) {
    const items = [row('a', 0.8, 0.4)];
    Object.defineProperty(items, key, { value: 0, enumerable });
    rejects(packet(items), 'additional array field');
  }
  const hiddenIndex = [row('a', 0.8, 0.4)];
  Object.defineProperty(hiddenIndex, '0', { enumerable: false });
  rejects(packet(hiddenIndex), 'non-enumerable array index');
});

test('rejects accessors without invoking getters at any supported input level', () => {
  for (const [label, locate, key] of [
    ['root version', (value) => value, 'version'],
    ['root items', (value) => value, 'items'],
    ['row id', (value) => value.items[0], 'id'],
    ['row score', (value) => value.items[0], 'score'],
    ['row coverage', (value) => value.items[0], 'prefixCoverage'],
    ['row bytes', (value) => value.items[0], 'serializedRecordBytes'],
    ['array index', (value) => value.items, '0'],
    ['additional root getter', (value) => value, 'extra'],
  ]) {
    const value = validInput();
    const target = locate(value);
    const supplied = target[key];
    let getterReads = 0;
    Object.defineProperty(target, key, {
      enumerable: true,
      configurable: true,
      get() {
        getterReads += 1;
        return supplied;
      },
    });
    rejects(value, label);
    assert.equal(getterReads, 0, label + ' must not be invoked');
  }
});
