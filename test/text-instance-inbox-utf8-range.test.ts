import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { receiveTextInstanceInput, TextInstanceInboxJournal, TextInstanceInboxJournalError } from '../src/text-instance-inbox-journal.ts';
import type { InboxAuthority, InboxCommitRef, InboxDisposition, InboxReceipt, InboxScope, InboxUtf8Range } from '../src/text-instance-inbox-journal.ts';

const scope: InboxScope = { tenantId: 'test-tenant', subjectId: 'test-subject', personaId: 'test-persona',
  relationshipId: 'test-relationship', scopeId: 'test-scope', generation: 1, consentRevision: 1 };
const journalId = 'synthetic-inbox', body = '来📬：bay 23 / bay 99.';
const range = (startInclusive: number, endExclusive: number): InboxUtf8Range => ({ unit: 'UTF8_BYTES', startInclusive, endExclusive });
const bayRange = range(10, 16);
function original(receipt: InboxReceipt): InboxCommitRef {
  return { journalId, key: receipt.key, commitSequence: receipt.commitSequence };
}
function fixture(context: TestContext, name = journalId) {
  const parent = realpathSync(tmpdir()), directory = mkdtempSync(join(parent, 'inbox-utf8-test-'));
  const state: { authority: InboxAuthority; reads: number; onRead?: () => void } = { authority: { scope, now: 100, expiresAt: 9_000, read: true, write: true }, reads: 0 };
  const options = { instanceDirectory: directory, journalId: name, scope, readCurrent() { state.reads++; state.onRead?.(); return state.authority; } };
  let handle = TextInstanceInboxJournal.create(options);
  context.after(() => {
    handle.close();
    const actual = realpathSync(directory);
    assert.equal(actual, directory); assert.equal(dirname(actual), parent); assert.match(basename(actual), /^inbox-utf8-test-[a-zA-Z0-9]{6}$/);
    rmSync(actual, { recursive: true });
  });
  return { directory, state, get journal() { return handle; }, open() { handle = TextInstanceInboxJournal.open(options); },
    commit(sessionRef: string, text = body, expiresAt = 1_000) {
      return handle.commit(receiveTextInstanceInput({ scope, source: { senderId: 'test-sender', channelId: 'test-channel', serverEpoch: 'test-epoch', sessionRef },
        clientMessageId: 'same-client-message', text, receivedAt: state.authority.now, expiresAt })).receipt;
    } };
}
function journalError(action: () => unknown, code: TextInstanceInboxJournalError['code']): void {
  assert.throws(action, (error: unknown) => error instanceof TextInstanceInboxJournalError && error.code === code);
}
function diskSnapshot(directory: string) {
  return readdirSync(directory).sort().map(name => [name, createHash('sha256').update(readFileSync(join(directory, name))).digest('hex')]);
}

test('matches only the indicated UTF-8 bytes, with no alternate occurrence, normalization or replacement', context => {
  const store = fixture(context), text = `${body} é�`, receipt = store.commit('first', text);
  const check = (span: InboxUtf8Range, candidate: string) => store.journal.verifyCommittedUtf8Range(receipt.identity, original(receipt), span, candidate);
  assert.equal(text.indexOf('bay 23'), 4); assert.equal(Buffer.byteLength('来📬：'), bayRange.startInclusive);
  assert.equal(check(bayRange, 'bay 23'), 'MATCH_AT_THIS_READ');
  for (const candidate of ['bay 24', 'bay 99', 'bay 23 ', '']) assert.equal(check(bayRange, candidate), 'NO_WITNESS:BYTES_DIFFER');
  assert.equal(check(range(3, 7), '📬'), 'MATCH_AT_THIS_READ');
  for (const span of [range(4, 7), range(3, 6)]) assert.equal(check(span, '📬'), 'NO_WITNESS:SPLIT_UTF8');
  const end = Buffer.byteLength(text);
  assert.equal(check(range(end - 3, end), '�'), 'MATCH_AT_THIS_READ');
  assert.equal(check(range(end - 3, end), '\uD800'), 'NO_WITNESS:INVALID_TEXT');
  assert.equal(check(range(end - 5, end - 3), 'e\u0301'), 'NO_WITNESS:BYTES_DIFFER');
  for (const span of [range(0, 0), range(-1, 4), range(-0, 3), range(7, 3), range(0, end + 1), range(0.5, 3), range(0, Infinity),
    { ...bayRange, unit: 'UTF16_UNITS' } as unknown as InboxUtf8Range]) assert.equal(check(span, 'bay 23'), 'NO_WITNESS:INVALID_RANGE');
  let ranGetter = false;
  const accessor = { ...bayRange, get startInclusive() { ranGetter = true; return 10; } };
  journalError(() => check(accessor, 'bay 23'), 'INVALID_INPUT'); assert.equal(ranGetter, false);
});

test('requires the pinned journal, full identity key and original commit sequence even for identical live bodies', context => {
  const store = fixture(context), first = store.commit('first'), other = store.commit('other'), pin = original(first);
  assert.equal(first.identity.clientMessageId, other.identity.clientMessageId); assert.notEqual(first.key, other.key);
  assert.equal(store.journal.verifyCommittedUtf8Range(other.identity, original(other), bayRange, 'bay 23'), 'MATCH_AT_THIS_READ');
  for (const [identity, ref] of [[other.identity, pin], [first.identity, { ...pin, commitSequence: other.commitSequence }],
    [first.identity, { ...pin, key: other.key }], [{ ...first.identity, clientMessageId: 'missing' }, pin]] as const) {
    assert.equal(store.journal.verifyCommittedUtf8Range(identity, ref, bayRange, 'bay 23'), 'NO_WITNESS:ORIGIN_MISMATCH');
  }
  const otherStore = fixture(context, 'other-journal'), twin = otherStore.commit('first');
  assert.equal(twin.key, first.key); assert.equal(twin.commitSequence, first.commitSequence);
  assert.equal(otherStore.journal.verifyCommittedUtf8Range(twin.identity, pin, bayRange, 'bay 23'), 'NO_WITNESS:ORIGIN_MISMATCH');
  journalError(() => store.journal.verifyCommittedUtf8Range({ ...first.identity, scope: { ...scope, generation: 2 } }, pin, bayRange, 'bay 23'), 'BINDING_MISMATCH');
});

test('a trusted authority callback cannot redirect caller-owned range, reference or nested identity', context => {
  const store = fixture(context), first = store.commit('first', 'AB'), other = store.commit('other', 'BA');
  const span = { ...range(0, 1) }, pin = { ...original(first) }, identity = { ...first.identity, source: { ...first.identity.source } };
  store.state.onRead = () => { span.startInclusive = 1; span.endExclusive = 2; };
  assert.equal(store.journal.verifyCommittedUtf8Range(identity, pin, span, 'B'), 'NO_WITNESS:BYTES_DIFFER');
  assert.deepEqual(span, range(1, 2));
  store.state.onRead = () => { Object.assign(identity.source, other.identity.source); Object.assign(pin, original(other)); };
  assert.equal(store.journal.verifyCommittedUtf8Range(identity, pin, range(0, 1), 'B'), 'NO_WITNESS:BYTES_DIFFER');
  assert.equal(store.journal.verifyCommittedUtf8Range(identity, pin, range(0, 1), 'B'), 'MATCH_AT_THIS_READ');
});

test('malformed record shapes are rejected without consulting authority, independent of commit state', context => {
  const store = fixture(context), first = store.commit('first'), pin = original(first), invalid = {} as InboxUtf8Range;
  function checkMalformed() {
    const before = store.state.reads;
    for (const ref of [pin, { ...pin, commitSequence: 0 }]) {
      journalError(() => store.journal.verifyCommittedUtf8Range(first.identity, ref, invalid, 'bay 23'), 'INVALID_INPUT');
    }
    assert.equal(store.state.reads, before);
  }
  checkMalformed(); store.journal.dispose(first.identity, { kind: 'REVOKED', operationId: 'test-revoke' }); checkMalformed();
});

test('terminal and elapsed inputs lose the witness; a change to the live authority fences the same handle', context => {
  const store = fixture(context), lasting = store.commit('lasting'), short = store.commit('short', body, 101);
  const observe = (receipt: InboxReceipt) => store.journal.verifyCommittedUtf8Range(receipt.identity, original(receipt), bayRange, 'bay 23');
  for (const kind of ['REVOKED', 'CONSUMED'] as const) {
    const receipt = store.commit(kind); assert.equal(observe(receipt), 'MATCH_AT_THIS_READ');
    store.journal.dispose(receipt.identity, { kind, operationId: `test-${kind}` }); assert.equal(observe(receipt), 'NO_WITNESS:NOT_READABLE');
  }
  assert.equal(observe(short), 'MATCH_AT_THIS_READ'); store.state.authority = { ...store.state.authority, now: 101 };
  assert.equal(observe(short), 'NO_WITNESS:NOT_READABLE'); assert.equal(store.journal.lookup(short.identity)?.state, 'COMMITTED');
  const expired: InboxDisposition = { kind: 'EXPIRED', operationId: 'mark-expiry' };
  store.journal.dispose(short.identity, expired); assert.equal(observe(short), 'NO_WITNESS:NOT_READABLE');
  assert.equal(observe(lasting), 'MATCH_AT_THIS_READ'); store.state.authority = { ...store.state.authority, scope: { ...scope, generation: 2 } };
  journalError(() => observe(lasting), 'AUTHORITY_DENIED'); journalError(() => observe(lasting), 'FENCED');
});

test('one read-only gate, one transaction and one full validation; neither broad API nor a database write', context => {
  const store = fixture(context), receipt = store.commit('first'); store.commit('unrelated', 'Synthetic unrelated body, not a result.');
  store.journal.close(); const before = diskSnapshot(store.directory);
  store.state.authority = { ...store.state.authority, write: false }; store.open();
  context.mock.method(store.journal, 'lookup', () => assert.fail('no lookup'));
  context.mock.method(store.journal, 'recover', () => assert.fail('no recovery listing'));
  const prepare = DatabaseSync.prototype.prepare, exec = DatabaseSync.prototype.exec;
  const prepared: string[] = [], transactions: string[] = [];
  context.mock.method(DatabaseSync.prototype, 'prepare', function(this: DatabaseSync, sql: string) { prepared.push(sql); return prepare.call(this, sql); });
  context.mock.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) { transactions.push(sql); return exec.call(this, sql); });
  const calls = store.state.reads;
  assert.equal(store.journal.verifyCommittedUtf8Range(receipt.identity, original(receipt), bayRange, 'bay 23'), 'MATCH_AT_THIS_READ');
  assert.equal(store.state.reads - calls, 1); assert.deepEqual(transactions, ['BEGIN EXCLUSIVE', 'COMMIT']);
  assert.equal(prepared.filter(sql => sql === 'PRAGMA integrity_check(1)').length, 1);
  assert.equal(prepared.filter(sql => sql.includes('FROM inbox_events ORDER BY sequence LIMIT')).length, 1);
  assert.ok(prepared.every(sql => /^(PRAGMA |SELECT )/.test(sql)));
  store.journal.close(); assert.deepEqual(diskSnapshot(store.directory), before);
});

test('a changed middle payload rejects a matching first commit even with original links, digests and head', context => {
  const store = fixture(context), first = store.commit('first'), middle = store.commit('middle', 'middle-A'), last = store.commit('last');
  assert.equal(middle.commitSequence, 2); assert.equal(last.commitSequence, 3);
  const prepare = DatabaseSync.prototype.prepare; let injected = 0;
  context.mock.method(DatabaseSync.prototype, 'prepare', function(this: DatabaseSync, sql: string) {
    if (!sql.includes('FROM inbox_events ORDER BY sequence LIMIT')) return prepare.call(this, sql);
    injected++;
    return prepare.call(this, "SELECT sequence, CASE WHEN sequence=2 THEN replace(payload,'middle-A','middle-B') ELSE payload END AS payload, previous_digest, digest FROM inbox_events ORDER BY sequence LIMIT ?");
  });
  const check = () => store.journal.verifyCommittedUtf8Range(first.identity, original(first), bayRange, 'bay 23');
  journalError(check, 'CORRUPT'); assert.equal(injected, 1); journalError(check, 'FENCED');
});
