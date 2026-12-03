import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { appendFileSync, chmodSync, existsSync, linkSync, mkdirSync, mkdtempSync, readFileSync, realpathSync,
  renameSync, rmSync, statSync, symlinkSync, truncateSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';
import { receiveTextInstanceInput, TEXT_INSTANCE_INBOX_FILE, TEXT_INSTANCE_INBOX_LOCK_FILE, TEXT_INSTANCE_INBOX_LIMITS,
  TextInstanceInboxJournal, TextInstanceInboxJournalError } from '../src/text-instance-inbox-journal.ts';
import type { InboxAuthority, InboxInput, InboxScope, TextInstanceInboxJournalOptions } from '../src/text-instance-inbox-journal.ts';
import { identityOf, inboxHash } from '../src/text-instance-inbox-journal-format.ts';
import { runSyntheticInboxRestartExample } from '../src/text-instance-inbox-journal-example.ts';

const scope: InboxScope = { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona',
  relationshipId: 'synthetic-relationship', scopeId: 'synthetic-scope', generation: 1, consentRevision: 1 };
function input(clientMessageId = 'message-1'): InboxInput {
  return { scope, source: { senderId: 'sender-1', channelId: 'channel-1', serverEpoch: 'server-1', sessionRef: 'session-ref-1' },
    clientMessageId, text: 'Synthetic input only.\nExact text.', receivedAt: 1_000, expiresAt: 2_000 };
}
function rejects(action: () => unknown, code?: string): void {
  assert.throws(action, (error: unknown) => error instanceof TextInstanceInboxJournalError
    && error.message === error.code && (!code || error.code === code));
}
function fixture(context: TestContext, create = true) {
  const directory = mkdtempSync(join(realpathSync(tmpdir()), 'text-inbox-test-'));
  const current: { value: InboxAuthority } = { value: { scope, now: 1_000, expiresAt: 100_000, read: true, write: true } };
  const options: TextInstanceInboxJournalOptions = { instanceDirectory: directory, journalId: 'synthetic-journal', scope,
    readCurrent: () => current.value };
  const handles: TextInstanceInboxJournal[] = [];
  const open = (config = options) => { const handle = TextInstanceInboxJournal.open(config); handles.push(handle); return handle; };
  context.after(() => { for (const handle of handles) handle.close(); chmodSync(directory, 0o700); rmSync(directory, { recursive: true, force: true }); });
  const journal = create ? TextInstanceInboxJournal.create(options) : undefined;
  if (journal) handles.push(journal);
  return { directory, current, options, open, journal: journal!, file: join(directory, TEXT_INSTANCE_INBOX_FILE) };
}
function editDatabase(file: string, edit: (database: DatabaseSync) => void): void {
  const database = new DatabaseSync(file);
  try { edit(database); } finally { database.close(); }
}

test('synthetic integration explicitly reopens, inspects, then consumes before local work', context => {
  const store = fixture(context, false);
  assert.deepEqual(runSyntheticInboxRestartExample(store.directory), { kind: 'SYNTHETIC_ONLY', inspectedState: 'COMMITTED',
    duplicateResult: 'ALREADY_COMMITTED', consumedState: 'CONSUMED', syntheticWork: 26, recoverableBodyAfterConsume: null });
});

test('received is volatile; commit persists exact input; explicit recovery does not consume', context => {
  const store = fixture(context), message = input(), received = receiveTextInstanceInput(message);
  assert.equal(received.kind, 'RECEIVED_VOLATILE');
  assert.deepEqual(store.journal.recover().records, []);
  const committed = store.journal.commit(received);
  assert.equal(committed.result, 'COMMITTED');
  assert.equal(committed.receipt.state, 'COMMITTED');
  assert.equal('text' in committed.receipt, false);
  store.journal.close();
  const bytes = readFileSync(store.file), reopened = store.open();
  assert.equal(reopened.recover().kind, 'INSPECTION_ONLY');
  assert.deepEqual(reopened.recover().records[0]!.input, message);
  assert.deepEqual(reopened.lookup(identityOf(message)), committed.receipt);
  assert.deepEqual(readFileSync(store.file), bytes);
});

test('idempotency survives restart and binds source, session, subject and all immutable input fields', context => {
  const store = fixture(context), message = input(), received = receiveTextInstanceInput(message);
  const receipt = store.journal.commit(received).receipt;
  store.journal.close();
  const journal = store.open(), before = readFileSync(store.file);
  assert.deepEqual(journal.commit(received), { result: 'ALREADY_COMMITTED', receipt });
  assert.deepEqual(readFileSync(store.file), before);
  for (const replacement of [{ text: 'changed' }, { receivedAt: 999 }, { expiresAt: 2_001 }]) {
    rejects(() => journal.commit(receiveTextInstanceInput({ ...message, ...replacement })), 'IDEMPOTENCY_CONFLICT');
  }
  rejects(() => journal.commit(receiveTextInstanceInput({ ...message, scope: { ...scope, subjectId: 'different' } })), 'BINDING_MISMATCH');
  for (const property of ['senderId', 'channelId', 'serverEpoch', 'sessionRef'] as const) {
    const changed = { ...message, source: { ...message.source, [property]: 'another' } };
    assert.notEqual(journal.commit(receiveTextInstanceInput(changed)).receipt.key, receipt.key);
  }
  assert.equal(journal.recover().records.length, 5);
});

test('consumed and revoked are irreversible local dispositions, not model success or authority revocation', context => {
  const store = fixture(context), first = input('first'), second = input('second');
  const firstReceipt = store.journal.commit(receiveTextInstanceInput(first)).receipt;
  store.journal.commit(receiveTextInstanceInput(second));
  const consumed = { kind: 'CONSUMED', operationId: 'explicit-take' } as const;
  assert.equal(store.journal.dispose(firstReceipt.identity, consumed).receipt.state, 'CONSUMED');
  rejects(() => store.journal.dispose(identityOf(second), consumed), 'IDEMPOTENCY_CONFLICT');
  store.journal.dispose(identityOf(second), { kind: 'REVOKED', operationId: 'explicit-cancel' });
  store.journal.close();
  const journal = store.open();
  assert.equal(journal.dispose(identityOf(first), consumed).result, 'ALREADY_DISPOSED');
  assert.equal(journal.commit(receiveTextInstanceInput(first)).receipt.state, 'CONSUMED');
  assert.deepEqual(journal.recover().records.map(record => record.input), [null, null]);
  rejects(() => journal.dispose(identityOf(first), { kind: 'REVOKED', operationId: 'different' }), 'TERMINAL_CONFLICT');
  rejects(() => journal.dispose(identityOf(input('missing')), consumed), 'NOT_FOUND');
});

test('expiry is explicit and retained; inspection withholds elapsed text without mutating state', context => {
  const store = fixture(context), message = input();
  store.journal.commit(receiveTextInstanceInput(message));
  rejects(() => store.journal.dispose(identityOf(message), { kind: 'EXPIRED', operationId: 'expire' }), 'NOT_EXPIRED');
  store.current.value = { ...store.current.value, now: message.expiresAt };
  const before = readFileSync(store.file), record = store.journal.recover().records[0]!;
  assert.equal(record.expired, true); assert.equal(record.input, null); assert.equal(record.receipt.state, 'COMMITTED');
  assert.deepEqual(readFileSync(store.file), before);
  rejects(() => store.journal.dispose(identityOf(message), { kind: 'CONSUMED', operationId: 'late' }), 'EXPIRED');
  rejects(() => store.journal.commit(receiveTextInstanceInput(input('late'))), 'EXPIRED');
  assert.equal(store.journal.commit(receiveTextInstanceInput(message)).result, 'ALREADY_COMMITTED');
  store.journal.dispose(identityOf(message), { kind: 'EXPIRED', operationId: 'expire' });
  store.journal.close();
  assert.equal(store.open().lookup(identityOf(message))!.state, 'EXPIRED');
});

test('bounded capacity does not evict receipts or release slots after disposal; terminal capacity is reserved', context => {
  const store = fixture(context);
  for (let index = 0; index < TEXT_INSTANCE_INBOX_LIMITS.messages; index++) {
    const message = input(`message-${index}`);
    store.journal.commit(receiveTextInstanceInput(message));
    store.journal.dispose(identityOf(message), { kind: 'CONSUMED', operationId: `take-${index}` });
  }
  const before = readFileSync(store.file);
  rejects(() => store.journal.commit(receiveTextInstanceInput(input('overflow'))), 'CAPACITY');
  assert.equal(store.journal.commit(receiveTextInstanceInput(input('message-0'))).result, 'ALREADY_COMMITTED');
  assert.deepEqual(readFileSync(store.file), before);
  store.journal.close();
  assert.equal(store.open().recover().records.length, 64);
  assert.ok(statSync(store.file).size <= TEXT_INSTANCE_INBOX_LIMITS.databaseBytes);
});

test('canonical input byte budget is independently enforced without purging confirmed inputs', context => {
  const store = fixture(context);
  const wide = (id: string): InboxInput => ({ ...input(id), text: '\u0001'.repeat(4_096) });
  let committed = 0;
  while (committed < 64) {
    try { store.journal.commit(receiveTextInstanceInput(wide(`large-${committed}`))); committed++; }
    catch (error) { assert.equal((error as TextInstanceInboxJournalError).code, 'CAPACITY'); break; }
  }
  assert.ok(committed > 0 && committed < 64);
  for (let index = 0; index < committed; index++) {
    store.journal.dispose(identityOf(wide(`large-${index}`)), { kind: 'REVOKED', operationId: `cancel-${index}` });
  }
  store.journal.close();
  assert.equal(store.open().recover().records.length, committed);
});

test('closed records reject secrets, getters, proxies, malformed Unicode and oversized data', context => {
  const store = fixture(context), base = input();
  let getters = 0;
  const getter = Object.defineProperty({ ...base }, 'text', { get() { getters++; return 'bad'; } });
  for (const value of [getter, new Proxy(base, { ownKeys() { throw new Error('must not run'); } }),
    { ...base, cookie: 'not-accepted' }, { ...base, source: { ...base.source, nonce: 'not-accepted' } },
    { ...base, text: '\ud800' }, { ...base, text: 'x'.repeat(4_097) }, { ...base, text: '' },
    { ...base, expiresAt: base.receivedAt }, { ...base, expiresAt: base.receivedAt + 86_400_001 },
    { ...base, receivedAt: Number.NaN }, { ...base, clientMessageId: 'x'.repeat(129) },
    { ...base, clientMessageId: '../escape' }]) {
    rejects(() => receiveTextInstanceInput(value as InboxInput), 'INVALID_INPUT');
  }
  assert.equal(getters, 0);
  rejects(() => store.journal.commit({ kind: 'COMMITTED', input: base } as never), 'INVALID_INPUT');
  rejects(() => store.journal.commit(receiveTextInstanceInput({ ...base, receivedAt: 1_001 })), 'INVALID_INPUT');
  assert.equal(store.journal.recover().records.length, 0);
});

test('accepted values and returned snapshots cannot be mutated to change retained records', context => {
  const store = fixture(context), base = input(), received = receiveTextInstanceInput(base);
  (base.source as { senderId: string }).senderId = 'mutated';
  store.journal.commit(received);
  const recovery = store.journal.recover();
  assert.equal(recovery.records[0]!.input!.source.senderId, 'sender-1');
  assert.throws(() => { (recovery.records[0]!.input!.scope as { subjectId: string }).subjectId = 'mutated'; }, TypeError);
  assert.throws(() => { (recovery.records as unknown[]).pop(); }, TypeError);
});

test('authority denial, revision changes and backward clocks permanently fence reads and writes', context => {
  for (const change of [{ read: false }, { write: false }, { scope: { ...scope, consentRevision: 2 } },
    { scope: { ...scope, generation: 2 } }, { expiresAt: 1_000 }, { now: 999 }]) {
    const store = fixture(context), received = receiveTextInstanceInput(input());
    store.journal.commit(received);
    const before = readFileSync(store.file);
    store.current.value = { ...store.current.value, ...change };
    rejects(() => store.journal.commit(received), 'now' in change ? 'CLOCK_FAILED' : 'AUTHORITY_DENIED');
    store.current.value = { scope, now: 1_000, expiresAt: 100_000, read: true, write: true };
    rejects(() => store.journal.recover(), 'FENCED');
    assert.deepEqual(readFileSync(store.file), before);
  }
});

test('read-only admission can inspect but not dispose; callback throws and reentrancy never admit writes', context => {
  const store = fixture(context);
  store.journal.commit(receiveTextInstanceInput(input())); store.journal.close();
  store.current.value = { ...store.current.value, write: false };
  const readOnly = store.open();
  assert.equal(readOnly.recover().records.length, 1);
  rejects(() => readOnly.dispose(identityOf(input()), { kind: 'CONSUMED', operationId: 'take' }), 'AUTHORITY_DENIED');
  readOnly.close();
  rejects(() => store.open({ ...store.options, readCurrent: () => { throw new Error('private detail'); } }), 'AUTHORITY_DENIED');
  store.current.value = { ...store.current.value, write: true };
  let active: TextInstanceInboxJournal | undefined;
  active = store.open({ ...store.options, readCurrent: () => {
    if (active) { try { active.close(); } catch {} }
    return store.current.value;
  } });
  rejects(() => active!.recover(), 'FENCED');
});

test('create and open never fall back; wrong journal or subject cannot recover a valid file', context => {
  const store = fixture(context, false);
  rejects(() => store.open(), 'MISSING');
  assert.equal(existsSync(store.file), false);
  rejects(() => TextInstanceInboxJournal.create({ ...store.options,
    readCurrent: () => ({ ...store.current.value, write: false }) }), 'AUTHORITY_DENIED');
  assert.equal(existsSync(store.file), false);
  const created = TextInstanceInboxJournal.create(store.options); created.close();
  rejects(() => TextInstanceInboxJournal.create(store.options), 'ALREADY_EXISTS');
  const before = readFileSync(store.file);
  rejects(() => store.open({ ...store.options, journalId: 'other' }), 'BINDING_MISMATCH');
  const otherScope = { ...scope, subjectId: 'other' };
  rejects(() => store.open({ ...store.options, scope: otherScope,
    readCurrent: () => ({ ...store.current.value, scope: otherScope }) }), 'BINDING_MISMATCH');
  assert.deepEqual(readFileSync(store.file), before);
});

test('restart checks the durable time floor and close is idempotent', context => {
  const store = fixture(context);
  store.current.value = { ...store.current.value, now: 1_100 };
  store.journal.commit(receiveTextInstanceInput(input())); store.journal.close(); store.journal.close();
  rejects(() => store.journal.recover(), 'CLOSED');
  store.current.value = { ...store.current.value, now: 1_099 };
  rejects(() => store.open(), 'CLOCK_FAILED');
});

test('physical truncation, garbage, appended data and missing files are never silently repaired', context => {
  for (const damage of [(file: string) => truncateSync(file, 0), (file: string) => truncateSync(file, 100),
    (file: string) => truncateSync(file, statSync(file).size - 1), (file: string) => appendFileSync(file, 'trailer'),
    (file: string) => writeFileSync(file, 'not a database'), (file: string) => renameSync(file, file + '.retained')]) {
    const store = fixture(context);
    store.journal.commit(receiveTextInstanceInput(input())); store.journal.close(); damage(store.file);
    const before = existsSync(store.file) ? readFileSync(store.file) : null;
    rejects(() => store.open());
    assert.deepEqual(existsSync(store.file) ? readFileSync(store.file) : null, before);
  }
});

test('schema, versions, malformed JSON, hash damage and deleted committed rows fail closed', context => {
  for (const sql of ['PRAGMA user_version=2', 'UPDATE inbox_metadata SET version=2',
    "CREATE TABLE injected (value TEXT)", 'DELETE FROM inbox_events WHERE sequence=1',
    'UPDATE inbox_metadata SET event_count=0', "UPDATE inbox_events SET payload='{'",
    "UPDATE inbox_events SET digest='bad'", "UPDATE inbox_events SET previous_digest='bad'",
    'UPDATE inbox_events SET sequence=2', "UPDATE inbox_events SET payload=replace(payload,'\"version\":1','\"version\":2')",
    "UPDATE inbox_events SET payload=replace(payload,'\"version\":1','\"version\":1,\"version\":1')"] ) {
    const store = fixture(context);
    store.journal.commit(receiveTextInstanceInput(input())); store.journal.close();
    editDatabase(store.file, database => database.exec(sql));
    const before = readFileSync(store.file);
    rejects(() => store.open());
    assert.deepEqual(readFileSync(store.file), before);
  }
});

test('semantic duplicate with a valid recomputed hash chain is still corruption', context => {
  const store = fixture(context);
  store.journal.commit(receiveTextInstanceInput(input())); store.journal.close();
  editDatabase(store.file, database => {
    const row = database.prepare('SELECT * FROM inbox_events').get()!;
    const digest = inboxHash(JSON.stringify([2, row.digest, JSON.parse(row.payload as string)]));
    database.prepare('INSERT INTO inbox_events VALUES (2,?,?,?)').run(row.payload!, row.digest!, digest);
    database.prepare('UPDATE inbox_metadata SET event_count=2,head=?').run(digest);
  });
  rejects(() => store.open(), 'CORRUPT');
});

test('nonempty rollback journals and all WAL sidecars require separate recovery without deleting evidence', context => {
  for (const suffix of ['-journal', '-wal', '-shm']) {
    const store = fixture(context);
    store.journal.commit(receiveTextInstanceInput(input())); store.journal.close();
    writeFileSync(store.file + suffix, 'synthetic interrupted state', { mode: 0o600 });
    const before = readFileSync(store.file);
    rejects(() => store.open(), 'RECOVERY_REQUIRED');
    assert.deepEqual(readFileSync(store.file), before);
    assert.equal(readFileSync(store.file + suffix, 'utf8'), 'synthetic interrupted state');
  }
});

test('guard is acquired before any data-database read and contains no application state', context => {
  const store = fixture(context);
  store.journal.commit(receiveTextInstanceInput(input()));
  assert.equal(statSync(join(store.directory, TEXT_INSTANCE_INBOX_LOCK_FILE)).size, 0);
  let reads = 0;
  const original = DatabaseSync.prototype.prepare;
  const mock = context.mock.method(DatabaseSync.prototype, 'prepare', function(this: DatabaseSync, sql: string) {
    reads++; return original.call(this, sql);
  });
  rejects(() => store.open(), 'BUSY');
  mock.mock.restore();
  assert.equal(reads, 0);
  assert.equal(store.journal.recover().records.length, 1);
});

test('guard files cannot contain data, exceed their bounds, alias another file or introduce WAL', context => {
  for (const mode of ['data', 'large-journal', 'wal', 'hard-link']) {
    const store = fixture(context, false), guard = join(store.directory, TEXT_INSTANCE_INBOX_LOCK_FILE);
    writeFileSync(guard, mode === 'data' ? 'unexpected content' : '', { mode: 0o600 });
    if (mode === 'large-journal') writeFileSync(guard + '-journal', Buffer.alloc(513), { mode: 0o600 });
    if (mode === 'wal') writeFileSync(guard + '-wal', '', { mode: 0o600 });
    if (mode === 'hard-link') linkSync(guard, guard + '-alias');
    rejects(() => TextInstanceInboxJournal.create(store.options), 'PATH_DENIED');
    assert.equal(existsSync(store.file), false);
  }
});

test('live file alteration fences the handle before cached SQLite state can be exposed', context => {
  const store = fixture(context);
  store.journal.commit(receiveTextInstanceInput(input()));
  appendFileSync(store.file, 'external-tail');
  rejects(() => store.journal.recover(), 'CORRUPT');
  rejects(() => store.journal.commit(receiveTextInstanceInput(input('new'))), 'FENCED');
});

test('explicit local paths reject source trees, cloud paths, relative paths, directory aliases and hard links', context => {
  const store = fixture(context, false);
  for (const instanceDirectory of ['.', fileURLToPath(new URL('..', import.meta.url))]) {
    rejects(() => TextInstanceInboxJournal.create({ ...store.options, instanceDirectory }), 'PATH_DENIED');
  }
  const cloud = join(store.directory, 'OneDrive - Synthetic'), real = join(store.directory, 'real'), alias = join(store.directory, 'alias');
  mkdirSync(cloud, { mode: 0o700 }); mkdirSync(real, { mode: 0o700 });
  rejects(() => TextInstanceInboxJournal.create({ ...store.options, instanceDirectory: cloud }), 'PATH_DENIED');
  symlinkSync(real, alias, process.platform === 'win32' ? 'junction' : 'dir');
  rejects(() => TextInstanceInboxJournal.create({ ...store.options, instanceDirectory: alias }), 'PATH_DENIED');
  const created = TextInstanceInboxJournal.create(store.options); created.close();
  linkSync(store.file, join(store.directory, 'hard-link'));
  rejects(() => store.open(), 'PATH_DENIED');
});

test('POSIX privacy permissions are checked rather than silently repaired', { skip: process.platform === 'win32' }, context => {
  const store = fixture(context);
  store.journal.close(); chmodSync(store.file, 0o644);
  rejects(() => store.open(), 'PATH_DENIED');
  assert.equal(statSync(store.file).mode & 0o777, 0o644);
  chmodSync(store.file, 0o600); chmodSync(store.directory, 0o755);
  rejects(() => store.open(), 'PATH_DENIED');
});

test('uncertain commit fences without retry; explicit reopen distinguishes rolled back and already committed', context => {
  for (const settled of [false, true]) {
    const store = fixture(context), received = receiveTextInstanceInput(input());
    const original = DatabaseSync.prototype.exec;
    const mock = context.mock.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
      if (sql === 'COMMIT') { if (settled) original.call(this, sql); throw new Error('synthetic lost commit result'); }
      return original.call(this, sql);
    });
    rejects(() => store.journal.commit(received), 'COMMIT_UNKNOWN');
    mock.mock.restore();
    rejects(() => store.journal.recover(), 'FENCED');
    store.journal.close();
    const journal = store.open();
    assert.equal(journal.recover().records.length, settled ? 1 : 0);
    if (settled) assert.equal(journal.commit(received).result, 'ALREADY_COMMITTED');
  }
});

test('failed provisioning cannot be retried as a new empty instance', context => {
  const store = fixture(context, false), original = DatabaseSync.prototype.exec;
  const mock = context.mock.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
    original.call(this, sql);
    if (sql === 'COMMIT') throw new Error('synthetic lost provisioning result');
  });
  rejects(() => TextInstanceInboxJournal.create(store.options), 'COMMIT_UNKNOWN');
  mock.mock.restore();
  rejects(() => TextInstanceInboxJournal.create(store.options), 'ALREADY_EXISTS');
  assert.equal(store.open().recover().records.length, 0);
});

const childPath = fileURLToPath(new URL('./text-instance-inbox-journal-child.ts', import.meta.url));
async function heldChild(context: TestContext, directory: string, mode: string) {
  const child = spawn(process.execPath, [childPath, directory, mode], { stdio: ['ignore', 'ignore', 'pipe', 'ipc'], windowsHide: true });
  context.after(async () => { if (child.exitCode === null && child.signalCode === null) { const exited = once(child, 'exit'); child.kill('SIGKILL'); await exited; } });
  await new Promise<void>((resolve, reject) => {
    child.once('message', message => { if ((message as { ready?: boolean }).ready) resolve(); else reject(new Error('child refused')); });
    child.once('error', reject);
    child.once('exit', () => reject(new Error('child exited before ready')));
  });
  return child;
}
function probe(directory: string): { code?: string; states?: string[]; texts?: (string | null)[] } {
  const result = spawnSync(process.execPath, [childPath, directory, 'probe'], { encoding: 'utf8', windowsHide: true, timeout: 10_000 });
  assert.equal(result.status, 0, result.stderr);
  return JSON.parse(result.stdout);
}

test('independent process is excluded; abrupt writer death preserves confirmed input', { timeout: 15_000 }, async context => {
  const store = fixture(context, false), child = await heldChild(context, store.directory, 'committed-hold');
  assert.equal(probe(store.directory).code, 'BUSY');
  const exited = once(child, 'exit'); child.kill('SIGKILL'); await exited;
  assert.deepEqual(probe(store.directory).states, ['COMMITTED']);
  assert.deepEqual(probe(store.directory).texts, [input().text]);
});

test('crash after durable consume never returns a restart-dispatchable body', { timeout: 15_000 }, async context => {
  const store = fixture(context);
  store.journal.commit(receiveTextInstanceInput(input())); store.journal.close();
  const child = await heldChild(context, store.directory, 'consumed-hold');
  const exited = once(child, 'exit'); child.kill('SIGKILL'); await exited;
  assert.deepEqual(probe(store.directory), { states: ['CONSUMED'], texts: [null] });
});

test('killed uncommitted SQLite write leaves evidence and fails closed without auto recovery', { timeout: 15_000 }, async context => {
  const store = fixture(context);
  store.journal.commit(receiveTextInstanceInput(input())); store.journal.close();
  const before = readFileSync(store.file), child = await heldChild(context, store.directory, 'dirty-hold');
  assert.equal(probe(store.directory).code, 'BUSY');
  const exited = once(child, 'exit'); child.kill('SIGKILL'); await exited;
  const journal = readFileSync(store.file + '-journal');
  assert.ok(journal.length > 0);
  assert.equal(probe(store.directory).code, 'RECOVERY_REQUIRED');
  assert.deepEqual(readFileSync(store.file), before);
  assert.deepEqual(readFileSync(store.file + '-journal'), journal);
});
