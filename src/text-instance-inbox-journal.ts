import { closeSync, existsSync, fsyncSync, lstatSync, openSync, realpathSync } from 'node:fs';
import type { Stats } from 'node:fs';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import { isProxy } from 'node:util/types';
import { applyInboxEvent, identityOf, inboxAuthority, inboxDisposition, inboxEvent, inboxFail, inboxHash, inboxId,
  inboxIdentity, inboxKey, inboxReceived, inboxRecord, inboxScope, inboxTime, TEXT_INSTANCE_INBOX_LIMITS,
  TextInstanceInboxJournalError } from './text-instance-inbox-journal-format.ts';
import type { InboxAuthority, InboxDisposition, InboxEntry, InboxEvent, InboxIdentity, InboxInput, InboxReceipt,
  InboxScope, ReceivedInboxInput } from './text-instance-inbox-journal-format.ts';

export { receiveTextInstanceInput, TEXT_INSTANCE_INBOX_LIMITS, TextInstanceInboxJournalError } from './text-instance-inbox-journal-format.ts';
export type { InboxAuthority, InboxDisposition, InboxIdentity, InboxInput, InboxReceipt, InboxScope, InboxSource,
  ReceivedInboxInput } from './text-instance-inbox-journal-format.ts';
export const TEXT_INSTANCE_INBOX_FILE = 'text-instance-inbox.sqlite';
export const TEXT_INSTANCE_INBOX_LOCK_FILE = 'text-instance-inbox-writer.sqlite';
export type TextInstanceInboxJournalOptions = Readonly<{ instanceDirectory: string; journalId: string; scope: InboxScope;
  readCurrent: () => InboxAuthority }>;
export type InboxCommitResult = Readonly<{ result: 'COMMITTED' | 'ALREADY_COMMITTED'; receipt: InboxReceipt }>;
export type InboxCommitRef = Readonly<{ journalId: string; key: string; commitSequence: number }>;
export type InboxUtf8Range = Readonly<{ unit: 'UTF8_BYTES'; startInclusive: number; endExclusive: number }>;
export type InboxRangeObservation = 'MATCH_AT_THIS_READ' | 'NO_WITNESS:ORIGIN_MISMATCH' | 'NO_WITNESS:NOT_READABLE'
  | 'NO_WITNESS:INVALID_RANGE' | 'NO_WITNESS:SPLIT_UTF8' | 'NO_WITNESS:INVALID_TEXT' | 'NO_WITNESS:BYTES_DIFFER';
export type InboxDispositionResult = Readonly<{ result: 'DISPOSED' | 'ALREADY_DISPOSED'; receipt: InboxReceipt }>;
export type InboxRecovery = Readonly<{ kind: 'INSPECTION_ONLY'; records: readonly Readonly<{ receipt: InboxReceipt;
  input: InboxInput | null; expired: boolean }>[] }>;
const LIMITS = TEXT_INSTANCE_INBOX_LIMITS;
const SOURCE_ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const METADATA_SQL = 'CREATE TABLE inbox_metadata (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, journal_id TEXT NOT NULL, scope TEXT NOT NULL, created_at INTEGER NOT NULL, event_count INTEGER NOT NULL, head TEXT NOT NULL) STRICT';
const EVENTS_SQL = 'CREATE TABLE inbox_events (sequence INTEGER PRIMARY KEY, payload TEXT NOT NULL, previous_digest TEXT NOT NULL, digest TEXT NOT NULL) STRICT';
type Snapshot = { entries: Map<string, InboxEntry>; count: number; head: string; lastAt: number; inputBytes: number };
type Change<Result> = { result: Result; event?: InboxEvent };

function samePath(first: string, second: string): boolean {
  return process.platform === 'win32' ? first.toLowerCase() === second.toLowerCase() : first === second;
}
function checkedDirectory(value: unknown): string {
  if (typeof value !== 'string' || !isAbsolute(value) || value.includes('\0') || /^[/\\]{2}/.test(value)) inboxFail('PATH_DENIED');
  const absolute = resolve(value), real = realpathSync(absolute), stat = lstatSync(absolute);
  const sourceRelative = relative(SOURCE_ROOT, real);
  if (!samePath(absolute, real) || !stat.isDirectory() || stat.isSymbolicLink()
    || sourceRelative === '' || (!sourceRelative.startsWith(`..${sep}`) && sourceRelative !== '..' && !isAbsolute(sourceRelative))
    || real.split(/[/\\]/).some(part => /^onedrive(?:\s|$)/i.test(part))) inboxFail('PATH_DENIED');
  checkPrivate(stat);
  return real;
}
function checkPrivate(stat: Stats): void {
  if (process.platform !== 'win32' && ((Number(stat.mode) & 0o077) !== 0 || stat.uid !== process.geteuid?.())) inboxFail('PATH_DENIED');
}
function fileStamp(path: string, maxBytes: number = LIMITS.databaseBytes): string {
  const stat = lstatSync(path);
  if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1 || stat.size > maxBytes) inboxFail('PATH_DENIED');
  checkPrivate(stat);
  return `${stat.dev}:${stat.ino}`;
}
function directoryStamp(path: string): string { const stat = lstatSync(path); return `${stat.dev}:${stat.ino}`; }
function fileVersion(path: string): string {
  const stat = lstatSync(path, { bigint: true });
  return `${stat.size}:${stat.mtimeNs}:${stat.ctimeNs}`;
}
function noSidecars(path: string): void {
  for (const suffix of ['-journal', '-wal', '-shm']) {
    try {
      const stat = lstatSync(path + suffix);
      if (suffix === '-journal' && stat.size === 0) { fileStamp(path + suffix); continue; }
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') continue;
      throw error;
    }
    inboxFail('RECOVERY_REQUIRED');
  }
}
function checkLockFiles(path: string): void {
  for (const [suffix, maxBytes] of [['', 0], ['-journal', 512], ['-wal', 0], ['-shm', 0]] as const) {
    try {
      fileStamp(path + suffix, maxBytes);
      if (suffix === '-wal' || suffix === '-shm') inboxFail('PATH_DENIED');
    } catch (error) {
      if (suffix !== '' && (error as NodeJS.ErrnoException).code === 'ENOENT') continue;
      throw error;
    }
  }
}
function sqliteBusy(error: unknown): boolean {
  const code = (error as { errcode?: unknown })?.errcode;
  return typeof code === 'number' && [5, 6].includes(code & 255);
}
function rootDigest(journalId: string, scope: InboxScope, createdAt: number): string {
  return inboxHash(JSON.stringify(['TEXT_INSTANCE_INBOX_V1', journalId, scope, createdAt]));
}

function compareUtf8Range(text: string, range: Record<string, unknown>, exactText: string): InboxRangeObservation {
  const { unit, startInclusive: start, endExclusive: end } = range;
  const bytes = Buffer.from(text, 'utf8');
  if (unit !== 'UTF8_BYTES' || typeof start !== 'number' || !Number.isSafeInteger(start) || Object.is(start, -0) || start < 0
    || typeof end !== 'number' || !Number.isSafeInteger(end) || end <= start || end > bytes.length) return 'NO_WITNESS:INVALID_RANGE';
  const boundary = (offset: number) => offset === bytes.length || (bytes[offset]! & 0xc0) !== 0x80;
  if (!boundary(start) || !boundary(end)) return 'NO_WITNESS:SPLIT_UTF8';
  if (typeof exactText !== 'string' || exactText.length > LIMITS.textUnits) return 'NO_WITNESS:INVALID_TEXT';
  const candidate = Buffer.from(exactText, 'utf8');
  if (candidate.toString('utf8') !== exactText) return 'NO_WITNESS:INVALID_TEXT';
  return bytes.subarray(start, end).equals(candidate) ? 'MATCH_AT_THIS_READ' : 'NO_WITNESS:BYTES_DIFFER';
}

export class TextInstanceInboxJournal {
  #directory: string;
  #path: string;
  #directoryStamp: string;
  #fileStamp = '';
  #fileVersion = '';
  #journalId: string;
  #scope: InboxScope;
  #readCurrent: () => InboxAuthority;
  #db: DatabaseSync | null = null;
  #guard: DatabaseSync | null = null;
  #guardPath: string;
  #guardStamp = '';
  #closed = false;
  #fenced = false;
  #busy = false;
  #lastNow = 0;

  private constructor(options: TextInstanceInboxJournalOptions) {
    this.#directory = checkedDirectory(options.instanceDirectory);
    this.#path = join(this.#directory, TEXT_INSTANCE_INBOX_FILE);
    this.#guardPath = join(this.#directory, TEXT_INSTANCE_INBOX_LOCK_FILE);
    this.#directoryStamp = directoryStamp(this.#directory);
    this.#journalId = options.journalId;
    this.#scope = options.scope;
    this.#readCurrent = options.readCurrent;
  }
  static create(options: TextInstanceInboxJournalOptions): TextInstanceInboxJournal { return this.#initialize(options, true); }
  static open(options: TextInstanceInboxJournalOptions): TextInstanceInboxJournal { return this.#initialize(options, false); }
  static #initialize(value: TextInstanceInboxJournalOptions, create: boolean): TextInstanceInboxJournal {
    const options = inboxRecord(value, ['instanceDirectory', 'journalId', 'scope', 'readCurrent']);
    if (typeof options.instanceDirectory !== 'string' || typeof options.readCurrent !== 'function' || isProxy(options.readCurrent)) inboxFail('INVALID_INPUT');
    const journalId = inboxId(options.journalId), scope = inboxScope(options.scope);
    let journal: TextInstanceInboxJournal | undefined, writing = false;
    try {
      journal = new TextInstanceInboxJournal({ instanceDirectory: options.instanceDirectory, journalId, scope,
        readCurrent: options.readCurrent as () => InboxAuthority });
      journal.#busy = true;
      const now = journal.#gate(create ? 'write' : 'read');
      journal.#acquireGuard();
      noSidecars(journal.#path);
      if (create) {
        let descriptor: number;
        try { descriptor = openSync(journal.#path, 'wx', 0o600); } catch (error) {
          if ((error as NodeJS.ErrnoException).code === 'EEXIST') inboxFail('ALREADY_EXISTS');
          throw error;
        }
        writing = true;
        try { fsyncSync(descriptor); } finally { closeSync(descriptor); }
      } else if (!existsSync(journal.#path)) inboxFail('MISSING');
      journal.#fileStamp = fileStamp(journal.#path);
      journal.#db = new DatabaseSync(journal.#path, { timeout: 0, allowExtension: false, enableDoubleQuotedStringLiterals: false });
      const database = journal.#db;
      database.exec('PRAGMA trusted_schema=OFF;');
      if (database.prepare('PRAGMA journal_mode').get()!.journal_mode !== 'delete') inboxFail('CORRUPT');
      database.exec('PRAGMA synchronous=EXTRA; PRAGMA temp_store=MEMORY; PRAGMA cache_spill=OFF; PRAGMA locking_mode=EXCLUSIVE; PRAGMA journal_size_limit=0;');
      if (create) database.exec(`PRAGMA page_size=${LIMITS.pageBytes};`);
      database.exec(`PRAGMA max_page_count=${LIMITS.databaseBytes / LIMITS.pageBytes}; BEGIN EXCLUSIVE;`);
      if (create) {
        database.exec(`${METADATA_SQL}; ${EVENTS_SQL}; PRAGMA user_version=1;`);
        database.prepare('INSERT INTO inbox_metadata VALUES (1,1,?,?,?,0,?)').run(journalId, JSON.stringify(scope), now, rootDigest(journalId, scope, now));
      }
      const snapshot = journal.#scan();
      if (now < snapshot.lastAt) inboxFail('CLOCK_FAILED');
      database.exec('COMMIT');
      journal.#checkFiles(true);
      journal.#busy = false;
      return journal;
    } catch (error) {
      if (journal) { journal.#fenced = true; try { journal.#release(); } catch {} }
      if (writing) inboxFail('COMMIT_UNKNOWN');
      if (error instanceof TextInstanceInboxJournalError) throw error;
      inboxFail(sqliteBusy(error) ? 'BUSY' : 'IO_FAILED');
    }
  }
  #acquireGuard(): void {
    try { const descriptor = openSync(this.#guardPath, 'wx', 0o600); closeSync(descriptor); } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
    }
    checkLockFiles(this.#guardPath);
    this.#guardStamp = fileStamp(this.#guardPath, 0);
    this.#guard = new DatabaseSync(this.#guardPath, { timeout: 0, allowExtension: false, enableDoubleQuotedStringLiterals: false });
    this.#guard.exec('PRAGMA trusted_schema=OFF; BEGIN IMMEDIATE;');
    checkLockFiles(this.#guardPath);
    if (fileStamp(this.#guardPath, 0) !== this.#guardStamp) inboxFail('PATH_DENIED');
  }
  #release(): void {
    this.#db?.close(); this.#db = null;
    this.#guard?.close(); this.#guard = null;
  }
  #gate(right: 'read' | 'write'): number {
    if (this.#closed) inboxFail('CLOSED');
    if (this.#fenced) inboxFail('FENCED');
    let current: InboxAuthority;
    try { current = inboxAuthority(this.#readCurrent()); } catch { this.#fenced = true; inboxFail('AUTHORITY_DENIED'); }
    if (this.#closed || this.#fenced) inboxFail('FENCED');
    if (JSON.stringify(current.scope) !== JSON.stringify(this.#scope) || !current.read || (right === 'write' && !current.write)
      || current.now >= current.expiresAt) { this.#fenced = true; inboxFail('AUTHORITY_DENIED'); }
    if (current.now < this.#lastNow) { this.#fenced = true; inboxFail('CLOCK_FAILED'); }
    this.#lastNow = current.now;
    return current.now;
  }
  #checkFiles(afterCommit = false): void {
    if (!samePath(checkedDirectory(this.#directory), this.#directory) || directoryStamp(this.#directory) !== this.#directoryStamp
      || fileStamp(this.#path) !== this.#fileStamp) inboxFail('PATH_DENIED');
    checkLockFiles(this.#guardPath);
    if (fileStamp(this.#guardPath, 0) !== this.#guardStamp) inboxFail('PATH_DENIED');
    noSidecars(this.#path);
    const version = fileVersion(this.#path);
    if (!afterCommit && version !== this.#fileVersion) inboxFail('CORRUPT');
    const pages = this.#db!.prepare('PRAGMA page_count').get()!.page_count;
    if (typeof pages !== 'number' || lstatSync(this.#path).size !== pages * LIMITS.pageBytes) inboxFail('CORRUPT');
    this.#fileVersion = version;
  }
  #scan(): Snapshot {
    const database = this.#db!;
    if (database.prepare('PRAGMA user_version').get()!.user_version !== 1) inboxFail('UNSUPPORTED_VERSION');
    for (const [name, expected] of [['journal_mode', 'delete'], ['synchronous', 3], ['page_size', LIMITS.pageBytes],
      ['trusted_schema', 0], ['temp_store', 2], ['cache_spill', 0], ['locking_mode', 'exclusive'], ['journal_size_limit', 0]] as const) {
      if (database.prepare(`PRAGMA ${name}`).get()![name] !== expected) inboxFail('CORRUPT');
    }
    const integrity = database.prepare('PRAGMA integrity_check(1)').get();
    if (integrity?.integrity_check !== 'ok') inboxFail('CORRUPT');
    const schema = database.prepare("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY name").all().map(row => row.sql);
    if (JSON.stringify(schema) !== JSON.stringify([EVENTS_SQL, METADATA_SQL])) inboxFail('CORRUPT');
    const metadataRows = database.prepare('SELECT * FROM inbox_metadata LIMIT 2').all();
    const metadata = metadataRows[0];
    if (metadataRows.length !== 1 || !metadata || metadata.id !== 1) inboxFail('CORRUPT');
    if (metadata.version !== 1) inboxFail('UNSUPPORTED_VERSION');
    if (metadata.journal_id !== this.#journalId || metadata.scope !== JSON.stringify(this.#scope)) inboxFail('BINDING_MISMATCH');
    const createdAt = inboxTime(metadata.created_at), count = inboxTime(metadata.event_count);
    if (count > LIMITS.events) inboxFail('CORRUPT');
    const rows = database.prepare('SELECT * FROM inbox_events ORDER BY sequence LIMIT ?').all(LIMITS.events + 1);
    if (rows.length !== count) inboxFail('CORRUPT');
    let head = rootDigest(this.#journalId, this.#scope, createdAt), lastAt = createdAt, inputBytes = 0;
    const entries = new Map<string, InboxEntry>();
    for (const [index, row] of rows.entries()) {
      if (row.sequence !== index + 1 || row.previous_digest !== head || typeof row.payload !== 'string'
        || Buffer.byteLength(row.payload) > LIMITS.eventBytes) inboxFail('CORRUPT');
      const event = inboxEvent(JSON.parse(row.payload));
      if (JSON.stringify(event) !== row.payload || event.at < lastAt) inboxFail('CORRUPT');
      const digest = inboxHash(JSON.stringify([row.sequence, head, event]));
      if (row.digest !== digest) inboxFail('CORRUPT');
      applyInboxEvent(entries, event, index + 1, this.#scope);
      if (event.kind === 'COMMITTED') inputBytes += Buffer.byteLength(JSON.stringify(event.input));
      if (entries.size > LIMITS.messages || inputBytes > LIMITS.retainedInputBytes) inboxFail('CORRUPT');
      head = digest; lastAt = event.at;
    }
    if (metadata.head !== head) inboxFail('CORRUPT');
    return { entries, count, head, lastAt, inputBytes };
  }
  #operation<Result>(right: 'read' | 'write', action: (snapshot: Snapshot, now: number) => Change<Result>): Result {
    if (this.#busy) inboxFail('REENTRANT');
    this.#busy = true;
    let transaction = false, writing = false, validated = false;
    try {
      const now = this.#gate(right);
      this.#checkFiles();
      this.#db!.exec('BEGIN EXCLUSIVE'); transaction = true;
      const snapshot = this.#scan();
      if (now < snapshot.lastAt) inboxFail('CLOCK_FAILED');
      validated = true;
      const change = action(snapshot, now);
      validated = false;
      if (change.event) {
        const sequence = snapshot.count + 1, payload = JSON.stringify(change.event);
        if (sequence > LIMITS.events || Buffer.byteLength(payload) > LIMITS.eventBytes) inboxFail('CAPACITY');
        const digest = inboxHash(JSON.stringify([sequence, snapshot.head, change.event]));
        writing = true;
        this.#db!.prepare('INSERT INTO inbox_events VALUES (?,?,?,?)').run(sequence, payload, snapshot.head, digest);
        this.#db!.prepare('UPDATE inbox_metadata SET event_count=?,head=? WHERE id=1').run(sequence, digest);
      }
      this.#db!.exec('COMMIT'); transaction = false;
      this.#checkFiles(writing);
      return change.result;
    } catch (error) {
      if (transaction) { try { this.#db!.exec('ROLLBACK'); } catch { this.#fenced = true; } }
      if (writing) { this.#fenced = true; inboxFail('COMMIT_UNKNOWN'); }
      if (!validated || !(error instanceof TextInstanceInboxJournalError)) this.#fenced = true;
      if (error instanceof TextInstanceInboxJournalError) throw error;
      inboxFail(sqliteBusy(error) ? 'BUSY' : 'IO_FAILED');
    } finally { this.#busy = false; }
  }
  #checkIdentityScope(scope: InboxScope): void {
    if (JSON.stringify(scope) !== JSON.stringify(this.#scope)) inboxFail('BINDING_MISMATCH');
  }
  #identity(value: InboxIdentity): InboxIdentity {
    const identity = inboxIdentity(value);
    this.#checkIdentityScope(identity.scope);
    return identity;
  }
  commit(value: ReceivedInboxInput): InboxCommitResult {
    const input = inboxReceived(value), identity = this.#identity(identityOf(input)), key = inboxKey(identity);
    return this.#operation<InboxCommitResult>('write', (snapshot, now) => {
      const existing = snapshot.entries.get(key);
      if (existing) {
        if (JSON.stringify(existing.input) !== JSON.stringify(input)) inboxFail('IDEMPOTENCY_CONFLICT');
        return { result: Object.freeze({ result: 'ALREADY_COMMITTED', receipt: existing.receipt }) };
      }
      if (input.receivedAt > now) inboxFail('INVALID_INPUT');
      if (now >= input.expiresAt) inboxFail('EXPIRED');
      if (snapshot.entries.size >= LIMITS.messages || snapshot.inputBytes + Buffer.byteLength(JSON.stringify(input)) > LIMITS.retainedInputBytes) inboxFail('CAPACITY');
      const event: InboxEvent = { version: 1, kind: 'COMMITTED', input, at: now };
      applyInboxEvent(snapshot.entries, event, snapshot.count + 1, this.#scope);
      return { event, result: Object.freeze({ result: 'COMMITTED', receipt: snapshot.entries.get(key)!.receipt }) };
    });
  }
  lookup(value: InboxIdentity): InboxReceipt | null {
    const key = inboxKey(this.#identity(value));
    return this.#operation('read', snapshot => ({ result: snapshot.entries.get(key)?.receipt ?? null }));
  }
  verifyCommittedUtf8Range(value: InboxIdentity, original: InboxCommitRef, range: InboxUtf8Range, exactText: string): InboxRangeObservation {
    const identity = inboxIdentity(value), ref = inboxRecord(original, ['journalId', 'key', 'commitSequence']);
    const span = inboxRecord(range, ['unit', 'startInclusive', 'endExclusive']);
    return this.#operation<InboxRangeObservation>('read', (snapshot, now) => {
      this.#checkIdentityScope(identity.scope);
      const key = inboxKey(identity);
      const entry = snapshot.entries.get(key);
      if (!entry || ref.journalId !== this.#journalId || ref.key !== key || ref.commitSequence !== entry.receipt.commitSequence)
        return { result: 'NO_WITNESS:ORIGIN_MISMATCH' };
      if (entry.receipt.state !== 'COMMITTED' || now >= entry.input.expiresAt) return { result: 'NO_WITNESS:NOT_READABLE' };
      return { result: compareUtf8Range(entry.input.text, span, exactText) };
    });
  }
  recover(): InboxRecovery {
    return this.#operation('read', (snapshot, now) => ({ result: Object.freeze({ kind: 'INSPECTION_ONLY',
      records: Object.freeze([...snapshot.entries.values()].map(entry => Object.freeze({ receipt: entry.receipt,
        expired: now >= entry.input.expiresAt, input: entry.receipt.state === 'COMMITTED' && now < entry.input.expiresAt ? entry.input : null }))) }) }));
  }
  dispose(value: InboxIdentity, rawDisposition: InboxDisposition): InboxDispositionResult {
    const key = inboxKey(this.#identity(value)), disposition = inboxDisposition(rawDisposition);
    return this.#operation<InboxDispositionResult>('write', (snapshot, now) => {
      const entry = snapshot.entries.get(key);
      if (!entry) inboxFail('NOT_FOUND');
      if (entry.receipt.disposition) {
        if (JSON.stringify(entry.receipt.disposition) !== JSON.stringify(disposition)) inboxFail('TERMINAL_CONFLICT');
        return { result: Object.freeze({ result: 'ALREADY_DISPOSED', receipt: entry.receipt }) };
      }
      if ([...snapshot.entries.values()].some(item => item.receipt.disposition?.operationId === disposition.operationId)) inboxFail('IDEMPOTENCY_CONFLICT');
      if (disposition.kind === 'EXPIRED' && now < entry.input.expiresAt) inboxFail('NOT_EXPIRED');
      if (disposition.kind === 'CONSUMED' && now >= entry.input.expiresAt) inboxFail('EXPIRED');
      const event: InboxEvent = { version: 1, kind: 'DISPOSED', key, disposition, at: now };
      applyInboxEvent(snapshot.entries, event, snapshot.count + 1, this.#scope);
      return { event, result: Object.freeze({ result: 'DISPOSED', receipt: snapshot.entries.get(key)!.receipt }) };
    });
  }
  close(): void {
    if (this.#closed) return;
    if (this.#busy) { this.#fenced = true; inboxFail('REENTRANT'); }
    this.#closed = true;
    try { this.#release(); } catch { this.#fenced = true; inboxFail('IO_FAILED'); }
  }
}
