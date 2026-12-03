/** One append-only SQLite journal for percept history, cues, effector intents/receipts and displayed cuts.
 * Stream append is legal only inside transaction(); no append commits independently. This is an internal
 * transport/perception journal, not MemoryStore authority. Recovery is inspection only and never dispatches.
 * File/guard discipline follows text-instance-inbox-journal.ts, with no inbox disposition semantics reused. */
import { createHash } from 'node:crypto';
import { closeSync, existsSync, fsyncSync, lstatSync, openSync, realpathSync } from 'node:fs';
import type { Stats } from 'node:fs';
import type { HistoryEntry, WroteEntry } from './percept-history.ts';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';
import { disjoint } from './anchored-codec.ts';
import { CommittedLookIndex, originalLook } from './committed-look.ts';
import { deepFreeze, label } from './sensory-validation.ts';

export const PERCEPTUAL_JOURNAL_FILE = 'perceptual.sqlite';
export const PERCEPTUAL_JOURNAL_LOCK_FILE = 'perceptual-writer.sqlite';
// records/payloadBytes bound ONE transaction's staged rows, not the lifetime of the instance.
// SQLite grows on demand up to its file-format/page limit (or earlier disk/runtime failure).
// The read cache target does not include bounded dirty transaction pages or caller-owned snapshots.
export const PERCEPTUAL_JOURNAL_LIMITS = Object.freeze({
  records: 8192, recordBytes: 128 * 1024, payloadBytes: 8 * 1024 * 1024,
  databaseBytes: 0xffff_fffe * 4096, pageBytes: 4096, readPageRecords: 64, cacheKiB: 2048,
});
export const PERCEPTUAL_STREAMS = Object.freeze([
  'history', 'events', 'said', 'written', 'reading', 'faults', 'ingress', 'cycles', 'dispatch', 'intraday_use', 'intraday_percept',
] as const);
export type PerceptualStream = typeof PERCEPTUAL_STREAMS[number];
export type RecordStore<T> = Readonly<{ append(value: T): void; all(): readonly T[]; size(): number }>;
export type PerceptualJournalOptions = Readonly<{ instanceDirectory: string; journalId: string; bodyId: string; indexCommittedLooks?: true;
  /** Independently retained custody directory for the committed chain head. */
  anchorDirectory?: string }>;
export type JournalRecord = Readonly<{ sequence: number; stream: PerceptualStream; value: unknown }>;
export type CommittedHistoryEntry = Readonly<{ sequence: number; historyIndex: number; entry: HistoryEntry;
  priorWriting: WroteEntry | null }>;
export type PerceptualRecovery = Readonly<{ kind: 'INSPECTION_ONLY'; records: readonly JournalRecord[] }>;
export class PerceptualJournalError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'PerceptualJournalError'; this.code = code; }
}
function deny(code: string): never { throw new PerceptualJournalError(code); }
const hash = (value: string) => createHash('sha256').update(value).digest('hex');
const LIMITS = PERCEPTUAL_JOURNAL_LIMITS;
const SOURCE_ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const META_SQL = 'CREATE TABLE perceptual_metadata (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, journal_id TEXT NOT NULL, body_id TEXT NOT NULL, event_count INTEGER NOT NULL, payload_bytes INTEGER NOT NULL, head TEXT NOT NULL) STRICT';
const HEAD_SQL = 'CREATE TABLE journal_head (id INTEGER PRIMARY KEY CHECK(id=1), root TEXT NOT NULL, sequence INTEGER NOT NULL, digest TEXT NOT NULL) STRICT';
const HEAD_BYTES = 64 * 1024;
type ExternalHead = { directory: string; directoryStamp: string; path: string; stamp: string; version: string };
const EVENTS_SQL = 'CREATE TABLE perceptual_events (sequence INTEGER PRIMARY KEY, stream TEXT NOT NULL, payload TEXT NOT NULL, previous_digest TEXT NOT NULL, digest TEXT NOT NULL) STRICT';
// Reject oversized corrupt fields in SQLite before materializing a read page in JavaScript.
const READ_COLUMNS = 'sequence, CASE WHEN stream IN (' + PERCEPTUAL_STREAMS.map(name => "'" + name + "'").join(',')
  + ') THEN stream END AS stream, CASE WHEN length(CAST(payload AS BLOB))<=' + LIMITS.recordBytes
  + ' THEN payload END AS payload, CASE WHEN length(previous_digest)=64 THEN previous_digest END AS previous_digest,'
  + ' CASE WHEN length(digest)=64 THEN digest END AS digest';
const samePath = (a: string, b: string) => process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b;
function privateFile(stat: Stats): void {
  if (process.platform !== 'win32' && ((stat.mode & 0o077) !== 0 || stat.uid !== process.geteuid?.())) deny('PATH_DENIED');
}
function checkedDirectory(value: string): string {
  if (typeof value !== 'string' || !isAbsolute(value) || value.includes('\0') || /^[/\\]{2}/.test(value)) deny('PATH_DENIED');
  const absolute = resolve(value), real = realpathSync(absolute), stat = lstatSync(absolute), fromSource = relative(SOURCE_ROOT, real);
  if (!samePath(absolute, real) || !stat.isDirectory() || stat.isSymbolicLink()
    || fromSource === '' || (!fromSource.startsWith('..' + sep) && fromSource !== '..' && !isAbsolute(fromSource))
    || real.split(/[/\\]/).some(part => /^onedrive(?:\s|$)/i.test(part))) deny('PATH_DENIED');
  privateFile(stat);
  return real;
}
function fileStamp(path: string, maxBytes: number = LIMITS.databaseBytes): string {
  const stat = lstatSync(path);
  if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1 || stat.size > maxBytes) deny('PATH_DENIED');
  privateFile(stat);
  return String(stat.dev) + ':' + String(stat.ino);
}
function directoryStamp(path: string): string {
  const stat = lstatSync(path); return String(stat.dev) + ':' + String(stat.ino);
}
function fileVersion(path: string): string {
  const stat = lstatSync(path, { bigint: true }); return String(stat.size) + ':' + String(stat.mtimeNs) + ':' + String(stat.ctimeNs);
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
    deny('RECOVERY_REQUIRED');
  }
}
function checkGuard(path: string): void {
  for (const [suffix, maximum] of [['', 0], ['-journal', 512], ['-wal', 0], ['-shm', 0]] as const) {
    try {
      fileStamp(path + suffix, maximum);
      if (suffix === '-wal' || suffix === '-shm') deny('PATH_DENIED');
    } catch (error) {
      if (suffix !== '' && (error as NodeJS.ErrnoException).code === 'ENOENT') continue;
      throw error;
    }
  }
}
function busy(error: unknown): boolean {
  const code = (error as { errcode?: unknown })?.errcode;
  return typeof code === 'number' && [5, 6].includes(code & 255);
}
function encoded(value: unknown): string {
  const result = JSON.stringify(value);
  if (typeof result !== 'string' || Buffer.byteLength(result) > LIMITS.recordBytes) deny('RECORD_LIMIT');
  return result;
}

/** Instances retain the writer guard until close. A failed transaction permanently fences this instance:
 * helper RAM may already have advanced, so even a successful rollback must not permit further operations. */
export class PerceptualJournal {
  #directory: string;
  #path: string;
  #guardPath: string;
  #directoryStamp: string;
  #fileStamp = '';
  #fileVersion = '';
  #guardStamp = '';
  #anchor?: ExternalHead;
  #journalId: string;
  #bodyId: string;
  #db: DatabaseSync | null = null;
  #guard: DatabaseSync | null = null;
  #count = 0;
  #streamCounts = new Map<PerceptualStream, number>(PERCEPTUAL_STREAMS.map(name => [name, 0]));
  #pending: JournalRecord[] | null = null;
  #pendingBytes = 0;
  #looks: CommittedLookIndex | null;
  #bytes = 0;
  #head: string;
  #closed = false;
  #fenced = false;

  private constructor(options: PerceptualJournalOptions) {
    this.#looks = options.indexCommittedLooks === true ? new CommittedLookIndex() : null;
    this.#directory = checkedDirectory(options.instanceDirectory);
    this.#path = join(this.#directory, PERCEPTUAL_JOURNAL_FILE);
    this.#guardPath = join(this.#directory, PERCEPTUAL_JOURNAL_LOCK_FILE);
    this.#directoryStamp = directoryStamp(this.#directory);
    this.#journalId = label(options.journalId);
    this.#bodyId = label(options.bodyId);
    this.#head = this.#rootDigest();
    if (options.anchorDirectory !== undefined) {
      const directory = checkedDirectory(options.anchorDirectory);
      disjoint(this.#directory, directory);
      this.#anchor = { directory, directoryStamp: directoryStamp(directory),
        path: join(directory, this.#head + '.sqlite'), stamp: '', version: '' };
    }
  }
  static create(options: PerceptualJournalOptions): PerceptualJournal { return this.#open(options, 'create'); }
  static open(options: PerceptualJournalOptions): PerceptualJournal { return this.#open(options, 'open'); }
  static openOrCreate(options: PerceptualJournalOptions): PerceptualJournal { return this.#open(options, 'auto'); }
  static #open(options: PerceptualJournalOptions, mode: 'create' | 'open' | 'auto'): PerceptualJournal {
    let journal: PerceptualJournal | undefined, writing = false;
    try {
      journal = new PerceptualJournal(options);
      // This guard comes BEFORE inspecting data sidecars/opening SQLite, which might otherwise recover a hot journal.
      journal.#acquireGuard();
      noSidecars(journal.#path);
      const present = existsSync(journal.#path), create = mode === 'create' || (mode === 'auto' && !present);
      if (mode === 'create' && present) deny('ALREADY_EXISTS');
      if (mode === 'open' && !present) deny('MISSING');
      if (create && journal.#anchor && existsSync(journal.#anchor.path)) deny('ANCHOR_ALREADY_BOUND');
      if (create) {
        const fd = openSync(journal.#path, 'wx', 0o600);
        writing = true;
        try { fsyncSync(fd); } finally { closeSync(fd); }
      }
      journal.#fileStamp = fileStamp(journal.#path);
      const db = journal.#db = new DatabaseSync(journal.#path,
        { timeout: 0, allowExtension: false, enableDoubleQuotedStringLiterals: false });
      db.exec('PRAGMA trusted_schema=OFF;');
      if (db.prepare('PRAGMA journal_mode').get()!.journal_mode !== 'delete') deny('CORRUPT');
      db.exec('PRAGMA synchronous=EXTRA; PRAGMA temp_store=MEMORY; PRAGMA cache_spill=OFF; PRAGMA locking_mode=EXCLUSIVE; PRAGMA journal_size_limit=0;');
      if (create) db.exec('PRAGMA page_size=' + LIMITS.pageBytes);
      db.exec('PRAGMA cache_size=-' + LIMITS.cacheKiB + '; PRAGMA mmap_size=0;');
      db.exec('PRAGMA max_page_count=' + LIMITS.databaseBytes / LIMITS.pageBytes);
      const format = db.prepare('PRAGMA main.user_version').get()!.user_version;
      if (!create && format !== 1 && format !== 2) deny('UNSUPPORTED_VERSION');
      if (format === 2 && !journal.#anchor) deny('ANCHOR_REQUIRED');
      const enroll = Boolean(journal.#anchor && (create || format === 1));
      // Validate the entire V1 journal before creating a first external head. The
      // exclusive SQLite connection retains its lock across this transaction.
      const scannedLegacy = enroll && !create;
      if (scannedLegacy) {
        if (existsSync(journal.#anchor!.path)) deny('ANCHOR_ALREADY_BOUND');
        db.exec('BEGIN EXCLUSIVE');
        journal.#scan();
        db.exec('COMMIT');
      }
      if (journal.#anchor) journal.#attachHead(enroll);
      db.exec('BEGIN EXCLUSIVE');
      if (create) {
        db.exec(META_SQL + ';' + EVENTS_SQL + '; PRAGMA user_version=1;');
        db.prepare('INSERT INTO perceptual_metadata VALUES (1,1,?,?,0,0,?)').run(journal.#journalId, journal.#bodyId, journal.#head);
      }
      if (!scannedLegacy) journal.#scan();
      if (journal.#anchor) {
        if (enroll) {
          writing = true;
          db.exec(HEAD_SQL.replace('TABLE journal_head', 'TABLE witness.journal_head'));
          db.prepare('INSERT INTO witness.journal_head VALUES (1,?,?,?)')
            .run(journal.#rootDigest(), journal.#count, journal.#head);
          db.exec('PRAGMA witness.user_version=1; PRAGMA main.user_version=2');
        } else {
          journal.#verifyHead();
        }
      }
      db.exec('COMMIT');
      journal.#checkFiles(true);
      return journal;
    } catch (error) {
      if (journal) { journal.#fenced = true; try { journal.#release(); } catch {} }
      if (writing) deny('COMMIT_UNKNOWN');
      if (error instanceof PerceptualJournalError) throw error;
      return deny(busy(error) ? 'BUSY' : 'IO_FAILED');
    }
  }
  #rootDigest(): string { return hash(JSON.stringify(['PERCEPTUAL_JOURNAL_V1', this.#journalId, this.#bodyId])); }
  #attachHead(enroll: boolean): void {
    const anchor = this.#anchor!, db = this.#db!;
    noSidecars(anchor.path);
    if (enroll) {
      const fd = openSync(anchor.path, 'wx', 0o600);
      try { fsyncSync(fd); } finally { closeSync(fd); }
    } else if (!existsSync(anchor.path)) deny('ANCHOR_MISSING');
    anchor.stamp = fileStamp(anchor.path, HEAD_BYTES);
    db.prepare('ATTACH DATABASE ? AS witness').run(anchor.path);
    if (db.prepare('PRAGMA witness.journal_mode').get()!.journal_mode !== 'delete') deny('ANCHOR_FORMAT');
    db.exec('PRAGMA witness.synchronous=EXTRA; PRAGMA witness.journal_size_limit=0; PRAGMA witness.mmap_size=0');
    if (db.prepare('PRAGMA witness.synchronous').get()!.synchronous !== 3) deny('ANCHOR_FORMAT');
    if (fileStamp(anchor.path, HEAD_BYTES) !== anchor.stamp) deny('PATH_DENIED');
  }
  #verifyHead(): void {
    const db = this.#db!;
    const layout = db.prepare('SELECT sql FROM witness.sqlite_schema WHERE sql IS NOT NULL').all();
    if (db.prepare('PRAGMA witness.user_version').get()!.user_version !== 1
      || layout.length !== 1 || layout[0]!.sql !== HEAD_SQL) deny('ANCHOR_FORMAT');
    if (db.prepare('PRAGMA witness.integrity_check(1)').get()!.integrity_check !== 'ok') deny('ANCHOR_FORMAT');
    const heads = db.prepare('SELECT id, root, sequence, digest FROM witness.journal_head LIMIT 2').all();
    const head = heads[0];
    if (heads.length !== 1 || !head || head.id !== 1 || head.root !== this.#rootDigest()
      || head.sequence !== this.#count || head.digest !== this.#head) deny('ANCHOR_HEAD_MISMATCH');
  }
  #acquireGuard(): void {
    try { const fd = openSync(this.#guardPath, 'wx', 0o600); closeSync(fd); } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
    }
    checkGuard(this.#guardPath);
    this.#guardStamp = fileStamp(this.#guardPath, 0);
    this.#guard = new DatabaseSync(this.#guardPath, { timeout: 0, allowExtension: false, enableDoubleQuotedStringLiterals: false });
    this.#guard.exec('PRAGMA trusted_schema=OFF; BEGIN IMMEDIATE;');
    checkGuard(this.#guardPath);
    if (fileStamp(this.#guardPath, 0) !== this.#guardStamp) deny('PATH_DENIED');
  }
  #release(): void {
    try { this.#db?.close(); } finally { this.#db = null; this.#guard?.close(); this.#guard = null; }
  }
  #live(): void { if (this.#closed) deny('CLOSED'); if (this.#fenced) deny('FENCED'); }
  #checkFiles(afterCommit = false): void {
    if (!samePath(checkedDirectory(this.#directory), this.#directory) || directoryStamp(this.#directory) !== this.#directoryStamp
      || fileStamp(this.#path) !== this.#fileStamp) deny('PATH_DENIED');
    checkGuard(this.#guardPath);
    if (fileStamp(this.#guardPath, 0) !== this.#guardStamp) deny('PATH_DENIED');
    noSidecars(this.#path);
    const version = fileVersion(this.#path);
    if (!afterCommit && version !== this.#fileVersion) deny('CORRUPT');
    const pages = this.#db!.prepare('PRAGMA page_count').get()!.page_count;
    if (typeof pages !== 'number' || lstatSync(this.#path).size !== pages * LIMITS.pageBytes) deny('CORRUPT');
    this.#fileVersion = version;
    const anchor = this.#anchor;
    if (anchor) {
      if (!samePath(checkedDirectory(anchor.directory), anchor.directory)
        || directoryStamp(anchor.directory) !== anchor.directoryStamp
        || fileStamp(anchor.path, HEAD_BYTES) !== anchor.stamp) deny('PATH_DENIED');
      noSidecars(anchor.path);
      const current = fileVersion(anchor.path);
      if (!afterCommit && anchor.version !== current) deny('ANCHOR_CHANGED');
      anchor.version = current;
    }
  }
  #scan(): void {
    const db = this.#db!;
    const version = db.prepare('PRAGMA main.user_version').get()!.user_version;
    if (version !== 1 && version !== 2) deny('UNSUPPORTED_VERSION');
    for (const [name, expected] of [['journal_mode', 'delete'], ['synchronous', 3], ['page_size', LIMITS.pageBytes],
      ['trusted_schema', 0], ['temp_store', 2], ['cache_spill', 0], ['cache_size', -LIMITS.cacheKiB],
      ['locking_mode', 'exclusive'], ['journal_size_limit', 0]] as const) {
      if (db.prepare('PRAGMA ' + name).get()![name] !== expected) deny('CORRUPT');
    }
    if (db.prepare('PRAGMA integrity_check(1)').get()?.integrity_check !== 'ok') deny('CORRUPT');
    const schema = db.prepare('SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL ORDER BY name').all().map(row => row.sql);
    if (JSON.stringify(schema) !== JSON.stringify([EVENTS_SQL, META_SQL])) deny('CORRUPT');
    const metadata = db.prepare('SELECT * FROM perceptual_metadata LIMIT 2').all(), meta = metadata[0];
    if (metadata.length !== 1 || !meta || meta.id !== 1 || meta.version !== 1) deny('CORRUPT');
    if (meta.journal_id !== this.#journalId || meta.body_id !== this.#bodyId) deny('BINDING_MISMATCH');
    if (typeof meta.event_count !== 'number' || !Number.isSafeInteger(meta.event_count) || meta.event_count < 0
      || typeof meta.payload_bytes !== 'number' || !Number.isSafeInteger(meta.payload_bytes) || meta.payload_bytes < 0) deny('CORRUPT');
    // Detect hidden negative/out-of-range rows as well as a missing suffix before paging.
    const bounds = db.prepare('SELECT count(*) AS count, min(sequence) AS first,'
      + ' CASE WHEN max(sequence)<=9007199254740991 THEN max(sequence) ELSE -1 END AS last FROM perceptual_events').get()!;
    if (bounds.count !== meta.event_count || (meta.event_count === 0 ? bounds.first !== null || bounds.last !== -1
      : bounds.first !== 1 || bounds.last !== meta.event_count)) deny('CORRUPT');
    let head = this.#rootDigest(), bytes = 0, count = 0;
    for (const row of this.#rows(null, meta.event_count)) {
      const record = this.#decode(row);
      if (record.sequence !== count + 1 || row.previous_digest !== head) deny('CORRUPT');
      const payload = row.payload as string, next = hash(JSON.stringify([record.sequence, head, record.stream, payload]));
      if (next !== row.digest) deny('CORRUPT');
      head = next; bytes += Buffer.byteLength(payload); count++;
      if (!Number.isSafeInteger(bytes)) deny('CORRUPT');
      this.#looks?.observe(record.stream, record.sequence, record.value);
      this.#streamCounts.set(record.stream, this.#streamCounts.get(record.stream)! + 1);
    }
    if (count !== meta.event_count || head !== meta.head || bytes !== meta.payload_bytes) deny('CORRUPT');
    this.#head = head; this.#bytes = bytes; this.#count = count;
  }
  /** Keyset pagination keeps each SQLite result bounded and preserves absolute V1 sequences.
   * No record cache survives a read; all()/recover() explicitly allocate caller-owned full snapshots. */
  *#rows(stream: PerceptualStream | null, through: number): Generator<Record<string, unknown>> {
    const query = this.#db!.prepare('SELECT ' + READ_COLUMNS + ' FROM perceptual_events WHERE sequence>? AND sequence<=?'
      + (stream === null ? '' : ' AND stream=?') + ' ORDER BY sequence LIMIT ?');
    let cursor = 0;
    for (;;) {
      const page = stream === null ? query.all(cursor, through, LIMITS.readPageRecords)
        : query.all(cursor, through, stream, LIMITS.readPageRecords);
      if (!page.length) return;
      for (const row of page) {
        if (typeof row.sequence !== 'number' || !Number.isSafeInteger(row.sequence)
          || row.sequence <= cursor || row.sequence > through) deny('CORRUPT');
        cursor = row.sequence;
        yield row;
      }
    }
  }
  #decode(row: Record<string, unknown>): JournalRecord {
    if (typeof row.sequence !== 'number' || !Number.isSafeInteger(row.sequence) || row.sequence < 1
      || typeof row.payload !== 'string' || typeof row.stream !== 'string'
      || !PERCEPTUAL_STREAMS.includes(row.stream as PerceptualStream)) deny('CORRUPT');
    let value: unknown;
    try { value = JSON.parse(row.payload); if (encoded(value) !== row.payload) deny('CORRUPT'); }
    catch { return deny('CORRUPT'); }
    return deepFreeze({ sequence: row.sequence, stream: row.stream as PerceptualStream, value });
  }
  #read(stream: PerceptualStream | null): readonly JournalRecord[] {
    this.#live();
    try {
      // A transaction has already checked the file and owns its original committed prefix.
      if (this.#pending === null) this.#checkFiles();
      const records: JournalRecord[] = [];
      for (const row of this.#rows(stream, this.#count)) records.push(this.#decode(row));
      const expected = stream === null ? this.#count : this.#streamCounts.get(stream)!;
      if (records.length !== expected) deny('CORRUPT');
      return Object.freeze(records);
    } catch (error) { this.#fenced = true; throw error; }
  }
  #historyEntry(row: Record<string, unknown>, historyIndex: number): CommittedHistoryEntry {
    const record = this.#decode(row), entry = record.value as HistoryEntry;
    let priorWriting: WroteEntry | null = null;
    if (entry.entry === 'delivery' && entry.state === 'sent') {
      const prior = this.#db!.prepare('SELECT ' + READ_COLUMNS + " FROM perceptual_events WHERE stream='history'"
        + " AND sequence<? AND json_extract(payload,'$.entry')='wrote' AND json_extract(payload,'$.action')=?"
        + ' ORDER BY sequence DESC LIMIT 1').get(record.sequence, entry.action);
      if (prior !== undefined) priorWriting = this.#decode(prior).value as WroteEntry;
    }
    return Object.freeze({ sequence: record.sequence, historyIndex, entry, priorWriting });
  }
  /** Locate by the edge receipt; return its original cross-stream append position. */
  committedLookAt(locator: Readonly<{ body_id: string; session: string; seq: number }>) {
    if (!this.#looks || this.#closed || this.#fenced || this.#pending !== null || locator.body_id !== this.#bodyId) return null;
    const sequence = this.#looks.sequence(locator);
    if (!sequence) return null;
    try {
      this.#checkFiles();
      const raw = this.#db!.prepare('SELECT ' + READ_COLUMNS
        + " FROM perceptual_events WHERE sequence=? AND stream='events'").get(sequence);
      if (!raw) deny('CORRUPT');
      const result = originalLook(this.#decode(raw).value, locator, this.#rootDigest(), sequence);
      return result && this.#looks.available(result.record_sha256) ? result : null;
    } catch (error) { this.#fenced = true; throw error; }
  }
  /** Original history ordinals are stable through reopen. No staged row or whole-history array is exposed. */
  committedHistoryAt(historyIndex: number): CommittedHistoryEntry | null {
    this.#live();
    if (this.#pending !== null || !Number.isSafeInteger(historyIndex) || historyIndex < 0) deny('HISTORY_SELECTION');
    try {
      this.#checkFiles();
      const row = this.#db!.prepare('SELECT ' + READ_COLUMNS
        + " FROM perceptual_events WHERE stream='history' ORDER BY sequence LIMIT 1 OFFSET ?").get(historyIndex);
      return row === undefined ? null : this.#historyEntry(row, historyIndex);
    } catch (error) { this.#fenced = true; throw error; }
  }
  /** Page by immutable global append sequence. The UTC cut uses the same integer milliseconds as native traces.
   * Counting the original history ordinal for the bounded result preserves old locators without a second index. */
  committedDayHistory(fromMs: number, untilMs: number, afterSequence: number, throughSequence: number | null, limit: number):
    Readonly<{ throughSequence: number; rows: readonly CommittedHistoryEntry[] }> {
    this.#live();
    const through = throughSequence ?? this.#count;
    if (this.#pending !== null || ![fromMs, untilMs, afterSequence, through, limit].every(Number.isSafeInteger)
      || fromMs < 0 || untilMs < fromMs || afterSequence < 0 || through < afterSequence || through > this.#count
      || limit < 1 || limit > 9) deny('HISTORY_SELECTION');
    try {
      this.#checkFiles();
      const received = "CAST(json_extract(payload,'$.received') * 1000 AS INTEGER)";
      const rows = this.#db!.prepare('SELECT ' + READ_COLUMNS
        + ", (SELECT count(*) FROM perceptual_events p WHERE p.stream='history' AND p.sequence<h.sequence) AS history_index"
        + " FROM perceptual_events h WHERE stream='history' AND sequence>? AND sequence<=? AND " + received + '>=? AND ' + received + '<?'
        + ' ORDER BY sequence LIMIT ?').all(afterSequence, through, fromMs, untilMs, limit);
      return Object.freeze({ throughSequence: through, rows: Object.freeze(rows.map(row => this.#historyEntry(row, row.history_index as number))) });
    } catch (error) { this.#fenced = true; throw error; }
  }
  /** Read only derived locators in the requested scope/day. The original history remains authoritative.
   * Withdrawal is checked at the current cut even when the caller asks about an earlier time. */
  intradayPercepts(scope: string, start: number, through: number, id?: string): readonly import('./intraday-percepts.ts').IntradayPercept[] {
    this.#live(); this.#checkFiles();
    const member = id === undefined ? '' : " AND json_extract(payload,'$.event.id')=?";
    const rows = this.#db!.prepare('SELECT ' + READ_COLUMNS + " FROM perceptual_events WHERE stream='intraday_percept'"
      + " AND json_extract(payload,'$.scope')=? AND json_extract(payload,'$.event.receivedAtMs') BETWEEN ? AND ?"
      + " AND coalesce(json_extract(payload,'$.event.observedAtMs'),0)<=?" + member
      + " AND json_extract(payload,'$.event.id') NOT IN (SELECT json_extract(payload,'$.withdrawn') FROM perceptual_events"
      + " WHERE stream='intraday_percept' AND json_type(payload,'$.withdrawn')='text') ORDER BY sequence").all(
        scope,start,through,through,...(id === undefined ? [] : [id]));
    return rows.map(row => (this.#decode(row).value as {event: import('./intraday-percepts.ts').IntradayPercept}).event);
  }
  intradayWithheld(index?: number): number[] {
    this.#live(); this.#checkFiles();
    const rows = this.#db!.prepare("SELECT json_extract(payload,'$.historyIndex') AS history_index FROM perceptual_events"
      + " WHERE stream='intraday_percept' AND json_type(payload,'$.withdrawn')='text' AND json_type(payload,'$.historyIndex')='integer'"
      + (index === undefined ? '' : " AND json_extract(payload,'$.historyIndex')=?")).all(...(index === undefined ? [] : [index]));
    return rows.map(r => r.history_index as number);
  }
  stream<T>(name: PerceptualStream): RecordStore<T> {
    this.#live();
    if (!PERCEPTUAL_STREAMS.includes(name)) deny('STREAM');
    const all = (): readonly T[] => {
      this.#live();
      return Object.freeze([...this.#read(name), ...(this.#pending ?? []).filter(row => row.stream === name)].map(row => row.value as T));
    };
    return Object.freeze({
      all, size: () => {
        this.#live();
        return this.#streamCounts.get(name)! + (this.#pending ?? []).filter(row => row.stream === name).length;
      },
      append: (value: T): void => {
        this.#live();
        if (this.#pending === null) deny('TRANSACTION_REQUIRED');
        try {
          const payload = encoded(value), bytes = Buffer.byteLength(payload);
          if (this.#pending.length >= LIMITS.records || this.#pendingBytes + bytes > LIMITS.payloadBytes
            || !Number.isSafeInteger(this.#count + this.#pending.length + 1)
            || !Number.isSafeInteger(this.#bytes + this.#pendingBytes + bytes)) deny('CAPACITY');
          this.#pending.push(deepFreeze({ sequence: this.#count + this.#pending.length + 1, stream: name,
            value: JSON.parse(payload) as unknown }));
          this.#pendingBytes += bytes;
        } catch (error) { this.#fenced = true; throw error; }
      },
    });
  }
  transaction<T>(apply: () => T): T {
    this.#live();
    if (this.#pending !== null) deny('REENTRANT');
    let transaction = false, writing = false;
    try {
      this.#checkFiles();
      this.#db!.exec('BEGIN EXCLUSIVE'); transaction = true;
      this.#pending = []; this.#pendingBytes = 0;
      const result = apply();
      this.#live(); // a caught append error still makes the whole transaction fail
      if (result instanceof Promise) deny('ASYNC_TRANSACTION');
      let head = this.#head;
      for (const row of this.#pending) {
        const payload = encoded(row.value), next = hash(JSON.stringify([row.sequence, head, row.stream, payload]));
        writing = true;
        this.#db!.prepare('INSERT INTO perceptual_events VALUES (?,?,?,?,?)').run(row.sequence, row.stream, payload, head, next);
        head = next;
      }
      if (this.#pending.length !== 0) {
        this.#db!.prepare('UPDATE perceptual_metadata SET event_count=?,payload_bytes=?,head=? WHERE id=1')
          .run(this.#count + this.#pending.length, this.#bytes + this.#pendingBytes, head);
        if (this.#anchor) {
          const changed = this.#db!.prepare('UPDATE witness.journal_head SET sequence=?,digest=?'
            + ' WHERE id=1 AND root=? AND sequence=? AND digest=?')
            .run(this.#count + this.#pending.length, head, this.#rootDigest(), this.#count, this.#head);
          if (changed.changes !== 1) deny('ANCHOR_HEAD_MISMATCH');
        }
      }
      this.#db!.exec('COMMIT'); transaction = false;
      this.#checkFiles(writing);
      this.#count += this.#pending.length;
      for (const row of this.#pending) {
        this.#streamCounts.set(row.stream, this.#streamCounts.get(row.stream)! + 1);
        this.#looks?.observe(row.stream, row.sequence, row.value);
      }
      this.#head = head; this.#bytes += this.#pendingBytes;
      return result;
    } catch (error) {
      this.#fenced = true;
      if (transaction) { try { this.#db!.exec('ROLLBACK'); } catch {} }
      if (writing) deny('COMMIT_UNKNOWN');
      if (error instanceof PerceptualJournalError) throw error;
      throw error;
    } finally { this.#pending = null; this.#pendingBytes = 0; }
  }
  recover(): PerceptualRecovery {
    this.#live();
    try { this.#checkFiles(); } catch (error) { this.#fenced = true; throw error; }
    return Object.freeze({ kind: 'INSPECTION_ONLY', records: this.#read(null) });
  }
  close(): void {
    if (this.#closed) return;
    if (this.#pending !== null) { this.#fenced = true; deny('REENTRANT'); }
    this.#closed = true;
    try { this.#release(); } catch { this.#fenced = true; deny('IO_FAILED'); }
  }
}
