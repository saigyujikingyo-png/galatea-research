import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { closeSync, mkdtempSync, openSync, readFileSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { PERCEPTUAL_JOURNAL_FILE, PERCEPTUAL_JOURNAL_LIMITS, PerceptualJournal } from '../src/perceptual-journal.ts';
import type { JournalRecord, PerceptualJournalOptions, PerceptualStream } from '../src/perceptual-journal.ts';

const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
const oldRecordCeiling = 8192, oldPayloadCeiling = 8 * 1024 * 1024, oldFileCeiling = 16 * 1024 * 1024;
function options(): PerceptualJournalOptions {
  return { instanceDirectory: mkdtempSync(join(tmpdir(), 'perceptual-capacity-')),
    journalId: 'synthetic-capacity', bodyId: 'synthetic-body' };
}
function fixture(t: TestContext) {
  const config = options(), journal = PerceptualJournal.create(config);
  t.after(() => journal.close()); // retain every synthetic database, including failures
  return { config, journal };
}

/** Independent frozen V1 writer: reopening must preserve the old schema, sequence and hash domains. */
function legacyV1(config: PerceptualJournalOptions): JournalRecord[] {
  const path = join(config.instanceDirectory, PERCEPTUAL_JOURNAL_FILE), fd = openSync(path, 'wx', 0o600);
  closeSync(fd);
  const records: JournalRecord[] = [
    { sequence: 1, stream: 'history', value: { text: 'old processed observation', trace: { historyIndex: 0 } } },
    { sequence: 2, stream: 'said', value: { action: 'old-action', nonce: 'old-nonce', state: 'UNKNOWN' } },
    { sequence: 3, stream: 'cycles', value: { requestId: 'old-consumed-cycle', cuts: { history: 1 }, state: 'UNKNOWN' } },
  ];
  const db = new DatabaseSync(path);
  try {
    db.exec('PRAGMA page_size=4096; PRAGMA user_version=1; BEGIN EXCLUSIVE;');
    db.exec('CREATE TABLE perceptual_metadata (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, journal_id TEXT NOT NULL, body_id TEXT NOT NULL, event_count INTEGER NOT NULL, payload_bytes INTEGER NOT NULL, head TEXT NOT NULL) STRICT');
    db.exec('CREATE TABLE perceptual_events (sequence INTEGER PRIMARY KEY, stream TEXT NOT NULL, payload TEXT NOT NULL, previous_digest TEXT NOT NULL, digest TEXT NOT NULL) STRICT');
    let head = hash(JSON.stringify(['PERCEPTUAL_JOURNAL_V1', config.journalId, config.bodyId])), bytes = 0;
    for (const record of records) {
      const payload = JSON.stringify(record.value), digest = hash(JSON.stringify([record.sequence, head, record.stream, payload]));
      db.prepare('INSERT INTO perceptual_events VALUES (?,?,?,?,?)').run(record.sequence, record.stream, payload, head, digest);
      head = digest; bytes += Buffer.byteLength(payload);
    }
    db.prepare('INSERT INTO perceptual_metadata VALUES (1,1,?,?,?,?,?)').run(config.journalId, config.bodyId, records.length, bytes, head);
    db.exec('COMMIT');
  } finally { db.close(); }
  return records;
}

function appendRows(journal: PerceptualJournal, stream: PerceptualStream, count: number, value: (index: number) => unknown) {
  const store = journal.stream(stream);
  for (let start = 0; start < count; start += 32) journal.transaction(() => {
    for (let index = start; index < Math.min(count, start + 32); index++) store.append(value(index));
  });
}

test('one V1 journal grows beyond all old lifetime ceilings, preserves its prefix and appends after reopening', { timeout: 120000 }, t => {
  const config = options(), original = legacyV1(config), journal = PerceptualJournal.open(config);
  t.after(() => journal.close());
  assert.deepEqual(journal.recover().records, original);
  const ingress = journal.stream<{ seq: number; nonce: string }>('ingress');
  appendRows(journal, 'ingress', oldRecordCeiling + 8, seq => ({ seq, nonce: 'original-nonce-' + seq }));
  assert.equal(ingress.size(), 8200);
  assert.equal(ingress.all()[0]!.nonce, 'original-nonce-0');
  assert.equal(ingress.all().at(-1)!.nonce, 'original-nonce-8199');

  // Each transaction remains small; aggregate payload and the SAME database exceed 8 and 16 MiB.
  const body = 'x'.repeat(64 * 1024), largeRows = 300;
  assert(largeRows * Buffer.byteLength(body) > oldPayloadCeiling);
  appendRows(journal, 'faults', largeRows, index => ({ index, body }));
  const path = join(config.instanceDirectory, PERCEPTUAL_JOURNAL_FILE);
  assert(statSync(path).size > oldFileCeiling);
  const before = journal.recover();
  assert.equal(before.records.length, original.length + 8200 + largeRows);
  assert.deepEqual(before.records.slice(0, original.length), original);
  assert.equal(before.records.at(-1)!.sequence, before.records.length);
  assert(Object.isFrozen(before.records));
  journal.close();

  const reopened = PerceptualJournal.open(config); t.after(() => reopened.close());
  assert.equal(reopened.stream('ingress').size(), 8200);
  assert.equal(reopened.stream('faults').size(), largeRows);
  assert.deepEqual(reopened.stream('said').all(), [original[1]!.value]);
  assert.deepEqual(reopened.stream('cycles').all(), [original[2]!.value]);
  const history = reopened.stream<{ text: string; trace: { historyIndex: number } }>('history');
  const oldHistory = history.all();
  reopened.transaction(() => {
    history.append({ text: 'new processed observation', trace: { historyIndex: 1 } });
    assert.equal(history.size(), 2);
    assert.deepEqual(history.all().map(row => row.trace.historyIndex), [0, 1]);
  });
  const after = reopened.recover();
  assert.equal(after.records.length, before.records.length + 1);
  assert.equal(after.records.at(-1)!.sequence, before.records.length + 1);
  assert.deepEqual(after.records.slice(0, original.length), original);
  assert.deepEqual(oldHistory, [original[0]!.value]); // returned snapshots never grow or change
  assert.equal(before.records.length, original.length + 8200 + largeRows);
});

for (const boundary of ['records', 'payload'] as const) {
  test('the ' + boundary + ' limit still rejects one oversized transaction without changing its committed prefix', t => {
    const { config, journal } = fixture(t), history = journal.stream<{ text: string }>('history');
    journal.transaction(() => history.append({ text: 'preserved original history index zero' }));
    const before = journal.recover();
    assert.throws(() => journal.transaction(() => {
      if (boundary === 'records') {
        for (let i = 0; i <= PERCEPTUAL_JOURNAL_LIMITS.records; i++) history.append({ text: '' });
      } else {
        const text = 'x'.repeat(64 * 1024);
        for (let i = 0; i <= PERCEPTUAL_JOURNAL_LIMITS.payloadBytes / (64 * 1024); i++) history.append({ text });
      }
    }), /CAPACITY/);
    assert.throws(() => history.size(), /FENCED/);
    journal.close();
    const reopened = PerceptualJournal.open(config); t.after(() => reopened.close());
    assert.deepEqual(reopened.recover(), before);
    reopened.transaction(() => reopened.stream('history').append({ text: 'history index one after refused transaction' }));
    assert.deepEqual(reopened.recover().records.map(row => row.sequence), [1, 2]);
  });
}

test('paged recovery rejects corruption beyond the first read page and retains the damaged evidence', t => {
  const { config, journal } = fixture(t);
  appendRows(journal, 'ingress', PERCEPTUAL_JOURNAL_LIMITS.readPageRecords * 2 + 3, seq => ({ seq, nonce: 'nonce-' + seq }));
  journal.close();
  const path = join(config.instanceDirectory, PERCEPTUAL_JOURNAL_FILE), db = new DatabaseSync(path);
  try {
    db.prepare('UPDATE perceptual_events SET payload=? WHERE sequence=?').run('{"seq":999,"nonce":"changed"}', PERCEPTUAL_JOURNAL_LIMITS.readPageRecords + 1);
  } finally { db.close(); }
  const damaged = hash(readFileSync(path));
  assert.throws(() => PerceptualJournal.open(config), /CORRUPT/);
  assert.equal(hash(readFileSync(path)), damaged);
});
