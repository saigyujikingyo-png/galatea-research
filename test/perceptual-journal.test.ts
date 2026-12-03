import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readPerceptualDaySources } from '../src/perceptual-cycle.ts';
import type { ReadEntry } from '../src/percept-history.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { PERCEPTUAL_JOURNAL_FILE, PERCEPTUAL_JOURNAL_LIMITS, PerceptualJournal } from '../src/perceptual-journal.ts';
import type { PerceptualJournalOptions } from '../src/perceptual-journal.ts';

function options(): PerceptualJournalOptions {
  return { instanceDirectory: mkdtempSync(join(tmpdir(), 'perceptual-journal-')), journalId: 'synthetic-journal', bodyId: 'synthetic-body' };
}
function fixture(t: TestContext) {
  const config = options(), journal = PerceptualJournal.create(config);
  t.after(() => journal.close()); // keep each synthetic directory, including failed evidence
  return { config, journal };
}
const sha = (path: string) => createHash('sha256').update(readFileSync(path)).digest('hex');

/** Only a database that really inserts perceptual_events is targeted. No other Core/guard COMMIT is intercepted. */
function failCommit(t: TestContext, afterCommit: boolean) {
  const realPrepare = DatabaseSync.prototype.prepare, realExec = DatabaseSync.prototype.exec;
  const targets = new WeakSet<DatabaseSync>();
  let hits = 0, armed = true;
  DatabaseSync.prototype.prepare = function (this: DatabaseSync, sql: string) {
    if (sql.startsWith('INSERT INTO perceptual_events ')) targets.add(this);
    return realPrepare.call(this, sql);
  };
  DatabaseSync.prototype.exec = function (this: DatabaseSync, sql: string) {
    if (armed && targets.has(this) && sql === 'COMMIT') {
      armed = false; hits++;
      if (afterCommit) realExec.call(this, sql);
      throw new Error(afterCommit ? 'lost commit acknowledgement' : 'commit refused before execution');
    }
    return realExec.call(this, sql);
  };
  const restore = () => { DatabaseSync.prototype.prepare = realPrepare; DatabaseSync.prototype.exec = realExec; };
  t.after(restore);
  return { hits: () => hits, restore };
}

test('streams cannot commit alone; one transaction publishes history, intent and cuts together', t => {
  const { config, journal } = fixture(t);
  const history = journal.stream<{ content: string }>('history'), intents = journal.stream<{ action: string }>('said');
  const cycles = journal.stream<{ requestId: string }>('cycles');
  assert.throws(() => history.append({ content: 'outside transaction' }), /TRANSACTION_REQUIRED/);
  assert.equal(journal.recover().records.length, 0);
  journal.transaction(() => {
    history.append({ content: 'perceived' });
    intents.append({ action: 'synthetic-command' });
    cycles.append({ requestId: 'synthetic-cycle' });
    assert.equal(history.size(), 1);
  });
  const first = journal.recover(); assert.equal(first.kind, 'INSPECTION_ONLY');
  assert.deepEqual(first.records.map(record => record.stream), ['history', 'said', 'cycles']);
  journal.close();
  const reopened = PerceptualJournal.open(config); t.after(() => reopened.close());
  assert.deepEqual(reopened.recover(), first);
});

test('the day projection preserves a long recorded read and returns availability for each original journal row', t => {
  const { config, journal } = fixture(t), history = journal.stream<ReadEntry>('history');
  const read: ReadEntry = { entry: 'read', ref: { body_id: config.bodyId, session: 'read-session', seq: 1 }, action: 'read-action',
    at: { t: 1, clock: 'synthetic-edge' }, received: 1, observed: null, modality: 'text', device: 'chat', sender_label: null,
    text: 'x'.repeat(4097), from: 0, upto: 4097, total: 4097, complete: true, read_s: 100, interrupted_by: null };
  journal.transaction(() => {
    history.append(read);
    history.append({ ...read, ref: { ...read.ref!, seq: 2 }, action: 'second-read', text: '短句', upto: 2, total: 4,
      received: 2, complete: false, interrupted_by: 'speech_to_her' });
  });
  assert.equal((journal.committedHistoryAt(0)!.entry as ReadEntry).text?.length, 4097);
  journal.close();
  const cycle = createPerceptualCycle({ instanceDirectory: config.instanceDirectory, journalId: config.journalId,
    body: { body_id: config.bodyId, label: 'Synthetic' }, send: () => 'not_sent' });
  t.after(() => cycle.close());
  const page = readPerceptualDaySources(cycle, { fromMs: 0, untilMs: 2001, throughSequence: null, afterSequence: 0, limit: 8 });
  assert.deepEqual(page.rows.map(row => [row.basis, row.outcome]), [['OUTSIDE_TRACE_LIMIT', null], ['READ_TEXT', 'read_partly']]);
  assert.equal(page.rows[0]!.record, null); assert.equal(page.rows[1]!.record!.observedAtMs, null);
  assert.deepEqual(page.rows[1]!.readRange, { from: 0, upto: 2, total: 4, complete: false });
  assert.equal(page.rows[1]!.record!.historyIndex, 1); assert.equal(page.rows[1]!.record!.contentUnits, 2);
});

test('an exception after staging history and intent rolls back the batch and fences all RAM readers', t => {
  const { config, journal } = fixture(t);
  const history = journal.stream<{ content: string }>('history'), intents = journal.stream<{ action: string }>('said');
  assert.throws(() => journal.transaction(() => {
    history.append({ content: 'must-not-partially-persist' });
    intents.append({ action: 'must-not-dispatch' });
    throw new Error('synthetic transaction failure');
  }), /synthetic transaction failure/);
  assert.throws(() => history.all(), /FENCED/);
  assert.throws(() => journal.transaction(() => {}), /FENCED/);
  journal.close();
  const reopened = PerceptualJournal.open(config); t.after(() => reopened.close());
  assert.deepEqual(reopened.recover().records, []);
});

test('only one journal writer owns the directory; a second cannot inspect/open until the guard is released', t => {
  const { config, journal } = fixture(t);
  assert.throws(() => PerceptualJournal.open(config), /BUSY/);
  journal.close();
  const second = PerceptualJournal.open(config); t.after(() => second.close());
  assert.deepEqual(second.recover().records, []);
});

test('a nonempty rollback sidecar is retained and rejected before SQLite can recover it', t => {
  const { config, journal } = fixture(t);
  journal.transaction(() => journal.stream<{ note: string }>('faults').append({ note: 'synthetic fault' }));
  journal.close();
  const path = join(config.instanceDirectory, PERCEPTUAL_JOURNAL_FILE), before = sha(path);
  const residue = Buffer.from('synthetic nonempty recovery residue');
  writeFileSync(path + '-journal', residue, { mode: 0o600 });
  assert.throws(() => PerceptualJournal.open(config), /RECOVERY_REQUIRED/);
  assert.equal(sha(path), before);
  assert.deepEqual(readFileSync(path + '-journal'), residue);
});

test('changed persisted payload cannot pass its hash chain on reopen', t => {
  const { config, journal } = fixture(t);
  journal.transaction(() => journal.stream<{ content: string }>('history').append({ content: 'original synthetic text' }));
  journal.close();
  const db = new DatabaseSync(join(config.instanceDirectory, PERCEPTUAL_JOURNAL_FILE));
  try { db.prepare('UPDATE perceptual_events SET payload=? WHERE sequence=1').run('{"content":"changed synthetic text"}'); }
  finally { db.close(); }
  assert.throws(() => PerceptualJournal.open(config), /CORRUPT/);
});

for (const afterCommit of [false, true]) {
  test('transaction commit uncertainty fences the instance (' + (afterCommit ? 'after' : 'before') + ' actual COMMIT)', t => {
    const { config, journal } = fixture(t), fault = failCommit(t, afterCommit);
    assert.throws(() => journal.transaction(() => {
      journal.stream<{ action: string }>('said').append({ action: 'intent-with-original-nonce' });
      journal.stream<{ requestId: string }>('cycles').append({ requestId: 'one-consumed-request' });
    }), /COMMIT_UNKNOWN/);
    assert.equal(fault.hits(), 1);
    assert.throws(() => journal.recover(), /FENCED/);
    fault.restore(); journal.close();
    const reopened = PerceptualJournal.open(config); t.after(() => reopened.close());
    assert.equal(reopened.recover().records.length, afterCommit ? 2 : 0);
  });
}

test('cycle commit failure cannot dispatch or continue with advanced helper RAM; restart never replays a committed intent', t => {
  const config = options(), time = createManualLiveChoiceClock(1000), sent: EffectorCommand[] = [];
  const create = () => createPerceptualCycle({ instanceDirectory: config.instanceDirectory, journalId: config.journalId,
    body: { body_id: config.bodyId, label: 'synthetic body' }, clock: time.read, monotonic: time.read,
    send: command => { sent.push(command); return 'handed_over'; } });
  const owner = create(); t.after(() => owner.close());
  const probe = owner.probe();
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: config.bodyId, session: 'synthetic-session',
    seq: 1, nonce: probe.nonce, clocks: { synthetic: 100 } }).outcome, 'ADMITTED');
  const snapshot = owner.port.capture(), fault = failCommit(t, true);
  const input = { requestId: 'uncertain-cycle', snapshot, action: { kind: 'output', option: 'SPEAK',
    utterance: { mode: 'BOTH', say: 'heard output', write: 'written output' } }, validateBeforeSend: () => true } as const;
  assert.throws(() => owner.port.commit(input), /COMMIT_UNKNOWN/);
  assert.equal(fault.hits(), 1); assert.equal(sent.length, 0);
  assert.equal(snapshot.current(), false); assert.equal(snapshot.timeCurrent(), false);
  assert.throws(() => owner.port.capture(), /PERCEPTUAL_CLOSED/);
  fault.restore(); owner.close();
  const reopened = create(); t.after(() => reopened.close());
  const fresh = reopened.port.capture();
  assert.equal(fresh.outputAvailable, false);
  const result = reopened.port.commit({ ...input, snapshot: fresh });
  assert.deepEqual(result.commands.map(command => command.state), ['UNKNOWN', 'UNKNOWN']);
  assert.equal(sent.length, 0);
});

test('journal binding and source-tree boundaries are checked without a reset/create fallback', t => {
  const { config, journal } = fixture(t); journal.close();
  assert.throws(() => PerceptualJournal.openOrCreate({ ...config, journalId: 'another-journal' }), /BINDING_MISMATCH/);
  assert.throws(() => PerceptualJournal.openOrCreate({ ...config, bodyId: 'another-body' }), /BINDING_MISMATCH/);
  const sourceRoot = dirname(dirname(fileURLToPath(import.meta.url)));
  assert.throws(() => PerceptualJournal.create({ ...config, instanceDirectory: sourceRoot }), /PATH_DENIED/);
});

test('record limit failure fences even when caught inside the transaction', t => {
  const { config, journal } = fixture(t);
  assert.throws(() => journal.transaction(() => {
    try { journal.stream('history').append({ text: 'x'.repeat(PERCEPTUAL_JOURNAL_LIMITS.recordBytes + 1) }); } catch {}
  }), /FENCED/);
  journal.close();
  const reopened = PerceptualJournal.open(config); t.after(() => reopened.close());
  assert.equal(reopened.recover().records.length, 0);
});

test('a READ receipt failure rolls back history, progress and sequence together; only its late original receipt settles it', t => {
  const config = options(), time = createManualLiveChoiceClock(1000), sent: EffectorCommand[] = [];
  const create = () => createPerceptualCycle({ instanceDirectory: config.instanceDirectory, journalId: config.journalId,
    body: { body_id: config.bodyId, label: 'synthetic body' }, clock: time.read, monotonic: time.read,
    send: command => { sent.push(command); return 'handed_over'; } });
  const owner = create(); t.after(() => owner.close());
  const probe = owner.probe();
  owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: config.bodyId, session: 'synthetic-session',
    seq: 1, nonce: probe.nonce, clocks: { synthetic: 100 } });
  owner.receive({ iface: EDGE_IFACE, kind: 'text_arrival', body_id: config.bodyId, session: 'synthetic-session',
    seq: 2, device: 'chat', item: 'synthetic-item', sender_label: null, t_arrival: 100, clock: 'synthetic', size: 'short' });
  const snapshot = owner.port.capture();
  owner.port.commit({ requestId: 'read-before-failure', snapshot, action: { kind: 'read', item: snapshot.readableItems[0]! },
    validateBeforeSend: () => true });
  const command = sent[0]!;
  assert.equal(command.kind, 'read');
  const receipt = { iface: EDGE_IFACE, kind: 'read_result', body_id: config.bodyId, session: 'synthetic-session', seq: 3,
    action: command.action, nonce: command.nonce, device: 'chat', item: 'synthetic-item', sender_label: null,
    text: 'ABC', from: 0, upto: 3, total: 3, complete: true, read_s: 1, interrupted_by: null,
    t_start: 100, t_end: 101, clock: 'synthetic' };
  const fault = failCommit(t, false);
  const failed = owner.receive(receipt);
  assert.equal(failed.outcome, 'REFUSED'); assert.equal(failed.code, 'COMMIT_UNKNOWN'); assert.equal(fault.hits(), 1);
  assert.throws(() => owner.port.capture(), /PERCEPTUAL_CLOSED/);
  fault.restore(); owner.close();
  const reopened = create(); t.after(() => reopened.close());
  const recovered = reopened.port.capture();
  assert.deepEqual(recovered.readableItems, ['1']); assert.equal(recovered.text.includes('ABC'), false);
  assert.equal(reopened.receive(receipt).outcome, 'ADMITTED');
  assert.deepEqual(reopened.port.capture().readableItems, []);
  assert.equal(reopened.port.capture().text.includes('ABC'), true);
  assert.equal(reopened.receive(receipt).outcome, 'DUPLICATE');
  assert.equal(sent.length, 1);
});
