import assert from 'node:assert/strict';
import { copyFileSync, mkdtempSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import { PERCEPTUAL_JOURNAL_FILE, PerceptualJournal } from '../src/perceptual-journal.ts';
import type { PerceptualJournalOptions } from '../src/perceptual-journal.ts';

function directory() { return mkdtempSync(join(tmpdir(), 'day-head-')); }
function options() {
  return { instanceDirectory: directory(), anchorDirectory: directory(), journalId: 'synthetic-day', bodyId: 'synthetic-body' };
}
function append(journal: PerceptualJournal, ...words: string[]) {
  journal.transaction(() => { for (const word of words) journal.stream('events').append({ word }); });
}
function snapshot(config: PerceptualJournalOptions) {
  const target = directory();
  copyFileSync(join(config.instanceDirectory, PERCEPTUAL_JOURNAL_FILE), join(target, PERCEPTUAL_JOURNAL_FILE));
  return { ...config, instanceDirectory: target };
}
function externalHead(directory: string) {
  const files = readdirSync(directory).filter(name => name.endsWith('.sqlite'));
  assert.equal(files.length, 1);
  const db = new DatabaseSync(join(directory, files[0]!), { readOnly: true });
  try { return { ...db.prepare('SELECT root, sequence, digest FROM journal_head').get() }; }
  finally { db.close(); }
}

test('a valid older SQLite snapshot has its original intact chain yet its external head refuses the missing suffix', () => {
  const cfg = options();
  let journal = PerceptualJournal.create(cfg);
  append(journal, 'one', 'two'); journal.close();
  const first = externalHead(cfg.anchorDirectory), earlier = snapshot(cfg);
  assert.equal(first.sequence, 2);
  journal = PerceptualJournal.open(cfg); append(journal, 'three'); journal.close();
  const final = externalHead(cfg.anchorDirectory);
  assert.equal(final.sequence, 3); assert.equal(first.root, final.root); assert.notEqual(first.digest, final.digest);
  assert.throws(() => PerceptualJournal.open(earlier), /ANCHOR_HEAD_MISMATCH/);
  assert.deepEqual(externalHead(cfg.anchorDirectory), final);
  assert.throws(() => PerceptualJournal.open({ ...cfg, anchorDirectory: directory() }), /ANCHOR_MISSING/);
  const { anchorDirectory: _outside, ...noCustody } = cfg;
  assert.throws(() => PerceptualJournal.open(noCustody), /ANCHOR_REQUIRED/);
  assert.throws(() => PerceptualJournal.openOrCreate({ ...cfg, instanceDirectory: directory() }), /ANCHOR_ALREADY_BOUND/);
  journal = PerceptualJournal.open(cfg);
  try { assert.deepEqual(journal.recover().records.map(r=>r.sequence), [1, 2, 3]); }
  finally { journal.close(); }
});

test('two valid same-length histories of the same journal identity have distinct external heads', () => {
  const a = options(), b = options();
  const aJournal = PerceptualJournal.create(a), bJournal = PerceptualJournal.create(b);
  try { append(aJournal, 'common', 'first ending'); append(bJournal, 'common', 'different ending'); }
  finally { aJournal.close(); bJournal.close(); }
  const first = externalHead(a.anchorDirectory), second = externalHead(b.anchorDirectory);
  assert.equal(first.root, second.root); assert.equal(first.sequence, second.sequence); assert.notEqual(first.digest, second.digest);
  assert.throws(() => PerceptualJournal.open({ ...a, anchorDirectory: b.anchorDirectory }), /ANCHOR_HEAD_MISMATCH/);
  assert.deepEqual(externalHead(a.anchorDirectory), first); assert.deepEqual(externalHead(b.anchorDirectory), second);
});

test('an existing V1 journal first pins its fully scanned head and keeps its original stream/sequence on migration', () => {
  const cfg = options(), { anchorDirectory: _empty, ...legacy } = cfg;
  let journal = PerceptualJournal.create(legacy);
  append(journal, 'before-pin'); journal.close();
  const old = snapshot(legacy);
  journal = PerceptualJournal.open(cfg);
  assert.equal(journal.recover().records[0]?.sequence, 1);
  append(journal, 'after-pin'); journal.close();
  assert.equal(externalHead(cfg.anchorDirectory).sequence, 2);
  assert.throws(() => PerceptualJournal.open({ ...old, anchorDirectory: cfg.anchorDirectory }), /ANCHOR_ALREADY_BOUND/);
  journal = PerceptualJournal.open(cfg);
  try { assert.deepEqual(journal.recover().records.map(r=>r.sequence), [1, 2]); } finally { journal.close(); }
});

for (const commitActuallyRan of [false, true]) {
  test('both journal and independent head agree after a lost commit result, actual commit = ' + commitActuallyRan, () => {
    const cfg = options();
    const journal = PerceptualJournal.create(cfg);
    const original = DatabaseSync.prototype.exec;
    let armed = true;
    DatabaseSync.prototype.exec = function(sql: string) {
      if (armed && sql === 'COMMIT') {
        armed = false;
        if (commitActuallyRan) original.call(this, sql);
        throw new Error('synthetic lost acknowledgement');
      }
      return original.call(this, sql);
    };
    try { assert.throws(() => append(journal, 'synthetic-consumption'), /COMMIT_UNKNOWN/); }
    finally { DatabaseSync.prototype.exec = original; journal.close(); }
    assert.equal(armed, false);
    const reopened = PerceptualJournal.open(cfg);
    try { assert.equal(reopened.recover().records.length, Number(commitActuallyRan)); }
    finally { reopened.close(); }
    assert.equal(externalHead(cfg.anchorDirectory).sequence, Number(commitActuallyRan));
  });
}
