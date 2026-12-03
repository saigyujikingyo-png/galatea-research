import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { AMBIENT_CLASSES, AMBIENT_IFACE, AMBIENT_SOURCE_VERSION, decodeAmbientObservation,
  projectAmbientObservation } from '../src/ambient-observation.ts';
import type { AmbientJournalEntry } from '../src/ambient-observation.ts';
import { decodeEdgeRecord, EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { createEffectorLedgers } from '../src/effector-ledger.ts';
import type { SaidRow, WrittenRow, ReadingRow } from '../src/effector-ledger.ts';
import type { EventEntry, HistoryEntry } from '../src/percept-history.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import { createSensoryIngress } from '../src/sensory-ingress.ts';
import type { DevFault, IngressSeen } from '../src/sensory-ingress.ts';

function wire(seq = 2, sampleSeq = 0) {
  return { iface: AMBIENT_IFACE, kind: 'ambient_observation', body_id: 'ambient-body', session: 'ambient-session', seq,
    producerEpoch: 'producer-1', sampleSeq, sampleStart: sampleSeq * 4096, sampleEnd: (sampleSeq + 1) * 4096,
    sampleClock: { domain: 'edge-audio-samples', sampleRate: 16000 }, clock: 'edge-mono', t_start: 99.744, t_end: 100,
    valid: true, inputPath: 'raw-mic', binding: { modelSha256: '1'.repeat(64), preprocessSha256: '2'.repeat(64),
      classBindingSha256: '3'.repeat(64), classes: [...AMBIENT_CLASSES] }, query: null,
    selfReference: { available: true, playing: false, contamination: 'unknown' },
    values: [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1, 0, .25] };
}

/** The real ingress and SQLite transaction. This fixture stages an event as the
 * trusted composition must; it does not claim to test Root's later Host wiring. */
function fixture(t: TestContext, enabled = true, existing?: ReturnType<typeof paths>) {
  const config = existing ?? paths(), journal = existing ? PerceptualJournal.open(config) : PerceptualJournal.create(config);
  t.after(() => journal.close()); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + config.instanceDirectory);
  const events = journal.stream<EventEntry>('events');
  const ledgers = createEffectorLedgers({ said: journal.stream<SaidRow>('said'), written: journal.stream<WrittenRow>('written'),
    reading: journal.stream<ReadingRow>('reading') });
  let mono = 1000, wall = 5000, staged: AmbientJournalEntry[] = [];
  const published: AmbientJournalEntry[] = [];
  const ingress = createSensoryIngress({ body: { body_id: 'ambient-body' },
    stores: { history: journal.stream<HistoryEntry>('history'), events, seen: journal.stream<IngressSeen>('ingress') },
    faults: journal.stream<DevFault>('faults'), ledgers, clock: () => wall, monotonic: () => mono,
    policy: { maxClockDrift: 0 }, observationVersion: 'V2',
    ...(enabled ? { ambient(record, stamp, ageMs) {
      const entry: AmbientJournalEntry = Object.freeze({ event: 'ambient_observation',
        ref: { body_id: record.body_id, session: record.session, seq: record.seq }, record, ...stamp, arrivalMs: mono * 1000, ageMs });
      events.append(entry); staged.push(entry);
    } } : {}) });
  function receive(record: unknown) {
    staged = [];
    const result = journal.transaction(() => ingress.receive(record));
    published.push(...staged); staged = [];
    return result;
  }
  function connect(seq = 1, session = 'ambient-session', clocks: Record<string, number> = { 'edge-mono': 100 }) {
    return receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'ambient-body', session, seq, nonce: ingress.probe().nonce, clocks });
  }
  return { config, journal, ingress, events, published, receive, connect,
    advance(seconds: number) { mono += seconds; wall += seconds; } };
}
function paths() { return { instanceDirectory: mkdtempSync(join(tmpdir(), 'ambient-observation-')),
  journalId: 'synthetic-ambient', bodyId: 'ambient-body' }; }

test('A12 closed wire copies the exact measurement, query provenance and artifact binding', () => {
  const raw = wire(); raw.query = { kind: 'engineering', classId: 'chirp_texture' } as never;
  const r = decodeAmbientObservation(raw), e = projectAmbientObservation(r, 1234, null)!;
  assert.deepEqual(decodeEdgeRecord(raw), r);
  assert.equal(e.groups.A12.sourceVersion, AMBIENT_SOURCE_VERSION);
  assert.deepEqual(e.groups.A12.values, raw.values.map(Math.fround));
  assert.deepEqual(e.groups.A12.mask, Array(12).fill(true)); assert.equal(e.groups.A12.ageMs, null);
  assert.deepEqual(e.groups.A12.measurement, { sourceEpoch: 'producer-1', sampleSeq: 0 });
  assert.equal(e.externalStimulus, false); assert.equal(r.query?.kind, 'engineering');
  raw.values[0] = .9; raw.binding.classes.reverse();
  assert.equal(r.values[0], Math.fround(.1)); assert.deepEqual(r.binding.classes, AMBIENT_CLASSES);
  assert(Object.isFrozen(r) && Object.isFrozen(r.binding) && Object.isFrozen(r.values));
});

test('invalid windows stay unavailable and do not become known zeros, while known silence is valid', () => {
  const invalid = decodeAmbientObservation({ ...wire(), valid: false, values: Array(12).fill(0),
    selfReference: { available: false, playing: null, contamination: 'unknown' } });
  assert.equal(projectAmbientObservation(invalid, 10, null), null);
  const silence = decodeAmbientObservation({ ...wire(), values: Array(12).fill(0) });
  assert(projectAmbientObservation(silence, 10, 0)!.groups.A12.mask.every(Boolean));
  assert.throws(() => decodeAmbientObservation({ ...wire(), valid: false }));
});

test('shape, units, class order, bounded scores and self/engineering provenance cannot be forged by accessors', () => {
  const invalid: unknown[] = [
    { ...wire(), extra: 1 }, { ...wire(), sampleEnd: 4095 }, { ...wire(), sampleStart: -1 },
    { ...wire(), sampleClock: { domain: 'x', sampleRate: 48000 } }, { ...wire(), t_start: 99 },
    { ...wire(), sampleSeq: 1.5 }, { ...wire(), producerEpoch: '' }, { ...wire(), values: Array(11).fill(0) },
    { ...wire(), values: [NaN, ...Array(11).fill(0)] }, { ...wire(), values: [1.1, ...Array(11).fill(0)] },
    { ...wire(), binding: { ...wire().binding, modelSha256: 'not-a-pin' } },
    { ...wire(), binding: { ...wire().binding, classes: [...AMBIENT_CLASSES].reverse() } },
    { ...wire(), query: { kind: 'subject', classId: 'chirp_texture' } },
    { ...wire(), selfReference: { available: false, playing: false, contamination: 'unknown' } },
    { ...wire(), selfReference: { available: true, playing: false, contamination: 'echo-free' } },
  ];
  let reads = 0; const accessor = wire(); Object.defineProperty(accessor, 'values', { enumerable: true, get() { reads++; return []; } });
  invalid.push(accessor, new Proxy(wire(), {}));
  for (const r of invalid) assert.throws(() => decodeAmbientObservation(r));
  assert.equal(reads, 0);
});

test('default refuses ambient; original link acknowledgement has the old exact shape', t => {
  const f = fixture(t, false);
  assert.equal(JSON.stringify(f.connect()), '{"outcome":"ADMITTED","code":null,"salient":null}');
  assert.deepEqual(f.receive(wire()), { outcome: 'REFUSED', code: 'AMBIENT_NOT_CONFIGURED', salient: null });
  assert.equal(f.events.size(), 0); assert.equal(f.published.length, 0);
});

test('one admitted window becomes one original journal event, with arrival and anchored age; no opportunity', t => {
  const f = fixture(t); f.connect(); f.advance(1);
  assert.deepEqual(f.receive(wire()), { outcome: 'ADMITTED', code: null, salient: null });
  assert.equal(f.published.length, 1); const row = f.published[0]!;
  assert.equal(row.arrivalMs, 1001000); assert.equal(row.ageMs, 1000); assert.equal(row.observed, 5000);
  assert.deepEqual(f.events.all(), f.published);
  assert.equal(f.ingress.history.entries().length, 0);
  assert.equal(f.receive(wire()).outcome, 'DUPLICATE');
  assert.equal(f.receive(wire(3)).outcome, 'DUPLICATE');
  assert.equal(f.events.size(), 1); assert.equal(f.published.length, 1);
  assert.equal(f.receive({ ...wire(4), values: Array(12).fill(0) }).code, 'AMBIENT_SAMPLE_CONFLICT');
});

test('no matching source anchor keeps unknown age, including invalid records, without pretending silence', t => {
  const f = fixture(t); f.connect(1, 'ambient-session', { 'other-clock': 100 });
  assert.equal(f.receive(wire()).outcome, 'ADMITTED');
  assert.equal(f.published[0]!.observed, null); assert.equal(f.published[0]!.ageMs, null);
  f.receive({ ...wire(3, 1), valid: false, values: Array(12).fill(0) });
  assert.equal(projectAmbientObservation(f.published[1]!.record, f.published[1]!.arrivalMs, null), null);
});

test('binding, producer and clock remain tied to the original live session; new sessions are explicit', t => {
  const f = fixture(t); f.connect(); f.receive(wire());
  for (const patch of [{ producerEpoch: 'new' }, { clock: 'new-clock' }, { inputPath: 'apm-clean' },
    { sampleClock: { domain: 'new-samples', sampleRate: 16000 } },
    { binding: { ...wire().binding, modelSha256: 'a'.repeat(64) } }]) {
    assert.equal(f.receive({ ...wire(3, 1), ...patch }).code, 'AMBIENT_SOURCE_SESSION');
  }
  assert.equal(f.receive({ ...wire(3, 1), session: 'never-connected' }).code, 'AMBIENT_SESSION');
  f.connect(1, 'new-session');
  assert.equal(f.receive({ ...wire(2), session: 'new-session', producerEpoch: 'new' }).outcome, 'ADMITTED');
  assert.equal(f.published.length, 2);
});

test('same-name clock steps fence new measurements instead of re-dating the old source', t => {
  const f = fixture(t); f.connect(); f.receive(wire()); f.advance(1);
  f.connect(3, 'ambient-session', { 'edge-mono': 500 });
  assert.equal(f.receive({ ...wire(4, 1), t_start: 499.744, t_end: 500 }).code, 'AMBIENT_SOURCE_SESSION');
  assert.equal(f.published.length, 1);
});

test('cold inspection does not publish or manufacture an anchor, and cached sample identities remain once-only', t => {
  const f = fixture(t); f.connect(); f.receive(wire()); f.journal.close();
  const cold = fixture(t, true, f.config); assert.equal(cold.published.length, 0);
  assert.equal(cold.receive(wire()).outcome, 'DUPLICATE');
  assert.equal(cold.receive(wire(3)).code, 'AMBIENT_SESSION');
  cold.connect(4); assert.equal(cold.receive(wire(5)).outcome, 'DUPLICATE');
  assert.equal(cold.published.length, 0); assert.equal(cold.events.size(), 1);
});

test('actual lost SQLite COMMIT acknowledgement publishes nothing; cold recovery only inspects the stored record', t => {
  const f = fixture(t); f.connect();
  const prepare = DatabaseSync.prototype.prepare, exec = DatabaseSync.prototype.exec, targeted = new WeakSet<DatabaseSync>();
  DatabaseSync.prototype.prepare = function (sql: string) { if (sql.startsWith('INSERT INTO perceptual_events ')) targeted.add(this); return prepare.call(this, sql); };
  let fired = false;
  DatabaseSync.prototype.exec = function (sql: string) {
    if (!fired && sql === 'COMMIT' && targeted.has(this)) { fired = true; exec.call(this, sql); throw new Error('synthetic lost acknowledgement'); }
    return exec.call(this, sql);
  };
  const restore = () => { DatabaseSync.prototype.prepare = prepare; DatabaseSync.prototype.exec = exec; }; t.after(restore);
  assert.throws(() => f.receive(wire()), /COMMIT_UNKNOWN/); assert(fired); assert.equal(f.published.length, 0);
  restore(); f.journal.close();
  const cold = fixture(t, true, f.config); assert.equal(cold.events.size(), 1); assert.equal(cold.published.length, 0);
  cold.connect(3); assert.equal(cold.receive(wire(4)).outcome, 'DUPLICATE'); assert.equal(cold.published.length, 0);
});
