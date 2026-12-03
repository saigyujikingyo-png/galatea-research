import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { AMBIENT_CLASSES, AMBIENT_IFACE, decodeAmbientObservation } from '../src/ambient-observation.ts';
import type { AmbientJournalEntry } from '../src/ambient-observation.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { HeardRecord } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { bindNativePerceptualAffectContinuous, consumeNativePerceptualAffect, createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { NativePerceptualAffect, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { EventEntry } from '../src/percept-history.ts';

type AmbientMode = 'record' | 'perception';
const BODY = 'synthetic-ambient-body', SESSION = 'synthetic-ambient-session', CLOCK = 'synthetic-edge-mono';
function binding() {
  return { modelSha256: '1'.repeat(64), preprocessSha256: '2'.repeat(64), classBindingSha256: '3'.repeat(64),
    classes: [...AMBIENT_CLASSES] };
}
function ambientOptions(mode?: AmbientMode) {
  return { binding: binding(), inputPath: 'raw-mic' as const, maxAgeMs: 30000, ...(mode === undefined ? {} : { mode }) };
}
function wire(seq = 2, sampleSeq = 0) {
  return { iface: AMBIENT_IFACE, kind: 'ambient_observation', body_id: BODY, session: SESSION, seq,
    producerEpoch: 'synthetic-producer', sampleSeq, sampleStart: sampleSeq * 4096, sampleEnd: (sampleSeq + 1) * 4096,
    sampleClock: { domain: 'edge-audio-samples', sampleRate: 16000 }, clock: CLOCK,
    t_start: 99.744 + sampleSeq * .256, t_end: 100 + sampleSeq * .256, valid: true, inputPath: 'raw-mic',
    binding: binding(), query: null, selfReference: { available: true, playing: true, contamination: 'unknown' },
    values: [.9, 0, 0, 0, 0, 0, 0, 0, .8, 0, 0, 0] };
}
function heard(seq: number): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'Synthetic speech stays available.', confidence: .8, alternatives: [], lang: 'en', affect_other: null,
    events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 },
    retain: 'text', self_output: false, raw_ref: null };
}
function fixture(t: TestContext, ambient = ambientOptions(), network = true) {
  const instanceDirectory = mkdtempSync(join(tmpdir(), 'ambient-record-only-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + instanceDirectory);
  const clock = createManualLiveChoiceClock(1000);
  const options: PerceptualCycleOptions = { instanceDirectory, journalId: 'synthetic-ambient', body: { body_id: BODY, label: 'Synthetic' },
    observationVersion: 'V2', clock: clock.sample, monotonic: clock.sample, ambient,
    ...(network ? { affectNetwork: 'n2' as const } : {}), send() { throw new Error('UNEXPECTED_SEND'); } };
  const owner = createPerceptualCycle(options);
  t.after(() => owner.close());
  const connect = (seq = 1) => owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } });
  return { owner, clock, options, connect };
}
function continuous(f: ReturnType<typeof fixture>) {
  const inputs: NativePerceptualAffect[] = [];
  const bound = bindNativePerceptualAffectContinuous(f.owner.port, { ambientProfile: 'A12-v1',
    measurementProfile: 'source-sample-v1', consume(input) { inputs.push(input); }, capture() { return null; } });
  assert(bound);
  return { inputs, bound };
}
function a12(inputs: readonly NativePerceptualAffect[]) {
  return inputs.flatMap(input => input.n2Events ?? []).filter(event => 'arrivalMs' in event && event.groups.A12 !== undefined);
}
function persisted(f: ReturnType<typeof fixture>) {
  f.owner.close();
  const journal = PerceptualJournal.open({ instanceDirectory: f.options.instanceDirectory,
    journalId: f.options.journalId, bodyId: BODY });
  try { return journal.stream<EventEntry>('events').all(); } finally { journal.close(); }
}
function ambientRows(rows: readonly EventEntry[]): AmbientJournalEntry[] {
  return rows.filter((row): row is AmbientJournalEntry => row.event === 'ambient_observation');
}

test('record mode durably journals exact observations and deduplicates without rendering current or cold ambient', t => {
  const f = fixture(t, ambientOptions('record'), false);
  assert.equal(f.connect().outcome, 'ADMITTED');
  const before = f.owner.port.capture().text, original = wire();
  assert.deepEqual(f.owner.receive(original), { outcome: 'ADMITTED', code: null, salient: null });
  assert.equal(f.owner.port.capture().text, before);
  assert.equal(f.owner.receive(original).outcome, 'DUPLICATE');
  assert.equal(f.owner.receive(wire(3)).outcome, 'DUPLICATE');
  assert.equal(f.owner.receive({ ...wire(4), values: Array(12).fill(0) }).code, 'AMBIENT_SAMPLE_CONFLICT');
  f.clock.advanceTo(1031);
  assert.doesNotMatch(f.owner.port.capture().text, /background_sound|low periodic sound/);
  const rows = ambientRows(persisted(f));
  assert.equal(rows.length, 1);
  assert.deepEqual(rows[0]!.record, decodeAmbientObservation(original));
  assert.deepEqual(rows[0]!.ref, { body_id: BODY, session: SESSION, seq: 2 });
  assert.equal(rows[0]!.arrivalMs, 1000000);
  assert.equal(rows[0]!.ageMs, 0);
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.doesNotMatch(cold.port.capture().text, /background_sound|low periodic sound/);
  assert.equal(cold.receive(original).outcome, 'DUPLICATE');
});

test('record mode with a real continuous binding suppresses only A12 and keeps native heard facts and text', t => {
  const f = fixture(t, ambientOptions('record')), observer = continuous(f);
  assert.equal(f.connect().outcome, 'ADMITTED');
  assert.equal(f.owner.receive(wire()).outcome, 'ADMITTED');
  assert.equal(observer.inputs.length, 0);
  assert.equal(f.owner.receive(heard(3)).salient, 'heard');
  assert.equal(a12(observer.inputs).length, 0);
  assert.equal(observer.inputs.flatMap(input => input.events).length, 1);
  assert.equal(observer.inputs.some(input => input.overflow), false);
  const snapshot = f.owner.port.capture(), read = observer.bound.read(snapshot);
  assert(read); assert.equal(read.eventCount, 1);
  assert.match(snapshot.text, /Synthetic speech stays available/);
  assert.doesNotMatch(snapshot.text, /background_sound|low periodic sound/);
  assert.equal(ambientRows(persisted(f)).length, 1);
});

test('record mode never queues A12 for a later snapshot consumer or a later continuous owner', t => {
  const f = fixture(t, ambientOptions('record'));
  f.connect(); assert.equal(f.owner.receive(wire()).outcome, 'ADMITTED');
  const captured = consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture(), 'source-sample-v1');
  assert(captured);
  assert.equal(a12([captured]).length, 0);
  assert.deepEqual(captured.events, []); assert.equal(captured.overflow, false);
  const observer = continuous(f);
  assert.equal(observer.inputs.length, 0);
  f.clock.advanceTo(1000.256);
  assert.equal(f.owner.receive(wire(3, 1)).outcome, 'ADMITTED');
  f.owner.port.capture();
  assert.equal(observer.inputs.length, 0);
  assert.equal(ambientRows(persisted(f)).length, 2);
});

test('absent mode and explicit perception retain identical original prompt bytes, neural inputs and journal records', t => {
  const defaults = fixture(t), explicit = fixture(t, ambientOptions('perception'));
  const a = continuous(defaults), b = continuous(explicit);
  for (const f of [defaults, explicit]) { f.connect(); assert.equal(f.owner.receive(wire()).outcome, 'ADMITTED'); }
  const first = defaults.owner.port.capture().text;
  assert.equal(first, explicit.owner.port.capture().text); assert.match(first, /low periodic sound/);
  assert.deepEqual(a.inputs, b.inputs); assert.equal(a12(a.inputs).length, 1);
  for (const f of [defaults, explicit]) {
    assert.equal(f.owner.receive(wire(3)).outcome, 'DUPLICATE');
    f.clock.advanceTo(1000.256);
    assert.equal(f.owner.receive({ ...wire(4, 1), valid: false, values: Array(12).fill(0) }).outcome, 'ADMITTED');
    f.clock.advanceTo(1031);
  }
  assert.equal(defaults.owner.port.capture().text, explicit.owner.port.capture().text);
  assert.deepEqual(a.inputs, b.inputs); assert.equal(a12(a.inputs).length, 1);
  assert.deepEqual(persisted(defaults), persisted(explicit));
});

test('mode and artifact binding are captured once; caller mutation cannot switch record into perception or vice versa', t => {
  for (const mode of ['record', 'perception'] as const) {
    const options = ambientOptions(mode), f = fixture(t, options), observer = continuous(f);
    options.mode = mode === 'record' ? 'perception' : 'record';
    options.binding.modelSha256 = 'a'.repeat(64); options.binding.classes.reverse(); options.maxAgeMs = 1;
    f.connect(); f.clock.advanceTo(1001);
    assert.equal(f.owner.receive(wire()).outcome, 'ADMITTED');
    const text = f.owner.port.capture().text;
    assert.equal(text.includes('background_sound'), mode === 'perception');
    assert.equal(a12(observer.inputs).length, mode === 'perception' ? 1 : 0);
  }
});

test('record-only keeps original binding refusal and closed configuration validation without invoking accessors', t => {
  const f = fixture(t, ambientOptions('record')); f.connect();
  assert.equal(f.owner.receive({ ...wire(), binding: { ...binding(), modelSha256: 'a'.repeat(64) } }).code, 'AMBIENT_BINDING');
  assert.equal(ambientRows(persisted(f)).length, 0);
  for (const mode of ['hidden', null, false, undefined]) {
    assert.throws(() => fixture(t, { ...ambientOptions(), mode } as unknown as ReturnType<typeof ambientOptions>), /AMBIENT_MODE/);
  }
  let reads = 0;
  const getter = ambientOptions(); Object.defineProperty(getter, 'mode', { enumerable: true, get() { reads++; return 'record'; } });
  assert.throws(() => fixture(t, getter), /SHAPE/); assert.equal(reads, 0);
  assert.throws(() => fixture(t, new Proxy(ambientOptions('record'), {})), /SHAPE/);
  assert.throws(() => fixture(t, { ...ambientOptions('record'), extra: true } as ReturnType<typeof ambientOptions>), /SHAPE/);
});

for (const committed of [false, true]) test('record-only preserves ' + (committed ? 'lost COMMIT acknowledgement' : 'failed COMMIT') + ' and never publishes or replays', t => {
  const f = fixture(t, ambientOptions('record')), observer = continuous(f); f.connect();
  const exec = DatabaseSync.prototype.exec, prepare = DatabaseSync.prototype.prepare, targeted = new WeakSet<DatabaseSync>();
  const prepareMock = t.mock.method(DatabaseSync.prototype, 'prepare', function (this: DatabaseSync, sql: string) {
    if (sql.startsWith('INSERT INTO perceptual_events ')) targeted.add(this);
    return prepare.call(this, sql);
  });
  let fired = false;
  const execMock = t.mock.method(DatabaseSync.prototype, 'exec', function (this: DatabaseSync, sql: string) {
    if (!fired && sql === 'COMMIT' && targeted.has(this)) {
      fired = true; if (committed) exec.call(this, sql);
      throw new Error('SYNTHETIC_COMMIT_LOSS');
    }
    return exec.call(this, sql);
  });
  try {
    assert.equal(f.owner.receive(wire()).code, 'COMMIT_UNKNOWN'); assert(fired);
    assert.equal(observer.inputs.length, 0);
    assert.throws(() => f.owner.port.capture(), /PERCEPTUAL_CLOSED/);
    assert.equal(f.owner.receive(wire(3)).code, 'PERCEPTUAL_CLOSED');
  } finally { execMock.mock.restore(); prepareMock.mock.restore(); }
  assert.equal(ambientRows(persisted(f)).length, committed ? 1 : 0);
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  let publications = 0;
  assert(bindNativePerceptualAffectContinuous(cold.port, { ambientProfile: 'A12-v1',
    consume() { publications++; }, capture() { return null; } }));
  assert.doesNotMatch(cold.port.capture().text, /background_sound|low periodic sound/);
  assert.equal(publications, 0);
  if (committed) assert.equal(cold.receive(wire()).outcome, 'DUPLICATE');
});
