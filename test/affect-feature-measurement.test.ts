import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { decodeAffectFeatures, denseEventForN2, nativeEventForN2 } from '../src/affect-feature-input.ts';
import { LIVE_NETWORK_N2_FORMAT, liveNetworkN2TensorLayout, loadLiveNetworkN2,
  startLiveNetworkN2, readLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event } from '../src/affect-live-network-n2.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, consumeNativePerceptualAffect } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { AffectFeatureJournalEntry } from '../src/percept-history.ts';
import { PerceptualJournal, PerceptualJournalError } from '../src/perceptual-journal.ts';

const profile = 'source-sample-v1', BODY = 'measurement-body', SESSION = 'measurement-session', CLOCK = 'measurement-clock';
function feature(seq: number, sampleSeq = 1, epoch = 'producer-1', session = SESSION, clock = CLOCK) {
  return { iface: 'edge-perception/0.5', kind: 'affect_features', body_id: BODY, session, seq,
    clock, t_start: 99, t_end: 100, sourceRef: null,
    groups: { D6: { values: Array<number>(6).fill(.2), mask: Array<boolean>(6).fill(true), sourceVersion: 'synthetic-D6',
      measurement: { sourceEpoch: epoch, sampleSeq } } } };
}
function connect(owner: PerceptualCycle, seq = 1, session = SESSION, edge = 100) {
  return owner.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: BODY, session, seq,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: edge } });
}
function fixture(t: TestContext, network = true) {
  const directory = mkdtempSync(join(tmpdir(), 'affect-measurement-')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const clock = createManualLiveChoiceClock(1000), entries: AffectFeatureJournalEntry[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'measurements',
    body: { body_id: BODY, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample, observationVersion: 'V2',
    ...(network ? { affectNetwork: 'n2' as const } : {}), affectFeatureSink(rows) { entries.push(...rows); },
    send() { throw new Error('NO_ACTIONS'); } };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  return { owner, clock, entries, directory, options };
}
function consume(owner: PerceptualCycle, aligned = true) {
  const got = consumeNativePerceptualAffect(owner.port, owner.port.capture(), aligned ? profile : undefined);
  assert(got !== null && got.n2Events !== undefined);
  return { ...got, dense: got.n2Events.filter((e): e is LiveNetworkN2Event => 'arrivalMs' in e) };
}
function weights(versions: Partial<Record<'B12' | 'D6', string>> = {}) {
  const shape = { hidden: 1, projection: 1, layers: 1, gainMode: 'fixed' } as const;
  const layout = liveNetworkN2TensorLayout(shape), last = layout.at(-1)!;
  const bytes = Buffer.alloc(4 * (last.offset + last.length));
  for (const item of layout) {
    if (item.name.endsWith('tauMs')) bytes.writeFloatLE(30000, item.offset * 4);
    if (item.name === 'layers.0.bias_ih') bytes.writeFloatLE(Math.atanh(.8), (item.offset + 2) * 4);
  }
  const sha = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetworkN2({ format: LIVE_NETWORK_N2_FORMAT, ...shape, weightsSha256: sha, e64Binding: null,
    measurementProfile: profile, sourceVersions: { native19: 'core-native19/1', B12: 'synthetic-B12', D6: 'synthetic-D6', E64: 'disabled', ...versions } }, bytes, sha);
}

test('wire identity is strict, copied and optional; default projection stays the old exact shape', () => {
  const raw = feature(2), record = decodeAffectFeatures(raw), group = record.groups.D6!;
  assert.deepEqual(group.measurement, { sourceEpoch: 'producer-1', sampleSeq: 1 });
  raw.groups.D6.measurement.sampleSeq = 99; assert.equal(group.measurement!.sampleSeq, 1);
  const oldGroup = { values: group.values, mask: group.mask, sourceVersion: group.sourceVersion, ageMs: null };
  assert.equal(JSON.stringify(denseEventForN2(record, 1, null)), JSON.stringify({ arrivalMs: 1, externalStimulus: false, groups: { D6: oldGroup } }));
  assert.deepEqual(denseEventForN2(record, 1, null, profile).groups.D6!.measurement, group.measurement);
  for (const invalid of [null, undefined, { sourceEpoch: '', sampleSeq: 1 }, { sourceEpoch: 'p', sampleSeq: -1 },
    { sourceEpoch: 'p', sampleSeq: 1.5 }, { sourceEpoch: 'p', sampleSeq: 1, extra: true }])
    assert.throws(() => decodeAffectFeatures({ ...feature(2), groups: { D6: { ...feature(2).groups.D6, measurement: invalid } } }));
  assert.throws(() => decodeAffectFeatures({ ...feature(2), groups: { E64: { values: Array(64).fill(0), mask: Array(64).fill(true),
    sourceVersion: 'e', measurement: { sourceEpoch: 'p', sampleSeq: 1 } } } }));
});

test('actual ingress/journal/profile consumes cache once, late holes once, and retains raw age and arrival', t => {
  const f = fixture(t); assert.equal(connect(f.owner).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(feature(2, 3)).outcome, 'ADMITTED');
  const w = weights(), first = consume(f.owner), state = readLiveNetworkN2(w, startLiveNetworkN2(w, first.startMs), first.asOfMs, first.dense).session;
  assert.equal(state.mode, 'live'); assert.equal(f.entries.length, 1);
  f.clock.advanceTo(1001); assert.equal(f.owner.receive(feature(3, 3)).outcome, 'ADMITTED');
  const repeated = consume(f.owner), actual = readLiveNetworkN2(w, state, repeated.asOfMs, repeated.dense).session;
  const quiet = readLiveNetworkN2(w, state, repeated.asOfMs, []).session;
  assert.deepEqual(actual.hidden, quiet.hidden); assert.deepEqual(actual.predictions, quiet.predictions);
  assert.equal(actual.lastEventMs, state.lastEventMs); assert.equal(actual.measurementReports![0]!.status, 'duplicate');
  assert.equal(repeated.dense[0]!.groups.D6!.ageMs, 1000); assert.equal(f.entries[1]!.record.t_end, 100);
  f.clock.advanceTo(1002); assert.equal(f.owner.receive(feature(4, 2)).outcome, 'ADMITTED');
  const late = consume(f.owner), updated = readLiveNetworkN2(w, actual, late.asOfMs, late.dense).session;
  assert.equal(updated.measurementReports![0]!.status, 'new'); assert.notDeepEqual(updated.hidden, quiet.hidden);
  assert.equal(updated.measurementReports![0]!.ageMs, 2000);
  assert.equal(f.owner.receive(feature(4, 2)).outcome, 'DUPLICATE'); assert.equal(f.entries.length, 3);
  assert.equal(consume(f.owner).dense.length, 0); // original transport duplicate never republishes.
});

test('record-only keeps source identity with unknown age, no inference queue, and no cold publication', t => {
  const f = fixture(t, false); connect(f.owner);
  assert.equal(f.owner.receive(feature(2, 7, 'p', SESSION, 'unbound-clock')).outcome, 'ADMITTED');
  assert.equal(f.entries[0]!.ageMs, null); assert.equal(f.entries[0]!.record.groups.D6!.measurement!.sampleSeq, 7);
  assert.equal(consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture(), profile), null);
  f.owner.close(); const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.equal(f.entries.length, 1); connect(cold, 3);
  assert.equal(cold.receive(feature(2, 7, 'p', SESSION, 'unbound-clock')).outcome, 'DUPLICATE');
  assert.equal(cold.receive(feature(4, 1, 'changed', SESSION, 'unbound-clock')).code, 'AFFECT_MEASUREMENT_SESSION');
  assert.equal(f.entries.length, 1);
});

test('same-session source/clock changes reject; a new wire session admits records but cannot continue old n2 hidden', t => {
  const f = fixture(t); connect(f.owner); f.owner.receive(feature(2)); consume(f.owner);
  assert.equal(f.owner.receive(feature(3, 1, 'new-producer')).code, 'AFFECT_MEASUREMENT_SESSION');
  assert.equal(f.owner.receive(feature(4, 2, 'producer-1', SESSION, 'other-clock')).code, 'AFFECT_MEASUREMENT_SESSION');
  assert.equal(connect(f.owner, 1, 'session-2').outcome, 'ADMITTED');
  assert.equal(f.owner.receive(feature(2, 1, 'new-producer', 'session-2')).outcome, 'ADMITTED');
  assert.equal(consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture(), profile), null);
  assert.equal(f.entries.length, 2);
});

test('clock step needs a new session, including after cold open; no re-echo or new epoch can clear it', t => {
  const f = fixture(t); connect(f.owner); f.owner.receive(feature(2)); consume(f.owner);
  f.clock.advanceTo(1001); assert.equal(connect(f.owner, 3, SESSION, 200).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(feature(4)).code, 'AFFECT_MEASUREMENT_SESSION');
  assert.equal(consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture(), profile), null);
  f.owner.close(); const cold = createPerceptualCycle(f.options); t.after(() => cold.close()); connect(cold, 5, SESSION, 200);
  assert.equal(cold.receive(feature(6, 1, 'replacement')).code, 'AFFECT_MEASUREMENT_SESSION');
  assert.equal(f.entries.length, 1);
  assert.equal(connect(cold, 1, 'fresh-session', 200).outcome, 'ADMITTED');
  assert.equal(cold.receive(feature(2, 1, 'replacement', 'fresh-session')).outcome, 'ADMITTED');
});

test('pre-step queued data cannot be relabelled with a later generation at first consumption', t => {
  const f = fixture(t); connect(f.owner); f.owner.receive(feature(2)); f.clock.advanceTo(1001); connect(f.owner, 3, SESSION, 200);
  assert.equal(consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture(), profile), null);
});

test('the first profile read also refuses native facts queued before a clock generation change', t => {
  const f = fixture(t); connect(f.owner);
  const heard = { body_id: BODY, session: SESSION, seq: 2, iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic',
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: {}, t_start: 99, t_end: 100, clock: CLOCK,
    clock_unc: 0, valid_until: null, stage: 'final', segment: 2, content: 'synthetic', confidence: .8,
    alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
    addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null };
  assert.equal(f.owner.receive(heard).outcome, 'ADMITTED');
  f.clock.advanceTo(1001); connect(f.owner, 3, SESSION, 200);
  assert.equal(consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture(), profile), null);
});

test('COMMIT_UNKNOWN never exposes identity to observer or network, and cold replay stays silent', t => {
  const f = fixture(t); connect(f.owner);
  const original = PerceptualJournal.prototype.transaction;
  const patched = t.mock.method(PerceptualJournal.prototype, 'transaction', function<T>(this: PerceptualJournal, apply: () => T): T {
    original.call(this, apply); throw new PerceptualJournalError('COMMIT_UNKNOWN');
  });
  try { assert.equal(f.owner.receive(feature(2)).code, 'COMMIT_UNKNOWN'); assert.equal(f.entries.length, 0); }
  finally { patched.mock.restore(); f.owner.close(); }
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.equal(f.entries.length, 0); assert.equal(cold.receive(feature(2)).outcome, 'DUPLICATE');
  connect(cold, 3); assert.equal(consume(cold).dense.length, 0);
});

test('optional actual producer wire traverses ingress, journal and n2; cache rebroadcast is not re-assimilated', t => {
  const path = process.env.AFFECT_MEASUREMENT_WIRE;
  if (!path) { t.skip('explicit synthetic edge fixture not supplied'); return; }
  const rows: Record<string, unknown>[] = JSON.parse(readFileSync(path, 'utf8'));
  assert(rows.length >= 3);
  const records = rows.filter(r => r.kind === 'affect_features').map(decodeAffectFeatures);
  assert(records.some(r => r.groups.B12 !== undefined)); assert(records.some(r => r.groups.D6 !== undefined));
  for (const r of records) for (const g of Object.values(r.groups)) assert(g.measurement !== undefined);
  const f = fixture(t);
  assert.equal(f.owner.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: BODY, session: SESSION, seq: 1,
    nonce: f.owner.probe().nonce, clocks: { 'edge-mono': 100 } }).outcome, 'ADMITTED');
  for (const r of rows) {
    f.clock.advanceTo(Math.max(f.clock.sample(), 900 + (r.t_end as number)));
    assert.equal(f.owner.receive(r).outcome, 'ADMITTED');
  }
  const w = weights({ B12: records.find(r => r.groups.B12)!.groups.B12!.sourceVersion,
    D6: records.find(r => r.groups.D6)!.groups.D6!.sourceVersion });
  const first = consume(f.owner), events = first.n2Events!.map(e => 'arrivalMs' in e ? e : nativeEventForN2(e));
  const state = readLiveNetworkN2(w, startLiveNetworkN2(w, first.startMs), first.asOfMs, events).session;
  assert.equal(state.mode, 'live'); assert.equal(f.entries.length, records.length);
  const cached = records.find(r => r.groups.D6)!;
  f.clock.advanceTo(1004);
  assert.equal(f.owner.receive({ ...cached, seq: Math.max(...rows.map(r => r.seq as number)) + 1 }).outcome, 'ADMITTED');
  const next = consume(f.owner), got = readLiveNetworkN2(w, state, next.asOfMs, next.dense).session;
  assert.equal(got.measurementReports![0]!.status, 'duplicate');
  assert.deepEqual(got.hidden, readLiveNetworkN2(w, state, next.asOfMs, []).session.hidden);
});
