import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { createPerceptualCycle, consumeNativePerceptualAffect } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, readLiveNetworkN2, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Weights } from '../src/affect-live-network-n2.ts';
import { nativeEventForN2 } from '../src/affect-feature-input.ts';
import { BODY_SUMMARY_UNITS } from '../src/edge-body-summary.ts';
import { bindAcousticNetwork } from '../src/affect-acoustic-input.ts';
import type { AcousticObservationRead } from '../src/affect-acoustic-input.ts';
import type { AffectFeatureJournalEntry } from '../src/percept-history.ts';
import { PerceptualJournal, PerceptualJournalError } from '../src/perceptual-journal.ts';
import { loadWakingAffectProfile, withWakingAffectProfile } from '../examples/cp1-waking-affect-profile.ts';
import type { AffectArtifactFiles } from '../examples/cp1-waking-affect-profile.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';
import { wakingAffectFixture, wakingPhysiology } from './fixtures/waking-physiology.ts';

const sha = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');
const versions = { B12: 'prosody-b/2:' + 'a'.repeat(64) + ':plain', D6: 'm1-d6-oldest/1:' + 'b'.repeat(64) + ':plain' };
const session = 'synthetic-session', edge = 'edge-mono';
function root(t: TestContext) {
  const path = mkdtempSync(join(tmpdir(), 'acoustic-n2-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT ' + path); return path;
}
function analytic(path: string) {
  const shape = { hidden: 1, projection: 1, layers: 1, gainMode: 'fixed' } as const;
  const layout = liveNetworkN2TensorLayout(shape), last = layout.at(-1)!;
  const bytes = Buffer.alloc(4 * (last.offset + last.length));
  for (const row of layout) {
    const set = (index: number, value: number) => bytes.writeFloatLE(value, 4 * (row.offset + index));
    if (row.name.endsWith('.tauMs')) set(0, 10_000);
    if (row.name === 'groups.B12.weight') { set(2, 2); set(4, .2); set(14, .1); }
    if (row.name === 'groups.D6.weight') { set(0, 1); set(6, .05); }
    if (row.name === 'layers.0.weight_ih') set(2, 1);
    if (row.name === 'heads.weight') set(0, 1);
  }
  const weightsSha256 = sha(bytes), manifest = { format: 'affect-live-n2', ...shape, weightsSha256, e64Binding: null,
    sourceVersions: { native19: 'core-native19/1', ...versions, E64: 'disabled-E64' }, inputUnits: 'physical-units-v1', measurementProfile: 'source-sample-v1' };
  const m = Buffer.from(JSON.stringify(manifest)), manifestPath = join(path, 'fixture.json'), weightsPath = join(path, 'fixture.f32');
  writeFileSync(manifestPath, m); writeFileSync(weightsPath, bytes);
  return { files: { manifestPath, weightsPath, manifestSha256: sha(m), weightsSha256 }, weights: loadLiveNetworkN2(manifest, bytes, weightsSha256) };
}
function ref(seq: number, body_id = 'synthetic-acoustic') { return { body_id, seq, session }; }
function hear(seq: number, t: number, body?: string) {
  return { ...ref(seq, body), kind: 'observed', iface: 'edge-perception/0.3', sense: 'mic', artifact: { asr: 'synthetic' },
    label_ns: 'synthetic', calib: {}, t_start: t - 1, t_end: t, clock: edge, clock_unc: 0, valid_until: null, stage: 'final',
    segment: seq, content: 'Synthetic acoustic opportunity.', confidence: 1, alternatives: [], lang: 'en', affect_other: null, events: [],
    track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null };
}
type G = 'B12' | 'D6';
function measurement(g: G, seq: number, sample: number, t: number, value: number, source: number, body?: string) {
  const values = g === 'B12' ? [0, 3, value, 1, -23, 0, 2, 0, 1, .75, 0, 3] : [value, 0, .1, .5, 0, 0];
  return { ...ref(seq, body), iface: 'edge-perception/0.5', kind: 'affect_features', clock: edge, t_start: t - 1, t_end: t,
    sourceRef: g === 'B12' ? ref(source, body) : null, groups: { [g]: { values, mask: values.map((_, i) => g !== 'B12' || i !== 5),
      sourceVersion: versions[g], measurement: { sourceEpoch: 'synthetic-' + g, sampleSeq: sample } } } };
}
function cycle(t: TestContext, weights: LiveNetworkN2Weights, control?: 'zero-scaled-v1', main = false) {
  const clock = createManualLiveChoiceClock(1000), reads: AcousticObservationRead[] = [], raw: AffectFeatureJournalEntry[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: root(t), journalId: 'acoustic', body: { body_id: ref(0).body_id, label: 'Synthetic' },
    observationVersion: 'V2', clock: clock.sample, monotonic: clock.sample, affectNetwork: 'n2',
    affectFeatures: main ? { mode: 'acoustic', ...bindAcousticNetwork(weights, 2000) } : { mode: 'record' },
    acousticObservation: { weights, maxAgeMs: 2000, ...(control === undefined ? {} : { valueControl: control }) },
    affectFeatureSink: xs => raw.push(...xs), acousticObservationSink: v => reads.push(v),
    send() { throw new Error('NO_ACTION'); } };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  assert.equal(owner.receive({ ...ref(1), iface: 'edge-perception/0.3', kind: 'link_echo', nonce: owner.probe().nonce, clocks: { [edge]: 100 } }).outcome, 'ADMITTED');
  const put = (v: object) => assert.equal(owner.receive(v).outcome, 'ADMITTED');
  return { owner, clock, reads, put, raw, options };
}
test('normal post-commit route distinguishes physical zeros, masks, time, source and transport duplicates; excludes E64', t => {
  const { weights } = analytic(root(t)), f = cycle(t, weights, undefined, true);
  f.put(hear(2, 100));
  const b = measurement('B12', 3, 1, 100.0004, 0, 2);
  // Within the original ear's millisecond rounding; advance Core before receiving the original DSP end.
  f.clock.advanceTo(1000.001);
  const e64 = { values: Array(64).fill(.75), mask: Array(64).fill(true), sourceVersion: 'uninvited' };
  f.put({ ...b, groups: { ...b.groups, E64: e64 } });
  f.put(measurement('D6', 4, 1, 100, 0, 0));
  assert.deepEqual(f.reads.flatMap(r => r.samples.map(s => s.group)), ['B12', 'D6']);
  assert.equal(f.reads[0]!.samples[0]!.mask[5], false);
  assert.equal(f.reads[1]!.samples[0]!.mask[0], true);
  assert.equal(f.reads[1]!.samples[0]!.values[0], 0);
  assert(!JSON.stringify(f.reads).includes('uninvited'));
  assert(f.raw[0]!.record.groups.E64); assert(f.raw[0]!.sourceEndAligned);
  const cached = measurement('D6', 5, 1, 100, 0, 0); f.put(cached);
  assert.equal(f.reads.at(-1)!.samples[0]!.status, 'duplicate'); assert.deepEqual(f.reads[2]!.topHidden, f.reads[1]!.topHidden);
  assert.equal(f.owner.receive(cached).outcome, 'DUPLICATE');
  const missing = measurement('D6', 6, 2, 100, 0, 0); missing.groups.D6!.mask.fill(false); f.put(missing);
  f.put({ ...measurement('D6', 7, 3, 100, .5, 0), groups: { E64: e64 } });
  const noId = measurement('D6', 8, 4, 100, .2, 0);
  const { measurement: _id, ...group } = noId.groups.D6!; f.put({ ...noId, groups: { D6: group } });
  f.put(measurement('B12', 9, 2, 99.5, 3, 2)); // Fresh but wrong hearing interval.
  f.put(measurement('D6', 10, 5, 101, .2, 0)); // Future, clock cannot prove age.
  f.clock.advanceTo(1003); f.put(measurement('D6', 11, 6, 100, .4, 0));
  assert.equal(f.reads.length, 3); assert.equal(f.raw.length, 9);
  const native = consumeNativePerceptualAffect(f.owner.port, f.owner.port.capture(), 'source-sample-v1');
  assert(native?.n2Events);
  const events = native.n2Events.map(e => 'arrivalMs' in e ? e : nativeEventForN2(e));
  assert.deepEqual(events.flatMap(e => Object.keys(e.groups)), ['native19', 'B12', 'D6', 'D6']);
  const state = readLiveNetworkN2(weights, startLiveNetworkN2(weights, native.startMs), native.asOfMs, events).session;
  assert.equal(state.mode, 'live'); assert.notEqual(state.predictions[0], .5);
  const wrong = cycle(t, weights); const unpinned = measurement('D6', 2, 1, 100, .5, 0);
  unpinned.groups.D6!.sourceVersion = versions.D6.replace('plain', 'f'.repeat(64)); wrong.put(unpinned);
  assert.equal(wrong.raw.length, 1); assert.equal(wrong.reads.length, 0);
});
test('a conflict still fences the numerical observer under value ablation; UNKNOWN and cold replay publish nothing', t => {
  const { weights } = analytic(root(t)), f = cycle(t, weights, 'zero-scaled-v1');
  const original = PerceptualJournal.prototype.transaction;
  const patched = t.mock.method(PerceptualJournal.prototype, 'transaction', function<T>(this: PerceptualJournal, apply: () => T): T {
    original.call(this, apply); throw new PerceptualJournalError('COMMIT_UNKNOWN');
  });
  try { assert.equal(f.owner.receive(measurement('D6', 2, 1, 100, .5, 0)).code, 'COMMIT_UNKNOWN'); }
  finally { patched.mock.restore(); f.owner.close(); }
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.equal(f.reads.length, 0); assert.equal(cold.receive(measurement('D6', 2, 1, 100, .5, 0)).outcome, 'DUPLICATE');
  assert.equal(f.reads.length, 0);
  const live = cycle(t, weights, 'zero-scaled-v1'); live.put(measurement('D6', 2, 1, 100, .5, 0));
  live.put(measurement('D6', 3, 1, 100, -.5, 0));
  assert.equal(live.reads[1]!.mode, 'fallback'); assert.deepEqual(live.reads[1]!.predictions, []);
  live.put(measurement('D6', 4, 2, 100, .7, 0)); assert.equal(live.reads.length, 2);
  const rebound = cycle(t, weights); rebound.put(measurement('D6', 2, 1, 100, .5, 0));
  const newSession = 'new-synthetic-session';
  rebound.put({ ...ref(1), session: newSession, iface: 'edge-perception/0.3', kind: 'link_echo', nonce: rebound.owner.probe().nonce, clocks: { [edge]: 100 } });
  rebound.put({ ...measurement('D6', 2, 2, 100, 0, 0), session: newSession }); assert.equal(rebound.reads.length, 1);
});

function compare(t: TestContext, weights: LiveNetworkN2Weights, trace?: readonly Record<string, unknown>[][], group?: G) {
  const runs = (['aligned', 'zero', 'shifted'] as const).map((arm, index) => {
    const f = cycle(t, weights, arm === 'zero' ? 'zero-scaled-v1' : undefined);
    if (trace !== undefined) for (const row of trace[index]!) {
      const { arrival, ...wire } = row;
      if (group !== undefined && wire.kind === 'affect_features' && !Object.hasOwn(wire.groups as object, group)) continue;
      f.clock.advanceTo(900 + Number(arrival)); f.put(wire);
    } else {
      let seq = 1;
      for (let k = 0; k < 4; k++) {
        const time = 100 + k, sign = (k + (arm === 'shifted' ? 1 : 0)) % 2 === 0 ? 1 : -1;
        f.clock.advanceTo(1000 + k); f.put(hear(++seq, time)); const ref = seq;
        f.put(measurement('B12', ++seq, k, time, sign * 4, ref));
        f.put(measurement('D6', ++seq, k, time, sign > 0 ? .75 : .25, 0));
      }
    }
    assert(f.reads.length > 1 && f.reads.every(r => r.mode === 'live'));
    return f.reads;
  });
  const [aligned, zero, shifted] = runs as [AcousticObservationRead[], AcousticObservationRead[], AcousticObservationRead[]];
  const budget = (rows: AcousticObservationRead[]) => rows.map(r => [r.arrivalMs, r.ageMs, r.t_start, r.t_end,
    r.samples.map(s => [s.group, s.sourceEpoch, s.sampleSeq, s.mask, s.status])]);
  assert.deepEqual(budget(aligned), budget(zero)); assert.deepEqual(budget(aligned), budget(shifted));
  assert.deepEqual(aligned.map(r => r.samples), zero.map(r => r.samples));
  const delta = (rows: AcousticObservationRead[], field: 'topHidden' | 'predictions') => Math.max(...aligned.flatMap((r, i) =>
    r[field].map((v, j) => Math.abs(v - rows[i]![field][j]!))));
  const actual = { group: group ?? 'B12+D6', forwardsPerArm: aligned.filter(r => r.samples.some(s => s.status === 'new')).length, sha256: weights.sha256,
    zeroHidden: delta(zero, 'topHidden'), shiftedHidden: delta(shifted, 'topHidden'), zeroHeads: delta(zero, 'predictions'), shiftedHeads: delta(shifted, 'predictions') };
  assert(actual.zeroHidden > 0 && actual.shiftedHidden > 0);
  t.diagnostic('ACOUSTIC_MATCHED ' + JSON.stringify(actual)); return actual;
}
test('same N2 bytes and native schedule distinguish aligned, value-zeroed and one-cue-lag values in a fixed analytic fixture', t => {
  const actual = compare(t, analytic(root(t)).weights); assert(actual.zeroHeads > 0 && actual.shiftedHeads > 0);
});

async function cp1(t: TestContext, acoustic: AffectArtifactFiles, primary: unknown) {
  const profile = loadWakingAffectProfile({ ...(primary as object), acousticInput: { target: 'observation', maxAgeMs: 2000, network: acoustic } });
  const path = root(t), run = join(path, 'run'); mkdirSync(run);
  const original = cp1BodyFixtureConfig(path, run);
  const base = { ...original, sleep: wakingPhysiology(), perception: { ...original.perception, affectFeatures: { mode: 'record' as const } } };
  const old = loadWakingAffectProfile(primary), config = withWakingAffectProfile(base, profile, () => null);
  const before = withWakingAffectProfile(base, old, () => null);
  assert.equal(profile.value?.sha256, old.value?.sha256); assert.equal(profile.backbone.sha256, old.backbone.sha256);
  assert.deepEqual(config.decision, before.decision); assert.equal(config.perception.affectFeatures!.mode, 'record');
  const bindings = createCp1LocalBindings(config, { send() { throw new Error('NO_EFFECTOR'); } });
  try {
    const owner = bindings.perception, body = config.perception.body.body_id;
    assert.equal(owner.receive({ ...ref(1, body), iface: 'edge-perception/0.3', kind: 'link_echo', nonce: owner.probe().nonce, clocks: { [edge]: 100 } }).outcome, 'ADMITTED');
    const d = measurement('D6', 2, 1, 100, .5, 0, body);
    d.groups.D6!.sourceVersion = profile.acousticObservation!.weights.sourceVersions.D6;
    assert.equal(owner.receive(d).outcome, 'ADMITTED');
    assert.equal(owner.receive(hear(3, 100, body)).outcome, 'ADMITTED');
    const b = measurement('B12', 4, 1, 100, 3, 3, body);
    b.groups.B12!.sourceVersion = profile.acousticObservation!.weights.sourceVersions.B12;
    assert.equal(owner.receive(b).outcome, 'ADMITTED');
    const values = Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k => [k, k === 'cpu_load' ? { value: .3, n: 30 } : { unknown: 'unsupported' }]));
    assert.equal(owner.receive({ ...ref(5, body), iface: 'edge-perception/0.4', kind: 'body_summary', clock: edge, t_start: 70,
      t_end: 100, t_reported: 100, collector: 'edge-intero/0.2; intero-summary/0.2', source: base.perception.interoception!.source,
      values, unreadable_limits: [] }).outcome, 'ADMITTED');
    assert.equal(bindings.host.enterNormalSleep().kind, 'SLEEPING');
    function nextContour(seq: number) {
      assert.equal(owner.receive(hear(seq, 100, body)).outcome, 'ADMITTED');
      const sample = measurement('B12', seq + 1, seq, 100, 3, seq, body);
      sample.groups.B12!.sourceVersion = profile.acousticObservation!.weights.sourceVersions.B12;
      assert.equal(owner.receive(sample).outcome, 'ADMITTED');
    }
    nextContour(6); // Direct native Body sleep, without a higher-level sleep episode or configured eyes.
    assert.equal(bindings.host.wakeFromSleep().kind, 'AWAKE');
    nextContour(8); // New sequence received awake, with a source window from before waking.
  } finally { await bindings.close(); }
  const log = readdirSync(run).find(n => n.startsWith('cp1-observations-'))!;
  const rows = readFileSync(join(run, log), 'utf8').trim().split('\n').map(line => JSON.parse(line));
  const reads = rows.filter(x => x.phase === 'ACOUSTIC_OBSERVATION'); assert.equal(reads.length, 4);
  assert.equal(reads[2].contour, null); assert.equal(reads[3].contour, null);
  assert.equal(reads[0].contour, null);
  assert.equal(reads[1].contour.contour, 0.5);
  assert.equal(reads[1].contour.gain, 1);
  assert.equal(reads[1].contour.adaptedDrive, 0.5);
  assert.equal(reads[1].contour.sourceEpoch, 'synthetic-B12'); const read = reads[0]!.acoustic;
  assert.equal(read.weightsSha256, acoustic.weightsSha256); assert.equal(read.mode, 'live'); assert.equal(read.samples[0].group, 'D6');
  assert.equal(read.topHidden.length, profile.acousticObservation!.weights.hidden); assert.equal(read.predictions.length, 7);
  assert(!rows.some(x => x.phase === 'HOST_RETURN')); return profile.acousticObservation!.weights;
}
test('waking profile preserves the physiology/value owner and emits separate CP1 numerical observations; incompatible backbone fails', async t => {
  const path = root(t), { files } = analytic(path), previous = wakingAffectFixture(path);
  await cp1(t, files, previous);
  assert.throws(() => loadWakingAffectProfile({ ...previous, acousticInput: { target: 'backbone', maxAgeMs: 2000 } }));
  const main = loadWakingAffectProfile({ kind: 'forecast', network: files, acousticInput: { target: 'backbone', maxAgeMs: 2000 } });
  assert.equal(main.coverage.forecastModulation, false); assert.equal(main.coverage.acousticTarget, 'backbone');
  const config = withWakingAffectProfile(cp1BodyFixtureConfig(path, path), main, () => null);
  assert.equal(config.perception.affectFeatures?.mode, 'acoustic'); assert.equal(config.decision.affect?.mode, 'network-n2');
  if (config.decision.affect?.mode === 'network-n2') assert.equal(config.decision.affect.usePredictedModulation, false);
});
test('a compatible B12 D6 P16 backbone cannot feed decision Q through its diagnostic acoustic route', t => {
  const path = root(t), primary = wakingAffectFixture(path, versions);
  const normal = loadWakingAffectProfile(primary);
  assert(normal.value && normal.backbone.physiologyProfile === 'P16-v1');
  const acoustic = { target: 'backbone' as const, maxAgeMs: 1000 };
  assert.throws(() => loadWakingAffectProfile({ ...primary, acousticInput: acoustic }), /ACOUSTIC_DECISION_VALUE/);
  const diagnostic = loadWakingAffectProfile({ kind: 'forecast', network: primary.network, acousticInput: acoustic });
  const config = withWakingAffectProfile({ ...cp1BodyFixtureConfig(path, path), sleep: wakingPhysiology() }, diagnostic, () => null);
  assert.throws(() => createCp1LocalBindings({ ...config, cognition: { actionValueV2: { weights: normal.value!, goal: () => null } } },
    { send() { throw new Error('no actuator'); } }), /ACOUSTIC_DECISION_VALUE/);
});

const external = process.env.ACOUSTIC_N2_CHECK;
test('pinned previously trained acoustic N2 and original waking owner consume local synthetic DSP controls', { skip: !external }, async t => {
  const bytes = readFileSync(external!), expected = process.env.ACOUSTIC_N2_CHECK_SHA256; assert.equal(sha(bytes), expected);
  const spec = JSON.parse(bytes.toString('utf8'));
  const weights = await cp1(t, spec.network, spec.primary);
  const raw = readFileSync(spec.wire.path); assert.equal(sha(raw), spec.wire.sha256);
  const trace = JSON.parse(raw.toString('utf8'));
  for (const group of [undefined, 'B12', 'D6'] as const) compare(t, weights, trace, group);
});
