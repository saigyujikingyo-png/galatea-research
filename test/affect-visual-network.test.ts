import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { liveNetworkN2Groups, liveNetworkN2TensorLayout, loadLiveNetworkN2, readLiveNetworkN2,
  readLiveNetworkN2Hidden, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Manifest } from '../src/affect-live-network-n2.ts';
import { actionValueV2TensorLayout, loadActionValueV2, readActionValuesV2 } from '../src/cognitive-action-value-v2.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { captureVisualNeuralSample, visualObservationForN2 } from '../src/visual-neural-input.ts';

const sha = (bytes: string | Uint8Array) => createHash('sha256').update(bytes).digest('hex');
function artifact(visual = true, split = false, physiology = false) {
  const shape = { hidden: 2, projection: 1, layers: 1 as const, gainMode: 'fixed' as const,
    ...(visual ? { visualProfile: 'V12-frame-v1' as const } : {}),
    ...(split ? { taskFeedbackProfile: 'observed-task-v1' as const } : {}),
    ...(physiology ? { physiologyProfile: 'P16-v1' as const } : {}) };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, r) => n + r.length, 0));
  for (const r of layout) for (let i = 0; i < r.length; i++) {
    let v = r.name.endsWith('.tauMs') ? 60000 : 0;
    if (r.name === 'groups.V12.weight' && i === 0) v = 1;
    if (r.name === 'groups.V12.weight' && i === 12) v = .1; // Distinguish observed zero from unknown.
    if (r.name === 'layers.0.weight_ih' && i >= 4) v = 1;
    if (r.name === 'heads.weight') v = 2;
    bytes.writeFloatLE(v, 4 * (r.offset + i));
  }
  const digest = sha(bytes), manifest: LiveNetworkN2Manifest = { format: 'affect-live-n2', ...shape,
    sourceVersions: { native19: 'synthetic-native', B12: 'synthetic-b', D6: 'synthetic-d', E64: 'disabled',
      ...(visual ? { V12: 'edge-visual-features/1' } : {}), ...(split ? { T15: 'core-task-feedback/1' } : {}),
      ...(physiology ? { P16: 'core-physiology/1' } : {}) }, e64Binding: null, weightsSha256: digest,
    ...(visual || split || physiology ? { measurementProfile: 'source-sample-v1' as const } : {}),
    ...(split ? { writeProfile: 'source-time-split-v1' as const } : {}),
    ...(physiology ? { physiologyMaxAgeMs: 30000 } : {}) };
  return { manifest, bytes, digest, w: loadLiveNetworkN2(manifest, bytes, digest) };
}
function event(at: number, seq: number, value = .8, ageMs: number | null = 0): LiveNetworkN2Event {
  return visualObservationForN2(captureVisualNeuralSample({ sourceVersion: 'edge-visual-features/1',
    sourceEpoch: 'synthetic-capture-epoch', sampleSeq: seq,
    values: [value, 0, .2, 0, .5, .3, .1, -.5, .5, -.25, .25, .125],
    known: [true, false, true, false, true, true, true, true, true, true, true, true] }), { arrivalMs: at, ageMs });
}

test('legacy tensor bytes, layout and absent-profile loaded shape keep the pre-V12 golden', () => {
  const shape = { hidden: 2, projection: 3, layers: 1 as const, gainMode: 'learned' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, r) => n + r.length, 0));
  for (const r of layout) for (let i = 0; i < r.length; i++)
    bytes.writeFloatLE(r.name.endsWith('.tauMs') ? 60000 : Math.sin(r.offset + i + 1) * .1, 4 * (r.offset + i));
  assert.equal(bytes.length, 3028);
  assert.equal(sha(bytes), '77b9646914e811fffe743e25b3318bb5ae9a32ddba09ab3f685a16a2c1a959fe');
  assert.equal(sha(JSON.stringify(layout)), '2cf819b23ac899ea4930575236981f8a351b8cd663c63c7a17dae6ce0cce0d83');
  const w = loadLiveNetworkN2({ format: 'affect-live-n2', ...shape, e64Binding: null,
    sourceVersions: { native19: 'synthetic-native', B12: 'synthetic-b', D6: 'synthetic-d', E64: 'disabled' }, weightsSha256: sha(bytes) }, bytes, sha(bytes));
  assert.deepEqual(Object.keys(w), ['format', 'hidden', 'projection', 'layers', 'gainMode', 'sourceVersions', 'e64Binding', 'sha256', 'rest']);
  assert.deepEqual(liveNetworkN2Groups(w), ['native19', 'B12', 'D6', 'E64']);
});

test('V12 requires its explicit profile, source and measurement identity; legacy weights never acquire it', () => {
  const v = artifact();
  assert.equal(liveNetworkN2Groups(v.w).at(-1), 'V12');
  for (const m of [{ ...v.manifest, visualProfile: null }, { ...v.manifest, visualProfile: 'wrong' },
    { ...v.manifest, measurementProfile: undefined },
    { ...v.manifest, sourceVersions: { ...v.manifest.sourceVersions, V12: 'wrong' } }])
    assert.throws(() => loadLiveNetworkN2(m, v.bytes, v.digest));
  const old = artifact(false);
  assert.equal(readLiveNetworkN2(old.w, startLiveNetworkN2(old.w, 0), 0, [event(0, 0)]).session.mode, 'fallback');
  const shape = { hidden: 16, projection: 64, layers: 1 as const, gainMode: 'learned' as const };
  const count = (rows: ReturnType<typeof liveNetworkN2TensorLayout>) => rows.reduce((n, r) => n + r.length, 0);
  assert.equal(count(liveNetworkN2TensorLayout({ ...shape, visualProfile: 'V12-frame-v1' })) - count(liveNetworkN2TensorLayout(shape)), 1875);
});

test('same capture replay only decays; changing gaze or values under that capture is a conflict', () => {
  const { w } = artifact(true, true), first = event(0, 5);
  const state = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [first]).session;
  assert.equal(state.mode, 'live'); assert.ok(state.hidden[0]![0]! > 0);
  const replay = readLiveNetworkN2(w, state, 1000, [event(1000, 5, .8, 1000)]).session;
  const passive = readLiveNetworkN2(w, state, 1000, []).session;
  assert.deepEqual(replay.hidden, passive.hidden); assert.equal(replay.lastEventMs, 0);
  assert.equal(replay.measurementReports?.[0]?.status, 'duplicate');
  const raw = event(1000, 5), values = [...raw.groups.V12!.values]; values[9] = .75;
  const changed = { ...raw, groups: { V12: { ...raw.groups.V12!, values } } };
  assert.equal(readLiveNetworkN2(w, state, 1000, [changed]).session.mode, 'fallback');
});

test('late first observations write once, out-of-window reports do not write, epoch changes fail closed', () => {
  const { w } = artifact();
  const first = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event(0, 6)]).session;
  const late = readLiveNetworkN2(w, first, 10, [event(10, 5, .2, 5000)]).session;
  assert.equal(late.mode, 'live'); assert.equal(late.measurementReports?.[0]?.status, 'new');
  const dupe = readLiveNetworkN2(w, late, 20, [event(20, 5, .2, 5010)]).session;
  assert.deepEqual(dupe.hidden, readLiveNetworkN2(w, late, 20, []).session.hidden);
  const high = readLiveNetworkN2(w, late, 30, [event(30, 300)]).session;
  const old = readLiveNetworkN2(w, high, 40, [event(40, 5, .2, 5030)]).session;
  assert.equal(old.measurementReports?.[0]?.status, 'out_of_window');
  assert.deepEqual(old.hidden, readLiveNetworkN2(w, high, 40, []).session.hidden);
  const raw = event(40, 301), epoch = { ...raw, groups: { V12: { ...raw.groups.V12!, measurement: { sourceEpoch: 'other', sampleSeq: 301 } } } };
  assert.equal(readLiveNetworkN2(w, high, 40, [epoch]).session.mode, 'fallback');
});

test('unknown is not observed zero and visual refresh never impersonates an external cue', () => {
  const { w } = artifact(), zero = event(1000, 1, 0, null), raw = zero.groups.V12!;
  const mask = [...raw.mask]; mask[0] = false;
  const missing = { ...zero, groups: { V12: { ...raw, mask } } };
  const a = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 1000, [zero]).session;
  const b = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 1000, [missing]).session;
  assert.ok(a.hidden[0]![0]! > b.hidden[0]![0]!);
  assert.equal(a.lastExternalMs, 0); assert.equal(a.measurementReports?.[0]?.ageMs, null);
  assert.equal(readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 1000, [{ ...zero, externalStimulus: true }]).session.mode, 'fallback');
});

test('new captures drive the original elapsed-time slow write, while queries leave it unchanged', () => {
  const { w } = artifact(true, true), first = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event(0, 1, .2)]).session;
  const next = readLiveNetworkN2(w, first, 1000, [event(1000, 2, .8)]).session;
  // Base four continuous sources plus V12; T15 is not in the averaging denominator.
  const old = first.hidden[0]![0]! * Math.exp(-1000 / 60000), n = Math.tanh(.8 + Math.fround(.1));
  const slow = old - Math.expm1(-.5 * (1000 / 5) / 60000) * (n - old);
  assert.ok(Math.abs(next.hidden[0]![0]! - slow) < 1e-14);
  assert.ok(next.hidden[0]![1]! > next.hidden[0]![0]!);
  const before = JSON.stringify(next), hidden = readLiveNetworkN2Hidden(w, next);
  assert.ok(hidden); readLiveNetworkN2Hidden(w, next); assert.equal(JSON.stringify(next), before);
});

test('the original Qv2 consumes the captured visual hidden state with its exact backbone binding', () => {
  const { w, manifest } = artifact(true, true, true), layout = actionValueV2TensorLayout(2, 1);
  const bytes = Buffer.alloc(4 * layout.reduce((n, r) => n + r.length, 0));
  for (const r of layout) {
    if (r.name === 'hidden.weight') bytes.writeFloatLE(1, 4 * r.offset);
    if (r.name === 'out.weight') bytes.writeFloatLE(1, 4 * (r.offset + 1));
  }
  const digest = sha(bytes), value = loadActionValueV2({ format: 'cognitive-action-value-v2', hidden: 2, bottleneck: 1,
    goalSchema: 'task-goal4-v1', candidateProfile: 'available-act-kind-v1',
    taskTarget: { kind: 'same-goal-monte-carlo', halfLifeMs: 60000, targetScale: 1 },
    physiologyTarget: { kind: 'continuous-physiology-v1', halfLifeMs: 1200000, horizonMs: 2400000, targetScale: 2 },
    supportedTaskOptions: [], supportedPhysiologyOptions: ['SPEAK', 'SILENT'],
    backbone: { format: w.format, physiologyProfile: 'P16-v1', manifestSha256: sha(JSON.stringify(manifest)), weightsSha256: w.sha256 }, weightsSha256: digest }, bytes, digest);
  const context = { goal: null, candidates: DECISION_OPTIONS.map(option => ({ option, act: option === 'ACT' ? 'RETAIN_OTHER' as const : null })) };
  const initial = startLiveNetworkN2(w, 0), frozen = readLiveNetworkN2Hidden(w, initial)!;
  const before = readActionValuesV2(value, frozen, context);
  const state = readLiveNetworkN2(w, initial, 1000, [event(1000, 1)]).session;
  const after = readActionValuesV2(value, readLiveNetworkN2Hidden(w, state)!, context);
  assert.equal(after.task, null); assert.ok(after.physiology.SPEAK > before.physiology.SPEAK);
  assert.deepEqual(readActionValuesV2(value, frozen, context), before);
  assert.throws(() => readActionValuesV2(value, { ...frozen, weightsSha256: 'f'.repeat(64) }, context));
});
