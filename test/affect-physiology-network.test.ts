import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { failLiveNetworkN2, liveNetworkN2Groups, liveNetworkN2TensorLayout, loadLiveNetworkN2,
  readLiveNetworkN2, readLiveNetworkN2Hidden, scaleLiveNetworkN2OwnerValue as scale,
  settleLiveNetworkN2, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Manifest, LiveNetworkN2Session } from '../src/affect-live-network-n2.ts';
import { LIVE_AFFECT_NEUTRAL_MODULATION } from '../src/affect-live-state.ts';

function artifact(p = true, a = true) {
  const shape = { hidden: 2, projection: 1, layers: 1 as const, gainMode: 'fixed' as const,
    ...(p ? { physiologyProfile: 'P16-v1' as const } : {}), ...(a ? { ambientProfile: 'A12-v1' as const } : {}) };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((n, r) => n + r.length, 0));
  for (const row of layout) for (let i = 0; i < row.length; i++) {
    let v = row.name.endsWith('.tauMs') ? 60000 : 0;
    if (['groups.P16.weight', 'groups.A12.weight'].includes(row.name) && i === 0) v = 1;
    if (row.name === 'layers.0.weight_ih' && i >= 4) v = 1;
    if (row.name === 'heads.weight') v = 2;
    bytes.writeFloatLE(v, 4 * (row.offset + i));
  }
  const sha = createHash('sha256').update(bytes).digest('hex');
  const manifest: LiveNetworkN2Manifest = { format: 'affect-live-n2', ...shape, e64Binding: null,
    sourceVersions: { native19: 'synthetic-native', B12: 'synthetic-b', D6: 'synthetic-d', E64: 'disabled',
      ...(p ? { P16: 'core-physiology/1' } : {}), ...(a ? { A12: 'ambient-attention/1' } : {}) },
    ...(p || a ? { measurementProfile: 'source-sample-v1' as const } : {}),
    ...(p ? { physiologyMaxAgeMs: 30000 } : {}), weightsSha256: sha };
  return { bytes, sha, manifest, layout, w: loadLiveNetworkN2(manifest, bytes, sha) };
}
function event(group: 'P16' | 'A12', at: number, seq: number, ageMs: number | null = 0, known = true): LiveNetworkN2Event {
  const n = group === 'P16' ? 16 : 12;
  return { arrivalMs: at, externalStimulus: false, groups: { [group]: {
    sourceVersion: group === 'P16' ? 'core-physiology/1' : 'ambient-attention/1',
    values: Array.from({ length: n }, (_, i) => i === 0 ? .8 : 0), mask: Array(n).fill(known), ageMs,
    measurement: { sourceEpoch: 'synthetic-owner', sampleSeq: seq } } } };
}
function quiet(s: LiveNetworkN2Session) {
  for (let i = 0; i < 3; i++) s = settleLiveNetworkN2(s, { choice: 'REST', neutralChoice: 'ACT' });
  assert.equal(s.mode, 'live'); assert.equal(s.fallback, null); assert.equal(s.quietStreak, 3); return s;
}

test('P16 and A12 are explicit independent layouts with fixed units and independent masks', () => {
  const old = artifact(false, false), p = artifact(true, false), a = artifact(false, true);
  assert.deepEqual(liveNetworkN2Groups(old.w), ['native19', 'B12', 'D6', 'E64']);
  assert.equal(liveNetworkN2Groups(p.w).at(-1), 'P16'); assert.equal(liveNetworkN2Groups(a.w).at(-1), 'A12');
  assert.equal(scale('P16', 2, -.8, true), -.8);
  assert.equal(scale('P16', 6, 86400, true), 1); assert.equal(scale('P16', 6, 172800, true), 1);
  assert.equal(scale('P16', 10, 200000, true), 1);
  assert.equal(scale('P16', 7, -99, false), 0);
  assert.equal(scale('P16', 7, 1, true), Math.log(2) / Math.log1p(43200));
  assert.throws(() => scale('P16', 13, .5, true)); assert.throws(() => scale('A12', 0, 1.1, true));
  assert.throws(() => loadLiveNetworkN2({ ...p.manifest, physiologyMaxAgeMs: 30001 }, p.bytes, p.sha));
  assert.throws(() => loadLiveNetworkN2({ ...p.manifest, measurementProfile: undefined }, p.bytes, p.sha));
  assert.throws(() => loadLiveNetworkN2({ ...p.manifest, sourceVersions: { ...p.manifest.sourceVersions, P16: 'other' } }, p.bytes, p.sha));
});

test('P/A sample windows are independent; choice reports and duplicate inputs never add neural writes', () => {
  const { w } = artifact();
  let s = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event('P16', 0, 1), event('A12', 0, 1)]).session;
  assert.deepEqual(s.measurementReports?.map(r => [r.group, r.status]), [['P16', 'new'], ['A12', 'new']]);
  assert.ok(s.hidden[0]![0]! > 0); s = quiet(s);
  const duplicate = readLiveNetworkN2(w, s, 30000, [event('P16', 30000, 1, 0)]).session;
  const passive = readLiveNetworkN2(w, s, 30000, []).session;
  assert.deepEqual(duplicate.hidden, passive.hidden); assert.ok(readLiveNetworkN2Hidden(w, duplicate));
  const later = readLiveNetworkN2(w, duplicate, 30001, []).session;
  assert.ok(readLiveNetworkN2Hidden(w, later)); assert.equal(later.lastEventMs, 0);
  assert.deepEqual(duplicate.measurementReports?.map(r => r.status), ['duplicate']);
  // A readable accumulated hidden state does not claim a current or fresh P observation.
  const fresh = readLiveNetworkN2(w, duplicate, 30001, [event('P16', 30001, 2)]).session;
  assert.ok(readLiveNetworkN2Hidden(w, fresh)); assert.equal(fresh.lastExternalMs, 0);
  const conflict = event('P16', 30001, 2); (conflict.groups.P16!.values as number[])[0] = .3;
  const failed = readLiveNetworkN2(w, fresh, 30001, [conflict]).session;
  assert.equal(failed.fallback?.reason, 'numeric'); assert.equal(readLiveNetworkN2Hidden(w, failed), null);
  assert.equal(readLiveNetworkN2Hidden(w, readLiveNetworkN2(w, failed, 30002, [event('P16', 30002, 3)]).session), null);
});

test('quiet choices keep P on the normal live path; external quiet caps and numeric failures stay separate', () => {
  const { w } = artifact();
  let s = quiet(startLiveNetworkN2(w, 0)); assert.ok(readLiveNetworkN2Hidden(w, s));
  s = readLiveNetworkN2(w, s, 610000, [event('P16', 610000, 1)]).session;
  assert.ok(readLiveNetworkN2Hidden(w, s)); assert.equal(s.lastExternalMs, 0);
  assert.deepEqual(s.excess, [0, 0, 0]); assert.deepEqual(s.modulation, LIVE_AFFECT_NEUTRAL_MODULATION);
  assert.equal(s.mode, 'live'); assert.equal(s.fallback, null); assert.equal(s.quietStreak, 3);
  const snapshot = JSON.stringify(s); readLiveNetworkN2Hidden(w, s); readLiveNetworkN2Hidden(w, s);
  assert.equal(JSON.stringify(s), snapshot);
  for (const e of [event('P16', 610001, 2, null), event('P16', 610001, 2, 0, false), event('P16', 610001, 2, 30001)]) {
    const next = readLiveNetworkN2(w, s, 610001, [e]).session;
    assert.ok(readLiveNetworkN2Hidden(w, next)); assert.equal(next.fallback, null);
    assert.equal(next.lastExternalMs, 0); assert.deepEqual(next.excess, [0, 0, 0]);
  }
  assert.equal(readLiveNetworkN2Hidden(w, failLiveNetworkN2(s, 610001)), null);
  const external = { ...event('P16', 610001, 2), externalStimulus: true };
  assert.equal(readLiveNetworkN2(w, s, 610001, [external]).session.fallback?.reason, 'numeric');
});

test('default n2 quiet choices remain live and P query segmentation does not add writes', () => {
  const old = artifact(false, false), oq = quiet(startLiveNetworkN2(old.w, 0));
  assert.ok(readLiveNetworkN2Hidden(old.w, oq)); assert.equal(oq.mode, 'live');
  assert.deepEqual(readLiveNetworkN2(old.w, oq, 1000, []).session.hidden, oq.hidden);
  const { w } = artifact(), e = [event('P16', 1000, 1), event('A12', 2000, 1)];
  const whole = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 10000, e).session;
  let split = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 1000, e.slice(0, 1)).session;
  split = readLiveNetworkN2(w, split, 1500, []).session;
  split = readLiveNetworkN2(w, split, 10000, e.slice(1)).session;
  whole.hidden[0]!.forEach((v, i) => assert.ok(Math.abs(v - split.hidden[0]![i]!) < 1e-14));
  assert.equal(whole.lastEventMs, split.lastEventMs);
});

test('filtered owner samples still obey source range and internal-stimulus contracts', () => {
  const { w } = artifact();
  const s = readLiveNetworkN2(w, startLiveNetworkN2(w, 0), 0, [event('P16', 0, 300)]).session;
  const old = event('P16', 1, 0); (old.groups.P16!.values as number[])[0] = 1.1;
  assert.equal(readLiveNetworkN2(w, s, 1, [old]).session.fallback?.reason, 'numeric');
  const duplicate = { ...event('P16', 1, 300), externalStimulus: true };
  assert.equal(readLiveNetworkN2(w, s, 1, [duplicate]).session.fallback?.reason, 'numeric');
});

test('P age and unknown masks remain neural inputs, not claims of fresh physiology or fallback reasons', () => {
  const { w } = artifact(true, false);
  const read = (known: boolean) => readLiveNetworkN2(w, quiet(startLiveNetworkN2(w, 0)), 0,
    [event('P16', 0, 1, 0, known)]).session;
  const known = read(true), missing = read(false);
  assert.ok(known.hidden[0]![0]! > 0); assert.equal(missing.hidden[0]![0], 0);
  assert.ok(readLiveNetworkN2Hidden(w, missing)); assert.equal(missing.fallback, null);

  const a = artifact(true, false), bytes = Buffer.from(a.bytes);
  const projection = a.layout.find(row => row.name === 'groups.P16.weight')!;
  bytes.writeFloatLE(0, 4 * projection.offset);
  bytes.writeFloatLE(1, 4 * (projection.offset + 32)); // Existing encoded age.
  bytes.writeFloatLE(1, 4 * (projection.offset + 33)); // Existing ageKnown mask.
  const sha = createHash('sha256').update(bytes).digest('hex');
  const ageWeights = loadLiveNetworkN2({ ...a.manifest, weightsSha256: sha }, bytes, sha);
  const at = 610000;
  const atAge = (ageMs: number | null) => readLiveNetworkN2(ageWeights, quiet(startLiveNetworkN2(ageWeights, 0)), at,
    [event('P16', at, 1, ageMs)]).session;
  const fresh = atAge(0), stale = atAge(30001), unknown = atAge(null);
  assert.ok(stale.hidden[0]![0]! > fresh.hidden[0]![0]!); assert.ok(fresh.hidden[0]![0]! > unknown.hidden[0]![0]!);
  for (const state of [fresh, stale, unknown]) {
    assert.equal(state.mode, 'live'); assert.equal(state.fallback, null); assert.equal(state.lastExternalMs, 0);
    assert.ok(readLiveNetworkN2Hidden(ageWeights, state)); assert.deepEqual(state.excess, [0, 0, 0]);
  }
});
