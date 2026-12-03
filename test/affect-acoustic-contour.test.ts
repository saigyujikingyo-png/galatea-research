import assert from 'node:assert/strict';
import test from 'node:test';
import { createAcousticContourReadout } from '../src/affect-acoustic-contour.ts';
import type { AcousticObservationRead } from '../src/affect-acoustic-input.ts';

function frame(at: number, seq: number, slope = 6, db = -25): AcousticObservationRead {
  return { weightsSha256: '0'.repeat(64), mode: 'live', valueControl: 'aligned', session: 'synthetic', generation: 1,
    clock: 'edge-mono', t_start: at / 1000, t_end: at / 1000 + 0.1, arrivalMs: at, sourceStartLowerMs: at - 120, ageMs: 20, validUntilMs: at + 980,
    samples: [{ group: 'B12', sourceVersion: 'synthetic', sourceEpoch: 'take-a', sampleSeq: seq, status: 'new',
      values: [0, 5, slope, 1, db, 0, 1, 0, 1, 0.8, 0, 4], mask: Array(12).fill(true) }],
    topHidden: [], predictions: [] };
}
test('a measured repeated contour habituates, an opposite contour is fresh, and field sleep clears the day trace', () => {
  const a = createAcousticContourReadout(), b = createAcousticContourReadout();
  for (let i = 1; i <= 8; i++) { a.read(frame(i * 500.25, i)); b.read(frame(i * 500.25, i)); }
  const familiar = a.read(frame(4600, 9))!, novel = b.read(frame(4600, 9, -6))!;
  assert(familiar.gain < 1);
  assert(novel.gain > familiar.gain);
  assert(novel.adaptedDrive < 0);
  assert.equal(familiar.validUntilMs, 5580);
  assert.equal(a.read(frame(4650, 9)), null);
  const recovered = a.read(frame(74_600, 10))!;
  assert(Math.abs(recovered.gain - 1) < 0.0001);
  a.setSleeping(true, 74_700);
  assert.equal(a.read(frame(74_780, 11)), null);
  a.setSleeping(false, 75_000);
  assert.equal(a.read(frame(75_015, 12)), null); // End was before waking.
  assert.equal(a.read(frame(75_060, 13)), null); // End was awake, start was asleep.
  const candidate = frame(75_200, 14);
  assert.equal(a.read({ ...candidate, sourceStartLowerMs: null }), null);
  assert.equal(a.read({ ...candidate, sourceStartLowerMs: 74_999.5 }), null);
  assert.equal(a.read(candidate)!.gain, 1);
});
test('a missing measurement cannot add a trace and zero control cannot expose acoustic direction', () => {
  const a = createAcousticContourReadout(), f = frame(300, 1), x = f.samples[0]!;
  assert.equal(a.read({ ...f, samples: [{ ...x, mask: x.mask.map((v, i) => v && i !== 2) }] }), null);
  assert.equal(a.read({ ...f, validUntilMs: f.arrivalMs }), null);
  assert.equal(a.read({ ...f, samples: [{ ...x, group: 'D6' }] }), null);
  const quiet = a.read({ ...f, valueControl: 'zero-scaled-v1' })!;
  assert.equal(quiet.contour, 0); assert.equal(quiet.adaptedDrive, 0);
  assert.equal(a.read(frame(400, 2, 6, -51))!.drive, 0);
});
