import assert from 'node:assert/strict';
import test from 'node:test';
import { createSleepPhysiology } from '../src/sleep-physiology.ts';
const config = { wakeTauMs: 100_000, sleepTauMs: 30_000, circadianPeriodMs: 86400_000,
  circadianAmplitude: .1, sleepThreshold: .7, wakeThreshold: .3, minimumSleepMs: 10_000, maximumSleepMs: 100_000 };
const near = (a: number, b: number) => assert(Math.abs(a - b) < 1e-12, `${a} vs ${b}`);
test('awake accumulation and light/deep/dream recovery share elapsed time without phase-resetting pressure', () => {
  const p = createSleepPhysiology(config, { atMs: 0, pressure: .2, circadianPhase: .25 });
  const awake = p.advanceTo(100_000); near(awake.pressure, 1 - .8 * Math.exp(-1));
  p.setPhase('LIGHT', 100_000); p.setPhase('DEEP', 110_000); p.setPhase('DREAM', 120_000);
  const asleep = p.advanceTo(130_000); near(asleep.pressure, awake.pressure * Math.exp(-1));
  assert.equal(asleep.sleepElapsedMs, 30_000); assert.equal(asleep.recommendation, 'CONSIDER_WAKE');
  p.setPhase('AWAKE', 130_000); near(p.snapshot().pressure, asleep.pressure); assert.equal(p.snapshot().sleepElapsedMs, 0);
});
test('same-mode subdivision and reads do not change the physical-time state', () => {
  for (const phase of ['AWAKE', 'LIGHT', 'DEEP', 'DREAM'] as const) {
    const a = createSleepPhysiology(config, { atMs: 0, pressure: .6, circadianPhase: .2 });
    const b = createSleepPhysiology(config, { atMs: 0, pressure: .6, circadianPhase: .2 });
    a.setPhase(phase, 0); b.setPhase(phase, 0);
    const whole = a.advanceTo(123_456);
    for (const at of [1, 123, 1000, 10001, 100001, 123456]) { b.advanceTo(at); b.snapshot(); }
    const parts = b.snapshot(); near(whole.pressure, parts.pressure); near(whole.circadianPhase, parts.circadianPhase);
    assert.equal(whole.recommendation, parts.recommendation);
  }
});
test('circadian phase modulates consideration without choosing or entering sleep', () => {
  const day = createSleepPhysiology(config, { atMs: 0, pressure: .65, circadianPhase: .5 });
  const night = createSleepPhysiology(config, { atMs: 0, pressure: .65, circadianPhase: 0 });
  assert.equal(day.snapshot().recommendation, 'NONE'); assert.equal(night.snapshot().recommendation, 'CONSIDER_SLEEP');
  assert.equal(night.snapshot().phase, 'AWAKE'); assert.equal(day.snapshot().phase, 'AWAKE');
  night.setPhase('LIGHT', 0); assert.equal(night.advanceTo(100_000).recommendation, 'CONSIDER_WAKE');
});
test('continuity preserves numerical state but cannot revive an old sleeping workflow; bad time is rejected', () => {
  const a = createSleepPhysiology(config, { atMs: 100, pressure: .9, circadianPhase: .1 });
  a.setPhase('DEEP', 100); a.advanceTo(5100);
  const b = createSleepPhysiology(config, { ...a.continuity(), atMs: 900_000 });
  near(a.snapshot().pressure, b.snapshot().pressure); assert.equal(b.snapshot().phase, 'AWAKE');
  assert.equal(b.snapshot().sleepElapsedMs, 0);
  assert.throws(() => b.advanceTo(899_999), /SLEEP_PHYSIOLOGY_INPUT/);
  assert.throws(() => b.advanceTo(NaN), /SLEEP_PHYSIOLOGY_INPUT/);
  assert.equal(b.snapshot().atMs, 900_000);
  assert.throws(() => createSleepPhysiology({ ...config, wakeThreshold: .8 }, { atMs: 0, pressure: .5, circadianPhase: 0 }), /THRESHOLDS/);
});
