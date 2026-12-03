import assert from 'node:assert/strict';
import test from 'node:test';
import { projectNativeAffectEvent, recordNativeAffectFact } from '../src/affect-event-input.ts';
import type { AffectNativeFact } from '../src/affect-event-input.ts';

const base = { tMs: 1234, timeBasis: 'CORE_RECEIVE_MONOTONIC_MS' as const,
  ref: { body_id: 'synthetic', session: 'session', seq: 1 }, body_id: 'synthetic', session: 'session',
  actionId: null, nonce: null, requestId: null,
  edgeTime: { t: 90000, clock: 'different-edge-domain' }, observedCoreWallSeconds: 1700000000 };
const heard = { ...base, kind: 'heard' as const, addressed: 'to_her' as const, current: true, late: false, segment: 1 };
const said = { ...base, kind: 'said' as const, actionId: 'say-one', nonce: 'a'.repeat(32),
  complete: true, interruptedBy: null, playedUnits: 2, totalUnits: 2 };

test('native projection preserves raw event time and known turnEnd, without a second 20-value encoder', () => {
  assert.deepEqual(projectNativeAffectEvent(heard), { kind: 'addressed', tMs: 1234 });
  assert.deepEqual(projectNativeAffectEvent({ ...heard, turnEnd: 0 }), { kind: 'addressed', tMs: 1234, values: { turnEnd: 0 } });
  assert.deepEqual(projectNativeAffectEvent({ ...heard, turnEnd: .72 }), { kind: 'addressed', tMs: 1234, values: { turnEnd: .72 } });
  const result = recordNativeAffectFact(said);
  assert.equal(result.selfGenerated, true);
  assert.deepEqual(result.event, { kind: 'own_speech', tMs: 1234 });
  for (const key of ['x20', 'gap', 'elapsedMs', 'modulation', 'previousEventMs']) assert(!Object.hasOwn(result, key));
});
test('late or unanchored facts remain evidence but never become a current addressed event', () => {
  for (const patch of [{ late: true }, { current: false }, { observedCoreWallSeconds: null }, { addressed: 'unknown' as const }]) {
    const fact = { ...heard, ...patch }, result = recordNativeAffectFact(fact);
    assert.equal(result.event, null); assert.deepEqual(result.fact, fact);
  }
});
test('only actual partner interruption, completion or proven local NOT_SENT becomes a SAY event', () => {
  assert.equal(projectNativeAffectEvent({ ...said, complete: false, interruptedBy: 'speech_to_her' })?.kind, 'interrupted');
  for (const interruptedBy of ['stopped', 'voice_off', 'fault'])
    assert.equal(projectNativeAffectEvent({ ...said, complete: false, interruptedBy }), null);
  assert.equal(projectNativeAffectEvent({ ...said, ref: null, complete: false, interruptedBy: 'fault' })?.kind, 'failed');
});
test('dispatch exposure does not duplicate a terminal failure or interpret UNKNOWN as failure', () => {
  for (const state of ['HANDED_OVER', 'NOT_SENT', 'UNKNOWN'] as const) {
    const fact: AffectNativeFact = { ...base, kind: 'dispatch', command: 'SAY', state };
    assert.equal(recordNativeAffectFact(fact).event, null);
  }
  for (const state of ['handed_over', 'sent', 'unsent'] as const) {
    const fact: AffectNativeFact = { ...base, kind: 'written', state, delivery: 'UNKNOWN' };
    assert.equal(projectNativeAffectEvent(fact)?.kind ?? null, state === 'unsent' ? 'failed' : null);
  }
});
test('projection does not manufacture probabilities from finality and rejects invalid observed numeric inputs', () => {
  assert.equal(projectNativeAffectEvent(heard)?.values, undefined);
  assert.throws(() => projectNativeAffectEvent({ ...heard, turnEnd: 2 }), /AFFECT_NATIVE_TURN/);
  assert.throws(() => projectNativeAffectEvent({ ...heard, tMs: NaN }), /AFFECT_NATIVE_TIME/);
});
