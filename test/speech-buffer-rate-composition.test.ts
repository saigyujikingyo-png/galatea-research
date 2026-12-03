import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BodyStateOwner } from '../src/body-state.ts';
import { BoundedSpeechBuffer } from '../src/speech-buffer.ts';
import type { SpeechBufferPump } from '../src/speech-buffer.ts';
import { SpeechController } from '../src/speech-controller.ts';
import { canonicalSpeech, speechEffectKey, speechHash } from '../src/speech-contract.ts';
import type { CurrentSpeechGate } from '../src/speech-contract.ts';
import { projectSpeechRate } from '../src/speech-rate-projection.ts';
import type { SpeechRateProjectionRequest } from '../src/speech-rate-projection.ts';
import { FakeAuthority, FakeBackend, capabilities, plan, profile, text, tick } from './fixtures/speech-synthetic.ts';

function submitted(pump: SpeechBufferPump) {
  assert.equal(pump.status, 'SUBMITTED');
  if (pump.status !== 'SUBMITTED') throw new Error('Expected explicit submission');
  return pump.operation;
}

test('native Body rate advice survives buffer waits only through a current gate and explicit recovery/pumping',
  { timeout: 5000 }, async () => {
    for (const change of ['expired-sample', 'lower-rate-ceiling'] as const) {
      let now = 10, gateChecks = 0, submitAttempts = 0, allowRelease = () => {};
      const channel = { id: 'load', unit: 'fixture-units', calibrationVersion: 'fixture-v1',
        low: 0, high: 100, fastTauMs: 10, slowTauMs: 100, maxAgeMs: 100 };
      const source = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' };
      const body = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-clock',
        clock: () => now, channels: [channel] });
      const publisher = body.bindSource(source);
      const ingest = (sequence: number, value: number) => publisher.ingest({ ...source, sequence,
        observedAtMs: now, readings: [{ channelId: channel.id, kind: 'value', value }] });
      ingest(1, 35);
      const snapshot = body.snapshot();
      const request: SpeechRateProjectionRequest = {
        desiredRate: 2, profiles: [2, -2].map(rate => ({ ...profile, rate })), nowMs: now,
        policy: { channel: { id: channel.id, unit: channel.unit, calibrationVersion: channel.calibrationVersion,
          low: channel.low, high: channel.high }, bands: [{ upTo: 40, maxRate: 2 }, { upTo: 100, maxRate: -2 }] },
        expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, clockDomain: snapshot.clockDomain,
          ...source, sourceEpoch: snapshot.source!.epoch },
      };
      const project = () => projectSpeechRate(body, { ...request, nowMs: now });
      const backend = new FakeBackend(), authority = new FakeAuthority();
      backend.capabilities = { ...capabilities, profiles: request.profiles };
      const gate: CurrentSpeechGate = {
        check(currentPlan) {
          gateChecks++;
          const advice = project();
          return advice.status === 'available' && canonicalSpeech(advice.profile) === canonicalSpeech(currentPlan.profile);
        },
        // Body changes must be discovered by the real application-boundary reread.
        subscribeInvalidation() { return () => {}; },
      };
      const controller = new SpeechController({ backend, authority, gate, sink: { forward() {} },
        controllerBindingId: 'binding', mode: 'synthetic-test', now: () => now });
      const buffer = new BoundedSpeechBuffer(controller);
      const originalSubmit = controller.submitIfIdle.bind(controller);
      controller.submitIfIdle = (...args) => { submitAttempts++; return originalSubmit(...args); };
      const prepare = (id: string) => {
        const advice = project();
        assert.equal(advice.status, 'available');
        if (advice.status !== 'available') throw new Error('Expected fresh native projection');
        return controller.prepare(plan(id, { profile: advice.profile, dispatchDeadlineMonotonicMs: 2000 }), text);
      };
      const counts = () => ({ claims: authority.claimCalls, effects: authority.effects.size,
        workers: backend.workers.length, dispatches: backend.workers.reduce((sum, worker) => sum + worker.dispatches.length, 0),
        leases: authority.leases.size });

      try {
        const oldToken = buffer.capture(), stale = prepare('stale-' + change);
        const staleFingerprint = speechHash(canonicalSpeech(stale));
        buffer.admit(oldToken, stale, text);
        await tick();
        assert.deepEqual(counts(), { claims: 0, effects: 0, workers: 0, dispatches: 0, leases: 0 });
        assert.equal(gateChecks, 0, 'prepare/admit cannot apply Body advice or claim speech');
        assert.equal(submitAttempts, 0);

        if (change === 'expired-sample') {
          now = 110; // Original observedAt + maxAge, while the speech deadline remains future.
          assert.equal(body.snapshot().channels[0]!.validity, 'VALID_AT_AS_OF');
          const expired = project();
          assert.equal(expired.status, 'unavailable');
          if (expired.status === 'unavailable') assert.equal(expired.reason, 'expired');
        } else {
          now = 20;
          ingest(2, 90);
          const lowered = project();
          assert.equal(lowered.status, 'available');
          if (lowered.status === 'available') assert.equal(lowered.profile.rate, -2);
        }
        assert.throws(() => buffer.pump(), /CURRENT_GATE_REJECTED/, change);
        assert.ok(gateChecks > 0, 'the original controller must reread the native Body projection');
        await tick();
        assert.equal(submitAttempts, 1, 'a failed explicit pump cannot retry or replace its intent');
        assert.deepEqual(counts(), { claims: 0, effects: 0, workers: 0, dispatches: 0, leases: 0 });
        assert.equal(speechHash(canonicalSpeech(stale)), staleFingerprint, 'pending advice is not silently rewritten');
        assert.equal(stale.profile.rate, 2);
        assert.throws(() => buffer.admit(oldToken, stale, text), /SPEECH_BUFFER_BACKPRESSURE/);

        await buffer.stop();
        assert.throws(() => buffer.admit(oldToken, stale, text), /SPEECH_BUFFER_STALE_TOKEN/);
        assert.deepEqual(buffer.pump(), { status: 'EMPTY_WAIT' });
        if (change === 'expired-sample') ingest(2, 35);
        const token = buffer.capture(), fresh = prepare('fresh-' + change);
        assert.notEqual(token, oldToken);
        assert.notEqual(speechEffectKey(fresh), speechEffectKey(stale));
        assert.equal(fresh.profile.rate, change === 'expired-sample' ? 2 : -2);
        buffer.admit(token, fresh, text);
        await tick();
        assert.equal(submitAttempts, 1);
        assert.equal(authority.claimCalls, 0, 'fresh preparation/admission still requires an explicit pump');

        let enteredRelease!: () => void;
        const releaseEntered = new Promise<void>(resolve => { enteredRelease = resolve; });
        const heldRelease = new Promise<void>(resolve => { allowRelease = resolve; });
        const originalRelease = authority.output.release;
        authority.output.release = async (lease, evidence) => {
          enteredRelease();
          await heldRelease;
          await originalRelease(lease, evidence);
        };
        const first = submitted(buffer.pump());
        await tick();
        assert.deepEqual(counts(), { claims: 1, effects: 1, workers: 1, dispatches: 1, leases: 1 });
        assert.deepEqual(backend.workers[0]!.dispatches, [text]);
        assert.equal(backend.workers[0]!.token.fingerprint, speechHash(canonicalSpeech(fresh)));
        const next = prepare('after-release-' + change);
        buffer.admit(token, next, text);
        backend.workers[0]!.complete();
        const result = await first.result;
        await releaseEntered;
        assert.equal(result.outcome, 'backend_completed_reported');
        assert.equal(result.workerExited, true);
        assert.equal(result.deviceSilenceObserved, false);
        assert.equal(authority.leases.size, 1, 'returned result is not output-lease release');
        const checksBeforeBusy = gateChecks;
        assert.deepEqual(buffer.pump(), { status: 'BUSY' });
        assert.equal(gateChecks, checksBeforeBusy);
        assert.equal(submitAttempts, 3);
        await tick();
        assert.equal(submitAttempts, 3, 'result completion cannot pump the buffered expression');

        allowRelease();
        await tick();
        assert.equal(authority.releases, 1);
        assert.deepEqual(counts(), { claims: 1, effects: 1, workers: 1, dispatches: 1, leases: 0 });
        assert.equal(submitAttempts, 3, 'release completion cannot schedule an automatic pump');
        assert.equal(authority.effects.has(speechEffectKey(next)), false);
        const second = submitted(buffer.pump());
        await tick();
        assert.equal(submitAttempts, 4);
        assert.deepEqual(counts(), { claims: 2, effects: 2, workers: 2, dispatches: 2, leases: 1 });
        assert.equal(backend.workers[1]!.token.fingerprint, speechHash(canonicalSpeech(next)));
        assert.deepEqual(backend.workers[1]!.dispatches, [text]);
        backend.workers[1]!.complete();
        assert.equal((await second.result).outcome, 'backend_completed_reported');
        await tick();
        assert.equal(authority.releases, 2);
        assert.equal(authority.leases.size, 0);
        assert.equal(authority.effects.has(speechEffectKey(stale)), false);
        assert.deepEqual(buffer.pump(), { status: 'EMPTY_WAIT' });
      } finally {
        allowRelease();
        await controller.close();
        body.close();
      }
    }
  });
