import { isProxy } from 'node:util/types';
import type { BackgroundView } from './background-state.ts';
import type { BodyStateOwner } from './body-state.ts';
import { readCognitiveModulationBodySnapshot, type ModulationSourceRead } from './cognitive-modulation-input.ts';
import { COGNITIVE_MODULATION_VERSION, evaluateCognitiveModulation } from './cognitive-modulation.ts';
import type { ModulationBodyBinding, ModulationSnapshotFreshness } from './cognitive-modulation.ts';
import { CoupledSession } from './coupled-runtime.ts';
import { CoreError } from './validation.ts';

type ShadowReadPolicy = Readonly<{
  binding: ModulationBodyBinding;
  bodyClock: ModulationSnapshotFreshness['snapshotClock']; bodyValidUntilMs: number;
  backgroundClockDomain: string; backgroundValidUntilMs: number;
}>;

const nativeBackground = CoupledSession.prototype.background;
const policyKeys = ['binding', 'bodyClock', 'bodyValidUntilMs', 'backgroundClockDomain', 'backgroundValidUntilMs'] as const;
const invalidPolicy = Object.freeze({ version: COGNITIVE_MODULATION_VERSION, status: 'unavailable', source: 'input', reason: 'invalid-input' });

function readBackground(session: CoupledSession | null | undefined): ModulationSourceRead<BackgroundView> {
  if (session === null || session === undefined) return Object.freeze({ status: 'unavailable', reason: 'missing' });
  try {
    return Object.freeze({ status: 'available', snapshot: nativeBackground.call(session, 'context-at-snapshot') });
  } catch (error) {
    const code: unknown = typeof error === 'object' && error !== null && !isProxy(error)
      && Object.getPrototypeOf(error) === CoreError.prototype ? Object.getOwnPropertyDescriptor(error, 'code')?.value : undefined;
    if (typeof code === 'string') return Object.freeze({ status: 'unavailable', reason: 'unknown', reportedCode: code });
    return Object.freeze({ status: 'unavailable', reason: 'unknown' });
  }
}

export function readCognitiveModulationShadow(
  owner: BodyStateOwner | null | undefined, session: CoupledSession | null | undefined, policy: ShadowReadPolicy,
) {
  const body = readCognitiveModulationBodySnapshot(owner), background = readBackground(session);
  if (typeof policy !== 'object' || policy === null || isProxy(policy)
    || !policyKeys.every(key => Object.hasOwn(Object.getOwnPropertyDescriptor(policy, key) ?? {}, 'value'))) {
    return Object.freeze({ body, background, evaluation: invalidPolicy });
  }
  const evaluation = evaluateCognitiveModulation({
    body: body.status === 'available' ? { ...body, binding: policy.binding, freshness: {
      snapshotClock: policy.bodyClock, observedAtMs: body.snapshot.asOfMonotonicMs, validUntilMs: policy.bodyValidUntilMs,
    } } : body,
    background: background.status === 'available' ? { ...background, freshness: {
      snapshotClock: { kind: 'monotonic', domain: policy.backgroundClockDomain, nowMs: background.snapshot.atMonotonicMs },
      observedAtMs: background.snapshot.atMonotonicMs, validUntilMs: policy.backgroundValidUntilMs,
    } } : background,
    budget: null,
  });
  return Object.freeze({ body, background, evaluation });
}
