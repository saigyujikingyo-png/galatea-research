import { createHash } from 'node:crypto';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Cp1SleepConfig } from '../../src/cp1-local-bindings.ts';
import { liveNetworkN2TensorLayout } from '../../src/affect-live-network-n2.ts';
import { actionValueV2TensorLayout } from '../../src/cognitive-action-value-v2.ts';
import type { WakingAffectSpec } from '../../examples/cp1-waking-affect-profile.ts';

const hash = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
export function wakingPhysiology(fatigue = .2): Cp1SleepConfig {
  return { v2: {}, physiology: { wakeTauMs: 57_600_000, sleepTauMs: 1_800_000,
    circadianPeriodMs: 86_400_000, circadianAmplitude: 0, sleepThreshold: .9, wakeThreshold: .2,
    minimumSleepMs: 600_000, maximumSleepMs: 1_200_000,
    v2: { profile: 'PHYSIOLOGY_V2', fatigueWorkTauMs: 1_800_000, fatigueIdleTauMs: 28_800_000,
      fatigueSleepTauMs: 720_000, criticalPressure: .99, criticalDwellMs: 60_000, reentryDelayMs: 60_000,
      stages: { lightMs: 300_000, deepMs: 600_000, replayMs: 300_000 }, recovery: { light: .5, deep: 1.5, replay: 1 } } },
    initial: { pressure: .2, circadianPhase: 0, v2: { fatigue, awakeElapsedMs: 0, awakePressureCostSeconds: 0, lastSleep: null } },
    plans: [{ id: 'sleep', text: 'Synthetic independent sleep owner.', stages: { light: true, deep: false, dream: false }, finish: 'KEEP_CURRENT' }],
    intervalMs: 60_000, opportunityIntervalMs: 60_000, maximumOpportunities: 0 };
}
/** Analytic software fixture only. It has no training or acceptance provenance. */
export function wakingAffectFixture(path: string, acoustic?: Readonly<{ B12: string; D6: string }>): WakingAffectSpec {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const,
    taskFeedbackProfile: 'observed-task-v1' as const, physiologyProfile: 'P16-v1' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(layout.reduce((n, x) => n + x.length, 0) * 4);
  for (const r of layout) if (r.name.endsWith('.tauMs')) bytes.writeFloatLE(60_000, r.offset * 4);
  const n = { format: 'affect-live-n2', ...shape, weightsSha256: hash(bytes), e64Binding: null,
    measurementProfile: 'source-sample-v1', physiologyMaxAgeMs: 30_000, ...(acoustic ? { inputUnits: 'physical-units-v1' } : {}),
    sourceVersions: { native19: 'core-native19/1', B12: acoustic?.B12 ?? 'disabled-B12', D6: acoustic?.D6 ?? 'disabled-D6', E64: 'disabled-E64',
      T15: 'core-task-feedback/1', P16: 'core-physiology/1' } };
  function save(name: string, manifest: object, data: Buffer) {
    const m = Buffer.from(JSON.stringify(manifest)), manifestPath = join(path, name + '.json'), weightsPath = join(path, name + '.f32');
    writeFileSync(manifestPath, m); writeFileSync(weightsPath, data);
    return { manifestPath, manifestSha256: hash(m), weightsPath, weightsSha256: hash(data) };
  }
  const network = save('synthetic-backbone', n, bytes), qLayout = actionValueV2TensorLayout(1, 1);
  const qBytes = Buffer.alloc(qLayout.reduce((s, r) => s + r.length, 0) * 4);
  const value = save('synthetic-value', { format: 'cognitive-action-value-v2', hidden: 1, bottleneck: 1, goalSchema: 'task-goal4-v1',
    candidateProfile: 'act-kind-v1', taskTarget: { kind: 'same-goal-monte-carlo', halfLifeMs: 60_000, targetScale: 1 },
    physiologyTarget: { kind: 'continuous-physiology-v1', halfLifeMs: 1_200_000, horizonMs: 2_400_000, targetScale: 2 },
    supportedTaskOptions: ['SPEAK', 'ACT', 'REST', 'SILENT'], supportedPhysiologyOptions: ['SPEAK', 'ACT', 'REST', 'SILENT'],
    backbone: { format: 'affect-live-n2', physiologyProfile: 'P16-v1', manifestSha256: network.manifestSha256, weightsSha256: network.weightsSha256 },
    weightsSha256: hash(qBytes) }, qBytes);
  return { kind: 'physiology-value', network, value };
}
