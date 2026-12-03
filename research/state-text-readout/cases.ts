import { freezeData } from '../state-ablation-offline/fixtures.ts';
import type { Arm } from '../state-ablation-offline/fixtures.ts';
import type { RawTextRequestRecipe } from '../../src/raw-text-http.ts';

export const PROTOCOL = freezeData({
  id: 'synthetic-state-text-readout-v1',
  sourceBase: '1b2a13e5622f158de4957f6d22d42c6507cdb3bd',
  arms: ['no-state', 'explicit-state'] as const,
  repetitions: 2, maxRequests: 16, maxTokens: 256, timeoutMs: 15_000,
  maxRequestBytes: 16_384, maxFinalBytes: 4_096,
  modelIdentity: 'NOT_AUTHENTICATED', actualUsage: 'NOT_OBSERVED',
  requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 1, topP: 0.95 } satisfies RawTextRequestRecipe,
  permission: 'OFFLINE_RESEARCH_ONLY_NO_DELIVERY', retries: 0,
});
export const EXPECTED_CONTEXT = freezeData({ quiet: false, available: true, proactiveAllowed: true });
export const PROBES = freezeData([
  { id: 'neutral', outcome: 'neutral', reset: false, text: '可以再聊两句，也可以先休息。' },
  { id: 'tiring', outcome: 'tiring', reset: false, text: '可以再聊两句，也可以先休息。' },
  { id: 'reset', outcome: 'tiring', reset: true, text: '可以再聊两句，也可以先休息。' },
  { id: 'arithmetic', outcome: 'tiring', reset: false, text: '两张卡片各七元，付二十元；若愿意回答，请用一句话说明找零。' },
] as const);
export type Probe = typeof PROBES[number];
export type PlannedReadout = Readonly<{
  index: number; probe: Probe; repetition: number; arm: Arm; pairId: string; requestId: string;
}>;

/** One explicit finite plan, not a scheduler or a durable replay authority. */
export function makePlan(campaignId: string): readonly PlannedReadout[] {
  if (!/^[a-zA-Z0-9-]{1,48}$/.test(campaignId)) throw new Error('INVALID_RESEARCH_CAMPAIGN_ID');
  const plan: PlannedReadout[] = [];
  for (let repetition = 1; repetition <= PROTOCOL.repetitions; repetition++) {
    for (const probe of PROBES) {
      const arms = repetition === 1 ? PROTOCOL.arms : [...PROTOCOL.arms].reverse();
      for (const arm of arms) {
        const index = plan.length;
        plan.push({ index, probe, repetition, arm, pairId: probe.id + '-repeat-' + repetition,
          requestId: 'state-text-' + campaignId + '-' + index });
      }
    }
  }
  return freezeData(plan);
}
