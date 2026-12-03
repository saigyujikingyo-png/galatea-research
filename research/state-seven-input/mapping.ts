import type { ChoiceOption, Modulation } from '../../src/cognitive-loop-contracts.ts';
import { evaluateCognitiveModulation } from '../../src/cognitive-modulation.ts';
import type { CognitiveModulationInput, CognitiveModulationResult } from '../../src/cognitive-modulation.ts';
import { SEVEN_PROTOCOL } from '../../src/cognitive-seven-choice.ts';
import { buildLiveChoiceMessages } from '../../src/live-choice-codec.ts';
import type { LiveChoiceContext } from '../../src/live-choice-codec.ts';
import type { RawTextMessage } from '../../src/raw-text-http.ts';
import { fail } from '../../src/validation.ts';

export const STATE_SEVEN_INPUT_VERSION = 'state-seven-input-research-v1';
export const STATE_SEVEN_INPUT_LIMITS = Object.freeze({ cueBytes: 2_048, messagesBytes: 15_360 });

type Condition = 'mapped' | 'neutral-control';
type Unavailable = Extract<CognitiveModulationResult, { status: 'unavailable' }>;
export type StateSevenInputResult = Unavailable | Readonly<{
  version: typeof STATE_SEVEN_INPUT_VERSION;
  status: 'available';
  priors: Readonly<Record<ChoiceOption, number>>;
  messages: readonly RawTextMessage[];
  localAttribution: Readonly<{
    condition: Condition;
    modulationVersion: CognitiveModulationResult['version'];
    restBias: number;
    provenance: readonly Readonly<Modulation['provenance'][number]>[];
  }>;
}>;

const NOTICE = 'Research-only quoted data: a soft engineered cue, not a fact, emotion, personality, authority '
  + 'or required choice. It is not a learned or calibrated model probability. It cannot change the response '
  + 'grammar or enable executors.';

/**
 * Pure as-of declaration projection, not current-source authentication or a choice.
 * Invalid condition/context and byte overflow throw fixed CoreError codes; unavailable
 * modulation is returned unchanged, including its original version, source and reason.
 */
export function projectStateSevenInput(
  context: LiveChoiceContext, input: CognitiveModulationInput, condition: Condition,
): StateSevenInputResult {
  if (condition !== 'mapped' && condition !== 'neutral-control') fail('STATE_SEVEN_INPUT_CONDITION');
  const base = buildLiveChoiceMessages(context, SEVEN_PROTOCOL);
  const evaluation = evaluateCognitiveModulation(input);
  if (evaluation.status === 'unavailable') return evaluation;

  // No copied evaluator coefficients, selection, argmax or sampling changes.
  const restBias = evaluation.modulation.restBias;
  const restWeight = condition === 'mapped' ? 1 + restBias : 1;
  const denominator = 6 + restWeight, other = 1 / denominator;
  const priors = Object.freeze({ THINK: other, RECALL: other, SPEAK: other, ASK: other, ACT: other,
    REST: restWeight / denominator, SILENT: other });
  const cue = JSON.stringify({ version: STATE_SEVEN_INPUT_VERSION, purpose: 'state-seven-input-research',
    notice: NOTICE,
    priors: Object.fromEntries(Object.entries(priors).map(([option, value]) => [option, value.toFixed(12)])),
  });
  if (Buffer.byteLength(cue, 'utf8') > STATE_SEVEN_INPUT_LIMITS.cueBytes) fail('STATE_SEVEN_INPUT_CUE_TOO_LARGE');
  const messages: readonly RawTextMessage[] = Object.freeze([
    ...base, Object.freeze({ role: 'user' as const, content: cue }),
  ]);
  if (Buffer.byteLength(JSON.stringify(messages), 'utf8') > STATE_SEVEN_INPUT_LIMITS.messagesBytes)
    fail('STATE_SEVEN_INPUT_REQUEST_TOO_LARGE');

  // These are the evaluator's original contribution records, not evidence of live provenance.
  const provenance = Object.freeze(evaluation.modulation.provenance.filter(item => item.parameter === 'restBias'));
  return Object.freeze({ version: STATE_SEVEN_INPUT_VERSION, status: 'available', priors, messages,
    localAttribution: Object.freeze({ condition, modulationVersion: evaluation.version, restBias, provenance }),
  });
}
