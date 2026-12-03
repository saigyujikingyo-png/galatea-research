import { id, integer, list, oneOf, parseJson, shape, stop, text, Wf1Error } from './wf1-json.ts';

export const TRAINING_CONTEXT_LIMITS = Object.freeze({
  jsonBytes: 65_536, contextsPerScope: 8, contextBytes: 8_192,
  reasoningBytes: 16_384, answerBytes: 8_192, references: 32,
});

type Context = { id: string; text: string };
type Channel = 'reasoning' | 'answer';
type ReferenceUse = 'current-inference' | 'procedure' | 'historical' | 'unknown';
export type SyntheticTrainingContextCase = {
  version: 1;
  kind: 'pv3-synthetic-training-context';
  teacherOnlyContexts: Context[];
  inferenceContexts: Context[];
  target: { reasoning: string | null; answer: string };
  references: Array<{ channel: Channel; start: number; end: number; contextId: string; use: ReferenceUse }>;
};
type Code = 'INVALID_DECLARATION' | 'CONTEXT_SCOPE_CONFLICT' | 'UNKNOWN_CONTEXT' |
  'INVALID_TARGET_SPAN' | 'TRAINING_CONTEXT_AS_CURRENT' | 'SEMANTIC_REVIEW_REQUIRED';
export type TrainingContextInspection = Readonly<{
  verdict: 'REJECTED' | 'REVIEW_REQUIRED';
  code: Code;
  semanticIsolation: 'NOT_PROVEN';
  trainingAdmission: 'NOT_GRANTED';
}>;

function result(verdict: TrainingContextInspection['verdict'], code: Code): TrainingContextInspection {
  return Object.freeze({ verdict, code, semanticIsolation: 'NOT_PROVEN', trainingAdmission: 'NOT_GRANTED' });
}
function nonblank(value: unknown, bytes: number): string {
  const valueText = text(value, bytes);
  if (!valueText.trim()) stop('INVALID_DECLARATION');
  return valueText;
}
function contexts(value: unknown): Context[] {
  return list(value, TRAINING_CONTEXT_LIMITS.contextsPerScope, 1).map(item => {
    const c = shape(item, ['id', 'text']);
    return { id: id(c.id), text: nonblank(c.text, TRAINING_CONTEXT_LIMITS.contextBytes) };
  });
}
function boundary(value: string, offset: number): boolean {
  // Offsets are UTF-16 code units; a boundary cannot split a valid surrogate pair.
  const unit = value.charCodeAt(offset);
  return !(unit >= 0xdc00 && unit <= 0xdfff);
}
function declaration(raw: string): SyntheticTrainingContextCase {
  const c = shape(parseJson(raw, { bytes: TRAINING_CONTEXT_LIMITS.jsonBytes, depth: 8,
    nodes: 1_024, stringBytes: TRAINING_CONTEXT_LIMITS.reasoningBytes }),
  ['version', 'kind', 'teacherOnlyContexts', 'inferenceContexts', 'target', 'references']);
  if (c.version !== 1 || c.kind !== 'pv3-synthetic-training-context') stop('INVALID_DECLARATION');
  const teacherOnlyContexts = contexts(c.teacherOnlyContexts), inferenceContexts = contexts(c.inferenceContexts);
  const contextIds = [...teacherOnlyContexts, ...inferenceContexts].map(context => context.id);
  if (new Set(contextIds).size !== contextIds.length) stop('CONTEXT_SCOPE_CONFLICT');
  const t = shape(c.target, ['reasoning', 'answer']);
  const target = { reasoning: t.reasoning === null ? null : nonblank(t.reasoning, TRAINING_CONTEXT_LIMITS.reasoningBytes),
    answer: nonblank(t.answer, TRAINING_CONTEXT_LIMITS.answerBytes) };
  const references = list(c.references, TRAINING_CONTEXT_LIMITS.references).map(item => {
    const r = shape(item, ['channel', 'start', 'end', 'contextId', 'use']);
    const channel = oneOf(r.channel, ['reasoning', 'answer'] as const);
    const start = integer(r.start), end = integer(r.end), contextId = id(r.contextId);
    const use = oneOf(r.use, ['current-inference', 'procedure', 'historical', 'unknown'] as const);
    if (!contextIds.includes(contextId)) stop('UNKNOWN_CONTEXT');
    const value = target[channel];
    if (value === null || start >= end || end > value.length || !boundary(value, start) || !boundary(value, end))
      stop('INVALID_TARGET_SPAN');
    return { channel, start, end, contextId, use };
  });
  return { version: 1, kind: 'pv3-synthetic-training-context', teacherOnlyContexts, inferenceContexts, target, references };
}

/** Declaration lint only. No success/admission state, semantic classifier, persistence or model call. */
export function inspectSyntheticTrainingContext(raw: unknown): TrainingContextInspection {
  if (typeof raw !== 'string') return result('REJECTED', 'INVALID_DECLARATION');
  try {
    const c = declaration(raw);
    const teacherOnly = new Set(c.teacherOnlyContexts.map(context => context.id));
    if (c.references.some(reference => reference.use === 'current-inference' && teacherOnly.has(reference.contextId)))
      return result('REJECTED', 'TRAINING_CONTEXT_AS_CURRENT');
    // Empty, incomplete or dishonest annotations must never produce an admission signal.
    return result('REVIEW_REQUIRED', 'SEMANTIC_REVIEW_REQUIRED');
  } catch (error) {
    if (!(error instanceof Wf1Error)) throw error;
    switch (error.code) {
      case 'CONTEXT_SCOPE_CONFLICT': case 'UNKNOWN_CONTEXT': case 'INVALID_TARGET_SPAN':
        return result('REJECTED', error.code);
      default: return result('REJECTED', 'INVALID_DECLARATION');
    }
  }
}
