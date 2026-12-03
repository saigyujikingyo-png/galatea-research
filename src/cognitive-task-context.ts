import type { RawTextMessage } from './raw-text-http.ts';
import type { SubjectSelfContext } from './subject-self-model-core.ts';
import type { MemoryConfidenceAssessment } from './memory-confidence-core.ts';
import type { CognitiveEffortProposal, CurrentRawEffortProposal } from './cognitive-effort-core.ts';
import type { CognitiveMemoryFeelingContext } from './cognitive-cycle-runtime.ts';
import type { SourceRef } from './contracts.ts';
import type { CognitiveSelfProjection } from './cognitive-self-projection.ts';

/** Pure bounded model view. These estimates never authenticate facts, grant access,
 * select an action or replace the original source/recipe checks. */
export function buildCognitiveTaskContext(input: Readonly<{
  self: SubjectSelfContext; feeling: CognitiveMemoryFeelingContext | null;
  confidence: MemoryConfidenceAssessment | null; effort: CognitiveEffortProposal | null;
  currentRawEffort: CurrentRawEffortProposal | null; citation(ref: Readonly<SourceRef>): string;
  selfContext?: CognitiveSelfProjection;
}>): RawTextMessage | null {
  const lines: string[] = [];
  const belief = input.self.empiricalBelief;
  if (belief !== undefined) {
    if (belief.semantics !== 'DERIVED_UNCALIBRATED_SELF_BELIEF'
      || belief.coreId !== input.self.continuity.coreId || belief.asOf !== input.self.asOf
      || !belief.sourceRefs.every(ref => input.self.sourceRefs.some(other => other.id === ref.id && other.revision === ref.revision)))
      throw new Error('COGNITIVE_TASK_SELF_SOURCE');
    lines.push('Past task experience: derived, uncalibrated support only. This is not identity authentication, a verified fact, or a prediction of the current answer.');
    lines.push('Attribute ' + JSON.stringify(belief.attributeRef.id) + ': ' + belief.status.toLowerCase() + '.');
    if (belief.status === 'UNKNOWN') lines.push('There is no usable support for this attribute.');
    else for (const row of belief.candidates) {
      const value = row.value.kind === 'text' ? row.value.text : row.value.kind === 'number'
        ? String(row.value.number) + (row.value.unit === null ? '' : ' ' + row.value.unit) : JSON.stringify(row.value.conceptRef);
      lines.push(JSON.stringify(value) + ': support share ' + row.probability.toFixed(4) + ' (not a calibrated success probability).');
    }
    lines.push('Sources: ' + (belief.sourceRefs.map(input.citation).join(', ') || 'none') + '.');
  }
  if (input.feeling !== null) {
    const f = input.feeling.assessment;
    const state = { have_notes: 'Readable notes are available to consult.', impression_only: 'Only an impression is reported.',
      not_found: 'The completed lookup found no usable note.', unavailable: 'The lookup is unavailable.',
      unknown: 'Whether a usable note can be found is unknown.' }[f.state];
    const scope = { current_input: 'the current input', current_cycle: 'this cycle',
      last_completed_lookup: 'the last completed lookup', last_lookup_attempt: 'the last lookup attempt' }[input.feeling.scope];
    lines.push('Memory availability for ' + scope + ': ' + state + ' Lookup: ' + f.lookupStatus + '. Readable does not mean already read or true.');
    if (f.queryMismatches.length) lines.push('A previous query estimate does not apply to this query.');
  }
  if (input.confidence !== null) {
    const c = input.confidence;
    lines.push(c.pTopRelevant === null ? 'Relevance of a returned note is unknown.'
      : 'Estimated relevance of the top returned note for its lookup: ' + c.pTopRelevant.toFixed(4) + '. This estimates retrieval relevance, not factual truth.');
  }
  if (input.effort !== null) {
    lines.push('Computational advice for this query: ' + input.effort.action + '. This is advice, not an instruction or permission.');
  }
  if (input.currentRawEffort !== null) {
    lines.push(input.currentRawEffort.request === null
      ? 'No supported benefit estimate selected a different effort for this request.'
      : 'A comparison of prior task outcomes selected effort for this request. This does not establish that the current answer is correct.');
  }
  if (input.selfContext !== undefined) lines.push(input.selfContext.text);
  if (!lines.length) return null;
  const content = lines.join('\n');
  if (Buffer.byteLength(content, 'utf8') > 8192) throw new Error('COGNITIVE_TASK_CONTEXT_LIMIT');
  return Object.freeze({ role: 'user', content });
}
