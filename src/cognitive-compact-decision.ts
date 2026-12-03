/** Opt-in compact wire. The original V5 representation, policy and effectors remain authoritative. */
import { DECISION_OPTIONS, DECISION_WIRE_LIMITS } from './cognitive-decision-codec.ts';
import { COGNITIVE_DECISION_V5, COGNITIVE_DECISION_V5_RESPONSE_FORMAT,
  decodeDecisionV5WithDiagnostic } from './cognitive-effector-decision.ts';
import type { DecisionV5Diagnostic } from './cognitive-effector-decision.ts';
import { parseChoiceFinal } from './live-choice-wire.ts';
import { captureRawTextJsonSchemaFormat } from './raw-text-http.ts';
import type { RawTextJsonObject } from './raw-text-http.ts';
import { COGNITIVE_DECISION_V5_VISUAL, COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT,
  decodeVisualDecisionV5 } from './visual-glance-decision.ts';
import type { VisualDecisionV5 } from './visual-glance-decision.ts';

function protocol(base: string): string {
  const example = '{"version":5,"z":{"THINK":0,"RECALL":0,"SPEAK":0,"ASK":0,"ACT":0,"REST":0,"SILENT":0},"payloads":{}}.';
  if (!base.includes(example)) throw new Error('COMPACT_PROTOCOL_BASE');
  return base.replace(example, '{"version":6,"z":[0,0,0,0,0,0,0],"payloads":{}}. '
    + 'z is an array of exactly seven scores in this fixed order: THINK, RECALL, SPEAK, ASK, ACT, REST, SILENT.');
}
export const COGNITIVE_DECISION_V6 = protocol(COGNITIVE_DECISION_V5);
export const COGNITIVE_DECISION_V6_VISUAL = protocol(COGNITIVE_DECISION_V5_VISUAL);

function responseFormat(visual: boolean) {
  const base = visual ? COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT : COGNITIVE_DECISION_V5_RESPONSE_FORMAT;
  const schema = JSON.parse(JSON.stringify(base.json_schema.schema)) as RawTextJsonObject;
  const fields = schema.properties as Record<string, unknown>;
  fields.version = { type: 'integer', const: 6 };
  fields.z = { type: 'array', minItems: 7, maxItems: 7,
    items: { type: 'number', minimum: -DECISION_WIRE_LIMITS.logit, maximum: DECISION_WIRE_LIMITS.logit } };
  return captureRawTextJsonSchemaFormat({ type: 'json_schema', json_schema: {
    name: visual ? 'galatea_cognitive_decision_v6_visual' : 'galatea_cognitive_decision_v6', strict: true, schema } });
}
const ordinary = responseFormat(false), visual = responseFormat(true);
export function compactDecisionResponseFormat(withVisual: boolean) { return withVisual ? visual : ordinary; }

/** Validates the original bytes before normalization; never repairs a malformed or mixed-version reply. */
export function decodeCompactDecisionV6(raw: unknown, withVisual = false): VisualDecisionV5 {
  // Reuse all original wire checks, including duplicate keys in overwritten subtrees,
  // invalid Unicode, concatenated objects and exact original byte limits.
  const original = decodeDecisionV5WithDiagnostic(raw);
  const failure = (reason: DecisionV5Diagnostic['reason'], field: DecisionV5Diagnostic['field']): VisualDecisionV5 =>
    Object.freeze({ decision: null, visualAction: null,
      diagnostic: Object.freeze({ stage: 'SCHEMA' as const, reason, field }) });
  if (original.diagnostic.stage === 'WIRE') return Object.freeze({ ...original, visualAction: null });
  const parsed = parseChoiceFinal(raw);
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return failure('ROOT_FIELDS', 'root');
  const root = parsed as Record<string, unknown>;
  if (Object.keys(root).length !== 3 || !['version', 'z', 'payloads'].every(key => Object.hasOwn(root, key)))
    return failure('ROOT_FIELDS', 'root');
  if (root.version !== 6) return failure('VERSION', 'version');
  const scores = root.z;
  if (!Array.isArray(scores) || scores.length !== DECISION_OPTIONS.length
    || scores.some(value => typeof value !== 'number' || !Number.isFinite(value) || Math.abs(value) > DECISION_WIRE_LIMITS.logit))
    return failure('SCORES', 'z');
  const normalized = JSON.stringify({ version: 5,
    z: Object.fromEntries(DECISION_OPTIONS.map((option, index) => [option, scores[index]])), payloads: root.payloads });
  // V5's canonical-size and all payload boundaries still apply. The visual grammar
  // uses its original internal ACT placeholder; its native availability check is unchanged.
  return withVisual ? decodeVisualDecisionV5(normalized)
    : Object.freeze({ ...decodeDecisionV5WithDiagnostic(normalized), visualAction: null });
}
