/** A bounded model estimate about one original capture, not a new capture or instruction. */
import { closedRecord, fail, finite, integer, label, oneOf, text } from './sensory-validation.ts';
import type { RecordRef } from './edge-percept-contract.ts';
import type { VisualFrame } from './visual-glance-contract.ts';

export const VISUAL_SEMANTIC_IFACE = 'visual-semantic/1';
export const VISUAL_SEMANTIC_LIMITS = Object.freeze({ maxAgeMs: 5000, descriptionBytes: 2048, recordBytes: 8192 });
export const VISUAL_SEMANTIC_REASONS = ['not_ready', 'busy', 'timeout', 'cancelled', 'inference_failed', 'decode_failed'] as const;
export type VisualSemanticBinding = Readonly<{ modelManifestSha256: string; preprocessSha256: string; promptSha256: string }>;
export type VisualSemanticConfig = Readonly<{ version: typeof VISUAL_SEMANTIC_IFACE; maxAgeMs: number; binding: VisualSemanticBinding }>;
type Base = Readonly<RecordRef & { iface: typeof VISUAL_SEMANTIC_IFACE; kind: 'visual_semantic';
  frame: VisualFrame; t: number; clock: string; binding: VisualSemanticBinding }>;
export type VisualSemanticRecord = Base & (
  | Readonly<{ status: 'described' | 'uncertain'; description: string; why: null }>
  | Readonly<{ status: 'unavailable'; description: null; why: typeof VISUAL_SEMANTIC_REASONS[number] }>);
export type VisualSemanticView = Readonly<{ status: 'current' | 'stale' | 'unknown' | 'unavailable';
  why: string | null; ageMs: number | null; record: VisualSemanticRecord | null;
  sceneRelation: 'same_capture' | 'earlier_capture' | 'unknown' }>;
const CODE = 'VISUAL_SEMANTIC';
function digest(value: unknown): string {
  if (typeof value !== 'string' || !/^[0-9a-f]{64}$/.test(value)) fail(CODE);
  return value;
}
function binding(value: unknown): VisualSemanticBinding {
  const r = closedRecord(value, ['modelManifestSha256', 'preprocessSha256', 'promptSha256'], [], CODE);
  return Object.freeze({ modelManifestSha256: digest(r.modelManifestSha256),
    preprocessSha256: digest(r.preprocessSha256), promptSha256: digest(r.promptSha256) });
}
export function captureVisualSemanticConfig(value: unknown): VisualSemanticConfig {
  const r = closedRecord(value, ['version', 'maxAgeMs', 'binding'], [], CODE);
  if (r.version !== VISUAL_SEMANTIC_IFACE) fail(CODE);
  return Object.freeze({ version: VISUAL_SEMANTIC_IFACE,
    maxAgeMs: finite(r.maxAgeMs, 1, VISUAL_SEMANTIC_LIMITS.maxAgeMs, CODE), binding: binding(r.binding) });
}
export function decodeVisualSemanticRecord(value: unknown): VisualSemanticRecord {
  const r = closedRecord(value, ['iface', 'kind', 'body_id', 'session', 'seq', 'frame', 't', 'clock',
    'binding', 'status', 'description', 'why'], [], CODE);
  if (r.iface !== VISUAL_SEMANTIC_IFACE || r.kind !== 'visual_semantic') fail(CODE);
  const f = closedRecord(r.frame, ['source', 'sourceEpoch', 'sampleSeq', 't', 'clock', 'width', 'height'], [], CODE);
  const frame: VisualFrame = Object.freeze({ source: oneOf(f.source, ['camera', 'synthetic'] as const, CODE),
    sourceEpoch: label(f.sourceEpoch, 128, CODE), sampleSeq: integer(f.sampleSeq),
    t: finite(f.t, 0, Number.MAX_SAFE_INTEGER, CODE), clock: label(f.clock, 64, CODE),
    width: integer(f.width, 1, 16384, CODE), height: integer(f.height, 1, 16384, CODE) });
  const base: Base = Object.freeze({ iface: VISUAL_SEMANTIC_IFACE, kind: 'visual_semantic',
    body_id: label(r.body_id, 128, CODE), session: label(r.session, 128, CODE), seq: integer(r.seq),
    frame, t: finite(r.t, 0, Number.MAX_SAFE_INTEGER, CODE), clock: label(r.clock, 64, CODE), binding: binding(r.binding) });
  if (base.clock !== frame.clock || base.t < frame.t) fail('VISUAL_SEMANTIC_TIME');
  let result: VisualSemanticRecord;
  if (r.status === 'unavailable') {
    if (r.description !== null) fail(CODE);
    result = Object.freeze({ ...base, status: 'unavailable', description: null,
      why: oneOf(r.why, VISUAL_SEMANTIC_REASONS, CODE) });
  } else {
    if (r.why !== null) fail(CODE);
    result = Object.freeze({ ...base, status: oneOf(r.status, ['described', 'uncertain'] as const, CODE),
      description: text(r.description, VISUAL_SEMANTIC_LIMITS.descriptionBytes, CODE), why: null });
  }
  if (Buffer.byteLength(JSON.stringify(result)) > VISUAL_SEMANTIC_LIMITS.recordBytes) fail('VISUAL_SEMANTIC_BYTES');
  return result;
}
export function assertVisualSemanticBinding(record: VisualSemanticRecord, config: VisualSemanticConfig): void {
  if (JSON.stringify(record.binding) !== JSON.stringify(config.binding)) fail('VISUAL_SEMANTIC_BINDING');
}
