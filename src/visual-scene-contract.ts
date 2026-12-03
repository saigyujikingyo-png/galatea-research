/** Periodic metadata from an actual camera capture; no image, command or cognitive opportunity. */
import { bool, closedArray, closedRecord, fail, finite, integer, label, oneOf, probability } from './sensory-validation.ts';
import { captureVisualNeuralSample } from './visual-neural-input.ts';
import type { VisualNeuralSample } from './visual-neural-input.ts';
import type { VisualFrame } from './visual-glance-contract.ts';
import type { ReinspectionHint } from './visual-reinspection.ts';
import type { RecordRef } from './edge-percept-contract.ts';

export const VISUAL_SCENE_IFACE = 'visual-scene/1';
export const VISUAL_SCENE_V2_IFACE = 'visual-scene/2';
export const VISUAL_SCENE_LIMITS = Object.freeze({ maxAgeMs: 5000, maxObjects: 16, maxRecordBytes: 16384,
  maxClasses: 256, captureWindow: 256, maxRelationAgeMs: 1000, maxSpatialAgeMs: 1000, maxDepthSkewUs: 2000 });
export type VisualDetectorBinding = Readonly<{ classSet: string; modelSha256: string; preprocessSha256: string }>;
export type VisualRelationBinding = Readonly<{ method: 'hand-object-geometric/1'; modelSha256: string;
  recipeSha256: string; runtimeVersion: string }>;
export type VisualHandRelationConfig = Readonly<{ binding: VisualRelationBinding; maxAgeMs: number }>;
export type VisualSpatialBinding = Readonly<{ method: 'azure-kinect-surface/1'; calibrationSha256: string;
  recipeSha256: string; coordinateFrame: 'color-camera-mm' }>;
export type VisualSpatialEstimate = Readonly<{ point: Readonly<{ x: number; y: number; z: number }>;
  sourceRef: VisualObjectSourceRef; colorTimestampUs: number; depthTimestampUs: number;
  support: Readonly<{ valid: number; total: 25; spreadMm: number }> }>;
export type VisualSpatialConfig = Readonly<{ binding: VisualSpatialBinding; maxAgeMs: number }>;
type SceneConfig = Readonly<{ maxAgeMs: number;
  detector: (VisualDetectorBinding & Readonly<{ classLabels: readonly string[] }>) | null }>;
export type VisualSceneConfig = SceneConfig & (Readonly<{ version: typeof VISUAL_SCENE_IFACE }>
  | Readonly<{ version: typeof VISUAL_SCENE_V2_IFACE; objectMaxAgeMs: Readonly<{ category: number; position: number }>;
    handRelation?: VisualHandRelationConfig; spatial?: VisualSpatialConfig }>);
export type VisualSceneObject = Readonly<{ trackId: string | null; classIndex: number; score: number;
  box: Readonly<{ x: number; y: number; width: number; height: number }> }>;
export type VisualSceneObjects = Readonly<{ binding: VisualDetectorBinding; items: readonly VisualSceneObject[]; truncated: boolean }>;
/** References inherit the parent's body/session/source/epoch/clock/dimensions, never a different domain. */
export type VisualObjectSourceRef = Readonly<{ sampleSeq: number; t: number }>;
export type VisualSceneObjectV2 = Readonly<{ trackId: string; visibility: 'observed' | 'unknown';
  category: Readonly<{ classIndex: number; score: number; sourceRef: VisualObjectSourceRef }> | null;
  position: Readonly<{ box: VisualSceneObject['box']; sourceRef: VisualObjectSourceRef }> | null;
  relation?: Readonly<{ state: 'held' | 'not_held' | 'unknown'; sourceRef: VisualObjectSourceRef }> | null;
  spatial?: VisualSpatialEstimate | null }>;
export type VisualSceneObjectsV2 = Readonly<{ binding: VisualDetectorBinding; items: readonly VisualSceneObjectV2[]; truncated: boolean;
  relationBinding?: VisualRelationBinding; spatialBinding?: VisualSpatialBinding | null }>;
export const VISUAL_SCENE_REASONS = ['closed', 'asleep', 'not_ready', 'capture_gap', 'voice_busy', 'device_failed'] as const;
type Base = Readonly<RecordRef & { iface: typeof VISUAL_SCENE_IFACE | typeof VISUAL_SCENE_V2_IFACE; kind: 'scene_snapshot'; t: number; clock: string }>;
export type VisualSceneObserved = Readonly<Base & { status: 'observed'; why: null; frame: VisualFrame;
  features: VisualNeuralSample | null; lightReference: number | null }> &
  (Readonly<{ iface: typeof VISUAL_SCENE_IFACE; objects: VisualSceneObjects | null }>
  | Readonly<{ iface: typeof VISUAL_SCENE_V2_IFACE; objects: VisualSceneObjectsV2 | null }>);
export type VisualSceneRecord = VisualSceneObserved | Readonly<Base & { status: 'unavailable';
  why: typeof VISUAL_SCENE_REASONS[number]; frame: null; features: null; lightReference: null; objects: null }>;
/** A captured view, not a second persistent source. Cold observations have no live age proof. */
export type VisualSceneView = Readonly<{ status: 'current' | 'stale' | 'unavailable' | 'unknown';
  why: string | null; ageMs: number | null; observation: VisualSceneObserved | null; classLabels: readonly string[] | null;
  handRelation?: true; spatial?: true;
  earlierDetections?: readonly Readonly<{ category: string; ageMs: number; reinspection?: ReinspectionHint }>[];
  objectViews?: readonly Readonly<{ categoryStatus: 'current' | 'stale' | 'unknown'; categoryAgeMs: number | null;
    positionStatus: 'current' | 'stale' | 'unknown'; positionAgeMs: number | null; trackHint: string;
    relationStatus?: 'current' | 'stale' | 'unknown'; relationAgeMs?: number | null;
    spatialStatus?: 'current' | 'stale' | 'unknown'; spatialAgeMs?: number | null }>[] }>;
const CODE = 'VISUAL_SCENE';
function digest(value: unknown): string {
  if (typeof value !== 'string' || !/^[0-9a-f]{64}$/.test(value)) fail(CODE);
  return value;
}
function binding(value: unknown): VisualDetectorBinding {
  const r = closedRecord(value, ['classSet', 'modelSha256', 'preprocessSha256'], [], CODE);
  return Object.freeze({ classSet: label(r.classSet, 128, CODE), modelSha256: digest(r.modelSha256),
    preprocessSha256: digest(r.preprocessSha256) });
}
function relationBinding(value: unknown): VisualRelationBinding {
  const r = closedRecord(value, ['method', 'modelSha256', 'recipeSha256', 'runtimeVersion'], [], CODE);
  return Object.freeze({ method: oneOf(r.method, ['hand-object-geometric/1'] as const, CODE),
    modelSha256: digest(r.modelSha256), recipeSha256: digest(r.recipeSha256), runtimeVersion: label(r.runtimeVersion, 64, CODE) });
}
function spatialBinding(value: unknown): VisualSpatialBinding {
  const r = closedRecord(value, ['method', 'calibrationSha256', 'recipeSha256', 'coordinateFrame'], [], CODE);
  return Object.freeze({ method: oneOf(r.method, ['azure-kinect-surface/1'] as const, CODE),
    calibrationSha256: digest(r.calibrationSha256), recipeSha256: digest(r.recipeSha256),
    coordinateFrame: oneOf(r.coordinateFrame, ['color-camera-mm'] as const, CODE) });
}
export function captureVisualSceneConfig(value: unknown): VisualSceneConfig {
  const r = closedRecord(value, ['version', 'maxAgeMs', 'detector'], ['objectMaxAgeMs', 'handRelation', 'spatial'], CODE);
  if (r.version !== VISUAL_SCENE_IFACE && r.version !== VISUAL_SCENE_V2_IFACE) fail(CODE);
  if (r.version === VISUAL_SCENE_IFACE && (Object.hasOwn(r, 'objectMaxAgeMs') || Object.hasOwn(r, 'handRelation') || Object.hasOwn(r, 'spatial'))) fail(CODE);
  let detector: VisualSceneConfig['detector'] = null;
  if (r.detector !== null) {
    const d = closedRecord(r.detector, ['classSet', 'modelSha256', 'preprocessSha256', 'classLabels'], [], CODE);
    const classLabels = closedArray(d.classLabels, VISUAL_SCENE_LIMITS.maxClasses, v => label(v, 64, CODE), CODE);
    if (classLabels.length === 0 || new Set(classLabels).size !== classLabels.length) fail(CODE);
    detector = Object.freeze({ ...binding({ classSet: d.classSet, modelSha256: d.modelSha256,
      preprocessSha256: d.preprocessSha256 }), classLabels });
  }
  const maxAgeMs = finite(r.maxAgeMs, 1, VISUAL_SCENE_LIMITS.maxAgeMs, CODE);
  if (r.version === VISUAL_SCENE_IFACE) return Object.freeze({ version: VISUAL_SCENE_IFACE, maxAgeMs, detector });
  const ages = closedRecord(r.objectMaxAgeMs, ['category', 'position'], [], CODE);
  let handRelation: VisualHandRelationConfig | undefined;
  if (Object.hasOwn(r, 'handRelation')) {
    if (detector === null) fail(CODE);
    const h = closedRecord(r.handRelation, ['binding', 'maxAgeMs'], [], CODE);
    handRelation = Object.freeze({ binding: relationBinding(h.binding),
      maxAgeMs: finite(h.maxAgeMs, 1, VISUAL_SCENE_LIMITS.maxRelationAgeMs, CODE) });
  }
  let spatial: VisualSpatialConfig | undefined;
  if (Object.hasOwn(r, 'spatial')) {
    if (detector === null) fail(CODE);
    const p = closedRecord(r.spatial, ['binding', 'maxAgeMs'], [], CODE);
    spatial = Object.freeze({ binding: spatialBinding(p.binding),
      maxAgeMs: finite(p.maxAgeMs, 1, VISUAL_SCENE_LIMITS.maxSpatialAgeMs, CODE) });
  }
  return Object.freeze({ version: VISUAL_SCENE_V2_IFACE, maxAgeMs, detector, objectMaxAgeMs: Object.freeze({
    category: finite(ages.category, 1, VISUAL_SCENE_LIMITS.maxAgeMs, CODE),
    position: finite(ages.position, 1, VISUAL_SCENE_LIMITS.maxAgeMs, CODE) }),
    ...(handRelation === undefined ? {} : { handRelation }), ...(spatial === undefined ? {} : { spatial }) });
}
function frame(value: unknown): VisualFrame {
  const r = closedRecord(value, ['source', 'sourceEpoch', 'sampleSeq', 't', 'clock', 'width', 'height'], [], CODE);
  return Object.freeze({ source: oneOf(r.source, ['camera', 'synthetic'] as const, CODE), sourceEpoch: label(r.sourceEpoch, 128, CODE),
    sampleSeq: integer(r.sampleSeq), t: finite(r.t, 0, Number.MAX_SAFE_INTEGER, CODE), clock: label(r.clock, 64, CODE),
    width: integer(r.width, 1, 16384, CODE), height: integer(r.height, 1, 16384, CODE) });
}
function objects(value: unknown): VisualSceneObjects {
  const r = closedRecord(value, ['binding', 'items', 'truncated'], [], CODE);
  const items = closedArray(r.items, VISUAL_SCENE_LIMITS.maxObjects, value => {
    const v = closedRecord(value, ['trackId', 'classIndex', 'score', 'box'], [], CODE);
    const b = closedRecord(v.box, ['x', 'y', 'width', 'height'], [], CODE);
    const box = Object.freeze({ x: probability(b.x), y: probability(b.y),
      width: finite(b.width, Number.MIN_VALUE, 1, CODE), height: finite(b.height, Number.MIN_VALUE, 1, CODE) });
    if (box.x + box.width > 1 || box.y + box.height > 1) fail(CODE);
    return Object.freeze({ trackId: v.trackId === null ? null : label(v.trackId, 64, CODE),
      classIndex: integer(v.classIndex, 0, VISUAL_SCENE_LIMITS.maxClasses - 1, CODE), score: probability(v.score), box });
  }, CODE);
  const tracks = items.flatMap(item => item.trackId === null ? [] : [item.trackId]);
  if (new Set(tracks).size !== tracks.length) fail(CODE);
  return Object.freeze({ binding: binding(r.binding), items, truncated: bool(r.truncated, CODE) });
}
function objectsV2(value: unknown, f: VisualFrame): VisualSceneObjectsV2 {
  const times = new Map<number, number>([[f.sampleSeq, f.t]]);
  function source(value: unknown): VisualObjectSourceRef {
    const r = closedRecord(value, ['sampleSeq', 't'], [], CODE);
    const sampleSeq = integer(r.sampleSeq, 0, f.sampleSeq, CODE), t = finite(r.t, 0, f.t, CODE);
    if (times.has(sampleSeq) && times.get(sampleSeq) !== t) fail('VISUAL_SCENE_SOURCE_REF');
    times.set(sampleSeq, t);
    return Object.freeze({ sampleSeq, t });
  }
  const r = closedRecord(value, ['binding', 'items', 'truncated'], ['relationBinding', 'spatialBinding'], CODE);
  const hasRelation = Object.hasOwn(r, 'relationBinding');
  const relation = hasRelation ? relationBinding(r.relationBinding) : undefined;
  const hasSpatial = Object.hasOwn(r, 'spatialBinding');
  const spatial = hasSpatial ? r.spatialBinding === null ? null : spatialBinding(r.spatialBinding) : undefined;
  const items = closedArray(r.items, VISUAL_SCENE_LIMITS.maxObjects, value => {
    const v = closedRecord(value, ['trackId', 'visibility', 'category', 'position'], ['relation', 'spatial'], CODE);
    if (Object.hasOwn(v, 'relation') !== hasRelation) fail('VISUAL_SCENE_RELATION');
    if (Object.hasOwn(v, 'spatial') !== hasSpatial) fail('VISUAL_SCENE_SPATIAL');
    const c = v.category === null ? null : closedRecord(v.category, ['classIndex', 'score', 'sourceRef'], [], CODE);
    const p = v.position === null ? null : closedRecord(v.position, ['box', 'sourceRef'], [], CODE);
    const b = p === null ? null : closedRecord(p.box, ['x', 'y', 'width', 'height'], [], CODE);
    const box = b === null ? null : Object.freeze({ x: probability(b.x), y: probability(b.y),
      width: finite(b.width, Number.MIN_VALUE, 1, CODE), height: finite(b.height, Number.MIN_VALUE, 1, CODE) });
    if (box !== null && (box.x + box.width > 1 || box.y + box.height > 1)) fail(CODE);
    const position = p === null ? null : Object.freeze({ box: box!, sourceRef: source(p.sourceRef) });
    const visibility = oneOf(v.visibility, ['observed', 'unknown'] as const, CODE);
    if (visibility === 'observed' && (position === null || position.sourceRef.sampleSeq !== f.sampleSeq)) fail('VISUAL_SCENE_VISIBILITY');
    return Object.freeze({ trackId: label(v.trackId, 64, CODE), visibility, position,
      category: c === null ? null : Object.freeze({ classIndex: integer(c.classIndex, 0, VISUAL_SCENE_LIMITS.maxClasses - 1, CODE),
        score: probability(c.score), sourceRef: source(c.sourceRef) }),
      ...(hasSpatial ? { spatial: v.spatial === null ? null : (() => {
        if (spatial == null || visibility !== 'observed' || position === null) fail('VISUAL_SCENE_SPATIAL');
        const q = closedRecord(v.spatial, ['point', 'sourceRef', 'colorTimestampUs', 'depthTimestampUs', 'support'], [], CODE);
        const ref = source(q.sourceRef), point = closedRecord(q.point, ['x', 'y', 'z'], [], CODE);
        if (ref.sampleSeq !== f.sampleSeq || ref.t !== f.t || position.sourceRef.sampleSeq !== ref.sampleSeq
            || position.sourceRef.t !== ref.t) fail('VISUAL_SCENE_SPATIAL_SOURCE');
        const colorTimestampUs = integer(q.colorTimestampUs, 1), depthTimestampUs = integer(q.depthTimestampUs, 1);
        if (Math.abs(colorTimestampUs - depthTimestampUs) > VISUAL_SCENE_LIMITS.maxDepthSkewUs) fail('VISUAL_SCENE_SPATIAL_TIME');
        const support = closedRecord(q.support, ['valid', 'total', 'spreadMm'], [], CODE);
        const z = finite(point.z, Number.MIN_VALUE, 100000, CODE);
        // The representative is the sample nearest the median. Its distance from the median is at most
        // half the spread, so the producer's 8% of median bound implies spread <= z/12 above 40 mm.
        // Both transmitted lengths are rounded to 0.001 mm.
        const spreadMm = finite(support.spreadMm, 0, Math.max(40, z / 12) + .001, CODE);
        return Object.freeze({ point: Object.freeze({ x: finite(point.x, -100000, 100000, CODE),
          y: finite(point.y, -100000, 100000, CODE), z }), sourceRef: ref,
          colorTimestampUs, depthTimestampUs, support: Object.freeze({ valid: integer(support.valid, 18, 25, CODE),
            total: integer(support.total, 25, 25, CODE) as 25, spreadMm }) });
      })() } : {}),
      ...(hasRelation ? { relation: v.relation === null ? null : (() => {
        const h = closedRecord(v.relation, ['state', 'sourceRef'], [], CODE);
        return Object.freeze({ state: oneOf(h.state, ['held', 'not_held', 'unknown'] as const, CODE), sourceRef: source(h.sourceRef) });
      })() } : {}) });
  }, CODE);
  if (new Set(items.map(item => item.trackId)).size !== items.length) fail(CODE);
  return Object.freeze({ binding: binding(r.binding), items, truncated: bool(r.truncated, CODE),
    ...(relation === undefined ? {} : { relationBinding: relation }),
    ...(spatial === undefined ? {} : { spatialBinding: spatial }) });
}
/** Unmatched optional relation evidence cannot establish time or a held/released claim. */
export function visualSceneRelationBound(record: VisualSceneRecord, config: VisualSceneConfig): boolean {
  if (record.iface !== VISUAL_SCENE_V2_IFACE || config.version !== VISUAL_SCENE_V2_IFACE || record.objects === null) return false;
  const expected = config.handRelation?.binding, actual = record.objects.relationBinding;
  return expected !== undefined && actual !== undefined && expected.method === actual.method
    && expected.modelSha256 === actual.modelSha256 && expected.recipeSha256 === actual.recipeSha256
    && expected.runtimeVersion === actual.runtimeVersion;
}
/** Only the explicitly admitted calibration and recipe can expose camera-frame depth. */
export function visualSceneSpatialBound(record: VisualSceneRecord, config: VisualSceneConfig): boolean {
  if (record.iface !== VISUAL_SCENE_V2_IFACE || config.version !== VISUAL_SCENE_V2_IFACE || record.objects === null) return false;
  const expected = config.spatial?.binding, actual = record.objects.spatialBinding;
  return expected !== undefined && actual != null && expected.method === actual.method
    && expected.calibrationSha256 === actual.calibrationSha256 && expected.recipeSha256 === actual.recipeSha256
    && expected.coordinateFrame === actual.coordinateFrame;
}
export function decodeVisualSceneRecord(value: unknown): VisualSceneRecord {
  const r = closedRecord(value, ['iface', 'kind', 'body_id', 'session', 'seq', 't', 'clock', 'status', 'why',
    'frame', 'features', 'lightReference', 'objects'], [], CODE);
  if (r.iface !== VISUAL_SCENE_IFACE && r.iface !== VISUAL_SCENE_V2_IFACE || r.kind !== 'scene_snapshot') fail(CODE);
  const base: Base = Object.freeze({ iface: r.iface, kind: 'scene_snapshot', body_id: label(r.body_id, 128, CODE),
    session: label(r.session, 128, CODE), seq: integer(r.seq), t: finite(r.t, 0, Number.MAX_SAFE_INTEGER, CODE), clock: label(r.clock, 64, CODE) });
  let result: VisualSceneRecord;
  if (r.status === 'unavailable') {
    if (r.frame !== null || r.features !== null || r.objects !== null || r.lightReference !== null) fail(CODE);
    result = Object.freeze({ ...base, status: 'unavailable', why: oneOf(r.why, VISUAL_SCENE_REASONS, CODE),
      frame: null, features: null, objects: null, lightReference: null });
  } else {
    if (r.status !== 'observed' || r.why !== null) fail(CODE);
    const f = frame(r.frame), features = r.features === null ? null : captureVisualNeuralSample(r.features);
    const lightReference = r.lightReference === null ? null : finite(r.lightReference, Number.MIN_VALUE, Number.MAX_VALUE, CODE);
    if (f.clock !== base.clock || f.t > base.t) fail('VISUAL_SCENE_TIME');
    if (features !== null) {
      if (features.sourceEpoch !== f.sourceEpoch || features.sampleSeq !== f.sampleSeq) fail('VISUAL_SCENE_FRAME_BINDING');
      // This stream observes a panorama, not an executed foveal crop or gaze action.
      if ([3, 9, 10, 11].some(i => features.known[i]) || features.known[1] && lightReference === null) fail('VISUAL_SCENE_FEATURES');
    }
    const observed = { ...base, status: 'observed' as const, why: null, frame: f, features, lightReference };
    result = r.iface === VISUAL_SCENE_IFACE
      ? Object.freeze({ ...observed, iface: VISUAL_SCENE_IFACE, objects: r.objects === null ? null : objects(r.objects) })
      : Object.freeze({ ...observed, iface: VISUAL_SCENE_V2_IFACE, objects: r.objects === null ? null : objectsV2(r.objects, f) });
  }
  if (Buffer.byteLength(JSON.stringify(result)) > VISUAL_SCENE_LIMITS.maxRecordBytes) fail('VISUAL_SCENE_BYTES');
  return result;
}
export function assertVisualSceneBinding(record: VisualSceneRecord, config: VisualSceneConfig): void {
  if (record.iface !== config.version) fail('VISUAL_SCENE_VERSION');
  if (record.objects === null) return;
  const d = config.detector, b = record.objects.binding;
  if (d === null || b.classSet !== d.classSet || b.modelSha256 !== d.modelSha256 || b.preprocessSha256 !== d.preprocessSha256
    || (record.iface === VISUAL_SCENE_IFACE ? record.objects.items.some(item => item.classIndex >= d.classLabels.length)
      : record.objects.items.some(item => item.category !== null && item.category.classIndex >= d.classLabels.length)))
    fail('VISUAL_SCENE_DETECTOR_BINDING');
}
