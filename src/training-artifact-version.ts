import { createHash } from 'node:crypto';
import { copyJson } from './wf1-json.ts';
import { inspectTrainingActivationAdmission } from './training-activation-admission.ts';
import type { MemoryStore } from './store.ts';
import type { TrainingJournal } from './training-journal.ts';

export const OFFICIAL_TRAINING_BASE = 'Gemma-4-26B-A4B-NVFP4';
export const LEGACY_O3_NEMOTRON_BASE = 'NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4';
const LIMIT = 128;
type Binding = Readonly<{ baseDigest: string; layoutDigest: string }>;
export type TrainingArtifactVersion = Binding & Readonly<{
  plasticSnapshotDigest: string; adapterDigest: string | null;
}>;
export type PlasticSnapshot = Binding & Readonly<{
  digest: string; weightsDigest: string;
  parentSnapshotDigest: string | null; absorbedAdapterDigest: string | null;
}>;
export type TrainingAdapterSnapshot = Binding & Readonly<{
  digest: string; weightsDigest: string;
  plasticSnapshotDigest: string; parentAdapterDigest: string | null;
}>;
export type TrainingComponent = Readonly<{
  kind: 'BASE' | 'LAYOUT' | 'SNAPSHOT' | 'ADAPTER'; digest: string;
}>;
export type TrainingVersionRequest = Readonly<{
  executionMode: 'SYNTHETIC_FIXTURE';
  baseline: Binding & Readonly<{ modelId: typeof OFFICIAL_TRAINING_BASE; initialSnapshotDigest: string }>;
  operation: 'ACTIVATE' | 'ROLLBACK';
  target: TrainingArtifactVersion;
  current: TrainingArtifactVersion | null;
  snapshots: readonly PlasticSnapshot[];
  adapters: readonly TrainingAdapterSnapshot[];
  revocations: readonly TrainingComponent[] | null;
}>;
type VersionCode = 'INVALID_REQUEST' | 'BASELINE_UNSUPPORTED' | 'VERSION_BINDING_MISMATCH' |
  'COMPONENT_BINDING_MISMATCH' | 'COMPONENT_DIGEST_MISMATCH' | 'DUPLICATE_COMPONENT' |
  'ROOT_SNAPSHOT_MISMATCH' | 'SNAPSHOT_PARENT_MISMATCH' | 'ADAPTER_PARENT_MISMATCH' |
  'ADAPTER_SNAPSHOT_MISMATCH' | 'LINEAGE_CYCLE' | 'LINEAGE_INCOMPLETE' |
  'COMPONENT_REVOKED' | 'REVOCATIONS_UNCONFIRMED' | 'CURRENT_VERSION_UNCONFIRMED' |
  'ROLLBACK_NOT_ANCESTOR' | 'NO_VERSION_CHANGE' | 'TRUSTED_VERSION_BINDINGS_REQUIRED';
export type TrainingVersionInspection = Readonly<{
  review: 'REJECTED' | 'UNCONFIRMED' | 'REVIEWABLE_DECLARATIONS';
  admission: 'REJECTED' | 'UNCONFIRMED';
  code: VersionCode;
  assurance: 'NOT_AUTHENTICATED'; activation: 'NOT_PERFORMED'; weights: 'NOT_VERIFIED';
  versionDigest: string | null;
  revokedClosure: readonly TrainingComponent[];
}>;
class VersionError extends Error {
  readonly code: VersionCode;
  constructor(code: VersionCode) { super(code); this.code = code; }
}
function fail(code: VersionCode): never { throw new VersionError(code); }
function digest(value: string): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) fail('INVALID_REQUEST');
  return value;
}
const nullableDigest = (value: string | null): string | null => value === null ? null : digest(value);
const hash = (tuple: readonly unknown[]): string => createHash('sha256').update(JSON.stringify(tuple)).digest('hex');
const sameBinding = (a: Binding, b: Binding): boolean => a.baseDigest === b.baseDigest && a.layoutDigest === b.layoutDigest;
const binding = (value: Binding): Binding => ({ baseDigest: digest(value.baseDigest), layoutDigest: digest(value.layoutDigest) });
function version(value: TrainingArtifactVersion): TrainingArtifactVersion {
  return { ...binding(value), plasticSnapshotDigest: digest(value.plasticSnapshotDigest), adapterDigest: nullableDigest(value.adapterDigest) };
}
/** Digests commit to metadata AND weight digests; they do not verify any weight bytes. */
export function plasticSnapshotDigest(value: Omit<PlasticSnapshot, 'digest'>): string {
  value = copyJson(value) as unknown as Omit<PlasticSnapshot, 'digest'>;
  const b = binding(value);
  return hash(['synthetic-plastic-snapshot', 1, b.baseDigest, b.layoutDigest, digest(value.weightsDigest),
    nullableDigest(value.parentSnapshotDigest), nullableDigest(value.absorbedAdapterDigest)]);
}
export function trainingAdapterSnapshotDigest(value: Omit<TrainingAdapterSnapshot, 'digest'>): string {
  value = copyJson(value) as unknown as Omit<TrainingAdapterSnapshot, 'digest'>;
  const b = binding(value);
  return hash(['synthetic-training-adapter', 1, b.baseDigest, b.layoutDigest, digest(value.weightsDigest),
    digest(value.plasticSnapshotDigest), nullableDigest(value.parentAdapterDigest)]);
}
function versionDigestForModel(value: TrainingArtifactVersion, modelId: string): string {
  const v = version(copyJson(value) as unknown as TrainingArtifactVersion);
  return hash(['synthetic-training-artifact-version', 1, modelId,
    v.baseDigest, v.layoutDigest, v.plasticSnapshotDigest, v.adapterDigest]);
}
export function trainingArtifactVersionDigest(value: TrainingArtifactVersion): string {
  return versionDigestForModel(value, OFFICIAL_TRAINING_BASE);
}
/** Read the original digest of an explicitly identified historical Nemotron envelope. */
export function historicalNemotronVersionDigest(value: TrainingArtifactVersion): string {
  return versionDigestForModel(value, LEGACY_O3_NEMOTRON_BASE);
}
function copyRequest(input: TrainingVersionRequest): TrainingVersionRequest {
  // No caller property or array method is read until a bounded data-only copy exists.
  input = copyJson(input) as unknown as TrainingVersionRequest;
  if (input.executionMode !== 'SYNTHETIC_FIXTURE' || !['ACTIVATE', 'ROLLBACK'].includes(input.operation)) fail('INVALID_REQUEST');
  if (input.baseline.modelId !== OFFICIAL_TRAINING_BASE) fail('BASELINE_UNSUPPORTED');
  if (!Array.isArray(input.snapshots) || !Array.isArray(input.adapters) ||
      input.snapshots.length > LIMIT || input.adapters.length > LIMIT ||
      (input.revocations !== null && (!Array.isArray(input.revocations) || input.revocations.length > LIMIT * 2))) fail('INVALID_REQUEST');
  return {
    executionMode: 'SYNTHETIC_FIXTURE', operation: input.operation,
    baseline: { ...binding(input.baseline), modelId: OFFICIAL_TRAINING_BASE, initialSnapshotDigest: digest(input.baseline.initialSnapshotDigest) },
    target: version(input.target), current: input.current === null ? null : version(input.current),
    snapshots: input.snapshots.map(s => ({ ...binding(s), digest: digest(s.digest), weightsDigest: digest(s.weightsDigest),
      parentSnapshotDigest: nullableDigest(s.parentSnapshotDigest), absorbedAdapterDigest: nullableDigest(s.absorbedAdapterDigest) })),
    adapters: input.adapters.map(a => ({ ...binding(a), digest: digest(a.digest), weightsDigest: digest(a.weightsDigest),
      plasticSnapshotDigest: digest(a.plasticSnapshotDigest), parentAdapterDigest: nullableDigest(a.parentAdapterDigest) })),
    revocations: input.revocations === null ? null : input.revocations.map(c => {
      if (!['BASE', 'LAYOUT', 'SNAPSHOT', 'ADAPTER'].includes(c.kind)) fail('INVALID_REQUEST');
      return { kind: c.kind, digest: digest(c.digest) };
    }),
  };
}
const key = (kind: TrainingComponent['kind'], value: string): string => kind + ':' + value;
const versionKeys = (v: TrainingArtifactVersion): string[] => [key('BASE', v.baseDigest), key('LAYOUT', v.layoutDigest),
  key('SNAPSHOT', v.plasticSnapshotDigest), ...(v.adapterDigest === null ? [] : [key('ADAPTER', v.adapterDigest)])];
function reachable(edges: Map<string, string[]>, roots: readonly string[]): Set<string> {
  const found = new Set<string>(), queue = [...roots];
  for (let i = 0; i < queue.length; i++) {
    const next = queue[i]!;
    if (found.has(next)) continue;
    found.add(next); queue.push(...(edges.get(next) ?? []));
  }
  return found;
}
function report(review: TrainingVersionInspection['review'], code: VersionCode, versionDigest: string | null,
  affected: Set<string> = new Set()): TrainingVersionInspection {
  const revokedClosure = [...affected].sort().map(k => {
    const [kind, value] = k.split(':');
    return Object.freeze({ kind: kind as TrainingComponent['kind'], digest: value! });
  });
  return Object.freeze({ review, admission: review === 'REJECTED' ? 'REJECTED' : 'UNCONFIRMED', code,
    assurance: 'NOT_AUTHENTICATED', activation: 'NOT_PERFORMED', weights: 'NOT_VERIFIED',
    versionDigest, revokedClosure: Object.freeze(revokedClosure) });
}
/** Pure bounded declaration analysis. No I/O, registry, activation, rollback or unlearning effects. */
export function inspectTrainingArtifactVersion(input: TrainingVersionRequest): TrainingVersionInspection {
  let unitDigest: string | null = null;
  try {
    const r = copyRequest(input);
    unitDigest = trainingArtifactVersionDigest(r.target);
    if (!sameBinding(r.target, r.baseline) || (r.current && !sameBinding(r.current, r.baseline))) fail('VERSION_BINDING_MISMATCH');
    const snapshots = new Map<string, PlasticSnapshot>(), adapters = new Map<string, TrainingAdapterSnapshot>();
    const edges = new Map<string, string[]>([[key('BASE', r.baseline.baseDigest), []], [key('LAYOUT', r.baseline.layoutDigest), []]]);
    for (const s of r.snapshots) {
      if (!sameBinding(s, r.baseline)) fail('COMPONENT_BINDING_MISMATCH');
      if (plasticSnapshotDigest(s) !== s.digest) fail('COMPONENT_DIGEST_MISMATCH');
      if (snapshots.has(s.digest)) fail('DUPLICATE_COMPONENT');
      snapshots.set(s.digest, s);
      if (s.parentSnapshotDigest === null) {
        if (s.absorbedAdapterDigest !== null || s.digest !== r.baseline.initialSnapshotDigest) fail('ROOT_SNAPSHOT_MISMATCH');
      } else if (s.absorbedAdapterDigest === null) fail('SNAPSHOT_PARENT_MISMATCH');
      edges.set(key('SNAPSHOT', s.digest), [key('BASE', s.baseDigest), key('LAYOUT', s.layoutDigest),
        ...(s.parentSnapshotDigest === null ? [] : [key('SNAPSHOT', s.parentSnapshotDigest)]),
        ...(s.absorbedAdapterDigest === null ? [] : [key('ADAPTER', s.absorbedAdapterDigest)])]);
    }
    for (const a of r.adapters) {
      if (!sameBinding(a, r.baseline)) fail('COMPONENT_BINDING_MISMATCH');
      if (trainingAdapterSnapshotDigest(a) !== a.digest) fail('COMPONENT_DIGEST_MISMATCH');
      if (adapters.has(a.digest)) fail('DUPLICATE_COMPONENT');
      adapters.set(a.digest, a);
      edges.set(key('ADAPTER', a.digest), [key('BASE', a.baseDigest), key('LAYOUT', a.layoutDigest), key('SNAPSHOT', a.plasticSnapshotDigest),
        ...(a.parentAdapterDigest === null ? [] : [key('ADAPTER', a.parentAdapterDigest)])]);
    }
    for (const s of snapshots.values()) {
      const absorbed = s.absorbedAdapterDigest === null ? undefined : adapters.get(s.absorbedAdapterDigest);
      if (absorbed && absorbed.plasticSnapshotDigest !== s.parentSnapshotDigest) fail('SNAPSHOT_PARENT_MISMATCH');
    }
    for (const a of adapters.values()) {
      const parent = a.parentAdapterDigest === null ? undefined : adapters.get(a.parentAdapterDigest);
      if (parent && parent.plasticSnapshotDigest !== a.plasticSnapshotDigest) fail('ADAPTER_PARENT_MISMATCH');
    }
    for (const v of [r.target, ...(r.current ? [r.current] : [])]) {
      const adapter = v.adapterDigest === null ? undefined : adapters.get(v.adapterDigest);
      if (adapter && adapter.plasticSnapshotDigest !== v.plasticSnapshotDigest) fail('ADAPTER_SNAPSHOT_MISMATCH');
    }
    const done = new Set<string>(), visiting = new Set<string>();
    function visit(k: string): void {
      if (visiting.has(k)) fail('LINEAGE_CYCLE');
      if (done.has(k)) return;
      visiting.add(k);
      for (const dependency of edges.get(k) ?? []) visit(dependency);
      visiting.delete(k); done.add(k);
    }
    for (const k of edges.keys()) visit(k);
    const dependents = new Map<string, string[]>();
    for (const [child, dependencies] of edges) for (const parent of dependencies) {
      const children = dependents.get(parent) ?? []; children.push(child); dependents.set(parent, children);
    }
    const affected = reachable(dependents, (r.revocations ?? []).map(c => key(c.kind, c.digest)));
    const finish = (review: TrainingVersionInspection['review'], code: VersionCode) => report(review, code, unitDigest, affected);
    const targetKeys = versionKeys(r.target);
    if (targetKeys.some(k => affected.has(k))) return finish('REJECTED', 'COMPONENT_REVOKED');
    // A known revoked dependency still rejects if other declarations are missing.
    const required = [...edges.values()].flat().concat(targetKeys, key('SNAPSHOT', r.baseline.initialSnapshotDigest),
      ...(r.current ? versionKeys(r.current) : []));
    if (required.some(k => !edges.has(k))) return finish('UNCONFIRMED', 'LINEAGE_INCOMPLETE');
    if (r.revocations === null) return finish('UNCONFIRMED', 'REVOCATIONS_UNCONFIRMED');
    if (r.current && trainingArtifactVersionDigest(r.current) === unitDigest) return finish('REJECTED', 'NO_VERSION_CHANGE');
    if (r.operation === 'ROLLBACK') {
      if (!r.current) return finish('UNCONFIRMED', 'CURRENT_VERSION_UNCONFIRMED');
      const ancestors = reachable(edges, versionKeys(r.current));
      if (!ancestors.has(key('SNAPSHOT', r.target.plasticSnapshotDigest)) ||
          (r.target.adapterDigest !== null && !ancestors.has(key('ADAPTER', r.target.adapterDigest))))
        return finish('REJECTED', 'ROLLBACK_NOT_ANCESTOR');
    }
    return finish('REVIEWABLE_DECLARATIONS', 'TRUSTED_VERSION_BINDINGS_REQUIRED');
  } catch (error) {
    return report('REJECTED', error instanceof VersionError ? error.code : 'INVALID_REQUEST', unitDigest);
  }
}

type AdmissionRequest = Parameters<typeof inspectTrainingActivationAdmission>[2];
type AdmissionResult = ReturnType<typeof inspectTrainingActivationAdmission>;
type VersionAdmissionResult = Omit<AdmissionResult, 'code'> & Readonly<{
  code: AdmissionResult['code'] | VersionCode | 'VERSION_MANIFEST_MISMATCH' | 'ACTIVATION_ONLY';
}>;
function admissionIssue(review: 'REJECTED' | 'UNCONFIRMED', code: VersionAdmissionResult['code']): VersionAdmissionResult {
  return Object.freeze({ review, admission: review === 'REJECTED' ? 'REJECTED' : 'UNCONFIRMED', code,
    assurance: 'NOT_AUTHENTICATED', activation: 'NOT_PERFORMED' });
}
/** Adds a required version comparison for opt-in callers; never weakens or replaces the old inspector. */
export function inspectVersionedTrainingActivationAdmission(store: MemoryStore, journal: TrainingJournal,
  input: AdmissionRequest, versionInput: TrainingVersionRequest): VersionAdmissionResult {
  let request: AdmissionRequest, manifestDigest: string, operation: TrainingVersionRequest['operation'];
  let checked: TrainingVersionInspection;
  try {
    // Both comparisons consume the same detached envelope; reject executable input without invoking it.
    const copied = copyJson({ request: input, version: versionInput }) as unknown as {
      request: AdmissionRequest; version: TrainingVersionRequest;
    };
    request = copied.request;
    manifestDigest = digest(request.candidate.manifest.sha256); operation = copied.version.operation;
    checked = inspectTrainingArtifactVersion(copied.version);
  } catch { return admissionIssue('REJECTED', 'INVALID_REQUEST'); }
  const legacy = inspectTrainingActivationAdmission(store, journal, request);
  if (legacy.review === 'REJECTED') return legacy;
  if (operation !== 'ACTIVATE') return admissionIssue('REJECTED', 'ACTIVATION_ONLY');
  if (checked.review === 'REJECTED') return admissionIssue('REJECTED', checked.code);
  if (checked.versionDigest !== manifestDigest) return admissionIssue('REJECTED', 'VERSION_MANIFEST_MISMATCH');
  if (legacy.review === 'UNCONFIRMED') return legacy;
  if (checked.review === 'UNCONFIRMED') return admissionIssue('UNCONFIRMED', checked.code);
  return legacy;
}
