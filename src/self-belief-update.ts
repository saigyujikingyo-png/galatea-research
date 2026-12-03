/** Finite, source-family-discounted support for an explicitly bound empirical self attribute.
 * This is an uncalibrated evidence model, not identity authentication or factual verification.
 * Recompute from the currently readable evidence; a previous posterior is never an input. */
import type { SourceRef } from './contracts.ts';
import { canonical, frozenCopy } from './curation-types.ts';
import { SCENE_LIMITS } from './scene.ts';
import type { ConceptRef, SceneValue } from './scene.ts';

export type SelfBeliefValue = Extract<SceneValue, { kind: 'text' | 'number' | 'concept' }>;
export type SelfBeliefRoot = Readonly<{ ref: Readonly<SourceRef>; occurredAt: number | null; recordedAt: number }>;
export type SelfBeliefObservation = Readonly<{
  // Full memory closure is for correlation only. The nonempty supporting subset
  // names the original roots of this value claim and alone determines its age.
  memoryRef: Readonly<SourceRef>; rootEventRefs: readonly Readonly<SourceRef>[];
  supportingRootEventRefs: readonly Readonly<SourceRef>[];
  value: Readonly<SelfBeliefValue> | Readonly<Extract<SceneValue, { kind: 'unknown' }>>;
  validFrom: number | null; validTo: number | null;
}>;
export type SelfBeliefInput = Readonly<{
  coreId: string; attributeRef: Readonly<ConceptRef>; domain: readonly Readonly<SelfBeliefValue>[];
  asOf: number; halfLifeMs: number; roots: readonly SelfBeliefRoot[];
  observations: readonly SelfBeliefObservation[];
}>;
export type SelfBeliefResult = Readonly<{
  semantics: 'DERIVED_UNCALIBRATED_SELF_BELIEF'; coreId: string; attributeRef: Readonly<ConceptRef>;
  asOf: number; halfLifeMs: number; priorPerValue: 0.5;
  status: 'UNKNOWN' | 'TENTATIVE' | 'CONFLICT' | 'SUPPORTED';
  candidates: readonly Readonly<{ value: Readonly<SelfBeliefValue>; support: number; alpha: number; probability: number }>[];
  effectiveMass: number; conflict: number | null;
  groups: readonly Readonly<{
    roots: readonly Readonly<{ ref: Readonly<SourceRef>; at: number; timeBasis: 'occurredAt' | 'recordedAt' }>[];
    memoryRefs: readonly Readonly<SourceRef>[]; values: readonly Readonly<SelfBeliefValue>[];
    contributions: readonly Readonly<{
      value: Readonly<SelfBeliefValue>;
      roots: readonly Readonly<{ ref: Readonly<SourceRef>; at: number; timeBasis: 'occurredAt' | 'recordedAt' }>[];
      eventAt: number; decay: number; support: number;
    }>[];
    // Latest actual claim time (diagnostic); weight is the sum of aged contributions.
    eventAt: number; weight: number;
  }>[];
  sourceRefs: readonly Readonly<SourceRef>[];
}>;

const fail = (code: string): never => { throw new Error('SELF_BELIEF_' + code); };
function check(ok: unknown, code: string): asserts ok { if (!ok) fail(code); }
const refKey = (ref: Readonly<SourceRef>) => canonical(ref);
const compare = (a: string, b: string) => a < b ? -1 : a > b ? 1 : 0;
function text(value: unknown, maximum = 128): asserts value is string {
  check(typeof value === 'string' && value.length > 0 && value.length <= maximum && !value.includes('\0'), 'TEXT');
}
function time(value: unknown): asserts value is number {
  check(typeof value === 'number' && Number.isSafeInteger(value) && value >= 0, 'TIME');
}
function ref(value: Readonly<SourceRef>): void { text(value.id); time(value.revision); check(value.revision >= 1, 'REF'); }
function concept(value: Readonly<ConceptRef>): void { ref(value); text(value.namespace); }
function valueKey(value: Readonly<SelfBeliefValue>): string {
  if (value.kind === 'text') text(value.text, 2048);
  else if (value.kind === 'number') { check(Number.isFinite(value.number), 'VALUE'); text(value.unit); }
  else if (value.kind === 'concept') concept(value.conceptRef);
  else fail('VALUE');
  return canonical(value);
}
function uniqueRefs(refs: readonly Readonly<SourceRef>[]): SourceRef[] {
  return [...new Map(refs.map(r => [refKey(r), { ...r }])).entries()]
    .sort(([a], [b]) => compare(a, b)).map(([, r]) => r);
}

export function evaluateSelfAttributeBelief(input: SelfBeliefInput): SelfBeliefResult {
  // Detached finite input only. No callbacks, prose parsing, storage or previous-state accumulation.
  const data = structuredClone(input);
  text(data.coreId, 4096); concept(data.attributeRef); time(data.asOf);
  check(Number.isFinite(data.halfLifeMs) && data.halfLifeMs > 0, 'HALF_LIFE');
  check(Array.isArray(data.domain) && data.domain.length >= 2 && data.domain.length <= 8, 'DOMAIN');
  check(Array.isArray(data.roots) && data.roots.length <= SCENE_LIMITS.sources
    && Array.isArray(data.observations) && data.observations.length <= SCENE_LIMITS.claims * 4, 'CAPACITY');
  const values = new Map(data.domain.map(value => [valueKey(value), value]));
  check(values.size === data.domain.length, 'DOMAIN');
  const domain = [...values.keys()].sort(compare);
  const roots = new Map<string, SelfBeliefRoot>(), revisions = new Map<string, number>();
  const observeRef = (r: Readonly<SourceRef>) => {
    ref(r); const old = revisions.get(r.id);
    check(old === undefined || old === r.revision, 'REVISION_CONFLICT'); revisions.set(r.id, r.revision);
  };
  for (const root of data.roots) {
    observeRef(root.ref); time(root.recordedAt); if (root.occurredAt !== null) time(root.occurredAt);
    const old = roots.get(refKey(root.ref));
    check(old === undefined || canonical(old) === canonical(root), 'ROOT_CONFLICT'); roots.set(refKey(root.ref), root);
  }
  type Row = { memory: SourceRef; roots: string[]; supportingRoots: string[]; value: string };
  const eligible: Row[] = [];
  for (const row of data.observations) {
    observeRef(row.memoryRef);
    check(Array.isArray(row.rootEventRefs) && row.rootEventRefs.length > 0
      && row.rootEventRefs.length <= SCENE_LIMITS.sources, 'ROOTS');
    const keys = [...new Set<string>(row.rootEventRefs.map((r: Readonly<SourceRef>) => { observeRef(r); return refKey(r); }))].sort(compare);
    check(keys.every(key => roots.has(key)), 'MISSING_ROOT');
    check(Array.isArray(row.supportingRootEventRefs) && row.supportingRootEventRefs.length > 0
      && row.supportingRootEventRefs.length <= SCENE_LIMITS.sources, 'SUPPORTING_ROOTS');
    const supportingKeys = [...new Set<string>(row.supportingRootEventRefs.map((r: Readonly<SourceRef>) => {
      observeRef(r); return refKey(r);
    }))].sort(compare);
    check(supportingKeys.every(key => keys.includes(key)), 'SUPPORTING_ROOTS');
    if (row.validFrom !== null) time(row.validFrom);
    if (row.validTo !== null) time(row.validTo);
    check(row.validFrom === null || row.validTo === null || row.validFrom <= row.validTo, 'INTERVAL');
    if (row.value.kind === 'unknown') {
      check(['not_observed', 'withheld', 'not_applicable'].includes(row.value.reason), 'VALUE'); continue;
    }
    const value = valueKey(row.value);
    if (!values.has(value) || (row.validFrom !== null && data.asOf < row.validFrom)
      || (row.validTo !== null && data.asOf >= row.validTo)) continue;
    if (supportingKeys.some(key => { const root = roots.get(key)!;
      return root.recordedAt > data.asOf || (root.occurredAt ?? root.recordedAt) > data.asOf; })) continue;
    eligible.push({ memory: { ...row.memoryRef }, roots: keys, supportingRoots: supportingKeys, value });
  }

  // Connected components, rather than pairwise de-dup, also close A-B / B-C correlation chains.
  const parent = eligible.map((_, i) => i);
  const find = (index: number): number => {
    while (parent[index] !== index) { parent[index] = parent[parent[index]!]!; index = parent[index]!; }
    return index;
  };
  const byRoot = new Map<string, number>();
  eligible.forEach((row, i) => row.roots.forEach(key => {
    const previous = byRoot.get(key);
    if (previous === undefined) byRoot.set(key, i); else parent[find(i)] = find(previous);
  }));
  const components = new Map<number, Row[]>();
  eligible.forEach((row, i) => { const key = find(i), rows = components.get(key) ?? [];
    rows.push(row); components.set(key, rows); });
  const timedRoot = (key: string) => { const root = roots.get(key)!;
    return { ref: root.ref, at: root.occurredAt ?? root.recordedAt,
      timeBasis: root.occurredAt === null ? 'recordedAt' as const : 'occurredAt' as const }; };
  const groups = [...components.values()].map(rows => {
    const keys = [...new Set(rows.flatMap(row => row.roots))].sort(compare);
    const distinct = [...new Set(rows.map(row => row.value))].sort(compare);
    const contributions = distinct.map(value => {
      const supporting = [...new Set(rows.filter(row => row.value === value).flatMap(row => row.supportingRoots))]
        .sort(compare).map(timedRoot);
      const eventAt = Math.max(...supporting.map(root => root.at));
      const decay = 2 ** (-(data.asOf - eventAt) / data.halfLifeMs);
      return { value: values.get(value)!, roots: supporting, eventAt, decay, support: decay / distinct.length };
    });
    // Divide one family vote across distinct values before applying each value's
    // own actual-source age. A newer, different claim cannot rejuvenate an old one.
    return { roots: keys.map(timedRoot), memoryRefs: uniqueRefs(rows.map(row => row.memory)),
      values: distinct.map(key => values.get(key)!), contributions,
      eventAt: Math.max(...contributions.map(item => item.eventAt)),
      weight: contributions.reduce((sum, item) => sum + item.support, 0) };
  }).sort((a, b) => compare(canonical(a.roots.map(root => root.ref)), canonical(b.roots.map(root => root.ref))));
  const support = new Map(domain.map(key => [key, 0]));
  let effectiveMass = 0;
  for (const group of groups) {
    effectiveMass += group.weight;
    for (const item of group.contributions) {
      const key = valueKey(item.value); support.set(key, support.get(key)! + item.support);
    }
  }
  const denominator = domain.length / 2 + effectiveMass;
  const candidates = domain.map(key => ({ value: values.get(key)!, support: support.get(key)!,
    alpha: 0.5 + support.get(key)!, probability: (0.5 + support.get(key)!) / denominator }));
  // Pairwise form of 1-sum(q^2): avoid cancellation hiding small but nonzero dissent.
  let disagreement = 0;
  if (effectiveMass > 0) for (let i = 0; i < candidates.length; i++) for (let j = i + 1; j < candidates.length; j++)
    disagreement += 2 * (candidates[i]!.support / effectiveMass) * (candidates[j]!.support / effectiveMass);
  const conflict = effectiveMass === 0 ? null : Math.min(1, disagreement / (1 - 1 / domain.length));
  const status = effectiveMass === 0 ? 'UNKNOWN'
    : candidates.some(candidate => candidate.probability >= 0.8) ? 'SUPPORTED'
    : candidates.filter(candidate => candidate.support > 0).length > 1 ? 'CONFLICT' : 'TENTATIVE';
  // SUPPORTED does not erase dissent. Both groups and every opposite source survive unchanged.
  return frozenCopy({ semantics: 'DERIVED_UNCALIBRATED_SELF_BELIEF' as const,
    coreId: data.coreId, attributeRef: data.attributeRef, asOf: data.asOf, halfLifeMs: data.halfLifeMs,
    priorPerValue: 0.5 as const, status, candidates, effectiveMass, conflict, groups,
    sourceRefs: uniqueRefs(groups.flatMap(group => [...group.memoryRefs, ...group.roots.map(root => root.ref)])) });
}
