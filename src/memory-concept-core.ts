import { createHash } from 'node:crypto';
import type { SourceRef } from './contracts.ts';

/** Derived, in-memory mathematics over a caller's already-authorized source view.
 * This index neither grants access nor publishes/changes authoritative memories. */
export const CONCEPT_DIMENSIONS = 384;
export type ConceptVector = readonly number[];
export type ConceptRecord = Readonly<{
  ref: Readonly<SourceRef>; rootEventRefs: readonly Readonly<SourceRef>[];
  originalText: string; language: string; embedding384: ConceptVector;
  observedAt: number; validFrom: number | null; validTo: number | null;
  corrects?: readonly Readonly<SourceRef>[];
  contradicts?: readonly Readonly<SourceRef>[];
}>;
export type ConceptDevSample = Readonly<{
  family: string; query: ConceptVector;
  candidates: readonly Readonly<{ concept: string; prototype: ConceptVector }>[];
  expectedConcept: string | null;
}>;
export type ConceptCalibration = Readonly<{
  status: 'CALIBRATED_ON_DEV'; embeddingRevision: string; threshold: number; minMargin: number;
  devSamples: number; devFamilies: number; devDigest: string;
  precision: number; recall: number; f1: number;
}> | Readonly<{
  status: 'UNCALIBRATED'; embeddingRevision: string;
  reason: 'NO_DEV' | 'NEED_POSITIVE_AND_NEGATIVE' | 'NO_DISCRIMINATING_RULE';
}>;
export type ConceptAssignment = Readonly<{
  ref: Readonly<SourceRef>; conceptId: string;
  kind: 'NEW' | 'EXACT' | 'SEMANTIC' | 'AMBIGUOUS' | 'CORRECTION' | 'VERSION';
  alternatives: readonly Readonly<{ conceptId: string; similarity: number }>[];
}>;
export type ConceptEdge = Readonly<{
  from: string; to: string; weight: number; rootEventRefs: readonly Readonly<SourceRef>[];
}>;
export type ConceptMember = Readonly<{
  ref: Readonly<SourceRef>; rootEventRefs: readonly Readonly<SourceRef>[];
  originalText: string; language: string; observedAt: number;
}>;
export type ConceptNode = Readonly<{
  conceptId: string; provisional: boolean; rootSupport: number; centroid: ConceptVector; prototype: ConceptVector | null;
  members: readonly ConceptMember[];
  versions: readonly Readonly<{ ref: Readonly<SourceRef>; state: 'ACTIVE' | 'SUPERSEDED' }>[];
  conflicts: readonly Readonly<{ left: Readonly<SourceRef>; right: Readonly<SourceRef>; basis: 'DECLARED_ONLY' }>[];
  forget: Readonly<{ kind: 'HEURISTIC_ONLY'; priority: number; ageMs: number; associationStrength: number }>;
}>;
export type ConceptSnapshot = Readonly<{
  asOf: number; embeddingRevision: string; calibration: ConceptCalibration;
  concepts: readonly ConceptNode[]; edges: readonly ConceptEdge[];
}>;
export type ConceptRetrieval = Readonly<{
  asOf: number; calibrationStatus: ConceptCalibration['status']; seedConceptId: string | null;
  candidates: readonly Readonly<{
    ref: Readonly<SourceRef>; conceptId: string; originalText: string; language: string;
    semanticScore: number; associationScore: number; score: number;
    associationPath: readonly ConceptEdge[];
  }>[];
}>;

const key = (ref: Readonly<SourceRef>): string => JSON.stringify([ref.id, ref.revision]);
const hash = (value: unknown): string => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const finite = (n: number): boolean => Number.isFinite(n);
function check(condition: unknown, code: string): asserts condition {
  if (!condition) throw new Error('CONCEPT_' + code);
}
function unit(values: ConceptVector): number[] {
  check(Array.isArray(values) && values.length === CONCEPT_DIMENSIONS, 'DIMENSION');
  const copy = Array.from(values);
  check(copy.every(finite), 'VECTOR');
  const norm = Math.hypot(...copy);
  check(finite(norm) && norm > 0, 'VECTOR');
  return copy.map(value => value / norm);
}
function cosine(a: ConceptVector, b: ConceptVector): number {
  let sum = 0;
  for (let i = 0; i < CONCEPT_DIMENSIONS; i++) sum += a[i]! * b[i]!;
  return Math.max(-1, Math.min(1, sum));
}
function copyRef(ref: Readonly<SourceRef>): SourceRef {
  check(typeof ref.id === 'string' && ref.id.length > 0 && Number.isSafeInteger(ref.revision) && ref.revision > 0, 'REF');
  return { id: ref.id, revision: ref.revision };
}
function copyRefs(refs: readonly Readonly<SourceRef>[]): SourceRef[] {
  return [...new Map(refs.map(ref => { const copy = copyRef(ref); return [key(copy), copy] as const; })).values()]
    .sort((a, b) => key(a).localeCompare(key(b), 'en'));
}
function frozen<T>(value: T): T {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    for (const child of Object.values(value)) frozen(child);
    Object.freeze(value);
  }
  return value;
}
type RecordData = Omit<ConceptRecord, 'embedding384' | 'corrects' | 'contradicts'> & {
  embedding384: number[]; corrects: SourceRef[]; contradicts: SourceRef[];
};
function copyRecord(input: ConceptRecord): RecordData {
  const ref = copyRef(input.ref), rootEventRefs = copyRefs(input.rootEventRefs);
  check(rootEventRefs.length > 0 && rootEventRefs.length <= 32, 'ROOTS');
  check(typeof input.originalText === 'string' && input.originalText.length > 0 &&
    typeof input.language === 'string' && input.language.length > 0, 'TEXT');
  const { observedAt, validFrom, validTo } = input;
  check(finite(observedAt) && (validFrom === null || finite(validFrom)) &&
    (validTo === null || finite(validTo)) && (validFrom === null || validTo === null || validTo > validFrom), 'TIME');
  const corrects = copyRefs(input.corrects ?? []), contradicts = copyRefs(input.contradicts ?? []);
  check([...corrects, ...contradicts].every(other => key(other) !== key(ref)), 'SELF_RELATION');
  return { ref, rootEventRefs, originalText: input.originalText, language: input.language,
    embedding384: unit(input.embedding384), observedAt, validFrom, validTo, corrects, contradicts };
}
const inWindow = (record: RecordData, asOf: number): boolean => record.observedAt <= asOf &&
  (record.validFrom === null || record.validFrom <= asOf) && (record.validTo === null || asOf < record.validTo);
function current(records: Map<string, RecordData>, asOf: number): RecordData[] {
  // A newer version's expiry never silently restores an older revision.
  const latest = new Map<string, RecordData>();
  for (const record of records.values()) {
    if (record.observedAt > asOf || (record.validFrom !== null && record.validFrom > asOf)) continue;
    const old = latest.get(record.ref.id);
    if (!old || record.ref.revision > old.ref.revision) latest.set(record.ref.id, record);
  }
  const eligible = [...latest.values()].filter(record => inWindow(record, asOf));
  // Expiry removes the correction's vector; it does not assert that the corrected claim became true again.
  const corrected = new Set([...latest.values()].flatMap(record => record.corrects.map(key)));
  return eligible.filter(record => !corrected.has(key(record.ref)));
}
function ranked(vector: ConceptVector, prototypes: readonly { conceptId: string; prototype: ConceptVector | null }[]) {
  return prototypes.filter(item => item.prototype !== null).map(item => ({ conceptId: item.conceptId,
    similarity: cosine(vector, item.prototype!) })).sort((a, b) => b.similarity - a.similarity || a.conceptId.localeCompare(b.conceptId));
}
function admitted(scores: readonly { similarity: number }[], calibration: ConceptCalibration): boolean {
  return calibration.status === 'CALIBRATED_ON_DEV' && scores.length > 0 &&
    scores[0]!.similarity >= calibration.threshold &&
    scores[0]!.similarity - (scores[1]?.similarity ?? -1) >= calibration.minMargin;
}
function grid(values: number[], minimum: number, maximum: number): number[] {
  const sorted = [...new Set(values)].sort((a, b) => a - b);
  return [minimum, ...sorted.slice(1).map((value, i) => (value + sorted[i]!) / 2), maximum];
}

/** Finite joint threshold/margin search on explicitly supplied dev examples only. */
export function calibrateMemoryConcepts(input: Readonly<{
  embeddingRevision: string; devSamples: readonly ConceptDevSample[];
}>): ConceptCalibration {
  check(input.embeddingRevision.length > 0 && input.devSamples.length <= 256, 'DEV');
  const missing = (reason: 'NO_DEV' | 'NEED_POSITIVE_AND_NEGATIVE' | 'NO_DISCRIMINATING_RULE'): ConceptCalibration =>
    frozen({ status: 'UNCALIBRATED', embeddingRevision: input.embeddingRevision, reason });
  if (input.devSamples.length === 0) return missing('NO_DEV');
  const samples = input.devSamples.map(sample => {
    check(sample.family.length > 0 && sample.candidates.length > 0 && sample.candidates.length <= 128, 'DEV');
    check(new Set(sample.candidates.map(item => item.concept)).size === sample.candidates.length, 'DEV');
    check(sample.expectedConcept === null || sample.candidates.some(item => item.concept === sample.expectedConcept), 'DEV');
    const scores = ranked(unit(sample.query), sample.candidates.map(item => ({ conceptId: item.concept, prototype: unit(item.prototype) })));
    return { family: sample.family, expected: sample.expectedConcept, best: scores[0]!,
      margin: scores[0]!.similarity - (scores[1]?.similarity ?? -1) };
  });
  if (!samples.some(sample => sample.expected !== null) || !samples.some(sample => sample.expected === null))
    return missing('NEED_POSITIVE_AND_NEGATIVE');
  let best: { threshold: number; minMargin: number; precision: number; recall: number; f1: number } | null = null;
  for (const threshold of grid(samples.map(sample => sample.best.similarity), -1, 1)) {
    for (const minMargin of grid(samples.map(sample => sample.margin), 0, 2)) {
      let tp = 0, fp = 0, fn = 0;
      for (const sample of samples) {
        const prediction = sample.best.similarity >= threshold && sample.margin >= minMargin ? sample.best.conceptId : null;
        if (prediction !== null && prediction === sample.expected) tp++;
        else { if (prediction !== null) fp++; if (sample.expected !== null) fn++; }
      }
      const precision = tp + fp ? tp / (tp + fp) : 0, recall = tp + fn ? tp / (tp + fn) : 0;
      const f1 = 2 * tp + fp + fn ? 2 * tp / (2 * tp + fp + fn) : 0;
      const candidate = { threshold, minMargin, precision, recall, f1 };
      if (!best || f1 > best.f1 || (f1 === best.f1 && (precision > best.precision ||
        (precision === best.precision && (threshold > best.threshold ||
          (threshold === best.threshold && minMargin > best.minMargin)))))) best = candidate;
    }
  }
  if (!best || best.f1 === 0) return missing('NO_DISCRIMINATING_RULE');
  return frozen({ status: 'CALIBRATED_ON_DEV', embeddingRevision: input.embeddingRevision, ...best,
    devSamples: samples.length, devFamilies: new Set(samples.map(sample => sample.family)).size,
    devDigest: hash(input.devSamples) });
}

type Aggregate = { representatives: Map<string, RecordData>; sum: number[]; centroid: number[]; prototype: number[] | null };
function aggregate(records: RecordData[], previous?: Aggregate): Aggregate {
  const representatives = new Map<string, RecordData>();
  // Extra paraphrases from the same root do not increase its mass or move its prototype.
  for (const record of [...records].sort((a, b) => a.observedAt - b.observedAt || key(a.ref).localeCompare(key(b.ref))))
    for (const root of record.rootEventRefs) if (!representatives.has(root.id)) representatives.set(root.id, record);
  const sum = previous ? [...previous.sum] : Array<number>(CONCEPT_DIMENSIONS).fill(0);
  if (previous) for (const [root, old] of previous.representatives) {
    const next = representatives.get(root);
    if (!next || next !== old) for (let i = 0; i < CONCEPT_DIMENSIONS; i++) sum[i] = sum[i]! - old.embedding384[i]!;
  }
  for (const [root, record] of representatives) if (!previous || previous.representatives.get(root) !== record)
    for (let i = 0; i < CONCEPT_DIMENSIONS; i++) sum[i] = sum[i]! + record.embedding384[i]!;
  const centroid = sum.map(value => value / representatives.size), norm = Math.hypot(...centroid);
  return { representatives, sum, centroid, prototype: norm > 1e-12 ? centroid.map(value => value / norm) : null };
}

export type MemoryConceptIndex = Readonly<{
  upsert(input: Readonly<{ embeddingRevision: string; asOf: number; records: readonly ConceptRecord[] }>): Readonly<{
    inserted: number; duplicates: number; assignments: readonly ConceptAssignment[];
  }>;
  retract(refs: readonly Readonly<SourceRef>[], asOf: number): Readonly<{ removed: number }>;
  replaceEmbeddings(input: Readonly<{ embeddingRevision: string; calibration?: ConceptCalibration | null;
    updates: readonly Readonly<{ ref: Readonly<SourceRef>; embedding384: ConceptVector }>[]; asOf: number }>): void;
  snapshot(asOf: number): ConceptSnapshot;
  retrieve(input: Readonly<{ embeddingRevision: string; embedding384: ConceptVector; asOf: number; limit: number;
    steps: number; damping: number; associationWeight: number }>): ConceptRetrieval;
}>;

export function createMemoryConceptIndex(config: Readonly<{
  namespace: string; embeddingRevision: string; calibration?: ConceptCalibration | null; forgetHalfLifeMs: number;
}>): MemoryConceptIndex {
  check(config.namespace.length > 0 && config.embeddingRevision.length > 0 && finite(config.forgetHalfLifeMs) &&
    config.forgetHalfLifeMs > 0, 'CONFIG');
  const namespace = config.namespace, halfLife = config.forgetHalfLifeMs;
  let embeddingRevision = config.embeddingRevision;
  const readCalibration = (value: ConceptCalibration | null | undefined, revision: string): ConceptCalibration => {
    if (!value) return frozen({ status: 'UNCALIBRATED', embeddingRevision: revision, reason: 'NO_DEV' });
    check(value.embeddingRevision === revision, 'EMBEDDING_REVISION');
    if (value.status === 'CALIBRATED_ON_DEV') check(finite(value.threshold) && value.threshold >= -1 && value.threshold <= 1 &&
      finite(value.minMargin) && value.minMargin >= 0 && value.minMargin <= 2 && value.devSamples > 0, 'CALIBRATION');
    return frozen({ ...value });
  };
  let calibration = readCalibration(config.calibration, embeddingRevision), lastAsOf = -Infinity;
  let records = new Map<string, RecordData>(), assignments = new Map<string, ConceptAssignment>();
  // Addresses and membership are derived RAM state. No disk format or authority ledger.
  let addresses = new Map<string, string>(), aggregates = new Map<string, Aggregate>();
  let provisionalIds = new Set<string>();
  const time = (asOf: number) => { check(finite(asOf) && asOf >= lastAsOf, 'TIME_REVERSED'); };
  function projection(asOf: number): ConceptSnapshot {
    time(asOf); lastAsOf = asOf;
    const live = current(records, asOf), groups = new Map<string, RecordData[]>();
    for (const record of live) {
      const id = assignments.get(key(record.ref))!.conceptId;
      const group = groups.get(id) ?? []; group.push(record); groups.set(id, group);
    }
    const nextAggregates = new Map<string, Aggregate>();
    for (const [id, group] of groups) nextAggregates.set(id, aggregate(group, aggregates.get(id)));
    aggregates = nextAggregates;
    const rootGroups = new Map<string, { ref: SourceRef; ids: Set<string> }>();
    for (const [id, group] of groups) if (!provisionalIds.has(id)) for (const record of group) for (const root of record.rootEventRefs) {
      const rootGroup = rootGroups.get(root.id) ?? { ref: copyRef(root), ids: new Set<string>() };
      if (root.revision > rootGroup.ref.revision) rootGroup.ref = copyRef(root);
      rootGroup.ids.add(id); rootGroups.set(root.id, rootGroup);
    }
    const pairs = new Map<string, { from: string; to: string; rootEventRefs: SourceRef[] }>();
    for (const root of rootGroups.values()) {
      const ids = [...root.ids].sort();
      for (let i = 0; i < ids.length; i++) for (let j = i + 1; j < ids.length; j++) {
        const from = ids[i]!, to = ids[j]!, pairKey = JSON.stringify([from, to]);
        const pair = pairs.get(pairKey) ?? { from, to, rootEventRefs: [] };
        pair.rootEventRefs.push(root.ref); pairs.set(pairKey, pair);
      }
    }
    const edges: ConceptEdge[] = [...pairs.values()].map(pair => ({ ...pair,
      weight: pair.rootEventRefs.length / Math.sqrt(aggregates.get(pair.from)!.representatives.size * aggregates.get(pair.to)!.representatives.size),
      rootEventRefs: copyRefs(pair.rootEventRefs) })).sort((a, b) => a.from.localeCompare(b.from) || a.to.localeCompare(b.to));
    const liveKeys = new Set(live.map(record => key(record.ref)));
    const concepts: ConceptNode[] = [...groups.entries()].map(([conceptId, group]) => {
      const summary = aggregates.get(conceptId)!, conflictKeys = new Set<string>();
      const conflicts: { left: SourceRef; right: SourceRef; basis: 'DECLARED_ONLY' }[] = [];
      for (const record of group) for (const other of record.contradicts) if (liveKeys.has(key(other))) {
        const pair = [record.ref, other].sort((a, b) => key(a).localeCompare(key(b)));
        const conflictKey = JSON.stringify(pair);
        if (!conflictKeys.has(conflictKey)) { conflictKeys.add(conflictKey); conflicts.push({ left: copyRef(pair[0]!), right: copyRef(pair[1]!), basis: 'DECLARED_ONLY' }); }
      }
      const ageMs = Math.max(0, asOf - Math.max(...[...summary.representatives.values()].map(record => record.observedAt)));
      const associationStrength = edges.filter(edge => edge.from === conceptId || edge.to === conceptId).reduce((sum, edge) => sum + edge.weight, 0);
      const priority = (1 - Math.pow(2, -ageMs / halfLife)) /
        ((1 + Math.log2(1 + summary.representatives.size)) * (1 + associationStrength) * (1 + conflicts.length));
      return { conceptId, provisional: provisionalIds.has(conceptId), rootSupport: summary.representatives.size, centroid: [...summary.centroid],
        prototype: !provisionalIds.has(conceptId) && summary.prototype ? [...summary.prototype] : null,
        members: group.map(record => ({ ref: copyRef(record.ref), rootEventRefs: copyRefs(record.rootEventRefs),
          originalText: record.originalText, language: record.language, observedAt: record.observedAt })),
        versions: [...records.values()].filter(record => inWindow(record, asOf) && assignments.get(key(record.ref))?.conceptId === conceptId)
          .map(record => ({ ref: copyRef(record.ref), state: liveKeys.has(key(record.ref)) ? 'ACTIVE' as const : 'SUPERSEDED' as const })),
        conflicts, forget: { kind: 'HEURISTIC_ONLY' as const, priority, ageMs, associationStrength } };
    }).sort((a, b) => a.conceptId.localeCompare(b.conceptId));
    return frozen({ asOf, embeddingRevision, calibration, concepts, edges });
  }
  return Object.freeze<MemoryConceptIndex>({
    upsert(input) {
      time(input.asOf); check(input.embeddingRevision === embeddingRevision, 'EMBEDDING_REVISION');
      const copied = input.records.map(copyRecord), nextRecords = new Map(records), nextAssignments = new Map(assignments);
      const nextAddresses = new Map(addresses), nextProvisional = new Set(provisionalIds); let duplicates = 0;
      for (const record of copied) {
        const id = key(record.ref), old = nextRecords.get(id);
        if (old) { check(JSON.stringify(old) === JSON.stringify(record), 'SOURCE_CHANGED'); duplicates++; }
        else nextRecords.set(id, record);
      }
      check(nextRecords.size <= 2048, 'CAPACITY');
      // Validate the complete proposed graph before reusing any prior assignment or committing state.
      const visiting = new Set<string>(), checked = new Set<string>();
      function validateCorrections(record: RecordData): void {
        const id = key(record.ref); if (checked.has(id)) return;
        check(!visiting.has(id), 'CORRECTION_CYCLE'); visiting.add(id);
        for (const ref of record.corrects) {
          const target = nextRecords.get(key(ref)); if (target) validateCorrections(target);
        }
        visiting.delete(id); checked.add(id);
      }
      for (const record of nextRecords.values()) validateCorrections(record);
      function assign(record: RecordData): void {
        const id = key(record.ref); if (nextAssignments.has(id)) return;
        for (const ref of record.corrects) { const target = nextRecords.get(key(ref)); if (target) assign(target); }
        let conceptId = nextAddresses.get(record.ref.id), kind: ConceptAssignment['kind'] = 'VERSION';
        let alternatives: { conceptId: string; similarity: number }[] = [];
        if (!conceptId) {
          const correctedIds = [...new Set(record.corrects.map(ref => nextAssignments.get(key(ref))?.conceptId).filter((id): id is string => id !== undefined))];
          check(correctedIds.length <= 1, 'MULTIPLE_CORRECTION_CONCEPTS');
          conceptId = correctedIds[0]; kind = 'CORRECTION';
        }
        if (!conceptId) {
          const peers = current(nextRecords, input.asOf).filter(peer => nextAssignments.has(key(peer.ref)));
          const exact = peers.find(peer => peer.language === record.language && peer.originalText === record.originalText);
          if (exact) { conceptId = nextAssignments.get(key(exact.ref))!.conceptId; kind = 'EXACT'; }
          else {
            const groups = new Map<string, RecordData[]>();
            for (const peer of peers) { const peerId = nextAssignments.get(key(peer.ref))!.conceptId;
              const group = groups.get(peerId) ?? []; group.push(peer); groups.set(peerId, group); }
            alternatives = ranked(record.embedding384, [...groups].filter(([id]) => !nextProvisional.has(id))
              .map(([conceptId, group]) => ({ conceptId, prototype: aggregate(group).prototype })));
            if (admitted(alternatives, calibration)) { conceptId = alternatives[0]!.conceptId; kind = 'SEMANTIC'; }
            else kind = calibration.status === 'CALIBRATED_ON_DEV' && alternatives[0] && alternatives[0].similarity >= calibration.threshold ? 'AMBIGUOUS' : 'NEW';
          }
        }
        conceptId ??= 'concept:' + hash([namespace, record.ref.id]);
        if (kind === 'AMBIGUOUS') nextProvisional.add(conceptId);
        nextAddresses.set(record.ref.id, conceptId);
        nextAssignments.set(id, frozen({ ref: copyRef(record.ref), conceptId, kind, alternatives: alternatives.slice(0, 2) }));
      }
      for (const record of copied.sort((a, b) => a.observedAt - b.observedAt || key(a.ref).localeCompare(key(b.ref)))) assign(record);
      records = nextRecords; assignments = nextAssignments; addresses = nextAddresses; provisionalIds = nextProvisional;
      projection(input.asOf);
      return frozen({ inserted: copied.length - duplicates, duplicates, assignments: copied.map(record => assignments.get(key(record.ref))!) });
    },
    retract(refs, asOf) {
      time(asOf); const removedKeys = new Set(copyRefs(refs).map(key)); let removed = 0;
      for (const [id, record] of records) if (removedKeys.has(id) || record.rootEventRefs.some(root => removedKeys.has(key(root)))) {
        records.delete(id); assignments.delete(id); removed++;
      }
      projection(asOf); return frozen({ removed });
    },
    replaceEmbeddings(input) {
      time(input.asOf); check(input.embeddingRevision.length > 0, 'EMBEDDING_REVISION');
      const updates = new Map<string, number[]>();
      for (const item of input.updates) { const id = key(copyRef(item.ref));
        check(records.has(id) && !updates.has(id), 'REEMBED_COVERAGE'); updates.set(id, unit(item.embedding384)); }
      check(updates.size === records.size, 'REEMBED_COVERAGE');
      const nextCalibration = readCalibration(input.calibration, input.embeddingRevision);
      records = new Map([...records].map(([id, record]) => [id, { ...record, embedding384: updates.get(id)! }]));
      embeddingRevision = input.embeddingRevision; calibration = nextCalibration; aggregates.clear();
      projection(input.asOf);
    },
    snapshot: projection,
    retrieve(input) {
      time(input.asOf); check(input.embeddingRevision === embeddingRevision, 'EMBEDDING_REVISION');
      check(Number.isSafeInteger(input.limit) && input.limit >= 1 && input.limit <= 128 &&
        Number.isSafeInteger(input.steps) && input.steps >= 0 && input.steps <= 8 &&
        finite(input.damping) && input.damping >= 0 && input.damping < 1 &&
        finite(input.associationWeight) && input.associationWeight >= 0 && input.associationWeight <= 1, 'QUERY');
      const vector = unit(input.embedding384), view = projection(input.asOf), scores = ranked(vector, view.concepts);
      const seedConceptId = admitted(scores, calibration) ? scores[0]!.conceptId : null;
      const adjacency = new Map(view.concepts.map(node => [node.conceptId, [] as ConceptEdge[]]));
      for (const edge of view.edges) { adjacency.get(edge.from)!.push(edge); adjacency.get(edge.to)!.push(edge); }
      let mass = new Map(view.concepts.map(node => [node.conceptId, node.conceptId === seedConceptId ? 1 : 0]));
      let paths = new Map<string, { weight: number; edges: ConceptEdge[] }>();
      if (seedConceptId) paths.set(seedConceptId, { weight: 1, edges: [] });
      for (let step = 0; step < input.steps && seedConceptId; step++) {
        const next = new Map(view.concepts.map(node => [node.conceptId, node.conceptId === seedConceptId ? 1 - input.damping : 0]));
        const nextPaths = new Map(paths);
        for (const [id, value] of mass) {
          const edges = adjacency.get(id)!, total = edges.reduce((sum, edge) => sum + edge.weight, 0);
          if (total === 0) next.set(seedConceptId, next.get(seedConceptId)! + input.damping * value);
          for (const edge of edges) {
            const target = edge.from === id ? edge.to : edge.from, weight = input.damping * edge.weight / total;
            next.set(target, next.get(target)! + weight * value);
            const path = paths.get(id);
            // Missing paths have zero support; zero or underflow products cannot establish a path.
            if (path && target !== seedConceptId && path.weight * weight > (nextPaths.get(target)?.weight ?? 0))
              nextPaths.set(target, { weight: path.weight * weight, edges: [...path.edges, edge] });
          }
        }
        mass = next; paths = nextPaths;
      }
      const candidates = current(records, input.asOf).map(record => {
        const conceptId = assignments.get(key(record.ref))!.conceptId;
        const semanticScore = cosine(vector, record.embedding384), associationScore = mass.get(conceptId) ?? 0;
        return { ref: copyRef(record.ref), conceptId, originalText: record.originalText, language: record.language,
          semanticScore, associationScore, score: (1 - input.associationWeight) * Math.max(0, semanticScore) + input.associationWeight * associationScore,
          associationPath: paths.get(conceptId)?.edges ?? [] };
      }).sort((a, b) => b.score - a.score || key(a.ref).localeCompare(key(b.ref))).slice(0, input.limit);
      return frozen({ asOf: input.asOf, calibrationStatus: calibration.status, seedConceptId, candidates });
    },
  });
}
