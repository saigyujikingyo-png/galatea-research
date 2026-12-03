/** Processed native memory selection. This neither authenticates claims nor grants training permission. */
import { MemoryStore } from './store.ts';
import type { RunTicket, SourceRef } from './contracts.ts';
import { canonical, frozenCopy } from './curation-types.ts';
import type { CurationSnapshot, Frozen } from './curation-types.ts';
import { memoryTraceAcquiredAt, assertTraceProposal, assertTraceSource, captureMemoryTrace, capturePerceptualMemorySource,
  perceptualMemoryNativeKey, traceDigest, traceTextDigest } from './memory-trace.ts';
import type { MemoryTrace } from './memory-trace.ts';
import { copyJson, fields, integer, list, oneOf, text } from './wf1-json.ts';

const native = { snapshot: MemoryStore.prototype.curationSnapshot, run: MemoryStore.prototype.validateRun };
const instances = new WeakMap<object, MemoryStore>();
declare const materialBrand: unique symbol;
export type MemoryTraceMaterialHandle = Readonly<{ [materialBrand]: true }>;
export type MemoryTraceLearningPolicy = Readonly<{
  receivedCutoffMs: number; minimumStableMs: number; allowedSemanticKinds: readonly MemoryTrace['semanticKind'][];
  maximumRows: number; maximumBytes: number;
}>;
export type MemoryTraceLearningRow = Readonly<{
  memoryRef: Readonly<SourceRef>; rootEventRefs: readonly Readonly<SourceRef>[]; groupId: string;
  text: string; textSha256: string; traceSha256: string; language: MemoryTrace['language'];
  semanticKind: MemoryTrace['semanticKind']; qualification: 'MODEL_CLAIMS_NOT_VERIFIED';
  acquiredAtMs: number; split: 'train'|'eval';
}>;
export type MemoryTraceLearningMaterial = Frozen<{
  kind: 'processed_memory_trace_material'; version: 1; timeBasis: 'CORE_RECEIVED_AT_NOT_EVENT_TIME';
  authority: RunTicket; asOf: number; policy: MemoryTraceLearningPolicy;
  sourceRefs: SourceRef[]; rootEventRefs: SourceRef[];
  parentTrainingRoots: SourceRef[]; protectedHoldoutRoots: SourceRef[];
  train: MemoryTraceLearningRow[]; eval: MemoryTraceLearningRow[];
  quarantined: Array<{ memoryRef: SourceRef; codes: string[] }>;
  selection: { parentMaterialDigest: string|null; eligibleTrainRows: number; selectedTrainRows: number;
    unselectedMemoryRefs: SourceRef[] };
  trainDigest: string; evalDigest: string; materialDigest: string;
  permissions: 'NOT_GRANTED'; claims: 'MODEL_CLAIMS_NOT_VERIFIED';
}>;
export type PrepareMemoryTraceLearning = Readonly<{
  run: RunTicket; publishedRefs: readonly SourceRef[]; policy: MemoryTraceLearningPolicy;
  parentTrainingRoots: readonly SourceRef[]; protectedHoldoutRoots: readonly SourceRef[];
}>;
export type MemoryTraceLearning = Readonly<{
  prepare(input: PrepareMemoryTraceLearning): Readonly<{ handle: MemoryTraceMaterialHandle; material: MemoryTraceLearningMaterial }>;
  /** Shrinks training only. Original eval, quarantine, eligibility and source closure survive. */
  selectTrain(handle: MemoryTraceMaterialHandle, selectedMemoryRefs: readonly SourceRef[]):
    Readonly<{ handle: MemoryTraceMaterialHandle; material: MemoryTraceLearningMaterial }>;
  /** A replacement run is accepted only in the same scope/consent generation. The consuming
   * activation owner is responsible for proving its own legal Store transition to that run. */
  revalidate(handle: MemoryTraceMaterialHandle, currentRun?: RunTicket): MemoryTraceLearningMaterial;
}>;
function require(ok: unknown, code: string): asserts ok { if (!ok) throw new Error('TRACE_LEARNING_' + code); }
function refs(value: unknown, max: number): SourceRef[] {
  const result = list(value, max).map(raw => { const r = fields(raw, ['id','revision']);
    return { id: text(r.id, 128), revision: integer(r.revision, 1) }; });
  require(new Set(result.map(r => r.id)).size === result.length, 'DUPLICATE_REF'); return result;
}
function runCopy(value: unknown): RunTicket {
  const r = fields(copyJson(value), ['id','generation','consentRevision','runtimeEpoch','artifactId']);
  return { id: text(r.id, 128), generation: integer(r.generation), consentRevision: integer(r.consentRevision),
    runtimeEpoch: integer(r.runtimeEpoch), artifactId: r.artifactId === null ? null : text(r.artifactId, 128) };
}
function policyCopy(value: unknown): MemoryTraceLearningPolicy {
  const p = fields(value, ['receivedCutoffMs','minimumStableMs','allowedSemanticKinds','maximumRows','maximumBytes']);
  const kinds = list(p.allowedSemanticKinds, 6, 1).map(k => oneOf(k, ['fact','preference','plan','inference','self','episode'] as const));
  require(new Set(kinds).size === kinds.length, 'POLICY');
  return { receivedCutoffMs: integer(p.receivedCutoffMs), minimumStableMs: integer(p.minimumStableMs),
    allowedSemanticKinds: kinds, maximumRows: integer(p.maximumRows, 1, 32), maximumBytes: integer(p.maximumBytes, 1, 262144) };
}
const key = (r: Readonly<SourceRef>) => canonical([r.id, r.revision]);
function snapshotIdentity(s: CurationSnapshot): string {
  const { runtimeEpoch: _, ...authority } = s.authority;
  return traceDigest({ authority, selected: s.selected, events: s.events, closure: s.closure });
}
/** Constructor binding for the consumer; a structural lookalike is not a material authority. */
export function isMemoryTraceLearningForStore(learning: MemoryTraceLearning, store: MemoryStore): boolean {
  return instances.get(learning) === store;
}

export function createMemoryTraceLearning(store: MemoryStore): MemoryTraceLearning {
  const saved = new WeakMap<MemoryTraceMaterialHandle, { run: RunTicket; refs: SourceRef[]; identity: string; material: MemoryTraceLearningMaterial }>();
  let busy = false;
  function exclusive<T>(fn: () => T): T {
    require(!busy, 'REENTRANT'); busy = true; try { return fn(); } finally { busy = false; }
  }
  function snapshot(run: RunTicket, selected: SourceRef[]): CurationSnapshot {
    native.run.call(store, run);
    const result = native.snapshot.call(store, run, selected);
    require(result.authority.runtimeEpoch === run.runtimeEpoch, 'STALE_RUN');
    native.run.call(store, run); return result;
  }
  const learning: MemoryTraceLearning = Object.freeze({
    prepare(input: PrepareMemoryTraceLearning) {
      return exclusive(() => {
        const raw = fields(copyJson(input), ['run','publishedRefs','policy','parentTrainingRoots','protectedHoldoutRoots']);
        const run = runCopy(raw.run), selected = refs(raw.publishedRefs, 32), policy = policyCopy(raw.policy);
        const parentTrainingRoots = refs(raw.parentTrainingRoots, 256), protectedHoldoutRoots = refs(raw.protectedHoldoutRoots, 256);
        require(selected.length > 0, 'EMPTY');
        const s = snapshot(run, selected), rootEvents = new Map(s.events.map(e => [key(e.ref), e.evidence]));
        const priorTrain = new Set(parentTrainingRoots.map(key)), protectedEval = new Set(protectedHoldoutRoots.map(key));
        require(![...priorTrain].some(k => protectedEval.has(k)), 'PARENT_SPLIT_CONFLICT');
        const entries = s.selected.map(item => {
          const memoryRef = { id: item.memory.id, revision: item.memory.revision }, codes = new Set<string>();
          let trace: MemoryTrace | null = null;
          const nativeKeys: string[] = [], times: number[] = [];
          try {
            trace = captureMemoryTrace(item.memory.trace); assertTraceProposal(item.memory, trace);
            for (const root of item.rootEventRefs) {
              const source = capturePerceptualMemorySource(rootEvents.get(key(root))?.traceSource);
              assertTraceSource(trace, source);
              nativeKeys.push(perceptualMemoryNativeKey(source.record)); times.push(source.record.receivedAtMs);
            }
            require(times.length > 0, 'NO_ROOT');
          } catch { codes.add('NATIVE_TRACE_REQUIRED'); }
          if (trace) {
            if (!policy.allowedSemanticKinds.includes(trace.semanticKind)) codes.add('SEMANTIC_KIND_EXCLUDED');
            if (trace.semantics.modality !== 'asserted' || trace.semantics.polarity === 'unknown') codes.add('UNRESOLVED_CLAIM');
          }
          if (times.some(t => t > s.asOf)) codes.add('FUTURE_RECEIPT_TIME');
          // This is residence of an acquired sample, never proof of real-world truth or stability.
          if (times.some(t => s.asOf - t < policy.minimumStableMs)
            || s.asOf - item.memory.recordedAt < policy.minimumStableMs) codes.add('STABILITY_WINDOW');
          return { memoryRef, rootEventRefs: item.rootEventRefs.map(r => ({ ...r })), trace, nativeKeys, times, codes };
        });
        const parent = entries.map((_, i) => i);
        const find = (i: number): number => parent[i] === i ? i : find(parent[i]!);
        const owners = new Map<string, number>();
        entries.forEach((e, i) => {
          // Include exact statement duplicates so a second source cannot hide a split leak.
          const keys = [...e.rootEventRefs.map(r => 'root:' + key(r)), ...e.nativeKeys.map(k => 'native:' + k),
            ...(e.trace ? ['text:' + traceTextDigest(e.trace.statement)] : [])];
          for (const k of keys) { const old = owners.get(k); if (old === undefined) owners.set(k, i); else parent[find(i)] = find(old); }
        });
        const groups = new Map<number, typeof entries>();
        entries.forEach((e, i) => { const id = find(i); if (!groups.has(id)) groups.set(id, []); groups.get(id)!.push(e); });
        const train: MemoryTraceLearningRow[] = [], evaluation: MemoryTraceLearningRow[] = [];
        const quarantined: Array<{ memoryRef: SourceRef; codes: string[] }> = [];
        for (const members of groups.values()) {
          const codes = new Set(members.flatMap(e => [...e.codes])), times = members.flatMap(e => e.times);
          const allRoots = [...new Map(members.flatMap(e => e.rootEventRefs).map(r => [key(r), r])).values()];
          const split = times.length > 0 && times.every(t => t < policy.receivedCutoffMs) ? 'train'
            : times.length > 0 && times.every(t => t >= policy.receivedCutoffMs) ? 'eval' : null;
          if (split === null) codes.add('CROSS_CUTOFF_GROUP');
          if (split === 'train' && allRoots.some(r => protectedEval.has(key(r)))) codes.add('PROTECTED_HOLDOUT');
          if (split === 'eval' && allRoots.some(r => priorTrain.has(key(r)))) codes.add('PARENT_TRAINING_LEAKAGE');
          const groupId = traceDigest(allRoots.map(key).sort()), seen = new Set<string>();
          for (const e of members) {
            if (codes.size || e.trace === null || split === null) { quarantined.push({ memoryRef: e.memoryRef, codes: [...codes].sort() }); continue; }
            const t = e.trace, textSha256 = traceTextDigest(t.statement);
            if (seen.has(textSha256)) { quarantined.push({ memoryRef: e.memoryRef, codes: ['DUPLICATE_STATEMENT'] }); continue; }
            seen.add(textSha256);
            const row: MemoryTraceLearningRow = { memoryRef: e.memoryRef, rootEventRefs: allRoots, groupId,
              text: t.statement, textSha256, traceSha256: traceDigest(t), language: t.language, semanticKind: t.semanticKind,
              qualification: 'MODEL_CLAIMS_NOT_VERIFIED', acquiredAtMs: memoryTraceAcquiredAt(t), split };
            (split === 'train' ? train : evaluation).push(row);
          }
        }
        require(train.length + evaluation.length <= policy.maximumRows, 'ROW_BUDGET');
        const body = { kind: 'processed_memory_trace_material' as const, version: 1 as const,
          timeBasis: 'CORE_RECEIVED_AT_NOT_EVENT_TIME' as const, authority: run, asOf: s.asOf, policy,
          sourceRefs: selected, rootEventRefs: s.events.map(e => ({ ...e.ref })), parentTrainingRoots, protectedHoldoutRoots,
          train, eval: evaluation, quarantined, trainDigest: traceDigest(train), evalDigest: traceDigest(evaluation),
          selection: { parentMaterialDigest: null, eligibleTrainRows: train.length, selectedTrainRows: train.length, unselectedMemoryRefs: [] },
          permissions: 'NOT_GRANTED' as const, claims: 'MODEL_CLAIMS_NOT_VERIFIED' as const };
        require(Buffer.byteLength(canonical(body)) <= policy.maximumBytes, 'BYTE_BUDGET');
        const material = frozenCopy({ ...body, materialDigest: traceDigest(body) });
        const handle = Object.freeze(Object.create(null)) as MemoryTraceMaterialHandle;
        // Re-read native sources before issuing the capability; Store assembly is trusted
        // and this is not a proof against a wrapper mutating after its native body.
        const identity = snapshotIdentity(s); require(snapshotIdentity(snapshot(run, selected)) === identity, 'SOURCE_CHANGED');
        saved.set(handle, { run, refs: selected, identity, material }); return Object.freeze({ handle, material });
      });
    },
    selectTrain(handle: MemoryTraceMaterialHandle, selectedMemoryRefs: readonly SourceRef[]) {
      return exclusive(() => {
        const record = saved.get(handle); require(record, 'HANDLE');
        const selected = refs(copyJson(selectedMemoryRefs), 32), wanted = new Set(selected.map(key));
        require(selected.length > 0 && selected.every(ref => record.material.train.some(row => key(row.memoryRef) === key(ref))), 'TRAIN_SELECTION');
        const s = snapshot(record.run, record.refs);
        require(snapshotIdentity(s) === record.identity && s.asOf >= record.material.asOf, 'SOURCE_CHANGED');
        const { materialDigest: _, ...original } = record.material;
        const train = original.train.filter(row => wanted.has(key(row.memoryRef)));
        const unselectedMemoryRefs = [...original.selection.unselectedMemoryRefs,
          ...original.train.filter(row => !wanted.has(key(row.memoryRef))).map(row => ({ ...row.memoryRef }))];
        const body = { ...original, train, trainDigest: traceDigest(train), selection: {
          parentMaterialDigest: record.material.materialDigest, eligibleTrainRows: original.selection.eligibleTrainRows,
          selectedTrainRows: train.length, unselectedMemoryRefs } };
        require(Buffer.byteLength(canonical(body)) <= original.policy.maximumBytes, 'BYTE_BUDGET');
        const material = frozenCopy({ ...body, materialDigest: traceDigest(body) });
        const nextHandle = Object.freeze(Object.create(null)) as MemoryTraceMaterialHandle;
        saved.set(nextHandle, { ...record, material }); return Object.freeze({ handle: nextHandle, material });
      });
    },
    revalidate(handle: MemoryTraceMaterialHandle, currentRun?: RunTicket) {
      return exclusive(() => {
        const record = saved.get(handle); require(record, 'HANDLE');
        const run = currentRun === undefined ? record.run : runCopy(currentRun);
        require(run.id === record.run.id && run.generation === record.run.generation
          && run.consentRevision === record.run.consentRevision, 'AUTHORITY_CHANGED');
        const s = snapshot(run, record.refs); require(snapshotIdentity(s) === record.identity, 'SOURCE_CHANGED');
        require(s.asOf >= record.material.asOf, 'CLOCK_ROLLBACK');
        return record.material;
      });
    },
  });
  instances.set(learning, store); return learning;
}
