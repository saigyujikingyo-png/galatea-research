import type { Evidence, MemoryRecord, SourceRef } from './contracts.ts';
import { canonical, CURATION_LIMITS, frozenCopy } from './curation-types.ts';
import type { CurationAuthority, CurationSnapshot, Frozen } from './curation-types.ts';
import { curateDeclarations, curationPolicy, curationRequest } from './curation-rules.ts';
import type { CurationManifest, CurationPolicy, CurationRequest } from './curation-rules.ts';
import { tjHash } from './training-journal-format.ts';
import { digest, fields, integer, list, oneOf, parseJson, shape } from './wf1-json.ts';
import { assertTraceSource } from './memory-trace.ts';
import { evidence as checkEvidence, fail, proposal as checkProposal, text } from './validation.ts';

export const LEARNING_DATASET_LIMITS = Object.freeze({
  manifestBytes:262_144, evidenceBytes:262_144, depth:16, jsonNodes:16_384,
  selected:CURATION_LIMITS.selected, sources:CURATION_LIMITS.nodes,
  edges:CURATION_LIMITS.edges, rows:CURATION_LIMITS.rows, checkpoints:16,
  rowBytes:32_768, datasetBytes:4_194_304,
});

type Language = CurationRequest['rows'][number]['language'];
type DatasetSplit = 'train'|'eval';
type DatasetPurpose = 'retriever'|'reranker'|'affect-readout'|'codec'|'LoRA';
type DatasetRow = { curationIndex:number; sha256:string; bytes:number };
type GroupSplit = { groupId:string; rootEventRefs:SourceRef[]; split:DatasetSplit };
type PermissionReferences = {
  sourceLicenseReceiptHash:string|null; retentionReceiptHash:string|null;
  trainingConsentReceiptHash:string|null; modelLicenseReceiptHash:string|null;
};

export type LearningDatasetManifest = {
  version:1; kind:'learning_dataset_manifest'; id:string; manifestDigest:string;
  authoritySnapshot:CurationAuthority; asOf:number; purpose:DatasetPurpose;
  curation:{ policy:CurationPolicy; request:CurationRequest; manifestDigest:string };
  modelVersion:string; frozenSources:SourceRef[]; rows:DatasetRow[];
  rootGroupSplit:GroupSplit[]; languageCoverage:Record<Language,number>;
  rowCount:number; byteCount:number; baseModelHash:string; tokenizerHash:string;
  parentCheckpointHash:string|null; checkpointLineageDigest:string; evaluationPolicyHash:string;
  permissionReferences:PermissionReferences;
};

export type LearningDatasetCheckpointEvidence = {
  sha256:string; parentCheckpointHash:string|null; baseModelHash:string; tokenizerHash:string;
  authority:CurationAuthority; sourceRefs:SourceRef[];
  status:'registered'|'active'|'revoked'|'UNKNOWN'; lineage:'COMPLETE'|'UNKNOWN';
};

export type LearningDatasetEvidence = {
  version:1; snapshot:CurationSnapshot; checkpoints:LearningDatasetCheckpointEvidence[];
};

function readJson(raw:string, bytes:number):unknown {
  return parseJson(raw, { bytes, depth:LEARNING_DATASET_LIMITS.depth,
    nodes:LEARNING_DATASET_LIMITS.jsonNodes, stringBytes:16_384 });
}

function same(left:unknown, right:unknown, code:string):void {
  if (canonical(left) !== canonical(right)) fail(code);
}

function unique(values:readonly string[]):void {
  if (new Set(values).size !== values.length) fail('DATASET_DUPLICATE');
}

function reference(value:unknown):SourceRef {
  const source = shape(value, ['id','revision']);
  text(source.id, 128); integer(source.revision, 1);
  return { id:source.id, revision:source.revision as number };
}

function references(value:unknown, maximum = LEARNING_DATASET_LIMITS.sources):SourceRef[] {
  const sources = list(value, maximum).map(reference);
  unique(sources.map(source => source.id));
  return sources;
}

function sortedRefs(sources:readonly SourceRef[]):SourceRef[] {
  return [...sources].sort((left, right) => left.id < right.id ? -1 : left.id > right.id ? 1 : 0);
}

function sameRefs(left:readonly SourceRef[], right:readonly SourceRef[], code:string):void {
  same(sortedRefs(left), sortedRefs(right), code);
}

function authority(value:unknown):CurationAuthority {
  const record = shape(value, ['id','generation','consentRevision','runtimeEpoch','learningAllowed']);
  text(record.id, 128);
  for (const key of ['generation','consentRevision','runtimeEpoch']) integer(record[key]);
  if (record.learningAllowed !== true) fail('DATASET_LEARNING_NOT_ALLOWED');
  return record as CurationAuthority;
}

function nullableDigest(value:unknown):string|null {
  return value === null ? null : digest(value);
}

function nullableTime(value:unknown):number|null {
  return value === null ? null : integer(value);
}

function checkedSnapshot(value:unknown) {
  const input = shape(value, ['version','authority','asOf','selected','events','closure','counts']);
  if (input.version !== 1) fail('DATASET_VERSION');
  const epoch = authority(input.authority), asOf = integer(input.asOf);
  const closure = shape(input.closure, ['nodes','edges']);
  const nodes = list(closure.nodes, LEARNING_DATASET_LIMITS.sources, 1).map(value => {
    const node = shape(value, ['id','revision','type','generation','consentRevision','recordedAt','validFrom','validTo']);
    text(node.id, 128); integer(node.revision, 1);
    oneOf(node.type, ['event','memory']); integer(node.generation); integer(node.consentRevision);
    integer(node.recordedAt); nullableTime(node.validFrom); nullableTime(node.validTo);
    if (node.generation !== epoch.generation || (node.consentRevision as number) > epoch.consentRevision)
      fail('DATASET_SOURCE_EPOCH');
    if ((node.recordedAt as number) > asOf || (node.validFrom !== null && (node.validFrom as number) > asOf) ||
      (node.validTo !== null && (node.validTo as number) <= asOf)) fail('DATASET_SOURCE_TIME');
    if (node.type === 'event' && (node.validFrom !== null || node.validTo !== null)) fail('DATASET_SOURCE_SHAPE');
    return node as CurationSnapshot['closure']['nodes'][number];
  });
  unique(nodes.map(node => node.id));
  const byId = new Map(nodes.map(node => [node.id, node]));
  const resolve = (source:SourceRef) => {
    const node = byId.get(source.id);
    if (!node || node.revision !== source.revision) fail('DATASET_SOURCE_REFERENCE');
    return node;
  };
  const edges = list(closure.edges, LEARNING_DATASET_LIMITS.edges).map(value => {
    const edge = shape(value, ['child','parent']);
    const child = reference(edge.child), parent = reference(edge.parent);
    if (resolve(child).type !== 'memory') fail('DATASET_EVENT_PARENT');
    resolve(parent);
    return { child, parent };
  });
  unique(edges.map(edge => canonical([edge.child, edge.parent])));
  const parents = new Map(nodes.map(node => [node.id, edges.filter(edge => edge.child.id === node.id).map(edge => edge.parent)]));
  const visiting = new Set<string>(), ancestry = new Map<string,Set<string>>();
  const ancestors = (sourceId:string):Set<string> => {
    if (visiting.has(sourceId)) fail('DATASET_SOURCE_CYCLE');
    const cached = ancestry.get(sourceId);
    if (cached) return cached;
    visiting.add(sourceId);
    const found = new Set([sourceId]);
    for (const parent of parents.get(sourceId)!) for (const ancestor of ancestors(parent.id)) found.add(ancestor);
    if (![...found].some(ancestor => byId.get(ancestor)!.type === 'event')) fail('DATASET_EVENT_ROOT_REQUIRED');
    visiting.delete(sourceId); ancestry.set(sourceId, found);
    return found;
  };
  for (const node of nodes) ancestors(node.id);
  const rootRefs = (sourceId:string):SourceRef[] => [...ancestors(sourceId)]
    .filter(ancestor => byId.get(ancestor)!.type === 'event')
    .map(ancestor => ({ id:ancestor, revision:byId.get(ancestor)!.revision }));
  const events = list(input.events, LEARNING_DATASET_LIMITS.sources, 1).map(value => {
    const event = shape(value, ['ref','evidence']), source = reference(event.ref);
    if (resolve(source).type !== 'event') fail('DATASET_SOURCE_REFERENCE');
    const evidence = fields(event.evidence, ['speakerId','speakerRole','mode','selectedText','occurredAt'], ['traceSource']);
    text(evidence.speakerId, 128);
    const checkedEvidence = checkEvidence(evidence as Evidence, evidence.speakerId);
    return { ref:source, evidence:checkedEvidence };
  });
  unique(events.map(event => event.ref.id));
  sameRefs(events.map(event => event.ref), nodes.filter(node => node.type === 'event').map(({ id, revision }) => ({ id, revision })), 'DATASET_EVENT_SET');
  const selected = list(input.selected, LEARNING_DATASET_LIMITS.selected, 1).map(value => {
    const selection = shape(value, ['memory','contentKind','rootEventRefs']);
    if (selection.contentKind !== 'derived_memory') fail('DATASET_SOURCE_SHAPE');
    const memory = fields(selection.memory, ['id','revision','scopeId','generation','consentRevision','kind','statement','basis',
      'validFrom','validTo','sourceRefs','recordedAt'], ['trace']);
    const node = resolve(reference({ id:memory.id, revision:memory.revision }));
    if (node.type !== 'memory' || memory.scopeId !== epoch.id) fail('DATASET_SOURCE_REFERENCE');
    for (const key of ['generation','consentRevision','recordedAt','validFrom','validTo'] as const)
      if (memory[key] !== node[key]) fail('DATASET_SOURCE_METADATA');
    const checkedProposal = checkProposal(memory);
    const sourceRefs = references(memory.sourceRefs), roots = references(selection.rootEventRefs);
    sameRefs(sourceRefs, parents.get(node.id)!, 'DATASET_PARENT_SET');
    sameRefs(roots, rootRefs(node.id), 'DATASET_ROOT_SET');
    const traceSources = events.filter(event => roots.some(root => root.id === event.ref.id) && event.evidence.traceSource !== undefined);
    if (checkedProposal.trace !== undefined || traceSources.length > 0) {
      if (checkedProposal.trace === undefined || sourceRefs.length !== 1 || traceSources.length !== 1
        || sourceRefs[0]!.id !== traceSources[0]!.ref.id) fail('DATASET_TRACE_SOURCE');
      assertTraceSource(checkedProposal.trace, traceSources[0]!.evidence.traceSource!);
    }
    return { memory:{ ...memory, ...checkedProposal } as MemoryRecord, contentKind:'derived_memory' as const, rootEventRefs:roots };
  });
  unique(selected.map(selection => selection.memory.id));
  const reachable = new Set(selected.flatMap(selection => [...ancestors(selection.memory.id)]));
  if (reachable.size !== nodes.length) fail('DATASET_UNUSED_SOURCE');
  const declaredSubjects = new Set(events.filter(event => event.evidence.speakerRole === 'subject')
    .map(event => event.evidence.speakerId));
  if (declaredSubjects.size > 1) fail('SPEAKER_MISMATCH');
  const eventBodies = new Map(events.map(event => [event.ref.id, event.evidence]));
  const memoryBodies = new Map(selected.map(selection => [selection.memory.id, selection.memory]));
  for (const { memory } of selected) {
    if (memory.basis === 'inference') continue;
    const mismatch = memory.basis === 'self_report' ? 'SPEAKER_MISMATCH' : 'EVIDENCE_MISMATCH';
    for (const ancestorId of ancestors(memory.id)) {
      if (ancestorId === memory.id) continue;
      const event = eventBodies.get(ancestorId);
      if (event) {
        if (event.mode !== memory.basis || (memory.basis === 'self_report' && event.speakerRole !== 'subject')) fail(mismatch);
        continue;
      }
      const ancestor = memoryBodies.get(ancestorId);
      if (ancestor && (ancestor.basis !== memory.basis ||
        (memory.basis === 'self_report' && ancestor.kind === 'belief') ||
        (memory.basis === 'quotation' && ancestor.kind !== 'episode'))) fail(mismatch);
    }
  }
  const codes:string[] = [];
  if (declaredSubjects.size) codes.push('UNKNOWN_SUBJECT_IDENTITY');
  if (nodes.some(node => node.type === 'memory' && !memoryBodies.has(node.id))) codes.push('UNKNOWN_ANCESTOR_MEMORY');
  const counts = shape(input.counts, ['selected','nodes','edges','bytes']);
  if (counts.selected !== selected.length || counts.nodes !== nodes.length || counts.edges !== edges.length)
    fail('DATASET_SOURCE_COUNTS');
  integer(counts.bytes, 1, CURATION_LIMITS.bytes);
  if (Buffer.byteLength(canonical(input), 'utf8') > (counts.bytes as number)) fail('DATASET_SOURCE_COUNTS');
  const snapshot:CurationSnapshot = { version:1, authority:epoch, asOf, selected, events, closure:{ nodes, edges },
    counts:{ selected:selected.length, nodes:nodes.length, edges:edges.length, bytes:counts.bytes as number } };
  return { snapshot, resolve, ancestors, codes };
}

function checkedManifest(value:unknown):LearningDatasetManifest {
  const manifest = shape(value, ['version','kind','id','manifestDigest','authoritySnapshot','asOf','purpose','curation',
    'modelVersion','frozenSources','rows','rootGroupSplit','languageCoverage','rowCount','byteCount','baseModelHash',
    'tokenizerHash','parentCheckpointHash','checkpointLineageDigest','evaluationPolicyHash','permissionReferences']);
  if (manifest.version !== 1 || manifest.kind !== 'learning_dataset_manifest') fail('DATASET_VERSION');
  text(manifest.id, 128); text(manifest.modelVersion, 128); authority(manifest.authoritySnapshot); integer(manifest.asOf);
  oneOf(manifest.purpose, ['retriever','reranker','affect-readout','codec','LoRA']);
  for (const key of ['manifestDigest','baseModelHash','tokenizerHash','checkpointLineageDigest','evaluationPolicyHash']) digest(manifest[key]);
  nullableDigest(manifest.parentCheckpointHash); references(manifest.frozenSources);
  const curation = shape(manifest.curation, ['policy','request','manifestDigest']);
  curationPolicy(curation.policy as CurationPolicy); curationRequest(canonical(curation.request)); digest(curation.manifestDigest);
  const rows = list(manifest.rows, LEARNING_DATASET_LIMITS.rows, 1).map(value => {
    const row = shape(value, ['curationIndex','sha256','bytes']);
    integer(row.curationIndex, 0, LEARNING_DATASET_LIMITS.rows - 1); digest(row.sha256);
    integer(row.bytes, 1, LEARNING_DATASET_LIMITS.rowBytes);
    return row as DatasetRow;
  });
  unique(rows.map(row => String(row.curationIndex)));
  const groups = list(manifest.rootGroupSplit, LEARNING_DATASET_LIMITS.selected, 1).map(value => {
    const group = shape(value, ['groupId','rootEventRefs','split']);
    text(group.groupId, 128); references(group.rootEventRefs); oneOf(group.split, ['train','eval']);
    return group as GroupSplit;
  });
  unique(groups.map(group => group.groupId));
  const languages = shape(manifest.languageCoverage, ['zh','en','ja','mixed','unknown']);
  for (const count of Object.values(languages)) integer(count, 0, LEARNING_DATASET_LIMITS.rows);
  integer(manifest.rowCount, 1, LEARNING_DATASET_LIMITS.rows);
  integer(manifest.byteCount, 1, LEARNING_DATASET_LIMITS.datasetBytes);
  const permissions = shape(manifest.permissionReferences,
    ['sourceLicenseReceiptHash','retentionReceiptHash','trainingConsentReceiptHash','modelLicenseReceiptHash']);
  for (const receipt of Object.values(permissions)) nullableDigest(receipt);
  const { manifestDigest, ...body } = manifest;
  if (tjHash(canonical(body)) !== manifestDigest) fail('DATASET_MANIFEST_DIGEST');
  return manifest as LearningDatasetManifest;
}

function checkpointSources(manifest:LearningDatasetManifest, input:unknown, graph:ReturnType<typeof checkedSnapshot>):Set<string> {
  const checkpoints = list(input, LEARNING_DATASET_LIMITS.checkpoints).map(value => {
    const checkpoint = shape(value, ['sha256','parentCheckpointHash','baseModelHash','tokenizerHash','authority','sourceRefs','status','lineage']);
    digest(checkpoint.sha256); nullableDigest(checkpoint.parentCheckpointHash);
    digest(checkpoint.baseModelHash); digest(checkpoint.tokenizerHash); authority(checkpoint.authority);
    references(checkpoint.sourceRefs); oneOf(checkpoint.status, ['registered','active','revoked','UNKNOWN']);
    oneOf(checkpoint.lineage, ['COMPLETE','UNKNOWN']);
    return checkpoint as LearningDatasetCheckpointEvidence;
  });
  unique(checkpoints.map(checkpoint => checkpoint.sha256));
  const ordered = [...checkpoints].sort((left, right) => left.sha256 < right.sha256 ? -1 : left.sha256 > right.sha256 ? 1 : 0);
  if (tjHash(canonical(ordered)) !== manifest.checkpointLineageDigest) fail('DATASET_CHECKPOINT_DIGEST');
  const byHash = new Map(checkpoints.map(checkpoint => [checkpoint.sha256, checkpoint]));
  const visited = new Set<string>(), inherited = new Set<string>();
  let currentHash = manifest.parentCheckpointHash;
  let childSources:Set<string>|undefined;
  while (currentHash !== null) {
    if (visited.has(currentHash)) fail('DATASET_CHECKPOINT_CYCLE');
    const checkpoint = byHash.get(currentHash);
    if (!checkpoint) fail('DATASET_CHECKPOINT_MISSING');
    visited.add(currentHash);
    if (checkpoint.status === 'revoked' || checkpoint.status === 'UNKNOWN' || checkpoint.lineage !== 'COMPLETE')
      fail('DATASET_CHECKPOINT_UNUSABLE');
    if (checkpoint.baseModelHash !== manifest.baseModelHash || checkpoint.tokenizerHash !== manifest.tokenizerHash)
      fail('DATASET_CHECKPOINT_MODEL');
    const epoch = manifest.authoritySnapshot;
    if (checkpoint.authority.id !== epoch.id || checkpoint.authority.generation !== epoch.generation ||
      checkpoint.authority.consentRevision !== epoch.consentRevision || checkpoint.authority.runtimeEpoch > epoch.runtimeEpoch)
      fail('DATASET_CHECKPOINT_EPOCH');
    const sources = new Set(checkpoint.sourceRefs.map(source => graph.resolve(source).id));
    if (!sources.size) fail('DATASET_CHECKPOINT_LINEAGE');
    for (const source of sources) {
      if (childSources && !childSources.has(source)) fail('DATASET_CHECKPOINT_LINEAGE');
      for (const ancestor of graph.ancestors(source)) if (!sources.has(ancestor)) fail('DATASET_CHECKPOINT_LINEAGE');
      inherited.add(source);
    }
    childSources = sources; currentHash = checkpoint.parentCheckpointHash;
  }
  if (visited.size !== checkpoints.length) fail('DATASET_UNUSED_CHECKPOINT');
  return inherited;
}

export type LearningDatasetValidation = Frozen<{
  status:'DECLARATION_VALID_ONLY'|'UNKNOWN'; assurance:'NOT_AUTHENTICATED'; execution:'NOT_AUTHORIZED';
  permissions:'UNKNOWN'; quality:'NOT_EVALUATED'; artifactBytes:'NOT_VERIFIED'; weightsForgetting:'NOT_PROVEN';
  codes:string[]; manifestDigest:string; rowCount:number; byteCount:number; train:number; eval:number;
}>;

export function validateLearningDatasetManifest(rawManifest:string, rawEvidence:string):LearningDatasetValidation {
  const manifest = checkedManifest(readJson(rawManifest, LEARNING_DATASET_LIMITS.manifestBytes));
  const evidence = shape(readJson(rawEvidence, LEARNING_DATASET_LIMITS.evidenceBytes), ['version','snapshot','checkpoints']);
  if (evidence.version !== 1) fail('DATASET_VERSION');
  const graph = checkedSnapshot(evidence.snapshot), snapshot = graph.snapshot;
  same(manifest.authoritySnapshot, snapshot.authority, 'DATASET_AUTHORITY_MISMATCH');
  if (manifest.asOf !== snapshot.asOf) fail('DATASET_TIME_MISMATCH');
  sameRefs(manifest.frozenSources, snapshot.closure.nodes.map(({ id, revision }) => ({ id, revision })), 'DATASET_FROZEN_SOURCES');
  const request = curationRequest(canonical(manifest.curation.request)), policy = curationPolicy(manifest.curation.policy);
  const curated = curateDeclarations(snapshot, request, policy).manifest;
  if (curated.manifestDigest !== manifest.curation.manifestDigest) fail('DATASET_CURATION_DIGEST');
  const inherited = checkpointSources(manifest, evidence.checkpoints, graph);
  const groups = new Map<string,GroupSplit>();
  const languageCoverage:Record<Language,number> = { zh:0, en:0, ja:0, mixed:0, unknown:0 };
  const textSplits = new Map<string,DatasetSplit>();
  let byteCount = 0, train = 0, evaluation = 0;
  for (const entry of manifest.rows) {
    const row:CurationManifest['rows'][number]|undefined = curated.rows[entry.curationIndex];
    if (!row || row.admission !== 'admitted' || row.split === 'quarantine') fail('DATASET_ROW_NOT_ADMITTED');
    const bytes = canonical(row) + '\n';
    if (entry.bytes !== Buffer.byteLength(bytes, 'utf8') || entry.sha256 !== tjHash(bytes)) fail('DATASET_ROW_DIGEST');
    byteCount += entry.bytes;
    const group = curated.groups.find(group => group.id === row.groupId)!;
    const textHash = tjHash(row.text), priorSplit = textSplits.get(textHash);
    if (priorSplit !== undefined && priorSplit !== row.split) fail('DATASET_TEXT_SPLIT_LEAKAGE');
    textSplits.set(textHash, row.split);
    if (row.split === 'eval' && group.rootEventRefs.some(source => inherited.has(source.id)))
      fail('DATASET_CHECKPOINT_SPLIT_LEAKAGE');
    groups.set(group.id, { groupId:group.id, rootEventRefs:sortedRefs(group.rootEventRefs), split:row.split });
    languageCoverage[row.language]++;
    if (row.split === 'train') train++; else evaluation++;
  }
  for (const event of snapshot.events) if (inherited.has(event.ref.id)) {
    if (event.evidence.occurredAt === null) fail('DATASET_CHECKPOINT_TIME_UNKNOWN');
    if (event.evidence.occurredAt >= policy.cutoff) fail('DATASET_CHECKPOINT_CHRONOLOGY');
  }
  if (!train) fail('DATASET_TRAIN_ROWS_REQUIRED');
  if (manifest.rowCount !== manifest.rows.length || manifest.byteCount !== byteCount) fail('DATASET_COUNTS');
  same(manifest.languageCoverage, languageCoverage, 'DATASET_LANGUAGE_COVERAGE');
  const sortGroups = (values:GroupSplit[]) => values.sort((left, right) => left.groupId < right.groupId ? -1 : left.groupId > right.groupId ? 1 : 0);
  same(sortGroups(manifest.rootGroupSplit.map(group => ({ ...group, rootEventRefs:sortedRefs(group.rootEventRefs) }))),
    sortGroups([...groups.values()]), 'DATASET_GROUP_SPLIT');
  const codes = ['PERMISSION_EVIDENCE_NOT_AUTHENTICATED', ...graph.codes];
  if (Object.values(manifest.permissionReferences).some(receipt => receipt === null)) codes.push('MISSING_PERMISSION_REFERENCE');
  if (languageCoverage.unknown) codes.push('UNKNOWN_LANGUAGE');
  return frozenCopy({ status:codes.length > 1 ? 'UNKNOWN' : 'DECLARATION_VALID_ONLY', assurance:'NOT_AUTHENTICATED',
    execution:'NOT_AUTHORIZED', permissions:'UNKNOWN', quality:'NOT_EVALUATED', artifactBytes:'NOT_VERIFIED',
    weightsForgetting:'NOT_PROVEN', codes, manifestDigest:manifest.manifestDigest,
    rowCount:manifest.rowCount, byteCount, train, eval:evaluation });
}
