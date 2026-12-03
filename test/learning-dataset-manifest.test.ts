import { syntheticTraceReference } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { MemoryRecord, SourceRef } from '../src/contracts.ts';
import { canonical } from '../src/curation-types.ts';
import type { CurationSnapshot } from '../src/curation-types.ts';
import { curateDeclarations } from '../src/curation-rules.ts';
import type { CurationRequest } from '../src/curation-rules.ts';
import { tjHash } from '../src/training-journal-format.ts';
import { MemoryStore } from '../src/store.ts';
import { CurationService } from '../src/curation.ts';
import { captureMemoryTrace, capturePerceptualMemorySource, traceProposalFields } from '../src/memory-trace.ts';
import { LEARNING_DATASET_LIMITS, validateLearningDatasetManifest } from '../src/learning-dataset-manifest.ts';
import type { LearningDatasetCheckpointEvidence, LearningDatasetEvidence, LearningDatasetManifest } from '../src/learning-dataset-manifest.ts';

type Mutable<Value> = Value extends object ? { -readonly [Key in keyof Value]:Mutable<Value[Key]> } : Value;
type Fixture = { manifest:LearningDatasetManifest; evidence:Mutable<LearningDatasetEvidence> };
const hash = (label:string) => tjHash('synthetic:' + label);
const ref = (id:string):SourceRef => ({ id, revision:1 });
const rejects = (operation:()=>unknown, code:string) => assert.throws(operation,
  (error:unknown) => error instanceof Error && error.message === code);
const validate = (candidate:Fixture) => validateLearningDatasetManifest(JSON.stringify(candidate.manifest), JSON.stringify(candidate.evidence));

function row(memoryIndex:number, split:'train'|'eval', patch:Partial<CurationRequest['rows'][number]> = {}):CurationRequest['rows'][number] {
  return { memoryIndex, rootIndex:0, variant:'original', language:'zh', split,
    annotation:{ origin:'synthetic', claimKey:null, polarity:'unspecified', condition:'', quotation:'direct',
      quotationSubject:null, uncertain:false }, ...patch };
}

function addEvent(snapshot:Mutable<CurationSnapshot>, id:string, occurredAt:number|null):void {
  snapshot.closure.nodes.push({ ...ref(id), type:'event', generation:snapshot.authority.generation,
    consentRevision:2, recordedAt:10, validFrom:null, validTo:null });
  snapshot.events.push({ ref:ref(id), evidence:{ speakerId:'synthetic-subject', speakerRole:'subject', mode:'self_report',
    selectedText:'合成原文 synthetic ' + id, occurredAt } });
}

function addMemory(snapshot:Mutable<CurationSnapshot>, id:string, parents:SourceRef[], roots = parents):void {
  const memory:Mutable<MemoryRecord> = { ...ref(id), scopeId:snapshot.authority.id, generation:snapshot.authority.generation,
    consentRevision:2, recordedAt:20, kind:'claim', statement:'SYNTHETIC DERIVED ' + id, basis:'self_report',
    validFrom:null, validTo:null, sourceRefs:structuredClone(parents) };
  snapshot.selected.push({ memory, contentKind:'derived_memory', rootEventRefs:structuredClone(roots) });
  snapshot.closure.nodes.push({ ...ref(id), type:'memory', generation:memory.generation,
    consentRevision:memory.consentRevision, recordedAt:memory.recordedAt, validFrom:null, validTo:null });
  snapshot.closure.edges.push(...parents.map(parent => ({ child:ref(id), parent:{ ...parent } })));
}

function setMemoryBasis(snapshot:Mutable<CurationSnapshot>, memoryIndex:number, basis:MemoryRecord['basis']):void {
  const memory = snapshot.selected[memoryIndex]!.memory;
  memory.basis = basis;
  memory.kind = basis === 'quotation' ? 'episode' : basis === 'inference' ? 'belief' : 'claim';
  memory.validTo = basis === 'inference' ? 6_000 : null;
  snapshot.closure.nodes.find(node => node.id === memory.id)!.validTo = memory.validTo;
}

function seal(manifest:LearningDatasetManifest):void {
  const { manifestDigest:previousDigest, ...body } = manifest;
  assert.equal(typeof previousDigest, 'string');
  manifest.manifestDigest = tjHash(canonical(body));
}

function bindCheckpoints(candidate:Fixture):void {
  const ordered = [...candidate.evidence.checkpoints].sort((left, right) => left.sha256 < right.sha256 ? -1 : left.sha256 > right.sha256 ? 1 : 0);
  candidate.manifest.checkpointLineageDigest = tjHash(canonical(ordered));
  seal(candidate.manifest);
}

function refresh(candidate:Fixture, indices = candidate.manifest.curation.request.rows.map((entry, index) => index)):void {
  const { manifest, evidence } = candidate, snapshot = evidence.snapshot;
  snapshot.counts = { selected:snapshot.selected.length, nodes:snapshot.closure.nodes.length,
    edges:snapshot.closure.edges.length, bytes:snapshot.counts.bytes || 262_144 };
  const curated = curateDeclarations(snapshot, manifest.curation.request, manifest.curation.policy).manifest;
  manifest.curation.manifestDigest = curated.manifestDigest;
  manifest.frozenSources = snapshot.closure.nodes.map(({ id, revision }) => ({ id, revision }));
  manifest.rows = indices.map(curationIndex => {
    const bytes = canonical(curated.rows[curationIndex]) + '\n';
    return { curationIndex, sha256:tjHash(bytes), bytes:Buffer.byteLength(bytes, 'utf8') };
  });
  manifest.rowCount = manifest.rows.length;
  manifest.byteCount = manifest.rows.reduce((total, entry) => total + entry.bytes, 0);
  manifest.languageCoverage = { zh:0, en:0, ja:0, mixed:0, unknown:0 };
  const groupIds = new Set<string>();
  manifest.rootGroupSplit = [];
  for (const index of indices) {
    const entry = curated.rows[index]!;
    manifest.languageCoverage[entry.language]++;
    if (groupIds.has(entry.groupId)) continue;
    const group = curated.groups.find(group => group.id === entry.groupId)!;
    groupIds.add(group.id);
    manifest.rootGroupSplit.push({ groupId:group.id, rootEventRefs:group.rootEventRefs.map(source => ({ ...source })),
      split:entry.requestedSplit === 'eval' ? 'eval' : 'train' });
  }
  bindCheckpoints(candidate);
}

function fixture():Fixture {
  const snapshot:Mutable<CurationSnapshot> = { version:1,
    authority:{ id:'synthetic-scope', generation:3, consentRevision:5, runtimeEpoch:7, learningAllowed:true },
    asOf:5_000, selected:[], events:[], closure:{ nodes:[], edges:[] }, counts:{ selected:0, nodes:0, edges:0, bytes:0 } };
  addEvent(snapshot, 'train-root', 100); addMemory(snapshot, 'train-memory', [ref('train-root')]);
  addEvent(snapshot, 'eval-root', 1_000); addMemory(snapshot, 'eval-memory', [ref('eval-root')]);
  const manifest:LearningDatasetManifest = { version:1, kind:'learning_dataset_manifest', id:'synthetic-dataset',
    manifestDigest:hash('placeholder'), authoritySnapshot:{ ...snapshot.authority }, asOf:snapshot.asOf, purpose:'reranker',
    curation:{ policy:{ version:1, curationVersion:'l1a-1', annotationVersion:'synthetic-1', selectionVersion:'selected-1', cutoff:1_000 },
      request:{ version:1, rows:[row(0, 'train'), row(1, 'eval', { language:'ja' })] }, manifestDigest:hash('placeholder') },
    modelVersion:'synthetic-model-v1', frozenSources:[], rows:[], rootGroupSplit:[],
    languageCoverage:{ zh:0, en:0, ja:0, mixed:0, unknown:0 }, rowCount:0, byteCount:0,
    baseModelHash:hash('base'), tokenizerHash:hash('tokenizer'), parentCheckpointHash:null,
    checkpointLineageDigest:hash('placeholder'), evaluationPolicyHash:hash('evaluation-policy'),
    permissionReferences:{ sourceLicenseReceiptHash:hash('source-license'), retentionReceiptHash:hash('retention'),
      trainingConsentReceiptHash:hash('training-consent'), modelLicenseReceiptHash:hash('model-license') } };
  const candidate:Fixture = { manifest, evidence:{ version:1, snapshot, checkpoints:[] } };
  refresh(candidate);
  return candidate;
}

function checkpoint(candidate:Fixture, name:string, sources:SourceRef[], parentCheckpointHash:string|null = null):LearningDatasetCheckpointEvidence {
  return { sha256:hash(name), parentCheckpointHash, baseModelHash:candidate.manifest.baseModelHash,
    tokenizerHash:candidate.manifest.tokenizerHash, authority:{ ...candidate.manifest.authoritySnapshot, runtimeEpoch:6 },
    sourceRefs:structuredClone(sources), status:'registered', lineage:'COMPLETE' };
}

function withCheckpoints():Fixture {
  const candidate = fixture(), ancestor = checkpoint(candidate, 'ancestor', [ref('train-root')]);
  const parent = checkpoint(candidate, 'parent', [ref('train-memory'), ref('train-root')], ancestor.sha256);
  candidate.evidence.checkpoints = [parent, ancestor]; candidate.manifest.parentCheckpointHash = parent.sha256;
  bindCheckpoints(candidate);
  return candidate;
}

test('supplied synthetic curation evidence binds exact rows and remains an unauthenticated declaration', () => {
  const candidate = fixture(), before = JSON.stringify(candidate), result = validate(candidate);
  assert.equal(result.status, 'UNKNOWN'); assert.equal(result.train, 1); assert.equal(result.eval, 1);
  assert.equal(result.rowCount, 2); assert.equal(result.byteCount, candidate.manifest.byteCount);
  assert.equal(result.assurance, 'NOT_AUTHENTICATED'); assert.equal(result.execution, 'NOT_AUTHORIZED');
  assert.equal(result.permissions, 'UNKNOWN'); assert.equal(result.artifactBytes, 'NOT_VERIFIED');
  assert.equal(result.quality, 'NOT_EVALUATED'); assert.equal(result.weightsForgetting, 'NOT_PROVEN');
  assert.deepEqual(result.codes, ['PERMISSION_EVIDENCE_NOT_AUTHENTICATED', 'UNKNOWN_SUBJECT_IDENTITY']);
  assert.equal(JSON.stringify(candidate), before); assert.ok(Object.isFrozen(result)); assert.ok(Object.isFrozen(result.codes));
  assert.equal(Object.isFrozen(candidate), false);
  assert.doesNotMatch(JSON.stringify(result), /synthetic-subject|synthetic-scope|SYNTHETIC DERIVED|合成原文/);
});

test('the unchanged Store and CurationService supply compatible synthetic evidence without a new authority', context => {
  const store = new MemoryStore(':memory:', { clock:{ wall:() => 5_000, monotonic:() => 0 } });
  context.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId:'synthetic', subjectId:'synthetic-subject',
    personaId:'synthetic', relationshipId:'synthetic' }), true);
  const source = store.acceptEvent(scope, { source:'synthetic', eventKey:'manifest-only', evidence:{ speakerId:'synthetic-subject',
    speakerRole:'subject', mode:'self_report', selectedText:'Synthetic explicitly selected text', occurredAt:100 } });
  const job = store.beginJob(scope, [source]), lease = store.claimLease(scope, job.id);
  store.propose(scope, job.id, lease.token, { kind:'claim', statement:'Synthetic derived statement',
    basis:'self_report', validFrom:null, validTo:null });
  const memory = { id:store.publish(scope, job.id, lease.token).id, revision:1 };
  const candidate = fixture(), service = new CurationService(store, candidate.manifest.curation.policy);
  candidate.manifest.curation.request.rows = [row(0, 'train', { language:'en' })];
  const binding = service.bind({ epoch:scope, publishedRefs:[memory] });
  const lint = service.lint(binding, JSON.stringify(candidate.manifest.curation.request));
  candidate.evidence.snapshot = structuredClone(lint.manifest.sources) as Mutable<CurationSnapshot>;
  candidate.manifest.authoritySnapshot = { ...lint.manifest.authority };
  candidate.manifest.asOf = lint.manifest.asOf;
  refresh(candidate);
  assert.equal(candidate.manifest.curation.manifestDigest, lint.manifest.manifestDigest);
  const before = store.snapshot();
  const result = validate(candidate);
  assert.equal(result.status, 'UNKNOWN');
  assert.deepEqual(result.codes, ['PERMISSION_EVIDENCE_NOT_AUTHENTICATED', 'UNKNOWN_SUBJECT_IDENTITY']);
  assert.deepEqual(store.snapshot(), before);
});

test('canonical identities are independent of object key order and include every manifest declaration', () => {
  const candidate = fixture();
  const reversed = Object.fromEntries(Object.entries(candidate.manifest).reverse());
  assert.deepEqual(validateLearningDatasetManifest(JSON.stringify(reversed), JSON.stringify(candidate.evidence)), validate(candidate));
  for (const key of ['modelVersion','baseModelHash','tokenizerHash','evaluationPolicyHash','id'] as const) {
    const changed = structuredClone(candidate); changed.manifest[key] = key.endsWith('Hash') ? hash('changed') : 'changed';
    rejects(() => validate(changed), 'DATASET_MANIFEST_DIGEST');
  }
  candidate.manifest.curation.request.rows[0]!.annotation.uncertain = true;
  seal(candidate.manifest); rejects(() => validate(candidate), 'DATASET_CURATION_DIGEST');
});

test('null receipt identities and unknown language stay UNKNOWN, while missing fields are refused', () => {
  for (const key of Object.keys(fixture().manifest.permissionReferences) as Array<keyof LearningDatasetManifest['permissionReferences']>) {
    const candidate = fixture(); candidate.manifest.permissionReferences[key] = null; seal(candidate.manifest);
    const result = validate(candidate); assert.equal(result.status, 'UNKNOWN'); assert.ok(result.codes.includes('MISSING_PERMISSION_REFERENCE'));
    assert.equal(result.execution, 'NOT_AUTHORIZED');
    Reflect.deleteProperty(candidate.manifest.permissionReferences, key);
    rejects(() => validate(candidate), 'WF1_FIELDS');
  }
  const candidate = fixture(); candidate.manifest.curation.request.rows[0]!.language = 'unknown'; refresh(candidate);
  assert.equal(validate(candidate).status, 'UNKNOWN'); assert.ok(validate(candidate).codes.includes('UNKNOWN_LANGUAGE'));
  candidate.manifest.languageCoverage.unknown = 0; candidate.manifest.languageCoverage.en = 1; seal(candidate.manifest);
  rejects(() => validate(candidate), 'DATASET_LANGUAGE_COVERAGE');
});

test('JSON rejects duplicate decoded keys, noninteger spellings, surrogates and unknown authority fields', () => {
  const candidate = fixture(), rawManifest = JSON.stringify(candidate.manifest), rawEvidence = JSON.stringify(candidate.evidence);
  rejects(() => validateLearningDatasetManifest(rawManifest.replace('"version":1', '"version":1,"\\u0076ersion":1'), rawEvidence), 'WF1_DUPLICATE_KEY');
  rejects(() => validateLearningDatasetManifest(rawManifest, rawEvidence.replace('"version":1', '"version":1,"version":1')), 'WF1_DUPLICATE_KEY');
  rejects(() => validateLearningDatasetManifest(rawManifest.replace('"version":1', '"version":1e0'), rawEvidence), 'WF1_NUMBER');
  rejects(() => validateLearningDatasetManifest(rawManifest.replace('synthetic-dataset', '\\ud800'), rawEvidence), 'WF1_UNICODE');
  Object.assign(candidate.manifest.authoritySnapshot, { grant:true });
  rejects(() => validate(candidate), 'WF1_FIELDS');
});

const shapeCases:Array<[string, (candidate:Fixture)=>void]> = [
  ['manifest', candidate => { Object.assign(candidate.manifest, { trainingReady:true }); }],
  ['row', candidate => { Object.assign(candidate.manifest.rows[0]!, { split:'eval' }); }],
  ['group', candidate => { Object.assign(candidate.manifest.rootGroupSplit[0]!, { trusted:true }); }],
  ['policy', candidate => { Object.assign(candidate.manifest.curation.policy, { authorize:true }); }],
  ['evidence', candidate => { Object.assign(candidate.evidence, { current:true }); }],
  ['node', candidate => { Object.assign(candidate.evidence.snapshot.closure.nodes[0]!, { revoked:false }); }],
  ['selected memory', candidate => { Object.assign(candidate.evidence.snapshot.selected[0]!.memory, { authentic:true }); }],
];
for (const [name, mutate] of shapeCases) test(`closed shape rejects extra ${name} fields`, () => {
  const candidate = fixture(); mutate(candidate); seal(candidate.manifest);
  assert.throws(() => validate(candidate));
});

test('source generation, consent, runtime and asOf cannot drift from the frozen declaration', () => {
  for (const key of ['generation','consentRevision','runtimeEpoch','id'] as const) {
    const candidate = fixture();
    if (key === 'id') candidate.manifest.authoritySnapshot.id = 'other-scope';
    else candidate.manifest.authoritySnapshot[key]++;
    seal(candidate.manifest); rejects(() => validate(candidate), 'DATASET_AUTHORITY_MISMATCH');
  }
  const candidate = fixture(); candidate.manifest.asOf++; seal(candidate.manifest);
  rejects(() => validate(candidate), 'DATASET_TIME_MISMATCH');
  Object.assign(candidate.evidence.snapshot.authority, { learningAllowed:false });
  rejects(() => validate(candidate), 'DATASET_LEARNING_NOT_ALLOWED');
});

test('source revision and transitive root/parent sets must exactly match supplied closure', () => {
  const cases:Array<[(candidate:Fixture)=>void, string]> = [
    [candidate => { candidate.evidence.snapshot.closure.edges[0]!.parent.revision++; }, 'DATASET_SOURCE_REFERENCE'],
    [candidate => { candidate.evidence.snapshot.selected[0]!.rootEventRefs = [ref('eval-root')]; }, 'DATASET_ROOT_SET'],
    [candidate => { candidate.evidence.snapshot.selected[0]!.memory.sourceRefs = [ref('eval-root')]; }, 'DATASET_PARENT_SET'],
    [candidate => { candidate.evidence.snapshot.events.pop(); }, 'DATASET_EVENT_SET'],
    [candidate => { candidate.evidence.snapshot.closure.nodes[0]!.generation++; }, 'DATASET_SOURCE_EPOCH'],
    [candidate => { candidate.evidence.snapshot.closure.nodes[0]!.consentRevision = 6; }, 'DATASET_SOURCE_EPOCH'],
    [candidate => { candidate.evidence.snapshot.selected[0]!.memory.scopeId = 'other'; }, 'DATASET_SOURCE_REFERENCE'],
    [candidate => { candidate.manifest.frozenSources.pop(); seal(candidate.manifest); }, 'DATASET_FROZEN_SOURCES'],
  ];
  for (const [mutate, code] of cases) { const candidate = fixture(); mutate(candidate); rejects(() => validate(candidate), code); }
  assert.equal(validate(fixture()).status, 'UNKNOWN');
});

test('cycles, missing parents, event parents, duplicate edges and unreachable evidence are refused', () => {
  const cases:Array<[(candidate:Fixture)=>void, string]> = [
    [candidate => { candidate.evidence.snapshot.closure.edges.push({ child:ref('train-memory'), parent:ref('train-memory') }); }, 'DATASET_SOURCE_CYCLE'],
    [candidate => { candidate.evidence.snapshot.closure.edges[0]!.parent = ref('missing'); }, 'DATASET_SOURCE_REFERENCE'],
    [candidate => { candidate.evidence.snapshot.closure.edges.push({ child:ref('train-root'), parent:ref('train-memory') }); }, 'DATASET_EVENT_PARENT'],
    [candidate => { candidate.evidence.snapshot.closure.edges.push(structuredClone(candidate.evidence.snapshot.closure.edges[0]!)); }, 'DATASET_DUPLICATE'],
    [candidate => { addEvent(candidate.evidence.snapshot, 'unreachable', 50); }, 'DATASET_UNUSED_SOURCE'],
    [candidate => { candidate.evidence.snapshot.closure.edges.shift(); }, 'DATASET_EVENT_ROOT_REQUIRED'],
  ];
  for (const [mutate, code] of cases) { const candidate = fixture(); mutate(candidate); rejects(() => validate(candidate), code); }
});

test('source validity uses supplied asOf and never repairs expiry or future validity', () => {
  for (const [validFrom, validTo] of [[null, 5_000], [5_001, null]] as const) {
    const candidate = fixture(), node = candidate.evidence.snapshot.closure.nodes.find(node => node.id === 'train-memory')!;
    node.validFrom = validFrom; node.validTo = validTo;
    rejects(() => validate(candidate), 'DATASET_SOURCE_TIME');
  }
  const candidate = fixture(); candidate.evidence.snapshot.counts.bytes = 1;
  rejects(() => validate(candidate), 'DATASET_SOURCE_COUNTS');
});

for (const basis of ['self_report','observation','quotation'] as const) {
  test(basis + ' checks every supplied event root even beyond a metadata-only ancestor', () => {
    for (const mode of ['self_report','observation','quotation','inference'] as const) {
      if (mode === basis) continue;
      const candidate = fixture(), snapshot = candidate.evidence.snapshot;
      snapshot.events[0]!.evidence.mode = basis;
      setMemoryBasis(snapshot, 0, basis);
      addEvent(snapshot, 'extra-root', 100);
      snapshot.events[2]!.evidence.mode = mode;
      addMemory(snapshot, 'hidden-memory', [ref('extra-root')]);
      snapshot.selected.pop();
      snapshot.selected[0]!.memory.sourceRefs.push(ref('hidden-memory'));
      snapshot.selected[0]!.rootEventRefs.push(ref('extra-root'));
      snapshot.closure.edges.push({ child:ref('train-memory'), parent:ref('hidden-memory') });
      if (basis === 'quotation') Object.assign(candidate.manifest.curation.request.rows[0]!.annotation,
        { quotation:'quotation', quotationSubject:'synthetic-quoted-subject' });
      refresh(candidate);
      rejects(() => validate(candidate), basis === 'self_report' ? 'SPEAKER_MISMATCH' : 'EVIDENCE_MISMATCH');
    }
  });

  test(basis + ' rejects a supplied incompatible ancestor body beyond a missing body without exporting that ancestor', () => {
    const candidate = fixture(), snapshot = candidate.evidence.snapshot;
    snapshot.events[0]!.evidence.mode = basis;
    setMemoryBasis(snapshot, 0, 'inference');
    addMemory(snapshot, 'hidden-memory', [ref('train-memory')], [ref('train-root')]);
    addMemory(snapshot, 'leaf-memory', [ref('hidden-memory')], [ref('train-root')]);
    setMemoryBasis(snapshot, 3, basis);
    snapshot.selected = [snapshot.selected[3]!, snapshot.selected[1]!, snapshot.selected[0]!];
    candidate.manifest.curation.request.rows = [row(0, 'train'), row(1, 'eval')];
    if (basis === 'quotation') Object.assign(candidate.manifest.curation.request.rows[0]!.annotation,
      { quotation:'quotation', quotationSubject:'synthetic-quoted-subject' });
    refresh(candidate);
    rejects(() => validate(candidate), basis === 'self_report' ? 'SPEAKER_MISMATCH' : 'EVIDENCE_MISMATCH');
  });
}

for (const basis of ['self_report','observation','quotation','inference'] as const) {
  test(basis + ' preserves consistent supplied ancestry and reports omitted memory bodies as UNKNOWN', () => {
    const candidate = fixture(), snapshot = candidate.evidence.snapshot;
    const sourceBasis = basis === 'inference' ? 'quotation' : basis;
    for (const [index, event] of snapshot.events.entries()) {
      event.evidence.mode = sourceBasis;
      event.evidence.speakerRole = sourceBasis === 'self_report' ? 'subject' : sourceBasis === 'quotation' ? 'third_party' : 'sensor';
      if (sourceBasis !== 'self_report') event.evidence.speakerId = 'synthetic-source-' + index;
      setMemoryBasis(snapshot, index, sourceBasis);
    }
    addMemory(snapshot, 'leaf-memory', [ref('train-memory')], [ref('train-root')]);
    setMemoryBasis(snapshot, 2, basis);
    candidate.manifest.curation.request.rows = [row(2, 'train'), row(1, 'eval')];
    if (sourceBasis === 'quotation') for (const entry of candidate.manifest.curation.request.rows)
      Object.assign(entry.annotation, { quotation:'quotation', quotationSubject:'synthetic-quoted-subject' });
    refresh(candidate);
    const complete = validate(candidate), subjectCodes = sourceBasis === 'self_report' ? ['UNKNOWN_SUBJECT_IDENTITY'] : [];
    assert.equal(complete.status, subjectCodes.length ? 'UNKNOWN' : 'DECLARATION_VALID_ONLY');
    assert.deepEqual(complete.codes, ['PERMISSION_EVIDENCE_NOT_AUTHENTICATED', ...subjectCodes]);
    assert.equal(complete.train, 1); assert.equal(complete.eval, 1);
    assert.equal(complete.execution, 'NOT_AUTHORIZED'); assert.equal(complete.assurance, 'NOT_AUTHENTICATED');
    snapshot.selected.shift();
    for (const entry of candidate.manifest.curation.request.rows) entry.memoryIndex--;
    refresh(candidate);
    const incomplete = validate(candidate);
    assert.equal(incomplete.status, 'UNKNOWN');
    assert.deepEqual(incomplete.codes, ['PERMISSION_EVIDENCE_NOT_AUTHENTICATED', ...subjectCodes, 'UNKNOWN_ANCESTOR_MEMORY']);
    assert.equal(incomplete.train, 1); assert.equal(incomplete.eval, 1);
    assert.equal(incomplete.execution, 'NOT_AUTHORIZED'); assert.equal(incomplete.permissions, 'UNKNOWN');
  });
}

test('a consistent subject declaration including one equal to the scope ID never authenticates subject identity', () => {
  for (const speakerId of ['synthetic-unverified-subject','synthetic-scope']) {
    const candidate = fixture();
    for (const event of candidate.evidence.snapshot.events) event.evidence.speakerId = speakerId;
    refresh(candidate);
    const result = validate(candidate);
    assert.equal(result.status, 'UNKNOWN');
    assert.deepEqual(result.codes, ['PERMISSION_EVIDENCE_NOT_AUTHENTICATED', 'UNKNOWN_SUBJECT_IDENTITY']);
    assert.equal(result.assurance, 'NOT_AUTHENTICATED'); assert.equal(result.execution, 'NOT_AUTHORIZED');
  }
});

test('conflicting subject identities in one declared scope are refused across separate roots', () => {
  for (const basis of ['self_report','observation'] as const) {
    const candidate = fixture(), snapshot = candidate.evidence.snapshot;
    for (const [index, event] of snapshot.events.entries()) {
      event.evidence.mode = basis;
      setMemoryBasis(snapshot, index, basis);
    }
    snapshot.events[1]!.evidence.speakerId = 'synthetic-other-subject';
    refresh(candidate);
    rejects(() => validate(candidate), 'SPEAKER_MISMATCH');
  }
});

test('a valid diamond preserves transitive roots across original and translated rows', () => {
  const candidate = fixture(), snapshot = candidate.evidence.snapshot;
  addMemory(snapshot, 'left-memory', [ref('train-memory')], [ref('train-root')]);
  addMemory(snapshot, 'right-memory', [ref('train-memory')], [ref('train-root')]);
  addMemory(snapshot, 'diamond-memory', [ref('left-memory'), ref('right-memory')], [ref('train-root')]);
  candidate.manifest.curation.request.rows.push(row(4, 'train', { variant:'translation', language:'en', derivedText:'Synthetic translated text' }));
  const parent = checkpoint(candidate, 'diamond-checkpoint',
    ['diamond-memory','left-memory','right-memory','train-memory','train-root'].map(ref));
  candidate.evidence.checkpoints = [parent]; candidate.manifest.parentCheckpointHash = parent.sha256;
  refresh(candidate);
  const result = validate(candidate);
  assert.equal(result.train, 2); assert.equal(result.eval, 1); assert.equal(candidate.manifest.rootGroupSplit.length, 2);
  assert.deepEqual(candidate.manifest.languageCoverage, { zh:1, en:1, ja:1, mixed:0, unknown:0 });
});

test('same-source translations, omitted bridges and conflicting duplicate rows cannot hide split leakage', () => {
  const candidate = fixture(), snapshot = candidate.evidence.snapshot;
  snapshot.events[1]!.evidence.occurredAt = 200;
  addMemory(snapshot, 'bridge-memory', [ref('train-root'), ref('eval-root')]);
  candidate.manifest.curation.request.rows[1] = row(1, 'eval', { variant:'translation', language:'en', derivedText:'Synthetic translation' });
  refresh(candidate, [0]); rejects(() => validate(candidate), 'DATASET_ROW_NOT_ADMITTED');
  const duplicate = fixture();
  duplicate.manifest.curation.request.rows.push(row(0, 'eval'));
  refresh(duplicate, [0, 1]); rejects(() => validate(duplicate), 'DATASET_ROW_NOT_ADMITTED');
});

test('unknown event time and groups crossing cutoff cannot become training rows', () => {
  for (const occurredAt of [null, 1_000]) {
    const candidate = fixture(); addEvent(candidate.evidence.snapshot, 'extra-root', occurredAt);
    addMemory(candidate.evidence.snapshot, 'bridge-memory', [ref('train-root'), ref('extra-root')]);
    refresh(candidate); rejects(() => validate(candidate), 'DATASET_ROW_NOT_ADMITTED');
  }
});

test('declared contradictions are reused without promoting uncertainty or changing attribution', () => {
  const candidate = fixture(); candidate.evidence.snapshot.events[1]!.evidence.occurredAt = 200;
  candidate.manifest.curation.request.rows[1]!.split = 'train';
  for (const [index, polarity] of (['affirmed','negated'] as const).entries()) {
    Object.assign(candidate.manifest.curation.request.rows[index]!.annotation, { claimKey:'synthetic-claim', polarity });
  }
  refresh(candidate); rejects(() => validate(candidate), 'DATASET_ROW_NOT_ADMITTED');
  candidate.manifest.curation.request.rows[1]!.annotation.uncertain = true; refresh(candidate);
  assert.equal(validate(candidate).train, 2); assert.equal(validate(candidate).quality, 'NOT_EVALUATED');
  candidate.manifest.curation.request.rows[1]!.annotation.condition = null; refresh(candidate);
  rejects(() => validate(candidate), 'DATASET_ROW_NOT_ADMITTED');
});

test('changing a contradictory self report to observation cannot evade quarantine with recomputed hashes', () => {
  const candidate = fixture();
  candidate.evidence.snapshot.events[1]!.evidence.occurredAt = 200;
  candidate.manifest.curation.request.rows[1]!.split = 'train';
  for (const [index, polarity] of (['affirmed','negated'] as const).entries())
    Object.assign(candidate.manifest.curation.request.rows[index]!.annotation, { claimKey:'synthetic-claim', polarity });
  refresh(candidate);
  rejects(() => validate(candidate), 'DATASET_ROW_NOT_ADMITTED');
  candidate.evidence.snapshot.selected[1]!.memory.basis = 'observation';
  refresh(candidate);
  const curated = curateDeclarations(candidate.evidence.snapshot, candidate.manifest.curation.request, candidate.manifest.curation.policy);
  assert.equal(curated.manifest.counts.train, 2);
  rejects(() => validate(candidate), 'EVIDENCE_MISMATCH');
});

test('identical text from separate roots cannot cross train/eval even when provenance differs', () => {
  const candidate = fixture();
  candidate.evidence.snapshot.events[1]!.evidence.selectedText = candidate.evidence.snapshot.events[0]!.evidence.selectedText;
  refresh(candidate); rejects(() => validate(candidate), 'DATASET_TEXT_SPLIT_LEAKAGE');
});

test('row identities, byte totals, coverage and split summaries cannot be self asserted', () => {
  const cases:Array<[(candidate:Fixture)=>void, string]> = [
    [candidate => { candidate.manifest.rows[0]!.sha256 = hash('wrong-row'); }, 'DATASET_ROW_DIGEST'],
    [candidate => { candidate.manifest.rows[0]!.bytes++; }, 'DATASET_ROW_DIGEST'],
    [candidate => { candidate.manifest.rows[0]!.curationIndex = 127; }, 'DATASET_ROW_NOT_ADMITTED'],
    [candidate => { candidate.manifest.rows.push(structuredClone(candidate.manifest.rows[0]!)); }, 'DATASET_DUPLICATE'],
    [candidate => { candidate.manifest.byteCount++; }, 'DATASET_COUNTS'],
    [candidate => { candidate.manifest.rowCount++; }, 'DATASET_COUNTS'],
    [candidate => { candidate.manifest.languageCoverage.en++; }, 'DATASET_LANGUAGE_COVERAGE'],
    [candidate => { candidate.manifest.rootGroupSplit[0]!.split = 'eval'; }, 'DATASET_GROUP_SPLIT'],
    [candidate => { candidate.manifest.rootGroupSplit[0]!.rootEventRefs = [ref('eval-root')]; }, 'DATASET_GROUP_SPLIT'],
  ];
  for (const [mutate, code] of cases) { const candidate = fixture(); mutate(candidate); seal(candidate.manifest); rejects(() => validate(candidate), code); }
  const candidate = fixture(); refresh(candidate, [1]); rejects(() => validate(candidate), 'DATASET_TRAIN_ROWS_REQUIRED');
});

test('complete supplied checkpoint chain inherits exact sources without becoming an activation receipt', () => {
  const candidate = withCheckpoints(), result = validate(candidate);
  assert.equal(result.status, 'UNKNOWN'); assert.equal(result.execution, 'NOT_AUTHORIZED');
  assert.deepEqual(result.codes, ['PERMISSION_EVIDENCE_NOT_AUTHENTICATED', 'UNKNOWN_SUBJECT_IDENTITY']);
  assert.equal(result.artifactBytes, 'NOT_VERIFIED'); assert.equal(result.weightsForgetting, 'NOT_PROVEN');
  candidate.evidence.checkpoints.reverse(); assert.deepEqual(validate(candidate), result);
});

test('checkpoint omission, cycle, stale revisions, model mismatch and incomplete inheritance fail closed', () => {
  const cases:Array<[(candidate:Fixture)=>void, string]> = [
    [candidate => { candidate.evidence.checkpoints.pop(); }, 'DATASET_CHECKPOINT_MISSING'],
    [candidate => { candidate.evidence.checkpoints[1]!.parentCheckpointHash = candidate.evidence.checkpoints[0]!.sha256; }, 'DATASET_CHECKPOINT_CYCLE'],
    [candidate => { candidate.evidence.checkpoints[0]!.sourceRefs[0]!.revision++; }, 'DATASET_SOURCE_REFERENCE'],
    [candidate => { candidate.evidence.checkpoints[0]!.sourceRefs = [ref('train-memory')]; }, 'DATASET_CHECKPOINT_LINEAGE'],
    [candidate => { candidate.evidence.checkpoints[0]!.sourceRefs = [ref('eval-root')]; }, 'DATASET_CHECKPOINT_LINEAGE'],
    [candidate => { candidate.evidence.checkpoints[0]!.baseModelHash = hash('other-model'); }, 'DATASET_CHECKPOINT_MODEL'],
    [candidate => { candidate.evidence.checkpoints[0]!.tokenizerHash = hash('other-tokenizer'); }, 'DATASET_CHECKPOINT_MODEL'],
    [candidate => { candidate.evidence.checkpoints[0]!.authority.consentRevision--; }, 'DATASET_CHECKPOINT_EPOCH'],
    [candidate => { candidate.evidence.checkpoints[0]!.authority.generation--; }, 'DATASET_CHECKPOINT_EPOCH'],
    [candidate => { candidate.evidence.checkpoints[0]!.authority.runtimeEpoch = 8; }, 'DATASET_CHECKPOINT_EPOCH'],
    [candidate => { candidate.evidence.checkpoints.push(checkpoint(candidate, 'unrelated', [ref('train-root')])); }, 'DATASET_UNUSED_CHECKPOINT'],
  ];
  for (const [mutate, code] of cases) {
    const candidate = withCheckpoints(); mutate(candidate); bindCheckpoints(candidate); rejects(() => validate(candidate), code);
  }
});

test('revoked and UNKNOWN checkpoints are refused without claiming forgetting', () => {
  for (const status of ['revoked','UNKNOWN'] as const) {
    const candidate = withCheckpoints(); candidate.evidence.checkpoints[0]!.status = status;
    bindCheckpoints(candidate);
    rejects(() => validate(candidate), 'DATASET_CHECKPOINT_UNUSABLE');
  }
  const candidate = withCheckpoints(); candidate.evidence.checkpoints[0]!.lineage = 'UNKNOWN';
  bindCheckpoints(candidate);
  rejects(() => validate(candidate), 'DATASET_CHECKPOINT_UNUSABLE');
});

test('inherited training roots cannot enter an evaluation group through another selected memory', () => {
  const candidate = withCheckpoints();
  candidate.evidence.checkpoints[0]!.sourceRefs.push(ref('eval-root'));
  bindCheckpoints(candidate);
  rejects(() => validate(candidate), 'DATASET_CHECKPOINT_SPLIT_LEAKAGE');
});

test('checkpoint evidence is frozen by digest and inherited training must precede the declared cutoff', () => {
  const changed = withCheckpoints(); changed.evidence.checkpoints[0]!.status = 'active';
  rejects(() => validate(changed), 'DATASET_CHECKPOINT_DIGEST');
  for (const occurredAt of [null, 1_000]) {
    const candidate = withCheckpoints(); addEvent(candidate.evidence.snapshot, 'inherited-root', occurredAt);
    addMemory(candidate.evidence.snapshot, 'inherited-memory', [ref('inherited-root')]);
    candidate.evidence.checkpoints[0]!.sourceRefs.push(ref('inherited-root'));
    refresh(candidate);
    rejects(() => validate(candidate), occurredAt === null ? 'DATASET_CHECKPOINT_TIME_UNKNOWN' : 'DATASET_CHECKPOINT_CHRONOLOGY');
  }
});

test('bounded parser and per-collection limits reject before curation or lineage work', () => {
  const candidate = fixture(), rawManifest = JSON.stringify(candidate.manifest), rawEvidence = JSON.stringify(candidate.evidence);
  const paddedManifest = rawManifest + ' '.repeat(LEARNING_DATASET_LIMITS.manifestBytes - Buffer.byteLength(rawManifest));
  assert.equal(validateLearningDatasetManifest(paddedManifest, rawEvidence).rowCount, 2);
  rejects(() => validateLearningDatasetManifest(paddedManifest + ' ', rawEvidence), 'WF1_JSON_LIMIT');
  rejects(() => validateLearningDatasetManifest(rawManifest, rawEvidence + ' '.repeat(LEARNING_DATASET_LIMITS.evidenceBytes)), 'WF1_JSON_LIMIT');
  rejects(() => validateLearningDatasetManifest('['.repeat(18) + ']'.repeat(18), rawEvidence), 'WF1_JSON_LIMIT');
  const tooManyRows = fixture(); tooManyRows.manifest.rows = Array.from({ length:129 }, () => ({ ...candidate.manifest.rows[0]! }));
  seal(tooManyRows.manifest); rejects(() => validate(tooManyRows), 'WF1_LIMIT');
  const tooManyCheckpoints = fixture();
  tooManyCheckpoints.evidence.checkpoints = Array.from({ length:17 }, (entry, index) => checkpoint(candidate, 'checkpoint-' + index, [ref('train-root')]));
  rejects(() => validate(tooManyCheckpoints), 'WF1_LIMIT');
  const oversizedCount = fixture(); oversizedCount.manifest.byteCount = LEARNING_DATASET_LIMITS.datasetBytes + 1;
  seal(oversizedCount.manifest); rejects(() => validate(oversizedCount), 'WF1_NUMBER');
  for (const collection of ['selected','nodes','edges'] as const) {
    const oversized = fixture(), snapshot = oversized.evidence.snapshot;
    if (collection === 'selected') snapshot.selected = Array.from({ length:33 }, () => structuredClone(snapshot.selected[0]!));
    if (collection === 'nodes') snapshot.closure.nodes = Array.from({ length:129 }, () => ({ ...snapshot.closure.nodes[0]! }));
    if (collection === 'edges') snapshot.closure.edges = Array.from({ length:513 }, () => structuredClone(snapshot.closure.edges[0]!));
    rejects(() => validate(oversized), 'WF1_LIMIT');
  }
});

test('published perceptual traces remain validated curation evidence without inventing event time or original text', context => {
  const store = new MemoryStore(':memory:', { schemaVersion:3, clock:{ wall:() => 5_000, monotonic:() => 0 } });
  context.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId:'synthetic', subjectId:'synthetic-subject',
    personaId:'synthetic', relationshipId:'trace-manifest' }), true);
  const legacySource = store.acceptEvent(scope, { source:'synthetic', eventKey:'manifest-train', evidence:{ speakerId:'synthetic-subject',
    speakerRole:'subject', mode:'self_report', selectedText:'Synthetic explicitly selected training text', occurredAt:100 } });
  const job = store.beginJob(scope, [legacySource]), lease = store.claimLease(scope, job.id);
  store.propose(scope, job.id, lease.token, { kind:'claim', statement:'Synthetic derived training statement',
    basis:'self_report', validFrom:null, validTo:null });
  const legacyMemory = { id:store.publish(scope, job.id, lease.token).id, revision:1 };
  const trace = captureMemoryTrace({ version:1, kind:'memory_trace', referenceDigest: syntheticTraceReference, qualification:'MODEL_CLAIMS_NOT_VERIFIED',
    statement:'Synthetic unit location is room', language:'en', semanticKind:'fact',
    semantics:{ subject:{ text:'Synthetic unit', kind:'named' }, relation:'location',
      value:{ kind:'text', text:'room', unit:null }, polarity:'positive', modality:'asserted' },
    validFromDay:'1970-01-01', validToDay:null,
    source:{ kind:'percept_record_ref', journalId:'synthetic-journal', bodyId:'synthetic-body', session:'synthetic-session',
      sequence:1, historyIndex:0, percept:'heard', readAction:null, contentSha256:hash('synthetic percept'), contentUnits:8,
      receivedAtMs:1_000, observedAtMs:null },
    formationSha256:hash('formation'), extractionRecipeSha256:hash('recipe'),
    contributors:[{ itemId:0, op:'assert', targets:[], spans:[{ start:0, end:8, quoteSha256:hash('quote') }] }] });
  const source = capturePerceptualMemorySource({ version:1, kind:'perceptual_memory_source', referenceDigest: syntheticTraceReference, record:trace.source,
    formationSha256:trace.formationSha256, extractionRecipeSha256:trace.extractionRecipeSha256,
    topology:[{ id:0, op:'assert', targets:[] }], rejected:[], suppressedItemIds:[], approvedItemIds:[0], invalidations:[] });
  const published = store.publishApprovedPerceptualMemories(store.beginRun(scope), {
    source, items:[{ itemId:0, proposal:{ ...traceProposalFields(trace), trace } }] });
  const candidate = fixture(), service = new CurationService(store, candidate.manifest.curation.policy);
  // Retain both selected memories in the exact evidence graph; only the legacy row has a known event time.
  candidate.manifest.curation.request.rows = [row(0, 'train', { language:'en' })];
  const binding = service.bind({ epoch:scope, publishedRefs:[legacyMemory, published.results[0]!.ref] });
  const lint = service.lint(binding, JSON.stringify(candidate.manifest.curation.request));
  candidate.evidence.snapshot = structuredClone(lint.manifest.sources) as Mutable<CurationSnapshot>;
  candidate.manifest.authoritySnapshot = { ...lint.manifest.authority }; candidate.manifest.asOf = lint.manifest.asOf;
  refresh(candidate); assert.equal(validate(candidate).status, 'UNKNOWN');
  const nativeIndex = candidate.evidence.snapshot.selected.findIndex(item => item.memory.id === published.results[0]!.ref.id);
  assert(nativeIndex >= 0); assert.deepEqual(candidate.evidence.snapshot.selected[nativeIndex]!.memory.trace, trace);
  const quarantined = curateDeclarations(lint.manifest.sources,
    { version:1, rows:[row(nativeIndex, 'train', { language:'en' })] }, candidate.manifest.curation.policy).manifest.rows[0]!;
  assert.equal(quarantined.admission, 'quarantined'); assert(quarantined.codes.includes('UNKNOWN_EVENT_TIME'));
  assert.equal(quarantined.provenance.occurredAt, null);
  const malformed = structuredClone(candidate);
  assert(malformed.evidence.snapshot.selected[nativeIndex]!.memory.trace?.version === 1);
  malformed.evidence.snapshot.selected[nativeIndex]!.memory.trace!.source.contentSha256 = 'malformed';
  assert.throws(() => validate(malformed), /WF1_DIGEST/);
  const wrongSource = structuredClone(candidate);
  assert(wrongSource.evidence.snapshot.selected[nativeIndex]!.memory.trace?.version === 1);
  wrongSource.evidence.snapshot.selected[nativeIndex]!.memory.trace!.source.session = 'not-the-approved-native-source';
  assert.throws(() => validate(wrongSource), /MEMORY_TRACE_INVALID/);
  const missing = structuredClone(candidate); delete missing.evidence.snapshot.selected[nativeIndex]!.memory.trace;
  assert.throws(() => validate(missing), /DATASET_TRACE_SOURCE/);
});
