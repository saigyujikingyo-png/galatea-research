// Manual execution only; use a fresh external TEMP/TMP directory and retain the printed fixture roots.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { MemoryStore } from '../src/store.ts';
import { CoreError } from '../src/validation.ts';
import { RETRIEVAL_LIMITS } from '../src/retrieval-types.ts';
import type { Epoch, EventInput, Job, Proposal, Receipt, SourceRef } from '../src/contracts.ts';

const identity = { tenantId:'synthetic', subjectId:'subject', personaId:'persona', relationshipId:'private' };
const eventInput = (eventKey:string):EventInput => ({ source:'synthetic-selected', eventKey,
  evidence:{ speakerId:'synthetic-author', speakerRole:'third_party', mode:'quotation',
    selectedText:`SYNTHETIC evidence ${eventKey}`, occurredAt:null } });
const belief = (statement = 'SYNTHETIC prior inference', validTo = 10_000):Proposal =>
  ({ kind:'belief', basis:'inference', statement, validFrom:null, validTo });
const asRef = ({ id, revision }:SourceRef):SourceRef => ({ id, revision });
const code = (expected:string) => (error:unknown) => error instanceof CoreError && error.code === expected;

function fixture(t:TestContext, learning = false) {
  const root = mkdtempSync(join(tmpdir(), 'galatea-selected-reinterpretation-'));
  t.diagnostic(`Synthetic SQLite fixture retained: ${root}`);
  let wall = 1_000, checkpoints = 0, sample:(() => number)|null = null;
  const clock = { wall:() => sample === null ? wall : sample(), monotonic:() => 0 };
  const store = new MemoryStore(':memory:', { clock, persist(image) {
    checkpoints++; writeFileSync(join(root, 'store.sqlite'), image);
  } });
  t.after(() => store.close());
  const initial = store.ensureScope(identity), scope = learning ? store.setLearningConsent(initial, true) : initial;
  return { store, scope, clock, get checkpoints() { return checkpoints; },
    setWall(value:number) { wall = value; }, sampleWall(value:(() => number)|null) { sample = value; } };
}
type Fixture = ReturnType<typeof fixture>;
type Operation = ReturnType<MemoryStore['beginSelectedReinterpretation']>;
function jobOf(operation:Operation):Job { assert.ok('job' in operation); return operation.job; }
function commitJob(store:MemoryStore, job:Job, proposal = belief()):Receipt {
  const lease = store.claimLease(job.epoch, job.id);
  store.propose(job.epoch, job.id, lease.token, proposal);
  return store.publish(job.epoch, job.id, lease.token);
}
function publish(store:MemoryStore, epoch:Epoch, refs:SourceRef[], proposal = belief()):SourceRef {
  return { id:commitJob(store, store.beginJob(epoch, refs), proposal).id, revision:1 };
}
function seed(f:Fixture, proposal = belief()) {
  const oldEvent = asRef(f.store.acceptEvent(f.scope, eventInput('old')));
  const prior = publish(f.store, f.scope, [oldEvent], proposal);
  const event = asRef(f.store.acceptEvent(f.scope, eventInput('new')));
  return { oldEvent, prior, event, run:f.store.beginRun(f.scope) };
}
function jobs(store:MemoryStore) {
  const db = new DatabaseSync(':memory:');
  try {
    db.deserialize(store.snapshot());
    return db.prepare('SELECT id,refs,status,result_id FROM jobs ORDER BY id').all().map(row => ({
      id:row.id as string, refs:JSON.parse(row.refs as string) as SourceRef[],
      status:row.status as string, resultId:row.result_id as string|null,
    }));
  } finally { db.close(); }
}
function refusesWithoutWrite(f:Fixture, action:() => unknown, expected:string):void {
  const before = jobs(f.store), checkpoints = f.checkpoints;
  assert.throws(action, code(expected));
  assert.deepEqual(jobs(f.store), before);
  assert.equal(f.checkpoints, checkpoints);
}

test('one native asOf and copied inputs bind exactly two sources before publication', t => {
  const f = fixture(t), s = seed(f, belief('SYNTHETIC short prior', 1_001));
  const run = { ...s.run }, event = { ...s.event }, prior = { ...s.prior };
  let wallReads = 0;
  f.sampleWall(() => {
    wallReads++;
    run.id = 'mutated-run'; run.runtimeEpoch++;
    event.id = 'mutated-event'; event.revision++;
    prior.id = 'mutated-prior'; prior.revision++;
    return wallReads === 1 ? 1_000 : 1_001;
  });
  const job = jobOf(f.store.beginSelectedReinterpretation(run, event, prior));
  assert.equal(wallReads, 1);
  f.sampleWall(null);
  assert.deepEqual(job.epoch, { id:s.run.id, generation:s.run.generation, consentRevision:s.run.consentRevision });
  assert.deepEqual(job.sourceRefs, [s.event, s.prior]);
  assert.deepEqual(jobs(f.store).find(row => row.id === job.id)!.refs, [s.event, s.prior]);
  const receipt = commitJob(f.store, job, belief('SYNTHETIC joint inference', 9_000));
  const snapshot = f.store.retrievalSnapshotForRun(s.run, [{ id:receipt.id, revision:1 }]);
  assert.equal(snapshot.selected[0]!.memory.validTo, 9_000);
  assert.deepEqual(new Set(snapshot.selected[0]!.memory.sourceRefs.map(ref => ref.id)), new Set([s.event.id, s.prior.id]));
  assert.deepEqual(new Set(snapshot.selected[0]!.rootEventRefs.map(ref => ref.id)), new Set([s.oldEvent.id, s.event.id]));
  f.setWall(1_001);
  assert.equal(f.store.read(s.run, { id:receipt.id, revision:1 }), null);
});

test('wrong source kinds, repeated refs, prior roots and stale inputs never reserve a slot', t => {
  const f = fixture(t), s = seed(f);
  const quotation = publish(f.store, f.scope, [s.oldEvent], {
    kind:'episode', basis:'quotation', statement:'SYNTHETIC quotation', validFrom:null, validTo:null,
  });
  const cases:Array<[SourceRef, SourceRef, string]> = [
    [s.prior, quotation, 'INVALID_INPUT'], [s.event, s.oldEvent, 'INVALID_INPUT'],
    [s.event, quotation, 'INVALID_INPUT'], [s.event, s.event, 'INVALID_INPUT'],
    [s.oldEvent, s.prior, 'INVALID_INPUT'], [{ ...s.event, revision:2 }, s.prior, 'STALE_SOURCE'],
    [s.event, { ...s.prior, revision:2 }, 'STALE_SOURCE'], [s.event, { id:'missing', revision:1 }, 'SOURCE_NOT_FOUND'],
  ];
  for (const [event, prior, expected] of cases)
    refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, event, prior), expected);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation({ ...s.run, runtimeEpoch:s.run.runtimeEpoch + 1 }, s.event, s.prior), 'STALE_RUN');
  f.sampleWall(() => Number.NaN);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, s.event, s.prior), 'INVALID_INPUT');
  f.sampleWall(null);
  assert.ok('job' in f.store.beginSelectedReinterpretation(s.run, s.event, s.prior));
});

test('the prior closure stays bounded even when every ancestor is currently valid', t => {
  const f = fixture(t);
  const oldEvent = asRef(f.store.acceptEvent(f.scope, eventInput('deep-root')));
  let prior = oldEvent;
  for (let index = 0; index < RETRIEVAL_LIMITS.nodes; index++)
    prior = publish(f.store, f.scope, [prior], belief(`SYNTHETIC depth ${index}`));
  const event = asRef(f.store.acceptEvent(f.scope, eventInput('independent-new'))), run = f.store.beginRun(f.scope);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(run, event, prior), 'RETRIEVAL_LIMIT');
  const smallPrior = publish(f.store, f.scope, [oldEvent]);
  assert.ok('job' in f.store.beginSelectedReinterpretation(run, event, smallPrior));
});

test('current corrected event revisions are accepted without changing the original once key', t => {
  const f = fixture(t), s = seed(f);
  const corrected = f.store.reviseEvent(f.scope, s.event, eventInput('corrected-new').evidence);
  const run = f.store.beginRun(f.scope);
  assert.equal(corrected.revision, 2);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, corrected, s.prior), 'STALE_RUN');
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(run, s.event, s.prior), 'STALE_SOURCE');
  const job = jobOf(f.store.beginSelectedReinterpretation(run, corrected, s.prior));
  assert.deepEqual(job.sourceRefs, [corrected, s.prior]);
  refusesWithoutWrite(f, () => f.store.beginSelectedExtraction(run, corrected), 'EXTRACTION_IN_PROGRESS');
});

test('pending and terminal slots are shared across both APIs, priors and renewed consent', async t => {
  for (const entry of ['original', 'reinterpretation'] as const) await t.test(entry, child => {
    const f = fixture(child), s = seed(f), otherPrior = publish(f.store, f.scope, [s.oldEvent], belief('SYNTHETIC alternative prior'));
    const job = jobOf(entry === 'original' ? f.store.beginSelectedExtraction(s.run, s.event)
      : f.store.beginSelectedReinterpretation(s.run, s.event, s.prior));
    refusesWithoutWrite(f, () => f.store.beginSelectedExtraction(s.run, s.event), 'EXTRACTION_IN_PROGRESS');
    for (const prior of [s.prior, otherPrior])
      refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, s.event, prior), 'EXTRACTION_IN_PROGRESS');
    assert.equal(f.store.abandonJob(job), true);
    refusesWithoutWrite(f, () => f.store.beginSelectedExtraction(s.run, s.event), 'EXTRACTION_TERMINATED');
    refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, s.event, otherPrior), 'EXTRACTION_TERMINATED');
    const allowed = f.store.setLearningConsent(f.scope, true), renewed = f.store.setLearningConsent(allowed, false);
    const run = f.store.beginRun(renewed);
    assert.notEqual(run.consentRevision, s.run.consentRevision);
    assert.notEqual(run.runtimeEpoch, s.run.runtimeEpoch);
    refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(run, s.event, otherPrior), 'EXTRACTION_TERMINATED');
    assert.equal(jobs(f.store).find(row => row.id === job.id)!.status, 'revoked');
  });
});

test('a committed original quotation or inference cannot gain a second source', async t => {
  const quotation:Proposal = { kind:'episode', basis:'quotation', statement:'SYNTHETIC original quote', validFrom:null, validTo:null };
  for (const proposal of [quotation, belief('SYNTHETIC original inference')]) await t.test(proposal.basis, child => {
    const f = fixture(child), s = seed(f);
    const job = jobOf(f.store.beginSelectedExtraction(s.run, s.event)), receipt = commitJob(f.store, job, proposal);
    refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, s.event, s.prior), 'IDEMPOTENCY_CONFLICT');
    assert.deepEqual(f.store.beginSelectedExtraction(s.run, s.event), { receipt });
    assert.deepEqual(f.store.read(s.run, { id:receipt.id, revision:1 })!.sourceRefs, [s.event]);
  });
});

test('a committed joint job returns its original receipt and rejects a different prior', t => {
  const f = fixture(t), s = seed(f), otherPrior = publish(f.store, f.scope, [s.oldEvent], belief('SYNTHETIC other prior'));
  const job = jobOf(f.store.beginSelectedReinterpretation(s.run, s.event, s.prior));
  // Returned job metadata is not a write-through handle for durable dependencies.
  job.sourceRefs[0]!.id = 'mutated-returned-ref';
  assert.deepEqual(jobs(f.store).find(row => row.id === job.id)!.refs, [s.event, s.prior]);
  const receipt = commitJob(f.store, job, belief('SYNTHETIC joint result'));
  const before = jobs(f.store), checkpoints = f.checkpoints;
  assert.deepEqual(f.store.beginSelectedReinterpretation(s.run, s.event, s.prior), { receipt });
  // The original Store API still returns its receipt; its control owns the one-source approval check.
  assert.deepEqual(f.store.beginSelectedExtraction(s.run, s.event), { receipt });
  assert.deepEqual(jobs(f.store), before);
  assert.equal(f.checkpoints, checkpoints);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, s.event, otherPrior), 'IDEMPOTENCY_CONFLICT');
});

test('committed direct source sets are compared independently of stored array order', t => {
  const f = fixture(t), s = seed(f);
  const job = jobOf(f.store.beginSelectedReinterpretation(s.run, s.event, s.prior)), receipt = commitJob(f.store, job);
  const image = new DatabaseSync(':memory:');
  let reordered:Uint8Array;
  try {
    image.deserialize(f.store.snapshot());
    // Synthetic format-equivalent fixture: only reverse the committed job's two refs.
    image.prepare('UPDATE jobs SET refs=? WHERE id=?').run(JSON.stringify([s.prior, s.event]), job.id);
    reordered = image.serialize();
  } finally { image.close(); }
  const reopened = new MemoryStore(':memory:', { image:reordered, clock:f.clock });
  try {
    const run = reopened.beginRun(f.scope), before = jobs(reopened);
    assert.deepEqual(reopened.beginSelectedReinterpretation(run, s.event, s.prior), { receipt });
    assert.deepEqual(jobs(reopened), before);
    assert.deepEqual(jobs(reopened).find(row => row.id === job.id)!.refs, [s.prior, s.event]);
  } finally { reopened.close(); }
});

test('a still-live prior cannot hide an expired ancestor during reservation', t => {
  const f = fixture(t), oldEvent = asRef(f.store.acceptEvent(f.scope, eventInput('old-with-ancestor')));
  const ancestor = publish(f.store, f.scope, [oldEvent], belief('SYNTHETIC short-lived ancestor', 1_001));
  const prior = publish(f.store, f.scope, [ancestor], belief('SYNTHETIC later-expiring prior', 9_000));
  const event = asRef(f.store.acceptEvent(f.scope, eventInput('new-after-ancestor'))), run = f.store.beginRun(f.scope);
  f.setWall(1_001);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(run, event, prior), 'STALE_SOURCE');
  // No extraction was reserved; a separate valid inference may use the new event.
  const validPrior = publish(f.store, f.scope, [oldEvent]);
  assert.ok('job' in f.store.beginSelectedReinterpretation(run, event, validPrior));
});

test('run artifacts and their ancestors use the same asOf and fail before reservation', t => {
  const f = fixture(t, true), s = seed(f);
  const artifactParent = publish(f.store, f.scope, [s.oldEvent], belief('SYNTHETIC artifact source', 1_001));
  // Artifact metadata only: no model, training execution or activation outside this synthetic Store.
  const trainingJob = f.store.beginJob(f.scope, [artifactParent], 'training');
  const lease = f.store.claimLease(f.scope, trainingJob.id);
  const artifact = f.store.registerArtifact(f.scope, trainingJob.id, lease.token, { sha256:'a'.repeat(64), implementation:'synthetic-metadata-only' });
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation({ ...s.run, artifactId:artifact.id }, s.event, s.prior), 'ARTIFACT_NOT_ACTIVE');
  const run = f.store.activateArtifact(f.scope, artifact.id);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(s.run, s.event, s.prior), 'STALE_RUN');
  let wallReads = 0;
  f.sampleWall(() => ++wallReads === 1 ? 1_000 : 1_001);
  assert.ok('job' in f.store.beginSelectedReinterpretation(run, s.event, s.prior));
  assert.equal(wallReads, 1);
  f.sampleWall(null);
  const nextEvent = asRef(f.store.acceptEvent(f.scope, eventInput('after-artifact-expiry')));
  f.setWall(1_001);
  refusesWithoutWrite(f, () => f.store.beginSelectedReinterpretation(run, nextEvent, s.prior), 'STALE_SOURCE');
});
