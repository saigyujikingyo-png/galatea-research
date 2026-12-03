import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import type { Evidence, SourceRef } from '../src/contracts.ts';
import { MemoryStore } from '../src/store.ts';
import { CurationService } from '../src/curation.ts';
import type { CurationPolicy } from '../src/curation-rules.ts';
import { CoreError } from '../src/validation.ts';
import { validateMultimodalObservation, type MultimodalObservationDeclaration } from '../src/multimodal-observation.ts';
import { MULTIMODAL_LEARNING_LIMITS, proposeMultimodalLearning } from '../src/multimodal-learning-adapter.ts';

const policy:CurationPolicy = { version:1, curationVersion:'synthetic-1', annotationVersion:'synthetic-1', selectionVersion:'synthetic-1', cutoff:2_000 };
const refused = (code:string) => (error:unknown) => error instanceof CoreError && error.code === code;
function fixture(context:TestContext) {
  let wall = 1_000, writes = 0;
  const store = new MemoryStore(':memory:', { clock:{ wall:() => wall, monotonic:() => 0 }, persist:() => { writes++; } });
  context.after(() => store.close());
  const scope = store.setLearningConsent(store.ensureScope({ tenantId:'synthetic', subjectId:'subject', personaId:'test', relationshipId:'test' }), true);
  const evidence:Evidence = { speakerId:'synthetic-model', speakerRole:'assistant', mode:'quotation', selectedText:'SYNTHETIC original quoted output', occurredAt:100 };
  const root = (key:string):SourceRef => {
    const receipt = store.acceptEvent(scope, { source:'synthetic', eventKey:key, evidence });
    return { id:receipt.id, revision:receipt.revision };
  };
  const memory = (roots:SourceRef[], validTo = 10_000):SourceRef => {
    const job = store.beginJob(scope, roots), lease = store.claimLease(scope, job.id);
    store.propose(scope, job.id, lease.token, { kind:'belief', basis:'inference', statement:'SYNTHETIC derived belief', validFrom:null, validTo });
    return { id:store.publish(scope, job.id, lease.token).id, revision:1 };
  };
  const declaration = (id:string, roots:SourceRef[]):MultimodalObservationDeclaration => ({
    version:1, kind:'multimodal_observation', id, epoch:{ id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision }, sourceRefs:roots,
    media:{ sha256:'a'.repeat(64), modality:'image', acquisition:'synthetic', sourceRef:roots[0]!, capturedAt:100, acquiredAt:101 },
    observedAt:102, validUntil:5_000, consent:{ status:'DECLARED_GRANTED', purposes:['observe','learning','export'], receiptHash:'b'.repeat(64) },
    retention:{ mode:'none' }, provenance:{ kind:'derived', parents:[] },
    evidence:{ kind:'model_claim', task:'directed_qa', model:{ id:'synthetic-model', version:'exact-synthetic-v1' }, question:'What text is claimed?',
      literalText:'ＡＢ e\u0301', normalization:{ form:'NFKC', text:'AB é' } },
  });
  const prepare = (publishedRef:SourceRef, observation:MultimodalObservationDeclaration, parents:MultimodalObservationDeclaration[] = []) =>
    proposeMultimodalLearning(store, { epoch:scope, publishedRef, policy }, JSON.stringify(observation), parents.map(parent => JSON.stringify(parent)));
  return { store, scope, evidence, root, memory, declaration, prepare, advance:(value:number) => { wall = value; }, writes:() => writes };
}
function parentRef(declaration:MultimodalObservationDeclaration) {
  const result = validateMultimodalObservation(JSON.stringify(declaration), 1_000);
  if (!result.ok) assert.fail(result.code);
  return { id:declaration.id, sha256:result.sha256 };
}

test('explicit native proposal preserves original glyphs, model-claim provenance and quarantine without Store writes', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]);
  const declaration = current.declaration('observation-one', [root]), before = current.store.snapshot(), writes = current.writes();
  const proposal = current.prepare(memory, declaration), view = proposal.read(), row = view.curation.manifest.rows[0]!;
  assert.equal(view.status, 'QUARANTINED'); assert.equal(view.execution, 'NOT_AUTHORIZED'); assert.equal(view.trainingReady, false);
  assert.equal(view.observation.sourceAuthentication, 'NOT_AUTHENTICATED'); assert.equal(view.observation.factAdmission, 'NOT_ESTABLISHED');
  assert.equal(view.observation.authorization, 'NOT_GRANTED'); assert.equal(view.observation.lineage, 'NOT_VERIFIED');
  assert.equal(view.curation.report.counts.admitted, 0); assert.equal(view.curation.report.counts.quarantined, 1);
  assert.ok(row.codes.includes('REQUESTED_QUARANTINE')); assert.equal(row.variant, 'summary'); assert.equal(row.textKind, 'derived_summary');
  assert.equal(row.text, 'ＡＢ e\u0301'); assert.equal(row.annotation.origin, 'synthetic'); assert.equal(row.provenance.mode, 'quotation');
  assert.equal(row.provenance.memoryBasis, 'inference'); assert.equal(row.provenance.sourceActor.role, 'assistant');
  assert.equal(view.observation.declaration.evidence.normalization?.text, 'AB é');
  assert.equal(view.curation.manifest.sources.events[0]!.evidence.selectedText, current.evidence.selectedText);
  const exported = JSON.parse(proposal.exportJson()); assert.equal(exported.exportKind, 'RAM_DECLARATION_ONLY');
  assert.deepEqual(exported.observation.declaration, declaration); assert.deepEqual(current.store.snapshot(), before); assert.equal(current.writes(), writes);
  const service = new CurationService(current.store, policy), binding = service.bind({ epoch:current.scope, publishedRefs:[memory] });
  assert.throws(() => service.revalidate(binding, exported), refused('UNAUTHENTICATED'));
});

test('complete parent declarations retain all real roots and reconstructed ancestry', context => {
  const current = fixture(context), first = current.root('first'), second = current.root('second'), memory = current.memory([first, second]);
  const parent = current.declaration('parent', [first]), observation = current.declaration('child', [first, second]);
  observation.provenance = { kind:'reconstructed', parents:[parentRef(parent)] }; observation.evidence.task = 'reconstruction';
  const proposal = current.prepare(memory, observation, [parent]), view = proposal.read();
  assert.equal(view.parentClosure, 'DECLARATIONS_CHECKED_ONLY'); assert.equal(view.parents.length, 1);
  assert.equal(view.curation.report.counts.quarantined, 2); assert.equal(view.curation.manifest.groups.length, 1);
  assert.deepEqual(view.observation.declaration.provenance, observation.provenance);
  assert.deepEqual(new Set(view.curation.manifest.sources.events.map(event => event.ref.id)), new Set([first.id, second.id]));
  current.store.revoke(current.scope, first); assert.throws(() => proposal.exportJson(), refused('STALE_SOURCE'));
});

for (const operation of ['revoke', 'revise', 'consent-cycle', 'expire'] as const) test(`native ${operation} refuses subsequent proposal read and export`, context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root], 1_500);
  const proposal = current.prepare(memory, current.declaration('observation', [root]));
  proposal.exportJson(); let code = 'STALE_SOURCE';
  if (operation === 'revoke') current.store.revoke(current.scope, root);
  else if (operation === 'revise') current.store.reviseEvent(current.scope, root, { ...current.evidence, selectedText:'SYNTHETIC correction' });
  else if (operation === 'consent-cycle') { const off = current.store.setLearningConsent(current.scope, false); current.store.setLearningConsent(off, true); code = 'STALE_CONSENT'; }
  else current.advance(1_500);
  assert.throws(() => proposal.read(), refused(code)); assert.throws(() => proposal.exportJson(), refused(code));
});

test('an observe-only declaration and expired media remain isolated, never granting retention or training', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]);
  const declaration = current.declaration('observation', [root]); declaration.consent.purposes = ['observe']; declaration.validUntil = 1_500;
  declaration.retention = { mode:'authorized_excerpt', excerptHash:'c'.repeat(64), receiptHash:'d'.repeat(64), expiresAt:1_500 };
  const proposal = current.prepare(memory, declaration); assert.equal(proposal.read().observation.retentionStatus, 'UNCONFIRMED');
  current.advance(1_500); const view = proposal.read();
  assert.equal(view.checkedAsOf, 1_500); assert.equal(view.observation.freshness, 'STALE'); assert.equal(view.observation.retentionStatus, 'EXPIRED');
  assert.equal(view.curation.report.counts.admitted, 0); assert.equal(view.observation.authorization, 'NOT_GRANTED');
  assert.equal(JSON.parse(proposal.exportJson()).observation.freshness, 'STALE');
});

for (const status of ['DENIED', 'UNKNOWN'] as const) test(`${status} media-consent declarations stay explicit in quarantined RAM proposals`, context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]), declaration = current.declaration('observation', [root]);
  declaration.consent = { status, purposes:[], receiptHash:null };
  const view = current.prepare(memory, declaration).read();
  assert.equal(view.observation.declaration.consent.status, status); assert.equal(view.curation.report.counts.admitted, 0);
});

test('Store learning permission is required independently of declared grants', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]), off = current.store.setLearningConsent(current.scope, false);
  assert.throws(() => proposeMultimodalLearning(current.store, { epoch:off, publishedRef:memory, policy }, JSON.stringify(current.declaration('observation', [root]))), refused('LEARNING_NOT_ALLOWED'));
});

test('a native receipt is not silently coerced into a closed declaration SourceRef', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]);
  const receipt = { ...root, currentStatus:'active' }, declaration = current.declaration('observation', [receipt]);
  assert.throws(() => current.prepare(memory, declaration), refused('OBS_INVALID'));
});

for (const invalid of ['memory-as-root', 'missing-root', 'foreign-root', 'revision'] as const) test(`exact native root mapping rejects ${invalid}`, context => {
  const current = fixture(context), first = current.root('first'), second = current.root('second'), memory = current.memory([first, second]);
  const roots = invalid === 'memory-as-root' ? [memory] : invalid === 'missing-root' ? [first]
    : invalid === 'foreign-root' ? [first, current.root('foreign')] : [first, { ...second, revision:2 }];
  assert.throws(() => current.prepare(memory, current.declaration('observation', roots)), refused('MULTIMODAL_LEARNING_SOURCE_MISMATCH'));
});

test('parent identity, content digest and complete supplied closure are mandatory', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]);
  const parent = current.declaration('parent', [root]), child = current.declaration('child', [root]); child.provenance.parents = [parentRef(parent)];
  assert.throws(() => current.prepare(memory, child), refused('MULTIMODAL_LEARNING_PARENT_MISSING'));
  const altered = structuredClone(parent); altered.evidence.model.version = 'different-version';
  assert.throws(() => current.prepare(memory, child, [altered]), refused('MULTIMODAL_LEARNING_PARENT_DIGEST'));
  assert.throws(() => current.prepare(memory, child, [parent, parent]), refused('MULTIMODAL_LEARNING_PARENT_DUPLICATE'));
  assert.throws(() => current.prepare(memory, child, [parent, current.declaration('unrelated', [root])]), refused('MULTIMODAL_LEARNING_PARENT_UNUSED'));
});

test('an intermediate declaration cannot drop ancestor roots even when the final declaration lists them', context => {
  const current = fixture(context), first = current.root('first'), second = current.root('second'), memory = current.memory([first, second]);
  const ancestor = current.declaration('ancestor', [first, second]), middle = current.declaration('middle', [first]), child = current.declaration('child', [first, second]);
  middle.provenance.parents = [parentRef(ancestor)]; child.provenance.parents = [parentRef(middle)];
  assert.throws(() => current.prepare(memory, child, [middle, ancestor]), refused('MULTIMODAL_LEARNING_PARENT_ROOTS'));
});

test('captioning a reconstructed parent cannot downgrade provenance to derived', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]);
  const ancestor = current.declaration('ancestor', [root]), parent = current.declaration('parent', [root]), child = current.declaration('child', [root]);
  parent.provenance = { kind:'reconstructed', parents:[parentRef(ancestor)] }; parent.evidence.task = 'reconstruction';
  child.provenance.parents = [parentRef(parent)]; child.evidence.task = 'caption';
  assert.throws(() => current.prepare(memory, child, [parent, ancestor]), refused('MULTIMODAL_LEARNING_RECONSTRUCTION_DOWNGRADE'));
  child.provenance.kind = 'reconstructed'; assert.equal(current.prepare(memory, child, [parent, ancestor]).read().observation.declaration.provenance.kind, 'reconstructed');
});

test('owned declarations and selectors are detached, deeply frozen, and close revokes only the proposal', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]), declaration = current.declaration('observation', [root]);
  const selection = { epoch:current.scope, publishedRef:{ ...memory }, policy:{ ...policy } };
  const proposal = proposeMultimodalLearning(current.store, selection, JSON.stringify(declaration));
  selection.publishedRef.revision = 999; declaration.evidence.literalText = 'replacement';
  const view = proposal.read(); assert.equal(view.observation.declaration.evidence.literalText, 'ＡＢ e\u0301');
  assert.equal(Reflect.set(view.observation.declaration.evidence, 'literalText', 'changed'), false);
  proposal.close(); proposal.close(); assert.throws(() => proposal.exportJson(), refused('MULTIMODAL_LEARNING_CLOSED'));
  assert.equal(current.store.curationSnapshot(current.scope, [memory]).selected.length, 1);
});

test('bounded input never silently truncates model output or ignores malformed declarations', context => {
  const current = fixture(context), root = current.root('one'), memory = current.memory([root]), declaration = current.declaration('observation', [root]);
  declaration.evidence.literalText = 'x'.repeat(MULTIMODAL_LEARNING_LIMITS.textBytes + 1); declaration.evidence.normalization = null;
  assert.throws(() => current.prepare(memory, declaration), refused('MULTIMODAL_LEARNING_LIMIT'));
  const selection = { epoch:current.scope, publishedRef:memory, policy };
  assert.throws(() => proposeMultimodalLearning(current.store, selection, '{}'), refused('OBS_INVALID'));
  assert.throws(() => proposeMultimodalLearning(current.store, selection, '{}', Array<string>(17).fill('{}')), refused('MULTIMODAL_LEARNING_LIMIT'));
  assert.throws(() => proposeMultimodalLearning(current.store, selection, ' '.repeat(MULTIMODAL_LEARNING_LIMITS.inputBytes + 1)), refused('MULTIMODAL_LEARNING_LIMIT'));
});
