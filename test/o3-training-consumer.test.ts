import { syntheticTraceReference } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MemoryStore } from '../src/store.ts';
import { TrainingJournal } from '../src/training-journal.ts';
import { createMemoryTraceLearning } from '../src/memory-trace-learning.ts';
import { traceDigest, traceProposalFields, traceTextDigest } from '../src/memory-trace.ts';
import type { MemoryTrace, PerceptualMemorySource } from '../src/memory-trace.ts';
import { bindO3TokenizedRow, createO3TrainingConsumer } from '../src/o3-training-consumer.ts';
import type { O3Attempt, O3OwnerPort, O3OwnerResult, O3Product, O3Recipe, O3Route,
  O3ServingBinding, O3Task, O3Authorization, O3OwnerStage } from '../src/o3-training-consumer.ts';

const NOW = Date.parse('2026-11-09T12:00:00Z'), h = (n: number) => n.toString(16).padStart(64, '0');
function deferred<T>() { let resolve!: (value: T) => void, reject!: (error: unknown) => void;
  const promise = new Promise<T>((a,b) => { resolve=a; reject=b; }); return { promise, resolve, reject }; }
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }
type Start = { ownerId: string; operationId: string; taskDigest: string };
function fixture(t: TestContext, previous = true, previousMemoryCount = 1) {
  let wall = NOW, mono = 0, sequence = 0, submits = 0, cancels = 0, verifications = 0, evaluations = 0, switches = 0;
  let resultMetric = 5, lostSwitch = false, submitThrows = false, revokeOnRegister = false;
  const store = new MemoryStore(':memory:', { schemaVersion: 3, clock: { wall: () => wall, monotonic: () => mono } });
  const scope = store.setLearningConsent(store.ensureScope({ tenantId: 'synthetic', subjectId: 'synthetic',
    personaId: 'o3-consumer', relationshipId: 'test' }), true);
  let run = store.beginRun(scope);
  function memory(statement: string, receivedAtMs: number) {
    const source: PerceptualMemorySource = { version: 1, kind: 'perceptual_memory_source', referenceDigest: syntheticTraceReference, record: {
      kind: 'percept_record_ref', journalId: 'synthetic-journal', bodyId: 'body', session: 'session', sequence: ++sequence,
      historyIndex: sequence - 1, percept: 'heard', readAction: null, contentSha256: h(100 + sequence), contentUnits: 64,
      receivedAtMs, observedAtMs: null }, formationSha256: h(10), extractionRecipeSha256: h(11),
      topology: [{ id: 0, op: 'assert', targets: [] }], rejected: [], suppressedItemIds: [], approvedItemIds: [0], invalidations: [] };
    const trace: MemoryTrace = { version: 1, kind: 'memory_trace', referenceDigest: syntheticTraceReference, qualification: 'MODEL_CLAIMS_NOT_VERIFIED', statement,
      language: 'en', semanticKind: 'fact', semantics: { subject: null, relation: 'synthetic', value: null, polarity: 'positive', modality: 'asserted' },
      validFromDay: '2026-11-01', validToDay: null, source: source.record, formationSha256: h(10), extractionRecipeSha256: h(11),
      contributors: [{ itemId: 0, op: 'assert', targets: [], spans: [{ start: 0, end: 4, quoteSha256: h(12) }] }] };
    const receipt = store.publishApprovedPerceptualMemories(run, { source, items: [{ itemId: 0, proposal: { ...traceProposalFields(trace), trace } }] });
    return { ref: receipt.results[0]!.ref, root: receipt.sourceRef };
  }
  const train = memory('Processed synthetic training statement', NOW - 2000), evaluation = memory('PRIVATE_EVAL_SENTINEL processed statement', NOW - 500);
  const old = memory('Processed previous training statement', NOW - 3000);
  const previousMemories = [old, ...Array.from({ length: previousMemoryCount - 1 }, (_, i) =>
    memory('Processed previous training statement ' + i, NOW - 3000))];
  const recipe: O3Recipe = { modelId: 'synthetic:official-shape-fixture', baseDigest: h(1), tokenizerDigest: h(2), templateDigest: h(3),
    labelsRecipeDigest: h(4), trainingConfigDigest: h(5), mergeRecipeDigest: h(6), servingRecipeDigest: h(7),
    coveredModules: Array.from({ length: 272 }, (_, i) => 'synthetic.module.' + String(i).padStart(3, '0')) };
  let route: O3Route = { ownerId: 'synthetic-owner', routeId: 'synthetic-route', revision: 0, artifactDigest: previous ? h(8) : recipe.baseDigest };
  let initial: O3ServingBinding|null = null;
  if (previous) {
    let parentArtifactId: string|undefined;
    for (let offset = 0; offset < previousMemories.length; offset += 32) {
      const last = offset + 32 >= previousMemories.length;
      const job = store.beginJob(scope, previousMemories.slice(offset, offset + 32).map(row => row.ref), 'training', parentArtifactId);
      const lease = store.claimLease(scope, job.id), manifest = { sha256: last ? h(8) : h(300 + offset), implementation: 'o3-base-fixture-v1' };
      const receipt = store.registerArtifact(scope, job.id, lease.token, manifest); parentArtifactId = receipt.id;
      if (last) {
        run = store.activateArtifact(scope, receipt.id);
        initial = { run, artifactDigest: h(8), route, modelId: recipe.modelId, baseDigest: recipe.baseDigest,
          registration: { job, leaseToken: lease.token, manifest }, trainingRoots: previousMemories.map(row => row.root), holdoutRoots: [] };
      }
    }
  }
  const materials = createMemoryTraceLearning(store), selected = materials.prepare({ run, publishedRefs: [train.ref, evaluation.ref],
    policy: { receivedCutoffMs: NOW - 1000, minimumStableMs: 0, allowedSemanticKinds: ['fact'], maximumRows: 32, maximumBytes: 262144 },
    parentTrainingRoots: initial?.trainingRoots ?? [], protectedHoldoutRoots: initial?.holdoutRoots ?? [] });
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'o3-consumer-')));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ synthetic: true, retain: true, test: t.name }) + '\n', { flag: 'wx' });
  const journal = TrainingJournal.create({ directory, journalId: 'o3-fixture', authority: () => ({ scopeId: scope.id,
    generation: String(scope.generation), consentRevision: String(scope.consentRevision), runtimeId: 'fixture-runtime',
    now: wall, expiresAt: NOW + 10000000, read: true, write: true, export: true }) });
  let task: O3Task|null = null;
  const started = deferred<Start>(), result = deferred<O3OwnerResult>();
  const settled = deferred<Start & { status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>();
  let stageSequence = 0, stageCancels = 0;
  const heldStages = new Set<string>(), stageControls = new Map<string, { settle(): void; fail(): void }>();
  function checkStage<T extends object>(kind: string, taskDigest: string, response: T, failResult = false): O3OwnerStage<T> {
    const id = { ownerId: 'synthetic-owner', operationId: kind + '-' + (++stageSequence), taskDigest };
    const answer = deferred<T & Start>(), physicallySettled = deferred<Start & { status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>();
    const settle = () => physicallySettled.resolve({ ...id, status: 'PHYSICALLY_SETTLED', receiptDigest: h(200 + stageSequence) });
    stageControls.set(kind, { settle, fail: () => physicallySettled.reject(new Error('synthetic settlement UNKNOWN')) });
    if (failResult) answer.reject(new Error('synthetic lost result ACK')); else answer.resolve({ ...response, ...id });
    if (!heldStages.has(kind) && !failResult) settle();
    return { operationId: id.operationId, result: answer.promise, settled: physicallySettled.promise, cancel() { stageCancels++; } };
  }
  const weightBytes = Buffer.from('SYNTHETIC MERGED WEIGHTS; NO MODEL EXECUTION');
  const port: O3OwnerPort = { mode: 'OWNER_PORT_FIXTURE', ownerId: 'synthetic-owner',
    submit(input) { submits++; task = input;
      assert.equal(journal.readEvent(1).event.kind, 'INTENT');
      assert(!JSON.stringify(input).includes('PRIVATE_EVAL_SENTINEL')); assert(!('eval' in input));
      if (submitThrows) throw new Error('synthetic lost submit ACK');
      return { operationId: 'original-operation', started: started.promise, result: result.promise, settled: settled.promise,
        cancel() { cancels++; } };
    },
    verifyArtifact(input) { verifications++; assert.equal(input.product.mergedWeightsDigest, traceTextDigest(weightBytes.toString()));
      return checkStage('verify', input.task.taskDigest, { ownerId: 'synthetic-owner', taskDigest: input.task.taskDigest, artifactDigest: input.artifactDigest,
        mergedWeightsDigest: input.product.mergedWeightsDigest, result: 'PASS' as const, receiptDigest: h(90) }); },
    evaluate(input) { evaluations++; assert.equal(input.rows[0]!.text, 'PRIVATE_EVAL_SENTINEL processed statement');
      assert.equal(journal.readAttempt('run','attempt').projection.state, 'COMPLETED');
      return checkStage('eval', input.taskDigest, { ownerId: 'synthetic-owner', taskDigest: input.taskDigest, artifactDigest: input.artifactDigest,
        evaluationPolicyDigest: input.evaluationPolicyDigest, evalDigest: input.evalDigest,
        metrics: [{ name: 'heldoutLoss', unit: 'micro-nats/token', value: resultMetric }], receiptDigest: h(91) }); },
    observeRoute(input) { return checkStage('observe', input.taskDigest, { challenge: input.challenge, route: { ...route } }); },
    switchRoute(input) { switches++; assert.deepEqual(input.expected, route);
      route = { ...route, revision: route.revision + 1, artifactDigest: input.targetArtifactDigest };
      return checkStage('switch', input.taskDigest, { challenge: input.challenge, route: { ...route } }, lostSwitch); },
  };
  const authorization: O3Authorization = request => {
    if (revokeOnRegister && request.phase === 'REGISTER') store.revoke(scope, train.root);
    return true;
  };
  const options = { store, journal, materials, owner: port, authorization, initialServingBinding: initial, clock: () => mono };
  const tokenized = bindO3TokenizedRow({ mode: port.mode, ownerId: port.ownerId, row: selected.material.train[0]!,
    tokenizerDigest: recipe.tokenizerDigest, templateDigest: recipe.templateDigest, labelsRecipeDigest: recipe.labelsRecipeDigest,
    tokenIds: [1,2,3,4,0], attentionMask: [1,1,1,1,0], lossMask: [0,0,1,1,0] });
  const consumer = createO3TrainingConsumer(options), input = { materialHandle: selected.handle, expectedRun: run,
    runId: 'run', attemptId: 'attempt', approvedTrainingRoot: directory, recipe,
    evaluationPolicy: { id: 'fixture-policy', gates: [{ name: 'heldoutLoss', unit: 'micro-nats/token', comparison: 'AT_MOST' as const, threshold: 10 }] },
    budget: { plannedSteps: 3, maximumTrainTokens: 64, durationMs: 3600000, routeTimeoutMs: 2000 },
    replay: { rows: [tokenized], selectionDatasetDigest: h(40), selectionConfigDigest: h(41),
      kl: { direction: 'PRE_SLEEP_TO_CANDIDATE' as const, referenceVersionDigest: initial?.artifactDigest ?? recipe.baseDigest,
        temperature: 1.5, coefficient: 0.1 } } };
  let attempt: O3Attempt|null = null;
  t.after(() => { if (attempt) try { consumer.cancel(attempt); } catch { /* Already activated/settled. */ } journal.close(); store.close(); });
  function launch() { const prepared = consumer.prepare(input); attempt = consumer.runOnce(prepared); return { prepared, attempt }; }
  function identity(): Start { assert(task); return { ownerId: port.ownerId, operationId: 'original-operation', taskDigest: task.taskDigest }; }
  function product(): O3Product { assert(task); return { kind: 'O3_MERGED_BF16', taskDigest: task.taskDigest, recipeDigest: task.recipeDigest,
    materialDigest: task.materialDigest, parentServingDigest: task.parentServingDigest, baseDigest: recipe.baseDigest,
    modelId: recipe.modelId, tokenizerDigest: recipe.tokenizerDigest, checkpointDigest: h(20), adapterWeightsDigest: h(21),
    mergedWeightsDigest: traceTextDigest(weightBytes.toString()), optimizerDigest: h(22), rngDigest: h(23), dataPositionDigest: h(24),
    tokenIdsDigest: traceDigest(task.replay.rows.map(row => row.tokenIdsDigest)),
    labelsDigest: traceDigest(task.replay.rows.map(row => ({ tokenIdsDigest: row.tokenIdsDigest, lossMaskDigest: row.lossMaskDigest }))),
    replayConsumption: { replayDigest: task.replayDigest, klRecipeDigest: task.klRecipeDigest,
      rows: task.replay.rows.map(row => ({ rowId: row.rowId, rowDigest: row.rowDigest, tokenIdsDigest: row.tokenIdsDigest,
        attentionMaskDigest: row.attentionMaskDigest, lossMaskDigest: row.lossMaskDigest, uses: 3 })),
      attendedTokens: 12, lossTokens: 6, klPositions: 6 }, trainingRows: 1, trainingTokens: 12, completedSteps: 3,
    coveredModules: [...recipe.coveredModules], runtimeAdapter: null }; }
  async function complete(patch: Partial<O3Product> = {}, settle = true) {
    started.resolve(identity()); await tick(); result.resolve({ ...identity(), outcome: 'COMPLETED', product: { ...product(), ...patch } }); await tick();
    if (settle) { settled.resolve({ ...identity(), status: 'PHYSICALLY_SETTLED', receiptDigest: h(92) }); await tick(); }
  }
  return { store, scope, run, train, evaluation, old, initial, journal, consumer, input, options, port, started, result, settled, tokenized, selected,
    launch, complete, identity, product, stats: () => ({ submits, cancels, verifications, evaluations, switches, stageCancels }),
    holdStage: (kind: string) => { heldStages.add(kind); }, settleStage: (kind: string) => { assert(stageControls.has(kind)); stageControls.get(kind)!.settle(); },
    failSettlement: (kind: string) => { assert(stageControls.has(kind)); stageControls.get(kind)!.fail(); },
    advance: (ms: number) => { wall += ms; mono += ms; }, metric: (n: number) => { resultMetric = n; },
    loseSwitch: () => { lostSwitch = true; }, loseSubmit: () => { submitThrows = true; }, revokeAtRegistration: () => { revokeOnRegister = true; },
    route: () => route };
}

test('finite fixture chain consumes actual native Store traces, settles after five minutes, registers, switches and rolls back using the NEW run', async t => {
  const f = fixture(t), { prepared, attempt } = f.launch();
  assert.equal(f.consumer.runOnce(prepared), attempt); assert.equal(f.stats().submits, 1);
  f.advance(601000); // A publication lease claimed at submit would have expired.
  await f.complete(); const candidate = await f.consumer.consumeResult(attempt); assert(candidate);
  assert.equal(await f.consumer.consumeResult(attempt), candidate); assert.equal(f.stats().evaluations, 1);
  assert.equal(f.consumer.status(attempt).state, 'REGISTERED'); f.store.validateRun(f.run);
  const activated = await f.consumer.activate(candidate);
  assert.equal(f.consumer.status(attempt).state, 'ACTIVE'); assert.equal(activated.mode, 'OWNER_PORT_FIXTURE');
  assert.equal(f.consumer.status(attempt).realTrainingPerformed, false);
  assert.equal(activated.servingBinding.modelId, f.input.recipe.modelId);
  assert.throws(() => f.store.validateRun(f.run), /STALE_RUN/); f.store.validateRun(activated.run);
  assert.equal(f.route().artifactDigest, activated.artifactDigest);
  const rolled = await f.consumer.rollback(activated); assert.equal(rolled.status, 'ROLLED_BACK');
  if (rolled.status === 'ROLLED_BACK') { assert.equal(rolled.run.artifactId, f.initial!.run.artifactId);
    assert(rolled.run.runtimeEpoch > activated.run.runtimeEpoch); f.store.validateRun(rolled.run); }
  assert.equal(f.stats().switches, 2); assert.equal(f.journal.readAttempt('run','attempt').projection.activation, 'ROLLED_BACK');
  await assert.rejects(() => f.consumer.rollback(activated)); assert.equal(f.stats().switches, 2);
});

test('native rollback remains available when an inherited active artifact grows from 128 to 132 ancestor nodes', async t => {
  const f = fixture(t, true, 64);
  assert.equal(f.initial!.registration.job.sourceRefs.length, 64);
  assert.equal(f.initial!.trainingRoots.length, 64);
  // Native atomic publication created 64 distinct memories with 64 distinct roots.
  assert.doesNotThrow(() => f.store.receiptSourceWindow(f.run, []));
  const { attempt } = f.launch(); await f.complete();
  const candidate = await f.consumer.consumeResult(attempt); assert(candidate);
  const activated = await f.consumer.activate(candidate);
  assert.equal(activated.servingBinding.registration.job.sourceRefs.length, 66);
  assert.doesNotThrow(() => f.store.validateRun(activated.run));
  // This bounded retrieval helper is intentionally smaller than valid training ancestry.
  assert.throws(() => f.store.receiptSourceWindow(activated.run, []), /RETRIEVAL_LIMIT/);
  const rolled = await f.consumer.rollback(activated);
  assert.equal(rolled.status, 'ROLLED_BACK');
  if (rolled.status === 'ROLLED_BACK') {
    assert.equal(rolled.run.artifactId, f.initial!.run.artifactId); f.store.validateRun(rolled.run);
    assert(rolled.run.runtimeEpoch > activated.run.runtimeEpoch);
  }
  assert.equal(f.stats().switches, 2); assert.equal(f.consumer.status(attempt).state, 'ROLLED_BACK');
});

test('logical completion without physical settlement cannot release eval, register or activate', async t => {
  const f = fixture(t), { attempt } = f.launch(); await f.complete({}, false);
  const pending = f.consumer.consumeResult(attempt); void pending.catch(() => {}); await tick();
  assert.equal(f.consumer.status(attempt).physical, 'HELD'); assert.equal(f.stats().evaluations, 0); assert.equal(f.stats().verifications, 0);
  f.consumer.cancel(attempt); await assert.rejects(pending); assert.equal(f.stats().cancels, 1);
  f.consumer.cancel(attempt); assert.equal(f.stats().cancels, 1);
  f.settled.resolve({ ...f.identity(), status: 'PHYSICALLY_SETTLED', receiptDigest: h(92) }); await tick();
  assert.equal(f.consumer.status(attempt).physical, 'SETTLED'); assert.equal(f.stats().evaluations, 0);
});

for (const mismatch of ['recipe','parent','coverage','updates','tokens'] as const) test(mismatch + ' mismatch refuses a completed owner product', async t => {
  const f = fixture(t), { attempt } = f.launch();
  const patch: Partial<O3Product> = mismatch === 'recipe' ? { recipeDigest: h(99) } : mismatch === 'parent' ? { parentServingDigest: h(99) }
    : mismatch === 'coverage' ? { coveredModules: f.input.recipe.coveredModules.slice(0,112) }
    : mismatch === 'updates' ? { completedSteps: 4 } : { trainingTokens: 65 };
  await f.complete(patch); assert.equal(f.consumer.status(attempt).state, 'UNKNOWN');
  assert.throws(() => f.consumer.consumeResult(attempt)); assert.equal(f.stats().evaluations, 0); assert.equal(f.stats().switches, 0);
  f.store.validateRun(f.run);
});

test('a failing frozen metric preserves artifacts and evaluation while keeping the old pointer', async t => {
  const f = fixture(t), { attempt } = f.launch(); f.metric(11); await f.complete();
  assert.equal(await f.consumer.consumeResult(attempt), null); assert.equal(f.consumer.status(attempt).state, 'REJECTED');
  assert.equal(f.journal.readAttempt('run','attempt').projection.evaluations[
    f.journal.readAttempt('run','attempt').projection.artifacts[1]!], 'FAIL');
  assert.equal(f.stats().switches, 0); f.store.validateRun(f.run);
});

test('revocation in the final authorization callback prevents the short publication lease and artifact registration', async t => {
  const f = fixture(t), { attempt } = f.launch(); await f.complete(); f.revokeAtRegistration();
  await assert.rejects(f.consumer.consumeResult(attempt)); assert.equal(f.stats().switches, 0);
  assert.equal(f.consumer.status(attempt).state, 'UNKNOWN');
});

test('lost submit ACK remains once even with a new consumer and new run/attempt identifiers', t => {
  const f = fixture(t); f.loseSubmit(); const { prepared, attempt } = f.launch();
  assert.equal(f.consumer.status(attempt).state, 'UNKNOWN'); assert.equal(f.consumer.runOnce(prepared), attempt);
  const reopenedOwner = createO3TrainingConsumer(f.options);
  assert.throws(() => reopenedOwner.prepare({ ...f.input, runId: 'new-run', attemptId: 'new-attempt' }), /RECOVERY_OR_ONCE/);
  assert.equal(f.stats().submits, 1); assert.equal(f.journal.readAttempt('run','attempt').projection.state, 'UNKNOWN');
});

test('lost serving switch ACK stops at UNKNOWN without a second switch or Store pointer promotion', async t => {
  const f = fixture(t), { prepared, attempt } = f.launch(); await f.complete();
  const candidate = await f.consumer.consumeResult(attempt); assert(candidate); f.loseSwitch();
  await assert.rejects(f.consumer.activate(candidate));
  assert.equal(f.consumer.status(attempt).state, 'UNKNOWN'); assert.equal(f.stats().switches, 1); f.store.validateRun(f.run);
  assert.equal(f.route().artifactDigest, candidate.artifactDigest); assert.equal(f.journal.readAttempt('run','attempt').projection.activation, 'UNKNOWN');
  assert.equal(f.consumer.status(attempt).physical, 'HELD'); assert.equal(f.stats().stageCancels, 1);
  f.settleStage('switch'); await tick(); assert.equal(f.consumer.status(attempt).physical, 'SETTLED');
  assert.equal(f.consumer.status(attempt).state, 'UNKNOWN');
  await assert.rejects(f.consumer.activate(candidate)); f.consumer.runOnce(prepared); assert.equal(f.stats().switches, 1); assert.equal(f.stats().submits, 1);
});

test('without a pre-existing registered artifact, rollback is explicitly unavailable and never activates null', async t => {
  const f = fixture(t, false), { attempt } = f.launch(); await f.complete();
  const candidate = await f.consumer.consumeResult(attempt); assert(candidate); const activation = await f.consumer.activate(candidate);
  assert.deepEqual(await f.consumer.rollback(activation), { status: 'UNAVAILABLE' }); assert.equal(f.stats().switches, 1);
  f.store.validateRun(activation.run);
});

for (const kind of ['verify','eval'] as const) test(kind + ' result cannot release its physical hold; cancellation waits for original late settlement', async t => {
  const f = fixture(t), { attempt } = f.launch(); f.holdStage(kind); await f.complete();
  const pending = f.consumer.consumeResult(attempt); void pending.catch(() => {}); await tick();
  assert.equal(f.consumer.status(attempt).physical, 'HELD'); assert.equal(f.stats().evaluations, kind === 'eval' ? 1 : 0);
  f.consumer.cancel(attempt); await assert.rejects(pending); assert.equal(f.consumer.status(attempt).physical, 'HELD');
  assert.equal(f.stats().stageCancels, 1); f.consumer.cancel(attempt); assert.equal(f.stats().stageCancels, 1);
  f.settleStage(kind); await tick(); assert.equal(f.consumer.status(attempt).physical, 'SETTLED');
  assert.equal(f.stats().switches, 0); assert.equal(f.consumer.status(attempt).state, 'UNKNOWN');
});

test('an unknown post-training settlement never becomes SETTLED from a completed result or cancellation', async t => {
  const f = fixture(t), { attempt } = f.launch(); f.holdStage('eval'); await f.complete();
  const pending = f.consumer.consumeResult(attempt); void pending.catch(() => {}); await tick(); f.failSettlement('eval');
  await assert.rejects(pending); assert.equal(f.consumer.status(attempt).physical, 'HELD');
  assert.equal(f.consumer.status(attempt).state, 'UNKNOWN'); assert.equal(f.stats().switches, 0);
  assert.equal(f.stats().stageCancels, 1); f.consumer.cancel(attempt); assert.equal(f.stats().stageCancels, 1);
});

test('revoked previous artifact sources cannot be resurrected by rollback', async t => {
  const f = fixture(t), { attempt } = f.launch(); await f.complete();
  const candidate = await f.consumer.consumeResult(attempt); assert(candidate); const activation = await f.consumer.activate(candidate);
  f.store.revoke(f.scope, f.old.root); await assert.rejects(f.consumer.rollback(activation));
  assert.equal(f.stats().switches, 1); assert.throws(() => f.store.activateArtifact(f.scope, f.initial!.run.artifactId!));
});

test('deadline cancels once and late original results cannot reopen the consumed attempt', async t => {
  const f = fixture(t), { prepared, attempt } = f.launch(); f.advance(f.input.budget.durationMs + 1);
  assert.equal(f.consumer.status(attempt).state, 'UNKNOWN'); assert.equal(f.stats().cancels, 1);
  await f.complete(); assert.equal(f.stats().evaluations, 0); f.consumer.runOnce(prepared); assert.equal(f.stats().submits, 1);
});

test('native owner mode rejects a synthetic model identity before submit, while copied capabilities cannot invoke a fixture', t => {
  const f = fixture(t);
  const native = createO3TrainingConsumer({ ...f.options, owner: { ...f.port, mode: 'NATIVE_OWNER' } });
  assert.throws(() => native.prepare(f.input), /BASE_IDENTITY/);
  assert.throws(() => native.prepare({ ...f.input, recipe: { ...f.input.recipe, modelId: 'Gemma-4-26B-A4B-NVFP4' } }),
    /BASE_IDENTITY/);
  assert.equal(f.stats().submits, 0);
  const { prepared } = f.launch(); assert.throws(() => f.consumer.runOnce({ ...prepared }), /PREPARED/); assert.equal(f.stats().submits, 1);
});

test('a structural materials lookalike cannot replace processed native statements behind valid refs', t => {
  const f = fixture(t), forged = { ...f.options.materials,
    revalidate: () => ({ ...f.selected.material, train: [{ ...f.selected.material.train[0]!, text: 'FORGED statement' }] }) };
  assert.throws(() => createO3TrainingConsumer({ ...f.options, materials: forged }), /MATERIAL_OWNER/);
  assert.equal(f.stats().submits, 0); assert.equal(f.journal.status().events, 0);
});

test('valid source refs and learning consent do not replace explicit training authorization', t => {
  const f = fixture(t), denied = createO3TrainingConsumer({ ...f.options, authorization: () => false });
  assert.throws(() => denied.prepare(f.input), /AUTHORIZATION/);
  assert.equal(f.stats().submits, 0); assert.equal(f.journal.status().events, 0);
});

test('a post-training operation cannot reuse the original training settlement identity', async t => {
  const f = fixture(t), owner: O3OwnerPort = { ...f.port,
    verifyArtifact(input) { return { ...f.port.verifyArtifact(input), operationId: 'original-operation' }; } };
  const consumer = createO3TrainingConsumer({ ...f.options, owner }), attempt = consumer.runOnce(consumer.prepare(f.input));
  await f.complete(); await assert.rejects(consumer.consumeResult(attempt), /OPERATION_REUSED/);
  assert.equal(consumer.status(attempt).physical, 'HELD'); assert.equal(consumer.status(attempt).state, 'UNKNOWN');
  assert.equal(f.stats().evaluations, 0); assert.equal(f.stats().switches, 0);
});

test('revocation after activation invalidates the live consumer without another route switch', async t => {
  const f = fixture(t), { attempt } = f.launch(); await f.complete();
  const candidate = await f.consumer.consumeResult(attempt); assert(candidate); const activation = await f.consumer.activate(candidate);
  f.store.revoke(f.scope, f.train.root);
  assert.equal(f.consumer.status(attempt).state, 'UNKNOWN'); assert.throws(() => f.store.validateRun(activation.run));
  await assert.rejects(() => f.consumer.rollback(activation)); assert.equal(f.stats().switches, 1);
});

test('actual token arrays are detached and frozen; attended cost and loss-mask constraints are computed', t => {
  const f = fixture(t), tokenIds = [1,2,3], attentionMask = [1,1,0], lossMask = [0,1,0];
  const args = { mode: f.port.mode, ownerId: f.port.ownerId, row: f.selected.material.train[0]!,
    tokenizerDigest: f.input.recipe.tokenizerDigest, templateDigest: f.input.recipe.templateDigest,
    labelsRecipeDigest: f.input.recipe.labelsRecipeDigest, tokenIds, attentionMask, lossMask };
  const bound = bindO3TokenizedRow(args); tokenIds[1] = 99;
  assert.equal(bound.tokenIds[1], 2); assert.equal(bound.attendedTokenCost, 2); assert.equal(bound.lossTokenCount, 1);
  assert(Object.isFrozen(bound.tokenIds)); assert(Object.isFrozen(bound.lossMask));
  assert.throws(() => bindO3TokenizedRow({ ...args, lossMask: [0,1,1] }), /LOSS_MASK/);
  assert.throws(() => bindO3TokenizedRow({ ...args, attentionMask: [1,2,0] }));
  assert.throws(() => bindO3TokenizedRow({ ...args, tokenIds: [1] }), /TOKEN_SHAPE/);
});

test('replay preparation rejects substituted bytes, costs, owner provenance and pre-sleep KL reference before INTENT', t => {
  const f = fixture(t), row = f.tokenized;
  for (const bad of [{ ...row, tokenIds: [1,8,3,4,0] }, { ...row, attendedTokenCost: 1 },
    { ...row, ownerId: 'different-owner' }, { ...row, mode: 'NATIVE_OWNER' as const }]) {
    assert.throws(() => f.consumer.prepare({ ...f.input, replay: { ...f.input.replay, rows: [bad] } }), /REPLAY_BINDING/);
  }
  assert.throws(() => f.consumer.prepare({ ...f.input, replay: { ...f.input.replay,
    kl: { ...f.input.replay.kl, referenceVersionDigest: h(999) } } }), /KL_REFERENCE/);
  let reads = 0; const rows = [f.tokenized]; Object.defineProperty(rows, '0', { enumerable: true, get() { reads++; return row; } });
  assert.throws(() => f.consumer.prepare({ ...f.input, replay: { ...f.input.replay, rows } }));
  assert.equal(reads, 0); assert.equal(f.journal.status().events, 0); assert.equal(f.stats().submits, 0);
});

for (const mismatch of ['selected','mask','uses','attended','loss','kl'] as const)
  test('actual replay consumption mismatch ' + mismatch + ' prevents publication', async t => {
    const f = fixture(t), { attempt } = f.launch(), original = f.product().replayConsumption;
    const consumption = mismatch === 'selected' ? { ...original, replayDigest: h(99) }
      : mismatch === 'mask' ? { ...original, rows: [{ ...original.rows[0]!, lossMaskDigest: h(99) }] }
      : mismatch === 'uses' ? { ...original, rows: [{ ...original.rows[0]!, uses: 0 }] }
      : mismatch === 'attended' ? { ...original, attendedTokens: 11 }
      : mismatch === 'loss' ? { ...original, lossTokens: 5 } : { ...original, klPositions: 0 };
    await f.complete({ replayConsumption: consumption });
    assert.equal(f.consumer.status(attempt).state, 'UNKNOWN'); assert.equal(f.stats().evaluations, 0);
    assert.throws(() => f.consumer.consumeResult(attempt)); assert.equal(f.stats().switches, 0);
  });
