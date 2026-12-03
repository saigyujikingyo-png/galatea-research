import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MemoryStore } from '../src/store.ts';
import { BackgroundState } from '../src/background-state.ts';
import { CoupledSession } from '../src/coupled-runtime.ts';
import { HttpInteractionProvider } from '../src/http-interaction.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import type { InteractionRequest, InteractionResponse } from '../src/interaction.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { loadAffectWeights } from '../src/affect-network.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import { CoreError } from '../src/validation.ts';

const WHO = { tenantId: 'synthetic-shell', subjectId: 'subject', personaId: 'persona', relationshipId: 'relation' };
const REPLY: InteractionResponse = { version: 1, responseText: 'Synthetic reply', memoryProposal: null,
  appraisal: { kind: 'appraisal-hypothesis', confidence: 0, valence: 0, arousal: 0, uncertainty: 0, fatigue: 0 } };

function fixture(t: TestContext) {
  let now = 0, serial = 0;
  const store = new MemoryStore(':memory:', { clock: { wall: () => 100_000 + now, monotonic: () => now } });
  t.after(() => store.close());
  const scope = store.ensureScope(WHO);
  const source = (statement = 'public-topic synthetic percept') => {
    const event = store.acceptEvent(scope, { source: 'synthetic-shell', eventKey: String(++serial), evidence: {
      speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: statement, occurredAt: null,
    } });
    const job = store.beginJob(scope, [event]), lease = store.claimLease(scope, job.id);
    store.propose(scope, job.id, lease.token, { kind: 'episode', basis: 'self_report', statement,
      validFrom: null, validTo: null });
    return { id: store.publish(scope, job.id, lease.token).id, revision: 1 };
  };
  return { store, scope, source, clock: () => now, advance: (ms: number) => { now += ms; } };
}

function assertProjectedRecall(value: unknown, expected: InteractionRequest['recalled']) {
  assert(Array.isArray(value));
  for (const row of value) {
    assert.deepEqual(Object.keys(row).sort(), ['basis', 'ref', 'statement']);
    assert.deepEqual(Object.keys(row.ref).sort(), ['id', 'revision']);
  }
  assert.deepEqual(value, expected);
}

test('S0-4: HTTP sends selected content without internal state or nested diagnostic fields', async () => {
  const resources = new InteractionResources(new RequestBudget({ total: 2, hourly: 2, daily: 2 }, () => 0));
  let sent: Record<string, unknown> | undefined, rawBody = '', checked = 0;
  const provider = new HttpInteractionProvider({ transport: 'local_http', endpoint: 'http://127.0.0.1/synthetic', model: 'synthetic' },
    resources, { clock: () => 0, fetch: (async (_url, init) => {
      rawBody = String(init?.body);
      const body = JSON.parse(rawBody);
      sent = JSON.parse(body.messages[1].content);
      return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
        message: { role: 'assistant', content: JSON.stringify(REPLY) } }] }),
      { status: 200, headers: { 'content-type': 'application/json' } });
    }) as typeof fetch });
  const input = {
    sessionId: 'synthetic-session', requestId: 'synthetic-request', kind: 'user',
    selectedText: 'Public synthetic content: the word motive is permitted in quoted text.',
    recalled: [{ ref: { id: 'synthetic-ref', revision: 7, hidden: 'PRIVATE_REF_SENTINEL' },
      statement: 'Public synthetic recalled content', basis: 'self_report', beforeRank: 1, afterRank: 2,
      beforeScore: 0.2, afterScore: 0.7, features: { social: 0.3, novelty: 0.4, disengagement: 0.5 },
      hidden: 'PRIVATE_RECALL_SENTINEL' }],
    engineeredPrior: { background: { attentionPrior: { social: 0.8, novelty: 0.7, disengagement: 0.6 },
      sourceRefs: [], latent: { marker: 'PRIVATE_STATE_SENTINEL' } }, neural: null, backend: 'baseline' },
    motive: 'affiliation', diagnostics: { secret: 'PRIVATE_TOP_SENTINEL' },
    signal: new AbortController().signal, validateBeforeSend: () => { checked++; },
  } as unknown as InteractionRequest;
  await provider.interact(input);
  assert(sent);
  assert.deepEqual(Object.keys(sent).sort(), ['recalled', 'selectedText']);
  assert.equal(sent.selectedText, input.selectedText);
  assertProjectedRecall(sent.recalled, [{ ref: { id: 'synthetic-ref', revision: 7 },
    statement: 'Public synthetic recalled content', basis: 'self_report' }]);
  for (const marker of ['engineeredPrior', 'PRIVATE_STATE_SENTINEL', 'PRIVATE_REF_SENTINEL',
    'PRIVATE_RECALL_SENTINEL', 'PRIVATE_TOP_SENTINEL']) assert(!rawBody.includes(marker), marker);
  assert.equal(checked, 1);
  assert.equal(resources.budget.usage.total, 1);
});

test('S0-4: the native coupled caller also projects before a non-HTTP provider receives the request', async t => {
  const f = fixture(t), statement = 'public-topic synthetic percept', ref = f.source(statement);
  let captured: InteractionRequest | undefined;
  const resources = new InteractionResources(new RequestBudget({ total: 2, hourly: 2, daily: 2 }, f.clock));
  const session = new CoupledSession(f.store, f.scope, { clock: f.clock, resources,
    provider: { interact: async request => { captured = request; return REPLY; } } });
  t.after(() => session.stopScheduler());
  session.setHostContext({ quiet: false, available: true, ttlMs: 300_000 }); session.resume();
  await session.submit({ sessionId: session.sessionId, id: 'synthetic-input',
    selectedText: 'Public synthetic input', recallQuery: 'public-topic' });
  assert(captured);
  assert.deepEqual(Object.keys(captured).sort(), ['recalled', 'requestId', 'selectedText', 'signal', 'validateBeforeSend']);
  assertProjectedRecall(captured.recalled, [{ ref, statement, basis: 'self_report' }]);
});

for (const outcome of ['engaged', 'declined', 'tiring', 'neutral'] as const) {
  test(`S0-5: ${outcome} records no reward and does not renew a target deadline`, t => {
    const f = fixture(t), ref = f.source();
    const state = new BackgroundState(f.store, f.scope, { clock: f.clock });
    const control = new BackgroundState(f.store, f.scope, { clock: f.clock });
    for (const instance of [state, control]) instance.observe({ id: 'observed', refs: [ref],
      novelty: 0.7, socialRelevance: 0.4, demand: 0.6 });
    f.advance(700);
    const expected = control.read();
    const receipt = state.recordOutcome({ id: 'outcome', ref, origin: 'external-observation', outcome });
    assert.equal(receipt.status, 'applied');
    assert.deepEqual(receipt.view.latent, expected.latent);
    assert.deepEqual(receipt.view.targets, expected.targets);
    assert.equal(receipt.view.targetValidUntil, expected.targetValidUntil);
    assert.equal(state.recordOutcome({ id: 'outcome', ref, origin: 'external-observation', outcome }).status, 'duplicate');
    assert.throws(() => state.recordOutcome({ id: 'renamed', ref, origin: 'external-observation', outcome }),
      (error: unknown) => error instanceof CoreError && error.code === 'BACKGROUND_OUTCOME_SOURCE_REPLAY');
  });
}

for (const knownSlots of [[2], [3], [2, 3]]) {
test(`S0-5: external interaction slots ${knownSlots.join('/')} stay unknown and do not consume evidence`, t => {
  const parent = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const rel = relative(source, parent);
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)));
  assert(rel === '..' || rel.startsWith('..' + sep) || isAbsolute(rel), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const root = mkdtempSync(join(parent, 'sensory-state-isolation-'));
  t.diagnostic('SYNTHETIC_TEMP_RETAINED: ' + root);
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000), keys = generateKeySet();
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic', identity: 'synthetic',
    storageDomain: 'synthetic-storage', authority, keys, schemaVersion: 2 }, 4, { clock: { wall: wall.sample, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO);
  const event = store.acceptEvent(scope, { source: 'synthetic', eventKey: 'percept', evidence: { speakerId: WHO.subjectId,
    speakerRole: 'subject', mode: 'self_report', selectedText: 'synthetic percept', occurredAt: null } });
  const job = store.beginJob(scope, [event]), lease = store.claimLease(scope, job.id);
  store.propose(scope, job.id, lease.token, { kind: 'claim', basis: 'self_report', statement: 'synthetic percept', validFrom: null, validTo: null });
  const ref = { id: store.publish(scope, job.id, lease.token).id, revision: 1 };
  const h = 8, bytes = Buffer.alloc((3 * h * h + 167 * h + 16) * 4);
  let offset = 0;
  for (const [count, value] of [[3 * h * 48, 0.015], [3 * h * h, 0.01], [3 * h, 0.001], [3 * h, 0.002],
    [h, 20_000], [16 * h, 0.025], [16, 0.03]]) {
    for (let i = 0; i < count!; i++, offset += 4) bytes.writeFloatLE(value!, offset);
  }
  assert.equal(offset, bytes.byteLength);
  const expectedSha256 = createHash('sha256').update(bytes).digest('hex');
  const weights = loadAffectWeights({ format: 'affect-leaky-gru-v1', featureSchema: AFFECT_FEATURE_SCHEMA,
    hiddenSize: h, weightsSha256: expectedSha256 }, bytes, expectedSha256);
  const host = createAffectFeatureShadow({ vault, run: store.beginRun(scope), identity: WHO, refs: [ref], weights,
    expectedSha256, clockDomain: 'synthetic', clock: mono.sample });
  t.after(() => { host.close(); vault.close(); authority.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  values[9] = 0.4; mask[9] = true;
  assert.equal(host.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'context', origin: 'external', private: false,
    refs: [ref], observedAtWallMs: 100_000, values, mask }).status, 'accepted');
  const before = host.readPrivate();
  values[9] = 0; mask[9] = false;
  for (const slot of knownSlots) { values[slot] = 1; mask[slot] = true; }
  const result = host.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'interaction', origin: 'external', private: false,
    refs: [ref], observedAtWallMs: 100_000, values, mask });
  assert.equal(result.status, 'unavailable');
  assert.equal(result.snapshot.reason, 'interaction-unbound');
  const after = host.readPrivate();
  assert.deepEqual(after.values.slice(2, 4), [0, 0]); assert.deepEqual(after.mask.slice(2, 4), [false, false]);
  assert.deepEqual(after.missingReasons.slice(2, 4), ['interaction-unbound', 'interaction-unbound']);
  assert.deepEqual(after.predictions, before.predictions);
  assert.equal(after.stateGeneration, before.stateGeneration);
  assert.equal(after.consumedRootsAndChannels, before.consumedRootsAndChannels);
  assert.deepEqual(after.contributions, before.contributions);
});
}
