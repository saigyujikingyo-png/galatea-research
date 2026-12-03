import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import workerThreads from 'node:worker_threads';
import test from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { CP1_LOCAL_LIMITS, CP1_30M_120_LIMITS, createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';

function configAt(root, profile) {
  const runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  const selected = profile === 'cp1-30m-120-v1', maxCalls = selected ? 120 : 32;
  return { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls,
      ...(selected ? { callBudgetProfile: profile, storageProfile: 'blocks-br4-safety-br4-v1' } : {}) },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: 'synthetic-journal', body: { body_id: 'synthetic-body', label: 'Synthetic' } }, disclosure: 'BOUND_ROUTE',
    expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
      maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: maxCalls, hourly: maxCalls, daily: maxCalls },
    timeoutMs: 5000, maxInputTokens: 8192, observationVersion: 'V2',
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 1, initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } } };
}

for (const profile of [undefined, 'cp1-30m-120-v1']) {
  test(`CP1 ${profile ?? 'default'} construct, probe and close leave tokenizer dormant`, async t => {
    const root = mkdtempSync(join(tmpdir(), 'cp1-profile-'));
    writeFileSync(join(root, 'INDEX.md'), 'Synthetic CP1 configuration and close. No model or tokenizer execution. Retained.\n');
    t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
    const cfg = configAt(root, profile), profileEnabled = profile !== undefined;
    const replacement = t.mock.method(workerThreads, 'Worker', function () { throw new Error('MUST_NOT_START_WORKER'); });
    syncBuiltinESMExports();
    t.after(() => { replacement.mock.restore(); syncBuiltinESMExports(); });
    const bindings = createCp1LocalBindings(cfg, { send: () => { throw new Error('MUST_NOT_SEND'); } });
    try {
      assert.equal(bindings.perception.probe().kind, 'link_probe');
      const closing = bindings.close();
      if (profileEnabled) {
        assert(closing instanceof Promise); assert.equal(bindings.close(), closing); await closing;
      } else assert.equal(closing, undefined);
      await bindings.close();
    } finally { await bindings.close(); }
    assert.equal(replacement.mock.callCount(), 0);
    const log = readdirSync(cfg.runDirectory).filter(name => name.endsWith('.ndjson'));
    assert.equal(log.length, 1);
    const rows = readFileSync(join(cfg.runDirectory, log[0]), 'utf8').trim().split('\n').map(line => JSON.parse(line));
    assert.deepEqual(rows.map(row => row.phase), ['START', 'CLOSE']);
    const start = rows[0];
    assert.equal(start.versions.sessionProfile, profile ?? 'default');
    assert.equal(start.callBudgetProfile, profile);
    assert.equal(start.limits.vaultLifetimeCalls, profileEnabled ? 120 : 32);
    assert.equal(start.limits.vaultConfiguredCalls, profileEnabled ? 120 : 32);
    assert.equal(start.limits.counterDistinctCounts, profileEnabled ? 1081 : 192);
    assert.equal(start.tokenizer.mode, profileEnabled ? 'PERSISTENT_EXACT_V1' : undefined);
    assert.equal(start.tokenizer.missAttempts, 0); assert.equal(start.vaultReserved, 0);
    assert.equal(rows[1].closeError, false);
  });
}

test('CP1 refuses invalid or mismatched finite session profiles before runtime or tokenizer access', () => {
  const base = { mode: 'create', run: null, authority: { mode: 'create' }, disclosure: 'BOUND_ROUTE', perception: {},
    get tokenizer() { throw new Error('MUST_NOT_READ_TOKENIZER'); },
    get runDirectory() { throw new Error('MUST_NOT_TOUCH_RUNTIME'); } };
  const cases = [
    { callBudgetProfile: null, maxCalls: 120, storageProfile: 'blocks-br4-safety-br4-v1' },
    { callBudgetProfile: 'future', maxCalls: 120, storageProfile: 'blocks-br4-safety-br4-v1' },
    { callBudgetProfile: 'cp1-30m-120-v1', maxCalls: 32, storageProfile: 'blocks-br4-safety-br4-v1' },
    { callBudgetProfile: 'cp1-30m-120-v1', maxCalls: 119, storageProfile: 'blocks-br4-safety-br4-v1' },
    { callBudgetProfile: 'cp1-30m-120-v1', maxCalls: 120 },
    { callBudgetProfile: 'cp1-30m-120-v1', maxCalls: 120, storageProfile: 'blocks-br4-v1' },
    { maxCalls: 120 },
  ];
  for (const vault of cases) {
    // Keep the sentinel accessors without evaluating them while assembling the request.
    const config = Object.create(null, { ...Object.getOwnPropertyDescriptors(base), vault: { value: vault } });
    assert.throws(() => createCp1LocalBindings(config, { send: () => { throw new Error('MUST_NOT_SEND'); } }), /CP1_(SESSION_PROFILE|CONFIG_LIMIT)/);
  }
  assert.deepEqual(CP1_LOCAL_LIMITS, { vaultLifetimeCalls: 32, counterDistinctCounts: 192, counterDeadlineMs: 15000 });
  assert.deepEqual(CP1_30M_120_LIMITS, { vaultLifetimeCalls: 120, counterDistinctCounts: 1081, counterDeadlineMs: 15000 });
});
