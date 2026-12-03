import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig, Cp1AffectConfig } from '../src/cp1-local-bindings.ts';
import { FIXED_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { liveNetworkN2TensorLayout } from '../src/affect-live-network-n2.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';

const modulation = { explorationTemperature: .6, proactiveThreshold: .55, restBias: .4, verbosity: .3, riskAversion: .65 };
function artifacts(root: string) {
  // H=1: 60 input + 3 recurrent + 6 biases + tau + 3 head weights + 3 head biases.
  const bytes = Buffer.alloc(76 * 4); bytes.writeFloatLE(5000, 69 * 4);
  const weightsSha256 = createHash('sha256').update(bytes).digest('hex');
  const manifestPath = join(root, 'synthetic-manifest.json'), weightsPath = join(root, 'synthetic-weights.f32');
  writeFileSync(weightsPath, bytes);
  writeFileSync(manifestPath, JSON.stringify({ format: 'affect-live-n1', hidden: 1, inputs: 20, weightsSha256 }));
  return { mode: 'network' as const, manifestPath, weightsPath, weightsSha256 };
}
function fixture(t: TestContext, configure: (root: string) => Cp1AffectConfig | undefined, version2 = true) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-affect-config-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const affect = configure(root);
  const config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 2 },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route', sender: { id: 'synthetic-sender', displayName: 'Synthetic' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: 'synthetic-journal', body: { body_id: 'synthetic-body', label: 'Synthetic' } },
    disclosure: 'BOUND_ROUTE', expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
      maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 2, hourly: 2, daily: 2 }, timeoutMs: 5000, maxInputTokens: 8192,
    decision: { parameters: FIXED_DECISION_POLICY, seed: 1, initiative: false, modulation, ...(affect === undefined ? {} : { affect }) },
    ...(version2 ? { observationVersion: 'V2' as const } : {}) };
  const bindings = createCp1LocalBindings(config, { send() { throw new Error('MUST_NOT_SEND'); } });
  t.after(() => bindings.close());
  const path = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-'))!);
  const rows = () => readFileSync(path, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  return { root, affect, bindings, config, rows };
}

test('CP1 only adds enabled-network metadata; off keeps nonneutral operator configuration and no new artifact access', t => {
  for (const version2 of [false, true]) for (const affect of [undefined, { mode: 'off' as const }]) {
    const f = fixture(t, () => affect, version2);
    assert.equal(f.rows()[0].affect, undefined);
    assert.equal(f.rows()[0].affectSession, undefined);
    assert.deepEqual(f.config.decision.modulation, modulation);
    f.bindings.close();
    assert.deepEqual(f.rows().map(row => row.phase), ['START', 'CLOSE']);
  }
});
test('CP1 loads an exact artifact once at construction; later replacement cannot hot reload the instance', t => {
  const f = fixture(t, artifacts), affect = f.affect!;
  if (affect.mode !== 'network') throw new Error('EXPECTED_NETWORK');
  assert.deepEqual(f.rows()[0].affect, { mode: 'network', format: 'affect-live-n1', weightsSha256: affect.weightsSha256, loaded: true,
    decisionWeightsAllZero: false, decisionParametersSha256: createHash('sha256').update(JSON.stringify(FIXED_DECISION_POLICY)).digest('hex') });
  // Replacing only these synthetic files is not an activation mechanism.
  writeFileSync(affect.weightsPath, Buffer.from([1])); writeFileSync(affect.manifestPath, '{}');
  f.bindings.perception.port.capture(); f.bindings.close();
  assert.equal(f.rows()[0].affect.loaded, true);
  assert.deepEqual(f.rows().map(row => row.phase), ['START', 'CLOSE']);
});
for (const bad of ['missing', 'digest', 'manifest', 'numeric'] as const) {
  test('CP1 bad ' + bad + ' artifact stays available with explicitly unloaded network and no hand fallback', t => {
    const f = fixture(t, root => {
      const a = artifacts(root);
      if (bad === 'missing') a.weightsPath = join(root, 'not-present.f32');
      if (bad === 'digest') a.weightsSha256 = '0'.repeat(64);
      if (bad === 'manifest') writeFileSync(a.manifestPath, '{');
      if (bad === 'numeric') {
        const bytes = readFileSync(a.weightsPath); bytes.writeFloatLE(NaN, 0); writeFileSync(a.weightsPath, bytes);
        a.weightsSha256 = createHash('sha256').update(bytes).digest('hex');
        writeFileSync(a.manifestPath, JSON.stringify({ format: 'affect-live-n1', hidden: 1, inputs: 20, weightsSha256: a.weightsSha256 }));
      }
      return a;
    });
    assert.equal(f.rows()[0].affect.loaded, false);
    assert.equal(f.rows()[0].affect.mode, 'network');
    assert.doesNotThrow(() => f.bindings.perception.port.capture());
    f.bindings.close(); assert.deepEqual(f.rows().map(row => row.phase), ['START', 'CLOSE']);
  });
}
test('malformed or non-V2 network configuration is refused before opening authority, tokenizer or files', () => {
  function rejected(affect: unknown, version2 = true) {
    const reads = { authorityDirectory: 0, vaultKeys: 0, tokenizer: 0, runDirectory: 0 };
    function unavailable(key: keyof typeof reads): never { reads[key]++; throw new Error('MUST_NOT_READ_' + key); }
    // Session limits are pure configuration and are captured before affect validation.
    // These sentinels guard the later resource inputs, not the act of reading vault data.
    const config = { mode: 'create', run: null,
      authority: { mode: 'create', get directory() { return unavailable('authorityDirectory'); } },
      vault: { maxCalls: 2, get keys() { return unavailable('vaultKeys'); } },
      limits: { total: 2, hourly: 2, daily: 2 }, disclosure: 'BOUND_ROUTE', perception: {},
      ...(version2 ? { observationVersion: 'V2' } : {}), decision: { affect },
      get tokenizer() { return unavailable('tokenizer'); }, get runDirectory() { return unavailable('runDirectory'); },
    } as unknown as Cp1LocalBindingsConfig;
    assert.throws(() => createCp1LocalBindings(config, { send: () => 'not_sent' }), /CP1_AFFECT_CONFIG/);
    assert.deepEqual(reads, { authorityDirectory: 0, vaultKeys: 0, tokenizer: 0, runDirectory: 0 });
  }
  for (const affect of [{ mode: 'v0' }, { mode: 'off', extra: true },
    { mode: 'network', manifestPath: 'relative', weightsPath: 'relative', weightsSha256: '0'.repeat(64) },
    { get mode() { throw new Error('MUST_NOT_CALL'); } }]) rejected(affect);
  rejected({ mode: 'network' }, false);
});

function n2Artifacts(root: string): Cp1AffectConfig {
  const shape = { hidden: 2, projection: 3, layers: 2 as const, gainMode: 'learned' as const };
  const layout = liveNetworkN2TensorLayout(shape), last = layout.at(-1)!;
  const bytes = Buffer.alloc((last.offset + last.length) * 4);
  for (const tensor of layout) if (tensor.name.endsWith('.tauMs'))
    for (let i = 0; i < tensor.length; i++) bytes.writeFloatLE(5000, (tensor.offset + i) * 4);
  const weightsSha256 = createHash('sha256').update(bytes).digest('hex');
  const manifestPath = join(root, 'synthetic-n2-manifest.json'), weightsPath = join(root, 'synthetic-n2.f32');
  writeFileSync(weightsPath, bytes);
  writeFileSync(manifestPath, JSON.stringify({ format: 'affect-live-n2', ...shape,
    sourceVersions: { native19: 'core-native19/1', B12: 'synthetic-b', D6: 'synthetic-d', E64: 'unconnected' },
    e64Binding: null, weightsSha256 }));
  return { mode: 'network-n2', manifestPath, weightsPath, weightsSha256 };
}

test('CP1 n2 construction loads the grouped artifact and later capture remains available', t => {
  const f = fixture(t, n2Artifacts), a = f.affect!;
  if (a.mode !== 'network-n2') throw new Error('EXPECTED_N2');
  assert.equal(f.rows()[0].affect.mode, 'network-n2');
  assert.equal(f.rows()[0].affect.format, 'affect-live-n2');
  assert.equal(f.rows()[0].affect.loaded, true);
  assert.equal(f.rows()[0].affect.weightsSha256, a.weightsSha256);
  assert.equal(typeof f.rows()[0].affectSession.startMs, 'number');
  writeFileSync(a.weightsPath, Buffer.from([1])); writeFileSync(a.manifestPath, '{}');
  assert.doesNotThrow(() => f.bindings.perception.port.capture());
  assert.equal(f.rows()[0].affect.loaded, true);
});

test('CP1 n2 never guesses another artifact format and keeps an unavailable model explicit', t => {
  const f = fixture(t, root => ({ ...artifacts(root), mode: 'network-n2' }));
  assert.equal(f.rows()[0].affect.mode, 'network-n2');
  assert.equal(f.rows()[0].affect.loaded, false);
  assert.doesNotThrow(() => f.bindings.perception.port.capture());
});

test('CP1 START records the loaded prior artifact format rather than the n2 family default', t => {
  const f = fixture(t, root => {
    const a = n2Artifacts(root);
    if (a.mode !== 'network-n2') throw new Error('EXPECTED_N2');
    const manifest = JSON.parse(readFileSync(a.manifestPath, 'utf8'));
    manifest.format = 'affect-live-n2-prior-v1';
    manifest.readoutBaseline = { estimator: 'scene-macro-known-v1', probabilities: Array(7).fill(.5),
      trainManifestSha256: '1'.repeat(64), labelRuleSha256: '2'.repeat(64) };
    writeFileSync(a.manifestPath, JSON.stringify(manifest));
    return a;
  });
  assert.equal(f.rows()[0].affect.loaded, true);
  assert.equal(f.rows()[0].affect.format, 'affect-live-n2-prior-v1');
  assert.equal(f.rows()[0].affect.mode, 'network-n2');
});
