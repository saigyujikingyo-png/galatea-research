import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { CP1_DECISION_POLICY } from '../examples/cp1-local-config.mjs';
import { generateKeySet } from '../src/anchored-codec.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';

// Real local assembly and log projection, with synthetic result input. Native Host
// execution and the real tokenizer are covered separately, not claimed here.
const vector = value => Object.fromEntries(DECISION_OPTIONS.map(option => [option, value]));
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
function choose(parameters, tied) {
  return selectDecision({ parameters, seed: 1, initiative: false, modulation, mask: vector(true),
    decision: { version: 4, z: { ...vector(0), THINK: tied ? 4 : 1, SPEAK: 4 },
      payloads: { THINK: { note: 'Synthetic private note.' }, SPEAK: { text: 'Synthetic reply.' } } } });
}
test('the explicit CP1 TOP candidate does not sample a lower eligible preference', () => {
  assert.equal(CP1_DECISION_POLICY.selection, 'top');
  assert.equal(MODEL_ONLY_DECISION_POLICY.selection, undefined);
  const unique = choose(CP1_DECISION_POLICY, false);
  assert.equal(unique.selected.option, 'SPEAK'); assert.equal(unique.draw, null);
  assert.deepEqual(unique.tied, ['SPEAK']); assert(unique.probabilities.THINK > 0);
  const tied = choose(CP1_DECISION_POLICY, true);
  assert.deepEqual(tied.tied, ['THINK', 'SPEAK']); assert.equal(tied.selected.option, 'SPEAK');
  assert.equal(tied.draw, 0.6270739405881613);
});

for (const selection of ['sample', 'top']) for (const version2 of [false, true]) {
  test(`CP1 ${selection} ${version2 ? 'V2' : 'V1'} reports the captured policy without private payloads`, t => {
    const root = mkdtempSync(join(tmpdir(), 'cp1-top-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
    t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
    const parameters = structuredClone(selection === 'top' ? CP1_DECISION_POLICY : MODEL_ONLY_DECISION_POLICY);
    const originalSha = createHash('sha256').update(JSON.stringify(parameters)).digest('hex');
    const situated = { version: 'situated-v1', channels: { voice: true, text: false }, declared: ['PRIVATE_DECLARATION_CANARY'] };
    const declarationJson = JSON.stringify(situated.declared);
    const config = { mode: 'create', run: null, runDirectory,
      authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
      vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 2 },
      identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
      contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route',
        sender: { id: 'synthetic-sender', displayName: 'Synthetic' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
      perception: { journalId: 'synthetic-journal', body: { body_id: 'synthetic-body', label: 'Synthetic' } }, disclosure: 'BOUND_ROUTE',
      expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
      http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
        maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
      tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'),
        runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
      memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 2, hourly: 2, daily: 2 }, timeoutMs: 5000, maxInputTokens: 8192,
      decision: { parameters, seed: 1, initiative: false, modulation }, ...(version2 ? { observationVersion: 'V2' } : {}),
      ...(selection === 'top' ? { situated } : {}) };
    let sends = 0;
    const bindings = createCp1LocalBindings(config, { send: () => { sends++; return 'not_sent'; } });
    t.after(() => bindings.close());
    const original = structuredClone(parameters);
    parameters.temperatureBase = 1.3; // START must retain the configuration captured at construction.
    situated.declared[0] = 'Changed after capture'; situated.channels.text = true;
    for (const tied of [false, true]) {
      const selected = choose(original, tied);
      bindings.observe({ phase: 'HOST_RETURN', requestId: tied ? 'tied' : 'unique',
        result: { kind: 'SELECTED', cycleId: 'synthetic-cycle', option: selected.selected.option, delivery: null,
          observation: { selectedOption: selected.selected.option,
            execution: { status: 'NO_OUTPUT', option: selected.selected.option, delivery: null },
            callsBefore: 0, callsAfter: 0, elapsedMonotonicMs: 0,
            diagnostic: { status: 'AVAILABLE', rawFinal: 'PRIVATE_RAW_CANARY', rawBinding: 'UNBOUND', context: null, raw: null,
              decision: { seed: 1, mask: vector(true), selection: selected }, physicalPendingAtHostReturn: false } } } });
    }
    bindings.close();
    const path = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-')));
    const bytes = readFileSync(path, 'utf8'), rows = bytes.trim().split('\n').map(line => JSON.parse(line));
    assert.equal(sends, 0); assert.equal(rows.length, 4);
    assert(!bytes.includes('PRIVATE_RAW_CANARY')); assert(!bytes.includes('Synthetic private note.')); assert(!bytes.includes('Synthetic reply.'));
    assert(!bytes.includes('PRIVATE_DECLARATION_CANARY')); assert(!bytes.includes('Changed after capture'));
    assert.deepEqual(rows[0].decisionPolicy, selection === 'top' ? { selection: 'top', parametersSha256: originalSha } : undefined);
    assert.deepEqual(rows[0].situated, selection === 'top' ? { version: 'situated-v1', channels: { voice: true, text: false },
      declarations: { lines: 1, utf8Bytes: Buffer.byteLength(declarationJson),
        sha256: createHash('sha256').update(declarationJson).digest('hex') } } : undefined);
    for (let index = 1; index <= 2; index++) {
      const trace = rows[index].result.observation.decisionTrace;
      assert.equal(trace.policy, version2 ? (selection === 'top' ? 'TOP' : 'SAMPLED') : undefined);
      assert.deepEqual(trace.tied, version2 && selection === 'top' ? (index === 1 ? ['SPEAK'] : ['THINK', 'SPEAK']) : undefined);
      assert.equal(trace.selected, rows[index].result.option);
      if (selection === 'top') assert.equal(trace.draw, index === 1 ? null : 0.6270739405881613);
      else assert.equal(trace.draw, 0.6270739405881613);
      assert.equal(trace.temperature, original.temperatureBase);
    }
  });
}

test('CP1 validates the situated version before touching storage or tokenizer configuration', () => {
  assert.throws(() => createCp1LocalBindings({ mode: 'create', run: null, authority: { mode: 'create' }, disclosure: 'BOUND_ROUTE',
    situated: { version: 'future', channels: { voice: true, text: false }, declared: [] },
    get vault() { throw new Error('MUST_NOT_TOUCH_VAULT'); }, get tokenizer() { throw new Error('MUST_NOT_TOUCH_TOKENIZER'); } },
  { send: () => { throw new Error('MUST_NOT_SEND'); } }), { code: 'SITUATED_CONTEXT' });
});
