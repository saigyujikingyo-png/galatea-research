import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { createExactCounter, readExactCounterMissAttempts } from '../scripts/cognitive-eval.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { createCp1LocalBindings, projectCp1Timing } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import type { CognitiveCallTimingV2, CognitiveCycleResult } from '../src/live-choice-host.ts';

// Metadata-only fixtures: no real tokenizer, model, socket, original key or device.
const span = (startMs: number, endMs: number) => ({ startMs, endMs });
const timing: CognitiveCallTimingV2 = { clock: 'PROCESS_MONOTONIC_MS', startedAtMs: 11, returnedAtMs: 60,
  prepare: span(12, 20), raw: span(20, 30), decode: span(30, 31), commit: span(31, 35), count: [span(13, 16)] };
function syntheticResult(request: string, call: 'ROOT' | 'READ' | 'THINK', time: CognitiveCallTimingV2): CognitiveCycleResult {
  return { kind: 'SELECTED', cycleId: request, option: 'SILENT', delivery: null,
    note: { private: 'PRIVATE_NOTE_CANARY' },
    observation: { selectedOption: 'SILENT', execution: { status: 'NO_OUTPUT', option: 'SILENT', delivery: null },
      callsBefore: call === 'ROOT' ? 0 : 1, callsAfter: call === 'ROOT' ? 1 : 2, elapsedMonotonicMs: time.returnedAtMs - time.startedAtMs,
      diagnostic: { status: 'AVAILABLE', rawFinal: 'PRIVATE_RAW_CANARY', rawBinding: 'UNBOUND', context: null, raw: null,
        decision: null, physicalPendingAtHostReturn: false, opportunity: { root: 'root', call, request, cycle: 1, covers: { history: [0, 1], events: [0, 0] } }, timing: time } },
  } as unknown as CognitiveCycleResult;
}

test('V2 timing retains endpoint partitions and counts prepare subinterval only once', () => {
  const child = syntheticResult('read-child', 'READ', { ...timing, startedAtMs: 70, returnedAtMs: 95,
    prepare: span(71, 75), raw: span(75, 85), decode: span(85, 86), commit: span(86, 90), count: [span(72, 73)] });
  const root = { ...syntheticResult('root', 'ROOT', timing), readContinuation: { status: 'COMPLETED' as const, result: child },
    continuationTiming: { readWait: span(60, 70) } };
  const driver = { clock: 'PROCESS_MONOTONIC_MS' as const, startedAtMs: 0, returnedAtMs: 100, select: span(2, 5) };
  const projected = projectCp1Timing(driver, root);
  assert.equal(projected.partition, 'ENDPOINT_PARTITION'); assert.equal(projected.outerMs, 100);
  assert.equal(projected.root?.countMs, 3); assert.equal(projected.root?.prepareMs, 8);
  assert.equal(projected.continuation?.outerMs, 25); assert.equal(projected.continuation?.countMs, 1);
  assert.deepEqual(projected.unclassifiedIntervals, [span(0, 2), span(5, 12), span(35, 60), span(95, 100)]);
  assert.equal(projected.otherMs, 39);
  assert.equal(projected.exclusiveSegments.reduce((sum, part) => sum + part.endMs - part.startMs, 0) + projected.otherMs!, 100);
  const overlap = projectCp1Timing(driver, { ...root, continuationTiming: { readWait: span(34, 70) } });
  assert.equal(overlap.partition, 'INVALID_ORDER'); assert.equal(overlap.otherMs, null);
  const missing = projectCp1Timing(driver, { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(missing.partition, 'INCOMPLETE'); assert.equal(missing.root, null); assert.equal(missing.otherMs, null);
  const noCount = projectCp1Timing(driver, syntheticResult('root', 'ROOT', { ...timing, count: null }));
  assert.equal(noCount.root?.countMs, null);
});

test('a continuation keeps its own first content measurement and missing speech endpoints', () => {
  const rootCall = syntheticResult('root', 'ROOT', timing);
  const child = syntheticResult('read-child', 'READ', { ...timing, startedAtMs: 70, returnedAtMs: 85,
    firstClause: { rawCallAtMs: 75, postInvokedAtMs: 76, firstSseContentAtMs: 78,
      selectedSpokenClauseAtMs: null, firstSayHandover: null, sseDoneAtMs: null, responseEofAtMs: null } });
  const result = { ...rootCall, readContinuation: { status: 'COMPLETED' as const, result: child } };
  const projected = projectCp1Timing(undefined, result);
  assert.equal(projected.root?.firstClauseFromRawCallMs, undefined);
  assert.deepEqual(projected.continuation?.firstClauseFromRawCallMs, { post: 1, firstSseContent: 3,
    selectedSpokenClause: null, firstSayHandover: null, sseDone: null, responseEof: null });
});

test('V2 exact counter miss attempts are passive and include size rejection before any subprocess', () => {
  const counter = createExactCounter({ pythonPath: 'DO_NOT_EXECUTE', assetRoot: 'DO_NOT_READ',
    runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } }, 'off');
  assert.equal(readExactCounterMissAttempts(counter), 0);
  const messages = [{ role: 'user' as const, content: 'x'.repeat(524289) }];
  for (let n = 1; n <= 2; n++) {
    assert.throws(() => counter(messages), /COGNITIVE_EVAL_TOKENIZER_LIMIT/);
    assert.equal(readExactCounterMissAttempts(counter), n); assert.equal(readExactCounterMissAttempts(counter), n);
  }
  assert.equal(readExactCounterMissAttempts(() => 1), null); assert.equal(readExactCounterMissAttempts(null), null);
});

for (const version2 of [false, true]) test('V2 local assembly preserves ' + (version2 ? 'opt-in metadata privacy' : 'default log shape') + ' without tokenizer or network', t => {
  const root = mkdtempSync(join(tmpdir(), 'cp1-observation-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  let fetches = 0, sends = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = (() => { fetches++; throw new Error('NETWORK_MUST_NOT_RUN'); }) as typeof fetch;
  t.after(() => { globalThis.fetch = originalFetch; });
  const config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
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
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } },
    ...(version2 ? { observationVersion: 'V2' as const } : {}) };
  const bindings = createCp1LocalBindings(config, { send: () => { sends++; return 'not_sent'; } });
  t.after(() => bindings.close());
  const streamTiming = { ...timing, firstClause: { rawCallAtMs: 20, postInvokedAtMs: 21, firstSseContentAtMs: 22,
    selectedSpokenClauseAtMs: 24, sseDoneAtMs: 28, responseEofAtMs: 29, rawDelta: 'PRIVATE_STREAM_DELTA',
    firstSayHandover: { actionId: 'synthetic-say', atMs: 25, debugCopy: 'PRIVATE_STREAM_SPEECH' } } };
  const child = syntheticResult('child', 'READ', streamTiming), result = { ...syntheticResult('root', 'ROOT', streamTiming),
    readContinuation: { status: 'COMPLETED' as const, result: child } };
  bindings.observe!({ phase: 'HOST_RETURN', requestId: 'root', result });
  const path = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-'))!);
  const bytes = readFileSync(path, 'utf8'), rows = bytes.trim().split('\n').map(line => JSON.parse(line));
  assert.equal(rows.length, 2); assert.equal(rows[0].format, version2 ? 'CP1_LOCAL_OBSERVATION_V2' : 'CP1_LOCAL_OBSERVATION_V1');
  assert.equal(fetches, 0); assert.equal(sends, 0); assert(!bytes.includes('PRIVATE_RAW_CANARY')); assert(!bytes.includes('PRIVATE_NOTE_CANARY'));
  assert(!bytes.includes('PRIVATE_STREAM_'));
  if (version2) {
    for (const endpoints of [rows[1].result.observation.timing, rows[1].readContinuation.result.observation.timing,
      rows[1].timing.root.endpoints, rows[1].timing.continuation.endpoints]) {
      assert.equal(endpoints.firstClause.firstSseContentAtMs, 22);
      assert.deepEqual(endpoints.firstClause.firstSayHandover, { actionId: 'synthetic-say', atMs: 25 });
    }
    assert.deepEqual(rows[0].versions, { promptView: 'V1', decisionProtocol: 'V5', edgeContract: '0.3', sessionProfile: 'default' });
    assert.equal(rows[0].tokenizer.missAttempts, 0); assert.equal(rows[1].counterMissAttempts, 0);
    assert.equal(rows[1].readContinuation.result.observation.opportunity.call, 'READ');
  } else {
    assert.equal(rows[0].versions, undefined); assert.equal(rows[0].tokenizer.distinctCountsUsed, 'NOT_EXPOSED_BY_ORIGINAL_COUNTER');
    assert.equal(rows[1].counterMissAttempts, undefined); assert.equal(rows[1].timing, undefined);
    assert.equal(rows[1].readContinuation.result.observation.opportunity, undefined);
  }
});
