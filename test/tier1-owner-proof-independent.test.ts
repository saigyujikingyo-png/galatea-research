import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { Tier1Proof03Error, validateTier1OwnerProof03 } from '../src/tier1-owner-proof.ts';
import { ownerProofFixture } from './fixtures/tier1-owner-proof-fixture.ts';
import { TLS_B } from './fixtures/tier1-generation-tls-material.ts';

// Independent acceptance expectations frozen against the public 0.3 contract before
// reading validator implementation. All inputs are synthetic declarations. Nothing
// here invokes the owner harness, driver, credentials, filesystem proofs or a service.
// The author's fixture is used ONCE to serialize a valid baseline. Mutations below
// never call its input() again: missing request/route bindings must stay missing.
type Input = Parameters<typeof validateTier1OwnerProof03>[0];
type JsonObject = Record<string, unknown>;
const digest = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex');
const atMs = Date.parse('2026-11-04T12:00:00Z');
const fixedCodes = new Set(['JSON', 'HASH', 'DIGEST', 'SHAPE', 'VALUE', 'TIME', 'VERSION',
  'BINDING', 'GENERATION', 'CERTIFICATE', 'CUSTODY', 'CHECKS', 'WATCHDOG'].map(code => 'TIER1_PROOF03_' + code));
function object(value: unknown): JsonObject {
  assert(value !== null && typeof value === 'object' && !Array.isArray(value));
  return value as JsonObject;
}
function change(raw: string, path: string, value: unknown, remove = false): string {
  const root = object(JSON.parse(raw));
  const parts = path.split('.');
  let parent = root;
  for (const key of parts.slice(0, -1)) parent = object(parent[key]);
  const key = parts.at(-1)!;
  if (remove) delete parent[key]; else parent[key] = value;
  return JSON.stringify(root);
}
function wire(input: Input, changed: Partial<Pick<Input, 'proofJson' | 'planJson' | 'evidenceJson'>>,
  rebind: { request?: boolean; route?: boolean } = {}): Input {
  const planJson = changed.planJson ?? input.planJson, proofJson = changed.proofJson ?? input.proofJson;
  let evidenceJson = changed.evidenceJson ?? input.evidenceJson;
  if (rebind.request || rebind.route) {
    const envelope = object(JSON.parse(evidenceJson));
    if (rebind.request) envelope.requestSha256 = digest(planJson);
    if (rebind.route) {
      assert(Array.isArray(envelope.proofs));
      for (const item of envelope.proofs) {
        const reference = object(item);
        if (reference.kind === 'generation-route') reference.sha256 = digest(proofJson);
      }
    }
    evidenceJson = JSON.stringify(envelope);
  }
  return { ...input, planJson, proofJson, evidenceJson,
    planSha256: digest(planJson), evidenceSha256: digest(evidenceJson) };
}
function proofChange(input: Input, path: string, value: unknown, remove = false): Input {
  return wire(input, { proofJson: change(input.proofJson, path, value, remove) }, { route: true });
}
function refused(input: Input, label: string): void {
  assert.throws(() => validateTier1OwnerProof03(input), (error: unknown) => {
    assert(error instanceof Tier1Proof03Error, label);
    assert(fixedCodes.has(error.code), label);
    assert.equal(error.message, error.code, label + ': no raw value in errors');
    return true;
  }, label);
}
function declarationOnly(input: Input) {
  const result = validateTier1OwnerProof03(input);
  assert.equal(result.status, 'DECLARATION_COMPATIBLE');
  assert.equal(result.deviceIdentity, 'NOT_VERIFIED');
  assert.equal(result.serverExecution, 'UNKNOWN');
  assert.equal(result.runtimeAdmission, 'NOT_EVALUATED');
  assert.equal(result.requestSha256, digest(input.planJson));
  assert.equal(result.proofSha256, digest(input.proofJson));
  assert(Object.isFrozen(result));
  return result;
}

test('independent: compatible synthetic declarations do not establish native admission or execution', () => {
  let input = ownerProofFixture().input();
  const marker = 'SYNTHETIC_UNVERIFIED_OBSERVATION_DO_NOT_EXPORT';
  input = proofChange(input, 'device.hostname', marker);
  input = proofChange(input, 'resources.mem_available_gib', 0);
  input = proofChange(input, 'weights', { effective_dtype: 'UNKNOWN', unverified: marker });
  input = proofChange(input, 'metrics_before', { 'vllm:generation_tokens_total': 'UNKNOWN' });
  const result = declarationOnly(input);
  assert.equal(result.collectedAtMs, Date.parse('2026-11-04T11:59:59Z'));
  assert(result.expiresAtMs <= Date.parse('2026-11-04T12:10:00Z'));
  const envelopeExpiry = object(JSON.parse(input.evidenceJson)).expiresAtMs;
  assert(typeof envelopeExpiry === 'number');
  assert(result.expiresAtMs <= envelopeExpiry);
  assert(!JSON.stringify(result).includes(marker));
  // This deliberately lacks native runtime configuration/material and references
  // nonexistent proof paths. Compatibility must never be reported as admission.
  assert.deepEqual(object(JSON.parse(input.planJson)).runtime, { syntheticOnly: true });
});

test('independent: each of the four full-container-ID bindings rejects a different valid generation', () => {
  const input = ownerProofFixture().input(), other = 'd'.repeat(64);
  for (const path of ['service.container', 'service.container_id', 'generation_fence.serviceGeneration'])
    refused(proofChange(input, path, other), path);
  refused(wire(input, { planJson: change(input.planJson, 'model.serviceGeneration', other) }, { request: true }), 'plan generation');
  for (const invalid of ['tier1-fixed-container', 'c'.repeat(12), 'C'.repeat(64), 'g'.repeat(64), null])
    refused(proofChange(input, 'service.container', invalid), 'not a full lowercase CID');
  let rebound = input;
  for (const path of ['service.container', 'service.container_id', 'generation_fence.serviceGeneration'])
    rebound = proofChange(rebound, path, other);
  rebound = wire(rebound, { planJson: change(rebound.planJson, 'model.serviceGeneration', other) }, { request: true });
  assert.equal(declarationOnly(rebound).serviceGeneration, other);
});

test('independent: true pass flags cannot hide a false or string-valued custody/check observation', () => {
  const input = ownerProofFixture().input();
  const mustBeTrue = ['service.inspect_ok', 'service.running', 'generation_fence.pass',
    'generation_fence.custody.pass', 'generation_fence.custody.generation_name_in_container_env',
    'generation_fence.custody.generation_label_on_container', 'generation_fence.custody.inspected_by_full_id',
    'generation_fence.custody.key_tmpfs_mounted', 'generation_fence.custody.entrypoint_is_fence_entry',
    'generation_fence.checks.name_format', 'generation_fence.checks.pinned_handshake.peer_matches',
    'resources.mem_watchdog_running'];
  const mustBeFalse = ['generation_fence.custody.token_in_container_config', 'generation_fence.custody.api_key_in_container_args',
    'generation_fence.custody.runtime_lora_updating_env', 'generation_fence.custody.dev_mode_env',
    'generation_fence.checks.plaintext.http_response'];
  for (const path of mustBeTrue) for (const value of [false, 'true']) refused(proofChange(input, path, value), path);
  for (const path of mustBeFalse) for (const value of [true, 'false']) refused(proofChange(input, path, value), path);
  for (const path of ['service.running', 'generation_fence.custody.inspected_by_full_id', 'resources.mem_watchdog_running']) {
    for (const value of [null, 'UNKNOWN', 0, 1]) refused(proofChange(input, path, value), path);
    refused(proofChange(input, path, undefined, true), path + ' missing');
  }
});

test('independent: generation DNS, TLS tuple, alias and literal endpoint remain bound to the plan', () => {
  const input = ownerProofFixture().input();
  for (const [path, value] of [
    ['service.generation_label', 'synthetic-other.invalid'],
    ['generation_fence.generationTls.serverName', 'synthetic-other.invalid'],
    ['generation_fence.generationTls.certificatePath', '/synthetic/not-read/other.pem'],
    ['generation_fence.generationTls.certificateSha256', '0'.repeat(64)],
    ['generation_fence.generationTls.tokenSha256', '0'.repeat(64)],
    ['generation_fence.endpoint', 'https://127.0.0.1:18444/v1/chat/completions'],
    ['service.configured.served_model_name', 'other-synthetic-model'],
    ['generation_fence.checks.model_ids', ['other-synthetic-model']],
    ['endpoint.models', [{ id: 'other-synthetic-model', root: 'synthetic', parent: null, max_model_len: 1024 }]],
    ['generation_fence.cert_pem', TLS_B.certificate],
  ] as const) refused(proofChange(input, path, value), path);
  declarationOnly(proofChange(input, 'endpoint.base', 'Human readable text; this is deliberately not the URL'));
  refused(proofChange(input, 'service.restart_count', 1), 'restarted container');
});

test('independent: custody directory and entry digest require exact observations, not pass=true', () => {
  const input = ownerProofFixture().input();
  for (const files of [['cert.pem', 'name'], ['cert.pem', 'name', 'token', 'key.pem'], ['cert.pem', 'name', 'token', 'token']])
    refused(proofChange(input, 'generation_fence.custody.host_generation_dir_files', files), 'directory set');
  refused(proofChange(input, 'generation_fence.custody.entry_sha256', '0'.repeat(64)), 'unbound entry');
  refused({ ...input, entrySha256: '0'.repeat(64) }, 'different trusted entry');
  for (const [path, value] of [
    ['generation_fence.checks.models_without_token', 200], ['generation_fence.checks.models_wrong_token', 200],
    ['generation_fence.checks.models_with_token', 401], ['generation_fence.checks.pinned_handshake.status', '200'],
    ['generation_fence.checks.wrong_pin', 'accepted'], ['generation_fence.checks.wrong_name', 'accepted'],
  ] as const) refused(proofChange(input, path, value), path);
});

test('independent: rehashing outer JSON does not repair missing or cross-request bindings', () => {
  const input = ownerProofFixture().input();
  for (const path of ['ownerRequestId', 'requestSha256']) {
    refused(wire(input, { evidenceJson: change(input.evidenceJson, path, undefined, true) }), path + ' absent');
    refused(wire(input, { evidenceJson: change(input.evidenceJson, path,
      path === 'ownerRequestId' ? 'different-owner-request' : '0'.repeat(64)) }), path + ' mismatched');
  }
  refused(wire(input, { planJson: change(input.planJson, 'requestId', 'different-request') }), 'new plan without rebinding envelope');
  refused(wire(input, { proofJson: input.proofJson + '\n' }), 'same parsed proof, different original bytes');
  refused({ ...input, planSha256: '0'.repeat(64) }, 'wrong plan bytes hash');
  refused({ ...input, evidenceSha256: '0'.repeat(64) }, 'wrong envelope bytes hash');
});

test('independent: all six references remain mandatory while generationFence remains independent', () => {
  const input = ownerProofFixture().input(), envelope = object(JSON.parse(input.evidenceJson));
  assert(Array.isArray(envelope.proofs));
  const references = envelope.proofs.map(object);
  for (const kind of ['identity', 'loaded-model', 'resources', 'recipe', 'generation-route', 'isolation']) {
    const evidenceJson = JSON.stringify({ ...envelope, proofs: references.filter(item => item.kind !== kind) });
    refused(wire(input, { evidenceJson }), 'missing ' + kind);
  }
  refused(wire(input, { evidenceJson: JSON.stringify({ ...envelope, proofs: [...references.slice(0, -1), references[0]] }) }), 'duplicate reference kind');
  const distinct = wire(input, { evidenceJson: change(input.evidenceJson, 'generationFence',
    { path: '/synthetic/not-read/independent-live-fence', sha256: '0'.repeat(64) }) });
  declarationOnly(distinct);
});

test('independent: a new envelope cannot renew an expired or 300-second-old original proof', () => {
  const input = ownerProofFixture().input();
  const refreshed = wire(input, { evidenceJson: JSON.stringify({ ...object(JSON.parse(input.evidenceJson)),
    observedAtMs: atMs, notBeforeMs: atMs, expiresAtMs: atMs + 180_000 }) });
  refused(proofChange(refreshed, 'collected_at', '2026-11-04T11:55:00Z'), 'raw age equals limit');
  refused(proofChange(refreshed, 'valid_until', '2026-11-04T12:00:00Z'), 'raw expiry equals now');
  refused(proofChange(refreshed, 'collected_at', '2026-11-04T12:00:01Z'), 'future raw');
  // A second-granularity raw timestamp need not equal the millisecond envelope.
  declarationOnly({ ...refreshed, atMs: atMs + 123 });
  declarationOnly(proofChange(refreshed, 'collected_at', '2026-11-04T11:55:01Z'));
  const overlongEnvelope = proofChange(refreshed, 'valid_until', '2026-11-04T12:00:01Z');
  assert.throws(() => validateTier1OwnerProof03(overlongEnvelope), (error: unknown) => {
    assert(error instanceof Tier1Proof03Error);
    assert.equal(error.code, 'TIER1_PROOF03_TIME');
    assert.equal(error.message, error.code);
    return true;
  }, 'envelope must not extend raw expiry');
  const shorter = wire(overlongEnvelope, {
    evidenceJson: change(overlongEnvelope.evidenceJson, 'expiresAtMs', atMs + 1000),
  });
  // Current declaration compatibility does not provide a driver admission window.
  assert.equal(declarationOnly(shorter).expiresAtMs, atMs + 1000);
  refused({ ...shorter, atMs: atMs + 1000 }, 'aligned windows expire at their boundary');
});

test('independent: fresh raw cannot repair expired, stale or future envelope declarations', () => {
  const input = ownerProofFixture().input();
  for (const [field, value] of [['expiresAtMs', atMs], ['notBeforeMs', atMs + 1],
    ['observedAtMs', atMs + 1], ['observedAtMs', atMs - 300_001]] as const)
    refused(wire(input, { evidenceJson: change(input.evidenceJson, field, value) }), field);
  for (const invalid of [NaN, Infinity, -1, atMs + 0.5]) refused({ ...input, atMs: invalid }, 'invalid trusted clock');
  for (const timestamp of ['2026-11-04T11:59:59.000Z', '2026-11-04T11:59:59+00:00', '2026-02-30T11:59:59Z'])
    refused(proofChange(input, 'collected_at', timestamp), 'not strict UTC-second date');
});

test('independent: byte-bound JSON rejects escaped duplicate keys and unsupported versions', () => {
  const input = ownerProofFixture().input();
  const duplicateProof = input.proofJson.slice(0, -1) + ',"ki\\u006ed":"galatea-tier1-owner-attestation/0.3"}';
  refused(wire(input, { proofJson: duplicateProof }, { route: true }), 'escaped duplicate proof kind');
  const plan = object(JSON.parse(input.planJson));
  const duplicatePlan = input.planJson.slice(0, -1) + ',"ownerRequestId":' + JSON.stringify(plan.ownerRequestId) + '}';
  refused(wire(input, { planJson: duplicatePlan }, { request: true }), 'duplicate plan binding');
  const duplicateEnvelope = input.evidenceJson.slice(0, -1) + ',"ownerRequestId":' + JSON.stringify(plan.ownerRequestId) + '}';
  refused(wire(input, { evidenceJson: duplicateEnvelope }), 'duplicate envelope binding');
  refused(proofChange(input, 'kind', 'galatea-tier1-owner-attestation/0.2'), 'old schema');
  refused(proofChange(input, 'admitted', true), 'extra authority claim');
  refused(proofChange(input, 'service.container', 'SYNTHETIC_RAW_VALUE_MUST_NOT_APPEAR_IN_ERROR'), 'bounded error');
});

test('independent: a sanitized publication summary cannot replace a full original declaration', () => {
  let input = ownerProofFixture().input();
  for (const path of ['device.hostname', 'device.boot_id', 'resources.gpu_compute_apps'])
    input = proofChange(input, path, undefined, true);
  refused(input, 'publication summary omits original fields');
});
