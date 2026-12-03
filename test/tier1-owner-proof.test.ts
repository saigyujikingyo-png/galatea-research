import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateTier1OwnerProof03, Tier1Proof03Error } from '../src/tier1-owner-proof.ts';
import type { Tier1Proof03Input } from '../src/tier1-owner-proof.ts';
import { ownerProofFixture, proofHash, proofTime } from './fixtures/tier1-owner-proof-fixture.ts';
import { TLS_A, TLS_B } from './fixtures/tier1-generation-tls-material.ts';

function rejects(input:Tier1Proof03Input, code:string):void {
  assert.throws(() => validateTier1OwnerProof03(input),error => error instanceof Tier1Proof03Error
    && error.code === 'TIER1_PROOF03_' + code && error.message === error.code);
}
function change(target:object, path:string, value:unknown):void {
  const keys = path.split('.'); let current = target as Record<string,unknown>;
  for (const key of keys.slice(0,-1)) current = current[key] as Record<string,unknown>;
  current[keys.at(-1)!] = value;
}
function bindRawProof(input:Tier1Proof03Input, proofJson:string):Tier1Proof03Input {
  const evidence = JSON.parse(input.evidenceJson) as { proofs:Array<{ kind:string; sha256:string }> };
  evidence.proofs.find(proof => proof.kind === 'generation-route')!.sha256 = proofHash(proofJson);
  const evidenceJson = JSON.stringify(evidence);
  return { ...input,proofJson,evidenceJson,evidenceSha256:proofHash(evidenceJson) };
}
function changeEvidence(input:Tier1Proof03Input, path:string, value:unknown):Tier1Proof03Input {
  const evidence = JSON.parse(input.evidenceJson) as Record<string,unknown>; change(evidence,path,value);
  const evidenceJson = JSON.stringify(evidence);
  return { ...input,evidenceJson,evidenceSha256:proofHash(evidenceJson) };
}

test('proof03 binds exact request and generation declarations without upgrading unknown evidence', () => {
  const fixture = ownerProofFixture(), input = fixture.input(), result = validateTier1OwnerProof03(input);
  assert.equal(result.status,'DECLARATION_COMPATIBLE');
  assert.equal(result.requestId,fixture.plan.requestId); assert.equal(result.ownerRequestId,fixture.plan.ownerRequestId);
  assert.equal(result.requestSha256,input.planSha256); assert.equal(result.proofSha256,proofHash(input.proofJson));
  assert.equal(result.serviceGeneration,fixture.plan.model.serviceGeneration);
  assert.equal(result.serverName,fixture.plan.model.generationTls.serverName);
  assert.equal(result.deviceIdentity,'NOT_VERIFIED'); assert.equal(result.serverExecution,'UNKNOWN');
  assert.equal(result.runtimeAdmission,'NOT_EVALUATED'); assert.ok(Object.isFrozen(result));
  const serialized = JSON.stringify(result);
  for (const excluded of ['cert_pem','synthetic/not-read','host_generation','metrics','private','tokenSha256'])
    assert.equal(serialized.includes(excluded),false);
});

test('proof03 keeps distinct current fence and opaque certificate paths without file or network access', () => {
  const fixture = ownerProofFixture();
  fixture.plan.model.generationTls.certificatePath = '/nonexistent/never-authorized/leaf.pem';
  fixture.proof.generation_fence.generationTls.certificatePath = fixture.plan.model.generationTls.certificatePath;
  fixture.evidence.generationFence.path = '/also-not-read/current';
  assert.equal(validateTier1OwnerProof03(fixture.input()).status,'DECLARATION_COMPATIBLE');
});

test('proof03 hashes original bytes rather than reserializing JSON', () => {
  const input = ownerProofFixture().input();
  rejects({ ...input,proofJson:input.proofJson + '\n' },'HASH');
  rejects({ ...input,planJson:input.planJson + '\n' },'HASH');
  rejects({ ...input,evidenceJson:input.evidenceJson + '\n' },'HASH');
  rejects({ ...input,evidenceSha256:undefined as never },'DIGEST');
  assert.equal(validateTier1OwnerProof03(bindRawProof(input,input.proofJson + '\n')).status,'DECLARATION_COMPATIBLE');
});

test('proof03 cannot acquire request binding by adding request IDs to the owner proof', () => {
  const fixture = ownerProofFixture(); change(fixture.proof,'ownerRequestId',fixture.plan.ownerRequestId);
  rejects(fixture.input(),'SHAPE');
  const input = ownerProofFixture().input();
  rejects(changeEvidence(input,'ownerRequestId','different-owner'),'BINDING');
  rejects(changeEvidence(input,'requestSha256','a'.repeat(64)),'BINDING');
  const plan = JSON.parse(input.planJson) as Record<string,unknown>; plan.requestId = 'different-request';
  const planJson = JSON.stringify(plan);
  rejects({ ...input,planJson,planSha256:proofHash(planJson) },'BINDING');
});

test('proof03 strict JSON refuses duplicate decoded keys, invalid Unicode, numbers and resource overflow', () => {
  const input = ownerProofFixture().input();
  const cases = [input.proofJson.replace('"kind":','"kind":"ignored","\\u006bind":'),
    input.proofJson.replace('"pass":true','"pass":false,"pass":true'),
    input.proofJson.replace('"UNKNOWN"','"\\ud800"'),input.proofJson.replace('"restart_count":0','"restart_count":-0'),
    input.proofJson.replace('"restart_count":0','"restart_count":9007199254740993'),
    input.proofJson + ' '.repeat(65_537),input.proofJson.replace('"metrics_before":{}','"metrics_before":' + '['.repeat(20) + '0' + ']'.repeat(20)),
    input.proofJson.replace('"metrics_before":{}','"metrics_before":{"text":"' + 'x'.repeat(2049) + '"}')];
  for (const raw of cases) rejects(bindRawProof(input,raw),'JSON');
  rejects(bindRawProof(input,input.proofJson + ' false'),'JSON');
});

test('proof03 rejects old or extended schema and redacted summaries', () => {
  for (const value of ['galatea-tier1-owner-attestation/0.2','galatea-tier1-owner-attestation/0.4']) {
    const fixture = ownerProofFixture(); fixture.proof.kind = value; rejects(fixture.input(),'VERSION');
  }
  const extended = ownerProofFixture(); change(extended.proof,'approved',true); rejects(extended.input(),'SHAPE');
  const redacted = ownerProofFixture(); delete (redacted.proof.device as Partial<typeof redacted.proof.device>).hostname;
  rejects(redacted.input(),'SHAPE');
});

test('proof03 requires all four full container IDs rather than an alias or prefix', () => {
  for (const value of ['container-name','c'.repeat(12),'C'.repeat(64),'','UNKNOWN']) {
    const fixture = ownerProofFixture(); fixture.plan.model.serviceGeneration = value; rejects(fixture.input(),'DIGEST');
  }
  for (const path of ['service.container','service.container_id','generation_fence.serviceGeneration']) {
    const fixture = ownerProofFixture(); change(fixture.proof,path,'d'.repeat(64)); rejects(fixture.input(),'GENERATION');
  }
  for (const [path,value] of [['service.inspect_ok',false],['service.running','UNKNOWN'],['service.restart_count',1],
    ['service.generation_label',TLS_B.serverName]] as const) {
    const fixture = ownerProofFixture(); change(fixture.proof,path,value); rejects(fixture.input(),'GENERATION');
  }
});

test('proof03 binds TLS tuple, endpoint and model alias to the exact request', () => {
  for (const [path,value] of [['generation_fence.generationTls.serverName',TLS_B.serverName],
    ['generation_fence.generationTls.certificateSha256','a'.repeat(64)],['generation_fence.generationTls.tokenSha256','b'.repeat(64)],
    ['generation_fence.generationTls.certificatePath','/different/leaf.pem'],
    ['generation_fence.endpoint','https://127.0.0.1:18444/v1/chat/completions'],
    ['service.configured.served_model_name','other-model'],['generation_fence.checks.model_ids',['other-model']],
    ['endpoint.models.0.id','other-model']] as const) {
    const fixture = ownerProofFixture(); change(fixture.proof,path,value); rejects(fixture.input(),'BINDING');
  }
  const fixture = ownerProofFixture(); fixture.plan.model.endpoint = 'https://user:secret@127.0.0.1:18443/v1/chat/completions';
  rejects(fixture.input(),'BINDING');
});

test('proof03 refuses malformed generation names and digest normalization', () => {
  for (const value of ['g-' + 'a'.repeat(64) + '.tier1.invalid',TLS_A.serverName.toUpperCase(),'*.tier1.invalid']) {
    const fixture = ownerProofFixture(); change(fixture.plan,'model.generationTls.serverName',value); rejects(fixture.input(),'GENERATION');
  }
  for (const value of ['E'.repeat(64),'e'.repeat(64) + '\n','sha256:' + 'e'.repeat(64)]) {
    const fixture = ownerProofFixture(); fixture.plan.model.generationTls.tokenSha256 = value; rejects(fixture.input(),'DIGEST');
  }
});

test('proof03 refuses each missing custody fact even when both pass flags remain true', () => {
  for (const key of ['generation_name_in_container_env','generation_label_on_container','inspected_by_full_id',
    'key_tmpfs_mounted','entrypoint_is_fence_entry','pass']) {
    for (const value of [false,'UNKNOWN',1]) {
      const fixture = ownerProofFixture(); change(fixture.proof,'generation_fence.custody.' + key,value);
      rejects(fixture.input(),'CUSTODY');
    }
  }
  for (const key of ['token_in_container_config','api_key_in_container_args','runtime_lora_updating_env','dev_mode_env']) {
    const fixture = ownerProofFixture(); change(fixture.proof,'generation_fence.custody.' + key,true); rejects(fixture.input(),'CUSTODY');
  }
  for (const [path,value] of [['generation_fence.custody.entry_sha256','f'.repeat(64)],
    ['generation_fence.custody.host_generation_dir_files',['name','cert.pem','token']],
    ['generation_fence.custody.host_generation_dir_files',['cert.pem','key.pem','name','token']],
    ['service.entrypoint','/different/entry.sh']] as const) {
    const fixture = ownerProofFixture(); change(fixture.proof,path,value); rejects(fixture.input(),'CUSTODY');
  }
});

test('proof03 recomputes declared fence check conjunction instead of trusting pass', () => {
  for (const [path,value] of [['name_format',false],['san',[['DNS',TLS_A.serverName],['DNS','extra.invalid']]],
    ['pinned_handshake.stage','transport'],['pinned_handshake.status','200'],['pinned_handshake.peer_matches',false],
    ['models_without_token',200],['models_wrong_token',200],['models_with_token',401],
    ['wrong_pin',200],['wrong_name','UNKNOWN'],['plaintext.http_response',true]] as const) {
    const fixture = ownerProofFixture(); change(fixture.proof,'generation_fence.checks.' + path,value); rejects(fixture.input(),'CHECKS');
  }
  const fixture = ownerProofFixture(); fixture.proof.generation_fence.pass = false; rejects(fixture.input(),'CHECKS');
});

test('proof03 requires the extra watchdog observation outside fence.pass', () => {
  for (const value of [false,'UNKNOWN',1,null]) {
    const fixture = ownerProofFixture(); change(fixture.proof,'resources.mem_watchdog_running',value);
    assert.equal(fixture.proof.generation_fence.pass,true); rejects(fixture.input(),'WATCHDOG');
  }
});

test('proof03 checks the actual public certificate bytes and its validity without opening a socket', () => {
  for (const value of [TLS_B.certificate,'not a certificate',ownerProofFixture().proof.generation_fence.cert_pem.repeat(2)]) {
    const fixture = ownerProofFixture(); change(fixture.proof,'generation_fence.cert_pem',value); rejects(fixture.input(),'CERTIFICATE');
  }
});

test('proof03 enforces proof age and validity independently of a freshly reissued envelope', () => {
  for (const [path,value] of [['collected_at','2026-11-04T12:00:01Z'],['valid_until','2026-11-04T12:00:00Z'],
    ['collected_at','2026-11-04T11:55:00Z'],['collected_at','2026-02-30T11:59:59Z'],
    ['collected_at','2026-11-04T11:59:59.000Z'],['collected_at','2026-11-04T11:59:59+00:00']] as const) {
    const fixture = ownerProofFixture(); change(fixture.proof,path,value); rejects(fixture.input(),'TIME');
  }
  const input = ownerProofFixture().input();
  for (const [path,value] of [['observedAtMs',proofTime+1],['observedAtMs',proofTime-2000],['notBeforeMs',proofTime+1],
    ['notBeforeMs',proofTime-2000],['expiresAtMs',proofTime],['expiresAtMs',proofTime+600_001],['observedAtMs','UNKNOWN']] as const)
    rejects(changeEvidence(input,path,value),'TIME');
  rejects({ ...input,atMs:Number.NaN },'TIME');
});

test('proof03 requires exactly six named proof bindings and rejects unauthorized extra fields', () => {
  const input = ownerProofFixture().input(), evidence = JSON.parse(input.evidenceJson) as { proofs:Array<Record<string,unknown>> };
  rejects(changeEvidence(input,'proofs',evidence.proofs.slice(1)),'BINDING');
  rejects(changeEvidence(input,'proofs',[...evidence.proofs.slice(0,5),evidence.proofs[0]]),'BINDING');
  rejects(changeEvidence(input,'proofs',evidence.proofs.map((proof,index) => index === 4 ? { ...proof,kind:'unrecognized' } : proof)),'BINDING');
  rejects(changeEvidence(input,'proofs',evidence.proofs.map((proof,index) => index === 4 ? { ...proof,approved:true } : proof)),'SHAPE');
  const fixture = ownerProofFixture(); change(fixture.proof,'generation_fence.generationTls.apiKey','not-material');
  rejects(fixture.input(),'SHAPE');
});
