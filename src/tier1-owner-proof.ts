import { createHash, X509Certificate } from 'node:crypto';
import { parseSceneJson } from './scene-json.ts';

export const TIER1_PROOF03 = Object.freeze({
  kind:'galatea-tier1-owner-attestation/0.3', maxBytes:65_536, maxAgeMs:300_000,
  ownerCommit:'1bd156b33db081d757fd81b5bc32a5100a41b409',
});
export type Tier1Proof03Input = Readonly<{
  proofJson:string; planJson:string; planSha256:string; evidenceJson:string; evidenceSha256:string;
  entrySha256:string; atMs:number;
}>;
export type Tier1Proof03Result = Readonly<{
  status:'DECLARATION_COMPATIBLE'; ownerProofKind:typeof TIER1_PROOF03.kind;
  requestId:string; ownerRequestId:string; requestSha256:string; proofSha256:string;
  serviceGeneration:string; serverName:string; collectedAtMs:number; expiresAtMs:number;
  deviceIdentity:'NOT_VERIFIED'; serverExecution:'UNKNOWN'; runtimeAdmission:'NOT_EVALUATED';
}>;
export class Tier1Proof03Error extends Error {
  readonly code:string;
  constructor(code:string) { super(code); this.name = 'Tier1Proof03Error'; this.code = code; }
}
type JsonRecord = Record<string,unknown>;
const hash = (value:string|Uint8Array):string => createHash('sha256').update(value).digest('hex');
const proofKinds = ['identity','loaded-model','resources','recipe','generation-route','isolation'] as const;
function refuse(code:string):never { throw new Tier1Proof03Error('TIER1_PROOF03_' + code); }
function object(value:unknown, keys?:readonly string[], optional:readonly string[] = []):JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) refuse('SHAPE');
  const result = value as JsonRecord;
  if (keys && (keys.some(key => !Object.hasOwn(result,key))
    || Object.keys(result).some(key => !keys.includes(key) && !optional.includes(key)))) refuse('SHAPE');
  return result;
}
function text(value:unknown, maximum = 2048):string {
  if (typeof value !== 'string' || value.length === 0 || Buffer.byteLength(value) > maximum
    || /[\u0000-\u001f\u007f]/u.test(value)) refuse('VALUE');
  return value;
}
function digest(value:unknown):string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/u.test(value)) refuse('DIGEST');
  return value;
}
function integer(value:unknown):number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) refuse('TIME');
  return value;
}
function parse(raw:string, expected:string):JsonRecord {
  if (typeof raw !== 'string' || Buffer.byteLength(raw) > TIER1_PROOF03.maxBytes) refuse('JSON');
  if (hash(raw) !== digest(expected)) refuse('HASH');
  try { return object(parseSceneJson(raw)); } catch { return refuse('JSON'); }
}
function timestamp(value:unknown):number {
  if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/u.test(value)) refuse('TIME');
  const result = Date.parse(value);
  if (!Number.isSafeInteger(result) || result < 0
    || new Date(result).toISOString().replace('.000Z','Z') !== value) refuse('TIME');
  return result;
}
function equal(actual:unknown, expected:unknown, code:string):void {
  if (actual !== expected) refuse(code);
}
function strings(value:unknown, expected:readonly string[], code:string):void {
  if (!Array.isArray(value) || value.length !== expected.length
    || value.some((item,index) => item !== expected[index])) refuse(code);
}
function tls(value:unknown):JsonRecord {
  const result = object(value,['serverName','certificatePath','certificateSha256','tokenSha256']);
  if (!/^g-[a-f0-9]{32}\.[a-f0-9]{32}\.tier1\.invalid$/u.test(text(result.serverName))) refuse('GENERATION');
  text(result.certificatePath); digest(result.certificateSha256); digest(result.tokenSha256);
  return result;
}
function certificate(pem:unknown, binding:JsonRecord, atMs:number):void {
  try {
    if (typeof pem !== 'string' || !/^\s*-----BEGIN CERTIFICATE-----[A-Za-z0-9+/=\r\n]+-----END CERTIFICATE-----\s*$/u.test(pem)) refuse('CERTIFICATE');
    const leaf = new X509Certificate(pem);
    if (hash(leaf.raw) !== binding.certificateSha256 || leaf.subjectAltName !== 'DNS:' + binding.serverName
      || leaf.checkHost(binding.serverName as string,{ subject:'never',wildcards:false }) !== binding.serverName
      || leaf.publicKey.asymmetricKeyType !== 'ec' || leaf.publicKey.asymmetricKeyDetails?.namedCurve !== 'prime256v1'
      || !leaf.verify(leaf.publicKey) || !Number.isFinite(leaf.validFromDate.getTime())
      || !Number.isFinite(leaf.validToDate.getTime()) || atMs < leaf.validFromDate.getTime()
      || atMs >= leaf.validToDate.getTime()) refuse('CERTIFICATE');
  } catch { refuse('CERTIFICATE'); }
}

export function validateTier1OwnerProof03(input:Tier1Proof03Input):Tier1Proof03Result {
  const atMs = integer(input.atMs), entrySha256 = digest(input.entrySha256);
  const decodedPlan = parse(input.planJson,input.planSha256);
  const plan = object(decodedPlan,['version','requestId','ownerRequestId','source','model','runtime',
    ...(decodedPlan.version === 2 ? ['ownerProof'] : [])]);
  if (plan.version !== 1 && plan.version !== 2) refuse('VERSION');
  if (plan.version === 2) {
    const profile = object(plan.ownerProof,['kind','entrySha256']);
    equal(profile.kind,TIER1_PROOF03.kind,'VERSION');
    equal(digest(profile.entrySha256),entrySha256,'BINDING');
  }
  const requestId = text(plan.requestId,64), ownerRequestId = text(plan.ownerRequestId,64);
  if (![requestId,ownerRequestId].every(value => /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$/u.test(value))) refuse('BINDING');
  const model = object(plan.model,['repository','revision','weightManifestSha256','tokenizerRevision','tokenizerSha256',
    'templateRevision','templateSha256','adapter','storage','compute','kvCache','ssmCache','backendVersion','imageDigest',
    'deviceId','serviceGeneration','endpoint','alias','generationTls']);
  const serviceGeneration = digest(model.serviceGeneration), binding = tls(model.generationTls);
  const alias = text(model.alias,128), endpoint = text(model.endpoint);
  try {
    const parsed = new URL(endpoint);
    if (parsed.href !== endpoint || parsed.protocol !== 'https:' || parsed.hostname !== '127.0.0.1'
      || parsed.username || parsed.password || parsed.search || parsed.hash
      || parsed.pathname !== '/v1/chat/completions') refuse('BINDING');
  } catch { refuse('BINDING'); }
  const evidence = object(parse(input.evidenceJson,input.evidenceSha256),['version','ownerRequestId','requestSha256',
    'observedAtMs','notBeforeMs','expiresAtMs','generationFence','proofs']);
  equal(evidence.version,1,'VERSION'); equal(evidence.ownerRequestId,ownerRequestId,'BINDING');
  equal(evidence.requestSha256,input.planSha256,'BINDING');
  const observedAtMs = integer(evidence.observedAtMs), notBeforeMs = integer(evidence.notBeforeMs);
  const expiresAtMs = integer(evidence.expiresAtMs);
  const generationFence = object(evidence.generationFence,['path','sha256']);
  text(generationFence.path); digest(generationFence.sha256);
  if (!Array.isArray(evidence.proofs) || evidence.proofs.length !== proofKinds.length) refuse('BINDING');
  const kinds = new Set<string>(); let routeSha256:string | undefined;
  for (const item of evidence.proofs) {
    const proof = object(item,['kind','path','sha256']), kind = text(proof.kind), sha256 = digest(proof.sha256);
    text(proof.path);
    if (!proofKinds.includes(kind as typeof proofKinds[number]) || kinds.has(kind)) refuse('BINDING');
    kinds.add(kind); if (kind === 'generation-route') routeSha256 = sha256;
  }
  if (routeSha256 === undefined) refuse('BINDING');
  const proof = object(parse(input.proofJson,routeSha256),['kind','plan','collected_at','valid_until',
    'generations_sent_by_attestation','metrics_before','device','service','startup_log_lines','endpoint',
    'generation_fence','weights','template','template_probe','resources','limits','metrics_after',
    'zero_generations_since_start','unknown']);
  equal(proof.kind,TIER1_PROOF03.kind,'VERSION');
  equal(proof.plan,'docs/review/TEXT-INSTANCE-MODEL-VALIDATION-PLAN.md','VERSION');
  const collectedAtMs = timestamp(proof.collected_at), validUntilMs = timestamp(proof.valid_until);
  if (collectedAtMs > atMs || collectedAtMs >= validUntilMs || atMs >= validUntilMs
    || atMs - collectedAtMs >= TIER1_PROOF03.maxAgeMs || observedAtMs < collectedAtMs || observedAtMs > atMs
    || notBeforeMs < collectedAtMs || notBeforeMs > atMs || expiresAtMs <= atMs
    || expiresAtMs > validUntilMs || observedAtMs >= expiresAtMs) refuse('TIME');
  object(proof.device,['hostname','boot_id','kernel','arch','os','gpu','cuda']);
  const service = object(proof.service,['container','inspect_ok','container_id','created','started_at','running',
    'restart_count','image_id','image_ref','repo_digests','entrypoint','args','env_vllm','network_mode','oom_score_adj',
    'generation_label','mounts','tmpfs','configured']);
  equal(service.inspect_ok,true,'GENERATION'); equal(service.running,true,'GENERATION');
  equal(service.restart_count,0,'GENERATION');
  for (const key of ['container','container_id']) equal(service[key],serviceGeneration,'GENERATION');
  equal(service.generation_label,binding.serverName,'GENERATION');
  equal(service.entrypoint,'/tier1/entry.sh','CUSTODY');
  equal(object(service.configured).served_model_name,alias,'BINDING');
  const endpointProof = object(proof.endpoint,['base','health_status','version_status','version','models_status','models','listeners','ownership_note']);
  equal(endpointProof.models_status,200,'BINDING');
  if (!Array.isArray(endpointProof.models) || endpointProof.models.length !== 1) refuse('BINDING');
  equal(object(endpointProof.models[0],['id','root','parent','max_model_len']).id,alias,'BINDING');
  const fence = object(proof.generation_fence,['generationTls','endpoint','cert_pem','checks','pass','serviceGeneration','custody','note']);
  equal(fence.serviceGeneration,serviceGeneration,'GENERATION'); equal(fence.endpoint,endpoint,'BINDING');
  const proofTls = tls(fence.generationTls);
  for (const key of Object.keys(binding)) equal(proofTls[key],binding[key],'BINDING');
  certificate(fence.cert_pem,binding,atMs);
  const custody = object(fence.custody,['generation_name_in_container_env','generation_label_on_container','inspected_by_full_id',
    'token_in_container_config','api_key_in_container_args','key_tmpfs_mounted','host_generation_dir_files',
    'entrypoint_is_fence_entry','entry_sha256','runtime_lora_updating_env','dev_mode_env','pass']);
  for (const key of ['generation_name_in_container_env','generation_label_on_container','inspected_by_full_id',
    'key_tmpfs_mounted','entrypoint_is_fence_entry','pass']) equal(custody[key],true,'CUSTODY');
  for (const key of ['token_in_container_config','api_key_in_container_args','runtime_lora_updating_env','dev_mode_env'])
    equal(custody[key],false,'CUSTODY');
  strings(custody.host_generation_dir_files,['cert.pem','name','token'],'CUSTODY');
  equal(custody.entry_sha256,entrySha256,'CUSTODY');
  const checks = object(fence.checks,['name_format','san','pinned_handshake','models_without_token','models_wrong_token',
    'models_with_token','model_ids','wrong_pin','wrong_name','plaintext']);
  equal(checks.name_format,true,'CHECKS');
  if (!Array.isArray(checks.san) || checks.san.length !== 1) refuse('CHECKS');
  strings(checks.san[0],['DNS',binding.serverName as string],'CHECKS');
  const handshake = object(checks.pinned_handshake,['stage','status','peer_matches']);
  equal(handshake.stage,'http','CHECKS'); equal(handshake.status,200,'CHECKS'); equal(handshake.peer_matches,true,'CHECKS');
  equal(checks.models_without_token,401,'CHECKS'); equal(checks.models_wrong_token,401,'CHECKS');
  equal(checks.models_with_token,200,'CHECKS'); strings(checks.model_ids,[alias],'BINDING');
  equal(checks.wrong_pin,'SSLCertVerificationError','CHECKS'); equal(checks.wrong_name,'SSLCertVerificationError','CHECKS');
  const plaintext = object(checks.plaintext,['http_response'],['detail','first_bytes']);
  equal(plaintext.http_response,false,'CHECKS'); equal(fence.pass,true,'CHECKS');
  const resources = object(proof.resources,['mem_total_gib','mem_available_gib','swap_free_gib','loadavg',
    'containers_running','gpu_compute_apps','mem_watchdog_running','hold_file','disk_free_gib']);
  equal(resources.mem_watchdog_running,true,'WATCHDOG');
  return Object.freeze({ status:'DECLARATION_COMPATIBLE',ownerProofKind:TIER1_PROOF03.kind,
    requestId,ownerRequestId,requestSha256:input.planSha256,proofSha256:routeSha256,
    serviceGeneration,serverName:binding.serverName as string,collectedAtMs,expiresAtMs,
    deviceIdentity:'NOT_VERIFIED',serverExecution:'UNKNOWN',runtimeAdmission:'NOT_EVALUATED' });
}
