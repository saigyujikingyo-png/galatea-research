import { createHash, X509Certificate } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../../src/anchored-codec.ts';
import { TEXT_INSTANCE_MODEL_BASELINE } from '../../src/text-instance-operator.ts';
import { tier1CodeDigest } from '../../src/tier1-text-driver.ts';
import type { Tier1Input, Tier1OwnerEvidence, Tier1Plan } from '../../src/tier1-text-driver.ts';
import { AUTHORITY, CERT, KEY, WHO, freePort, provision, tempRoot } from './text-instance-launcher-child.ts';
import { TLS_A } from './tier1-generation-tls-material.ts';

export const SOURCE_ROOT = resolve(dirname(fileURLToPath(import.meta.url)),'../..');
export const hash = (bytes:string|Uint8Array) => createHash('sha256').update(bytes).digest('hex');
export function envelope(choice = 'ENTER'):string {
  return JSON.stringify({ model:'synthetic-unverified-label',choices:[{ index:0,finish_reason:'stop',
    message:{ role:'assistant',content:JSON.stringify({ version:1,choice }),reasoning_content:null } }],
    usage:{ prompt_tokens:10,completion_tokens:4,total_tokens:14 } });
}
// Same published a6a14633 keys/types as the raw HTTP fixture; synthetic text only, not a captured response.
export function vllmEnvelope(choice = 'ENTER'):string {
  return JSON.stringify({ id:'chatcmpl-synthetic-tier1',object:'chat.completion',created:1,model:'synthetic-unverified-label',
    choices:[{ index:0,finish_reason:'stop',message:{ role:'assistant',content:JSON.stringify({ version:1,choice }),
      refusal:null,annotations:null,audio:null,function_call:null,reasoning:'synthetic-tier1-hidden-reasoning' },
      logprobs:null,stop_reason:null,token_ids:null,routed_experts:null }],
    service_tier:null,system_fingerprint:'synthetic',
    usage:{ prompt_tokens:10,completion_tokens:4,total_tokens:14,prompt_tokens_details:null,completion_tokens_details:null },
    prompt_logprobs:null,prompt_token_ids:null,prompt_text:null,kv_transfer_params:null,ec_transfer_params:null,metrics:null });
}
export function response(choice = 'ENTER'):Response {
  return new Response(envelope(choice),{ headers:{ 'content-type':'application/json' } });
}
/** Public synthetic proof bytes only. These fixtures never claim device authentication. */
export async function fixture() {
  const directory = tempRoot(); provision(directory);
  const proofDirectory = join(directory,'proofs'); mkdirSync(proofDirectory);
  const certificatePath = join(proofDirectory,'generation-leaf.pem');
  writeFileSync(certificatePath,TLS_A.certificate,{ flag:'wx' });
  const keys = generateKeySet();
  const plan:Tier1Plan = {
    version:1,requestId:'synthetic-tier1-once',ownerRequestId:'synthetic-owner-only',
    source:{ commit:'1'.repeat(40),tree:'2'.repeat(40),lockSha256:hash(readFileSync(join(SOURCE_ROOT,'package-lock.json'))),
      codeSha256:tier1CodeDigest(SOURCE_ROOT) },
    model:{ repository:TEXT_INSTANCE_MODEL_BASELINE,revision:'3'.repeat(40),weightManifestSha256:'4'.repeat(64),
      tokenizerRevision:'5'.repeat(40),tokenizerSha256:'6'.repeat(64),templateRevision:'7'.repeat(40),templateSha256:'8'.repeat(64),
      adapter:'none',storage:'nvfp4',compute:'synthetic-bfloat16',kvCache:'synthetic-fp8',ssmCache:'synthetic-float32',
      backendVersion:'synthetic-vllm-0.31',imageDigest:'9'.repeat(64),deviceId:'synthetic-device',
      serviceGeneration:'synthetic-generation-A',endpoint:'https://127.0.0.1:1/v1/chat/completions',alias:'synthetic-loaded-alias',
      generationTls:{ serverName:TLS_A.serverName,certificatePath,certificateSha256:hash(new X509Certificate(TLS_A.certificate).raw),tokenSha256:hash(TLS_A.token) } },
    runtime:{ directory,...AUTHORITY,vaultId:'synthetic-tier1-vault',storageIdentity:'synthetic-tier1-storage',storageDomain:'synthetic-tier1-payload',
      identity:WHO,routeLease:'synthetic-tier1-route',sender:{ id:'synthetic-tier1-sender',displayName:'Synthetic sender' },
      channel:{ id:'synthetic-tier1-channel',displayName:'Synthetic channel' },namespace:'synthetic-tier1-namespace',speakerId:'synthetic-external-speaker',
      tlsPort:await freePort(),tlsCertificateSha256:hash(new X509Certificate(CERT).raw),minimumAvailableBytes:1024,maxSampleAgeMs:1000,
      maxRssBytes:2_147_483_648 },
  };
  const proofs = (['identity','loaded-model','resources','recipe','generation-route','isolation'] as const).map(kind => {
    const path = join(proofDirectory,kind + '.txt'), bytes = 'SYNTHETIC ONLY: ' + kind;
    writeFileSync(path,bytes,{ flag:'wx' }); return { kind,path,sha256:hash(bytes) };
  });
  const fence = join(proofDirectory,'generation-current.txt'), fenceBytes = 'SYNTHETIC generation A only';
  writeFileSync(fence,fenceBytes,{ flag:'wx' });
  const at = Date.now();
  const evidence:Tier1OwnerEvidence = { version:1,ownerRequestId:plan.ownerRequestId,requestSha256:hash(JSON.stringify(plan)),
    observedAtMs:at,notBeforeMs:at-1000,expiresAtMs:at+600_000,generationFence:{ path:fence,sha256:hash(fenceBytes) },proofs };
  const input = (p:Tier1Plan = plan,e:Tier1OwnerEvidence = evidence):Tier1Input => {
    const planJson = JSON.stringify(p), planSha256 = hash(planJson), evidenceJson = JSON.stringify({ ...e,requestSha256:planSha256 });
    return { planJson,planSha256,evidenceJson,evidenceSha256:hash(evidenceJson),sourceRoot:SOURCE_ROOT,
      material:{ tlsKey:KEY,tlsCertificate:CERT,keys,apiKey:TLS_A.token } };
  };
  return { directory,plan,evidence,input };
}
