import { createHash, X509Certificate } from 'node:crypto';
import type { Tier1Proof03Input } from '../../src/tier1-owner-proof.ts';
import { TLS_A } from './tier1-generation-tls-material.ts';

export const proofHash = (value:string|Uint8Array):string => createHash('sha256').update(value).digest('hex');
export const proofTime = Date.parse('2026-11-04T12:00:00Z');
export function ownerProofFixture() {
  const generationTls = { serverName:TLS_A.serverName,certificatePath:'/synthetic/not-read/leaf.pem',
    certificateSha256:proofHash(new X509Certificate(TLS_A.certificate).raw),tokenSha256:'e'.repeat(64) };
  const plan = { version:1,requestId:'synthetic-proof03-request',ownerRequestId:'synthetic-proof03-owner',
    source:{ commit:'1'.repeat(40),tree:'2'.repeat(40),lockSha256:'3'.repeat(64),codeSha256:'4'.repeat(64) },
    model:{ repository:'nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4',revision:'5'.repeat(40),
      weightManifestSha256:'6'.repeat(64),tokenizerRevision:'7'.repeat(40),tokenizerSha256:'8'.repeat(64),
      templateRevision:'9'.repeat(40),templateSha256:'a'.repeat(64),adapter:'none',storage:'nvfp4',compute:'bfloat16',
      kvCache:'float16',ssmCache:'float32',backendVersion:'synthetic-vllm',imageDigest:'b'.repeat(64),
      deviceId:'synthetic-device',serviceGeneration:'c'.repeat(64),endpoint:'https://127.0.0.1:18443/v1/chat/completions',
      alias:'synthetic-model',generationTls },runtime:{ syntheticOnly:true } };
  const entrySha256 = 'a87fc9cef74f677da49c7c321d0ff5178177ea7755add6cc3b26d1263978b7e4';
  const proof = { kind:'galatea-tier1-owner-attestation/0.3',plan:'docs/review/TEXT-INSTANCE-MODEL-VALIDATION-PLAN.md',
    collected_at:'2026-11-04T11:59:59Z',valid_until:'2026-11-04T12:10:00Z',generations_sent_by_attestation:0,
    metrics_before:{},device:{ hostname:'synthetic',boot_id:'synthetic',kernel:'synthetic',arch:'synthetic',
      os:'synthetic',gpu:'synthetic',cuda:'UNKNOWN' },
    service:{ container:plan.model.serviceGeneration,inspect_ok:true,container_id:plan.model.serviceGeneration,
      created:'synthetic',started_at:'synthetic',running:true,restart_count:0,image_id:'sha256:' + plan.model.imageDigest,
      image_ref:'synthetic',repo_digests:[],entrypoint:'/tier1/entry.sh',args:[],env_vllm:[],network_mode:'host',oom_score_adj:0,
      generation_label:generationTls.serverName,mounts:[],tmpfs:{ '/run/tier1':'rw' },
      configured:{ served_model_name:plan.model.alias } },startup_log_lines:[],
    endpoint:{ base:'human-readable description, not a route',health_status:200,version_status:200,version:{ version:'synthetic' },
      models_status:200,models:[{ id:plan.model.alias,root:'synthetic',parent:null,max_model_len:1024 }],
      listeners:'synthetic',ownership_note:'not authenticated' },
    generation_fence:{ generationTls:{ ...generationTls },endpoint:plan.model.endpoint,cert_pem:TLS_A.certificate,
      checks:{ name_format:true,san:[['DNS',generationTls.serverName]],
        pinned_handshake:{ stage:'http',status:200,peer_matches:true },models_without_token:401,models_wrong_token:401,
        models_with_token:200,model_ids:[plan.model.alias],wrong_pin:'SSLCertVerificationError',
        wrong_name:'SSLCertVerificationError',plaintext:{ http_response:false,detail:'synthetic refusal' } },
      pass:true,serviceGeneration:plan.model.serviceGeneration,
      custody:{ generation_name_in_container_env:true,generation_label_on_container:true,inspected_by_full_id:true,
        token_in_container_config:false,api_key_in_container_args:false,key_tmpfs_mounted:true,
        host_generation_dir_files:['cert.pem','name','token'],entrypoint_is_fence_entry:true,entry_sha256:entrySha256,
        runtime_lora_updating_env:false,dev_mode_env:false,pass:true },note:'SYNTHETIC; no service or model' },
    weights:{ effective_dtype:'UNKNOWN' },template:{},template_probe:{},
    resources:{ mem_total_gib:1.5,mem_available_gib:0.5,swap_free_gib:0,loadavg:['0','0','0'],containers_running:[],
      gpu_compute_apps:null,mem_watchdog_running:true,hold_file:false,disk_free_gib:{} },limits:{},metrics_after:{},
    zero_generations_since_start:'UNKNOWN',unknown:['synthetic only'] };
  const evidence = { version:1,ownerRequestId:plan.ownerRequestId,requestSha256:proofHash(JSON.stringify(plan)),
    observedAtMs:proofTime,notBeforeMs:proofTime-1000,expiresAtMs:proofTime+180_000,
    generationFence:{ path:'/synthetic/not-read/distinct-current-fence',sha256:'f'.repeat(64) },
    proofs:(['identity','loaded-model','resources','recipe','generation-route','isolation'] as const).map(kind =>
      ({ kind,path:'/synthetic/not-read/' + kind,sha256:kind === 'generation-route' ? proofHash(JSON.stringify(proof)) : 'f'.repeat(64) })) };
  const input = ():Tier1Proof03Input => {
    const planJson = JSON.stringify(plan), proofJson = JSON.stringify(proof);
    const evidenceJson = JSON.stringify({ ...evidence,requestSha256:proofHash(planJson),proofs:evidence.proofs.map(item =>
      item.kind === 'generation-route' ? { ...item,sha256:proofHash(proofJson) } : item) });
    return { planJson,proofJson,planSha256:proofHash(planJson),evidenceJson,evidenceSha256:proofHash(evidenceJson),entrySha256,atMs:proofTime };
  };
  return { plan,proof,evidence,input };
}
