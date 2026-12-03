import assert from 'node:assert/strict';
import { X509Certificate } from 'node:crypto';
import filesystem, { appendFileSync, chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { Server, Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { validateTier1OwnerProof03 } from '../src/tier1-owner-proof.ts';
import { createTier1Driver, parseTier1Input, tier1CodeDigest } from '../src/tier1-text-driver.ts';
import type { Tier1Dependencies, Tier1Input, Tier1OwnerEvidence, Tier1Proof03Plan } from '../src/tier1-text-driver.ts';
import { TEXT_INSTANCE_MODEL_BASELINE } from '../src/text-instance-operator.ts';
import { ownerProofFixture, proofHash } from './fixtures/tier1-owner-proof-fixture.ts';
import { AUTHORITY, CERT, KEY, WHO } from './fixtures/text-instance-launcher-child.ts';
import { TLS_A } from './fixtures/tier1-generation-tls-material.ts';

const sourceRoot = fileURLToPath(new URL('..',import.meta.url));
const codeSha256 = tier1CodeDigest(sourceRoot);
const lockSha256 = proofHash(readFileSync(join(sourceRoot,'package-lock.json')));
function change(target:object, path:string, value:unknown):void {
  const fields = path.split('.'); let parent = target as Record<string,unknown>;
  for (const field of fields.slice(0,-1)) parent = parent[field] as Record<string,unknown>;
  parent[fields.at(-1)!] = value;
}
function fixture() {
  const explicitRoot = process.env.GALATEA_TEST_ROOT ?? process.env.GALATEA_SYNTHETIC_TEST_ROOT;
  const testRoot = explicitRoot ?? tmpdir();
  assert.ok(testRoot,'an isolated test root must not be empty');
  const directory = mkdtempSync(join(testRoot,'proof03-driver-'));
  if (process.platform !== 'win32') chmodSync(directory,0o700);
  if (explicitRoot !== undefined) appendFileSync(join(testRoot,'fixtures-created.jsonl'),JSON.stringify(directory)+'\n',{ mode:0o600 });
  const proofDirectory = join(directory,'proofs'); mkdirSync(proofDirectory);
  const base = ownerProofFixture(), atMs = Date.now();
  const certificatePath = join(proofDirectory,'generation-leaf.pem');
  writeFileSync(certificatePath,TLS_A.certificate,{flag:'wx'});
  const plan:Tier1Proof03Plan = { ...base.plan,version:2,
    ownerProof:{ kind:'galatea-tier1-owner-attestation/0.3',entrySha256:base.input().entrySha256 },
    source:{ ...base.plan.source,codeSha256,lockSha256 },
    model:{ ...base.plan.model,repository:TEXT_INSTANCE_MODEL_BASELINE,adapter:'none',storage:'nvfp4',
      generationTls:{ ...base.plan.model.generationTls,certificatePath,tokenSha256:proofHash(TLS_A.token) } },
    runtime:{ directory,...AUTHORITY,vaultId:'synthetic-proof03-vault',storageIdentity:'synthetic-proof03-storage',
      storageDomain:'synthetic-proof03-domain',identity:WHO,routeLease:'synthetic-proof03-route',
      sender:{ id:'synthetic-sender',displayName:'Synthetic sender' },channel:{ id:'synthetic-channel',displayName:'Synthetic channel' },
      namespace:'synthetic-proof03',speakerId:'synthetic-external',tlsPort:18444,
      tlsCertificateSha256:proofHash(new X509Certificate(CERT).raw),minimumAvailableBytes:1024,maxSampleAgeMs:1000,maxRssBytes:1 } };
  const proof = base.proof;
  proof.collected_at = new Date(Math.floor(atMs/1000)*1000).toISOString().replace('.000Z','Z');
  proof.valid_until = new Date(Math.floor(atMs/1000)*1000+600_000).toISOString().replace('.000Z','Z');
  proof.generation_fence.generationTls.certificatePath = certificatePath;
  proof.generation_fence.generationTls.tokenSha256 = plan.model.generationTls.tokenSha256;
  const evidence:Tier1OwnerEvidence = { ...base.evidence,version:1,observedAtMs:atMs,notBeforeMs:Date.parse(proof.collected_at),expiresAtMs:atMs+300_000,
    generationFence:{ path:join(proofDirectory,'current-fence.txt'),sha256:proofHash('SYNTHETIC CURRENT') },
    proofs:base.evidence.proofs.map(item => ({ ...item,path:join(proofDirectory,item.kind+'.json') })) };
  writeFileSync(evidence.generationFence.path,'SYNTHETIC CURRENT',{flag:'wx'});
  const keys = generateKeySet();
  const input = (rawProof = JSON.stringify(proof)):Tier1Input => {
    const planJson = JSON.stringify(plan), planSha256 = proofHash(planJson);
    const proofs = evidence.proofs.map(item => {
      const bytes = item.kind === 'generation-route' ? rawProof : 'SYNTHETIC ONLY '+item.kind;
      writeFileSync(item.path,bytes,{flag:'wx'}); return { ...item,sha256:proofHash(bytes) };
    });
    const evidenceJson = JSON.stringify({ ...evidence,requestSha256:planSha256,proofs });
    return { planJson,planSha256,evidenceJson,evidenceSha256:proofHash(evidenceJson),sourceRoot,
      material:{ tlsKey:KEY,tlsCertificate:CERT,keys,apiKey:TLS_A.token } };
  };
  return { directory,plan,proof,evidence,input,atMs };
}
async function refusesBeforeLaunch(context:TestContext, candidate:ReturnType<typeof fixture>, input:Tier1Input,
  expected:string, dependencies:Tier1Dependencies = {}) {
  let network = 0;
  const listen = context.mock.method(Server.prototype,'listen',() => { throw new Error('UNEXPECTED_LISTENER'); });
  const connect = context.mock.method(Socket.prototype,'connect',() => { throw new Error('UNEXPECTED_CONNECTION'); });
  const driver = createTier1Driver(input,{ ...dependencies,fetch:async () => { network++; throw new Error('UNEXPECTED_FETCH'); } });
  const first = driver.start(), report = await first;
  assert.equal(driver.start(),first);
  assert.equal(report.verdict,'NOT_RUN'); assert.equal(report.code,expected);
  assert.deepEqual(report.counts,{ E:0,G:0,S:0,considerCalls:0,fetchDelegationsN:0,offers:0 });
  assert.equal(network,0); assert.equal(listen.mock.callCount(),0); assert.equal(connect.mock.callCount(),0);
  assert.equal(existsSync(join(candidate.directory,'authority')),false);
  assert.equal(existsSync(join(candidate.directory,'vault')),false);
  assert.deepEqual(report.callsConsumed,{ before:null,after:null });
  assert.equal(report.durableReservedForRequest,'UNKNOWN'); assert.equal(report.remoteStopped,'UNKNOWN');
  assert.equal(report.hostTerminalObservation,'NOT_OBSERVED'); assert.equal(report.before,null);
  assert.equal(report.backendEvidence,'NOT_VERIFIED'); assert.equal(report.deviceIdentity,'NOT_VERIFIED_BY_DRIVER');
  return report;
}

test('v2 valid synthetic proof reaches the original RSS gate without launch or request consumption', async context => {
  const candidate = fixture(), input = candidate.input();
  const parsed = parseTier1Input(input);
  assert.equal(parsed.plan.version,2); assert.ok(Object.isFrozen(parsed.plan));
  const report = await refusesBeforeLaunch(context,candidate,input,'TIER1_RESOURCE_LIMIT');
  assert.equal(report.sourceBytesMatched,true); assert.equal(report.requestSha256,input.planSha256);
});

for (const [label,path,value,code] of [
  ['container mismatch','service.container','d'.repeat(64),'GENERATION'],
  ['generation mismatch','generation_fence.serviceGeneration','d'.repeat(64),'GENERATION'],
  ['watchdog missing','resources.mem_watchdog_running',false,'WATCHDOG'],
  ['string boolean','generation_fence.custody.inspected_by_full_id','true','CUSTODY'],
  ['entry changed','generation_fence.custody.entry_sha256','d'.repeat(64),'CUSTODY'],
  ['stale raw with fresh envelope','collected_at','2026-11-01T00:00:00Z','TIME'],
] as const) test('v2 public driver rejects '+label+' before source admission or native startup', async context => {
  const candidate = fixture(); change(candidate.proof,path,value); const input = candidate.input();
  assert.throws(() => parseTier1Input(input),new RegExp('TIER1_PROOF03_'+code));
  const report = await refusesBeforeLaunch(context,candidate,input,'TIER1_PROOF03_'+code);
  assert.equal(report.sourceBytesMatched,false);
});

test('v2 missing profile and v1 carrying a profile refuse rather than fall back', async context => {
  for (const version of [1,2,3]) await context.test('version '+version,async context => {
    const candidate = fixture(); change(candidate.plan,'version',version);
    if (version !== 1) delete (candidate.plan as unknown as Record<string,unknown>).ownerProof;
    await refusesBeforeLaunch(context,candidate,candidate.input(),version === 3 ? 'TIER1_VERSION' : 'TIER1_SHAPE');
  });
});

test('v2 refuses unknown profiles and extra policy fields', async context => {
  for (const extra of [false,true]) await context.test(String(extra),async context => {
    const candidate = fixture();
    if (extra) change(candidate.plan,'ownerProof.skipNativeGates',true);
    else change(candidate.plan,'ownerProof.kind','galatea-tier1-owner-attestation/0.4');
    await refusesBeforeLaunch(context,candidate,candidate.input(),extra ? 'TIER1_SHAPE' : 'TIER1_PROOF_PROFILE');
  });
});

test('v2 never falls back on absent raw, invalid JSON or duplicate selector fields', async context => {
  for (const fault of ['MISSING','JSON','DUPLICATE']) await context.test(fault,async context => {
    const candidate = fixture(), input = candidate.input(fault === 'JSON' ? 'NOT RAW JSON' : undefined);
    if (fault === 'MISSING') {
      const evidence = JSON.parse(input.evidenceJson) as { proofs:Array<{kind:string;path:string}> };
      evidence.proofs.find(item => item.kind === 'generation-route')!.path = join(candidate.directory,'does-not-exist');
      change(input,'evidenceJson',JSON.stringify(evidence)); change(input,'evidenceSha256',proofHash(input.evidenceJson));
    } else if (fault === 'DUPLICATE') {
      change(input,'planJson',input.planJson.replace('"version":2','"version":2,"version":2'));
      change(input,'planSha256',proofHash(input.planJson));
      const evidence = JSON.parse(input.evidenceJson) as Record<string,unknown>; evidence.requestSha256 = input.planSha256;
      change(input,'evidenceJson',JSON.stringify(evidence)); change(input,'evidenceSha256',proofHash(input.evidenceJson));
    }
    await refusesBeforeLaunch(context,candidate,input,fault === 'MISSING' ? 'TIER1_OPERATION_FAILED' : 'TIER1_PROOF03_JSON');
  });
});

test('v2 preserves request-envelope binding and the original entry window', async context => {
  for (const fault of ['REQUEST','SHORT']) await context.test(fault,async context => {
    const candidate = fixture(); if (fault === 'SHORT') change(candidate.evidence,'expiresAtMs',candidate.atMs+1000);
    const input = candidate.input();
    if (fault === 'REQUEST') {
      const evidence = JSON.parse(input.evidenceJson) as Record<string,unknown>; evidence.requestSha256 = 'd'.repeat(64);
      change(input,'evidenceJson',JSON.stringify(evidence)); change(input,'evidenceSha256',proofHash(input.evidenceJson));
    }
    await refusesBeforeLaunch(context,candidate,input,fault === 'REQUEST' ? 'TIER1_EVIDENCE_BINDING' : 'TIER1_EVIDENCE_EXPIRED');
  });
});

test('v1 retains its hash-only proof semantics without implicit proof03 selection', async context => {
  const candidate = fixture(); change(candidate.plan,'version',1);
  delete (candidate.plan as unknown as Record<string,unknown>).ownerProof;
  const report = await refusesBeforeLaunch(context,candidate,candidate.input('SYNTHETIC LEGACY OPAQUE PROOF'),'TIER1_RESOURCE_LIMIT');
  assert.equal(report.sourceBytesMatched,true);
});

test('standalone v1 proof helper retains its original declaration compatibility contract', () => {
  assert.equal(validateTier1OwnerProof03(ownerProofFixture().input()).status,'DECLARATION_COMPATIBLE');
});

test('v2 current gate rejects changed route after parse and retains all original other proof checks', async context => {
  for (const kind of ['generation-route','identity','generationFence']) await context.test(kind,async context => {
    const candidate = fixture(), input = candidate.input();
    const path = kind === 'generationFence' ? candidate.evidence.generationFence.path
      : candidate.evidence.proofs.find(proof => proof.kind === kind)!.path;
    await refusesBeforeLaunch(context,candidate,input,'TIER1_PROOF_HASH',
      { sourceCheck:() => writeFileSync(path,'SYNTHETIC CHANGED AFTER PARSE') });
  });
});

test('v2 rechecks raw age after blocking gate work instead of trusting newer envelope freshness', async context => {
  const candidate = fixture(); change(candidate.plan,'runtime.maxRssBytes',2_147_483_648);
  candidate.proof.collected_at = new Date(Math.floor(candidate.atMs/1000)*1000-200_000).toISOString().replace('.000Z','Z');
  change(candidate.evidence,'notBeforeMs',Date.parse(candidate.proof.collected_at));
  let samples = 0;
  await refusesBeforeLaunch(context,candidate,candidate.input(),'TIER1_PROOF03_TIME',
    { wall:() => ++samples < 3 ? candidate.atMs : candidate.atMs+101_000,monotonic:() => 0 });
  assert.equal(samples,3);
});

test('v2 checks certificate validity again at the post-I/O wall sample', async context => {
  const expiresAt = new X509Certificate(TLS_A.certificate).validToDate.getTime();
  context.mock.method(Date,'now',() => expiresAt-5000);
  const candidate = fixture(); change(candidate.plan,'runtime.maxRssBytes',2_147_483_648);
  let samples = 0;
  await refusesBeforeLaunch(context,candidate,candidate.input(),'TIER1_PROOF03_CERTIFICATE',
    { wall:() => ++samples < 3 ? candidate.atMs : expiresAt,monotonic:() => 0 });
  assert.equal(samples,3);
});

test('v2 reuses exact route bytes within each gate without rereading them for the validator', async context => {
  const candidate = fixture(), input = candidate.input();
  const route = resolve(candidate.evidence.proofs.find(proof => proof.kind === 'generation-route')!.path);
  const originalRead = filesystem.readFileSync; let reads = 0;
  context.mock.method(filesystem,'readFileSync',((...args:Parameters<typeof readFileSync>) => {
    if (typeof args[0] === 'string' && resolve(args[0]) === route) reads++;
    return Reflect.apply(originalRead,filesystem,args);
  }) as typeof readFileSync);
  syncBuiltinESMExports();
  try {
    await refusesBeforeLaunch(context,candidate,input,'TIER1_RESOURCE_LIMIT');
    assert.equal(reads,2);
  } finally { context.mock.restoreAll(); syncBuiltinESMExports(); }
});
