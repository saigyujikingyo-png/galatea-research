/** Owner-operated, single-use Tier-1 composition. Evidence bytes and declarations are
 * deliberately not device authentication. No retry, input, memory write or second cycle. */
import { createHash, X509Certificate } from 'node:crypto';
import { lstatSync, readFileSync, readdirSync, realpathSync } from 'node:fs';
import { request as httpsRequest } from 'node:https';
import { isAbsolute, join, relative, sep } from 'node:path';
import { performance } from 'node:perf_hooks';
import type { KeySet } from './anchored-codec.ts';
import type { ScopeIdentity } from './contracts.ts';
import { createLinuxMemoryAdmission } from './linux-memory-admission.ts';
import type { LinuxMemoryAdmission } from './linux-memory-admission.ts';
import { processClock } from './passive-time.ts';
import { createTier1GenerationTlsFetch, tier1GenerationCertificate, tier1GenerationEndpoint, tier1GenerationRuntime, tier1GenerationToken } from './tier1-generation-tls.ts';
import type { Tier1GenerationTls } from './tier1-generation-tls.ts';
import { TIER1_PROOF03, Tier1Proof03Error, validateTier1OwnerProof03 } from './tier1-owner-proof.ts';
import { createRawTextHttpPortWithDiagnostics, resolveRawTextHttpConfig } from './raw-text-http.ts';
import type { RawTextHttpConfig, RawTextHttpDiagnosticHandle } from './raw-text-http.ts';
import { TEXT_INSTANCE_MODEL_BASELINE } from './text-instance-operator.ts';
import { launchTextInstance } from './text-instance-launcher.ts';
import type { TextInstance, TextInstanceCloseReport, TextInstanceConfig, TextInstanceSnapshot } from './text-instance-launcher.ts';

export const TIER1_LIMITS = Object.freeze({ requestMs:180_000, stopAtMs:150_000, settlementMs:30_000,
  ackMs:15_000, choiceMs:60_000, evidenceAgeMs:300_000, receiptBytes:131_072, stdioBytes:32_768 });
export const TIER1_RECIPE = Object.freeze({ kind:'nemotron-3.5-vllm-text-v1' as const,
  thinking:'off' as const, temperature:1, topP:0.95 });
const PROOFS = ['identity', 'loaded-model', 'resources', 'recipe', 'generation-route', 'isolation'] as const;
const sha = (value:string | Uint8Array):string => createHash('sha256').update(value).digest('hex');
function fail(code:string):never { throw new Tier1Error(code); }
export class Tier1Error extends Error {
  readonly code:string;
  constructor(code:string) { super(code); this.name = 'Tier1Error'; this.code = code; }
}

type Proof = Readonly<{ kind:typeof PROOFS[number]; path:string; sha256:string }>;
type Tier1PlanFields = Readonly<{
  requestId:string; ownerRequestId:string;
  source:Readonly<{ commit:string; tree:string; lockSha256:string; codeSha256:string }>;
  model:Readonly<{ repository:typeof TEXT_INSTANCE_MODEL_BASELINE; revision:string; weightManifestSha256:string;
    tokenizerRevision:string; tokenizerSha256:string; templateRevision:string; templateSha256:string;
    adapter:'none'; storage:'nvfp4'; compute:string; kvCache:string; ssmCache:string;
    backendVersion:string; imageDigest:string; deviceId:string; serviceGeneration:string; endpoint:string; alias:string;
    generationTls:Tier1GenerationTls }>;
  runtime:Readonly<{ directory:string; authorityId:string; custodyDomain:string; vaultId:string;
    storageIdentity:string; storageDomain:string; identity:ScopeIdentity; routeLease:string;
    sender:Readonly<{ id:string; displayName:string }>; channel:Readonly<{ id:string; displayName:string }>;
    namespace:string; speakerId:string; tlsPort:number; tlsCertificateSha256:string;
    minimumAvailableBytes:number; maxSampleAgeMs:number; maxRssBytes:number }>;
}>;
export type Tier1Plan = Tier1PlanFields & Readonly<{ version:1 }>;
export type Tier1Proof03Plan = Tier1PlanFields & Readonly<{ version:2;
  ownerProof:Readonly<{ kind:typeof TIER1_PROOF03.kind; entrySha256:string }> }>;
export type Tier1RequestPlan = Tier1Plan | Tier1Proof03Plan;
export type Tier1OwnerEvidence = Readonly<{ version:1; ownerRequestId:string; requestSha256:string;
  observedAtMs:number; notBeforeMs:number; expiresAtMs:number;
  generationFence:Readonly<{ path:string; sha256:string }>; proofs:readonly Proof[] }>;
export type Tier1Material = Readonly<{ tlsKey:string; tlsCertificate:string; keys:KeySet; apiKey?:string }>;
export type Tier1Input = Readonly<{ planJson:string; planSha256:string; evidenceJson:string; evidenceSha256:string;
  sourceRoot:string; material:Tier1Material }>;

function record(value:unknown, keys:readonly string[]):Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) fail('TIER1_SHAPE');
  const obj = value as Record<string, unknown>;
  if (Object.keys(obj).length !== keys.length || keys.some(key => !Object.hasOwn(obj, key))) fail('TIER1_SHAPE');
  return obj;
}
function text(value:unknown, limit = 256):string {
  if (typeof value !== 'string' || value.length === 0 || Buffer.byteLength(value) > limit || /[\u0000-\u001f]/u.test(value)) fail('TIER1_VALUE');
  return value as string;
}
function digest(value:unknown, length = 64):string {
  const result = text(value, length);
  if (result.length !== length || !/^[a-f0-9]+$/u.test(result)) fail('TIER1_DIGEST');
  return result;
}
function integer(value:unknown, minimum = 0, maximum = Number.MAX_SAFE_INTEGER):number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < minimum || value > maximum) fail('TIER1_NUMBER');
  return value as number;
}
function parsed(raw:string, expected:string):unknown {
  if (typeof raw !== 'string' || Buffer.byteLength(raw) > 131_072 || sha(raw) !== digest(expected)) fail('TIER1_HASH');
  try { return JSON.parse(raw) as unknown; } catch { return fail('TIER1_JSON'); }
}
function freeze<T>(value:T):Readonly<T> {
  if (value && typeof value === 'object') { for (const child of Object.values(value)) freeze(child); Object.freeze(value); }
  return value;
}
function within(child:string, parent:string):boolean {
  const part = relative(parent, child);
  return part === '' || (!part.startsWith('..' + sep) && part !== '..' && !isAbsolute(part));
}
function privatePath(path:string, sourceRoot:string):string {
  if (!isAbsolute(path)) fail('TIER1_PRIVATE_PATH');
  const actual = realpathSync(path);
  if (/onedrive/iu.test(actual) || within(actual, realpathSync(sourceRoot))) fail('TIER1_PRIVATE_PATH');
  return actual;
}
/** Exact public code bytes, not an assertion that a Git commit or loaded device is authentic. */
export function tier1CodeDigest(sourceRoot:string):string {
  const files:string[] = [];
  const visit = (path:string):void => {
    for (const item of readdirSync(join(sourceRoot, path), { withFileTypes:true })) {
      const next = path + '/' + item.name;
      if (item.isSymbolicLink()) fail('TIER1_SOURCE_LINK');
      if (item.isDirectory()) visit(next);
      else if (item.isFile() && item.name.endsWith('.ts')) files.push(next);
    }
  };
  visit('src'); files.push('scripts/tier1-text-driver.ts', 'package-lock.json'); files.sort();
  if (files.length > 2048) fail('TIER1_SOURCE_LIMIT');
  const hash = createHash('sha256'); let total = 0;
  for (const name of files) {
    const path = join(sourceRoot, name), stat = lstatSync(path);
    if (!stat.isFile() || stat.isSymbolicLink() || stat.size > 2_097_152 || (total += stat.size) > 33_554_432) fail('TIER1_SOURCE_LIMIT');
    const bytes = readFileSync(path);
    hash.update(name + '\n' + bytes.length + '\n'); hash.update(bytes);
  }
  return hash.digest('hex');
}
export function parseTier1Input(input:Tier1Input):Readonly<{ plan:Tier1RequestPlan; evidence:Tier1OwnerEvidence }> {
  tier1GenerationRuntime();
  const decoded = parsed(input.planJson,input.planSha256);
  const version = decoded !== null && typeof decoded === 'object' ? (decoded as Record<string,unknown>).version : undefined;
  const p = record(decoded, ['version','requestId','ownerRequestId','source','model','runtime',
    ...(version === 2 ? ['ownerProof'] : [])]);
  if (p.version !== 1 && p.version !== 2) fail('TIER1_VERSION');
  if (p.version === 2) {
    const profile = record(p.ownerProof,['kind','entrySha256']);
    if (profile.kind !== TIER1_PROOF03.kind) fail('TIER1_PROOF_PROFILE');
    digest(profile.entrySha256);
  }
  for (const name of ['requestId','ownerRequestId']) if (!/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$/u.test(text(p[name]))) fail('TIER1_ID');
  const source = record(p.source, ['commit','tree','lockSha256','codeSha256']);
  digest(source.commit, 40); digest(source.tree, 40); digest(source.lockSha256); digest(source.codeSha256);
  const model = record(p.model, ['repository','revision','weightManifestSha256','tokenizerRevision','tokenizerSha256',
    'templateRevision','templateSha256','adapter','storage','compute','kvCache','ssmCache','backendVersion','imageDigest',
    'deviceId','serviceGeneration','endpoint','alias','generationTls']);
  if (model.repository !== TEXT_INSTANCE_MODEL_BASELINE || model.adapter !== 'none' || model.storage !== 'nvfp4') fail('TIER1_BASELINE');
  for (const name of ['revision','tokenizerRevision','templateRevision']) digest(model[name], 40);
  for (const name of ['weightManifestSha256','tokenizerSha256','templateSha256','imageDigest']) digest(model[name]);
  for (const name of ['compute','kvCache','ssmCache','backendVersion','deviceId','serviceGeneration','alias']) {
    const value = text(model[name], 128); if (/^(unknown|auto|not_verified)$/iu.test(value)) fail('TIER1_UNKNOWN_BINDING');
  }
  text(model.endpoint, 4096);
  const generationTls = record(model.generationTls,['serverName','certificatePath','certificateSha256','tokenSha256']);
  text(generationTls.serverName,128); text(generationTls.certificatePath,4096);
  digest(generationTls.certificateSha256); digest(generationTls.tokenSha256);
  tier1GenerationEndpoint(model.endpoint as string);
  tier1GenerationToken(input.material.apiKey,generationTls as Tier1GenerationTls);
  const runtime = record(p.runtime, ['directory','authorityId','custodyDomain','vaultId','storageIdentity','storageDomain','identity',
    'routeLease','sender','channel','namespace','speakerId','tlsPort','tlsCertificateSha256','minimumAvailableBytes','maxSampleAgeMs','maxRssBytes']);
  for (const name of ['authorityId','custodyDomain','vaultId','storageIdentity','storageDomain','routeLease','namespace','speakerId']) text(runtime[name], 128);
  const identity = record(runtime.identity, ['tenantId','subjectId','personaId','relationshipId']);
  for (const value of Object.values(identity)) text(value, 128);
  if (runtime.speakerId === identity.subjectId) fail('TIER1_IDENTITY');
  for (const name of ['sender','channel']) { const party = record(runtime[name], ['id','displayName']); text(party.id,128); text(party.displayName,128); }
  integer(runtime.tlsPort,1,65535); digest(runtime.tlsCertificateSha256);
  integer(runtime.minimumAvailableBytes,1); integer(runtime.maxSampleAgeMs,1,1000); integer(runtime.maxRssBytes,1);
  privatePath(text(runtime.directory,4096), input.sourceRoot);
  const e = record(parsed(input.evidenceJson, input.evidenceSha256), ['version','ownerRequestId','requestSha256',
    'observedAtMs','notBeforeMs','expiresAtMs','generationFence','proofs']);
  if (e.version !== 1 || e.ownerRequestId !== p.ownerRequestId || e.requestSha256 !== input.planSha256) fail('TIER1_EVIDENCE_BINDING');
  for (const name of ['observedAtMs','notBeforeMs','expiresAtMs']) integer(e[name]);
  const fence = record(e.generationFence, ['path','sha256']); text(fence.path,4096); digest(fence.sha256);
  if (!Array.isArray(e.proofs) || e.proofs.length !== PROOFS.length) fail('TIER1_PROOF_MISSING');
  const kinds = new Set<string>();
  for (const value of e.proofs as unknown[]) {
    const proof = record(value,['kind','path','sha256']);
    if (!PROOFS.includes(proof.kind as typeof PROOFS[number]) || kinds.has(String(proof.kind))) fail('TIER1_PROOF_MISSING');
    kinds.add(String(proof.kind)); text(proof.path,4096); digest(proof.sha256);
  }
  const plan = p as unknown as Tier1RequestPlan, evidence = e as unknown as Tier1OwnerEvidence;
  resolveRawTextHttpConfig(httpConfig(plan));
  if (plan.version === 2) {
    const route = evidence.proofs.find(proof => proof.kind === 'generation-route')!;
    const bytes = proofBytes(route.path,route.sha256,input.sourceRoot);
    const at = Date.now(); ownerProof(input,plan,bytes,at);
    const checkedAt = Date.now(); if (checkedAt < at) fail('TIER1_CLOCK');
    ownerProof(input,plan,bytes,checkedAt);
  }
  return freeze({ plan, evidence });
}
function httpConfig(plan:Tier1RequestPlan):RawTextHttpConfig {
  return { endpoint:plan.model.endpoint, model:plan.model.alias, protocol:'openai-chat-completions',
    responseProfile:'vllm-0.31-final-v1', requestRecipe:TIER1_RECIPE,
    maxTokens:256, maxRequestBytes:32768, maxResponseBytes:65536, maxFinalBytes:2048 };
}
function proofBytes(path:string, expected:string, sourceRoot:string):Buffer {
  const actual = privatePath(path, sourceRoot), stat = lstatSync(actual);
  if (!stat.isFile() || stat.size === 0 || stat.size > 131_072) fail('TIER1_PROOF_HASH');
  const bytes = readFileSync(actual);
  if (sha(bytes) !== expected) fail('TIER1_PROOF_HASH');
  return bytes;
}
type DeclarationBytes = Pick<Tier1Input,'planJson'|'planSha256'|'evidenceJson'|'evidenceSha256'>;
function ownerProof(input:DeclarationBytes, plan:Tier1RequestPlan, bytes:Buffer, atMs:number):void {
  if (plan.version !== 2) return;
  try {
    validateTier1OwnerProof03({ planJson:input.planJson,planSha256:input.planSha256,
      evidenceJson:input.evidenceJson,evidenceSha256:input.evidenceSha256,
      proofJson:bytes.toString('utf8'),entrySha256:plan.ownerProof.entrySha256,atMs });
  } catch (error) {
    if (error instanceof Tier1Proof03Error) fail(error.code);
    throw error;
  }
}

/** Only two local TLS session requests; the driver never exposes an authenticated generic client. */
async function pair(instance:TextInstance, runtime:Tier1Plan['runtime'], material:Tier1Material, signal:AbortSignal):Promise<void> {
  const origin = 'https://localhost:' + runtime.tlsPort;
  let cookie:string | undefined, csrf:string | undefined;
  const call = (method:'GET'|'POST', body?:unknown):Promise<Record<string,unknown>> => new Promise((resolveReply,reject) => {
    const payload = body === undefined ? Buffer.alloc(0) : Buffer.from(JSON.stringify(body));
    const request = httpsRequest({ hostname:'127.0.0.1', port:runtime.tlsPort, servername:'localhost',
      ca:material.tlsCertificate, rejectUnauthorized:true, agent:false, method, path:'/api/session', signal,
      headers:{ Host:'localhost:' + runtime.tlsPort, ...(method === 'POST' ? { Origin:origin, 'Content-Type':'application/json',
        'Content-Length':String(payload.length) } : {}), ...(cookie ? { Cookie:cookie } : {}), ...(csrf ? { 'X-CSRF-Token':csrf } : {}) },
    }, response => {
      let size = 0; const chunks:Buffer[] = [];
      response.on('data',(chunk:Buffer) => { size += chunk.length; if (size > 4096) request.destroy(new Tier1Error('TIER1_PAIR_LIMIT')); else chunks.push(chunk); });
      response.once('error',reject);
      response.once('end',() => {
        try {
          if (response.statusCode !== 200) fail('TIER1_PAIR_REFUSED');
          cookie = response.headers['set-cookie']?.[0]?.split(';')[0];
          const reply = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string,unknown>;
          if (!cookie || typeof reply.csrfToken !== 'string') fail('TIER1_PAIR_RESPONSE');
          csrf = reply.csrfToken; resolveReply(reply);
        } catch { reject(new Tier1Error('TIER1_PAIR_RESPONSE')); }
      });
    });
    request.setTimeout(TIER1_LIMITS.ackMs,() => request.destroy(new Tier1Error('TIER1_PAIR_TIMEOUT')));
    request.once('error',reject); request.end(payload);
  });
  await call('GET'); await call('POST',{ version:1, pairingCode:instance.issuePairingCode().code });
  cookie = undefined; csrf = undefined;
}

export type Tier1Receipt = Readonly<{
  version:1; kind:'TIER1_TEXT_DRIVER_OBSERVATION'; requestId:string | null; ownerRequestId:string | null;
  phase:'CREATED'|'ADMITTED'|'LAUNCHING'|'PAIRED'|'CHOOSING'|'CLOSING'|'FINISHED';
  verdict:'NOT_RUN'|'PASS'|'FAIL'|'INCONCLUSIVE'; code:string | null;
  deviceIdentity:'NOT_VERIFIED_BY_DRIVER'; backendEvidence:'NOT_VERIFIED'; externalEvidenceHashesMatched:boolean;
  sourceBytesMatched:boolean; declaredSource:Tier1Plan['source'] | null;
  requestSha256:string|null; evidenceSha256:string|null;
  counts:Readonly<{ E:0; G:0|1|null; S:number; considerCalls:number; fetchDelegationsN:number; offers:0 }>;
  callsConsumed:Readonly<{ before:number|null; after:number|null }>; durableReservedForRequest:'UNKNOWN';
  hostTerminal:Readonly<{ kind:string; choice?:string; code?:string; cycleId?:string }> | null;
  hostTerminalObservation:'NOT_OBSERVED'|'OBSERVED'; before:TextInstanceSnapshot|null; after:TextInstanceSnapshot|null;
  close:TextInstanceCloseReport|null; raw:ReturnType<RawTextHttpDiagnosticHandle['snapshot']>;
  events:readonly Readonly<{ sequence:number; monotonicMs:number; kind:'STOP_APPLIED'|'FETCH_DELEGATED' }>[];
  localStopApplied:boolean; remoteStopped:'UNKNOWN'; usageUnverified:true;
}>;
/** Seams are trusted local test dependencies. The owner CLI exposes none of them. */
export type Tier1Dependencies = Readonly<{ fetch?:typeof fetch; memory?:LinuxMemoryAdmission;
  wall?:() => number; monotonic?:() => number; sleep?:(ms:number) => Promise<void>;
  sourceCheck?:(plan:Tier1RequestPlan,root:string) => void; observe?:(receipt:Tier1Receipt) => void }>;

export function createTier1Driver(input:Tier1Input, dependencies:Tier1Dependencies = {}) {
  const declarations:DeclarationBytes = Object.freeze({ planJson:input.planJson,planSha256:input.planSha256,
    evidenceJson:input.evidenceJson,evidenceSha256:input.evidenceSha256 });
  const wall = dependencies.wall ?? Date.now, mono = dependencies.monotonic ?? (() => performance.now());
  const sleep = dependencies.sleep ?? (ms => new Promise<void>(resolveWait => setTimeout(resolveWait,ms)));
  let fetcher:typeof fetch;
  let plan:Tier1RequestPlan | null = null, evidence:Tier1OwnerEvidence | null = null;
  let instance:TextInstance | null = null, diagnostics:RawTextHttpDiagnosticHandle | null = null, memory:LinuxMemoryAdmission | null = null;
  let started = false, stopped = false, sendUsed = false, promise:Promise<Tier1Receipt> | null = null;
  let originMono = 0, lastMono = 0, lastWall = 0, sequence = 0;
  let choiceStarted:number | null = null;
  const controller = new AbortController();
  const state = { version:1 as const, kind:'TIER1_TEXT_DRIVER_OBSERVATION' as const, requestId:null as string|null, ownerRequestId:null as string|null,
    phase:'CREATED' as Tier1Receipt['phase'], verdict:'NOT_RUN' as Tier1Receipt['verdict'], code:null as string|null,
    deviceIdentity:'NOT_VERIFIED_BY_DRIVER' as const, backendEvidence:'NOT_VERIFIED' as const, externalEvidenceHashesMatched:false,
    sourceBytesMatched:false, declaredSource:null as Tier1Plan['source']|null, counts:{ E:0 as const,G:0 as 0|1|null,considerCalls:0,fetchDelegationsN:0,offers:0 as const },
    requestSha256:null as string|null,evidenceSha256:null as string|null,
    callsConsumed:{ before:null as number|null,after:null as number|null }, durableReservedForRequest:'UNKNOWN' as const,
    hostTerminal:null as Tier1Receipt['hostTerminal'], hostTerminalObservation:'NOT_OBSERVED' as 'NOT_OBSERVED' | 'OBSERVED',
    before:null as TextInstanceSnapshot|null, after:null as TextInstanceSnapshot|null, close:null as TextInstanceCloseReport|null,
    raw:null as Tier1Receipt['raw'], events:[] as Array<{ sequence:number; monotonicMs:number; kind:'STOP_APPLIED'|'FETCH_DELEGATED' }>,
    localStopApplied:false, remoteStopped:'UNKNOWN' as const, usageUnverified:true as const };
  const snapshot = ():Tier1Receipt => {
    if (diagnostics) state.raw = diagnostics.snapshot();
    if (instance) { try { state.after = instance.snapshot(); state.callsConsumed.after = state.after.live.callsConsumed; } catch { /* retain last observed snapshot */ } }
    // S is the same actual model-call boundary as N, never all consider() entries.
    const receipt = JSON.parse(JSON.stringify({ ...state,counts:{ ...state.counts,S:state.counts.fetchDelegationsN } })) as Tier1Receipt;
    if (Buffer.byteLength(JSON.stringify(receipt)) > TIER1_LIMITS.receiptBytes) fail('TIER1_RECEIPT_LIMIT');
    return freeze(receipt);
  };
  const observe = ():void => { dependencies.observe?.(snapshot()); };
  const stop = ():void => {
    if (stopped || state.phase === 'FINISHED') return; stopped = true; state.localStopApplied = true;
    state.events.push({ sequence:++sequence, monotonicMs:mono(), kind:'STOP_APPLIED' });
    controller.abort(); try { instance?.pause(); } catch { /* no replacement owner */ }
  };
  const current = (entry = false):void => {
    const at = wall(), elapsed = mono();
    if (!Number.isSafeInteger(at) || !Number.isFinite(elapsed) || elapsed < lastMono || at < lastWall) fail('TIER1_CLOCK');
    lastMono = elapsed; lastWall = at;
    if (stopped || !plan || !evidence || elapsed - originMono >= TIER1_LIMITS.stopAtMs) fail('TIER1_STOPPED');
    if (at < evidence.notBeforeMs || at >= evidence.expiresAtMs || evidence.observedAtMs > at
      || at - evidence.observedAtMs >= TIER1_LIMITS.evidenceAgeMs
      || (entry && evidence.expiresAtMs - at < TIER1_LIMITS.requestMs)) fail('TIER1_EVIDENCE_EXPIRED');
    let routeBytes:Buffer | undefined;
    for (const proof of evidence.proofs) {
      const bytes = proofBytes(proof.path, proof.sha256, input.sourceRoot);
      if (proof.kind === 'generation-route') routeBytes = bytes;
    }
    proofBytes(evidence.generationFence.path,evidence.generationFence.sha256,input.sourceRoot);
    if (plan.version === 2) ownerProof(declarations,plan,routeBytes!,at);
    generationCertificate();
    if (process.memoryUsage().rss > plan.runtime.maxRssBytes) fail('TIER1_RESOURCE_LIMIT');
    const checkedWall = wall(), checkedMono = mono();
    if (!Number.isSafeInteger(checkedWall) || !Number.isFinite(checkedMono) || checkedWall < at || checkedMono < elapsed) fail('TIER1_CLOCK');
    lastWall = checkedWall; lastMono = checkedMono;
    if (stopped || checkedMono - originMono >= TIER1_LIMITS.stopAtMs || checkedWall >= evidence.expiresAtMs
      || checkedWall - evidence.observedAtMs >= TIER1_LIMITS.evidenceAgeMs) fail('TIER1_EVIDENCE_EXPIRED');
    if (plan.version === 2) ownerProof(declarations,plan,routeBytes!,checkedWall);
    state.externalEvidenceHashesMatched = true;
  };
  const generationCertificate = ():string => {
    if (!plan) fail('TIER1_GENERATION_TLS');
    const path = privatePath(plan.model.generationTls.certificatePath,input.sourceRoot), stat = lstatSync(path);
    if (!stat.isFile() || stat.size === 0 || stat.size > 16_384) fail('TIER1_GENERATION_TLS');
    const pem = readFileSync(path,'utf8'); tier1GenerationCertificate(pem,plan.model.generationTls); return pem;
  };
  const choiceDeadline = ():void => {
    const at = processClock();
    if (choiceStarted === null || !Number.isFinite(choiceStarted) || !Number.isFinite(at)
      || at < choiceStarted || at - choiceStarted >= TIER1_LIMITS.choiceMs) {
      state.code = 'TIER1_CHOICE_DEADLINE'; fail(state.code);
    }
  };
  const run = async ():Promise<Tier1Receipt> => {
    let timer:ReturnType<typeof setTimeout> | undefined;
    try {
      originMono = lastMono = mono(); lastWall = wall();
      ({ plan, evidence } = parseTier1Input({ ...input,...declarations })); state.requestId = plan.requestId; state.ownerRequestId = plan.ownerRequestId; state.declaredSource = plan.source;
      state.requestSha256 = declarations.planSha256; state.evidenceSha256 = declarations.evidenceSha256;
      const certificate = new X509Certificate(input.material.tlsCertificate);
      if (sha(certificate.raw) !== plan.runtime.tlsCertificateSha256) fail('TIER1_TLS_BINDING');
      if (dependencies.sourceCheck) dependencies.sourceCheck(plan,input.sourceRoot);
      else if (sha(readFileSync(join(input.sourceRoot,'package-lock.json'))) !== plan.source.lockSha256
        || tier1CodeDigest(input.sourceRoot) !== plan.source.codeSha256) fail('TIER1_SOURCE_HASH');
      state.sourceBytesMatched = true; current(true); state.phase = 'ADMITTED'; observe();
      timer = setTimeout(stop,TIER1_LIMITS.stopAtMs - (mono() - originMono));
      memory = dependencies.memory ?? createLinuxMemoryAdmission({ minimumAvailableBytes:plan.runtime.minimumAvailableBytes, maxSampleAgeMs:plan.runtime.maxSampleAgeMs });
      fetcher = dependencies.fetch ?? createTier1GenerationTlsFetch({ endpoint:plan.model.endpoint,
        binding:plan.model.generationTls,certificatePem:generationCertificate(),
        beforeWrite:() => { current(); choiceDeadline(); } });
      const guardedFetch = ((url:Parameters<typeof fetch>[0], init?:Parameters<typeof fetch>[1]) => {
        if (sendUsed) fail('TIER1_SEND_CONSUMED'); sendUsed = true;
        current();
        if (String(url) !== new URL(plan!.model.endpoint).href || init?.method !== 'POST' || init.redirect !== 'error'
          || !(init.signal instanceof AbortSignal) || init.signal.aborted) fail('TIER1_SEND_BINDING');
        // Owner proof I/O runs after the host's one-use finalSend. Timers cannot
        // fire during that I/O: sample the very same passive clock the launcher
        // host uses, after all checks and without re-entering finalSend/reserve.
        choiceDeadline();
        state.counts.fetchDelegationsN++;
        state.events.push({ sequence:++sequence, monotonicMs:lastMono, kind:'FETCH_DELEGATED' });
        return fetcher(url,init);
      }) as typeof fetch;
      diagnostics = createRawTextHttpPortWithDiagnostics(httpConfig(plan), { fetch:guardedFetch,
        ...(input.material.apiKey === undefined ? {} : { apiKey:input.material.apiKey }) });
      const r = plan.runtime;
      const config:TextInstanceConfig = { mode:'create', authority:{ directory:join(r.directory,'authority'), authorityId:r.authorityId,custodyDomain:r.custodyDomain },
        vault:{ directory:join(r.directory,'vault'),vaultId:r.vaultId,identity:r.storageIdentity,storageDomain:r.storageDomain,keys:input.material.keys,maxCalls:1 },
        scope:{ identity:r.identity,scopeId:null },contact:{ publicOrigin:'https://localhost:' + r.tlsPort,sender:r.sender,channel:r.channel,routeLease:r.routeLease,takeInput:false },
        tls:{ key:input.material.tlsKey,cert:input.material.tlsCertificate,host:'127.0.0.1',port:r.tlsPort },
        quotation:{ namespace:r.namespace,speakerId:r.speakerId,permissions:{ admit:false,publishQuote:false,recall:false,correct:false,revoke:false } },
        choice:{ refs:[],disclosure:'NONE',timeoutMs:TIER1_LIMITS.choiceMs,hourly:1,daily:1 },raw:diagnostics.port,memory };
      state.phase = 'LAUNCHING'; state.counts.G = null; instance = await launchTextInstance(config); state.counts.G = 1;
      current(); state.before = instance.snapshot(); state.callsConsumed.before = state.before.live.callsConsumed;
      if (state.before.live.state !== 'AWAY' || state.before.live.callsConsumed !== 0 || state.before.live.actualPending) fail('TIER1_INITIAL_STATE');
      await pair(instance,r,input.material,controller.signal); current(); state.phase = 'PAIRED'; observe();
      const selection = instance.select({ goal:null,adoptedConclusion:null,openQuestion:null,nextStep:null });
      current(); state.phase = 'CHOOSING'; state.counts.considerCalls = 1; observe();
      // The launcher supplies no custom host clock. This one sample precedes
      // its original cycle start, so our send deadline cannot extend that cycle.
      choiceStarted = processClock();
      const result = await instance.consider({ requestId:plan.requestId,selection });
      state.hostTerminal = result.kind === 'DECIDED' ? { kind:result.kind,choice:result.choice,cycleId:result.cycleId }
        : { kind:result.kind,code:result.code,...('cycleId' in result ? { cycleId:result.cycleId } : {}) };
      state.hostTerminalObservation = 'OBSERVED'; observe(); current();
    } catch (error) {
      state.code = error instanceof Tier1Error ? error.code : 'TIER1_OPERATION_FAILED';
      state.verdict = state.counts.G === 0 ? 'NOT_RUN' : 'INCONCLUSIVE'; stop();
    } finally {
      if (timer) clearTimeout(timer);
      state.phase = 'CLOSING';
      if (instance) {
        try { state.close = await instance.close(); }
        catch { state.code ??= 'TIER1_CLOSE_FAILED'; }
        const until = Math.min(originMono + TIER1_LIMITS.requestMs,mono() + TIER1_LIMITS.settlementMs);
        while (mono() < until) {
          const observed = snapshot();
          if (observed.raw?.settled === true && observed.after?.live.actualPending === false) break;
          if (observed.raw === null && observed.after?.live.actualPending === false) break;
          await sleep(Math.min(50,Math.max(0,until - mono())));
        }
      }
      memory?.close(); snapshot();
      const end = state.hostTerminal, last = state.after?.live.lastCycle;
      if (!state.code && !stopped && end?.kind === 'DECIDED' && ['ENTER','REST'].includes(end.choice ?? '')
        && last?.mode === 'AWAY' && last.inputTaken === false && last.result.kind === 'DECIDED' && last.result.delivery === null
        && state.counts.G === 1 && state.counts.considerCalls === 1 && state.counts.fetchDelegationsN === 1
        && state.callsConsumed.before === 0 && state.callsConsumed.after === 1 && state.raw?.outcome === 'ACCEPTED'
        && state.raw.eofObserved && state.raw.settled && !state.raw.abortObserved && state.raw.cancelState === 'NOT_REQUESTED'
        && state.close !== null && state.after?.state === 'CLOSED' && !state.after.live.actualPending && !state.after.live.logicalPending) state.verdict = 'PASS';
      else if (end?.kind === 'UNKNOWN' && end.code === 'INVALID_DECISION') state.verdict = 'FAIL';
      else if (state.raw?.outcome === 'REJECTED' && state.raw.failureStage !== 'FETCH' && !state.raw.abortObserved) state.verdict = 'FAIL';
      else if (state.counts.G !== 0) state.verdict = 'INCONCLUSIVE';
      state.phase = 'FINISHED';
    }
    const receipt = snapshot(); dependencies.observe?.(receipt); return receipt;
  };
  return Object.freeze({ start():Promise<Tier1Receipt> { if (started) return promise!; started = true; promise = Promise.resolve().then(run); return promise; }, stop, snapshot });
}
