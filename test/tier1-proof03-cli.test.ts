import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { X509Certificate } from 'node:crypto';
import { appendFileSync, chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync,
  realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath, pathToFileURL } from 'node:url';
import type { Tier1ProcessReceipt } from '../scripts/tier1-text-driver.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { tier1CodeDigest, TIER1_LIMITS } from '../src/tier1-text-driver.ts';
import type { Tier1OwnerEvidence, Tier1RequestPlan } from '../src/tier1-text-driver.ts';
import { TEXT_INSTANCE_MODEL_BASELINE } from '../src/text-instance-operator.ts';
import { ownerProofFixture, proofHash } from './fixtures/tier1-owner-proof-fixture.ts';
import { AUTHORITY, CERT, KEY, WHO, encodeKeys } from './fixtures/text-instance-launcher-child.ts';
import { TLS_A } from './fixtures/tier1-generation-tls-material.ts';

const sourceRoot = realpathSync(fileURLToPath(new URL('..',import.meta.url)));
const cli = join(sourceRoot,'scripts','tier1-text-driver.ts');
const observer = fileURLToPath(new URL('./fixtures/tier1-proof03-cli-observer.mjs',import.meta.url));
const providerNames = ['PROCESSWRAP','TCPWRAP','TCPSERVERWRAP','TCPCONNECTWRAP','TLSWRAP',
  'UDPWRAP','UDPSENDWRAP','JSUDPWRAP','QUIC_UDP','DNSCHANNEL','GETADDRINFOREQWRAP','GETNAMEINFOREQWRAP','QUERYWRAP'];
type Exit = { code:number|null; signal:string|null };
type Observation = {
  pid:number; ppid:number; role:'parent'|'owned-child'; nodeVersion:string;
  paths:{ temp:string; tmp:string; testRoot:string; observationDirectory:string };
  providers:Record<string,boolean>; status:string; complete:boolean; exitCode:number;
  counts:{ PROCESSWRAP:number; TCP:number; TLS:number; UDP:number; DNS:number };
};

function hasNoSyntheticMaterial(bytes:string, sensitive:readonly string[]):boolean {
  if (sensitive.some(value => bytes.includes(value) || bytes.includes(JSON.stringify(value).slice(1,-1)))) return false;
  let parsed:unknown;
  try { parsed = JSON.parse(bytes) as unknown; }
  catch { return true; } // Non-JSON stdio still receives both textual checks above.
  const pending:unknown[] = [parsed];
  while (pending.length > 0) {
    const value = pending.pop();
    if (typeof value === 'string') {
      if (sensitive.some(material => value.includes(material))) return false;
    } else if (value !== null && typeof value === 'object') {
      for (const nested of Object.values(value)) pending.push(nested);
    }
  }
  return true;
}

function fixture(label:string, version:1|2, watchdog:boolean, opaqueProof?:string) {
  assert.equal(process.versions.node,'24.16.0','Update the observer contract explicitly for another Node version');
  const explicitRoot = process.env.GALATEA_TEST_ROOT ?? process.env.GALATEA_SYNTHETIC_TEST_ROOT;
  const selectedRoot = explicitRoot ?? tmpdir();
  assert.ok(selectedRoot && isAbsolute(selectedRoot),'An absolute non-empty test or temporary root is required');
  const parentRoot = realpathSync(selectedRoot), part = relative(sourceRoot,parentRoot);
  assert.ok(!/onedrive/iu.test(parentRoot) && (part === '..' || part.startsWith('..'+sep) || isAbsolute(part)),
    'Synthetic runtime files must be outside the source tree and OneDrive');
  const runRoot = explicitRoot === undefined
    ? realpathSync(mkdtempSync(join(parentRoot,'proof03-cli-run-'))) : parentRoot;
  if (explicitRoot === undefined && process.platform !== 'win32') chmodSync(runRoot,0o700);
  const directory = realpathSync(mkdtempSync(join(runRoot,'proof03-cli-'+label+'-')));
  if (process.platform !== 'win32') chmodSync(directory,0o700);
  appendFileSync(join(runRoot,'fixtures-created.jsonl'),JSON.stringify(directory)+'\n',{ mode:0o600 });
  const proofDirectory = join(directory,'proofs'), observations = join(directory,'observations');
  mkdirSync(proofDirectory,{ mode:0o700 }); mkdirSync(observations,{ mode:0o700 });
  const put = (path:string, bytes:string):void => writeFileSync(path,bytes,{ flag:'wx',mode:0o600 });
  const base = ownerProofFixture(), at = Date.now(), second = Math.floor(at/1000)*1000;
  const certificatePath = join(proofDirectory,'generation-leaf.pem'); put(certificatePath,TLS_A.certificate);
  const common:Omit<Tier1RequestPlan,'version'> = { requestId:'synthetic-cli-'+label,ownerRequestId:'synthetic-cli-owner-'+label,
    source:{ ...base.plan.source,codeSha256:tier1CodeDigest(sourceRoot),lockSha256:proofHash(readFileSync(join(sourceRoot,'package-lock.json'))) },
    model:{ ...base.plan.model,repository:TEXT_INSTANCE_MODEL_BASELINE,adapter:'none' as const,storage:'nvfp4' as const,
      generationTls:{ ...base.plan.model.generationTls,certificatePath,tokenSha256:proofHash(TLS_A.token) } },
    runtime:{ directory,...AUTHORITY,vaultId:'synthetic-cli-vault',storageIdentity:'synthetic-cli-storage',
      storageDomain:'synthetic-cli-domain',identity:WHO,routeLease:'synthetic-cli-route',
      sender:{ id:'synthetic-sender',displayName:'Synthetic sender' },channel:{ id:'synthetic-channel',displayName:'Synthetic channel' },
      namespace:'synthetic-cli',speakerId:'synthetic-external',tlsPort:18444,
      tlsCertificateSha256:proofHash(new X509Certificate(CERT).raw),minimumAvailableBytes:1024,maxSampleAgeMs:1000,maxRssBytes:1 } };
  const plan:Tier1RequestPlan = version === 2 ? { ...common,version:2,
    ownerProof:{ kind:'galatea-tier1-owner-attestation/0.3',entrySha256:base.input().entrySha256 } }
    : { ...common,version:1 };
  base.proof.collected_at = new Date(second).toISOString().replace('.000Z','Z');
  base.proof.valid_until = new Date(second+600_000).toISOString().replace('.000Z','Z');
  base.proof.generation_fence.generationTls = { ...plan.model.generationTls } as typeof base.proof.generation_fence.generationTls;
  base.proof.resources.mem_watchdog_running = watchdog;
  const rawProof = opaqueProof ?? JSON.stringify(base.proof);
  const proofs = base.evidence.proofs.map(item => {
    const path = join(proofDirectory,item.kind+'.json');
    const bytes = item.kind === 'generation-route' ? rawProof : 'SYNTHETIC ONLY '+item.kind;
    put(path,bytes); return { kind:item.kind,path,sha256:proofHash(bytes) };
  });
  const fencePath = join(proofDirectory,'current-fence.txt'), fenceBytes = 'SYNTHETIC CURRENT'; put(fencePath,fenceBytes);
  const planJson = JSON.stringify(plan), planSha256 = proofHash(planJson);
  const evidence:Tier1OwnerEvidence = { version:1,ownerRequestId:plan.ownerRequestId,requestSha256:planSha256,
    observedAtMs:at,notBeforeMs:second,expiresAtMs:at+300_000,
    generationFence:{ path:fencePath,sha256:proofHash(fenceBytes) },proofs };
  const evidenceJson = JSON.stringify(evidence), evidenceSha256 = proofHash(evidenceJson);
  const requestPath = join(directory,'request.json'), evidencePath = join(directory,'evidence.json'), receiptPath = join(directory,'receipt.json');
  put(requestPath,planJson); put(evidencePath,evidenceJson);
  const encoded = encodeKeys(generateKeySet());
  // Only stdin carries material. Neither the fixture files nor observation logs contain it.
  const material = JSON.stringify({ tlsKey:KEY,tlsCertificate:CERT,...encoded,apiKey:TLS_A.token });
  const sensitive = [KEY,CERT,TLS_A.token,encoded.storageDEK,encoded.ingressKey,material];
  const noMaterial = (bytes:string):boolean => hasNoSyntheticMaterial(bytes,sensitive);
  const env:NodeJS.ProcessEnv = { ...process.env };
  // Sanitize only this new process environment; native fork inherits it unchanged.
  for (const name of Object.keys(env)) if (/^(?:TEMP|TMP|GALATEA_TEST_ROOT|GALATEA_TIER1_CLI_OBSERVATION_DIR|NODE_(?:OPTIONS|DEBUG|DEBUG_NATIVE|V8_COVERAGE|TEST_CONTEXT|CHANNEL_FD|CHANNEL_SERIALIZATION_MODE|INSPECT_RESUME_ON_START))$/iu.test(name)) delete env[name];
  Object.assign(env,{ TEMP:directory,TMP:directory,GALATEA_TEST_ROOT:directory,
    GALATEA_TIER1_CLI_OBSERVATION_DIR:observations,NODE_OPTIONS:'--import='+pathToFileURL(observer).href });
  let spawned = false;
  return { label,runRoot,directory,observations,receiptPath,plan,planSha256,evidenceSha256,rawProof,noMaterial,
    spawnOnce() {
      assert.equal(spawned,false,'A fixture may spawn its CLI only once'); spawned = true;
      const child = spawn(process.execPath,['--no-warnings',cli,'--request',requestPath,'--request-sha256',planSha256,
        '--evidence',evidencePath,'--evidence-sha256',evidenceSha256,'--receipt',receiptPath],
      { cwd:sourceRoot,env,windowsHide:true,stdio:['pipe','pipe','pipe'] });
      return { child,material };
    } };
}
type Fixture = ReturnType<typeof fixture>;
function log(f:Fixture, value:object):void {
  appendFileSync(join(f.runRoot,'native-cli-observations.jsonl'),JSON.stringify({ case:f.label,...value })+'\n',{ mode:0o600 });
}
function readJson<T>(f:Fixture, path:string):{ bytes:string; value:T } {
  const bytes = readFileSync(path,'utf8');
  assert.ok(f.noMaterial(bytes),'Material must not appear in observations or receipts');
  try { return { bytes,value:JSON.parse(bytes) as T }; }
  catch { throw new Error('CLI_OBSERVATION_INVALID_JSON'); }
}
async function runOnce(f:Fixture, expectFork:boolean):Promise<void> {
  assert.equal(existsSync(join(f.directory,'authority')),false); assert.equal(existsSync(join(f.directory,'vault')),false);
  const { child,material } = f.spawnOnce();
  const outer = { pid:child.pid ?? null,exit:null as Exit|null,close:null as Exit|null,
    timedOut:false,error:false,stdinError:false,stdoutBytes:0,stderrBytes:0,materialInOutput:false };
  let stdout = '', stderr = '';
  const capture = (kind:'stdout'|'stderr',chunk:Buffer):void => {
    outer[kind === 'stdout' ? 'stdoutBytes' : 'stderrBytes'] += chunk.length;
    if (!f.noMaterial(chunk.toString('utf8'))) outer.materialInOutput = true;
    if (kind === 'stdout' && Buffer.byteLength(stdout) < TIER1_LIMITS.stdioBytes) stdout += chunk.toString('utf8');
    if (kind === 'stderr' && Buffer.byteLength(stderr) < TIER1_LIMITS.stdioBytes) stderr += chunk.toString('utf8');
  };
  child.stdout.on('data',(chunk:Buffer) => capture('stdout',chunk));
  child.stderr.on('data',(chunk:Buffer) => capture('stderr',chunk));
  child.stdin.once('error',() => { outer.stdinError = true; });
  child.once('error',() => { outer.error = true; });
  child.once('exit',(code,signal) => { outer.exit = { code,signal }; });
  await new Promise<void>(resolveClosed => {
    const timer = setTimeout(() => {
      outer.timedOut = true;
      log(f,{ status:'UNKNOWN',reason:'CLI_TIMEOUT',outer });
      // Only the original owned handle; no process search, replay or fixture cleanup.
      try { child.kill(); } catch { outer.error = true; }
    },30_000);
    child.once('close',(code,signal) => { clearTimeout(timer); outer.close = { code,signal }; resolveClosed(); });
    child.stdin.end(material);
  });
  writeFileSync(join(f.directory,'outer.json'),JSON.stringify(outer)+'\n',{ flag:'wx',mode:0o600 });
  assert.equal(outer.timedOut,false,'Timeout remains UNKNOWN, never a passing negative test');
  assert.equal(outer.error,false); assert.equal(outer.stdinError,false); assert.equal(outer.materialInOutput,false);
  assert.ok(f.noMaterial(stdout) && f.noMaterial(stderr),'Material must not appear on stdio');
  assert.ok(outer.stdoutBytes <= TIER1_LIMITS.stdioBytes && outer.stderrBytes <= TIER1_LIMITS.stdioBytes);
  assert.deepEqual(outer.exit,{ code:2,signal:null }); assert.deepEqual(outer.close,{ code:2,signal:null });
  const files = readdirSync(f.observations).sort(), expectedProcesses = expectFork ? 2 : 1;
  const starts = files.filter(name => /^\d+\.started\.json$/u.test(name));
  const exits = files.filter(name => /^\d+\.exit\.json$/u.test(name));
  assert.equal(files.length,expectedProcesses*2); assert.equal(starts.length,expectedProcesses); assert.equal(exits.length,expectedProcesses);
  const records = exits.map(name => readJson<Observation>(f,join(f.observations,name)).value);
  for (const record of records) {
    assert.ok(Number.isSafeInteger(record.pid) && record.pid > 0); assert.ok(Number.isSafeInteger(record.ppid) && record.ppid > 0);
    const start = readJson<Record<string,unknown>>(f,join(f.observations,record.pid+'.started.json')).value;
    assert.equal(start.status,'STARTED'); assert.equal(start.pid,record.pid); assert.equal(start.ppid,record.ppid);
    assert.equal(start.role,record.role); assert.equal(record.complete,true); assert.equal(record.status,'COMPLETE');
    assert.equal(record.nodeVersion,'24.16.0'); assert.deepEqual(start.providers,record.providers);
    assert.deepEqual(Object.keys(record.providers).sort(),[...providerNames].sort());
    assert.ok(Object.values(record.providers).every(value => value === true),'Missing providers invalidate zero counts');
    assert.deepEqual(record.paths,{ temp:f.directory,tmp:f.directory,testRoot:f.directory,observationDirectory:f.observations });
    assert.deepEqual(start.paths,record.paths);
    assert.deepEqual(record.counts,{ PROCESSWRAP:record.role === 'parent' && expectFork ? 1 : 0,TCP:0,TLS:0,UDP:0,DNS:0 });
  }
  const parents = records.filter(record => record.role === 'parent'), children = records.filter(record => record.role === 'owned-child');
  assert.equal(parents.length,1); assert.equal(children.length,expectFork ? 1 : 0);
  assert.equal(parents[0]!.pid,outer.pid); assert.equal(parents[0]!.ppid,process.pid); assert.equal(parents[0]!.exitCode,2);
  let ipc:object|null = null;
  if (!expectFork) {
    assert.equal(existsSync(f.receiptPath),false); assert.ok(stdout === '','Parent parse refusal has no receipt announcement');
    assert.ok(stderr === 'TIER1_DRIVER_REFUSED\n','The unchanged CLI deliberately exposes only its fixed refusal code');
  } else {
    assert.equal(children[0]!.ppid,parents[0]!.pid); assert.notEqual(children[0]!.pid,parents[0]!.pid); assert.equal(children[0]!.exitCode,0);
    assert.ok(stderr === '','RSS refusal must not produce stderr');
    assert.ok(stdout === JSON.stringify({ kind:'TIER1_RECEIPT_WRITTEN',transport:'NOT_ACCEPTED',deviceIdentity:'NOT_VERIFIED_BY_DRIVER' })+'\n');
    const { bytes,value:report } = readJson<Tier1ProcessReceipt>(f,f.receiptPath);
    assert.ok(Buffer.byteLength(bytes) <= TIER1_LIMITS.receiptBytes);
    assert.equal(report.kind,'TIER1_OWNER_PROCESS_OBSERVATION'); assert.equal(report.code,null);
    assert.equal(report.ack,'ACCEPTED'); assert.equal(report.ackWait,'IN_TIME'); assert.equal(report.resultAtParent,'RECEIVED');
    assert.deepEqual(report.childExit,{ code:0,signal:null }); assert.deepEqual(report.childClose,{ code:0,signal:null });
    assert.equal(report.killRequested,false); assert.equal(report.stopMessageSent,false); assert.equal(report.parentStopRequestedAtMs,null);
    assert.equal(report.stdoutBytes,0); assert.equal(report.stderrBytes,0); assert.ok(report.receiptBytesReceived > 0);
    assert.equal(report.endCounts,'USE_FINAL_OBSERVATIONS_ONLY'); assert.equal(report.remoteStopped,'UNKNOWN');
    const final = report.final; assert.ok(final);
    assert.equal(final.phase,'FINISHED'); assert.equal(final.verdict,'NOT_RUN'); assert.equal(final.code,'TIER1_RESOURCE_LIMIT');
    assert.equal(final.sourceBytesMatched,true); assert.deepEqual(final.declaredSource,f.plan.source);
    assert.equal(final.requestSha256,f.planSha256); assert.equal(final.evidenceSha256,f.evidenceSha256);
    assert.equal(final.requestId,f.plan.requestId); assert.equal(final.ownerRequestId,f.plan.ownerRequestId);
    // RSS refuses before current() completes, so this flag must not be upgraded.
    assert.equal(final.externalEvidenceHashesMatched,false);
    assert.deepEqual(final.counts,{ E:0,G:0,S:0,considerCalls:0,fetchDelegationsN:0,offers:0 });
    assert.deepEqual(final.callsConsumed,{ before:null,after:null }); assert.equal(final.durableReservedForRequest,'UNKNOWN');
    assert.equal(final.remoteStopped,'UNKNOWN'); assert.equal(final.hostTerminalObservation,'NOT_OBSERVED');
    assert.equal(final.hostTerminal,null); assert.equal(final.before,null); assert.equal(final.after,null); assert.equal(final.close,null);
    assert.equal(final.raw,null); assert.equal(final.localStopApplied,true); assert.equal(final.events.length,1);
    const stop = final.events[0]!;
    assert.equal(stop.sequence,1); assert.equal(stop.kind,'STOP_APPLIED');
    assert.ok(Number.isFinite(stop.monotonicMs) && stop.monotonicMs >= 0);
    assert.equal(final.deviceIdentity,'NOT_VERIFIED_BY_DRIVER'); assert.equal(final.backendEvidence,'NOT_VERIFIED');
    assert.deepEqual(report.lastChildObservation,final);
    ipc = { ack:report.ack,ackWait:report.ackWait,resultAtParent:report.resultAtParent,code:report.code,
      childExit:report.childExit,childClose:report.childClose,remoteStopped:report.remoteStopped,
      final:{ verdict:final.verdict,code:final.code,sourceBytesMatched:final.sourceBytesMatched,
        externalEvidenceHashesMatched:final.externalEvidenceHashesMatched,counts:final.counts,callsConsumed:final.callsConsumed,
        durableReservedForRequest:final.durableReservedForRequest,remoteStopped:final.remoteStopped,
        localStopApplied:final.localStopApplied,eventKinds:final.events.map(event => event.kind) } };
  }
  // Filesystem absence is a separate assertion from the finite Node resource observation.
  assert.equal(existsSync(join(f.directory,'authority')),false); assert.equal(existsSync(join(f.directory,'vault')),false);
  log(f,{ status:'OBSERVED',outer,observations:records,ipc,authorityExists:false,vaultExists:false });
  // No cleanup here. The caller keeps failures and may clean registered successful
  // fixtures after process closure; the small run-level log survives that cleanup.
}

test('pure CLI material guard rejects raw, escaped and nested synthetic material',() => {
  const sensitive = [KEY,CERT];
  for (const value of sensitive) {
    assert.equal(hasNoSyntheticMaterial(value,sensitive),false);
    assert.equal(hasNoSyntheticMaterial('stdout: '+value,sensitive),false);
    assert.equal(hasNoSyntheticMaterial('incomplete JSON: '+JSON.stringify(value).slice(1,-1),sensitive),false);
    const nested = JSON.stringify({ observations:[null,{ values:[value] }] });
    assert.equal(hasNoSyntheticMaterial(nested,sensitive),false);
    // Alternate valid JSON escaping exercises decoded string traversal, rather
    // than only matching JSON.stringify's canonical textual representation.
    assert.equal(hasNoSyntheticMaterial(nested.replaceAll('-','\\u002d'),sensitive),false);
  }
  const clean = { verdict:'NOT_RUN',observations:[null,{ counts:[0,0],complete:true }] };
  assert.equal(hasNoSyntheticMaterial(JSON.stringify({ ...clean,tlsKey:KEY }),sensitive),false);
  assert.equal(hasNoSyntheticMaterial(JSON.stringify({ ...clean,tlsCertificate:CERT }),sensitive),false);
  assert.equal(hasNoSyntheticMaterial(JSON.stringify(clean),sensitive),true);
  assert.equal(hasNoSyntheticMaterial('TIER1_DRIVER_REFUSED\n',sensitive),true);
  assert.equal(hasNoSyntheticMaterial('{incomplete JSON',sensitive),true);
});

let rejectedRawProof:string|undefined;
test('native CLI explicit v2 watchdog refusal precedes any owned fork',{ timeout:75_000 },async () => {
  const f = fixture('bad-v2',2,false); rejectedRawProof = f.rawProof;
  await runOnce(f,false);
});
test('native CLI compatible v2 forks once and its child refuses at the original RSS gate',{ timeout:75_000 },async () => {
  await runOnce(fixture('valid-v2',2,true),true);
});
test('native CLI v1 keeps the same bad proof bytes opaque and forks once to the RSS gate',{ timeout:75_000 },async () => {
  assert.ok(rejectedRawProof,'The earlier case supplies immutable synthetic bytes, never a reused process or input');
  // Independent paths, inputs and one spawn. Only opaque bytes are copied: v1 uses
  // its own leaf path and does not interpret the v2 raw proof\'s embedded path.
  const f = fixture('legacy-v1',1,false,rejectedRawProof);
  assert.equal(f.rawProof,rejectedRawProof); assert.equal(Object.hasOwn(f.plan,'ownerProof'),false);
  await runOnce(f,true);
});
