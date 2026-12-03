import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawn,spawnSync } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import { syncBuiltinESMExports } from 'node:module';
import { formalHostFixture,syntheticFormalTransport,sha } from './formal-host-fixture.mjs';
import { canonical,hash } from '../src/wf1-json.ts';
import { openFormalPlanAuthority,formalPlanCapability } from '../src/formal-teaching-plan.ts';
import { TeachingCycleStore } from '../src/teaching-cycle-store.ts';
import { ProductionStore } from '../src/corpus-production-store.ts';
import { validateCurriculumPlan,FORMAL_CYCLE_PROFILE } from '../src/teaching-cycle-types.ts';
import { initializeFormalHost,runFormalHostOnce,coldFormalHost,preflightFormalHost } from '../runtime/formal-teaching/bindings.mjs';
import { revokeFormalHost } from '../runtime/formal-teaching/revoke.mjs';
import { formalQaExportBuildDigest } from '../src/formal-qa-export-build.ts';
import { HostAuthority } from '../src/wf1-storage.ts';
import { exactOwner } from '../runtime/formal-teaching/process.mjs';
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));

// Test observation only; never a business lease or process-kill capability.
function ownedProcessAlive(owner,{platform=process.platform,readStat=file=>fs.readFileSync(file,'utf8'),probe=pid=>process.kill(pid,0),identity=exactOwner}={}){
 if(platform==='linux'){
  assert.match(owner.birthId,/^linux-start-\d+$/);let stat;try{stat=readStat('/proc/'+owner.pid+'/stat');}catch(error){if(['ENOENT','ESRCH'].includes(error.code))return false;throw error;}
  const end=stat.lastIndexOf(')'),fields=stat.slice(end+2).trim().split(/\s+/);assert.ok(stat.startsWith(owner.pid+' (')&&end>=0&&fields.length>=20&&/^[RSDTtWIPZXx]$/.test(fields[0])&&/^\d+$/.test(fields[19]),'unknown /proc process identity');
  return 'linux-start-'+fields[19]===owner.birthId&&!['Z','X','x'].includes(fields[0]);
 }
 try{probe(owner.pid);}catch(error){if(error.code==='ESRCH')return false;throw error;}
 try{return identity(owner.pid).birthId===owner.birthId;}catch(error){try{probe(owner.pid);}catch(after){if(after.code==='ESRCH')return false;throw after;}throw error;}
}

test('owned process observation distinguishes Linux zombie/dead/reused identity and unknown reads',()=>{
 const owner={pid:2468,birthId:'linux-start-4321'},stat=(state,birth='4321')=>{const fields=Array(20).fill('0');fields[0]=state;fields[19]=birth;return owner.pid+' (synthetic ) parent) '+fields.join(' ');};
 for(const [state,expected]of [['S',true],['R',true],['Z',false],['X',false],['x',false]]){let reads=0;assert.equal(ownedProcessAlive(owner,{platform:'linux',readStat:file=>{assert.equal(file,'/proc/2468/stat');reads++;return stat(state);},probe:()=>{throw Error('kill(0) is not Linux observation');}}),expected);assert.equal(reads,1);}
 assert.equal(ownedProcessAlive(owner,{platform:'linux',readStat:()=>stat('S','9999')}),false);
 assert.equal(ownedProcessAlive(owner,{platform:'linux',readStat:()=>{throw Object.assign(Error(),{code:'ENOENT'});}}),false);
 for(const code of ['EACCES','EPERM','EIO'])assert.throws(()=>ownedProcessAlive(owner,{platform:'linux',readStat:()=>{throw Object.assign(Error(),{code});}}),{code});
 for(const value of ['malformed',stat('?'),stat('S','unknown')])assert.throws(()=>ownedProcessAlive(owner,{platform:'linux',readStat:()=>value}));
 const windows={pid:2468,birthId:'windows-ticks-4321'};assert.equal(ownedProcessAlive(windows,{platform:'win32',probe:()=>{},identity:()=>({...windows,birthId:'windows-ticks-9999'})}),false);assert.throws(()=>ownedProcessAlive(windows,{platform:'win32',probe:()=>{},identity:()=>{throw Object.assign(Error(),{code:'EACCES'});}}),{code:'EACCES'});
});
test('formal /0.2 has independent immutable plan authority; old profile, copies, replacements and expiry cannot upgrade',()=>{
 const f=formalHostFixture(),old={...f.c.cycle.spec,version:'FormalTeachingCycle/0.1',profileDigest:FORMAL_CYCLE_PROFILE};assert.throws(()=>validateCurriculumPlan(f.c.plan,old));assert.throws(()=>validateCurriculumPlan({version:'TeachingCurriculumPlan/0.1',qualification:'SYNTHETIC_PLAN',children:f.c.plan.children},f.c.cycle.spec));
 assert.throws(()=>openFormalPlanAuthority({...f.planOptions,scopeDigest:hash('self-rehashed-smaller-scope')}),{code:'FTP_RECORD'});
 let clock=f.now;const a=openFormalPlanAuthority({...f.planOptions,now:()=>clock});assert.throws(()=>formalPlanCapability({...a}),{code:'FTP_CAPABILITY'});assert.throws(()=>formalPlanCapability(JSON.parse(JSON.stringify(a))),{code:'FTP_CAPABILITY'});
 assert.throws(()=>new TeachingCycleStore({approvedTrainingRoot:f.c.approvedTrainingRoot,...f.c.cycle,key:f.keys.cycle,mode:'create',admission:()=>({planDigest:f.c.cycle.spec.planDigest,sourceAllowed:true,retainAllowed:true}),formalPlanAuthority:{check(){}}}),{code:'FTP_CAPABILITY'});
 clock=f.c.plan.approval.expiresAt;assert.throws(()=>a.check());clock=f.now;assert.throws(()=>a.check(),{code:'FTP_CLOSED'});
 const b=openFormalPlanAuthority({...f.planOptions,now:()=>clock});const previous=fs.readFileSync(f.c.planControl.authorityPath);const r=read(f.c.planControl.authorityPath);r.rights.generate=false;fs.writeFileSync(f.c.planControl.authorityPath,canonical(r));assert.throws(()=>b.check());fs.writeFileSync(f.c.planControl.authorityPath,previous);assert.throws(()=>b.check(),{code:'FTP_CLOSED'});
});
test('current plan checks latch on callback-time expiry, rollback and nested authority operations',()=>{
 const f=formalHostFixture();let clock=f.now;const a=openFormalPlanAuthority({...f.planOptions,now:()=>clock}),cap=formalPlanCapability(a);assert.throws(()=>cap.authorize(()=>{clock=f.c.plan.approval.expiresAt;}));clock=f.now;assert.throws(()=>a.check(),{code:'FTP_CLOSED'});
 const b=openFormalPlanAuthority({...f.planOptions,now:()=>clock});assert.throws(()=>formalPlanCapability(b).authorize(()=>formalPlanCapability(b).authorize(()=>{})),{code:'FTP_REENTRY'});assert.throws(()=>b.check(),{code:'FTP_CLOSED'});
 const d=openFormalPlanAuthority({...f.planOptions,now:()=>clock});clock--;assert.throws(()=>d.check());
});
test('four-case host executes actual once/QA/seal and stops exact source heads before independent cold metadata',async()=>{
 const f=formalHostFixture(),mock=syntheticFormalTransport();assert.equal(preflightFormalHost(f.c).providerCalls,0);initializeFormalHost(f.c);assert.throws(()=>initializeFormalHost(f.c));
 const result=await runFormalHostOnce(f.c,f.material(),{transport:mock.transport});assert.equal(mock.sends,4);assert.deepEqual(result.transportLanes,['SYNTHETIC_FIXTURE']);assert.equal(result.planAdmission,'ROOT_APPROVED_FORMAL_PLAN');assert.equal(result.trainingReady,false);
 const custody=read(f.c.archive.receiptPath);assert.equal(sha(custody),result.custodyDigest);for(const n of ['cycle','production','qa']){const a=read(f.c[n].authorityPath);assert.equal(a.head,custody.heads[n]);assert.equal(a.status,'REVOKED');}
 await assert.rejects(runFormalHostOnce(f.c,f.material(),{transport:mock.transport}));assert.equal(mock.sends,4);
 f.write('metadata-grant.json',f.grant('METADATA_READ',result.descriptorDigest));const originalRead=fs.readFileSync,forbidden=[f.c.production.runtimeRoot,f.c.qa.runtimeRoot,f.c.cycle.runtimeRoot,f.c.archive.bodyRoot];let meta;fs.readFileSync=function(file,...args){if(forbidden.some(r=>String(file).startsWith(r)))throw new Error('SYNTHETIC source/body read forbidden');return originalRead.call(this,file,...args);};syncBuiltinESMExports();try{meta=coldFormalHost(f.c,{keys:{metadata:f.keys.metadata},credentials:null,custodyDigest:result.custodyDigest,readerBuildDigest:formalQaExportBuildDigest()},'metadata',{now:()=>f.now+3600001});}finally{fs.readFileSync=originalRead;syncBuiltinESMExports();}assert.equal(meta.rows.length,4);assert.ok(!canonical(meta).includes('SYNTHETIC response'));assert.throws(()=>coldFormalHost(f.c,{keys:{metadata:f.keys.metadata},credentials:null,custodyDigest:result.custodyDigest,readerBuildDigest:formalQaExportBuildDigest()},'cold-export'));
});
test('UNKNOWN is retained with launcher intent and never retried; revoke works after expired plan and missing tokenizer',async()=>{
 const f=formalHostFixture(),mock=syntheticFormalTransport(()=>{throw new Error('SYNTHETIC ambiguous native boundary');});initializeFormalHost(f.c);await assert.rejects(runFormalHostOnce(f.c,f.material(),{transport:mock.transport}));assert.equal(mock.sends,1);assert.ok(fs.existsSync(path.join(f.c.controlRoot,'run-once.intent.json')));await assert.rejects(runFormalHostOnce(f.c,f.material(),{transport:mock.transport}));assert.equal(mock.sends,1);
 fs.writeFileSync(f.c.planControl.recordPath,'INVALID-SYNTHETIC');const changed=structuredClone(f.c);changed.tokenizer.pythonPath='SYNTHETIC-MISSING';const result=revokeFormalHost(changed);assert.equal(result.providerCalls,0);assert.equal(read(f.c.cycle.authorityPath).status,'REVOKED');
});
test('revocation during the actual result boundary prevents source/QA/seal and cannot be restored by a public callback',async()=>{
 const f=formalHostFixture(),mock=syntheticFormalTransport(()=>{const a=read(f.c.planControl.authorityPath);a.status='REVOKED';a.revision++;fs.writeFileSync(f.c.planControl.authorityPath,canonical(a));});initializeFormalHost(f.c);await assert.rejects(runFormalHostOnce(f.c,f.material(),{transport:mock.transport}));assert.equal(mock.sends,1);assert.equal(fs.existsSync(f.c.archive.receiptPath),false);assert.equal(fs.existsSync(path.join(f.c.qa.runtimeRoot,'corpus-qa.sqlite')),false);await assert.rejects(runFormalHostOnce(f.c,f.material(),{transport:mock.transport}));assert.equal(mock.sends,1);
});
test('private cycle plan gate cannot be shadowed and captures immutable spec before caller mutation',()=>{
 const f=formalHostFixture();initializeFormalHost(f.c);const admission=openFormalPlanAuthority(f.planOptions),cycle=new TeachingCycleStore({approvedTrainingRoot:f.c.approvedTrainingRoot,...f.c.cycle,key:f.keys.cycle,mode:'create',formalPlanAuthority:admission,admission:()=>({planDigest:f.c.cycle.spec.planDigest,sourceAllowed:true,retainAllowed:true})});
 try{cycle.initialize(f.c.plan);assert.throws(()=>{cycle.spec={...cycle.spec,version:'TeachingCycle/0.1'};});cycle.check=()=>{};cycle.checkFormalProfile=()=>{};const current=read(f.c.planControl.authorityPath);current.rights.generate=false;fs.writeFileSync(f.c.planControl.authorityPath,canonical(current));assert.throws(()=>TeachingCycleStore.prototype.formalExecutionBinding.call(cycle,'formal-child'));assert.throws(()=>cycle.apply('STAGE',{childId:'formal-child',expected:'PENDING',stage:'PRODUCTION',selectionRef:null,auditSpecDigest:null,indexRef:null,descriptorRef:null,indexDigest:null,code:null}));}finally{cycle.close();admission.close();}
});
test('fresh controlled processes preflight and revoke use no secret material and report exact owned exit',()=>{
 const f=formalHostFixture(),pin=f.config(),launch=action=>spawnSync(process.execPath,[path.join(f.c.sourceRoot,'runtime/formal-teaching/launch.mjs')],{input:JSON.stringify({action,configPath:pin.path,configSha256:pin.sha256,keys:{},credentials:null,custodyDigest:null,readerBuildDigest:null,exportReceiptDigest:null}),encoding:'utf8',windowsHide:true,timeout:30000,maxBuffer:1048576});
 const p=launch('preflight');assert.equal(p.status,0,p.stdout+p.stderr);const r=JSON.parse(p.stdout);assert.equal(r.exactOwnedProcessExited,true);assert.equal(r.result.providerCalls,0);assert.equal(r.resourcesReclaimed,false);const q=launch('revoke');assert.equal(q.status,0,q.stdout+q.stderr);assert.equal(JSON.parse(q.stdout).result.providerCalls,0);
});
test('launcher death closes its exact owned worker without a business reclamation claim',async()=>{
 const f=formalHostFixture(),pin=f.config(),child=spawn(process.execPath,[path.join(f.c.sourceRoot,'runtime/formal-teaching/launch.mjs')],{stdio:['pipe','pipe','pipe'],windowsHide:true});let closed=false;child.on('close',()=>{closed=true;});child.on('error',()=>{closed=true;});child.stdout.resume();child.stderr.resume();child.stdin.end(JSON.stringify({action:'preflight',configPath:pin.path,configSha256:pin.sha256,keys:{},credentials:null,custodyDigest:null,readerBuildDigest:null,exportReceiptDigest:null}));
 try{let record;const deadline=Date.now()+15000;while(Date.now()<deadline&&!record){const name=fs.readdirSync(f.c.controlRoot).find(n=>n.startsWith('process-owner-'));if(name){try{record=read(path.join(f.c.controlRoot,name));}catch(error){if(!['EBUSY','EACCES'].includes(error.code)&&!(error instanceof SyntaxError))throw error;}}if(!record)await delay(10);}assert.ok(record,'owned worker identity was not durably recorded');assert.equal(record.configSha256,pin.sha256);assert.equal(record.launcher.pid,child.pid);process.kill(record.worker.pid,0);child.kill('SIGKILL');
  const end=Date.now()+10000;while(Date.now()<end&&(ownedProcessAlive(record.worker)||record.supervisor&&ownedProcessAlive(record.supervisor)))await delay(25);assert.equal(ownedProcessAlive(record.worker),false);if(record.supervisor)assert.equal(ownedProcessAlive(record.supervisor),false);assert.equal(fs.existsSync(f.c.archive.receiptPath),false);
 }finally{if(!closed)child.kill('SIGKILL');}
});
test('emergency revoke accepts the known paused revision without reading an expired plan or tokenizer',()=>{
 const f=formalHostFixture();initializeFormalHost(f.c);new HostAuthority(f.c.cycle.authorityPath,f.c.cycle.spec.cycleId).control('PAUSED');fs.writeFileSync(f.c.planControl.recordPath,'SYNTHETIC unavailable old approval');const original=Date.now;Date.now=()=>f.now+7200000;try{const result=revokeFormalHost(f.c);assert.equal(result.providerCalls,0);assert.equal(read(f.c.cycle.authorityPath).status,'REVOKED');assert.equal(read(f.c.cycle.authorityPath).revision,3);assert.deepEqual(revokeFormalHost(f.c),result);}finally{Date.now=original;}
});
test('process death after durable consume preserves the unresolved attempt and refuses a second launch',async()=>{
 const f=formalHostFixture();initializeFormalHost(f.c);const pin=f.config(),child=spawnSync(process.execPath,[path.join(f.c.sourceRoot,'test/fixtures/formal-host-crash.mjs'),pin.path],{encoding:'utf8',windowsHide:true,timeout:30000,maxBuffer:65536});assert.equal(child.status,23,child.stdout+child.stderr);const mock=syntheticFormalTransport();await assert.rejects(runFormalHostOnce(f.c,f.material(),{transport:mock.transport}));assert.equal(mock.sends,0);
 const store=new ProductionStore({approvedTrainingRoot:f.c.approvedTrainingRoot,...f.c.production,key:f.keys.production,mode:'inspect',admission:()=>read(f.c.admission.path)});try{const s=store.snapshot();assert.equal(s.attempts.length,1);assert.equal(s.attempts[0].settledAt,null);assert.equal(s.attempts[0].result,null);}finally{store.close();}assert.equal(fs.existsSync(f.c.archive.receiptPath),false);
});
test('real tokenizer cold export/verify and separately authorized JSONL handoff have no original sender dependencies',{skip:!process.env.CP0_TOKENIZER_PYTHON||!process.env.CPQ_TOKENIZER_ASSET_ROOT},async()=>{
 const f=formalHostFixture({realTokenizer:true}),mock=syntheticFormalTransport();initializeFormalHost(f.c);const sealed=await runFormalHostOnce(f.c,f.material(),{transport:mock.transport});f.write('metadata-grant.json',f.grant('METADATA_READ',sealed.descriptorDigest));f.write('body-grant.json',f.grant('BODY_EXPORT',sealed.descriptorDigest));
 for(const n of ['cycle','production','qa'])fs.renameSync(f.c[n].runtimeRoot,f.c[n].runtimeRoot+'-retained-unavailable');
 const pin=f.config(),payload={configPath:pin.path,configSha256:pin.sha256,keys:Object.fromEntries(['metadata','body','output'].map(n=>[n,f.keys[n].toString('base64')])),credentials:null,custodyDigest:sealed.custodyDigest,readerBuildDigest:formalQaExportBuildDigest(),exportReceiptDigest:null};
 const child=action=>spawnSync(process.execPath,[path.join(f.c.sourceRoot,'runtime/formal-teaching/launch.mjs')],{input:JSON.stringify({...payload,action}),encoding:'utf8',windowsHide:true,timeout:630000,maxBuffer:1048576});
 const exported=child('cold-export');assert.equal(exported.status,0,exported.stdout+exported.stderr);const result=JSON.parse(exported.stdout).result;assert.equal(result.receipt.train.rows,3);assert.equal(result.receipt.dev.rows,1);payload.exportReceiptDigest=result.receiptDigest;
 const verified=child('cold-verify');assert.equal(verified.status,0,verified.stdout+verified.stderr);assert.deepEqual(JSON.parse(verified.stdout).result.receipt,result.receipt);assert.equal(mock.sends,4);
 f.write('handoff-grant.json',{version:'FormalReceiverHandoff/0.1',grantId:'synthetic-receiver',revision:1,scopeDigest:f.c.scopeDigest,exportReceiptDigest:result.receiptDigest,destination:f.c.handoff.directory,status:'ACTIVE',readAllowed:true,handoffAllowed:true,validFrom:f.now-1000,expiresAt:f.now+7200000});const handed=child('handoff');assert.equal(handed.status,0,handed.stdout+handed.stderr);const report=JSON.parse(handed.stdout).result;assert.equal(report.receiverAccepted,false);assert.deepEqual(report.provenance.transportLanes,['SYNTHETIC_FIXTURE']);assert.equal(report.provenance.factualTruth,'UNKNOWN');for(const v of report.files){assert.equal(hash(fs.readFileSync(path.join(f.c.handoff.directory,v.name))),v.sha256);assert.equal(v.fullTokens,v.inputTokens+v.lossTokens);const manifestBytes=fs.readFileSync(path.join(f.c.handoff.directory,v.manifest.name)),manifest=JSON.parse(manifestBytes);assert.equal(hash(manifestBytes),v.manifest.sha256);assert.equal(manifest.version,'ReceiverPreflightManifest/0.1');assert.equal(manifest.rows.length,v.rows);assert.deepEqual(manifest.totals,{rows:v.rows,fullTokens:v.fullTokens,lossTokens:v.lossTokens});assert.equal(manifest.file.sha256,v.sha256);}assert.equal(report.trainingReady,false);
 const withdrawn=structuredClone(f.c);withdrawn.handoff={directory:path.join(f.c.approvedTrainingRoot,'host-handoff-withdrawn'),grantPath:path.join(f.c.controlRoot,'handoff-withdrawn.json')};fs.mkdirSync(withdrawn.handoff.directory);const grant={...read(f.c.handoff.grantPath),grantId:'synthetic-receiver-withdrawn',destination:withdrawn.handoff.directory};fs.writeFileSync(withdrawn.handoff.grantPath,canonical(grant),{flag:'wx'});
 const originalWrite=fs.writeFileSync;let revoked=false;fs.writeFileSync=function(file,...args){const value=originalWrite.call(this,file,...args);if(!revoked&&typeof file==='number'&&fs.existsSync(path.join(withdrawn.handoff.directory,'train.manifest.json'))){revoked=true;originalWrite.call(this,withdrawn.handoff.grantPath,canonical({...grant,status:'REVOKED',revision:2}));}return value;};syncBuiltinESMExports();
 try{assert.throws(()=>coldFormalHost(withdrawn,{keys:{metadata:f.keys.metadata,body:f.keys.body,output:f.keys.output},credentials:null,custodyDigest:sealed.custodyDigest,readerBuildDigest:formalQaExportBuildDigest(),exportReceiptDigest:result.receiptDigest},'handoff'),{code:'FPH_HANDOFF_GRANT'});}finally{fs.writeFileSync=originalWrite;syncBuiltinESMExports();}assert.equal(revoked,true);assert.equal(fs.existsSync(path.join(withdrawn.handoff.directory,'receipt.json')),false);assert.equal(fs.existsSync(path.join(withdrawn.handoff.directory,'dev.jsonl')),false);assert.equal(mock.sends,4);
});
test('native preflight probes only public offline tokenizer assets, never a teacher',{skip:!process.env.CP0_TOKENIZER_PYTHON||!process.env.CPQ_TOKENIZER_ASSET_ROOT},()=>{
 const f=formalHostFixture({realTokenizer:true});f.c.environment='NATIVE';const previous=globalThis.fetch;globalThis.fetch=()=>{throw new Error('No native request authorized');};try{const r=preflightFormalHost(f.c);assert.equal(r.tokenizerReadiness,'PUBLIC_OFFLINE_PROBE_VERIFIED');assert.equal(r.transportLane,'NOT_RUN');assert.equal(r.providerCalls,0);}finally{globalThis.fetch=previous;}
});
