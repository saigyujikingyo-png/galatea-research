import test from 'node:test';
import assert from 'node:assert/strict';
import { ProductionStore } from '../src/corpus-production-store.ts';
import { QualityAuditStore } from '../src/corpus-qa-store.ts';
import { TeachingCycleStore } from '../src/teaching-cycle-store.ts';
import { formalFixture,syntheticFormalTransport } from './formal-teaching-fixture.ts';
import { runFormalTeachingCycle } from '../src/formal-teaching-runner.ts';
import { canonical,hash } from '../src/wf1-json.ts';
import { createArtifactBroker } from '../src/wf1-storage.ts';
import { productionArchiveCapability } from '../src/corpus-production-store.ts';
import { formalQaExportBuildDigest } from '../src/formal-qa-export-build.ts';
import { sealFormalQaArchive,openFormalQaMetadataArchive,openFormalQaBodyArchive,formalMetadataCapability,formalBodyCapability } from '../src/formal-qa-archive.ts';
import type { FormalQaArchiveAdmission,FormalQaArchiveReadGrant,FormalQaSealGrant } from '../src/formal-qa-archive.ts';
import { assembleFormalQaIndex } from '../src/formal-qa-index.ts';
import type { FormalQaScope } from '../src/formal-qa-index.ts';
import { createFormalMessagesSourcePort,formalMessagesCapability } from '../src/corpus-messages-host-adapter.ts';
import { exportMessages,verifyMessagesExport } from '../src/corpus-messages-export.ts';
import { MESSAGES_TOKENIZER_POLICY } from '../src/corpus-messages-tokenizer.ts';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import childProcess from 'node:child_process';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
const sha=(v:unknown)=>hash(canonical(v));
const python=process.env.CP0_TOKENIZER_PYTHON,assets=process.env.CPQ_TOKENIZER_ASSET_ROOT;
function profile(){const r=childProcess.spawnSync(python!,['-I','-B','-c','import platform; print(platform.python_version())'],{encoding:'utf8',windowsHide:true});assert.equal(r.status,0,r.stderr);return {...MESSAGES_TOKENIZER_POLICY,assetRoot:fs.realpathSync.native(assets!),runtime:{python:r.stdout.trim(),tokenizers:'0.23.3',jinja2:'3.1.6',markupsafe:'3.0.4'}};}

async function prepared(count=1,change?:(role:string,value:any,group:number)=>Response|void,configure?:(g:ReturnType<typeof formalFixture>['group'],i:number)=>void){
 let clock=Date.now();const fixtures:ReturnType<typeof formalFixture>[]=[],qas:ReturnType<ReturnType<typeof formalFixture>['openAudit']>[]=[],mocks:ReturnType<typeof syntheticFormalTransport>[]=[],sources:any[]=[];
 const scope:FormalQaScope={version:'FormalQaScope/0.1',scopeId:'synthetic-frozen-scope',lineageNamespace:'synthetic-shared-lineage',groups:[]};
 try{
  for(let i=0;i<count;i++){
   const f=formalFixture(undefined,'resume',g=>{g.groupId+='-'+i;g.cases.forEach(c=>{c.familyId+='-g'+i;c.roots=c.roots.map(r=>r+'-g'+i);});configure?.(g,i);},undefined,{suffix:'-g'+i,now:()=>clock});fixtures.push(f);
   // This independent scope is populated BEFORE that group's execution.
   scope.groups.push({jobId:f.production.spec.jobId,cycleId:f.cycle.spec.cycleId,productionSpecDigest:sha(f.production.spec),cycleSpecDigest:sha(f.cycle.spec),caseIds:f.group.cases.map(c=>c.caseId)});
  }
  for(const [i,f]of fixtures.entries()){
   const mock=syntheticFormalTransport((role,value)=>{if(role==='main')value.items.forEach((r:any)=>{r.prompt+=' group '+i;r.response+=' group '+i;});return change?.(role,value,i);});mocks.push(mock);
   await runFormalTeachingCycle({...f,transport:mock.transport});const q=f.openAudit();qas.push(q);sources.push({production:ProductionStore.prototype.openFormalArchiveSource.call(f.production),qa:QualityAuditStore.prototype.openFormalArchiveSource.call(q),cycle:TeachingCycleStore.prototype.openFormalArchiveSource.call(f.cycle)});
  }
  const first=fixtures[0]!,archiveId='synthetic-formal-archive',root=first.productionOptions.approvedTrainingRoot,metadata={approvedTrainingRoot:root,runtimeRoot:join(root,'archive-metadata'),key:Buffer.alloc(32,61)},body={approvedTrainingRoot:root,runtimeRoot:join(root,'archive-body'),key:Buffer.alloc(32,62)};
  fs.mkdirSync(metadata.runtimeRoot);fs.mkdirSync(body.runtimeRoot);let sealAllowed=true;const scopeDigest=sha(scope),sealGrant:FormalQaSealGrant={version:'FormalQaSealGrant/0.1',grantId:'synthetic-independent-seal',revision:1,scopeDigest,archiveId,purpose:'FORMAL_QA_ARCHIVE_SEAL',status:'ACTIVE',readAllowed:true,retainAllowed:true,validFrom:clock-1000,expiresAt:clock+3600000},sealOptions={scope,scopeDigest,archiveId,sources,metadata,body,now:()=>clock,authorizeSeal:()=>{if(!sealAllowed)throw new Error('SYNTHETIC seal revoked');return structuredClone(sealGrant);}},receipt=sealFormalQaArchive(sealOptions),readerBuildDigest=formalQaExportBuildDigest();
  const admission=(purpose:FormalQaArchiveReadGrant['purpose']):FormalQaArchiveAdmission=>({grants:fixtures.map((f,i)=>({version:'FormalQaArchiveReadGrant/0.1',grantId:'synthetic-'+purpose+'-'+i,revision:1,sourceJobId:f.production.spec.jobId,sourcePurposeDigest:f.production.spec.purposeDigest,descriptorDigest:receipt.descriptorDigest,scopeDigest,purpose,status:'ACTIVE',readAllowed:true,retainAllowed:true,validFrom:clock-1000,expiresAt:clock+7200000,parentGrantIds:[]})),parents:[]});
  const metadataAdmission=admission('METADATA_READ'),bodyAdmission=admission('BODY_EXPORT');
  const options={archiveId,scope,scopeDigest,receipt,descriptorDigest:receipt.descriptorDigest,readerBuildDigest,metadata,admission:()=>metadataAdmission,now:()=>clock};
  const open=()=>openFormalQaMetadataArchive(options),openBody=(m:ReturnType<typeof open>)=>openFormalQaBodyArchive({metadata:m,body,admission:()=>bodyAdmission,now:()=>clock});
  const close=()=>{qas.forEach(q=>q.close());fixtures.forEach(f=>f.close());};
  return {fixtures,qas,mocks,sources,scope,scopeDigest,receipt,metadata,body,metadataAdmission,bodyAdmission,options,open,openBody,sealOptions,revokeSeal:()=>{sealAllowed=false;},time:(t:number)=>{clock=t;},now:()=>clock,close};
 }catch(error){qas.forEach(q=>q.close());fixtures.forEach(f=>f.close());throw error;}
}

test('formal archive sources require real store identity, never receipt-shaped JSON',()=>{
  for(const constructor of [ProductionStore,QualityAuditStore,TeachingCycleStore]){
    const open=(constructor.prototype as any).openFormalArchiveSource;
    assert.equal(typeof open,'function','the formal QA endpoint has no durable archive source capability');
    assert.throws(()=>open.call({spec:{version:'CorpusProduction/0.3'},snapshot:()=>({status:'COMPLETED'}),check:()=>{}}));
  }
});

test('complete metadata preserves dispositions and can cold-open after sender shutdown without any body or original-file access',async()=>{
 const p=await prepared(1,(role,v)=>{if(role==='emotion')v.items.forEach((r:any,i:number)=>{r.disposition=['PASS','HOLD','REJECT','UNCERTAIN'][i];});});
 try{
  const m=p.open(),view=formalMetadataCapability(m).read();assert.deepEqual(view.index.rows.map(r=>r.qaDisposition),['PASS','HOLD','REJECT','UNCERTAIN']);
  for(const privateText of ['SYNTHETIC prompt','SYNTHETIC response','question','rubric','reasoning','SYNTHETIC opinion','approvedContext'])assert.ok(!canonical(view).includes(privateText));
  assert.throws(()=>formalMetadataCapability({...m}),{code:'FQA_METADATA_CAPABILITY'});assert.throws(()=>formalBodyCapability(m),{code:'FQA_BODY_CAPABILITY'});assert.throws(()=>productionArchiveCapability({...p.sources[0].production}),{code:'FQA_SOURCE_CAPABILITY'});m.close();
  p.qas[0]!.control('REVOKED');p.fixtures[0]!.production.control('REVOKED');p.fixtures[0]!.cycle.control('REVOKED');p.close();p.time(p.fixtures[0]!.production.spec.expiresAt+1000);
  const read=fs.readFileSync;let forbiddenReads=0;fs.readFileSync=((path:any,...args:any[])=>{if(typeof path==='string'&&[p.body.runtimeRoot,...Object.values(p.fixtures[0]!.roots)].some(root=>path.startsWith(root))){forbiddenReads++;throw new Error('SYNTHETIC body/source access unavailable');}return (read as any)(path,...args);}) as any;syncBuiltinESMExports();
  try{const cold=p.open();assert.equal(formalMetadataCapability(cold).read().index.rows.length,4);assert.equal(forbiddenReads,0);assert.throws(()=>createFormalMessagesSourcePort({metadata:cold,body:cold}),{code:'FQA_BODY_CAPABILITY'});cold.close();}finally{fs.readFileSync=read;syncBuiltinESMExports();}
  const fresh=p.open(),body=p.openBody(fresh),source=createFormalMessagesSourcePort({metadata:fresh,body});assert.equal(source.eligibleMetadata().length,1);assert.equal(source.readEligible(source.eligibleMetadata()[0]!.rowKey).prompt,'SYNTHETIC prompt 0 group 0');assert.equal(p.mocks[0]!.sends,4);source.close();body.close();fresh.close();
 }finally{p.close();}
});

test('full cross-job graph keeps a rejected root bridge and freezes duplicate representatives before PASS filtering',async()=>{
 const p=await prepared(3,(role,v,g)=>{if(role==='emotion'&&g===1)v.items[0].disposition='REJECT';if(role==='main'&&g===2){v.items[1].prompt='SYNTHETIC prompt 1 group 0';v.items[1].response='SYNTHETIC response 1 group 0';}},(g,i)=>{g.cases[0]!.roots=i===0?['bridge-a']:i===1?['bridge-a','bridge-c']:['bridge-c'];if(i===2)g.cases[0]!.split='dev';});
 try{const m=p.open(),v=formalMetadataCapability(m).read(),a=assembleFormalQaIndex(v.index,p.scope,p.scopeDigest);assert.equal(a.rows.length,12);assert.deepEqual([a.rows[0],a.rows[4],a.rows[8]].map(r=>[r!.splitHold,r!.eligibleForNextExport]),[[true,false],[true,false],[true,false]]);assert.equal(a.rows[4]!.qaDisposition,'REJECT');assert.equal(a.rows[9]!.duplicateOf,a.rows[1]!.caseKey);
  for(const cut of [v.index.rows.filter((_,i)=>i!==4),v.index.rows.slice(0,8),[...v.index.rows].reverse()])assert.throws(()=>assembleFormalQaIndex({...v.index,rows:cut},p.scope,p.scopeDigest));
  assert.throws(()=>sealFormalQaArchive({...p.sealOptions,sources:p.sources.slice(0,2)}));
  const body=p.openBody(m),source=createFormalMessagesSourcePort({metadata:m,body});assert.ok(!source.eligibleMetadata().some(r=>[a.rows[0]!.caseKey,a.rows[4]!.caseKey,a.rows[8]!.caseKey,a.rows[9]!.caseKey].includes(r.caseKey)));
  p.metadataAdmission.grants[1]!.readAllowed=false;assert.throws(()=>source.eligibleMetadata());p.metadataAdmission.grants[1]!.readAllowed=true;assert.throws(()=>source.check(),{code:'CME_CLOSED'});body.close();m.close();
 }finally{p.close();}
});

test('known terminal failed opinions remain complete non-PASS rows instead of disappearing',async()=>{
 const p=await prepared(1,role=>role==='chinese'?new Response('{}',{headers:{'content-type':'application/json'}}):undefined);
 try{const m=p.open(),v=formalMetadataCapability(m).read();assert.equal(v.index.rows.length,4);assert.ok(v.index.rows.every(r=>r.qaDisposition==='HOLD'&&r.roles[1]!.status==='FAILED'));const body=p.openBody(m),source=createFormalMessagesSourcePort({metadata:m,body});assert.equal(source.eligibleMetadata().length,0);source.close();body.close();m.close();}finally{p.close();}
});

test('grant replacement, expiry, clock rollback, Promise misuse and parent revocation permanently fence readers',async()=>{
 const p=await prepared();try{
  const original=structuredClone(p.metadataAdmission),time=p.now();
  for(const change of [()=>{p.metadataAdmission.grants[0]!.revision++;},()=>{p.metadataAdmission.grants[0]!.expiresAt=time;},()=>p.time(time-1),()=>{p.metadataAdmission.grants[0]!.status='REVOKED';}]){
   p.metadataAdmission.grants=structuredClone(original.grants);p.time(time);const m=p.open();change();assert.throws(()=>m.check());p.metadataAdmission.grants=structuredClone(original.grants);p.time(time);assert.throws(()=>m.check(),{code:'FQA_ARCHIVE_CLOSED'});
  }
  assert.throws(()=>openFormalQaMetadataArchive({...p.options,admission:(async()=>p.metadataAdmission) as any}));
  const parent:FormalQaArchiveReadGrant={...p.metadataAdmission.grants[0]!,grantId:'synthetic-parent',parentGrantIds:[]};p.metadataAdmission.parents=[parent];p.metadataAdmission.grants[0]!.parentGrantIds=[parent.grantId];const m=p.open();parent.status='REVOKED';assert.throws(()=>m.check());parent.status='ACTIVE';assert.throws(()=>m.check());
  parent.parentGrantIds=[p.metadataAdmission.grants[0]!.grantId];assert.throws(()=>p.open(),{code:'FQA_GRANT_CYCLE'});
 }finally{p.close();}
});

test('sealing cannot use copied capabilities, shadowed public source methods, missing QA, expired sources or a revoked write gate',async()=>{
 const p=await prepared();try{
  assert.throws(()=>sealFormalQaArchive({...p.sealOptions,sources:[{...p.sources[0],production:JSON.parse(JSON.stringify(p.sources[0].production))}]}),{code:'FQA_SOURCE_CAPABILITY'});
  for(const store of [p.fixtures[0]!.production,p.qas[0]!,p.fixtures[0]!.cycle]){(store as any).snapshot=()=>({status:'COMPLETED'});(store as any).check=()=>{};(store as any).read=()=>Buffer.from('{}');(store as any).port=()=>({read:()=>Buffer.from('{}')});}
  const second=sealFormalQaArchive(p.sealOptions);assert.notEqual(second.descriptorRef.id,p.receipt.descriptorRef.id);
  p.revokeSeal();assert.throws(()=>sealFormalQaArchive(p.sealOptions),/seal revoked/);
  p.time(p.fixtures[0]!.production.spec.expiresAt+1);assert.throws(()=>ProductionStore.prototype.openFormalArchiveSource.call(p.fixtures[0]!.production));
  const incomplete=formalFixture();try{assert.throws(()=>ProductionStore.prototype.openFormalArchiveSource.call(incomplete.production));assert.throws(()=>TeachingCycleStore.prototype.openFormalArchiveSource.call(incomplete.cycle));}finally{incomplete.close();}
 }finally{p.close();}
});

test('formal live-source identity and independently pinned scope/descriptor/build/key survive no JSON or hash substitution',async()=>{
 const p=await prepared();try{
  for(const options of [{...p.options,readerBuildDigest:hash('wrong reader')},{...p.options,descriptorDigest:hash('wrong descriptor')},{...p.options,scope:{...p.scope,groups:[]}},{...p.options,metadata:{...p.metadata,key:Buffer.alloc(32,9)}}])assert.throws(()=>openFormalQaMetadataArchive(options));
  const m=p.open(),v=formalMetadataCapability(m).read(),b=p.openBody(m),s=createFormalMessagesSourcePort({metadata:m,body:b});assert.throws(()=>formalMessagesCapability({...s}),{code:'CME_FORMAL_CAPABILITY'});assert.throws(()=>formalMessagesCapability(JSON.parse(JSON.stringify(s))),{code:'CME_FORMAL_CAPABILITY'});assert.throws(()=>formalBodyCapability({...b}),{code:'FQA_BODY_CAPABILITY'});s.close();assert.throws(()=>s.check());b.close();m.close();
  const port=createArtifactBroker(p.metadata.runtimeRoot,p.options.archiveId+':metadata',p.metadata.key).train;
  for(const change of ['head','build','omitted-case'] as const){const d=structuredClone(v.descriptor);if(change==='head')d.provenance[0]!.auditHead=hash('wrong head');else if(change==='build')d.provenance[0]!.producerBuildDigest=p.options.readerBuildDigest;else{const index={...v.index,rows:v.index.rows.slice(1)};d.indexRef=port.put('formal-qa-complete-index',canonical(index));d.indexDigest=sha(index);}const descriptorRef=port.put('formal-qa-descriptor',canonical(d));
   assert.throws(()=>openFormalQaMetadataArchive({...p.options,receipt:{...p.receipt,descriptorRef,descriptorDigest:sha(d)}}),{code:'FQA_RECEIPT'});
   assert.throws(()=>openFormalQaMetadataArchive({...p.options,receipt:{...p.receipt,descriptorRef}}),{code:'FQA_DESCRIPTOR'});
  }
  const current=p.open(),read=fs.readFileSync;fs.readFileSync=((path:any,...args:any[])=>{if(typeof path==='string'&&path.startsWith(p.metadata.runtimeRoot))throw new Error('SYNTHETIC read failure');return (read as any)(path,...args);}) as any;syncBuiltinESMExports();try{assert.throws(()=>current.check(),/read failure/);}finally{fs.readFileSync=read;syncBuiltinESMExports();}assert.throws(()=>current.check(),{code:'FQA_ARCHIVE_CLOSED'});
 }finally{p.close();}
});

test('separate archive keys and post-write/readback revocation prevent a successful seal',async()=>{
 const p=await prepared();try{
  assert.throws(()=>sealFormalQaArchive({...p.sealOptions,body:{...p.body,key:p.metadata.key}}),{code:'FQA_STORAGE_SEPARATION'});
  for(const window of ['body-write','descriptor-readback'] as const){
   const open=fs.openSync,write=fs.writeFileSync,read=fs.readFileSync,files=new Map<number,string>();let written=0,allowed=true,triggered=false;
   fs.openSync=((path:any,...args:any[])=>{const fd=(open as any)(path,...args);if(typeof path==='string'&&[p.metadata.runtimeRoot,p.body.runtimeRoot].some(root=>path.startsWith(root)))files.set(fd,path);return fd;}) as any;
   fs.writeFileSync=((fd:any,...args:any[])=>{const value=(write as any)(fd,...args);if(files.has(fd)){written++;if(window==='body-write'&&written===1){allowed=false;triggered=true;}}return value;}) as any;
   fs.readFileSync=((path:any,...args:any[])=>{const value=(read as any)(path,...args);if(window==='descriptor-readback'&&written===7&&typeof path==='string'&&path.startsWith(p.metadata.runtimeRoot)){p.sources[0].production.close();triggered=true;}return value;}) as any;syncBuiltinESMExports();
   try{assert.throws(()=>sealFormalQaArchive({...p.sealOptions,authorizeSeal:()=>{if(!allowed)throw new Error('SYNTHETIC seal write revoked');return p.sealOptions.authorizeSeal();}}));assert.equal(triggered,true);assert.ok(written>0);}finally{fs.openSync=open;fs.writeFileSync=write;fs.readFileSync=read;syncBuiltinESMExports();}
  }
  assert.equal(p.mocks[0]!.sends,4);
 }finally{p.close();}
});

test('the independent seal issuer rejects a self-rehashed subset even with the original legitimate gate and genuine sources',async()=>{
 const p=await prepared(2);try{const subset={...p.scope,groups:p.scope.groups.slice(0,1)};assert.throws(()=>sealFormalQaArchive({...p.sealOptions,scope:subset,scopeDigest:sha(subset),sources:p.sources.slice(0,1)}),{code:'FQA_SEAL_GRANT'});assert.equal(p.mocks.reduce((n,m)=>n+m.sends,0),8);
  for(const variant of ['Promise','void','expiry','replacement','clock'] as const){let calls=0;const issuer=p.sealOptions.authorizeSeal;const authorizeSeal=()=>{calls++;const g=issuer();if(variant==='Promise')return Promise.resolve(g) as any;if(variant==='void')return undefined as any;if(variant==='expiry')g.expiresAt=p.now();if(variant==='replacement'&&calls>1)g.revision++;return g;};let ticks=0;assert.throws(()=>sealFormalQaArchive({...p.sealOptions,authorizeSeal,now:()=>p.now()-(variant==='clock'?ticks++:0)}));}}finally{p.close();}
});

test('final admission and nested gates cannot return metadata, body or a seal receipt after expiry, rollback or close',async()=>{
 const p=await prepared();try{
  for(const kind of ['metadata','body'] as const)for(const transition of ['expiry','rollback','close'] as const){
   let clock=p.now(),calls=0,trigger=Infinity,handle:ReturnType<typeof p.open>|undefined;const a=kind==='metadata'?p.metadataAdmission:p.bodyAdmission,expiry=Math.min(...[...a.grants,...a.parents].map(g=>g.expiresAt));
   const admission=()=>{calls++;if(calls===trigger){if(transition==='expiry')clock=expiry;else if(transition==='rollback')clock--;else handle!.close();}return a;};
   const metadata=kind==='metadata'?openFormalQaMetadataArchive({...p.options,admission,now:()=>clock}):p.open(),meta=formalMetadataCapability(metadata),key=meta.read().index.rows[0]!.caseKey;
   handle=kind==='metadata'?metadata:openFormalQaBodyArchive({metadata,body:p.body,admission,now:()=>clock});
   const read=kind==='metadata'?()=>formalMetadataCapability(handle!).read():()=>formalBodyCapability(handle!).read(key);
   calls=0;read();trigger=calls;calls=0;clock=transition==='expiry'?expiry-1:p.now();assert.throws(read);assert.equal(calls,trigger);clock=p.now();assert.throws(()=>handle!.check(),{code:'FQA_ARCHIVE_CLOSED'});metadata.close();handle.close();
  }
  let calls=0,trigger=Infinity,clock=p.now();const issuer=p.sealOptions.authorizeSeal,expiry=issuer().expiresAt,authorizeSeal=()=>{calls++;const g=issuer();if(calls===trigger)clock=expiry;return g;},options={...p.sealOptions,authorizeSeal,now:()=>clock};
  sealFormalQaArchive(options);trigger=calls;calls=0;clock=expiry-1;assert.throws(()=>sealFormalQaArchive(options),{code:'FQA_SEAL_GRANT'});assert.equal(calls,trigger);assert.equal(p.mocks[0]!.sends,4);
 }finally{p.close();}
});

test('formal archive exports through the real messages tokenizer and verifies in a fresh process after original expiry',{skip:!python||!assets},async()=>{
 const long=JSON.parse(fs.readFileSync(new URL('./fixtures/corpus-messages-parity-cases.jsonl',import.meta.url),'utf8').trimEnd().split('\n')[6]!);
 const p=await prepared(1,(role,v)=>{if(role==='main'){v.items[3].prompt=long.messages[0].content;v.items[3].response=long.messages[1].content;}});try{
  p.close();p.time(p.fixtures[0]!.production.spec.expiresAt+1000);const m=p.open(),b=p.openBody(m),s=createFormalMessagesSourcePort({metadata:m,body:b});const root=join(p.metadata.approvedTrainingRoot,'messages-output');fs.mkdirSync(root);const output=createArtifactBroker(root,'synthetic-formal-messages',Buffer.alloc(32,63)).train,tokenizer=profile();
  assert.throws(()=>exportMessages({source:{...s},output,profile:tokenizer,pythonPath:python!,exportId:'synthetic-forged',receiverMaxSequenceTokens:2048}),{code:'CME_FORMAL_CAPABILITY'});
  const receipt=exportMessages({source:s,output,profile:tokenizer,pythonPath:python!,exportId:'synthetic-formal-messages',receiverMaxSequenceTokens:2048});assert.equal(receipt.version,'CorpusMessagesExportReceipt/0.2');assert.equal(receipt.train.rows,3);assert.equal(receipt.dev.rows,0);assert.equal(receipt.excluded.dev,1);assert.ok(receipt.train.lossTokens>0);assert.equal(receipt.trainingReady,false);assert.equal(receipt.actualTrainerParity,'NOT_RUN');
  assert.equal(JSON.parse(output.read(receipt.manifestRef).toString()).sourceBinding.version,'MessagesLiveSource/0.2');
  const fixture=join(p.fixtures[0]!.base,'formal-archive-cold.json');fs.writeFileSync(fixture,canonical({archiveId:p.options.archiveId,scope:p.scope,scopeDigest:p.scopeDigest,receipt:p.receipt,descriptorDigest:p.receipt.descriptorDigest,readerBuildDigest:p.options.readerBuildDigest,metadata:{approvedTrainingRoot:p.metadata.approvedTrainingRoot,runtimeRoot:p.metadata.runtimeRoot},body:{approvedTrainingRoot:p.body.approvedTrainingRoot,runtimeRoot:p.body.runtimeRoot},metadataAdmission:p.metadataAdmission,bodyAdmission:p.bodyAdmission,now:p.now(),outputRoot:root,exportReceipt:receipt,profile:tokenizer,python}));
  s.close();b.close();m.close();const child=childProcess.spawnSync(process.execPath,[fileURLToPath(new URL('./fixtures/formal-qa-export-cold.ts',import.meta.url)),fixture],{encoding:'utf8',windowsHide:true,timeout:600000});assert.equal(child.status,0,JSON.stringify({errorCode:(child.error as NodeJS.ErrnoException|undefined)?.code??null,status:child.status,signal:child.signal}));assert.deepEqual(JSON.parse(child.stdout),{rows:3,liveSenderRestored:false,trainingReady:false});assert.equal(p.mocks[0]!.sends,4);
  for(const window of ['tokenizer','artifact','manifest-readback'] as const){
   p.bodyAdmission.grants[0]!.readAllowed=true;const meta=p.open(),body=p.openBody(meta),source=createFormalMessagesSourcePort({metadata:meta,body}),spawn=childProcess.spawnSync;let triggered=false;
   const port={put:(kind:string,bytes:string|Uint8Array)=>{const ref=output.put(kind,bytes);if(window==='artifact'){p.bodyAdmission.grants[0]!.readAllowed=false;triggered=true;}return ref;},read:(ref:Parameters<typeof output.read>[0])=>{const bytes=output.read(ref);if(window==='manifest-readback'&&ref.kind==='corpus-messages-manifest'){source.close();triggered=true;}return bytes;}};
   if(window==='tokenizer'){childProcess.spawnSync=((...args:any[])=>{const result=(spawn as any)(...args);p.bodyAdmission.grants[0]!.readAllowed=false;triggered=true;return result;}) as any;syncBuiltinESMExports();}
   try{assert.throws(()=>exportMessages({source,output:port,profile:tokenizer,pythonPath:python!,exportId:'synthetic-revoke-'+window,receiverMaxSequenceTokens:2048}));assert.equal(triggered,true);p.bodyAdmission.grants[0]!.readAllowed=true;assert.throws(()=>source.check(),{code:'CME_CLOSED'});}finally{childProcess.spawnSync=spawn;syncBuiltinESMExports();source.close();body.close();meta.close();}
  }
 }finally{p.close();}
});
