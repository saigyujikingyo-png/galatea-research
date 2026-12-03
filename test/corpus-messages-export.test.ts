import test from 'node:test';
import assert from 'node:assert/strict';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { mkdirSync,readFileSync,realpathSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { randomUUID } from 'node:crypto';
import { canonical,hash } from '../src/wf1-json.ts';
import { createArtifactBroker } from '../src/wf1-storage.ts';
import { openQualityArchive } from '../src/corpus-qa-source.ts';
import { archiveCapability,openQualityIndexArchive,QA_INDEX_ARCHIVE_PROFILE_DIGEST,QA_INDEX_ARCHIVE_SCOPE } from '../src/corpus-qa-index-archive.ts';
import type { QaIndexArchiveAdmission,QaIndexArchiveDescriptor } from '../src/corpus-qa-index-archive.ts';
import { assembleScopedIndexes } from '../src/corpus-qa-index.ts';
import { QA_LEGACY_F1 } from '../src/corpus-qa-legacy-f1.ts';
import { exportQualityAudit,readQualityIndex } from '../src/corpus-qa-runner.ts';
import { createMessagesSourcePort } from '../src/corpus-messages-host-adapter.ts';
import type { MessagesEligibleRow,MessagesLiveSource,MessagesSourceApi } from '../src/corpus-messages-host-adapter.ts';
import type { ArtifactPort } from '../src/wf1-storage.ts';
import { exportMessages,verifyMessagesExport } from '../src/corpus-messages-export.ts';
import { MESSAGES_TOKENIZER_POLICY } from '../src/corpus-messages-tokenizer.ts';
import { qaFixture,qaMock,runQa } from './corpus-qa-fixture.ts';

const python=process.env.CP0_TOKENIZER_PYTHON,assets=process.env.CPQ_TOKENIZER_ASSET_ROOT;
const sourceApi={archiveCapability,assemble:assembleScopedIndexes,openQualityArchive};
const closure=hash('SYNTHETIC trusted host pin; not a deployment attestation');
let observedPython:string|undefined;
function profile(){
  if(!observedPython){const result=childProcess.spawnSync(python!,['-I','-B','-c','import platform; print(platform.python_version())'],{encoding:'utf8'});assert.equal(result.status,0);observedPython=result.stdout.trim();}
  return {...MESSAGES_TOKENIZER_POLICY,assetRoot:realpathSync.native(assets!),runtime:{python:observedPython,tokenizers:'0.23.3',jinja2:'3.1.6',markupsafe:'3.0.4'}};
}

async function prepared(options:{jobId?:string;reverseSplit?:boolean;reject?:boolean}={}){
  const f=await qaFixture(8,undefined,false,QA_LEGACY_F1.buildDigest,false,{...(options.jobId?{jobId:options.jobId}:{}),tokenizerAssetRoot:process.cwd(),...(options.reverseSplit?{configureRegistry:(r:import('../src/corpus-production-types.ts').ProductionRegistry)=>{for(const s of r.slots)s.split=s.split==='train'?'dev':'train';}}:{})});
  try{
    const mock=qaMock(f,options.reject?{reject:f.selection.entries[0]!.caseId}:{});await runQa(f,mock);exportQualityAudit(f.store,f.source);
    const state=f.store.snapshot()!,index=readQualityIndex(f.store,state.indexRef!);f.store.control('REVOKED');f.store.close();f.source.close();
    const authority=JSON.parse(readFileSync(f.storeOptions.authorityPath,'utf8')),ledger=join(f.storeOptions.runtimeRoot,'corpus-qa.sqlite'),db=new DatabaseSync(ledger,{readOnly:true});
    const sequence=Number(db.prepare('SELECT count(*) AS n FROM events').get()!.n);db.close();
    const readerBuildDigest=hash('SYNTHETIC current metadata reader'),descriptor:QaIndexArchiveDescriptor={version:'QaIndexArchiveDescriptor/0.1',legacyProfile:'QA_F1',readerBuildDigest,archiveProfileDigest:QA_INDEX_ARCHIVE_PROFILE_DIGEST,spec:f.spec,specDigest:hash(canonical(f.spec)),source:f.selection.source,ledgerRawDigest:hash(readFileSync(ledger)),authorityRawDigest:hash(readFileSync(f.storeOptions.authorityPath)),authorityRevision:authority.revision,authorityStatus:authority.status,committedHead:authority.head,committedSequence:sequence,coldReceiptRawDigest:hash('SYNTHETIC cold receipt'),indexDigest:hash(canonical(index)),indexRef:state.indexRef!,manifestRef:state.manifestRef!,selectionRef:state.selectionRef};
    const now=Date.now(),descriptorDigest=hash(canonical(descriptor)),admission:QaIndexArchiveAdmission={grant:{version:'QaIndexReadGrant/0.1',grantId:'synthetic-messages-index-grant',revision:1,descriptorDigest,purposeDigest:f.spec.purposeDigest,status:'ACTIVE',readAllowed:true,retainAllowed:true,validFrom:now-1000,expiresAt:now+3600000,scope:QA_INDEX_ARCHIVE_SCOPE},sourceJobId:f.selection.source.jobId,sourcePurposeDigest:f.selection.source.purposeDigest,parentGrantIds:f.selection.source.parentGrantIds,sourceAllowed:true,retainAllowed:true};
    const {selection:_selection,spec:_spec,...body}=f.archiveOptions;
    const open=()=>openQualityIndexArchive({...f.storeOptions,descriptor,descriptorDigest,readerBuildDigest,admission:()=>admission});
    return {f,index,descriptor,descriptorDigest,admission,body,open,mock};
  }catch(error){f.store.close();f.source.close();throw error;}
}
function live(p:Awaited<ReturnType<typeof prepared>>){const archive=p.open();try{return {archive,source:createMessagesSourcePort({sourceClosureDigest:closure,checkSourceClosure:()=>closure,sourceApi,inputs:[{archive,descriptorDigest:p.descriptorDigest,body:p.body}]})};}catch(error){archive.close();throw error;}}
function output(p:Awaited<ReturnType<typeof prepared>>,name:string){const root=join(p.f.old.options.approvedTrainingRoot,name);mkdirSync(root);return {root,port:createArtifactBroker(root,name,Buffer.alloc(32,29)).train};}

test('messages export uses real current body rights, immutable artifacts and fresh cold verification',{skip:!python||!assets},async()=>{
  const p=await prepared({reject:true}),first=live(p),destination=output(p,'messages-export');
  const frozen=[p.f.oldFileHashes.ledger,p.f.oldFileHashes.authority],sends=p.mock.sends;
  try{
    const metadata=first.source.eligibleMetadata();assert.equal(metadata.length,7);assert.ok(Object.isFrozen(metadata[0]));
    assert.throws(()=>{(metadata[0] as {split:string}).split='dev';});
    assert.throws(()=>first.source.readEligible(hash('not selected')),{code:'CME_NOT_ELIGIBLE'});
    const receipt=exportMessages({receiverMaxSequenceTokens:2048,exportId:'synthetic-singleturn',source:first.source,output:destination.port,profile:profile(),pythonPath:python!});
    assert.equal(receipt.train.rows+receipt.dev.rows,7);assert.ok(receipt.train.lossTokens>0);assert.equal(receipt.actualTrainerParity,'NOT_RUN');
    const manifest=JSON.parse(destination.port.read(receipt.manifestRef).toString('utf8'));
    for(const ref of manifest.batches){const batch=JSON.parse(destination.port.read(ref).toString('utf8'));for(const r of batch.rows){const lines=destination.port.read(r.jsonlRef).toString('utf8').trimEnd().split('\n'),line=JSON.parse(lines[r.line]!);assert.deepEqual(Object.keys(line),['messages']);assert.deepEqual(line.messages.map((m:any)=>m.role),['user','assistant']);assert.ok(line.messages.every((m:any)=>!Object.hasOwn(m,'reasoning')));}}
    first.source.close();first.archive.close();
    const cold=live(p),reopened=createArtifactBroker(destination.root,'messages-export',Buffer.alloc(32,29)).train,restoredReceipt=JSON.parse(canonical(receipt));
    try{assert.equal(canonical(verifyMessagesExport({receipt:restoredReceipt,source:cold.source,output:reopened,profile:profile(),pythonPath:python!})),canonical(restoredReceipt));p.f.admission.sourceAllowed=false;assert.throws(()=>verifyMessagesExport({receipt:restoredReceipt,source:cold.source,output:reopened,profile:profile(),pythonPath:python!}));
      p.f.admission.sourceAllowed=true;assert.throws(()=>cold.source.check(),{code:'CME_CLOSED'});assert.throws(()=>cold.source.readEligible(metadata[0]!.rowKey),{code:'CME_CLOSED'});
    }
    finally{cold.source.close();cold.archive.close();}
    assert.equal(p.mock.sends,sends);assert.deepEqual([hash(readFileSync(join(p.f.old.options.runtimeRoot,'corpus-production.sqlite'))),hash(readFileSync(p.f.old.options.authorityPath))],frozen);
  }finally{first.source.close();first.archive.close();}
});

test('RAM adapter failure latch preserves primary errors, closes owned readers and cannot revive after restoration',()=>{
  // Control-flow unit test only. These explicit synthetic callbacks are NOT
  // evidence for real archive registration, grants, custody or S4 composition.
  for(const fault of ['body-check','metadata-check','metadata-read','pin','body-read','body-binding'] as const){
    const pair={prompt:'SYNTHETIC question',response:'SYNTHETIC answer'},rowDigest=hash('synthetic row'),rowRef={synthetic:true};
    const selection={entries:[{caseId:'synthetic-case',unit:{unitId:'synthetic-unit',split:'train'},rowDigest,sourceRowRef:rowRef}]};
    const index={entries:[{unitId:'synthetic-unit',sourceJobId:'synthetic-job',rowDigest,rowRef,split:'train',exactDigest:hash(canonical(pair))}]};
    const descriptor={source:{jobId:'synthetic-job',buildDigest:closure,profileDigest:closure,tokenizerProfileDigest:closure},spec:{selectionDigest:hash(canonical(selection)),studentTargetDigest:closure,baselineDigest:closure,auditTargetBaselineDigest:closure,purposeDigest:closure,profileDigest:closure},indexDigest:hash(canonical(index))};
    const descriptorDigest=hash(canonical(descriptor)),view={descriptor,descriptorDigest,selection,index,eligibleRows:[{caseId:'synthetic-case'}]};
    let failed=false,closed=0,archiveClosed=0;const primary=Object.assign(new Error('SYNTHETIC foreign source denial'),{code:'SYNTHETIC_SOURCE_DENIED'});
    const archive={close(){archiveClosed++;}} as unknown as Parameters<typeof archiveCapability>[0];
    const sourceApi={archiveCapability:()=>({check(){if(failed&&fault==='metadata-check')throw primary;},read(){if(failed&&fault==='metadata-read')throw primary;return view;}}),
      assemble:()=>({rows:[{sourceJobId:'synthetic-job',unitId:'synthetic-unit',rowDigest,split:'train',eligibleForNextExport:true}]}),
      openQualityArchive:()=>({check(){if(failed&&fault==='body-check')throw primary;},read(){if(failed&&fault==='body-read')throw primary;return {rowDigest:failed&&fault==='body-binding'?hash('changed'):rowDigest,...pair};},close(){closed++;throw new Error('SYNTHETIC cleanup failure');}}),
    } as unknown as MessagesSourceApi;
    const source=createMessagesSourcePort({sourceClosureDigest:closure,checkSourceClosure:()=>failed&&fault==='pin'?hash('changed'):closure,sourceApi,inputs:[{archive,descriptorDigest,body:{approvedTrainingRoot:'synthetic',sourceRuntimeRoot:'synthetic',sourceAuthorityPath:'synthetic',sourceSpec:{} as never,key:Buffer.alloc(32,1),admission:()=>({} as never)}}]});
    const rowKey=source.eligibleMetadata()[0]!.rowKey;assert.deepEqual(source.readEligible(rowKey),{rowDigest,...pair});failed=true;
    const operation=()=>fault==='metadata-read'?source.eligibleMetadata():source.readEligible(rowKey);
    if(fault==='pin')assert.throws(operation,{code:'CME_SOURCE_PIN'});else if(fault==='body-binding')assert.throws(operation,{code:'CME_BODY_BINDING'});else assert.throws(operation,error=>error===primary);
    assert.equal(closed,1);assert.equal(archiveClosed,0);failed=false;
    assert.throws(()=>source.check(),{code:'CME_CLOSED'});assert.throws(()=>source.eligibleMetadata(),{code:'CME_CLOSED'});assert.throws(()=>source.readEligible(rowKey),{code:'CME_CLOSED'});source.close();assert.equal(closed,1);
  }
});

test('wrong source pin, unregistered archive and metadata-only input cannot open a body reader',async()=>{
  const p=await prepared(),archive=p.open();let opened=0;
  const api={...sourceApi,openQualityArchive:(o:Parameters<typeof openQualityArchive>[0])=>{opened++;return openQualityArchive(o);}};
  const input={archive,descriptorDigest:p.descriptorDigest,body:p.body},base={sourceClosureDigest:closure,checkSourceClosure:()=>closure,sourceApi:api,inputs:[input]};
  try{
    assert.throws(()=>createMessagesSourcePort({...base,checkSourceClosure:()=>hash('wrong')}),{code:'CME_SOURCE_PIN'});
    assert.throws(()=>createMessagesSourcePort({...base,inputs:[{...input,archive:{...archive}}]}),{code:'CQA_ARCHIVE_CAPABILITY'});
    assert.throws(()=>createMessagesSourcePort({...base,inputs:[{...input,body:undefined as never}]}));
    assert.equal(opened,0);
    assert.throws(()=>createMessagesSourcePort({...base,inputs:[{...input,descriptorDigest:hash('wrong selection')}]}),{code:'CME_BINDING'});assert.equal(opened,0);
    let currentPin=closure;const oldPort=createMessagesSourcePort({...base,checkSourceClosure:()=>currentPin});
    currentPin=hash('changed source');assert.throws(()=>oldPort.check(),{code:'CME_SOURCE_PIN'});currentPin=closure;assert.throws(()=>oldPort.check(),{code:'CME_CLOSED'});oldPort.close();
  }finally{archive.close();}
});

test('same-unit different-job indexes deduplicate before body export and cross-split families remain held',async()=>{
  const a=await prepared({jobId:'synthetic-messages-a'}),b=await prepared({jobId:'synthetic-messages-b'}),c=await prepared({jobId:'synthetic-messages-c',reverseSplit:true,reject:true});
  for(const group of [[a,b],[a,c]]){
    const archives=group.map(p=>p.open());let source:ReturnType<typeof createMessagesSourcePort>|undefined;
    try{source=createMessagesSourcePort({sourceClosureDigest:closure,checkSourceClosure:()=>closure,sourceApi,inputs:group.map((p,i)=>({archive:archives[i]!,descriptorDigest:p.descriptorDigest,body:p.body}))});
      const rows=source.eligibleMetadata();assert.equal(rows.length,group[1]===b?8:0);
      if(group[1]===b)assert.ok(rows.every(r=>r.sourceJobId==='synthetic-messages-a'));
    }finally{source?.close();archives.forEach(r=>r.close());}
  }
});

test('revocation after tokenizer return or during artifact write yields no consumable receipt',{skip:!python||!assets},async()=>{
  const p=await prepared(),currentProfile=profile();
  for(const at of ['tokenizer','write','manifest'] as const){
    p.f.admission.sourceAllowed=true;const handle=live(p),destination=output(p,'messages-revoke-'+at),oldSpawn=childProcess.spawnSync;let published=0;
    const port={read:destination.port.read,put:(kind:string,bytes:string|Uint8Array)=>{if(kind==='corpus-messages-manifest')published++;if(at==='write'||at==='manifest'&&kind==='corpus-messages-manifest')p.f.admission.sourceAllowed=false;return destination.port.put(kind,bytes);}};
    try{
      if(at==='tokenizer'){childProcess.spawnSync=((...args:any[])=>{const result=(oldSpawn as any)(...args);p.f.admission.sourceAllowed=false;return result;}) as typeof oldSpawn;syncBuiltinESMExports();}
      assert.throws(()=>exportMessages({receiverMaxSequenceTokens:2048,exportId:'revoked-'+at,source:handle.source,output:port,profile:currentProfile,pythonPath:python!}));assert.equal(published,at==='manifest'?1:0);
    }finally{childProcess.spawnSync=oldSpawn;syncBuiltinESMExports();handle.source.close();handle.archive.close();}
  }
});

test('RAM consumer-length contract excludes frozen case-7, rechecks exclusion on cold verification and reports empty train',{skip:!python||!assets},()=>{
  // This unit test is deliberately NOT source-authority/custody acceptance. It
  // isolates the 2048 receiver rule using public cases and the actual CPU worker.
  const cases=readFileSync(new URL('./fixtures/corpus-messages-parity-cases.jsonl',import.meta.url),'utf8').trimEnd().split('\n').map(line=>JSON.parse(line) as {id:string;messages:{role:string;content:string}[]});
  for(const onlyLong of [false,true]){
    const selected=onlyLong?[cases[6]!]:cases,payloads=new Map<string,{rowDigest:string;prompt:string;response:string}>();
    const rows:MessagesEligibleRow[]=selected.map((c,i)=>{const pair={prompt:c.messages[0]!.content,response:c.messages[1]!.content},binding={descriptorDigest:hash('synthetic descriptor'),sourceJobId:'synthetic-ram-job',unitId:c.id,caseId:c.id,selectionDigest:hash('synthetic selection'),indexDigest:hash('synthetic index'),rowDigest:hash(canonical(c)),exactDigest:hash(canonical(pair)),split:(onlyLong||i<4?'train':'dev') as 'train'|'dev'},rowKey=hash(canonical(binding));payloads.set(rowKey,{rowDigest:binding.rowDigest,...pair});return {rowKey,...binding};});
    let allowed=true;
    const source:MessagesLiveSource={binding:{version:'MessagesLiveSource/0.1',boundary:'TRUSTED_HOST_SOURCE_CLOSURE',sourceClosureDigest:closure,inputs:[]},check(){assert.ok(allowed,'synthetic grant withdrawn');},eligibleMetadata(){this.check();return rows;},readEligible(key){this.check();return payloads.get(key)!;},close(){allowed=false;}};
    const artifacts=new Map<string,Buffer>();
    const port:ArtifactPort={put(kind,value){const bytes=Buffer.from(value),ref={id:randomUUID(),kind,partition:'train' as const,bytes:bytes.length+28,digest:hash(bytes)};artifacts.set(ref.id,bytes);return ref;},read(ref){return Buffer.from(artifacts.get(ref.id)!);}};
    const receipt=exportMessages({exportId:onlyLong?'synthetic-all-excluded':'synthetic-mixed-length',receiverMaxSequenceTokens:2048,source,output:port,profile:profile(),pythonPath:python!});
    assert.equal(receipt.eligible.train+receipt.eligible.dev,selected.length);assert.equal(receipt.excluded.train+receipt.excluded.dev,1);assert.equal(receipt.train.rows+receipt.dev.rows,selected.length-1);
    assert.equal(receipt.eligible.train,receipt.train.rows+receipt.excluded.train);assert.equal(receipt.eligible.dev,receipt.dev.rows+receipt.excluded.dev);
    const manifest=JSON.parse(port.read(receipt.manifestRef).toString('utf8')),excluded=manifest.batches.flatMap((ref:any)=>JSON.parse(port.read(ref).toString('utf8')).excluded);
    assert.equal(excluded[0].metadata.unitId,'case-7');assert.equal(excluded[0].fullTokens,2761);assert.equal(excluded[0].reason,'EXCLUDED_TOO_LONG');
    if(onlyLong){assert.equal(receipt.train.rows,0);assert.equal(receipt.train.lossTokens,0);assert.equal(receipt.excluded.train,1);}
    const restoredReceipt=JSON.parse(canonical(receipt));
    assert.equal(canonical(verifyMessagesExport({receipt:restoredReceipt,source,output:port,profile:profile(),pythonPath:python!})),canonical(restoredReceipt));
    // A self-consistent rewritten receipt still cannot relabel an excluded row.
    const batchRef=manifest.batches.find((ref:any)=>JSON.parse(port.read(ref).toString('utf8')).excluded.length),batch=JSON.parse(port.read(batchRef).toString('utf8'));
    batch.excluded[0].fullTokens=2048;artifacts.set(batchRef.id,Buffer.from(canonical(batch)));
    assert.throws(()=>verifyMessagesExport({receipt:restoredReceipt,source,output:port,profile:profile(),pythonPath:python!}),{code:'CME_EXPORT_BINDING'});
    allowed=false;assert.throws(()=>verifyMessagesExport({receipt:restoredReceipt,source,output:port,profile:profile(),pythonPath:python!}));
  }
});
