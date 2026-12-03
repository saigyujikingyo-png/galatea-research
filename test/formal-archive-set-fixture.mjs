import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import childProcess from 'node:child_process';
import { syncBuiltinESMExports } from 'node:module';
import { formalFixture,syntheticFormalTransport } from './formal-teaching-fixture.ts';
import { runFormalTeachingCycle } from '../src/formal-teaching-runner.ts';
import { canonical,hash } from '../src/wf1-json.ts';
import { TEACHING_CYCLE_BUILD_FILES } from '../src/teaching-cycle-build.ts';
import { formalQaExportBuildDigest } from '../src/formal-qa-export-build.ts';
import { sealFormalQaArchive,openFormalQaMetadataArchive,openFormalQaBodyArchive } from '../src/formal-qa-archive.ts';
import { openFormalArchiveSetAuthority } from '../src/formal-qa-archive-set.ts';
import { createFormalArchiveSetMessagesSourcePort } from '../src/corpus-messages-host-adapter.ts';
import { MESSAGES_TOKENIZER_POLICY } from '../src/corpus-messages-tokenizer.ts';
import { HOST_ADDITIONAL_FILES } from '../runtime/formal-teaching/bindings.mjs';
export const sha=v=>hash(canonical(v));
export async function archiveSetFixture(count=3,{configure,change}={}){
 let clock=Date.now();const fixtures=[],qas=[],members=[],opened=[];
 for(let i=0;i<count;i++)fixtures.push(formalFixture(undefined,'resume',g=>{g.groupId+='-set'+i;for(const c of g.cases){c.familyId+='-set'+i;c.roots=c.roots.map(r=>r+'-set'+i);}configure?.(g,i);},undefined,{suffix:'-set'+i,now:()=>clock}));
 const first=fixtures[0],root=first.productionOptions.approvedTrainingRoot,control=path.join(first.base,'set-control');fs.mkdirSync(control);
 const write=(name,value)=>{const file=path.join(control,name);fs.writeFileSync(file,canonical(value));return file;};
 const scope={version:'FormalQaScope/0.1',scopeId:'synthetic-complete-set',lineageNamespace:'synthetic-set-lineage',groups:fixtures.map(f=>({jobId:f.production.spec.jobId,cycleId:f.cycle.spec.cycleId,productionSpecDigest:sha(f.production.spec),cycleSpecDigest:sha(f.cycle.spec),caseIds:f.group.cases.map(c=>c.caseId)}))};
 for(const [i,f]of fixtures.entries()){
  const mock=syntheticFormalTransport((role,v)=>{if(role==='main')v.items.forEach(r=>{r.prompt+=' set '+i;r.response+=' set '+i;});return change?.(role,v,i);});await runFormalTeachingCycle({...f,transport:mock.transport});const q=f.openAudit();qas.push(q);
  const memberScope={...scope,scopeId:'synthetic-member-'+i,groups:[scope.groups[i]]},scopeDigest=sha(memberScope),archiveId='synthetic-archive-'+i;
  const metadata={approvedTrainingRoot:root,runtimeRoot:path.join(root,'set-meta-'+i),key:Buffer.alloc(32,101+i*2)},body={approvedTrainingRoot:root,runtimeRoot:path.join(root,'set-body-'+i),key:Buffer.alloc(32,102+i*2)};fs.mkdirSync(metadata.runtimeRoot);fs.mkdirSync(body.runtimeRoot);
  const receipt=sealFormalQaArchive({scope:memberScope,scopeDigest,archiveId,sources:[{production:f.production.openFormalArchiveSource(),qa:q.openFormalArchiveSource(),cycle:f.cycle.openFormalArchiveSource()}],metadata,body,now:()=>clock,authorizeSeal:()=>({version:'FormalQaSealGrant/0.1',grantId:'synthetic-seal-'+i,revision:1,scopeDigest,archiveId,purpose:'FORMAL_QA_ARCHIVE_SEAL',status:'ACTIVE',readAllowed:true,retainAllowed:true,validFrom:clock-1000,expiresAt:clock+3600000})});
  const admission=purpose=>({grants:[{version:'FormalQaArchiveReadGrant/0.1',grantId:'synthetic-'+purpose+'-'+i,revision:1,sourceJobId:f.production.spec.jobId,sourcePurposeDigest:f.production.spec.purposeDigest,descriptorDigest:receipt.descriptorDigest,scopeDigest,purpose,status:'ACTIVE',readAllowed:true,retainAllowed:true,validFrom:clock-1000,expiresAt:clock+7200000,parentGrantIds:[]}],parents:[]});
  const metadataAdmission=admission('METADATA_READ'),bodyAdmission=admission('BODY_EXPORT'),custody={version:'SYNTHETIC_CUSTODY/0.1',scopeDigest,receipt};
  const config={archiveId,scope:memberScope,scopeDigest,controlRoot:control,archive:{metadataRoot:metadata.runtimeRoot,bodyRoot:body.runtimeRoot,metadataGrantPath:write('meta-grant-'+i+'.json',metadataAdmission),bodyGrantPath:write('body-grant-'+i+'.json',bodyAdmission),receiptPath:write('custody-'+i+'.json',custody)}};
  members.push({config,metadata,body,receipt,custody,metadataAdmission,bodyAdmission});
 }
 const set={version:'FormalQaArchiveSet/0.1',setId:'synthetic-root-set',lineageNamespace:scope.lineageNamespace,members:members.map(m=>({archiveId:m.config.archiveId,scopeDigest:m.config.scopeDigest,descriptorDigest:m.receipt.descriptorDigest,custodyDigest:sha(m.custody)}))};
 const record={version:'FormalQaArchiveSetRootApproval/0.1',qualification:'ROOT_APPROVED_FORMAL_ARCHIVE_SET',approvalId:'synthetic-set-approval',revision:1,runtimeId:'synthetic-set-runtime',archiveSet:set,archiveSetDigest:sha(set),scope,scopeDigest:sha(scope),exportId:'synthetic-set-export',validFrom:clock-1000,expiresAt:clock+3600000};
 const recordPath=write('set-root.json',record),recordDigest=hash(fs.readFileSync(recordPath)),grant={version:'FormalQaArchiveSetGrant/0.1',approvalId:record.approvalId,revision:record.revision,runtimeId:record.runtimeId,recordDigest,archiveSetDigest:record.archiveSetDigest,scopeDigest:record.scopeDigest,exportId:record.exportId,status:'ACTIVE',readAllowed:true,exportAllowed:true,validFrom:record.validFrom,expiresAt:record.expiresAt},authorityPath=write('set-current.json',grant),setControl={recordPath,recordDigest,authorityPath};
 const outputRoot=path.join(root,'set-output'),handoff=path.join(root,'set-handoff');fs.mkdirSync(outputRoot);fs.mkdirSync(handoff);const sourceRoot=path.resolve(fileURLToPath(new URL('..',import.meta.url))),profile={...MESSAGES_TOKENIZER_POLICY,assetRoot:path.join(first.base,'SYNTHETIC-NOT-OPENED'),runtime:{python:'3.12.1',tokenizers:'0.22.0',jinja2:'3.1.6',markupsafe:'3.0.3'}};
 const config={version:'FormalArchiveSetHost/0.1',environment:'SYNTHETIC_FIXTURE',sourceRoot,sourcePins:[...new Set([...TEACHING_CYCLE_BUILD_FILES,...HOST_ADDITIONAL_FILES])].sort().map(name=>({path:name,sha256:hash(fs.readFileSync(path.join(sourceRoot,name)))})),launcher:{nodePath:process.execPath,nodeSha256:hash(fs.readFileSync(process.execPath)),timeoutMs:600000},approvedTrainingRoot:root,controlRoot:control,setControl,scope,scopeDigest:sha(scope),members:members.map(m=>m.config),output:{runtimeRoot:outputRoot,exportId:record.exportId,receiptPath:path.join(control,'set-export-receipt.json')},tokenizer:{profile,pythonPath:process.execPath,runtimePins:[{path:process.execPath,sha256:hash(fs.readFileSync(process.execPath))}]},handoff:{directory:handoff,grantPath:path.join(control,'set-handoff-grant.json')}};
 const open=()=>{const authority=openFormalArchiveSetAuthority({...setControl,now:()=>clock}),inputs=members.map(m=>{const metadata=openFormalQaMetadataArchive({archiveId:m.config.archiveId,scope:m.config.scope,scopeDigest:m.config.scopeDigest,receipt:m.receipt,descriptorDigest:m.receipt.descriptorDigest,readerBuildDigest:formalQaExportBuildDigest(),metadata:m.metadata,admission:()=>m.metadataAdmission,now:()=>clock});const body=openFormalQaBodyArchive({metadata,body:m.body,admission:()=>m.bodyAdmission,now:()=>clock});return {metadata,body};});const source=createFormalArchiveSetMessagesSourcePort({authority,members:inputs});const close=()=>{source.close();inputs.forEach(m=>{m.body.close();m.metadata.close();});authority.close();};opened.push(close);return {authority,inputs,source,close};};
 const material=(action='cold-export')=>({keys:Object.fromEntries([...members.flatMap((m,i)=>action==='metadata'?[['metadata'+i,Buffer.from(m.metadata.key)]]:[['metadata'+i,Buffer.from(m.metadata.key)],['body'+i,Buffer.from(m.body.key)]]),...(action==='metadata'?[]:[['output',Buffer.alloc(32,190)]])]),credentials:null,readerBuildDigest:formalQaExportBuildDigest()});
 return {fixtures,members,record,grant,setControl,config,profile,write,open,material,time:t=>{clock=t;},now:()=>clock,close:()=>{opened.forEach(c=>c());qas.forEach(q=>q.close());fixtures.forEach(f=>f.close());}};
}
/** Synthetic protocol test only: no tokenizer runtime, model or network call. */
export function syntheticTokenizer(operation,after=()=>{}){
 const original=childProcess.spawnSync;childProcess.spawnSync=(exe,args,options)=>{
  if(args?.[0]!=='-I')return original(exe,args,options);const request=JSON.parse(options.input),ids=[31,32,11],labels=[-100,32,11],mask=[1,1,1];
  const result={version:'CorpusMessagesTokens/0.1',profileDigest:request.profileDigest,rows:request.rows.map(r=>({rowDigest:r.rowDigest,messagesDigest:sha(r.row),promptTokens:1,answerTokens:2,fullTokens:3,paddingTokens:0,chunks:[{inputIds:ids,labels,attentionMask:mask}],inputIdsDigest:sha(ids),labelsDigest:sha(labels),attentionMaskDigest:sha(mask)}))};after();return {status:0,signal:null,stdout:Buffer.from(canonical(result)),stderr:Buffer.alloc(0)};
 };syncBuiltinESMExports();try{return operation();}finally{childProcess.spawnSync=original;syncBuiltinESMExports();}
}
