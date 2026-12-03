import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { canonical,copyJson,digest,hash,id,integer,list,oneOf,parseJson,shape,stop } from '../../src/wf1-json.ts';
import { privateRoot,createArtifactBroker } from '../../src/wf1-storage.ts';
import { bindTrainingRoot } from '../../src/wf2-training-root.ts';
import { openFormalPlanAuthority,formalPlanCapability,validateFormalTeachingPlan } from '../../src/formal-teaching-plan.ts';
import { validateCycleSpec,validateCycleOwner,cycleAuditId } from '../../src/teaching-cycle-types.ts';
import { validateFormalProductionSpec,checkFormalAdmission,FORMAL_QA_PROFILE,freezeFormal } from '../../src/formal-teaching-types.ts';
import { TeachingCycleStore,cycleArchiveCapability } from '../../src/teaching-cycle-store.ts';
import { ProductionStore,productionArchiveCapability } from '../../src/corpus-production-store.ts';
import { QualityAuditStore,auditArchiveCapability } from '../../src/corpus-qa-store.ts';
import { runFormalTeachingCycle } from '../../src/formal-teaching-runner.ts';
import { FormalTeacherTransport } from '../../src/formal-teacher-transport.ts';
import { teachingCycleBuildDigest } from '../../src/teaching-cycle-build.ts';
import { formalQaExportBuildDigest } from '../../src/formal-qa-export-build.ts';
import { validateFormalQaScope,assembleFormalQaIndex } from '../../src/formal-qa-index.ts';
import { sealFormalQaArchive,openFormalQaMetadataArchive,openFormalQaBodyArchive,formalMetadataCapability } from '../../src/formal-qa-archive.ts';
import { openFormalArchiveSetAuthority,formalArchiveSetCapability } from '../../src/formal-qa-archive-set.ts';
import { createFormalMessagesSourcePort,createFormalArchiveSetMessagesSourcePort } from '../../src/corpus-messages-host-adapter.ts';
import { exportMessages,verifyMessagesExport } from '../../src/corpus-messages-export.ts';
import { validateMessagesTokenizerProfile,decodeMessagesRow,tokenizeMessagesBatch } from '../../src/corpus-messages-tokenizer.ts';
import { finalizeAuthority } from './revoke.mjs';
import { stableBytes,writeExclusive,verifyPins,exactOwner } from './process.mjs';
export const HOST_ADDITIONAL_FILES=["runtime/formal-teaching/launch.mjs","runtime/formal-teaching/supervisor.ps1","runtime/formal-teaching/bootstrap.mjs","runtime/formal-teaching/process.mjs","runtime/formal-teaching/revoke.mjs","runtime/formal-teaching/bindings.mjs","src/formal-qa-export-build.ts","src/formal-qa-archive.ts","src/formal-qa-archive-set.ts","src/formal-qa-index.ts","src/corpus-messages-host-adapter.ts","src/corpus-messages-export.ts","src/corpus-messages-tokenizer.ts","workers/corpus/messages-tokenizer.py"];
const sha=value=>hash(canonical(value)),same=(a,b)=>{if(canonical(a)!==canonical(b))stop('FPH_BINDING');};
const readJson=file=>parseJson(stableBytes(file,262144).toString('utf8'));
const pinned=(ref,max=4194304)=>{shape(ref,['path','sha256']);const bytes=stableBytes(ref.path,max);if(hash(bytes)!==ref.sha256)stop('FPH_PIN');return bytes;};
const pinnedJson=ref=>parseJson(pinned(ref).toString('utf8'));
const child=(root,file)=>{const r=path.relative(root,file);return !!r&&!path.isAbsolute(r)&&r!=='..'&&!r.startsWith('..'+path.sep);};
function newJson(file,value,check=()=>{}){check();writeExclusive(file,canonical(value));check();same(readJson(file),value);check();}
export function validateFormalHostConfig(input,{cold=false}={}){
 const c=shape(copyJson(input),['version','environment','sourceRoot','sourcePins','launcher','approvedTrainingRoot','controlRoot','plan','planControl','evidence','production','cycle','qa','admission','scope','scopeDigest','archiveId','archive','output','tokenizer','handoff']);
 if(c.version!=='FormalTeachingHost/0.1'||!['NATIVE','SYNTHETIC_FIXTURE'].includes(c.environment))stop('FPH_CONFIG');const p=validateFormalTeachingPlan(c.plan),ps=validateFormalProductionSpec(c.production.spec),cs=validateCycleSpec(c.cycle.spec);if(cs.version!=='FormalTeachingCycle/0.2'||cs.planDigest!==sha(p)||ps.buildDigest!==cs.buildDigest)stop('FPH_PLAN');
 same(p.children[0].productionSpecDigest,sha(ps));same([p.jobId,p.cycleId,p.groupId,p.contractDigest,p.purposeDigest,p.caseIds,p.accounts],[ps.jobId,cs.cycleId,ps.contract.groupId,ps.contractDigest,ps.purposeDigest,ps.contract.cases.map(v=>v.caseId),ps.accounts]);
 shape(c.planControl,['recordPath','recordDigest','authorityPath']);shape(c.evidence,['curriculum','source']);shape(c.production,['runtimeRoot','authorityPath','spec']);shape(c.cycle,['runtimeRoot','authorityPath','spec']);shape(c.qa,['runtimeRoot','authorityPath','auditId']);if(c.qa.auditId!==cycleAuditId(cs.cycleId,p.children[0].childId))stop('FPH_PLAN');
 const scope=validateFormalQaScope(c.scope,c.scopeDigest);same(scope.groups,[{jobId:ps.jobId,cycleId:cs.cycleId,productionSpecDigest:sha(ps),cycleSpecDigest:sha(cs),caseIds:p.caseIds}]);id(c.archiveId);
 shape(c.archive,['metadataRoot','bodyRoot','sealGrantPath','metadataGrantPath','bodyGrantPath','receiptPath']);shape(c.output,['runtimeRoot','exportId','receiptPath']);id(c.output.exportId);shape(c.tokenizer,['profile','pythonPath','runtimePins']);shape(c.launcher,['nodePath','nodeSha256','timeoutMs']);integer(c.launcher.timeoutMs,1000,86400000);shape(c.handoff,['directory','grantPath']);
 privateRoot(c.approvedTrainingRoot);privateRoot(c.controlRoot);if(child(c.approvedTrainingRoot,c.controlRoot)||child(c.controlRoot,c.approvedTrainingRoot)||c.approvedTrainingRoot===c.controlRoot)stop('FPH_CUSTODY');
 const roots=[c.production.runtimeRoot,c.cycle.runtimeRoot,c.qa.runtimeRoot,c.archive.metadataRoot,c.archive.bodyRoot,c.output.runtimeRoot],controls=[c.production.authorityPath,c.cycle.authorityPath,c.qa.authorityPath,c.planControl.recordPath,c.planControl.authorityPath,c.admission.path,...Object.values(c.evidence).map(v=>v.path),c.archive.sealGrantPath,c.archive.metadataGrantPath,c.archive.bodyGrantPath,c.archive.receiptPath,c.output.receiptPath,c.handoff.grantPath];
 for(const r of (cold?roots.slice(3):roots))bindTrainingRoot(c.approvedTrainingRoot,r);if(roots.some((r,i)=>roots.some((t,j)=>i!==j&&(r===t||child(r,t))))||controls.some(f=>!child(c.controlRoot,f))||new Set(controls.map(f=>path.resolve(f).toLowerCase())).size!==controls.length)stop('FPH_CUSTODY');
 if(!cold){same(bindTrainingRoot(c.approvedTrainingRoot,c.production.runtimeRoot).storageBindingDigest,ps.storageBindingDigest);same(bindTrainingRoot(c.approvedTrainingRoot,c.cycle.runtimeRoot).storageBindingDigest,cs.storageBindingDigest);}
 return freezeFormal(c);
}
export function verifyFormalHostSource(c){
 if(path.resolve(c.sourceRoot).toLowerCase()!==path.resolve(fileURLToPath(new URL('../..',import.meta.url))).toLowerCase())stop('FPH_SOURCE_ROOT');verifyPins(c);if(c.cycle.spec.buildDigest!==teachingCycleBuildDigest())stop('FPH_BUILD');
}
export function verifyFormalHostTokenizer(c){
 validateMessagesTokenizerProfile(c.tokenizer.profile);const pins=c.tokenizer.runtimePins;if(!Array.isArray(pins)||pins.length<1||pins.length>192||new Set(pins.map(v=>v.path)).size!==pins.length||!pins.some(v=>v.path===c.tokenizer.pythonPath))stop('FPH_TOKENIZER_PINS');for(const ref of pins)pinned(ref,200000000);if(c.environment==='NATIVE'){const row=decodeMessagesRow({messages:[{role:'user',content:'Public offline runtime check.'},{role:'assistant',content:'Checked.'}]});tokenizeMessagesBatch([{rowDigest:sha(row),row}],c.tokenizer.profile,c.tokenizer.pythonPath);for(const ref of pins)pinned(ref,200000000);}
}
function planAdmission(c,clock){
 const handle=openFormalPlanAuthority({plan:c.plan,...c.planControl,cycleSpecDigest:sha(c.cycle.spec),scopeDigest:c.scopeDigest,now:clock}),cap=formalPlanCapability(handle);
 const check=()=>{cap.check();if(hash(pinned(c.evidence.curriculum))!==c.plan.curriculumEvidenceDigest||hash(pinned(c.evidence.source))!==c.plan.sourceEvidenceDigest)stop('FPH_EVIDENCE');const admission=pinnedJson(c.admission);checkFormalAdmission(c.production.spec,admission);cap.check();return admission;};
 try{check();return {handle,cap,check};}catch(error){handle.close();throw error;}
}
export function preflightFormalHost(input,{now=Date.now}={}){const c=validateFormalHostConfig(input);verifyFormalHostSource(c);const p=planAdmission(c,now);try{verifyFormalHostTokenizer(c);p.check();return {version:'FormalHostPreflight/0.1',environment:c.environment,planAdmission:c.plan.qualification,tokenizerReadiness:c.environment==='NATIVE'?'PUBLIC_OFFLINE_PROBE_VERIFIED':'PINNED_INPUTS_ONLY',transportLane:'NOT_RUN',providerCalls:0,trainingReady:false};}finally{p.handle.close();}}
export function initializeFormalHost(input,{now=Date.now}={}){
 const c=validateFormalHostConfig(input);verifyFormalHostSource(c);const p=planAdmission(c,now);try{const jobs=[{...c.production,jobId:c.production.spec.jobId},{...c.cycle,jobId:c.cycle.spec.cycleId},{...c.qa,spec:c.production.spec,jobId:c.qa.auditId}];
 for(const j of jobs)if(fs.existsSync(j.authorityPath)||fs.readdirSync(j.runtimeRoot).length)stop('FPH_INITIALIZED');for(const r of [c.archive.metadataRoot,c.archive.bodyRoot,c.output.runtimeRoot])if(fs.readdirSync(r).length)stop('FPH_INITIALIZED');
 p.cap.authorize(()=>{for(const j of jobs)newJson(j.authorityPath,{schemaVersion:'wf1-host/1',campaignId:j.jobId,revision:j.spec.authorityRevision,runtimeId:j.spec.runtimeId,status:'ACTIVE',expiresAt:j.spec.expiresAt,head:null,rights:{seal:true,coordinate:true,generate:true,review:true,retain:true}},p.check);});return {version:'FormalHostInitialized/0.1',providerCalls:0,trainingReady:false};}finally{p.handle.close();}
}
function keySet(input,names){shape(input,names);const keys={};try{for(const n of names){const k=input[n];if(!(k instanceof Uint8Array)||k.length!==32)stop('FPH_KEY');keys[n]=Buffer.from(k);}if(new Set(Object.values(keys).map(k=>k.toString('hex'))).size!==names.length)stop('FPH_KEY_SEPARATION');return keys;}catch(error){Object.values(keys).forEach(k=>k.fill(0));throw error;}}
const destroy=keys=>Object.values(keys).forEach(k=>k.fill(0));
function credentials(c,input){shape(input,['formal.main','formal.emotion','formal.qwen.shared']);const result={};for(const [selector,provider,account]of [['formal.main','deepseek',c.plan.accounts.main],['formal.emotion','minimax',c.plan.accounts.emotion],['formal.qwen.shared','qwen',c.plan.accounts.dashscope]]){const v=shape(input[selector],['accountRef','key']);if(v.accountRef!==account||typeof v.key!=='string'||!v.key.length||v.key.length>4096)stop('FPH_CREDENTIAL_SELECTOR');result[provider]={accountRef:v.accountRef,key:v.key};}return result;}
/** One launcher intent, never a model settlement. There is no automatic resume. */
export async function runFormalHostOnce(input,material,{now=Date.now,transport:fixtureTransport,signal}={}){
 const c=validateFormalHostConfig(input);verifyFormalHostSource(c);let p,keys={},production,cycle,qa,transport,owner=freezeFormal(validateCycleOwner(material.owner));
 try{
  p=planAdmission(c,now);keys=keySet(material.keys,['cycle','production','qa','metadata','body','output']);
  same(owner.process,exactOwner(process.pid));if(owner.workers.length)stop('FPH_OWNER');p.check();verifyFormalHostTokenizer(c);const intent=path.join(c.controlRoot,'run-once.intent.json');p.cap.authorize(()=>newJson(intent,{version:'FormalHostLaunchIntent/0.1',configDigest:sha(c),scopeDigest:c.scopeDigest,owner,automaticRetry:false},p.check));
  if(fixtureTransport){if(c.environment!=='SYNTHETIC_FIXTURE'||material.credentials!==null)stop('FPH_FIXTURE');transport=fixtureTransport;}else{if(c.environment!=='NATIVE')stop('FPH_NATIVE_DISABLED');transport=new FormalTeacherTransport(credentials(c,material.credentials));}
  const options=(binding,key)=>({approvedTrainingRoot:c.approvedTrainingRoot,...binding,key,now});
  production=new ProductionStore({...options(c.production,keys.production),mode:'create',admission:p.check});cycle=new TeachingCycleStore({...options(c.cycle,keys.cycle),mode:'create',formalPlanAuthority:p.handle,admission:()=>{p.check();return {planDigest:c.cycle.spec.planDigest,sourceAllowed:true,retainAllowed:true};}});
  let qaSpec;const openAudit=()=>{p.check();if(!qaSpec){qaSpec={...c.production.spec,version:'CorpusQualityAudit/0.3',profileDigest:FORMAL_QA_PROFILE,auditId:c.qa.auditId,storageBindingDigest:bindTrainingRoot(c.approvedTrainingRoot,c.qa.runtimeRoot).storageBindingDigest,source:ProductionStore.prototype.formalSource.call(production).source};delete qaSpec.jobId;newJson(path.join(c.controlRoot,'qa-spec.json'),qaSpec,p.check);}return new QualityAuditStore({...options(c.qa,keys.qa),spec:qaSpec,mode:fs.existsSync(path.join(c.qa.runtimeRoot,'corpus-qa.sqlite'))?'inspect':'create',admission:p.check,source:production,sourceCheck:()=>{stop('FPH_LEGACY_SOURCE');}});};
  const verification=await runFormalTeachingCycle({cycle,production,plan:c.plan,owner,openAudit,transport,...(signal?{signal}:{})});p.check();qa=openAudit();
  const sources={production:ProductionStore.prototype.openFormalArchiveSource.call(production),qa:QualityAuditStore.prototype.openFormalArchiveSource.call(qa),cycle:TeachingCycleStore.prototype.openFormalArchiveSource.call(cycle)};
  const receipt=sealFormalQaArchive({scope:c.scope,scopeDigest:c.scopeDigest,archiveId:c.archiveId,sources:[sources],metadata:{approvedTrainingRoot:c.approvedTrainingRoot,runtimeRoot:c.archive.metadataRoot,key:keys.metadata},body:{approvedTrainingRoot:c.approvedTrainingRoot,runtimeRoot:c.archive.bodyRoot,key:keys.body},authorizeSeal:()=>{p.check();return readJson(c.archive.sealGrantPath);},now});p.check();
  const views={production:productionArchiveCapability(sources.production).read(),qa:auditArchiveCapability(sources.qa).read(),cycle:cycleArchiveCapability(sources.cycle).read()};
  const custody={version:'FormalHostArchiveCustody/0.1',scopeDigest:c.scopeDigest,receipt,producerBuildDigest:c.production.spec.buildDigest,planDigest:sha(c.plan),rootRecordDigest:c.planControl.recordDigest,cycleSpecDigest:sha(c.cycle.spec),heads:{production:views.production.head,qa:views.qa.head,cycle:views.cycle.head},transportLanes:verification.transportLanes};
  p.cap.authorize(()=>newJson(c.archive.receiptPath,custody,p.check));
  // Exact committed heads are captured before stopping original authorities.
  qa.close();qa=null;production.close();production=null;cycle.close();cycle=null;
  for(const [binding,jobId,head]of [[c.qa,c.qa.auditId,custody.heads.qa],[c.production,c.production.spec.jobId,custody.heads.production],[c.cycle,c.cycle.spec.cycleId,custody.heads.cycle]]){const spec=binding.spec??c.production.spec;finalizeAuthority(binding.authorityPath,{jobId,runtimeId:spec.runtimeId,revision:spec.authorityRevision,expiresAt:spec.expiresAt},head);}
  finalizeAuthority(c.planControl.authorityPath,{jobId:c.plan.approval.approvalId,runtimeId:c.plan.approval.runtimeId,revision:c.plan.approval.revision,expiresAt:c.plan.approval.expiresAt},c.planControl.recordDigest);
  return {version:'FormalHostSealed/0.1',environment:c.environment,planAdmission:c.plan.qualification,transportLanes:verification.transportLanes,custodyDigest:sha(custody),descriptorDigest:receipt.descriptorDigest,scopeDigest:c.scopeDigest,sourceAuthorities:'REVOKED_AT_EXACT_HEADS',export:'REQUIRES_INDEPENDENT_GRANTS',trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'};
 }finally{qa?.close();production?.close();cycle?.close();p?.handle.close();destroy(keys);material.credentials=null;transport=null;}
}
/** Cold custody deliberately has no plan/source admission or source-key input.
 * The caller independently pins the successful archive custody digest. */
export function coldFormalHost(input,material,action,{now=Date.now}={}){
 if(input?.version==='FormalArchiveSetHost/0.1')return coldFormalArchiveSetHost(input,material,action,{now});
 const c=validateFormalHostConfig(input,{cold:true});verifyPins(c);if(!['metadata','cold-export','cold-verify','handoff'].includes(action))stop('FPH_ACTION');const names=action==='metadata'?['metadata']:['metadata','body','output'],keys=keySet(material.keys,names);let metadata,body,source;
 try{
  if(material.credentials!==null)stop('FPH_COLD_CREDENTIALS');const custody=readJson(c.archive.receiptPath);if(sha(custody)!==material.custodyDigest||custody.scopeDigest!==c.scopeDigest||custody.cycleSpecDigest!==sha(c.cycle.spec)||custody.planDigest!==sha(c.plan)||custody.rootRecordDigest!==c.planControl.recordDigest)stop('FPH_CUSTODY_PIN');
  metadata=openFormalQaMetadataArchive({archiveId:c.archiveId,scope:c.scope,scopeDigest:c.scopeDigest,receipt:custody.receipt,descriptorDigest:custody.receipt.descriptorDigest,readerBuildDigest:material.readerBuildDigest,metadata:{approvedTrainingRoot:c.approvedTrainingRoot,runtimeRoot:c.archive.metadataRoot,key:keys.metadata},admission:()=>readJson(c.archive.metadataGrantPath),now});
  const view=formalMetadataCapability(metadata).read();if(action==='metadata')return {version:'FormalHostMetadata/0.1',rows:view.index.rows,provenance:view.descriptor.provenance,trainingReady:false};
  verifyFormalHostTokenizer(c);body=openFormalQaBodyArchive({metadata,body:{approvedTrainingRoot:c.approvedTrainingRoot,runtimeRoot:c.archive.bodyRoot,key:keys.body},admission:()=>readJson(c.archive.bodyGrantPath),now});source=createFormalMessagesSourcePort({metadata,body});
  const check=()=>{source.check();},output=createArtifactBroker(c.output.runtimeRoot,c.output.exportId,keys.output).train,options={source,output,profile:c.tokenizer.profile,pythonPath:c.tokenizer.pythonPath};let receipt;
  if(action==='cold-export'){if(fs.existsSync(c.output.receiptPath)||fs.readdirSync(c.output.runtimeRoot).length)stop('FPH_EXPORT_EXISTS');receipt=exportMessages({...options,exportId:c.output.exportId,receiverMaxSequenceTokens:2048});verifyMessagesExport({...options,receipt});newJson(c.output.receiptPath,receipt,check);}else{receipt=readJson(c.output.receiptPath);if(sha(receipt)!==material.exportReceiptDigest)stop('FPH_EXPORT_PIN');verifyMessagesExport({...options,receipt});}
  if(action==='handoff')return handoff(c,receipt,output,check,now,{archiveDescriptorDigest:view.descriptorDigest,sourceBindingDigest:receipt.sourceBindingDigest,producerBuildDigests:[...new Set(view.descriptor.provenance.map(p=>p.producerBuildDigest))],planDigest:c.cycle.spec.planDigest,rootRecordDigest:c.planControl.recordDigest,transportLanes:[...new Set(view.descriptor.provenance.flatMap(p=>p.transportLanes))],planAdmission:c.plan.qualification,factualTruth:'UNKNOWN'});
  check();return {version:'FormalHostExport/0.1',environment:c.environment,receipt,receiptDigest:sha(receipt),planAdmission:c.plan.qualification,transportLanes:custody.transportLanes,receiverTrainBatch:8,receiverBatchStatus:receipt.train.rows>=8?'BATCH_SUFFICIENT':'BATCH_INSUFFICIENT',trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'};
 }finally{source?.close();body?.close();metadata?.close();destroy(keys);}
}
/** Explicit cold-only config: member archives remain separate sealed stores. */
export function validateFormalArchiveSetHostConfig(input){
 const c=shape(copyJson(input),['version','environment','sourceRoot','sourcePins','launcher','approvedTrainingRoot','controlRoot','setControl','scope','scopeDigest','members','output','tokenizer','handoff']);
 if(c.version!=='FormalArchiveSetHost/0.1'||!['NATIVE','SYNTHETIC_FIXTURE'].includes(c.environment))stop('FPH_CONFIG');validateFormalQaScope(c.scope,c.scopeDigest);
 shape(c.setControl,['recordPath','recordDigest','authorityPath']);digest(c.setControl.recordDigest);shape(c.launcher,['nodePath','nodeSha256','timeoutMs']);integer(c.launcher.timeoutMs,1000,86400000);shape(c.output,['runtimeRoot','exportId','receiptPath']);id(c.output.exportId);shape(c.tokenizer,['profile','pythonPath','runtimePins']);shape(c.handoff,['directory','grantPath']);
 privateRoot(c.approvedTrainingRoot);privateRoot(c.controlRoot);const roots=[c.output.runtimeRoot],controls=[c.setControl.recordPath,c.setControl.authorityPath,c.output.receiptPath,c.handoff.grantPath];
 const controlRoots=[c.controlRoot];if(controls.some(f=>!child(c.controlRoot,f)))stop('FPH_CUSTODY');
 for(const m of list(c.members,8,1)){shape(m,['archiveId','scope','scopeDigest','controlRoot','archive']);id(m.archiveId);validateFormalQaScope(m.scope,m.scopeDigest);shape(m.archive,['metadataRoot','bodyRoot','metadataGrantPath','bodyGrantPath','receiptPath']);privateRoot(m.controlRoot);controlRoots.push(m.controlRoot);roots.push(m.archive.metadataRoot,m.archive.bodyRoot);const paths=[m.archive.metadataGrantPath,m.archive.bodyGrantPath,m.archive.receiptPath];if(paths.some(f=>!child(m.controlRoot,f)))stop('FPH_CUSTODY');controls.push(...paths);}
 for(const r of roots)bindTrainingRoot(c.approvedTrainingRoot,r);
 if(controlRoots.some(r=>r===c.approvedTrainingRoot||child(r,c.approvedTrainingRoot)||child(c.approvedTrainingRoot,r))||roots.some((r,i)=>roots.some((t,j)=>i!==j&&(r===t||child(r,t))))||new Set(controls.map(f=>path.resolve(f).toLowerCase())).size!==controls.length)stop('FPH_CUSTODY');
 same(c.members.flatMap(m=>m.scope.groups),c.scope.groups);if(c.members.some(m=>m.scope.lineageNamespace!==c.scope.lineageNamespace))stop('FPH_SET_SCOPE');return freezeFormal(c);
}
export function coldFormalArchiveSetHost(input,material,action,{now=Date.now}={}){
 const c=validateFormalArchiveSetHostConfig(input);verifyPins(c);if(!['metadata','cold-export','cold-verify','handoff'].includes(action))stop('FPH_ACTION');
 const names=c.members.flatMap((_,i)=>action==='metadata'?['metadata'+i]:['metadata'+i,'body'+i]);if(action!=='metadata')names.push('output');const keys=keySet(material.keys,names),metadata=[],bodies=[];let authority,source,closed=false;
 try{
  if(material.credentials!==null)stop('FPH_COLD_CREDENTIALS');authority=openFormalArchiveSetAuthority({...c.setControl,now});const cap=formalArchiveSetCapability(authority),record=cap.record;same(record.scope,c.scope);same(record.scopeDigest,c.scopeDigest);same(record.exportId,c.output.exportId);if(record.archiveSet.members.length!==c.members.length)stop('FPH_SET_MEMBERS');
  const custodyCheck=()=>{if(closed)stop('FPH_SET_CLOSED');try{cap.check();for(const [i,m]of c.members.entries()){cap.check();const custody=readJson(m.archive.receiptPath);cap.check();if(sha(custody)!==record.archiveSet.members[i].custodyDigest)stop('FPH_CUSTODY_PIN');}cap.check();}catch(error){closed=true;throw error;}};
  const check=()=>{if(closed)stop('FPH_SET_CLOSED');try{custodyCheck();if(source)source.check();else{for(const m of metadata){m.check();custodyCheck();}for(const b of bodies){b.check();custodyCheck();}}custodyCheck();}catch(error){closed=true;source?.close();throw error;}};
  for(const [i,m]of c.members.entries()){
   check();const member=record.archiveSet.members[i];same([m.archiveId,m.scopeDigest],[member.archiveId,member.scopeDigest]);const custody=readJson(m.archive.receiptPath);check();if(custody.scopeDigest!==m.scopeDigest||custody.receipt?.descriptorDigest!==member.descriptorDigest)stop('FPH_CUSTODY_PIN');
   const meta=openFormalQaMetadataArchive({archiveId:m.archiveId,scope:m.scope,scopeDigest:m.scopeDigest,receipt:custody.receipt,descriptorDigest:member.descriptorDigest,readerBuildDigest:material.readerBuildDigest,metadata:{approvedTrainingRoot:c.approvedTrainingRoot,runtimeRoot:m.archive.metadataRoot,key:keys['metadata'+i]},admission:()=>readJson(m.archive.metadataGrantPath),now});metadata.push(meta);check();
  }
  const views=metadata.map(m=>{check();const v=formalMetadataCapability(m).read();check();return v;});same(views.flatMap(v=>v.scope.groups),record.scope.groups);
  const provenance={archiveSetDigest:record.archiveSetDigest,rootRecordDigest:cap.recordDigest,scopeDigest:record.scopeDigest,setId:record.archiveSet.setId,members:views.map((v,i)=>({...record.archiveSet.members[i],indexDigest:v.descriptor.indexDigest,provenance:v.descriptor.provenance})),producerBuildDigests:[...new Set(views.flatMap(v=>v.descriptor.provenance.map(p=>p.producerBuildDigest)))],transportLanes:[...new Set(views.flatMap(v=>v.descriptor.provenance.flatMap(p=>p.transportLanes)))],planAdmission:record.qualification,factualTruth:'UNKNOWN'};
  if(action==='metadata'){check();const index={version:'FormalQaIndex/0.1',scopeDigest:record.scopeDigest,included:'ALL_FROZEN_REVIEW_CASES',rows:views.flatMap(v=>v.index.rows)},assembly=assembleFormalQaIndex(index,record.scope,record.scopeDigest);check();return {version:'FormalHostArchiveSetMetadata/0.1',rows:assembly.rows,indexDigest:sha(index),assemblyDigest:sha(assembly),provenance,trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'};}
  verifyFormalHostTokenizer(c);for(const [i,m]of c.members.entries()){check();bodies.push(openFormalQaBodyArchive({metadata:metadata[i],body:{approvedTrainingRoot:c.approvedTrainingRoot,runtimeRoot:m.archive.bodyRoot,key:keys['body'+i]},admission:()=>readJson(m.archive.bodyGrantPath),now}));check();}
  source=createFormalArchiveSetMessagesSourcePort({authority,members:metadata.map((m,i)=>({metadata:m,body:bodies[i]}))});check();
  const output=createArtifactBroker(c.output.runtimeRoot,c.output.exportId,keys.output).train,options={source,output,profile:c.tokenizer.profile,pythonPath:c.tokenizer.pythonPath};let receipt;
  if(action==='cold-export'){if(fs.existsSync(c.output.receiptPath)||fs.readdirSync(c.output.runtimeRoot).length)stop('FPH_EXPORT_EXISTS');receipt=exportMessages({...options,exportId:c.output.exportId,receiverMaxSequenceTokens:2048});check();verifyMessagesExport({...options,receipt});newJson(c.output.receiptPath,receipt,check);}else{check();receipt=readJson(c.output.receiptPath);check();if(sha(receipt)!==material.exportReceiptDigest)stop('FPH_EXPORT_PIN');verifyMessagesExport({...options,receipt});}
  const bound={...provenance,sourceBinding:source.binding,sourceBindingDigest:receipt.sourceBindingDigest};if(action==='handoff')return handoff(c,receipt,output,check,now,bound);
  check();return {version:'FormalHostArchiveSetExport/0.1',environment:c.environment,receipt,receiptDigest:sha(receipt),provenance:bound,receiverTrainBatch:8,receiverBatchStatus:receipt.train.rows>=8?'BATCH_SUFFICIENT':'BATCH_INSUFFICIENT',receiverAccepted:false,trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'};
 }finally{closed=true;source?.close();bodies.forEach(b=>b.close());metadata.forEach(m=>m.close());authority?.close();destroy(keys);}
}
/** Pure bounded row derivation. This returns offline measurement claims only;
 * it issues no source capability, permission, receipt or file write. */
export function deriveFormalReceiverRow(input,chunks,line){
 const r=shape(copyJson(input),['metadata','messagesDigest','promptTokens','answerTokens','fullTokens','paddingTokens','inputIdsDigest','labelsDigest','attentionMaskDigest','jsonlRef','line','tokenChunks']);
 if(typeof line!=='string'||canonical(decodeMessagesRow(parseJson(line)))!==line||hash(line)!==digest(r.messagesDigest))stop('FPH_RECEIVER_LINE');
 const prompt=integer(r.promptTokens,1),answer=integer(r.answerTokens,2),full=integer(r.fullTokens,3,2048),padding=integer(r.paddingTokens,0,2048-full);if(prompt+answer!==full)stop('FPH_RECEIVER_COUNTS');
 const ids=[],labels=[],mask=[];for(const value of list(chunks,8,1)){const c=shape(copyJson(value),['version','offset','inputIds','labels','attentionMask']);if(c.version!=='CorpusMessagesLabelChunk/0.1'||c.offset!==ids.length)stop('FPH_RECEIVER_CHUNK');const a=list(c.inputIds,2048,1).map(v=>integer(v)),b=list(c.labels,a.length,a.length).map(v=>integer(v,-100)),m=list(c.attentionMask,a.length,a.length).map(v=>integer(v,0,1));ids.push(...a);labels.push(...b);mask.push(...m);}
 if(ids.length!==full+padding||sha(ids)!==digest(r.inputIdsDigest)||sha(labels)!==digest(r.labelsDigest)||sha(mask)!==digest(r.attentionMaskDigest))stop('FPH_RECEIVER_PADDED_DIGEST');
 for(let i=0;i<ids.length;i++)if(mask[i]!==(i<full?1:0)||labels[i]!==(i<prompt||i>=full?-100:ids[i])||i>=full&&ids[i]!==11)stop('FPH_RECEIVER_POSITION');
 if(ids[full-1]!==11||ids.slice(prompt,full).filter(id=>id===11).length!==1)stop('FPH_RECEIVER_EOS');
 return freezeFormal({messagesDigest:r.messagesDigest,promptTokens:prompt,answerTokens:answer,fullTokens:full,inputIdsDigest:sha(ids.slice(0,full)),labelsDigest:sha(labels.slice(0,full))});
}
/** Pure neutral manifest construction, including an empty split. Authentication
 * belongs to the actual live-source/export/grant path below, never this JSON. */
export function deriveFormalReceiverSplit(split,input,expected,source){
 oneOf(split,['train','dev']);const entries=list(input,32).map((v,line)=>{const e=shape(copyJson(v),['line','row']);const r=shape(e.row,['messagesDigest','promptTokens','answerTokens','fullTokens','inputIdsDigest','labelsDigest']);for(const k of ['messagesDigest','inputIdsDigest','labelsDigest'])digest(r[k]);integer(r.promptTokens,1);integer(r.answerTokens,2);integer(r.fullTokens,3,2048);if(r.promptTokens+r.answerTokens!==r.fullTokens||typeof e.line!=='string'||hash(e.line)!==r.messagesDigest)stop('FPH_RECEIVER_COUNTS');return {line:e.line,row:{line,...r}};});
 const totals={rows:entries.length,fullTokens:entries.reduce((n,e)=>integer(n+e.row.fullTokens),0),lossTokens:entries.reduce((n,e)=>integer(n+e.row.answerTokens),0)};same(totals,expected);const data=Buffer.from(entries.map(e=>e.line+'\n').join(''));
 const manifest={version:'ReceiverPreflightManifest/0.1',source:copyJson(source),split,file:{bytes:data.length,sha256:hash(data),rows:entries.length},rows:entries.map(e=>e.row),totals};return {data,manifest:freezeFormal(manifest)};
}
function handoff(c,receipt,output,sourceCheck,clock,provenance){
 let closed=false,last=0,identity;const check=()=>{if(closed)stop('FPH_HANDOFF_CLOSED');try{sourceCheck();const began=integer(clock()),g=shape(readJson(c.handoff.grantPath),['version','grantId','revision','scopeDigest','exportReceiptDigest','destination','status','readAllowed','handoffAllowed','validFrom','expiresAt']);sourceCheck();id(g.grantId);integer(g.revision,1);integer(g.validFrom);integer(g.expiresAt,Number(g.validFrom)+1);const ended=integer(clock());if(g.version!=='FormalReceiverHandoff/0.1'||g.scopeDigest!==c.scopeDigest||g.exportReceiptDigest!==sha(receipt)||g.destination!==c.handoff.directory||g.status!=='ACTIVE'||g.readAllowed!==true||g.handoffAllowed!==true||began<last||ended<began||ended<g.validFrom||ended>=g.expiresAt)stop('FPH_HANDOFF_GRANT');const next=canonical(g);if(identity&&identity!==next)stop('FPH_HANDOFF_CHANGED');identity=next;last=ended;}catch(error){closed=true;throw error;}};
 const read=(ref,kind)=>{check();if(ref.kind!==kind||ref.partition!=='train')stop('FPH_RECEIVER_ARTIFACT');const bytes=output.read(ref);check();return bytes;};
 check();privateRoot(c.handoff.directory);if(!child(c.approvedTrainingRoot,c.handoff.directory)||(c.version==='FormalArchiveSetHost/0.1'?[c.output.runtimeRoot,...c.members.flatMap(m=>[m.archive.metadataRoot,m.archive.bodyRoot])]:[c.archive.metadataRoot,c.archive.bodyRoot,c.output.runtimeRoot,c.production.runtimeRoot,c.qa.runtimeRoot,c.cycle.runtimeRoot]).some(r=>r===c.handoff.directory||child(r,c.handoff.directory)||child(c.handoff.directory,r)))stop('FPH_HANDOFF_PATH');
 if(fs.readdirSync(c.handoff.directory).length)stop('FPH_HANDOFF_EXISTS');const bytes=read(receipt.manifestRef,'corpus-messages-manifest');if(hash(bytes)!==receipt.manifestDigest)stop('FPH_RECEIVER_MANIFEST');const exported=parseJson(bytes.toString('utf8')),splits={train:[],dev:[]},padding={train:0,dev:0},used=new Set();
 for(const [index,ref]of list(exported.batches,2).entries()){
  const batch=shape(parseJson(read(ref,'corpus-messages-batch').toString('utf8')),['version','index','split','rows','excluded']),split=oneOf(batch.split,['train','dev']);if(batch.version!=='CorpusMessagesExportBatch/0.1'||batch.index!==index)stop('FPH_RECEIVER_BATCH');const shards=new Map(),widths=[];
  for(const row of list(batch.rows,32)){
   if(row.metadata.split!==split)stop('FPH_RECEIVER_SPLIT');const key=canonical(row.jsonlRef);let shard=shards.get(key);if(!shard){if(used.has(key))stop('FPH_RECEIVER_COVERAGE');used.add(key);const text=read(row.jsonlRef,'corpus-messages-jsonl').toString('utf8');if(!text.endsWith('\n'))stop('FPH_RECEIVER_LINE');shard={lines:text.slice(0,-1).split('\n'),next:0};shards.set(key,shard);}
   if(row.line!==shard.next||row.line>=shard.lines.length)stop('FPH_RECEIVER_COVERAGE');const line=shard.lines[shard.next++],chunks=list(row.tokenChunks,8,1).map(ref=>parseJson(read(ref,'corpus-messages-labels').toString('utf8'))),entry=deriveFormalReceiverRow(row,chunks,line);splits[split].push({line,row:entry});padding[split]=integer(padding[split]+row.paddingTokens);widths.push(row.fullTokens+row.paddingTokens);
  }if(new Set(widths).size>1||[...shards.values()].some(s=>s.next!==s.lines.length))stop('FPH_RECEIVER_COVERAGE');
 }
 if(splits.train.length+splits.dev.length>32)stop('FPH_RECEIVER_COUNTS');
 const source={kind:receipt.version==='CorpusMessagesExportReceipt/0.3'?'CorpusMessagesExport/0.3':'CorpusMessagesExport/0.2',exportId:receipt.exportId,manifestDigest:receipt.manifestDigest,profileDigest:receipt.profileDigest,...provenance,actualTrainerParity:'NOT_RUN',trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'},files=[];
 for(const split of ['train','dev']){
  if(padding[split]!==receipt[split].paddingTokens)stop('FPH_RECEIVER_COUNTS');const expected={rows:receipt[split].rows,fullTokens:receipt[split].fullTokens,lossTokens:receipt[split].lossTokens},derived=deriveFormalReceiverSplit(split,splits[split],expected,source),name=split+'.jsonl',manifestName=split+'.manifest.json',manifestBytes=Buffer.from(canonical(derived.manifest)+'\n');
  check();writeExclusive(path.join(c.handoff.directory,name),derived.data);check();writeExclusive(path.join(c.handoff.directory,manifestName),manifestBytes);check();
  files.push({name,bytes:derived.data.length,sha256:hash(derived.data),manifest:{name:manifestName,bytes:manifestBytes.length,sha256:hash(manifestBytes)},rows:expected.rows,fullTokens:expected.fullTokens,inputTokens:expected.fullTokens-expected.lossTokens,lossTokens:expected.lossTokens});
 }
 const result={version:'FormalReceiverHandoffReceipt/0.1',scopeDigest:c.scopeDigest,exportReceiptDigest:sha(receipt),provenance,files,receiverTrainBatch:8,receiverBatchStatus:receipt.train.rows>=8?'BATCH_SUFFICIENT':'BATCH_INSUFFICIENT',receiverAccepted:false,actualTrainerParity:'NOT_RUN',trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'};newJson(path.join(c.handoff.directory,'receipt.json'),result,check);return result;
}
