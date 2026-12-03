import { isFormalCycle } from './teaching-cycle-types.ts';
import { canonical,copyJson,digest,hash,id,integer,list,oneOf,parseJson,shape,stop } from './wf1-json.ts';
import { artifactRef } from './wf1-contract.ts';
import { createArtifactBroker } from './wf1-storage.ts';
import type { ArtifactPort } from './wf1-storage.ts';
import type { ArtifactRef } from './wf1-types.ts';
import { bindTrainingRoot,requireTrainingBinding } from './wf2-training-root.ts';
import { productionArchiveCapability } from './corpus-production-store.ts';
import { auditArchiveCapability } from './corpus-qa-store.ts';
import { cycleArchiveCapability } from './teaching-cycle-store.ts';
import { cycleAuditId } from './teaching-cycle-types.ts';
import { formalGenerationRequest,formalReviewRequest,freezeFormal,FORMAL_REVIEW_ROLES } from './formal-teaching-types.ts';
import { formalTeacherAccount } from './formal-teacher-routes.ts';
import { qaExactFingerprints } from './corpus-qa-index.ts';
import { formalCaseKey,FORMAL_QA_INDEX_PROFILE,validateFormalQaScope,validateFormalQaIndex } from './formal-qa-index.ts';
import type { FormalQaScope,FormalQaIndex,FormalQaIndexRow } from './formal-qa-index.ts';
import { formalQaExportBuildDigest } from './formal-qa-export-build.ts';

const same=(a:unknown,b:unknown)=>{if(canonical(a)!==canonical(b))stop('FQA_BINDING');};
const parse=(b:Buffer)=>parseJson(new TextDecoder('utf-8',{fatal:true}).decode(b));
const sha=(v:unknown)=>hash(canonical(v));
export type FormalArchiveStorage={approvedTrainingRoot:string;runtimeRoot:string;key:Uint8Array};
type Provenance={jobId:string;cycleId:string;auditId:string;producerBuildDigest:string;productionSpecDigest:string;auditSpecDigest:string;cycleSpecDigest:string;contractDigest:string;purposeDigest:string;incomingDigest:string;productionHead:string;auditHead:string;cycleHead:string;transportLanes:('NATIVE_FETCH'|'SYNTHETIC_FIXTURE')[]};
export type FormalQaArchiveDescriptor={version:'FormalQaArchiveDescriptor/0.1';archiveId:string;profileDigest:string;scopeDigest:string;sealBuildDigest:string;metadataStorageDigest:string;bodyStorageDigest:string;provenance:Provenance[];indexRef:ArtifactRef;indexDigest:string;bodyManifestRef:ArtifactRef;bodyManifestDigest:string};
export type FormalQaArchiveReceipt={version:'FormalQaArchiveReceipt/0.1';descriptorRef:ArtifactRef;descriptorDigest:string;scopeDigest:string};
export type FormalQaSealGrant={version:'FormalQaSealGrant/0.1';grantId:string;revision:number;scopeDigest:string;archiveId:string;purpose:'FORMAL_QA_ARCHIVE_SEAL';status:'ACTIVE'|'REVOKED';readAllowed:boolean;retainAllowed:boolean;validFrom:number;expiresAt:number};
export type FormalQaArchiveReadGrant={version:'FormalQaArchiveReadGrant/0.1';grantId:string;revision:number;sourceJobId:string;sourcePurposeDigest:string;descriptorDigest:string;scopeDigest:string;purpose:'METADATA_READ'|'BODY_EXPORT';status:'ACTIVE'|'REVOKED';readAllowed:boolean;retainAllowed:boolean;validFrom:number;expiresAt:number;parentGrantIds:string[]};
export type FormalQaArchiveAdmission={grants:FormalQaArchiveReadGrant[];parents:FormalQaArchiveReadGrant[]};
export const FORMAL_QA_ARCHIVE_PROFILE=sha({version:'FormalQaArchive/0.1',index:FORMAL_QA_INDEX_PROFILE,metadata:'NO_BODY_NO_OLD_JOB_FILES',body:'FINAL_PAIR_ONLY',groups:8,cases:4});
type Pair={caseKey:string;rowDigest:string;prompt:string;response:string};
type BodyManifest={version:'FormalQaArchiveBodies/0.1';scopeDigest:string;rows:{caseKey:string;rowDigest:string;ref:ArtifactRef}[]};
type View={descriptor:FormalQaArchiveDescriptor;descriptorDigest:string;scope:FormalQaScope;index:FormalQaIndex};
export type FormalQaArchiveReader=Readonly<{check:()=>void;close:()=>void}>;
const metadataReaders=new WeakMap<object,{check:()=>void;read:()=>View}>(),bodyReaders=new WeakMap<object,{check:()=>void;read:(caseKey:string)=>Pair;descriptorDigest:string;scopeDigest:string}>();
export function formalMetadataCapability(reader:object){const cap=metadataReaders.get(reader);if(!cap)stop('FQA_METADATA_CAPABILITY');return cap;}
export function formalBodyCapability(reader:object){const cap=bodyReaders.get(reader);if(!cap)stop('FQA_BODY_CAPABILITY');return cap;}
function storage(o:FormalArchiveStorage,archiveId:string,kind:'metadata'|'body',guard:()=>void){
 const bound=bindTrainingRoot(o.approvedTrainingRoot,o.runtimeRoot);if(!(o.key instanceof Uint8Array)||o.key.length!==32)stop('FQA_KEY');
 const key=Buffer.from(o.key);try{return {binding:bound.storageBindingDigest,check:()=>{requireTrainingBinding(bound.approvedTrainingRoot,bound.runtimeRoot,bound.storageBindingDigest);},port:createArtifactBroker(bound.runtimeRoot,archiveId+':'+kind,key,guard).train};}finally{key.fill(0);}
}
function io(port:ArtifactPort,check:()=>void){
 const get=(value:unknown,kind:string)=>{check();const ref=artifactRef(copyJson(value));if(ref.partition!=='train'||ref.kind!==kind)stop('FQA_KIND');const b=port.read(ref);check();if(!Buffer.isBuffer(b)||!b.length||b.length>262144)stop('FQA_BYTES');return b;};
 return {get,put:(kind:string,value:unknown)=>{check();const bytes=canonical(value);if(Buffer.byteLength(bytes)>262144)stop('FQA_BYTES');const ref=artifactRef(port.put(kind,bytes));check();if(!get(ref,kind).equals(Buffer.from(bytes)))stop('FQA_READBACK');check();return ref;}};
}

/** Cold readers own this broker: its storage guard checks current authority and
 * the reader build immediately before each encrypted read. Check again after the
 * read and root validation, without stacking outer IO/operation guards. Every
 * descriptor, complete index, manifest and pair still has fresh checks on both
 * sides; assembled values also receive a final authority check before return.
 * No authority or source-pin result is cached between reads. */
function archiveReader(bound:ReturnType<typeof storage>,check:()=>void){
 return {get:(value:unknown,kind:string)=>{bound.check();const ref=artifactRef(copyJson(value));if(ref.partition!=='train'||ref.kind!==kind)stop('FQA_KIND');const bytes=bound.port.read(ref);bound.check();check();if(!Buffer.isBuffer(bytes)||!bytes.length||bytes.length>262144)stop('FQA_BYTES');return bytes;}};
}

/** The launcher pins scopeDigest BEFORE selecting these capabilities. Source
 * callbacks cannot register arbitrary results. This writes no source-job events. */
export function sealFormalQaArchive(o:{scope:FormalQaScope;scopeDigest:string;archiveId:string;sources:{production:object;qa:object;cycle:object}[];metadata:FormalArchiveStorage;body:FormalArchiveStorage;authorizeSeal:()=>FormalQaSealGrant;now?:()=>number}):FormalQaArchiveReceipt{
 const scope=validateFormalQaScope(o.scope,o.scopeDigest),scopeDigest=sha(scope),archiveId=id(o.archiveId),authorize=o.authorizeSeal,clock=o.now??Date.now,metadataOptions={...o.metadata,key:Buffer.from(o.metadata.key)},bodyOptions={...o.body,key:Buffer.from(o.body.key)};
 try{
 if(metadataOptions.key.equals(bodyOptions.key))stop('FQA_STORAGE_SEPARATION');
 const caps=list(o.sources,scope.groups.length,scope.groups.length).map(v=>{const s=shape(v,['production','qa','cycle']);return {p:productionArchiveCapability(s.production as object),q:auditArchiveCapability(s.qa as object),c:cycleArchiveCapability(s.cycle as object)};});
 let failed=false,checking=false,last=0,grantIdentity:string|undefined;
 const check=()=>{if(failed||checking)stop('FQA_SEAL_CLOSED');checking=true;try{
  for(const s of caps){s.p.check();s.q.check();s.c.check();}
  const began=integer(clock()),g=shape(copyJson(authorize()),['version','grantId','revision','scopeDigest','archiveId','purpose','status','readAllowed','retainAllowed','validFrom','expiresAt']);id(g.grantId);integer(g.revision,1);integer(g.validFrom);integer(g.expiresAt,Number(g.validFrom)+1);
  for(const s of caps){s.p.check();s.q.check();s.c.check();}
  const ended=integer(clock());
  if(failed||g.version!=='FormalQaSealGrant/0.1'||g.scopeDigest!==scopeDigest||g.archiveId!==archiveId||g.purpose!=='FORMAL_QA_ARCHIVE_SEAL'||g.status!=='ACTIVE'||g.readAllowed!==true||g.retainAllowed!==true||began<last||ended<began||ended<Number(g.validFrom)||ended>=Number(g.expiresAt))stop('FQA_SEAL_GRANT');
  const identity=canonical(g);if(grantIdentity!==undefined&&grantIdentity!==identity)stop('FQA_SEAL_GRANT_CHANGED');grantIdentity=identity;last=ended;
 }catch(error){failed=true;throw error;}finally{checking=false;}};
 try{
  check();const snapshots=caps.map(s=>({p:s.p.read(),q:s.q.read(),c:s.c.read()})),rows:FormalQaIndexRow[]=[],pairs:Pair[]=[],provenance:Provenance[]=[];
  for(const [i,{p,q,c}]of snapshots.entries()){
   const expected=scope.groups[i]!,ps=p.state.spec,qs=q.state.spec,cs=c.state.spec,child=c.state.children[0]!;
   same({jobId:ps.jobId,cycleId:cs.cycleId,productionSpecDigest:sha(ps),cycleSpecDigest:sha(cs),caseIds:ps.contract.cases.map(x=>x.caseId)},expected);
   if(!isFormalCycle(cs.version)||cs.buildDigest!==ps.buildDigest||qs.buildDigest!==ps.buildDigest||qs.auditId!==cycleAuditId(cs.cycleId,child.childId)||child.productionSpecDigest!==sha(ps)||child.auditSpecDigest!==sha(qs)||child.stage!=='QA_COMPLETE'||p.state.status!=='COMPLETED'||q.state.status!=='COMPLETED')stop('FQA_SOURCE');
   same(qs.source,p.source);same(qs.contract,ps.contract);if(qs.purposeDigest!==ps.purposeDigest)stop('FQA_SOURCE');
   const attempts=[...p.state.attempts.map(a=>({a,job:ps.jobId,request:formalGenerationRequest(ps),expiresAt:ps.expiresAt})),...q.state.attempts.map(a=>({a,job:qs.auditId,request:formalReviewRequest(qs,a.role as typeof FORMAL_REVIEW_ROLES[number],p.candidates),expiresAt:qs.expiresAt}))];
   if(attempts.length!==c.state.leases.length)stop('FQA_LEASE');for(const {a,job,request,expiresAt}of attempts){const l=c.state.leases.find(l=>l.childId===child.childId&&l.request.jobId===job&&l.request.attemptId===a.id),account=formalTeacherAccount(request);if(!l||a.settledAt===null||l.acquiredAt>a.consumedAt||l.local==='HELD'||l.remote==='RESERVED'||l.remote==='CONSUMED')stop('FQA_LEASE');same(l.request,{jobId:job,attemptId:a.id,provider:account.provider,accountRef:account.accountRef,requestBytes:Buffer.byteLength(request.body),responseBytes:262144,expiresAt});}
   provenance.push({jobId:ps.jobId,cycleId:cs.cycleId,auditId:qs.auditId,producerBuildDigest:ps.buildDigest,productionSpecDigest:sha(ps),auditSpecDigest:sha(qs),cycleSpecDigest:sha(cs),contractDigest:ps.contractDigest,purposeDigest:ps.purposeDigest,incomingDigest:p.source.incomingDigest,productionHead:p.head,auditHead:q.head,cycleHead:c.head,transportLanes:[...new Set(attempts.flatMap(v=>v.a.result?[v.a.result.transportLane]:[]))]});
   for(const expectedCase of ps.contract.cases){
    const candidate=p.candidates.find(x=>x.caseId===expectedCase.caseId),item=q.state.items.find(x=>x.caseId===expectedCase.caseId);if(!candidate||!item?.aggregate||FORMAL_REVIEW_ROLES.some(role=>item.roles[role].status==='PENDING'))stop('FQA_INCOMPLETE');
    const caseKey=formalCaseKey(ps.jobId,candidate.caseId),pair={prompt:candidate.prompt,response:candidate.response},rowDigest=sha({caseKey,...pair});pairs.push({caseKey,rowDigest,...pair});
    rows.push({caseKey,jobId:ps.jobId,caseId:candidate.caseId,familyId:expectedCase.familyId,roots:expectedCase.roots,split:expectedCase.split,rowDigest,...qaExactFingerprints(pair),qaDisposition:item.aggregate.disposition,aggregateDigest:sha(item.aggregate),roles:FORMAL_REVIEW_ROLES.map(role=>({role,status:item.roles[role].status as 'OPINION'|'FAILED'|'RECOVERY_UNKNOWN',opinionDigest:item.roles[role].opinion?sha(item.roles[role].opinion):null}))});
   }
  }
  const index=validateFormalQaIndex({version:'FormalQaIndex/0.1',scopeDigest,included:'ALL_FROZEN_REVIEW_CASES',rows},scope);
  const meta=storage(metadataOptions,archiveId,'metadata',check),body=storage(bodyOptions,archiveId,'body',check);if(meta.binding===body.binding)stop('FQA_STORAGE_SEPARATION');const m=io(meta.port,check),b=io(body.port,check);
  const bodies:BodyManifest={version:'FormalQaArchiveBodies/0.1',scopeDigest,rows:pairs.map(pair=>({caseKey:pair.caseKey,rowDigest:pair.rowDigest,ref:b.put('formal-qa-final-pair',pair)}))},bodyManifestRef=b.put('formal-qa-body-manifest',bodies),indexRef=m.put('formal-qa-complete-index',index);
  const descriptor:FormalQaArchiveDescriptor={version:'FormalQaArchiveDescriptor/0.1',archiveId,profileDigest:FORMAL_QA_ARCHIVE_PROFILE,scopeDigest,sealBuildDigest:formalQaExportBuildDigest(),metadataStorageDigest:meta.binding,bodyStorageDigest:body.binding,provenance,indexRef,indexDigest:sha(index),bodyManifestRef,bodyManifestDigest:sha(bodies)};
  const descriptorRef=m.put('formal-qa-descriptor',descriptor);for(const [i,s]of caps.entries())same({p:s.p.read(),q:s.q.read(),c:s.c.read()},snapshots[i]);check();
  return freezeFormal({version:'FormalQaArchiveReceipt/0.1',descriptorRef,descriptorDigest:sha(descriptor),scopeDigest});
 }catch(error){failed=true;throw error;}
 }finally{metadataOptions.key.fill(0);bodyOptions.key.fill(0);}
}

type OpenOptions={archiveId:string;scope:FormalQaScope;scopeDigest:string;receipt:FormalQaArchiveReceipt;descriptorDigest:string;readerBuildDigest:string;metadata:FormalArchiveStorage;admission:()=>FormalQaArchiveAdmission;now?:()=>number};
function validateDescriptor(input:unknown,scope:FormalQaScope):FormalQaArchiveDescriptor{
 const d=shape(copyJson(input),['version','archiveId','profileDigest','scopeDigest','sealBuildDigest','metadataStorageDigest','bodyStorageDigest','provenance','indexRef','indexDigest','bodyManifestRef','bodyManifestDigest']);
 if(d.version!=='FormalQaArchiveDescriptor/0.1'||d.profileDigest!==FORMAL_QA_ARCHIVE_PROFILE||d.scopeDigest!==sha(scope)||d.metadataStorageDigest===d.bodyStorageDigest)stop('FQA_DESCRIPTOR');id(d.archiveId);for(const k of ['sealBuildDigest','metadataStorageDigest','bodyStorageDigest','indexDigest','bodyManifestDigest'])digest(d[k]);artifactRef(d.indexRef);artifactRef(d.bodyManifestRef);
 for(const [i,v]of list(d.provenance,scope.groups.length,scope.groups.length).entries()){
  const p=shape(v,['jobId','cycleId','auditId','producerBuildDigest','productionSpecDigest','auditSpecDigest','cycleSpecDigest','contractDigest','purposeDigest','incomingDigest','productionHead','auditHead','cycleHead','transportLanes']),g=scope.groups[i]!;
  if(p.jobId!==g.jobId||p.cycleId!==g.cycleId||p.productionSpecDigest!==g.productionSpecDigest||p.cycleSpecDigest!==g.cycleSpecDigest)stop('FQA_PROVENANCE');id(p.auditId);for(const [k,v]of Object.entries(p))if(!['jobId','cycleId','auditId','transportLanes'].includes(k))digest(v);const lanes=list(p.transportLanes,2,1).map(v=>oneOf(v,['NATIVE_FETCH','SYNTHETIC_FIXTURE']));if(new Set(lanes).size!==lanes.length)stop('FQA_PROVENANCE');
 }return freezeFormal(d) as FormalQaArchiveDescriptor;
}
function grants(input:unknown,purpose:'METADATA_READ'|'BODY_EXPORT',scope:FormalQaScope,descriptorDigest:string,now:number,provenance?:Provenance[]){
 const a=shape(copyJson(input),['grants','parents']),roots=list(a.grants,scope.groups.length,scope.groups.length),parents=list(a.parents,64),all=[...roots,...parents],byId=new Map<string,FormalQaArchiveReadGrant>();
 for(const v of all){const g=shape(v,['version','grantId','revision','sourceJobId','sourcePurposeDigest','descriptorDigest','scopeDigest','purpose','status','readAllowed','retainAllowed','validFrom','expiresAt','parentGrantIds']);id(g.grantId);integer(g.revision,1);id(g.sourceJobId);digest(g.sourcePurposeDigest);integer(g.validFrom);integer(g.expiresAt,Number(g.validFrom)+1);list(g.parentGrantIds,16).forEach(id);
  if(g.version!=='FormalQaArchiveReadGrant/0.1'||g.descriptorDigest!==descriptorDigest||g.scopeDigest!==sha(scope)||g.purpose!==purpose||g.status!=='ACTIVE'||g.readAllowed!==true||g.retainAllowed!==true||now<Number(g.validFrom)||now>=Number(g.expiresAt)||byId.has(String(g.grantId)))stop('FQA_GRANT');byId.set(String(g.grantId),g as FormalQaArchiveReadGrant);
 }
 const used=new Set<string>(),complete=new Set<string>(),visit=(g:FormalQaArchiveReadGrant,path:Set<string>)=>{if(path.has(g.grantId))stop('FQA_GRANT_CYCLE');if(complete.has(g.grantId))return;used.add(g.grantId);const next=new Set([...path,g.grantId]);for(const parent of g.parentGrantIds){const p=byId.get(parent);if(!p||p.sourceJobId!==g.sourceJobId||p.sourcePurposeDigest!==g.sourcePurposeDigest)stop('FQA_GRANT_PARENT');visit(p,next);}complete.add(g.grantId);};
 for(const [i,g]of (roots as FormalQaArchiveReadGrant[]).entries()){if(g.sourceJobId!==scope.groups[i]!.jobId||provenance&&g.sourcePurposeDigest!==provenance[i]!.purposeDigest)stop('FQA_GRANT');visit(g,new Set());}if(used.size!==all.length)stop('FQA_GRANT_PARENT');return canonical(a);
}

/** Host-pinned scope/receipt/storage/grants are independent custody inputs.
 * Metadata opening never receives a source-job path, source key or body broker. */
export function openFormalQaMetadataArchive(input:OpenOptions):FormalQaArchiveReader{
 const scope=validateFormalQaScope(input.scope,input.scopeDigest),expected=digest(input.descriptorDigest),readerBuild=digest(input.readerBuildDigest),receipt=shape(copyJson(input.receipt),['version','descriptorRef','descriptorDigest','scopeDigest']),admission=input.admission,clock=input.now??Date.now;
 if(receipt.version!=='FormalQaArchiveReceipt/0.1'||receipt.descriptorDigest!==expected||receipt.scopeDigest!==input.scopeDigest)stop('FQA_RECEIPT');const ref=artifactRef(receipt.descriptorRef);
 // The campaign identity is independently supplied by the launcher, not guessed
 // from unauthenticated ciphertext. Its immutable descriptor is checked below.
 const archiveId=id(input.archiveId);
 let closed=false,checking=false,last=0,identity:string|undefined,descriptor:FormalQaArchiveDescriptor|undefined;
 const close=()=>{closed=true;};
 const check=()=>{if(closed||checking)stop('FQA_ARCHIVE_CLOSED');checking=true;try{const began=integer(clock());if(began<last||readerBuild!==formalQaExportBuildDigest())stop('FQA_READER_CHANGED');const claim=copyJson(admission()),ended=integer(clock());if(ended<began)stop('FQA_CLOCK');const next=grants(claim,'METADATA_READ',scope,expected,ended,descriptor?.provenance);if(closed||identity!==undefined&&identity!==next)stop('FQA_GRANT_CHANGED');identity=next;last=ended;}catch(error){close();throw error;}finally{checking=false;}};
 const guarded=<T>(f:()=>T)=>{if(closed)stop('FQA_ARCHIVE_CLOSED');try{const v=f();if(closed)stop('FQA_ARCHIVE_CLOSED');return v;}catch(error){close();throw error;}};
 try{
  check();const meta=storage(input.metadata,archiveId,'metadata',check),reader=archiveReader(meta,check);
  const read=():View=>guarded(()=>{const bytes=reader.get(ref,'formal-qa-descriptor');if(hash(bytes)!==expected)stop('FQA_DESCRIPTOR');const d=validateDescriptor(parse(bytes),scope);if(d.archiveId!==archiveId||d.metadataStorageDigest!==meta.binding)stop('FQA_STORAGE');descriptor=d;
   const index=validateFormalQaIndex(parse(reader.get(d.indexRef,'formal-qa-complete-index')),scope);if(sha(index)!==d.indexDigest)stop('FQA_INDEX');const view=freezeFormal({descriptor:d,descriptorDigest:expected,scope,index});check();return view;});
  read();const handle=Object.freeze({check:()=>{guarded(()=>{reader.get(ref,'formal-qa-descriptor');});},close});metadataReaders.set(handle,Object.freeze({check:handle.check,read}));return handle;
 }catch(error){close();throw error;}
}
export type FormalQaMetadataOptions=OpenOptions&{archiveId:string};
export function openFormalQaBodyArchive(input:{metadata:FormalQaArchiveReader;body:FormalArchiveStorage;admission:()=>FormalQaArchiveAdmission;now?:()=>number}):FormalQaArchiveReader{
 const metadata=formalMetadataCapability(input.metadata),initial=metadata.read(),d=initial.descriptor,admission=input.admission,clock=input.now??Date.now;let closed=false,checking=false,last=0,identity:string|undefined;
 const close=()=>{closed=true;},check=()=>{if(closed||checking)stop('FQA_ARCHIVE_CLOSED');checking=true;try{metadata.check();const began=integer(clock()),claim=copyJson(admission());metadata.check();const ended=integer(clock());if(began<last||ended<began)stop('FQA_CLOCK');const next=grants(claim,'BODY_EXPORT',initial.scope,initial.descriptorDigest,ended,d.provenance);if(closed||identity!==undefined&&identity!==next)stop('FQA_GRANT_CHANGED');identity=next;last=ended;}catch(error){close();throw error;}finally{checking=false;}};
 const guarded=<T>(f:()=>T)=>{if(closed)stop('FQA_ARCHIVE_CLOSED');try{const v=f();if(closed)stop('FQA_ARCHIVE_CLOSED');return v;}catch(error){close();throw error;}};
 try{
  check();const body=storage(input.body,d.archiveId,'body',check);if(body.binding!==d.bodyStorageDigest)stop('FQA_STORAGE');const reader=archiveReader(body,check);
  const manifest=()=>guarded(()=>{const bytes=reader.get(d.bodyManifestRef,'formal-qa-body-manifest');if(hash(bytes)!==d.bodyManifestDigest)stop('FQA_BODY');const m=shape(parse(bytes),['version','scopeDigest','rows']);if(m.version!=='FormalQaArchiveBodies/0.1'||m.scopeDigest!==d.scopeDigest)stop('FQA_BODY');const rows=list(m.rows,initial.index.rows.length,initial.index.rows.length).map((v,i)=>{const r=shape(v,['caseKey','rowDigest','ref']),e=initial.index.rows[i]!;if(r.caseKey!==e.caseKey||r.rowDigest!==e.rowDigest)stop('FQA_BODY');artifactRef(r.ref);return r as BodyManifest['rows'][number];});check();return rows;});
  manifest();const read=(caseKey:string):Pair=>guarded(()=>{const ref=manifest().find(r=>r.caseKey===digest(caseKey));if(!ref)stop('FQA_BODY_CASE');const p=shape(parse(reader.get(ref.ref,'formal-qa-final-pair')),['caseKey','rowDigest','prompt','response']);if(p.caseKey!==caseKey||p.rowDigest!==ref.rowDigest||typeof p.prompt!=='string'||typeof p.response!=='string'||sha({caseKey,prompt:p.prompt,response:p.response})!==ref.rowDigest)stop('FQA_BODY');const indexed=initial.index.rows.find(r=>r.caseKey===caseKey)!;same(qaExactFingerprints({prompt:p.prompt,response:p.response}),{exactDigest:indexed.exactDigest,normalizedDigest:indexed.normalizedDigest,promptDigest:indexed.promptDigest});const pair=freezeFormal(p) as Pair;check();return pair;});
  const handle=Object.freeze({check:()=>{guarded(()=>{manifest();});},close});bodyReaders.set(handle,Object.freeze({check:handle.check,read,descriptorDigest:initial.descriptorDigest,scopeDigest:d.scopeDigest}));return handle;
 }catch(error){close();throw error;}
}
