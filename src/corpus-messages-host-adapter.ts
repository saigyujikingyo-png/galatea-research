import { canonical,copyJson,digest,fields,hash,list,shape,stop } from './wf1-json.ts';
import type { archiveCapability,QualityIndexArchive,VerifiedQaIndexView } from './corpus-qa-index-archive.ts';
import type { assembleScopedIndexes } from './corpus-qa-index.ts';
import type { openQualityArchive,QaSelectedReader } from './corpus-qa-source.ts';
import { formalMetadataCapability,formalBodyCapability } from './formal-qa-archive.ts';
import type { FormalQaArchiveReader } from './formal-qa-archive.ts';
import { formalArchiveSetCapability } from './formal-qa-archive-set.ts';
import type { FormalQaArchiveSetAuthority,FormalQaArchiveSetMember } from './formal-qa-archive-set.ts';
import { assembleFormalQaIndex } from './formal-qa-index.ts';
import { freezeFormal } from './formal-teaching-types.ts';

/** Runtime functions must come from ONE host-pinned source closure. In particular,
 * S4 handles are checked by S4's WeakMap, never by the importing main tree's map.
 * These callbacks are trusted host code, not caller JSON or remote attestation. */
export type MessagesSourceApi={
  archiveCapability:typeof archiveCapability;assemble:typeof assembleScopedIndexes;openQualityArchive:typeof openQualityArchive;
};
type BodyOptions=Omit<Parameters<typeof openQualityArchive>[0],'selection'|'spec'>;
export type MessagesEligibleRow=Readonly<{
  rowKey:string;descriptorDigest:string;sourceJobId:string;unitId:string;caseId:string;
  selectionDigest:string;indexDigest:string;rowDigest:string;exactDigest:string;split:'train'|'dev';
}>;
export type MessagesSourceBinding=Readonly<{
  version:'MessagesLiveSource/0.1';boundary:'TRUSTED_HOST_SOURCE_CLOSURE';sourceClosureDigest:string;
  inputs:readonly Readonly<{descriptorDigest:string;sourceBuildDigest:string;sourceProfileDigest:string;qaProfileDigest:string;
    selectionDigest:string;indexDigest:string;purposeDigest:string;studentTargetDigest:string;baselineDigest:string;auditTargetBaselineDigest:string}>[];
}>;
export type MessagesLiveSource={
  readonly binding:MessagesSourceBinding;check:()=>void;eligibleMetadata:()=>readonly MessagesEligibleRow[];
  readEligible:(rowKey:string)=>Readonly<{rowDigest:string;prompt:string;response:string}>;close:()=>void;
};

export type FormalMessagesEligibleRow=Readonly<{rowKey:string;caseKey:string;descriptorDigest:string;sourceJobId:string;caseId:string;scopeDigest:string;indexDigest:string;rowDigest:string;exactDigest:string;split:'train'|'dev'}>;
export type FormalMessagesLiveSource={readonly binding:Readonly<{version:'MessagesLiveSource/0.2';boundary:'PINNED_FORMAL_ARCHIVE';scopeDigest:string;descriptorDigest:string;indexDigest:string;assemblyDigest:string;provenanceDigest:string}>;check:()=>void;eligibleMetadata:()=>readonly FormalMessagesEligibleRow[];readEligible:(key:string)=>Readonly<{rowDigest:string;prompt:string;response:string}>;close:()=>void};
export type FormalArchiveSetMessagesLiveSource=Readonly<{binding:Readonly<{version:'MessagesLiveSource/0.3';boundary:'ROOT_PINNED_FORMAL_ARCHIVE_SET';setId:string;archiveSetDigest:string;rootRecordDigest:string;exportId:string;scopeDigest:string;indexDigest:string;assemblyDigest:string;provenanceDigest:string;members:readonly (FormalQaArchiveSetMember&{indexDigest:string;provenanceDigest:string})[]}>;check:()=>void;eligibleMetadata:()=>readonly FormalMessagesEligibleRow[];readEligible:(key:string)=>Readonly<{rowDigest:string;prompt:string;response:string}>;close:()=>void}>;
const formalSources=new WeakMap<object,FormalMessagesLiveSource|FormalArchiveSetMessagesLiveSource>();
/** Lookup only. There is no public registration of caller-provided source data. */
export function formalMessagesCapability(source:object){const cap=formalSources.get(source);if(!cap)stop('CME_FORMAL_CAPABILITY');return cap;}
/** Both readers remain caller-owned. Every input grant, including non-PASS
 * bridge grants, remains active while the complete scope is exported. */
export function createFormalMessagesSourcePort(o:{metadata:FormalQaArchiveReader;body:FormalQaArchiveReader}):FormalMessagesLiveSource{
 const meta=formalMetadataCapability(o.metadata),body=formalBodyCapability(o.body);let closed=false;
 const close=()=>{closed=true;},guarded=<T>(f:()=>T)=>{if(closed)stop('CME_CLOSED');try{const v=f();if(closed)stop('CME_CLOSED');return v;}catch(error){close();throw error;}},check=()=>guarded(()=>{meta.check();body.check();meta.check();});
 const derive=()=>{check();const v=meta.read();if(v.descriptorDigest!==body.descriptorDigest||v.descriptor.scopeDigest!==body.scopeDigest)stop('CME_BODY_BINDING');const assembly=assembleFormalQaIndex(v.index,v.scope,v.descriptor.scopeDigest);check();return {v,assembly};};
 try{
  const initial=derive(),binding=freezeFormal({version:'MessagesLiveSource/0.2' as const,boundary:'PINNED_FORMAL_ARCHIVE' as const,scopeDigest:initial.v.descriptor.scopeDigest,descriptorDigest:initial.v.descriptorDigest,indexDigest:initial.v.descriptor.indexDigest,assemblyDigest:hash(canonical(initial.assembly)),provenanceDigest:hash(canonical(initial.v.descriptor.provenance))});
  const rows=freezeFormal(initial.assembly.rows.filter(r=>r.eligibleForNextExport).map(r=>({rowKey:hash(canonical({descriptorDigest:binding.descriptorDigest,caseKey:r.caseKey})),caseKey:r.caseKey,descriptorDigest:binding.descriptorDigest,sourceJobId:r.jobId,caseId:r.caseId,scopeDigest:binding.scopeDigest,indexDigest:binding.indexDigest,rowDigest:r.rowDigest,exactDigest:r.exactDigest,split:r.split})));
  const source:FormalMessagesLiveSource=Object.freeze({binding,check,close,eligibleMetadata:()=>guarded(()=>{const now=derive();if(hash(canonical(now.assembly))!==binding.assemblyDigest)stop('CME_SOURCE_CHANGED');return rows;}),readEligible:(key:string)=>guarded(()=>{check();const row=rows.find(r=>r.rowKey===digest(key));if(!row)stop('CME_NOT_ELIGIBLE');const pair=body.read(row.caseKey);if(pair.rowDigest!==row.rowDigest||hash(canonical({prompt:pair.prompt,response:pair.response}))!==row.exactDigest)stop('CME_BODY_BINDING');check();return Object.freeze({rowDigest:pair.rowDigest,prompt:pair.prompt,response:pair.response});})});
  formalSources.set(source,source);return source;
 }catch(error){close();throw error;}
}

/** Complete metadata from every independently sealed archive is assembled before
 * PASS filtering. All grants, including rejected bridge members, remain live.
 * Readers and the independent Root authority stay caller-owned. */
export function createFormalArchiveSetMessagesSourcePort(o:{authority:FormalQaArchiveSetAuthority;members:{metadata:FormalQaArchiveReader;body:FormalQaArchiveReader}[]}):FormalArchiveSetMessagesLiveSource{
 const authority=formalArchiveSetCapability(o.authority);authority.check();const record=authority.record,inputs=list(o.members,8,1).map(v=>{const m=shape(v,['metadata','body']);return {metadata:m.metadata as FormalQaArchiveReader,body:m.body as FormalQaArchiveReader};});
 if(inputs.length!==record.archiveSet.members.length)stop('FQA_SET_MEMBERS');
 const metas=inputs.map(m=>formalMetadataCapability(m.metadata)),bodies=inputs.map(m=>formalBodyCapability(m.body));let closed=false,checking=false;
 const close=()=>{closed=true;},guard=<T>(operation:()=>T):T=>{if(closed)stop('CME_CLOSED');try{const result=operation();if(closed)stop('CME_CLOSED');return result;}catch(error){close();throw error;}};
 const check=()=>guard(()=>{if(checking)stop('CME_REENTRY');checking=true;try{authority.check();for(let i=0;i<metas.length;i++){authority.check();metas[i]!.check();authority.check();bodies[i]!.check();authority.check();}for(const meta of metas)meta.check();authority.check();}finally{checking=false;}});
 const derive=()=>guard(()=>authority.authorize(()=>{
  check();const views=metas.map((meta,i)=>{const v=meta.read();check();const member=record.archiveSet.members[i]!,body=bodies[i]!;
   if(v.descriptor.archiveId!==member.archiveId||v.descriptorDigest!==member.descriptorDigest||v.descriptor.scopeDigest!==member.scopeDigest||v.scope.lineageNamespace!==record.scope.lineageNamespace||body.descriptorDigest!==member.descriptorDigest||body.scopeDigest!==member.scopeDigest)stop('FQA_SET_MEMBER_BINDING');return v;});
  if(canonical(views.flatMap(v=>v.scope.groups))!==canonical(record.scope.groups))stop('FQA_SET_SCOPE');
  const index={version:'FormalQaIndex/0.1' as const,scopeDigest:record.scopeDigest,included:'ALL_FROZEN_REVIEW_CASES' as const,rows:views.flatMap(v=>v.index.rows)},assembly=assembleFormalQaIndex(index,record.scope,record.scopeDigest);
  const members=views.map((v,i)=>({...record.archiveSet.members[i]!,indexDigest:v.descriptor.indexDigest,provenanceDigest:hash(canonical(v.descriptor.provenance))}));
  const binding=freezeFormal({version:'MessagesLiveSource/0.3' as const,boundary:'ROOT_PINNED_FORMAL_ARCHIVE_SET' as const,setId:record.archiveSet.setId,archiveSetDigest:record.archiveSetDigest,rootRecordDigest:authority.recordDigest,exportId:record.exportId,scopeDigest:record.scopeDigest,indexDigest:hash(canonical(index)),assemblyDigest:hash(canonical(assembly)),provenanceDigest:hash(canonical(views.map(v=>v.descriptor.provenance))),members});return {views,assembly,binding};
 }));
 try{
  const initial=derive(),binding=initial.binding,owners=new Map(initial.views.flatMap((v,i)=>v.index.rows.map(r=>[r.caseKey,i] as const)));
  const rows=freezeFormal(initial.assembly.rows.filter(r=>r.eligibleForNextExport).map(r=>{const descriptorDigest=binding.members[owners.get(r.caseKey)!]!.descriptorDigest;return {rowKey:hash(canonical({archiveSetDigest:binding.archiveSetDigest,descriptorDigest,caseKey:r.caseKey})),caseKey:r.caseKey,descriptorDigest,sourceJobId:r.jobId,caseId:r.caseId,scopeDigest:binding.scopeDigest,indexDigest:binding.indexDigest,rowDigest:r.rowDigest,exactDigest:r.exactDigest,split:r.split};}));
  const readable=rows.map(row=>({row,body:bodies[owners.get(row.caseKey)!]!}));
  const source:FormalArchiveSetMessagesLiveSource=Object.freeze({binding,check,close,eligibleMetadata:()=>guard(()=>{const current=derive();if(canonical(current.binding)!==canonical(binding))stop('CME_SOURCE_CHANGED');return rows;}),readEligible:(key:string)=>guard(()=>authority.authorize(()=>{check();const entry=readable.find(e=>e.row.rowKey===digest(key));check();if(!entry)stop('CME_NOT_ELIGIBLE');const {row,body}=entry,pair=body.read(row.caseKey);if(pair.rowDigest!==row.rowDigest||hash(canonical({prompt:pair.prompt,response:pair.response}))!==row.exactDigest)stop('CME_BODY_BINDING');check();return Object.freeze({rowDigest:pair.rowDigest,prompt:pair.prompt,response:pair.response});}))});
  formalSources.set(source,source);return source;
 }catch(error){close();throw error;}
}

/** The host verifies the loaded source, then supplies its actual APIs/handles and
 * independent body grants here. No JSON/snapshot-to-live-port constructor exists.
 * Archive handles stay caller-owned; this adapter owns its newly opened body readers. */
export function createMessagesSourcePort(options:{
  sourceClosureDigest:string;checkSourceClosure:()=>string;sourceApi:MessagesSourceApi;
  inputs:{archive:QualityIndexArchive;descriptorDigest:string;body:BodyOptions}[];
}):MessagesLiveSource{
  const sourceClosureDigest=digest(options.sourceClosureDigest),checkPin=options.checkSourceClosure,api={...options.sourceApi};
  const inputList=list(options.inputs,8,1).map(value=>{const input=shape(value,['archive','descriptorDigest','body']);return {archive:input.archive as QualityIndexArchive,descriptorDigest:digest(input.descriptorDigest),body:input.body as BodyOptions};});
  if(new Set(inputList.map(i=>i.archive)).size!==inputList.length||new Set(inputList.map(i=>i.descriptorDigest)).size!==inputList.length)stop('CME_INPUTS');
  const pin=()=>{if(checkPin()!==sourceClosureDigest)stop('CME_SOURCE_PIN');};pin();
  const caps=inputList.map(i=>api.archiveCapability(i.archive)),bodies:QaSelectedReader[]=[];let closed=false;
  const metadataCheck=()=>{if(closed)stop('CME_CLOSED');pin();for(const cap of caps)cap.check();pin();};
  const close=()=>{if(closed)return;closed=true;let first:unknown;for(const body of bodies)try{body.close();}catch(error){first??=error;}if(first)throw first;};
  // A denied/changed source permanently closes this instance, even if the host
  // later restores its booleans. Cleanup must preserve foreign-closure failures.
  const guarded=<T>(operation:()=>T):T=>{if(closed)stop('CME_CLOSED');try{return operation();}catch(error){try{close();}catch{/* Preserve the original failure. */}throw error;}};
  const check=()=>guarded(()=>{metadataCheck();for(const body of bodies)body.check();metadataCheck();});
  const views=()=>{metadataCheck();const values=caps.map(cap=>{const value=cap.read();metadataCheck();return value;});return values;};
  function derive(values:VerifiedQaIndexView[]){
    const first=values[0]!.descriptor;
    for(const [i,v]of values.entries()){
      const d=v.descriptor;
      if(v.descriptorDigest!==inputList[i]!.descriptorDigest||hash(canonical(d))!==v.descriptorDigest||d.spec.selectionDigest!==hash(canonical(v.selection))||d.indexDigest!==hash(canonical(v.index)))stop('CME_BINDING');
      if(d.spec.studentTargetDigest!==first.spec.studentTargetDigest||d.spec.baselineDigest!==first.spec.baselineDigest||d.spec.auditTargetBaselineDigest!==first.spec.auditTargetBaselineDigest||d.spec.purposeDigest!==first.spec.purposeDigest||d.source.tokenizerProfileDigest!==first.source.tokenizerProfileDigest)stop('CME_INCOMPATIBLE');
    }
    // Assemble the COMPLETE indexes first: rejected nodes can still connect a
    // cross-split family. Filtering PASS rows before assembly would lose that hold.
    const assembly=api.assemble(values.map(v=>v.index),values.map(v=>v.descriptor.indexDigest));
    const entries=new Map(values.flatMap((v,inputIndex)=>v.selection.entries.map(e=>{
      const indexed=v.index.entries.find(r=>r.unitId===e.unit.unitId);
      if(!indexed||indexed.sourceJobId!==v.descriptor.source.jobId||indexed.rowDigest!==e.rowDigest||indexed.split!==e.unit.split||canonical(indexed.rowRef)!==canonical(e.sourceRowRef))stop('CME_BINDING');
      return [canonical([v.descriptor.source.jobId,e.unit.unitId]),{v,e,indexed,inputIndex}] as const;
    })));
    if(entries.size!==assembly.rows.length)stop('CME_BINDING');
    const rows=assembly.rows.filter(r=>r.eligibleForNextExport).map(r=>{
      const source=entries.get(canonical([r.sourceJobId,r.unitId]));if(!source)stop('CME_BINDING');
      const {v,e,indexed,inputIndex}=source;
      if(r.rowDigest!==e.rowDigest||r.split!==e.unit.split||!v.eligibleRows.some(x=>x.caseId===e.caseId))stop('CME_BINDING');
      const binding={descriptorDigest:v.descriptorDigest,sourceJobId:r.sourceJobId,unitId:r.unitId,caseId:e.caseId,selectionDigest:v.descriptor.spec.selectionDigest,indexDigest:v.descriptor.indexDigest,rowDigest:r.rowDigest,exactDigest:indexed.exactDigest,split:r.split};
      return {metadata:Object.freeze({rowKey:hash(canonical(binding)),...binding}),inputIndex};
    });
    return rows;
  }
  try{
    const initial=views(),selected=derive(initial),rows=Object.freeze(selected.map(s=>s.metadata)),byKey=new Map(selected.map(s=>[s.metadata.rowKey,s]));
    const binding:MessagesSourceBinding=Object.freeze({version:'MessagesLiveSource/0.1',boundary:'TRUSTED_HOST_SOURCE_CLOSURE',sourceClosureDigest,inputs:Object.freeze(initial.map(v=>Object.freeze({descriptorDigest:v.descriptorDigest,sourceBuildDigest:v.descriptor.source.buildDigest,sourceProfileDigest:v.descriptor.source.profileDigest,qaProfileDigest:v.descriptor.spec.profileDigest,selectionDigest:v.descriptor.spec.selectionDigest,indexDigest:v.descriptor.indexDigest,purposeDigest:v.descriptor.spec.purposeDigest,studentTargetDigest:v.descriptor.spec.studentTargetDigest,baselineDigest:v.descriptor.spec.baselineDigest,auditTargetBaselineDigest:v.descriptor.spec.auditTargetBaselineDigest})))});
    for(const [i,input]of inputList.entries()){
      metadataCheck();const o=fields(input.body,['approvedTrainingRoot','sourceRuntimeRoot','sourceAuthorityPath','sourceSpec','key','admission'],['now']);
      if(!(o.key instanceof Uint8Array)||o.key.length!==32||typeof o.admission!=='function')stop('CME_BODY_AUTHORITY');
      const key=Buffer.from(o.key),v=initial[i]!;
      try{bodies.push(api.openQualityArchive({...input.body,sourceSpec:copyJson(o.sourceSpec) as unknown as BodyOptions['sourceSpec'],key,selection:v.selection,spec:v.descriptor.spec}));}
      finally{key.fill(0);}
    }
    check();
    return Object.freeze({binding,check,close,
      eligibleMetadata(){return guarded(()=>{check();const current=derive(views()).map(r=>r.metadata);if(canonical(current)!==canonical(rows))stop('CME_SOURCE_CHANGED');check();return rows;});},
      readEligible(rowKey:string){check();const selected=byKey.get(digest(rowKey));if(!selected)stop('CME_NOT_ELIGIBLE');
        return guarded(()=>{const body=bodies[selected.inputIndex]!,r=shape(copyJson(body.read(selected.metadata.caseId)),['rowDigest','prompt','response']);
          if(r.rowDigest!==selected.metadata.rowDigest||hash(canonical({prompt:r.prompt,response:r.response}))!==selected.metadata.exactDigest)stop('CME_BODY_BINDING');
          check();return Object.freeze({rowDigest:String(r.rowDigest),prompt:String(r.prompt),response:String(r.response)});
        });
      },
    });
  }catch(error){try{close();}catch{/* Preserve the primary cross-closure/source failure. */}throw error;}
}
