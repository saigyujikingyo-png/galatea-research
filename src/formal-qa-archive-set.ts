import { resolve } from 'node:path';
import { canonical,copyJson,digest,hash,id,integer,list,parseJson,shape,stop } from './wf1-json.ts';
import { readFormalControl } from './formal-teaching-plan.ts';
import { validateFormalQaScope } from './formal-qa-index.ts';
import type { FormalQaScope } from './formal-qa-index.ts';
import { freezeFormal } from './formal-teaching-types.ts';

export type FormalQaArchiveSetMember={archiveId:string;scopeDigest:string;descriptorDigest:string;custodyDigest:string};
export type FormalQaArchiveSet={version:'FormalQaArchiveSet/0.1';setId:string;lineageNamespace:string;members:FormalQaArchiveSetMember[]};
export type FormalQaArchiveSetRecord={version:'FormalQaArchiveSetRootApproval/0.1';qualification:'ROOT_APPROVED_FORMAL_ARCHIVE_SET';approvalId:string;revision:number;runtimeId:string;archiveSet:FormalQaArchiveSet;archiveSetDigest:string;scope:FormalQaScope;scopeDigest:string;exportId:string;validFrom:number;expiresAt:number};
export type FormalQaArchiveSetAuthority=Readonly<{check:()=>void;close:()=>void}>;
type Capability={check:()=>void;record:FormalQaArchiveSetRecord;recordDigest:string;authorize:<T>(operation:()=>T)=>T};
const authorities=new WeakMap<object,Capability>();
const sha=(v:unknown)=>hash(canonical(v));
/** Lookup only: caller JSON and callbacks cannot mint a set authority. */
export function formalArchiveSetCapability(handle:object){const cap=authorities.get(handle);if(!cap)stop('FQA_SET_CAPABILITY');return cap;}
export function validateFormalQaArchiveSet(input:unknown):FormalQaArchiveSet{
 const s=shape(copyJson(input),['version','setId','lineageNamespace','members']);if(s.version!=='FormalQaArchiveSet/0.1')stop('FQA_SET');id(s.setId);id(s.lineageNamespace);
 const members=list(s.members,8,1).map(v=>{const m=shape(v,['archiveId','scopeDigest','descriptorDigest','custodyDigest']);id(m.archiveId);for(const k of ['scopeDigest','descriptorDigest','custodyDigest'])digest(m[k]);return m;});
 for(const key of ['archiveId','scopeDigest','descriptorDigest','custodyDigest'])if(new Set(members.map(m=>m[key])).size!==members.length)stop('FQA_SET_DUPLICATE');return freezeFormal(s) as FormalQaArchiveSet;
}
/** The trusted launcher independently selects the Root record pin and current
 * grant path. The record predeclares the entire ordered cohort and union scope.
 * This cold authority neither reopens producer stores nor creates a ledger. */
export function openFormalArchiveSetAuthority(input:{recordPath:string;recordDigest:string;authorityPath:string;now?:()=>number}):FormalQaArchiveSetAuthority{
 const expected=digest(input.recordDigest),recordPath=input.recordPath,authorityPath=input.authorityPath,clock=input.now??Date.now;
 if(resolve(recordPath).toLowerCase()===resolve(authorityPath).toLowerCase())stop('FQA_SET_PATH');const first=readFormalControl(recordPath),grantFile=readFormalControl(authorityPath,16384);if(hash(first.bytes)!==expected)stop('FQA_SET_RECORD');
 const record=shape(parseJson(first.bytes.toString('utf8')),['version','qualification','approvalId','revision','runtimeId','archiveSet','archiveSetDigest','scope','scopeDigest','exportId','validFrom','expiresAt']) as FormalQaArchiveSetRecord;
 if(record.version!=='FormalQaArchiveSetRootApproval/0.1'||record.qualification!=='ROOT_APPROVED_FORMAL_ARCHIVE_SET')stop('FQA_SET_RECORD');id(record.approvalId);id(record.runtimeId);id(record.exportId);integer(record.revision,1);integer(record.validFrom);integer(record.expiresAt,record.validFrom+1,record.validFrom+86400000);
 const set=validateFormalQaArchiveSet(record.archiveSet),scope=validateFormalQaScope(record.scope,record.scopeDigest);if(sha(set)!==digest(record.archiveSetDigest)||set.lineageNamespace!==scope.lineageNamespace)stop('FQA_SET_SCOPE');freezeFormal(record);
 let closed=false,checking=false,authorizing=false,last=0;const close=()=>{closed=true;};
 const check=()=>{if(closed||checking){close();stop('FQA_SET_CLOSED');}checking=true;try{
  const began=integer(clock()),r=readFormalControl(recordPath),a=readFormalControl(authorityPath,16384);if(r.stamp!==first.stamp||hash(r.bytes)!==expected||a.stamp!==grantFile.stamp||!a.bytes.equals(grantFile.bytes))stop('FQA_SET_REPLACED');
  const g=shape(parseJson(a.bytes.toString('utf8')),['version','approvalId','revision','runtimeId','recordDigest','archiveSetDigest','scopeDigest','exportId','status','readAllowed','exportAllowed','validFrom','expiresAt']);
  if(g.version!=='FormalQaArchiveSetGrant/0.1'||g.recordDigest!==expected||g.status!=='ACTIVE'||g.readAllowed!==true||g.exportAllowed!==true)stop('FQA_SET_GRANT');for(const k of ['approvalId','revision','runtimeId','archiveSetDigest','scopeDigest','exportId','validFrom','expiresAt'] as const)if(g[k]!==record[k])stop('FQA_SET_GRANT');
  const ended=integer(clock());if(closed||began<last||ended<began||began<record.validFrom||ended>=record.expiresAt)stop('FQA_SET_TIME');last=ended;
 }catch(error){close();throw error;}finally{checking=false;}};
 const authorize=<T>(operation:()=>T):T=>{if(authorizing){close();stop('FQA_SET_REENTRY');}authorizing=true;try{check();const value=operation();check();return value;}catch(error){close();throw error;}finally{authorizing=false;}};
 check();const handle=Object.freeze({check,close});authorities.set(handle,Object.freeze({check,record,recordDigest:expected,authorize}));return handle;
}
