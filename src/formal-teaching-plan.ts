import { closeSync,fstatSync,lstatSync,openSync,readSync,realpathSync } from 'node:fs';
import { dirname,isAbsolute,resolve } from 'node:path';
import { canonical,copyJson,digest,hash,id,integer,list,parseJson,shape,stop } from './wf1-json.ts';
import { HostAuthority,privateRoot } from './wf1-storage.ts';
import { freezeFormal } from './formal-teaching-types.ts';
import type { CycleChild,TeachingCycleSpec } from './teaching-cycle-types.ts';

export type FormalTeachingPlan={version:'FormalTeachingPlan/0.1';qualification:'ROOT_APPROVED_FORMAL_PLAN';children:CycleChild[];groupId:string;caseIds:string[];jobId:string;cycleId:string;contractDigest:string;purposeDigest:string;accounts:{main:string;emotion:string;dashscope:string};curriculumEvidenceDigest:string;sourceEvidenceDigest:string;approval:{approvalId:string;revision:number;runtimeId:string;validFrom:number;expiresAt:number}};
export type FormalPlanRecord={version:'FormalTeachingRootApproval/0.1';approvalId:string;revision:number;runtimeId:string;planDigest:string;cycleSpecDigest:string;scopeDigest:string;sourceAllowed:true;retainAllowed:true;generateAllowed:true;reviewAllowed:true;sealAllowed:true;validFrom:number;expiresAt:number};
export type FormalPlanAuthority=Readonly<{check:()=>void;close:()=>void}>;
type Capability={check:()=>void;plan:FormalTeachingPlan;record:FormalPlanRecord;assertSpec:(spec:TeachingCycleSpec)=>void;authorize:<T>(operation:()=>T)=>T};
const authorities=new WeakMap<object,Capability>();
/** Lookup never registers caller data or a caller-supplied authentication check. */
export function formalPlanCapability(handle:object):Capability{const cap=authorities.get(handle);if(!cap)stop('FTP_CAPABILITY');return cap;}
export function validateFormalTeachingPlan(input:unknown):FormalTeachingPlan{
 const p=shape(copyJson(input),['version','qualification','children','groupId','caseIds','jobId','cycleId','contractDigest','purposeDigest','accounts','curriculumEvidenceDigest','sourceEvidenceDigest','approval']);
 if(p.version!=='FormalTeachingPlan/0.1'||p.qualification!=='ROOT_APPROVED_FORMAL_PLAN')stop('FTP_PLAN');for(const k of ['groupId','jobId','cycleId'])id(p[k]);for(const k of ['contractDigest','purposeDigest','curriculumEvidenceDigest','sourceEvidenceDigest'])digest(p[k]);
 const cases=list(p.caseIds,4,4).map(id);if(new Set(cases).size!==4)stop('FTP_PLAN');const c=shape(list(p.children,1,1)[0],['childId','microRound','shard','plannedUnits','productionSpecDigest']);id(c.childId);digest(c.productionSpecDigest);if(c.microRound!==0||c.shard!==0||c.plannedUnits!==4)stop('FTP_PLAN');
 const a=shape(p.accounts,['main','emotion','dashscope']);Object.values(a).forEach(id);const r=shape(p.approval,['approvalId','revision','runtimeId','validFrom','expiresAt']);id(r.approvalId);id(r.runtimeId);integer(r.revision,1);integer(r.validFrom);integer(r.expiresAt,Number(r.validFrom)+1,Number(r.validFrom)+86400000);return freezeFormal(p) as FormalTeachingPlan;
}
/** Bounded independent control input. Identity is checked around the read;
 * symlinks, hard links and changing files cannot become current authority. */
export function readFormalControl(path:string,max=262144){
 const samePath=(a:string,b:string)=>process.platform==='win32'?a.toLowerCase()===b.toLowerCase():a===b;
 if(!isAbsolute(path)||!samePath(realpathSync.native(path),resolve(path)))stop('FTP_PATH');privateRoot(dirname(path));
 const a=lstatSync(path,{bigint:true});if(!a.isFile()||a.isSymbolicLink()||a.nlink!==1n||a.size<1n||a.size>BigInt(max))stop('FTP_FILE');
 const stamp=(s:typeof a)=>[s.dev,s.ino,s.size,s.mtimeNs,s.ctimeNs].join(':');const fd=openSync(path,'r');try{if(stamp(fstatSync(fd,{bigint:true}))!==stamp(a))stop('FTP_FILE_CHANGED');const buffer=Buffer.alloc(Number(a.size)+1);let size=0,n=0;while(size<buffer.length&&(n=readSync(fd,buffer,size,buffer.length-size,null))>0)size+=n;if(size!==Number(a.size)||stamp(fstatSync(fd,{bigint:true}))!==stamp(a)||stamp(lstatSync(path,{bigint:true}))!==stamp(a))stop('FTP_FILE_CHANGED');return {bytes:buffer.subarray(0,size),stamp:stamp(a)};}finally{closeSync(fd);}
}
/** Only the trusted launcher selects these independent paths and expected pins.
 * This is local custody authentication, never remote attestation. */
export function openFormalPlanAuthority(input:{plan:FormalTeachingPlan;recordPath:string;recordDigest:string;authorityPath:string;cycleSpecDigest:string;scopeDigest:string;now?:()=>number}):FormalPlanAuthority{
 const plan=validateFormalTeachingPlan(input.plan),expected=digest(input.recordDigest),specDigest=digest(input.cycleSpecDigest),scopeDigest=digest(input.scopeDigest),recordPath=input.recordPath,authorityPath=input.authorityPath,clock=input.now??Date.now;
 if(resolve(recordPath).toLowerCase()===resolve(authorityPath).toLowerCase())stop('FTP_PATH');const first=readFormalControl(recordPath),initialAuthority=readFormalControl(authorityPath,16384);if(hash(first.bytes)!==expected)stop('FTP_RECORD');
 const record=shape(parseJson(first.bytes.toString('utf8')),['version','approvalId','revision','runtimeId','planDigest','cycleSpecDigest','scopeDigest','sourceAllowed','retainAllowed','generateAllowed','reviewAllowed','sealAllowed','validFrom','expiresAt']) as FormalPlanRecord;
 if(record.version!=='FormalTeachingRootApproval/0.1'||record.planDigest!==hash(canonical(plan))||record.cycleSpecDigest!==specDigest||record.scopeDigest!==scopeDigest)stop('FTP_RECORD');
 for(const k of ['approvalId','revision','runtimeId','validFrom','expiresAt'] as const)if(record[k]!==plan.approval[k])stop('FTP_RECORD');for(const k of ['sourceAllowed','retainAllowed','generateAllowed','reviewAllowed','sealAllowed'] as const)if(record[k]!==true)stop('FTP_RIGHTS');freezeFormal(record);
 const host=new HostAuthority(authorityPath,record.approvalId,clock);let closed=false,checking=false,authorizing=false,last=0;const close=()=>{closed=true;};
 const check=()=>{if(closed||checking){close();stop('FTP_CLOSED');}checking=true;try{
  const began=integer(clock()),r=readFormalControl(recordPath),a=readFormalControl(authorityPath,16384);if(r.stamp!==first.stamp||hash(r.bytes)!==expected||a.stamp!==initialAuthority.stamp||!a.bytes.equals(initialAuthority.bytes))stop('FTP_REPLACED');
  const ended=integer(clock()),current=host.read(ended);if(closed||began<last||ended<began||ended<record.validFrom||ended>=record.expiresAt||current.revision!==record.revision||current.runtimeId!==record.runtimeId||current.expiresAt!==record.expiresAt||current.head!==expected)stop('FTP_AUTHORITY');last=ended;
 }catch(error){close();throw error;}finally{checking=false;}};
 const assertSpec=(spec:TeachingCycleSpec)=>{check();if(spec.version!=='FormalTeachingCycle/0.2'||hash(canonical(spec))!==specDigest||spec.planDigest!==record.planDigest||spec.cycleId!==plan.cycleId||spec.runtimeId!==record.runtimeId||spec.createdAt<record.validFrom||spec.expiresAt>record.expiresAt){close();stop('FTP_SPEC');}};
 const authorize=<T>(operation:()=>T):T=>{if(authorizing){close();stop('FTP_REENTRY');}authorizing=true;try{check();return host.dispatch(expected,()=>{check();const value=operation();check();return value;});}catch(error){close();throw error;}finally{authorizing=false;}};
 check();const handle=Object.freeze({check,close});authorities.set(handle,Object.freeze({check,plan,record,assertSpec,authorize}));return handle;
}
