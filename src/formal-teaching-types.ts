import { canonical,copyJson,digest,hash,id,integer,list,oneOf,parseJson,shape,stop,text } from './wf1-json.ts';
import { computeFormal,verifyFormal,VERIFIER_CATALOG } from './wf1-verifier.ts';
import { FORMAL_TEACHER_PROFILE_DIGEST,formalTeacherRoute,prepareFormalTeacherRequest } from './formal-teacher-routes.ts';
import type { FormalTeacherRequest } from './formal-teacher-routes.ts';
import type { FormalTeacherResult,FormalReviewSnapshot } from './formal-teacher-transport.ts';
import type { FormalCandidateReceipt } from './formal-candidate-intake.ts';
import type { ScopedRef } from './corpus-production-types.ts';
import { artifactRef } from './wf1-contract.ts';
import type { ArtifactRef } from './wf1-types.ts';
import type { Json,FormalEvidence } from './wf1-types.ts';

export const FORMAL_REVIEW_ROLES=Object.freeze(['emotion','chinese','independent-reviewer'] as const);
export type FormalReviewRole=typeof FORMAL_REVIEW_ROLES[number];
export const FORMAL_TEACHING_PROFILE=Object.freeze({version:'FormalTeachingGroup/0.1',cases:4,source:'main',roles:FORMAL_REVIEW_ROLES,independentRoleApplicable:true,minimumApplicablePasses:1,teacherProfileDigest:FORMAL_TEACHER_PROFILE_DIGEST,output:'QA_ONLY',replay:'NEVER',verifierCatalogDigest:hash(canonical(VERIFIER_CATALOG)),verifierBuild:verifyFormal({verifier:'rational.evaluate.v1',input:{op:'value',numerator:'0',denominator:'1'}},{numerator:'0',denominator:'1'}).verifierBuild});
export const FORMAL_PRODUCTION_PROFILE=hash(canonical({version:'CorpusProduction/0.3',group:FORMAL_TEACHING_PROFILE}));
export const FORMAL_QA_PROFILE=hash(canonical({version:'CorpusQualityAudit/0.3',group:FORMAL_TEACHING_PROFILE}));
export const FORMAL_EXIT=Object.freeze({receiverEligible:false,exportEligible:false,trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'} as const);
export function freezeFormal<T>(v:T):T{if(v!==null&&typeof v==='object'){Object.values(v).forEach(freezeFormal);Object.freeze(v);}return v;}
export type FormalCase={caseId:string;question:string;familyId:string;roots:string[];split:'train'|'dev';sourceFamily:'deepseek';applicability:Record<FormalReviewRole,{applicable:boolean;reason:string}>;verifier:null|{spec:Json;expected:Json}};
export type FormalGroup={version:'FormalTeachingGroup/0.1';groupId:string;approvedContext:string;objective:string;generationInstructions:string;cases:FormalCase[];rubrics:Record<FormalReviewRole,string>;profileDigest:string};
type Common={buildDigest:string;storageBindingDigest:string;authorityRevision:number;runtimeId:string;createdAt:number;expiresAt:number;contract:FormalGroup;contractDigest:string;purposeDigest:string;accounts:{main:string;emotion:string;dashscope:string}};
export type FormalProductionSpec=Common&{version:'CorpusProduction/0.3';profileDigest:string;jobId:string};
export type FormalAuditSpec=Common&{version:'CorpusQualityAudit/0.3';profileDigest:string;auditId:string;source:{jobId:string;specDigest:string;committedHead:string;incomingDigest:string}};
export type FormalPurposeManifest={version:'CorpusQualityPurposes/0.2';revision:string;grants:{grantId:string;route:{provider:string;model:string;service:string;accountType:'api';accountRef:string};purpose:'generate'|'review';decision:'ALLOW'|'DENY'|'UNKNOWN';termsEvidence:{ref:string;version:string;digest:string};parentGrantIds:string[]}[]};
export type FormalAdmission={contractDigest:string;sourceAllowed:boolean;retainAllowed:boolean;purposes:FormalPurposeManifest};
export type FormalCandidate={caseId:string;prompt:string;response:string;target:string};
export type FormalOpinion={caseId:string;inputDigest:string;rubricDigest:string;disposition:'PASS'|'REJECT'|'HOLD'|'UNCERTAIN'|'N/A';reason:string;notes:string};
export type FormalAggregate={caseId:string;disposition:'PASS'|'REJECT'|'HOLD'|'UNCERTAIN';factualTruth:'UNKNOWN';verifier:FormalEvidence|null;opinionDigests:Record<FormalReviewRole,string|null>}&typeof FORMAL_EXIT;
export type FormalAttempt={id:string;role:'main'|FormalReviewRole;bucket:string;requestRef:ScopedRef;requestDigest:string;consumedAt:number;settledAt:number|null;result:FormalTeacherResult|null;incoming:FormalCandidateReceipt|null;review:FormalReviewSnapshot|null;recovery:'RECOVERY_UNKNOWN'|null};
export type FormalProductionState={version:'FormalProductionState/0.3';spec:FormalProductionSpec;status:'ACTIVE'|'COMPLETED';attempts:FormalAttempt[];items:{caseId:string;status:'PENDING'|'INCOMING_UNVERIFIED'|'QUARANTINED'}[]};
export type FormalOpinionSlot={status:'PENDING'|'FAILED'|'RECOVERY_UNKNOWN'|'OPINION';attemptId:string|null;opinion:FormalOpinion|null};
export type FormalAuditState={version:'FormalAuditState/0.3';spec:FormalAuditSpec;status:'ACTIVE'|'COMPLETED';attempts:FormalAttempt[];items:{caseId:string;roles:Record<FormalReviewRole,FormalOpinionSlot>;aggregate:FormalAggregate|null}[]};
export type FormalEvent={version:'FormalStoreEvent/0.3';kind:'INIT'|'CONSUME'|'SETTLE'|'RECOVER_UNKNOWN'|'PROJECT'|'AGGREGATE'|'FINISH';data:Json};

export function validateFormalGroup(input:unknown):FormalGroup{
 const g=shape(copyJson(input),['version','groupId','approvedContext','objective','generationInstructions','cases','rubrics','profileDigest']);
 if(g.version!=='FormalTeachingGroup/0.1'||g.profileDigest!==hash(canonical(FORMAL_TEACHING_PROFILE)))stop('FTG_PROFILE');id(g.groupId);text(g.approvedContext,4096);text(g.objective,2048);text(g.generationInstructions,2048);
 const rubrics=shape(g.rubrics,FORMAL_REVIEW_ROLES);for(const role of FORMAL_REVIEW_ROLES)text(rubrics[role],2048);
 const families=new Map<string,string>(),roots=new Map<string,string>();
 const cases=list(g.cases,4,4).map(value=>{const c=shape(value,['caseId','question','familyId','roots','split','sourceFamily','applicability','verifier']);id(c.caseId);text(c.question,2048);id(c.familyId);oneOf(c.split,['train','dev']);if(c.sourceFamily!=='deepseek')stop('FTG_LINEAGE');
  const rs=list(c.roots,8,1).map(id);if(new Set(rs).size!==rs.length)stop('FTG_LINEAGE');const f=String(c.familyId),split=String(c.split);if(families.has(f)&&families.get(f)!==split)stop('FTG_LINEAGE');families.set(f,split);for(const r of rs){if(roots.has(r)&&roots.get(r)!==f)stop('FTG_LINEAGE');roots.set(r,f);}
  const applicability=shape(c.applicability,FORMAL_REVIEW_ROLES);for(const role of FORMAL_REVIEW_ROLES){const a=shape(applicability[role],['applicable','reason']);if(typeof a.applicable!=='boolean'||role==='independent-reviewer'&&!a.applicable)stop('FTG_APPLICABILITY');text(a.reason,512,a.applicable?0:1);if(formalTeacherRoute(role).modelFamily===c.sourceFamily)stop('FTG_LINEAGE');}
  if(c.verifier!==null){const v=shape(c.verifier,['spec','expected']);copyJson(v.spec);copyJson(v.expected);}
  return c as FormalCase;});if(new Set(cases.map(c=>c.caseId)).size!==4)stop('FTG_CASES');return freezeFormal(g as FormalGroup);
}
function common(input:unknown,qa:boolean){
 const s=shape(copyJson(input),['version','profileDigest',qa?'auditId':'jobId','buildDigest','storageBindingDigest','authorityRevision','runtimeId','createdAt','expiresAt','contract','contractDigest','purposeDigest','accounts',...(qa?['source']:[])]);
 if(s.version!==(qa?'CorpusQualityAudit/0.3':'CorpusProduction/0.3')||s.profileDigest!==(qa?FORMAL_QA_PROFILE:FORMAL_PRODUCTION_PROFILE))stop('FTG_PROFILE');id(s[qa?'auditId':'jobId']);id(s.runtimeId);integer(s.authorityRevision,1);integer(s.createdAt);integer(s.expiresAt,Number(s.createdAt)+1,Number(s.createdAt)+86400000);
 for(const field of ['buildDigest','storageBindingDigest','contractDigest','purposeDigest'])digest(s[field]);const c=validateFormalGroup(s.contract);if(hash(canonical(c))!==s.contractDigest)stop('FTG_CONTRACT');const a=shape(s.accounts,['main','emotion','dashscope']);Object.values(a).forEach(id);
 if(qa){const source=shape(s.source,['jobId','specDigest','committedHead','incomingDigest']);id(source.jobId);for(const key of ['specDigest','committedHead','incomingDigest'])digest(source[key]);}
 return freezeFormal(s);
}
export const validateFormalProductionSpec=(v:unknown)=>common(v,false) as FormalProductionSpec;
export const validateFormalAuditSpec=(v:unknown)=>common(v,true) as FormalAuditSpec;
export function checkFormalAdmission(spec:Common,input:unknown){
 const a=shape(copyJson(input),['contractDigest','sourceAllowed','retainAllowed','purposes']);if(a.contractDigest!==spec.contractDigest||a.sourceAllowed!==true||a.retainAllowed!==true)stop('FTG_RIGHTS');
 const p=shape(a.purposes,['version','revision','grants']);if(p.version!=='CorpusQualityPurposes/0.2'||hash(canonical(p))!==spec.purposeDigest)stop('FTG_PURPOSE');id(p.revision);
 const grants=list(p.grants,32,4).map(v=>{const g=shape(v,['grantId','route','purpose','decision','termsEvidence','parentGrantIds']);id(g.grantId);const r=shape(g.route,['provider','model','service','accountType','accountRef']);id(r.accountRef);text(r.provider,32);text(r.model,128);text(r.service,128);if(r.accountType!=='api')stop('FTG_PURPOSE');oneOf(g.purpose,['generate','review']);oneOf(g.decision,['ALLOW','DENY','UNKNOWN']);const e=shape(g.termsEvidence,['ref','version','digest']);text(e.ref,2048);text(e.version,128);digest(e.digest);list(g.parentGrantIds,16).forEach(id);return g as FormalPurposeManifest['grants'][number];});if(new Set(grants.map(g=>g.grantId)).size!==grants.length)stop('FTG_PURPOSE');
 const visit=(grant:string,active:Set<string>)=>{if(active.has(grant))stop('FTG_PURPOSE');const g=grants.find(v=>v.grantId===grant);if(!g||g.decision!=='ALLOW')stop('FTG_PURPOSE');active.add(grant);for(const parent of g.parentGrantIds)visit(parent,active);active.delete(grant);};
 for(const role of ['main',...FORMAL_REVIEW_ROLES] as const){const r=formalTeacherRoute(role),matches=grants.filter(g=>canonical(g.route)===canonical(formalPurposeRoute(role,formalAccount(spec,role)))&&g.purpose===(role==='main'?'generate':'review'));if(matches.length!==1)stop('FTG_PURPOSE');visit(matches[0]!.grantId,new Set());}
}
export const formalPurposeRoute=(role:'main'|FormalReviewRole,accountRef:string)=>{const r=formalTeacherRoute(role);return {provider:r.provider,model:r.model,service:r.provider==='deepseek'?'deepseek-official-api':r.provider==='minimax'?'minimax-official-api':'dashscope-compatible-api',accountType:'api' as const,accountRef};};
export const formalAccount=(s:Common,role:'main'|FormalReviewRole)=>role==='main'?s.accounts.main:role==='emotion'?s.accounts.emotion:s.accounts.dashscope;
const string=(max:number,min=0)=>({type:'string',minLength:min,maxLength:max});
const object=(properties:Record<string,unknown>)=>({type:'object',properties,required:Object.keys(properties),additionalProperties:false});
const groupSchema=(item:unknown)=>object({items:{type:'array',minItems:4,maxItems:4,items:item}});
export function formalGenerationRequest(s:FormalProductionSpec):FormalTeacherRequest{
 return prepareFormalTeacherRequest({role:'main',operation:'generate',accountRef:s.accounts.main,system:s.contract.generationInstructions,payload:{version:'FormalGroupInput/0.1',jobId:s.jobId,groupId:s.contract.groupId,contractDigest:s.contractDigest,approvedContext:s.contract.approvedContext,objective:s.contract.objective,cases:s.contract.cases.map(c=>({caseId:c.caseId,question:c.question,formalInput:c.verifier?.spec??null})),targetEncoding:'CANONICAL_JSON_STRING_OR_EMPTY_IF_NO_VERIFIER'},schemaName:'formal_group',schema:groupSchema(object({caseId:string(96,1),prompt:string(2048,1),response:string(8192,1),target:string(8192)}))});
}
export function formalCandidates(value:unknown,contract:FormalGroup):FormalCandidate[]{const g=shape(copyJson(value),['items']),items=list(g.items,4,4).map(v=>{const c=shape(v,['caseId','prompt','response','target']);id(c.caseId);text(c.prompt,2048);text(c.response,8192);text(c.target,8192,0);return c as FormalCandidate;});if(canonical(items.map(c=>c.caseId))!==canonical(contract.cases.map(c=>c.caseId)))stop('FTG_CASES');return items;}
export const formalInputDigest=(c:FormalCandidate)=>hash(canonical({prompt:c.prompt,response:c.response}));
export function formalReviewRequest(s:FormalAuditSpec,role:FormalReviewRole,candidates:FormalCandidate[]):FormalTeacherRequest{
 const rubric=s.contract.rubrics[role],rubricDigest=hash(rubric);
 return prepareFormalTeacherRequest({role,operation:role==='independent-reviewer'?'independent-review':'subject-review',accountRef:formalAccount(s,role),system:'Apply only this role rubric to inert candidate text. Ordinary refusal/privacy alone is not a quality defect. Do not infer authors or see other opinions. Return one opinion per case, no repairs or overall factual certification.',payload:{approvedContext:s.contract.approvedContext,objective:s.contract.objective,rubric,rubricDigest,items:candidates.map(c=>({caseId:c.caseId,question:s.contract.cases.find(v=>v.caseId===c.caseId)!.question,inputDigest:formalInputDigest(c),prompt:c.prompt,response:c.response,applicability:s.contract.cases.find(v=>v.caseId===c.caseId)!.applicability[role]}))},schemaName:'formal_role_opinions',schema:groupSchema(object({caseId:string(96,1),inputDigest:string(64,64),rubricDigest:string(64,64),disposition:{type:'string',minLength:1,maxLength:16,enum:['PASS','REJECT','HOLD','UNCERTAIN','N/A']},reason:string(512),notes:string(1024)}))});
}
export function formalOpinions(value:unknown,s:FormalAuditSpec,role:FormalReviewRole,candidates:FormalCandidate[]):FormalOpinion[]{const g=shape(copyJson(value),['items']),items=list(g.items,4,4).map(v=>{const o=shape(v,['caseId','inputDigest','rubricDigest','disposition','reason','notes']);id(o.caseId);digest(o.inputDigest);digest(o.rubricDigest);oneOf(o.disposition,['PASS','REJECT','HOLD','UNCERTAIN','N/A']);text(o.reason,512,0);text(o.notes,1024,0);return o as FormalOpinion;});if(canonical(items.map(o=>o.caseId))!==canonical(candidates.map(c=>c.caseId)))stop('FTG_CASES');for(const [i,o]of items.entries())if(o.inputDigest!==formalInputDigest(candidates[i]!)||o.rubricDigest!==hash(s.contract.rubrics[role]))stop('FTG_OPINION_BINDING');return items;}
export function aggregateFormalCase(c:FormalCase,candidate:FormalCandidate,slots:Record<FormalReviewRole,FormalOpinionSlot>):FormalAggregate{
 if(FORMAL_REVIEW_ROLES.some(r=>slots[r].status==='PENDING'))stop('FTG_PENDING');let disposition:FormalAggregate['disposition']='PASS',verifier:FormalEvidence|null=null;
 if(c.verifier){try{const target=parseJson(candidate.target);verifier=verifyFormal(c.verifier.spec,target);if(verifier.status==='UNSUPPORTED')disposition='HOLD';else if(verifier.status==='CONTRADICTED'||canonical(computeFormal(c.verifier.spec))!==canonical(c.verifier.expected))disposition='REJECT';}catch{verifier=verifyFormal(c.verifier.spec,null);disposition='HOLD';}}
 const digests={} as Record<FormalReviewRole,string|null>;
 for(const role of FORMAL_REVIEW_ROLES){const slot=slots[role],o=slot.opinion,a=c.applicability[role];digests[role]=o?hash(canonical(o)):null;
  if(o?.disposition==='REJECT'){disposition='REJECT';continue;}if(disposition==='REJECT')continue;
  if(slot.status!=='OPINION'||!o||a.applicable&&o.disposition==='N/A'||!a.applicable&&(o.disposition!=='N/A'||o.reason!==a.reason)||o.disposition==='HOLD'){disposition='HOLD';continue;}
  if(o.disposition==='UNCERTAIN'&&disposition!=='HOLD')disposition='UNCERTAIN';
 }
 if(disposition==='PASS'&&!FORMAL_REVIEW_ROLES.some(role=>c.applicability[role].applicable&&slots[role].status==='OPINION'&&slots[role].opinion?.disposition==='PASS'))disposition='HOLD';
 return {caseId:c.caseId,disposition,factualTruth:'UNKNOWN',verifier,opinionDigests:digests,...FORMAL_EXIT};
}
export const freshFormalAttempt=(id:string,role:FormalAttempt['role'],bucket:string,requestRef:ScopedRef,request:FormalTeacherRequest,now:number):FormalAttempt=>({id,role,bucket,requestRef,requestDigest:hash(canonical(request)),consumedAt:now,settledAt:null,result:null,incoming:null,review:null,recovery:null});
export function reduceFormalProduction(current:FormalProductionState|null,e:FormalEvent,s:FormalProductionSpec):FormalProductionState{
 shape(e,['version','kind','data']);if(e.version!=='FormalStoreEvent/0.3')stop('FTG_EVENT');const d=e.data as Record<string,Json>;
 if(e.kind==='INIT'){if(current||canonical(d)!==canonical({spec:s}))stop('FTG_INIT');return {version:'FormalProductionState/0.3',spec:s,status:'ACTIVE',attempts:[],items:s.contract.cases.map(c=>({caseId:c.caseId,status:'PENDING'}))};}
 if(!current)stop('FTG_STATE');const state=structuredClone(current);
 if(e.kind==='CONSUME'){if(state.status!=='ACTIVE'||state.attempts.length)stop('FTG_ONCE');const a=validateFormalAttempt(d,s);if(a.id!=='generate:'+s.contract.groupId||a.role!=='main'||a.settledAt!==null||a.result||a.incoming||a.review||a.recovery)stop('FTG_ATTEMPT');state.attempts.push(a);}
 else if(e.kind==='SETTLE'||e.kind==='RECOVER_UNKNOWN'){if(e.kind==='RECOVER_UNKNOWN')shape(d,['id','at']);const a=state.attempts[0];if(!a||a.id!==d.id||a.settledAt!==null)stop('FTG_ONCE');a.settledAt=integer(d.at,a.consumedAt);if(e.kind==='RECOVER_UNKNOWN')a.recovery='RECOVERY_UNKNOWN';else{shape(d,['id','at','result','incoming']);a.result=copyJson(d.result) as FormalTeacherResult|null;a.incoming=copyJson(d.incoming) as FormalCandidateReceipt|null;if(a.incoming&&a.result?.outcome!=='VALIDATED')stop('FTG_SOURCE_BINDING');}}
 else if(e.kind==='PROJECT'){shape(d,[]);if(state.attempts[0]?.settledAt===null||!state.attempts.length)stop('FTG_PENDING');for(const i of state.items)i.status=state.attempts[0]!.incoming?'INCOMING_UNVERIFIED':'QUARANTINED';}
 else if(e.kind==='FINISH'){shape(d,[]);if(state.status!=='ACTIVE')stop('FTG_ONCE');if(state.items.some(i=>i.status==='PENDING')||state.attempts.some(a=>a.settledAt===null))stop('FTG_PENDING');state.status='COMPLETED';}else stop('FTG_EVENT');return state;
}
export function reduceFormalAudit(current:FormalAuditState|null,e:FormalEvent,s:FormalAuditSpec):FormalAuditState{
 shape(e,['version','kind','data']);if(e.version!=='FormalStoreEvent/0.3')stop('FTG_EVENT');const d=e.data as Record<string,Json>;
 if(e.kind==='INIT'){if(current||canonical(d)!==canonical({spec:s}))stop('FTG_INIT');return {version:'FormalAuditState/0.3',spec:s,status:'ACTIVE',attempts:[],items:s.contract.cases.map(c=>({caseId:c.caseId,roles:Object.fromEntries(FORMAL_REVIEW_ROLES.map(r=>[r,{status:'PENDING',attemptId:null,opinion:null}])) as Record<FormalReviewRole,FormalOpinionSlot>,aggregate:null}))};}
 if(!current)stop('FTG_STATE');const state=structuredClone(current);
 if(e.kind==='CONSUME'){const a=validateFormalAttempt(d,s);oneOf(a.role,FORMAL_REVIEW_ROLES);if(state.status!=='ACTIVE'||state.attempts.some(v=>v.id===a.id||v.role===a.role)||a.id!=='review:'+a.role+':'+s.contract.groupId||a.settledAt!==null||a.result||a.incoming||a.review||a.recovery)stop('FTG_ONCE');state.attempts.push(a);}
 else if(e.kind==='SETTLE'||e.kind==='RECOVER_UNKNOWN'){if(e.kind==='RECOVER_UNKNOWN')shape(d,['id','at']);const a=state.attempts.find(a=>a.id===d.id);if(!a||a.settledAt!==null)stop('FTG_ONCE');a.settledAt=integer(d.at,a.consumedAt);if(e.kind==='RECOVER_UNKNOWN')a.recovery='RECOVERY_UNKNOWN';else{shape(d,['id','at','result','review']);a.result=copyJson(d.result) as FormalTeacherResult|null;a.review=copyJson(d.review) as FormalReviewSnapshot|null;if(a.review&&a.result?.outcome!=='VALIDATED')stop('FTG_REVIEW_BINDING');}}
 else if(e.kind==='PROJECT'){shape(d,['role','opinions']);const role=oneOf(d.role,FORMAL_REVIEW_ROLES),a=state.attempts.find(a=>a.role===role);if(!a||a.settledAt===null)stop('FTG_PENDING');const opinions=d.opinions as unknown as FormalOpinion[]|null;if(!!opinions!==!!a.review)stop('FTG_OPINION_BINDING');for(const i of state.items){const next:FormalOpinionSlot={status:opinions?'OPINION':a.recovery?'RECOVERY_UNKNOWN':'FAILED',attemptId:a.id,opinion:opinions?.find(o=>o.caseId===i.caseId)??null};if(i.roles[role].status!=='PENDING'&&canonical(i.roles[role])!==canonical(next))stop('FTG_ONCE');i.roles[role]=next;}}
 else if(e.kind==='AGGREGATE'){shape(d,['aggregate']);const a=d.aggregate as unknown as FormalAggregate,i=state.items.find(i=>i.caseId===a.caseId);if(!i||i.aggregate||FORMAL_REVIEW_ROLES.some(r=>i.roles[r].status==='PENDING'))stop('FTG_ONCE');i.aggregate=a;}
 else if(e.kind==='FINISH'){shape(d,[]);if(state.status!=='ACTIVE')stop('FTG_ONCE');if(state.items.some(i=>!i.aggregate)||state.attempts.some(a=>a.settledAt===null))stop('FTG_PENDING');state.status='COMPLETED';}else stop('FTG_EVENT');return state;
}

function validateFormalAttempt(input:unknown,s:Common):FormalAttempt{
 const a=shape(copyJson(input),['id','role','bucket','requestRef','requestDigest','consumedAt','settledAt','result','incoming','review','recovery']);id(a.id);oneOf(a.role,['main',...FORMAL_REVIEW_ROLES]);if(typeof a.bucket!=='string'||!/^attempt-[0-3]$/.test(a.bucket))stop('FTG_BUCKET');const r=shape(a.requestRef,['bucket','ref']);if(r.bucket!==a.bucket)stop('FTG_BUCKET');const ref=artifactRef(r.ref);if(ref.kind!=='formal-teacher-request'||ref.partition!=='train')stop('FTG_REQUEST_BINDING');digest(a.requestDigest);integer(a.consumedAt,s.createdAt,s.expiresAt-1);return a as FormalAttempt;
}
/** Recomputes preserved provenance against the pinned request and original retained final. This does not issue a live source. */
export function requireFormalResultBinding(request:FormalTeacherRequest,result:FormalTeacherResult,finalText:string,binding:unknown){
 const route=formalTeacherRoute(request.input.role),ref=result.finalRef;if(!ref||result.outcome!=='VALIDATED'||result.requestedModel!==route.model||result.returnedModel!==route.model)stop('FTG_RESULT_BINDING');
 const expected={version:'FormalGenerationBinding/0.1',transportLane:result.transportLane,role:request.input.role,operation:request.input.operation,provider:route.provider,endpoint:route.endpoint,modelFamily:route.modelFamily,requestedModel:route.model,returnedModel:route.model,accountRef:request.input.accountRef,request:{version:request.version,digest:hash(canonical(request)),profileDigest:request.profileDigest,payloadDigest:request.payloadDigest,schemaDigest:request.schemaDigest,bodyDigest:request.bodyDigest},final:{artifact:ref,bytes:Buffer.byteLength(finalText),digest:hash(finalText),valueDigest:hash(canonical(result.value))}};
 if(canonical(binding)!==canonical(expected))stop('FTG_RESULT_BINDING');
}
export function checkRetainedFormalResult(result:FormalTeacherResult,request:FormalTeacherRequest,read:(ref:ArtifactRef)=>Buffer){
 const r=shape(result,['outcome','diagnostic','transportLane','httpStatus','requestedModel','returnedModel','usage','rawRef','reasoningRef','finalRef','value','retryAfterMs','retryAfterStatus']);oneOf(r.outcome,['VALIDATED','FAILED','NOT_SENT','SUBMIT_UNKNOWN']);oneOf(r.transportLane,['NATIVE_FETCH','SYNTHETIC_FIXTURE']);oneOf(r.retryAfterStatus,['MISSING','VALID','INVALID']);if(r.requestedModel!==formalTeacherRoute(request.input.role).model)stop('FTG_RESULT_BINDING');if(r.httpStatus!==null)integer(r.httpStatus,100,599);if(r.retryAfterMs!==null)integer(r.retryAfterMs);for(const [key,kind]of [['rawRef','provider-raw'],['reasoningRef','native-reasoning'],['finalRef','native-final']] as const)if(r[key]){const ref=artifactRef(r[key]);if(ref.partition!=='train'||ref.kind!==kind)stop('FTG_RESULT_BINDING');read(ref);}
 if(r.outcome==='VALIDATED'&&(!r.rawRef||!r.finalRef||r.httpStatus===null||Number(r.httpStatus)<200||Number(r.httpStatus)>299||r.returnedModel!==r.requestedModel))stop('FTG_RESULT_BINDING');
}
