import { canonical,copyJson,digest,hash,id,list,oneOf,shape,stop } from './wf1-json.ts';
import { freezeFormal } from './formal-teaching-types.ts';

export type FormalQaScope={version:'FormalQaScope/0.1';scopeId:string;lineageNamespace:string;groups:{jobId:string;cycleId:string;productionSpecDigest:string;cycleSpecDigest:string;caseIds:string[]}[]};
export type FormalQaIndexRow={caseKey:string;jobId:string;caseId:string;familyId:string;roots:string[];split:'train'|'dev';rowDigest:string;exactDigest:string;normalizedDigest:string;promptDigest:string;qaDisposition:'PASS'|'HOLD'|'REJECT'|'UNCERTAIN';aggregateDigest:string;roles:{role:'emotion'|'chinese'|'independent-reviewer';status:'OPINION'|'FAILED'|'RECOVERY_UNKNOWN';opinionDigest:string|null}[]};
export type FormalQaIndex={version:'FormalQaIndex/0.1';scopeDigest:string;included:'ALL_FROZEN_REVIEW_CASES';rows:FormalQaIndexRow[]};
export const FORMAL_QA_INDEX_PROFILE=hash(canonical({version:'FormalQaIndex/0.1',groups:8,cases:4,scope:'ALL_FROZEN_REVIEW_CASES',comparison:'EXACT_NORMALIZED_PROMPT',lineage:'SHARED_NAMESPACE_FAMILY_ROOT_TRANSITIVE',representative:'FIRST_IN_COMPLETE_SCOPE',crossSplit:'HOLD_COMPONENT'}));
export const formalCaseKey=(jobId:string,caseId:string)=>hash(canonical({jobId,caseId}));
export function validateFormalQaScope(input:unknown,expectedDigest:string):FormalQaScope{
 const s=shape(copyJson(input),['version','scopeId','lineageNamespace','groups']);if(s.version!=='FormalQaScope/0.1'||hash(canonical(s))!==digest(expectedDigest))stop('FQA_SCOPE');id(s.scopeId);id(s.lineageNamespace);
 const groups=list(s.groups,8,1).map(v=>{const g=shape(v,['jobId','cycleId','productionSpecDigest','cycleSpecDigest','caseIds']);id(g.jobId);id(g.cycleId);digest(g.productionSpecDigest);digest(g.cycleSpecDigest);const cases=list(g.caseIds,4,4).map(id);if(new Set(cases).size!==4)stop('FQA_SCOPE');return g as FormalQaScope['groups'][number];});
 if(new Set(groups.map(g=>g.jobId)).size!==groups.length||new Set(groups.map(g=>g.cycleId)).size!==groups.length)stop('FQA_SCOPE');return freezeFormal(s) as FormalQaScope;
}
export function validateFormalQaIndex(input:unknown,scope:FormalQaScope):FormalQaIndex{
 const v=shape(copyJson(input),['version','scopeDigest','included','rows']);if(v.version!=='FormalQaIndex/0.1'||v.scopeDigest!==hash(canonical(scope))||v.included!=='ALL_FROZEN_REVIEW_CASES')stop('FQA_INDEX');
 const expected=scope.groups.flatMap(g=>g.caseIds.map(caseId=>({jobId:g.jobId,caseId}))),rows=list(v.rows,expected.length,expected.length);
 for(const [i,value]of rows.entries()){
  const r=shape(value,['caseKey','jobId','caseId','familyId','roots','split','rowDigest','exactDigest','normalizedDigest','promptDigest','qaDisposition','aggregateDigest','roles']),e=expected[i]!;
  if(r.jobId!==e.jobId||r.caseId!==e.caseId||r.caseKey!==formalCaseKey(e.jobId,e.caseId))stop('FQA_MEMBERSHIP');id(r.familyId);const roots=list(r.roots,32,1).map(id);if(new Set(roots).size!==roots.length)stop('FQA_LINEAGE');oneOf(r.split,['train','dev']);
  for(const k of ['rowDigest','exactDigest','normalizedDigest','promptDigest','aggregateDigest'])digest(r[k]);oneOf(r.qaDisposition,['PASS','HOLD','REJECT','UNCERTAIN']);
  for(const [j,value]of list(r.roles,3,3).entries()){const slot=shape(value,['role','status','opinionDigest']);if(slot.role!==['emotion','chinese','independent-reviewer'][j])stop('FQA_ROLES');oneOf(slot.status,['OPINION','FAILED','RECOVERY_UNKNOWN']);if(slot.status==='OPINION')digest(slot.opinionDigest);else if(slot.opinionDigest!==null||r.qaDisposition==='PASS')stop('FQA_ROLES');}
 }return freezeFormal(v) as FormalQaIndex;
}
/** Pure calculation only: this result is never an authority or a live reader. */
export function assembleFormalQaIndex(input:unknown,scopeInput:unknown,scopeDigest:string){
 const scope=validateFormalQaScope(scopeInput,scopeDigest),index=validateFormalQaIndex(input,scope),rows=index.rows,parents=rows.map((_,i)=>i),first=new Map<string,number>(),duplicates=new Map<number,number>();
 const root=(i:number):number=>parents[i]===i?i:parents[i]=root(parents[i]!);
 const link=(a:number,b:number)=>{const x=root(a),y=root(b);if(x!==y)parents[Math.max(x,y)]=Math.min(x,y);};
 for(const [i,r]of rows.entries())for(const key of ['family:'+r.familyId,...r.roots.map(x=>'root:'+x),'exact:'+r.exactDigest,'normalized:'+r.normalizedDigest,'prompt:'+r.promptDigest]){
  const prior=first.get(key);if(prior===undefined)first.set(key,i);else{link(i,prior);if(!key.startsWith('family:')&&!key.startsWith('root:'))duplicates.set(i,Math.min(duplicates.get(i)??prior,prior));}
 }
 const splits=new Map<number,Set<string>>();rows.forEach((r,i)=>{const k=root(i),s=splits.get(k)??new Set<string>();s.add(r.split);splits.set(k,s);});
 return freezeFormal({version:'FormalQaAssembly/0.1' as const,profileDigest:FORMAL_QA_INDEX_PROFILE,scopeDigest,indexDigest:hash(canonical(index)),rows:rows.map((r,i)=>({...r,component:rows[root(i)]!.caseKey,duplicateOf:duplicates.has(i)?rows[duplicates.get(i)!]!.caseKey:null,splitHold:splits.get(root(i))!.size>1,eligibleForNextExport:r.qaDisposition==='PASS'&&!duplicates.has(i)&&splits.get(root(i))!.size===1})),trainingReady:false as const,trainingJobPolicy:'NOT_AUTHORIZED' as const});
}
