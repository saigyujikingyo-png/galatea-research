import { isFormalCycle } from './teaching-cycle-types.ts';
import { canonical,hash,stop } from './wf1-json.ts';
import { ProductionStore } from './corpus-production-store.ts';
import { QualityAuditStore } from './corpus-qa-store.ts';
import { TeachingCycleStore } from './teaching-cycle-store.ts';
import { CorpusResourceScheduler } from './corpus-resource-scheduler.ts';
import { cycleAuditId } from './teaching-cycle-types.ts';
import { formalGenerationRequest,formalReviewRequest,FORMAL_EXIT,freezeFormal } from './formal-teaching-types.ts';
import type { FormalProductionSpec,FormalAuditSpec } from './formal-teaching-types.ts';
import { formalTeacherAccount } from './formal-teacher-routes.ts';
import type { FormalTeacherTransport } from './formal-teacher-transport.ts';
import type { CurriculumPlan,CycleOwner,ChildStage } from './teaching-cycle-types.ts';
const checkCycle=TeachingCycleStore.prototype.checkFormalProfile;
const productionView=ProductionStore.prototype.inspectFormalProduction,auditView=QualityAuditStore.prototype.inspectFormalAudit;
const generation=ProductionStore.prototype.runFormalGeneration,audit=QualityAuditStore.prototype.runFormalAudit;
export function verifyFormalTeachingCycle(cycle:TeachingCycleStore,production:ProductionStore<FormalProductionSpec>,qa:QualityAuditStore<FormalAuditSpec>){
 checkCycle.call(cycle);const s=cycle.snapshot(),p=productionView.call(production),q=auditView.call(qa);if(!s||!isFormalCycle(s.spec.version)||s.children.length!==1)stop('FTG_CYCLE');const c=s.children[0]!;
 if(c.productionSpecDigest!==hash(canonical(p.spec))||c.auditSpecDigest!==hash(canonical(q.spec))||q.spec.auditId!==cycleAuditId(s.spec.cycleId,c.childId)||c.stage!=='QA_COMPLETE'||p.status!=='COMPLETED'||q.status!=='COMPLETED')stop('FTG_CYCLE_BINDING');
 const source=ProductionStore.prototype.formalSource.call(production),attempts=[...p.attempts.map(a=>({a,job:p.spec.jobId,request:formalGenerationRequest(p.spec),expiresAt:p.spec.expiresAt})),...q.attempts.map(a=>({a,job:q.spec.auditId,request:formalReviewRequest(q.spec,a.role as 'emotion'|'chinese'|'independent-reviewer',source.candidates),expiresAt:q.spec.expiresAt}))];
 if(s.leases.length!==attempts.length)stop('FTG_LEASE_BINDING');for(const {a,job,request,expiresAt}of attempts){const l=s.leases.find(l=>l.childId===c.childId&&l.request.jobId===job&&l.request.attemptId===a.id);const account=formalTeacherAccount(request),expected={jobId:job,attemptId:a.id,provider:account.provider,accountRef:account.accountRef,requestBytes:Buffer.byteLength(request.body),responseBytes:262144,expiresAt};if(!l||canonical(l.request)!==canonical(expected)||l.acquiredAt>a.consumedAt||l.local==='HELD'||l.remote==='RESERVED'||l.remote==='CONSUMED')stop('FTG_LEASE_BINDING');}
 if(q.items.some(i=>!i.aggregate))stop('FTG_PENDING');cycle.check(false);production.check(false);qa.check(false);
 return freezeFormal({version:'FormalTeachingVerification/0.1',authentication:'PINNED_HOST_EVENT_CHAIN',productionDigest:hash(canonical(p)),auditDigest:hash(canonical(q)),aggregates:q.items.map(i=>i.aggregate!),transportLanes:[...new Set(attempts.flatMap(v=>v.a.result?[v.a.result.transportLane]:[]))],...FORMAL_EXIT});
}
/** Launcher supplies the pinned real stores and current host authorities. No ledger or success writer is accepted. */
export async function runFormalTeachingCycle(o:{cycle:TeachingCycleStore;plan:CurriculumPlan;owner:CycleOwner;production:ProductionStore<FormalProductionSpec>;openAudit:()=>QualityAuditStore<FormalAuditSpec>;transport:FormalTeacherTransport;signal?:AbortSignal}){
 checkCycle.call(o.cycle);if(!isFormalCycle(o.cycle.spec.version))stop('FTG_CYCLE');if(!o.cycle.snapshot())o.cycle.initialize(o.plan);const scheduler=new CorpusResourceScheduler(o.cycle,o.owner),childId=o.plan.children[0]!.childId;
 const stage=(next:ChildStage)=>{const c=o.cycle.snapshot()!.children[0]!;o.cycle.apply('STAGE',{childId,expected:c.stage,stage:next,selectionRef:null,auditSpecDigest:c.auditSpecDigest,indexRef:null,descriptorRef:null,indexDigest:null,code:null});};
 if(o.cycle.snapshot()!.children[0]!.stage==='PENDING')stage('PRODUCTION');
 if(o.cycle.snapshot()!.children[0]!.stage==='PRODUCTION'){await generation.call(o.production,{transport:o.transport,execution:scheduler.execution(childId,()=>{o.production.check();}),...(o.signal?{signal:o.signal}:{})});ProductionStore.prototype.formalSource.call(o.production);stage('QA');}
 const qa=o.openAudit();try{const c=o.cycle.snapshot()!.children[0]!;if(!c.auditSpecDigest)o.cycle.apply('BIND_AUDIT',{childId,specDigest:hash(canonical(qa.spec))});
 if(c.stage==='QA'){await audit.call(qa,{transport:o.transport,execution:scheduler.execution(childId,()=>{qa.check();}),...(o.signal?{signal:o.signal}:{})});stage('QA_COMPLETE');}return verifyFormalTeachingCycle(o.cycle,o.production,qa);
 }finally{qa.close();}
}
