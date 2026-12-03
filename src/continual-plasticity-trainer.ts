/** Private numerical consumer of the unchanged synthetic owner. No activation/recovery authority. */
import { mkdirSync, realpathSync } from 'node:fs';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MemoryStore } from './store.ts';
import type { SourceRef } from './contracts.ts';
import { TrainingJournal } from './training-journal.ts';
import { SyntheticTrainAdapter } from './train-adapter-lifecycle.ts';
import type { PrepareTrainingInput, PreparedTraining, SyntheticCheckpointInput, SyntheticCheckpoint, SyntheticTrainingOutcome,
  SyntheticTrainingPlan, TrainingAttemptHandle, SyntheticVersionCandidate } from './train-adapter-lifecycle.ts';
import { OFFICIAL_TRAINING_BASE, plasticSnapshotDigest, trainingAdapterSnapshotDigest, trainingArtifactVersionDigest } from './training-artifact-version.ts';
import type { TrainingVersionRequest } from './training-artifact-version.ts';
import { selectUniformReplay } from './sleep-replay-core.ts';
import type { ReplayEpisode } from './sleep-replay-core.ts';
import { frozenCopy } from './curation-types.ts';
import { CP, CP_CONFIG_DIGEST, CP_LAYOUT, CP_TOKENIZER, advancePlasticity, consolidate, copyCut, cpHash, createCut, cutEvidence,
  decodePacket, packet, predictLogits, requireCP } from './continual-plasticity-kernel.ts';
import type { Arm, Cut, PlasticityBudget } from './continual-plasticity-kernel.ts';

const tick = async () => { await new Promise<void>(r => setImmediate(r)); };
export function freshPlasticityDirectory(path: string): string {
  requireCP(isAbsolute(path),'EXTERNAL_ABSOLUTE_OUTPUT'); const parent=realpathSync(dirname(resolve(path))), out=join(parent,basename(resolve(path)));
  const source=realpathSync(fileURLToPath(new URL('..',import.meta.url))), rel=relative(source,out);
  requireCP(rel!=='' && (rel==='..' || rel.startsWith('..'+sep) || isAbsolute(rel)), 'OUTPUT_IN_SOURCE');
  requireCP(!out.split(/[\\/]/).some(p=>/^onedrive(?:\s|$)/i.test(p)), 'OUTPUT_IN_ONEDRIVE');
  mkdirSync(out); return realpathSync(out); // Existing paths are never reused or overwritten.
}
type Block = Readonly<{ context:number; a:number; b:number; ref:Readonly<SourceRef>; bytes:string; digest:string }>;
type FrozenCycle = Readonly<{ cycle:number; fresh:readonly Block[]; replay:readonly Block[]; blocks:readonly Block[]; digest:string }>;
export type MechanismOptions = Readonly<{ steps:number; cancelAfter?:number; unknownAfter?:number; tamper?:'FISHER'|'ANCHOR'|'PACKET' }>;
type Attempt = { plan:SyntheticTrainingPlan; arm:Arm; cycle:number; steps:number; parentDigest:string; fixture:FrozenCycle;
  mechanism:MechanismOptions|null; cancelled:boolean; completed:number; staged:Cut|null; checkpoint:SyntheticCheckpointInput|null;
  error:string|null; outcome:SyntheticTrainingOutcome|null; done:Promise<void>|null; handle:TrainingAttemptHandle|null;
  prepared:PreparedTraining|null; trace:ReturnType<typeof advancePlasticity>[]; teacherDigest:string|null };
export type CycleResult = Readonly<{ arm:Arm; cycle:number; outcome:string; consumerOutcome:SyntheticTrainingOutcome|null; error:string|null; actualNumericUpdates:number;
  publication:'PRIVATE_NUMERIC_PARENT'|'NOT_PERFORMED'; before:ReturnType<typeof cutEvidence>; after:ReturnType<typeof cutEvidence>;
  staged:ReturnType<typeof cutEvidence>|null; checkpoint:SyntheticCheckpoint|null; candidate:SyntheticVersionCandidate|null;
  trace:readonly ReturnType<typeof advancePlasticity>[]; teacherDigest:string|null; rows:number; refs:number; packetDigest:string;
  originalStatus:ReturnType<SyntheticTrainAdapter['status']> }>;

function initialVersion(cut:Cut):TrainingVersionRequest {
  const binding={baseDigest:cpHash('SYNTHETIC 147 parameter context classifier, not the named model'),layoutDigest:CP_LAYOUT};
  const body={...binding,weightsDigest:cutEvidence(cut).weightsDigest,parentSnapshotDigest:null,absorbedAdapterDigest:null};
  const root={...body,digest:plasticSnapshotDigest(body)};
  return {executionMode:'SYNTHETIC_FIXTURE',operation:'ACTIVATE',baseline:{...binding,modelId:OFFICIAL_TRAINING_BASE,initialSnapshotDigest:root.digest},
    current:null,target:{...binding,plasticSnapshotDigest:root.digest,adapterDigest:null},snapshots:[root],adapters:[],revocations:[]};
}
function nextVersion(parent:TrainingVersionRequest,weightsDigest:string):TrainingVersionRequest {
  const body={baseDigest:parent.target.baseDigest,layoutDigest:CP_LAYOUT,weightsDigest,plasticSnapshotDigest:parent.target.plasticSnapshotDigest,
    parentAdapterDigest:parent.target.adapterDigest}; const adapter={...body,digest:trainingAdapterSnapshotDigest(body)};
  return {...parent,current:parent.target,target:{...parent.target,adapterDigest:adapter.digest},adapters:[...parent.adapters,adapter]};
}
function episode(b:Block):ReplayEpisode {
  return {sourceRefs:[b.ref],timestamp:b.context+1,tokenCost:16,diversityKey:'context-'+b.context,exampleDigest:b.digest,
    features:{values:{predictionError:0,novelty:0,explicitImportance:0,affect:0},mask:{predictionError:false,novelty:false,explicitImportance:false,affect:false}}};
}

/** One original Store/owner per seed; both arms share the SAME real native refs. */
export function createPlasticityExperiment(path:string, seed:number, budget:PlasticityBudget) {
  requireCP(CP.seeds.includes(seed),'SEED'); budget.check(); const directory=freshPlasticityDirectory(path);
  const store=new MemoryStore(':memory:',{clock:{wall:()=>1000,monotonic:()=>0},persist(){}});
  const scope=store.setLearningConsent(store.ensureScope({tenantId:'synthetic-cp',subjectId:'synthetic-cp',personaId:'synthetic-cp',relationshipId:'synthetic-cp'}),true);
  const journal=TrainingJournal.create({directory,journalId:'cp-'+seed,authority:()=>({scopeId:scope.id,generation:String(scope.generation),
    consentRevision:String(scope.consentRevision),runtimeId:'cp-runtime',now:1000,expiresAt:1000000,read:true,write:true,export:true})});
  const all:Block[]=[];
  for(let c=0;c<3;c++) for(let a=0;a<4;a++) for(let b=0;b<4;b++) {
    const bytes=packet(c,a,b), ref=store.acceptEvent(scope,{source:'synthetic-cp',eventKey:`context-${c}-block-${a}-${b}`,evidence:{
      speakerId:'synthetic-cp',speakerRole:'subject',mode:'self_report',selectedText:bytes,occurredAt:null}});
    all.push(frozenCopy({context:c,a,b,ref:{id:ref.id,revision:ref.revision},bytes,digest:cpHash(bytes)}));
  }
  const initial=createCut(seed), initialRequest=initialVersion(initial), initialVersionDigest=trainingArtifactVersionDigest(initialRequest.target);
  const cuts=new Map<Arm,Cut>([[0,copyCut(initial)],[10,copyCut(initial)]]), versions=new Map<Arm,TrainingVersionRequest>([[0,initialRequest],[10,initialRequest]]);
  const frozen:FrozenCycle[]=[];
  for(let cycle=0;cycle<3;cycle++) {
    const fresh=all.filter(b=>b.context===cycle), replay:Block[]=[];
    for(let c=0;c<cycle;c++) {
      const n=cycle===1?2:1, pool=all.filter(b=>b.context===c), selection=selectUniformReplay(pool.map(episode),{
        asOf:1000,recentSince:1000,tokenBudget:n*16,maxSourceRefs:n,oldTokenFraction:1,diversityWeight:0,tokenizerDigest:CP_TOKENIZER,
        kl:{direction:'PRE_SLEEP_TO_CANDIDATE',referenceVersionDigest:initialVersionDigest,temperature:1,coefficient:.1}},(seed^((cycle+1)*65537+c*257))>>>0);
      for(const e of selection.episodes) { const block=pool.find(b=>b.ref.id===e.sourceRefs[0]!.id); requireCP(block,'SELECTED_BLOCK'); replay.push(block); }
    }
    const blocks=[...fresh,...replay]; requireCP(blocks.length===(cycle===0?16:18),'BLOCK_COUNT');
    frozen.push(frozenCopy({cycle,fresh,replay,blocks,digest:cpHash(blocks.map(b=>({ref:b.ref,digest:b.digest,bytes:b.bytes})))}));
  }
  const attempts=new Map<string,Attempt>(), last=new Map<Arm,Attempt>(), blocked=new Set<Arm>(); let submits=0, publications=0;
  let owner:SyntheticTrainAdapter;
  async function consume(r:Attempt):Promise<{outcome:SyntheticTrainingOutcome}> {
    try {
      await tick(); budget.check();
      const parent=cuts.get(r.arm)!; requireCP(cutEvidence(parent).fullCutDigest===r.parentDigest,'PARENT_CHANGED');
      const staged=copyCut(parent); r.staged=staged;
      if(r.mechanism?.tamper==='FISHER') staged.fisher[0]=staged.fisher[0]!+1;
      if(r.mechanism?.tamper==='ANCHOR') staged.anchor[0]=staged.anchor[0]!+1;
      requireCP(cutEvidence(staged).fullCutDigest===r.parentDigest,'PARENT_BYTES');
      const actual=r.fixture.blocks.map(b=>({...b,bytes:b.bytes}));
      if(r.mechanism?.tamper==='PACKET') actual[0]!.bytes+=' ';
      requireCP(cpHash(actual.map(b=>({ref:b.ref,digest:cpHash(b.bytes),bytes:b.bytes})))===r.fixture.digest,'PACKET_BINDING');
      requireCP(JSON.stringify(r.plan.job.sourceRefs)===JSON.stringify(actual.map(b=>b.ref)),'NATIVE_REFS');
      const rows=actual.flatMap(b=>decodePacket(b.bytes)), fresh=rows.slice(0,64), oldIndices=rows.slice(64).map((_,i)=>64+i);
      requireCP(rows.length===(r.cycle===0?64:72),'ROW_COUNT');
      const teacher=parent.theta.slice(); budget.work('teacherForwards',oldIndices.length);
      const teacherLogits=predictLogits(teacher,oldIndices.map(i=>rows[i]!)); r.teacherDigest=cutEvidence(parent).weightsDigest;
      staged.cursor=0;
      for(let i=0;i<r.steps;i++) {
        await tick(); if(r.cancelled) { r.outcome='ABORTED'; return {outcome:'ABORTED'}; }
        // All optimizer updates, including C0, occur only in this original submit consumer.
        r.trace.push(advancePlasticity(staged,rows,oldIndices,teacherLogits,r.arm,budget,trainingArtifactVersionDigest(r.plan.inputVersion.target)));
        r.completed++;
        if(r.mechanism?.cancelAfter===r.completed) { requireCP(r.handle,'HANDLE'); owner.cancel(r.handle); }
        if(r.mechanism?.unknownAfter===r.completed) { r.outcome='UNKNOWN'; return {outcome:'UNKNOWN'}; }
      }
      if(r.cancelled) { r.outcome='ABORTED'; return {outcome:'ABORTED'}; }
      consolidate(staged,r.cycle,fresh,budget); requireCP(cutEvidence(parent).fullCutDigest===r.parentDigest,'PARENT_MUTATED');
      requireCP(teacher.every((v,i)=>Object.is(v,parent.theta[i])),'TEACHER_MUTATED');
      const e=cutEvidence(staged), version=nextVersion(r.plan.inputVersion,e.weightsDigest);
      r.checkpoint={version,parentVersionDigest:trainingArtifactVersionDigest(r.plan.inputVersion.target),weightsDigest:e.weightsDigest,
        optimizerDigest:e.optimizerDigest,rngDigest:e.rngDigest,dataPositionDigest:e.dataPositionDigest,completedSteps:String(r.completed),
        datasetDigest:r.plan.datasetDigest,tokenizerDigest:r.plan.tokenizerDigest,configDigest:r.plan.configDigest};
      r.outcome='COMPLETED'; return {outcome:'COMPLETED'};
    } catch(error) {
      // A diagnostic/output failure after an applied step must not erase spent work.
      if(r.staged) r.completed=r.staged.globalStep-cuts.get(r.arm)!.globalStep;
      r.error=error instanceof Error?error.message:'UNKNOWN_ERROR'; r.outcome='FAILED'; return {outcome:'FAILED'};
    }
  }
  owner=new SyntheticTrainAdapter(store,journal,{executionMode:'SYNTHETIC_FIXTURE',runnerId:'cp-numeric',submit(plan){
    submits++; const r=attempts.get(plan.job.id); requireCP(r && r.done===null && cpHash(plan)===cpHash(r.plan),'SUBMIT_BINDING');
    requireCP(plan.configDigest===cpHash({numeric:CP_CONFIG_DIGEST,arm:r.arm,cycle:r.cycle,steps:r.steps,packetDigest:r.fixture.digest,
      parentCut:r.parentDigest,mechanism:r.mechanism}), 'NUMERIC_CONFIG');
    const result=consume(r); r.done=result.then(()=>{});
    return {started:Promise.resolve(),result,settled:r.done,cancel(){r.cancelled=true;},async checkpoint(){
      requireCP(r.outcome==='COMPLETED' && r.checkpoint && r.staged,'NO_CHECKPOINT');
      const e=cutEvidence(r.staged); requireCP(e.weightsDigest===r.checkpoint.weightsDigest && e.optimizerDigest===r.checkpoint.optimizerDigest &&
        e.rngDigest===r.checkpoint.rngDigest && e.dataPositionDigest===r.checkpoint.dataPositionDigest,'CHECKPOINT_BYTES');
      return r.checkpoint;
    }};
  }});
  async function runCycle(arm:Arm,cycle:number,mechanism:MechanismOptions|null=null):Promise<CycleResult> {
    requireCP((arm===0||arm===10) && Number.isInteger(cycle) && cycle>=0 && cycle<=2,'CYCLE'); budget.check();
    requireCP(!blocked.has(arm) && cuts.get(arm)!.cycle===cycle-1,'NO_REPLAY_OR_SKIPPED_CYCLE');
    if(budget.mode==='FORMAL') requireCP(mechanism===null,'FORMAL_OVERRIDES');
    else requireCP(mechanism && Number.isInteger(mechanism.steps) && mechanism.steps>=1 && mechanism.steps<=4,'MECHANISM_STEPS');
    if(mechanism) for(const n of [mechanism.cancelAfter,mechanism.unknownAfter]) requireCP(n===undefined || (Number.isInteger(n)&&n>=1&&n<=mechanism.steps),'FAULT_STEP');
    const f=frozen[cycle]!, parent=cuts.get(arm)!, before=cutEvidence(parent), inputVersion=versions.get(arm)!, steps=mechanism?.steps??CP.steps[cycle]!;
    const job=store.beginJob(scope,f.blocks.map(b=>({...b.ref})),'training'), lease=store.claimLease(scope,job.id);
    const configDigest=cpHash({numeric:CP_CONFIG_DIGEST,arm,cycle,steps,packetDigest:f.digest,parentCut:before.fullCutDigest,mechanism});
    const input:PrepareTrainingInput={executionMode:'SYNTHETIC_FIXTURE',runId:'cp-'+seed,attemptId:`arm-${arm}-cycle-${cycle}`,runnerId:'cp-numeric',
      job,leaseToken:lease.token,datasetDigest:f.digest,splitDigest:cpHash('grid-train-and-offset-dev/v1'),tokenizerDigest:CP_TOKENIZER,configDigest,
      evaluationPolicyDigest:cpHash('signed-forgetting-all-three-seeds/v1'),plannedSteps:String(steps),inputVersion,outputKind:'ADAPTER'};
    const {leaseToken:_token,...plan}=input;
    const r:Attempt={plan,arm,cycle,steps,parentDigest:before.fullCutDigest,fixture:f,mechanism:mechanism?frozenCopy(mechanism):null,
      cancelled:false,completed:0,staged:null,checkpoint:null,error:null,outcome:null,done:null,handle:null,prepared:null,trace:[],teacherDigest:null};
    attempts.set(job.id,r); last.set(arm,r);
    const prepared=owner.prepare(input); r.prepared=prepared; const handle=owner.run(prepared); r.handle=handle;
    const count=submits; requireCP(owner.run(prepared)===handle && submits===count,'DUPLICATE_SUBMIT');
    if(r.done) await r.done; await tick();
    const status=owner.status(handle); let checkpoint:SyntheticCheckpoint|null=null,candidate:SyntheticVersionCandidate|null=null;
    if(status.state==='COMPLETED') {
      const promise=owner.checkpoint(handle); requireCP(owner.checkpoint(handle)===promise,'CHECKPOINT_ONCE'); checkpoint=await promise;
      requireCP(r.staged && r.completed===steps && cutEvidence(parent).fullCutDigest===before.fullCutDigest,'STAGED_COMMIT');
      // Preserve the original checkpoint object identity; no serialized capability.
      candidate=owner.exportVersionCandidate(handle,checkpoint);
      requireCP(candidate.activation==='NOT_PERFORMED' && candidate.checkpoint===checkpoint,'ORIGINAL_EXPORT');
      cuts.set(arm,copyCut(r.staged)); versions.set(arm,candidate.versionRequest); publications++;
    } else blocked.add(arm);
    requireCP(owner.run(prepared)===handle && submits===count,'TERMINAL_DUPLICATE');
    const after=cutEvidence(cuts.get(arm)!);
    if(!candidate) requireCP(after.fullCutDigest===before.fullCutDigest,'FAILED_PARENT_ADVANCED');
    return {arm,cycle,outcome:status.state,consumerOutcome:r.outcome,error:r.error,actualNumericUpdates:r.completed,publication:candidate?'PRIVATE_NUMERIC_PARENT':'NOT_PERFORMED',
      before,after,staged:r.staged?cutEvidence(r.staged):null,checkpoint,candidate,trace:r.trace,teacherDigest:r.teacherDigest,
      rows:f.blocks.length*4,refs:f.blocks.length,packetDigest:f.digest,originalStatus:status};
  }
  return {directory,runCycle,readCut:(arm:Arm)=>copyCut(cuts.get(arm)!),frozenFixture:()=>frozenCopy({seed,blocks:all,cycles:frozen}),
    repeatLast(arm:Arm) { const r=last.get(arm); requireCP(r?.prepared && r.handle,'NO_ATTEMPT');
      const before=submits,handle=owner.run(r.prepared); requireCP(handle===r.handle && submits===before,'REPEATED_HANDLE'); return owner.status(handle); },
    stats:()=>({submits,publications,journalEvents:journal.status().events}),close(){journal.close();store.close();} };
}
// CP_PROJECTION_V2
import { advanceProjectedPlasticity, ProjectionBudget } from './continual-plasticity-kernel.ts';
export type ProjectionBlockInput=Readonly<{context:number;a:number;b:number;bytes:string}>;
export type ProjectionSeedInput=Readonly<{seed:number;blocks:readonly ProjectionBlockInput[];cycles:readonly (readonly string[])[];
  numericPacketDigests:readonly string[];initialCutDigest:string;c0CutDigest:string|null;historicalInputSha256:string|null}>;
export type ProjectionMechanismOptions=Readonly<{steps:number;cancelAfter?:number;unknownAfter?:number;proposalOnly?:boolean}>;
const blockKey=(b:ProjectionBlockInput):string=>`${b.context}/${b.a}/${b.b}`;
type ProjectionTrace=ReturnType<typeof advanceProjectedPlasticity>|ReturnType<typeof advancePlasticity>;

/** Explicit v2 arm. Historical records supply numeric packets, never owner capabilities. */
export function createProjectionExperiment(path:string,input:ProjectionSeedInput,budget:ProjectionBudget) {
  const fixed=frozenCopy(input);requireCP(CP.seeds.includes(fixed.seed)&&fixed.blocks.length===48&&fixed.cycles.length===3,'PROJECTION_INPUT');
  const byKey=new Map(fixed.blocks.map(b=>[blockKey(b),b]));requireCP(byKey.size===48,'PROJECTION_BLOCK_KEYS');
  for(let c=0;c<3;c++)for(let a=0;a<4;a++)for(let b=0;b<4;b++) {
    const row=byKey.get(`${c}/${a}/${b}`);requireCP(row?.bytes===packet(c,a,b),'PROJECTION_PACKET_GRAMMAR');
  }
  for(let c=0;c<3;c++) {
    const keys=fixed.cycles[c]!;requireCP(keys.length===(c===0?16:18)&&new Set(keys).size===keys.length,'PROJECTION_SELECTION');
    for(let k=0;k<16;k++)requireCP(keys[k]===`${c}/${Math.floor(k/4)}/${k%4}`,'PROJECTION_NEW_ORDER');
    const old=keys.slice(16).map(k=>byKey.get(k));
    requireCP(old.every(b=>b&&b.context<c),'PROJECTION_OLD_BLOCK');
    requireCP(c!==2||(old[0]!.context===0&&old[1]!.context===1),'PROJECTION_OLD_CONTEXTS');
    requireCP(cpHash(keys.map(k=>byKey.get(k)!.bytes))===fixed.numericPacketDigests[c],'PROJECTION_NUMERIC_ORDER');
  }
  let retained=createCut(fixed.seed);requireCP(cutEvidence(retained).fullCutDigest===fixed.initialCutDigest,'NOT_COMPARABLE_INITIAL');
  if(budget.mode==='FORMAL')requireCP(fixed.c0CutDigest&&fixed.historicalInputSha256,'NOT_COMPARABLE_HISTORY');
  const directory=freshPlasticityDirectory(path),store=new MemoryStore(':memory:',{clock:{wall:()=>1000,monotonic:()=>0},persist(){}});
  const scope=store.setLearningConsent(store.ensureScope({tenantId:'synthetic-cp-v2',subjectId:'synthetic-cp-v2',personaId:'synthetic-cp-v2',relationshipId:'synthetic-cp-v2'}),true);
  const native=new Map<string,Block>();
  for(const b of fixed.blocks) {
    const source=store.acceptEvent(scope,{source:'synthetic-projection',eventKey:blockKey(b),evidence:{speakerId:'synthetic-cp-v2',
      speakerRole:'subject',mode:'self_report',selectedText:b.bytes,occurredAt:null}});
    native.set(blockKey(b),frozenCopy({...b,ref:{id:source.id,revision:source.revision},digest:cpHash(b.bytes)}));
  }
  const journal=TrainingJournal.create({directory,journalId:'projection-'+fixed.seed,authority:()=>({scopeId:scope.id,generation:String(scope.generation),
    consentRevision:String(scope.consentRevision),runtimeId:'projection-runtime',now:1000,expiresAt:1000000,read:true,write:true,export:true})});
  let version=initialVersion(retained),submits=0,publications=0,blocked=false;
  type PAttempt={plan:SyntheticTrainingPlan;cycle:number;steps:number;blocks:Block[];parent:Cut;parentDigest:string;options:ProjectionMechanismOptions|null;
    cancelled:boolean;staged:Cut|null;cp:SyntheticCheckpointInput|null;done:Promise<void>|null;handle:TrainingAttemptHandle|null;
    prepared:PreparedTraining|null;outcome:SyntheticTrainingOutcome|null;error:string|null;spent:number;trace:ProjectionTrace[]};
  let active:PAttempt|null=null,owner:SyntheticTrainAdapter;
  async function consume(r:PAttempt):Promise<{outcome:SyntheticTrainingOutcome}> {
    const start=budget.report().updatesCompleted;
    try {
      await tick();budget.check();requireCP(cutEvidence(retained).fullCutDigest===r.parentDigest,'PROJECTION_PARENT');
      requireCP(cpHash(r.blocks.map(b=>b.bytes))===fixed.numericPacketDigests[r.cycle],'PROJECTION_PACKET_ORDER');
      requireCP(JSON.stringify(r.plan.job.sourceRefs)===JSON.stringify(r.blocks.map(b=>b.ref)),'PROJECTION_NATIVE_REFS');
      const rows=r.blocks.flatMap(b=>decodePacket(b.bytes)),old=rows.slice(64).map((_,i)=>64+i),staged=copyCut(retained);r.staged=staged;staged.cursor=0;
      const teacher=retained.theta.slice();budget.work('teacherForwards',old.length);const teacherLogits=predictLogits(teacher,old.map(i=>rows[i]!));
      for(let i=0;i<r.steps;i++) {
        await tick();if(r.cancelled){r.outcome='ABORTED';return {outcome:'ABORTED'};}
        const ref=trainingArtifactVersionDigest(r.plan.inputVersion.target);
        // Both the projection and the explicitly counted diagnostic reference enter via this original submit.
        r.trace.push(r.options?.proposalOnly?advancePlasticity(staged,rows,old,teacherLogits,0,budget,ref):
          advanceProjectedPlasticity(staged,rows,old,teacherLogits,budget,ref));
        r.spent=budget.report().updatesCompleted-start;
        if(r.options?.cancelAfter===r.spent){requireCP(r.handle,'PROJECTION_HANDLE');owner.cancel(r.handle);}
        if(r.options?.unknownAfter===r.spent){r.outcome='UNKNOWN';return {outcome:'UNKNOWN'};}
      }
      if(r.cancelled){r.outcome='ABORTED';return {outcome:'ABORTED'};}
      consolidate(staged,r.cycle,rows.slice(0,64),budget);const e=cutEvidence(staged);
      if(r.cycle===0&&fixed.c0CutDigest!==null)requireCP(e.fullCutDigest===fixed.c0CutDigest,'NOT_COMPARABLE_C0');
      requireCP(cutEvidence(retained).fullCutDigest===r.parentDigest,'PROJECTION_RETAINED_MUTATED');
      r.cp={version:nextVersion(r.plan.inputVersion,e.weightsDigest),parentVersionDigest:trainingArtifactVersionDigest(r.plan.inputVersion.target),
        weightsDigest:e.weightsDigest,optimizerDigest:e.optimizerDigest,rngDigest:e.rngDigest,dataPositionDigest:e.dataPositionDigest,
        completedSteps:String(r.spent),datasetDigest:r.plan.datasetDigest,tokenizerDigest:r.plan.tokenizerDigest,configDigest:r.plan.configDigest};
      r.outcome='COMPLETED';return {outcome:'COMPLETED'};
    }catch(e){r.spent=budget.report().updatesCompleted-start;r.error=e instanceof Error?e.message:'UNKNOWN_ERROR';r.outcome='FAILED';return {outcome:'FAILED'};}
  }
  owner=new SyntheticTrainAdapter(store,journal,{executionMode:'SYNTHETIC_FIXTURE',runnerId:'projected-adam',submit(plan){
    const r=active;submits++;requireCP(r&&r.done===null&&cpHash(plan)===cpHash(r.plan),'PROJECTION_SUBMIT');
    const result=consume(r);r.done=result.then(()=>{});
    return {started:Promise.resolve(),result,settled:r.done,cancel(){r.cancelled=true;},async checkpoint(){
      requireCP(r.outcome==='COMPLETED'&&r.cp&&r.staged,'PROJECTION_CHECKPOINT');const e=cutEvidence(r.staged);
      requireCP(e.weightsDigest===r.cp.weightsDigest&&e.optimizerDigest===r.cp.optimizerDigest&&e.rngDigest===r.cp.rngDigest&&
        e.dataPositionDigest===r.cp.dataPositionDigest,'PROJECTION_CHECKPOINT_BYTES');return r.cp;
    }};
  }});
  async function runCycle(cycle:number,options:ProjectionMechanismOptions|null=null) {
    budget.check();requireCP(Number.isInteger(cycle)&&cycle>=0&&cycle<=2&&!blocked&&retained.cycle===cycle-1,'PROJECTION_NO_REPLAY');
    if(budget.mode==='FORMAL')requireCP(options===null,'PROJECTION_FORMAL_OVERRIDE');
    else requireCP(options&&Number.isInteger(options.steps)&&options.steps>=1&&options.steps<=3,'PROJECTION_MECHANISM_STEPS');
    const before=cutEvidence(retained),blocks=fixed.cycles[cycle]!.map(k=>native.get(k)!),job=store.beginJob(scope,blocks.map(b=>({...b.ref})),'training'),
      lease=store.claimLease(scope,job.id),steps=options?.steps??CP.steps[cycle]!,datasetDigest=cpHash(blocks.map(b=>({ref:b.ref,bytes:b.bytes})));
    const inputPlan:PrepareTrainingInput={executionMode:'SYNTHETIC_FIXTURE',runId:'projection-'+fixed.seed,attemptId:'cycle-'+cycle,runnerId:'projected-adam',
      job,leaseToken:lease.token,datasetDigest,splitDigest:cpHash('grid-train-and-offset-dev/v1'),tokenizerDigest:CP_TOKENIZER,
      configDigest:cpHash({legacy:CP_CONFIG_DIGEST,method:'ACTUAL_ADAM_STEP_PROJECTION_V2',cycle,steps,options,parentCut:before.fullCutDigest,
        numericPackets:fixed.numericPacketDigests[cycle]}),evaluationPolicyDigest:cpHash('signed-forgetting-all-three-seeds/v1'),
      plannedSteps:String(steps),inputVersion:version,outputKind:'ADAPTER'};
    const {leaseToken:_token,...plan}=inputPlan;
    const r:PAttempt={plan,cycle,steps,blocks,parent:copyCut(retained),parentDigest:before.fullCutDigest,options:options?frozenCopy(options):null,
      cancelled:false,staged:null,cp:null,done:null,handle:null,prepared:null,outcome:null,error:null,spent:0,trace:[]};active=r;
    const prepared=owner.prepare(inputPlan);r.prepared=prepared;const handle=owner.run(prepared);r.handle=handle;const count=submits;
    requireCP(owner.run(prepared)===handle&&submits===count,'PROJECTION_DUPLICATE');if(r.done)await r.done;await tick();
    const status=owner.status(handle);let checkpoint:SyntheticCheckpoint|null=null,candidate:SyntheticVersionCandidate|null=null;
    if(status.state==='COMPLETED') {
      checkpoint=await owner.checkpoint(handle);requireCP(r.staged&&r.spent===steps&&cutEvidence(retained).fullCutDigest===before.fullCutDigest,'PROJECTION_COMMIT');
      candidate=owner.exportVersionCandidate(handle,checkpoint);requireCP(candidate.checkpoint===checkpoint&&candidate.activation==='NOT_PERFORMED','PROJECTION_EXPORT');
      retained=copyCut(r.staged);version=candidate.versionRequest;publications++;
    }else blocked=true;
    const after=cutEvidence(retained);if(!candidate)requireCP(after.fullCutDigest===before.fullCutDigest,'PROJECTION_FAILED_PARENT');
    requireCP(owner.run(prepared)===handle&&submits===count,'PROJECTION_TERMINAL_REPEAT');
    return {cycle,executedMechanism:options?.proposalOnly?'UNPROJECTED_ADAM_DIAGNOSTIC':'ACTUAL_ADAM_STEP_PROJECTION',
      outcome:status.state,consumerOutcome:r.outcome,error:r.error,actualNumericUpdates:r.spent,before,after,
      staged:r.staged?cutEvidence(r.staged):null,checkpoint,candidate,originalStatus:status,publication:candidate?'PRIVATE_NUMERIC_PARENT':'NOT_PERFORMED',
      numericPacketDigest:fixed.numericPacketDigests[cycle],nativeDatasetDigest:datasetDigest,rows:blocks.length*4,refs:blocks.length,trace:r.trace};
  }
  return {directory,runCycle,readCut:()=>copyCut(retained),binding:()=>frozenCopy({seed:fixed.seed,historicalInputSha256:fixed.historicalInputSha256,
    numericPacketDigests:fixed.numericPacketDigests,cycles:fixed.cycles,nativeBlocks:Array.from(native.values())}),
    repeatLast(){requireCP(active?.prepared&&active.handle,'PROJECTION_NO_ATTEMPT');const count=submits;
      requireCP(owner.run(active.prepared)===active.handle&&submits===count,'PROJECTION_REPEAT');return owner.status(active.handle);},
    stats:()=>({submits,publications,journalEvents:journal.status().events}),close(){journal.close();store.close();}};
}
// CP_ROUTED_V3
import { readFileSync,writeFileSync } from 'node:fs';
import { RR,RR_CONFIG,RR_LAYOUT,RoutedBudget,advanceRouted,copyRoutedCut,createRoutedCut,finishRoutedCycle,observeRouted,routedEvidence,restoreRoutedCut,validateRoutedCut } from './continual-plasticity-kernel.ts';
import type { RoutedArm,RoutedCut } from './continual-plasticity-kernel.ts';
export type RoutedInput=Omit<ProjectionSeedInput,'initialCutDigest'|'c0CutDigest'>;
export type RoutedMechanismOptions=Readonly<{steps:number;cancelImmediately?:boolean;unknownBeforeWork?:boolean}>;
function routedVersion(cut:RoutedCut,parent:TrainingVersionRequest|null=null):TrainingVersionRequest{
  const weightsDigest=routedEvidence(cut).weightsDigest;
  if(parent){const body={baseDigest:parent.target.baseDigest,layoutDigest:RR_LAYOUT,weightsDigest,
    plasticSnapshotDigest:parent.target.plasticSnapshotDigest,parentAdapterDigest:parent.target.adapterDigest};
    const adapter={...body,digest:trainingAdapterSnapshotDigest(body)};return {...parent,current:parent.target,
      target:{...parent.target,adapterDigest:adapter.digest},adapters:[...parent.adapters,adapter]};}
  const binding={baseDigest:cpHash('SYNTHETIC routed 141 parameter classifier v3; not the named real model'),layoutDigest:RR_LAYOUT},
    body={...binding,weightsDigest,parentSnapshotDigest:null,absorbedAdapterDigest:null},root={...body,digest:plasticSnapshotDigest(body)};
  return {executionMode:'SYNTHETIC_FIXTURE',operation:'ACTIVATE',baseline:{...binding,modelId:OFFICIAL_TRAINING_BASE,initialSnapshotDigest:root.digest},
    current:null,target:{...binding,plasticSnapshotDigest:root.digest,adapterDigest:null},snapshots:[root],adapters:[],revocations:[]};
}
export function validateRoutedInput(input:RoutedInput):void{
  requireCP(RR.seeds.includes(input.seed)&&input.blocks.length===48&&input.cycles.length===3&&input.numericPacketDigests.length===3,'ROUTED_INPUT');
  const byKey=new Map(input.blocks.map(b=>[blockKey(b),b]));requireCP(byKey.size===48,'ROUTED_BLOCK_KEYS');
  for(let c=0;c<3;c++)for(let a=0;a<4;a++)for(let b=0;b<4;b++)requireCP(byKey.get(`${c}/${a}/${b}`)?.bytes===packet(c,a,b),'ROUTED_PACKET_GRAMMAR');
  for(let c=0;c<3;c++){const keys=input.cycles[c]!;requireCP(keys.length===(c?18:16)&&new Set(keys).size===keys.length,'ROUTED_SELECTION');
    for(let k=0;k<16;k++)requireCP(keys[k]===`${c}/${Math.floor(k/4)}/${k%4}`,'ROUTED_NEW_ORDER');
    const old=keys.slice(16).map(k=>byKey.get(k));requireCP(old.every(b=>b&&b.context<c)&&(c!==2||(old[0]!.context===0&&old[1]!.context===1)),'ROUTED_OLD_ORDER');
    requireCP(cpHash(keys.map(k=>byKey.get(k)!.bytes))===input.numericPacketDigests[c],'ROUTED_NUMERIC_DIGEST');}
}
/** Fresh v3 owners only. Persisted numerical checkpoints are not accepted as resume capabilities. */
export function createRoutedExperiment(path:string,input:RoutedInput,budget:RoutedBudget,initial?:Readonly<Record<RoutedArm,RoutedCut>>){
  validateRoutedInput(input);requireCP(budget.mode==='MECHANISM'||initial===undefined,'ROUTED_FORMAL_INITIAL_OVERRIDE');
  if(budget.mode==='FORMAL')requireCP(typeof input.historicalInputSha256==='string'&&/^[a-f0-9]{64}$/.test(input.historicalInputSha256),'ROUTED_FORMAL_INPUT');
  const fixed=frozenCopy(input),arms=['CONTROL','STABLE'] as const,cuts=new Map<RoutedArm,RoutedCut>(),versions=new Map<RoutedArm,TrainingVersionRequest>();
  for(const arm of arms){const cut=initial?copyRoutedCut(initial[arm]):createRoutedCut(fixed.seed,arm);validateRoutedCut(cut);
    requireCP(cut.arm===arm&&cut.seed===fixed.seed,'ROUTED_INITIAL_IDENTITY');cuts.set(arm,cut);versions.set(arm,routedVersion(cut));}
  const numerical=(cut:RoutedCut)=>{const e=routedEvidence(cut);return cpHash([e.tensors,cut.clocks,cut.globalStep,cut.cycle,cut.cursor,cut.seed,cut.rng]);};
  requireCP(numerical(cuts.get('CONTROL')!)===numerical(cuts.get('STABLE')!),'ROUTED_INITIAL_NUMERIC_MATCH');
  const directory=freshPlasticityDirectory(path),store=new MemoryStore(':memory:',{clock:{wall:()=>1000,monotonic:()=>0},persist(){}}),
    scope=store.setLearningConsent(store.ensureScope({tenantId:'synthetic-rr-v3',subjectId:'synthetic-rr-v3',personaId:'synthetic-rr-v3',relationshipId:'synthetic-rr-v3'}),true);
  const native=new Map<string,Block>();for(const b of fixed.blocks){const event=store.acceptEvent(scope,{source:'synthetic-rr-v3',eventKey:blockKey(b),
    evidence:{speakerId:'synthetic-rr-v3',speakerRole:'subject',mode:'self_report',selectedText:b.bytes,occurredAt:null}});
    native.set(blockKey(b),frozenCopy({...b,ref:{id:event.id,revision:event.revision},digest:cpHash(b.bytes)}));}
  const fixtures=fixed.cycles.map(keys=>keys.map(k=>native.get(k)!));
  const journal=TrainingJournal.create({directory,journalId:'routed-'+fixed.seed,authority:()=>({scopeId:scope.id,generation:String(scope.generation),
    consentRevision:String(scope.consentRevision),runtimeId:'routed-runtime',now:1000,expiresAt:1000000,read:true,write:true,export:true})});
  type RAttempt={arm:RoutedArm;cycle:number;steps:number;plan:SyntheticTrainingPlan;parentDigest:string;blocks:Block[];options:RoutedMechanismOptions|null;
    cancelled:boolean;staged:RoutedCut|null;cp:SyntheticCheckpointInput|null;done:Promise<void>|null;handle:TrainingAttemptHandle|null;
    prepared:PreparedTraining|null;outcome:SyntheticTrainingOutcome|null;error:string|null;spent:number;trace:ReturnType<typeof advanceRouted>[]};
  let owner:SyntheticTrainAdapter,active:RAttempt|null=null,busy=false,submits=0,publications=0;
  const blocked=new Set<RoutedArm>(),last=new Map<RoutedArm,RAttempt>();
  async function consume(r:RAttempt):Promise<{outcome:SyntheticTrainingOutcome}>{
    const start=budget.report().updatesCompleted;
    try{
      await tick();budget.check();const retained=cuts.get(r.arm)!;requireCP(routedEvidence(retained).fullCutDigest===r.parentDigest,'ROUTED_PARENT');
      requireCP(cpHash(r.blocks.map(b=>b.bytes))===fixed.numericPacketDigests[r.cycle]&&
        JSON.stringify(r.plan.job.sourceRefs)===JSON.stringify(r.blocks.map(b=>b.ref)),'ROUTED_NATIVE_BINDING');
      const rows=r.blocks.flatMap(b=>decodePacket(b.bytes)),old=rows.slice(64).map((_,i)=>64+i),staged=copyRoutedCut(retained);r.staged=staged;staged.cursor=0;
      if(r.cancelled){r.outcome='ABORTED';return {outcome:'ABORTED'};}
      if(r.options?.unknownBeforeWork){r.outcome='UNKNOWN';return {outcome:'UNKNOWN'};}
      const teacher=observeRouted(retained.theta,old.map(i=>rows[i]!),budget,'TEACHER').map(c=>c.logits);
      for(let i=0;i<r.steps;i++){await tick();if(r.cancelled){r.outcome='ABORTED';return {outcome:'ABORTED'};}
        r.trace.push(advanceRouted(staged,r.cycle,rows,old,teacher,budget,trainingArtifactVersionDigest(r.plan.inputVersion.target)));
        r.spent=budget.report().updatesCompleted-start;}
      if(r.cancelled){r.outcome='ABORTED';return {outcome:'ABORTED'};}
      finishRoutedCycle(staged,r.cycle);const e=routedEvidence(staged);requireCP(routedEvidence(retained).fullCutDigest===r.parentDigest,'ROUTED_PARENT_MUTATION');
      r.cp={version:routedVersion(staged,r.plan.inputVersion),parentVersionDigest:trainingArtifactVersionDigest(r.plan.inputVersion.target),
        weightsDigest:e.weightsDigest,optimizerDigest:e.optimizerDigest,rngDigest:e.rngDigest,dataPositionDigest:e.dataPositionDigest,completedSteps:String(r.spent),
        datasetDigest:r.plan.datasetDigest,tokenizerDigest:r.plan.tokenizerDigest,configDigest:r.plan.configDigest};r.outcome='COMPLETED';return {outcome:'COMPLETED'};
    }catch(e){r.spent=budget.report().updatesCompleted-start;r.error=e instanceof Error?e.message:String(e);r.outcome='FAILED';return {outcome:'FAILED'};}
  }
  owner=new SyntheticTrainAdapter(store,journal,{executionMode:'SYNTHETIC_FIXTURE',runnerId:'routed-v3',submit(plan){
    const r=active;submits++;requireCP(r&&r.done===null&&cpHash(plan)===cpHash(r.plan),'ROUTED_SUBMIT');const result=consume(r);r.done=result.then(()=>{});
    return {started:Promise.resolve(),result,settled:r.done,cancel(){r.cancelled=true;},async checkpoint(){requireCP(r.outcome==='COMPLETED'&&r.cp&&r.staged,'ROUTED_CHECKPOINT');
      const e=routedEvidence(r.staged);requireCP(e.weightsDigest===r.cp.weightsDigest&&e.optimizerDigest===r.cp.optimizerDigest&&e.rngDigest===r.cp.rngDigest&&
        e.dataPositionDigest===r.cp.dataPositionDigest,'ROUTED_CHECKPOINT_BYTES');return r.cp;}};
  }});
  async function runCycle(arm:RoutedArm,cycle:number,options:RoutedMechanismOptions|null=null){
    budget.check();requireCP(!busy&&arms.includes(arm)&&Number.isInteger(cycle)&&cycle>=0&&cycle<=2&&!blocked.has(arm)&&cuts.get(arm)!.cycle===cycle-1,'ROUTED_NO_REPLAY');
    if(budget.mode==='FORMAL')requireCP(options===null,'ROUTED_FORMAL_OVERRIDE');else requireCP(options&&Number.isInteger(options.steps)&&options.steps>=1&&options.steps<=2,'ROUTED_MECHANISM_STEPS');
    busy=true;
    try{
      const before=routedEvidence(cuts.get(arm)!),blocks=fixtures[cycle]!,job=store.beginJob(scope,blocks.map(b=>({...b.ref})),'training'),lease=store.claimLease(scope,job.id),
        steps=options?.steps??RR.steps[cycle]!,datasetDigest=cpHash(blocks.map(b=>({ref:b.ref,digest:b.digest,bytes:b.bytes})));
      const inputPlan:PrepareTrainingInput={executionMode:'SYNTHETIC_FIXTURE',runId:'routed-'+fixed.seed,attemptId:arm.toLowerCase()+'-'+cycle,runnerId:'routed-v3',job,leaseToken:lease.token,
        datasetDigest,splitDigest:cpHash('grid-train-and-offset-dev/v1'),tokenizerDigest:CP_TOKENIZER,configDigest:cpHash({schema:RR.schema,config:RR_CONFIG,arm,cycle,steps,options,
          initialization:initial?'DIRECT_SYNTHETIC_STATE':'FRESH_RNG',parentCut:before.fullCutDigest,numericPackets:fixed.numericPacketDigests[cycle]}),
        evaluationPolicyDigest:cpHash('signed-forgetting-all-three-seeds/v1'),plannedSteps:String(steps),inputVersion:versions.get(arm)!,outputKind:'ADAPTER'};
      const {leaseToken:_token,...plan}=inputPlan,r:RAttempt={arm,cycle,steps,plan,parentDigest:before.fullCutDigest,blocks,options:options?frozenCopy(options):null,
        cancelled:false,staged:null,cp:null,done:null,handle:null,prepared:null,outcome:null,error:null,spent:0,trace:[]};active=r;last.set(arm,r);
      const prepared=owner.prepare(inputPlan);r.prepared=prepared;const handle=owner.run(prepared);r.handle=handle;const count=submits;
      requireCP(owner.run(prepared)===handle&&count===submits,'ROUTED_DUPLICATE');if(options?.cancelImmediately)owner.cancel(handle);
      if(r.done)await r.done;await tick();const status=owner.status(handle);let checkpoint:SyntheticCheckpoint|null=null,candidate:SyntheticVersionCandidate|null=null,
        persistedCut:string|null=null,outcome:string=status.state;
      if(status.state==='COMPLETED'){
        try{checkpoint=await owner.checkpoint(handle);requireCP(r.staged&&r.spent===steps&&routedEvidence(cuts.get(arm)!).fullCutDigest===before.fullCutDigest,'ROUTED_COMMIT');
          candidate=owner.exportVersionCandidate(handle,checkpoint);requireCP(candidate.checkpoint===checkpoint&&candidate.activation==='NOT_PERFORMED','ROUTED_EXPORT');
          const path=join(directory,arm.toLowerCase()+'-cycle-'+cycle+'.numeric-cut.json'),document=routedEvidence(r.staged);
          writeFileSync(path,JSON.stringify(document)+'\n',{flag:'wx'});
          const persisted=restoreRoutedCut(JSON.parse(readFileSync(path,'utf8')) as unknown,document.fullCutDigest);
          persistedCut=path;cuts.set(arm,copyRoutedCut(persisted));versions.set(arm,candidate.versionRequest);publications++;
        }catch(e){blocked.add(arm);outcome='FAILED_COMMIT';r.error=e instanceof Error?e.message:String(e);}
      }else blocked.add(arm);
      const after=routedEvidence(cuts.get(arm)!);if(persistedCut===null)requireCP(after.fullCutDigest===before.fullCutDigest,'ROUTED_FAILED_PARENT');
      requireCP(owner.run(prepared)===handle&&submits===count,'ROUTED_TERMINAL_REPEAT');
      return {arm,cycle,outcome,consumerOutcome:r.outcome,error:r.error,actualNumericUpdates:r.spent,before,after,staged:r.staged?routedEvidence(r.staged):null,
        checkpoint,candidate,persistedCut,originalStatus:status,publication:persistedCut?'PRIVATE_ROUTED_PARENT':'NOT_PERFORMED',trace:r.trace,
        rows:blocks.length*4,refs:blocks.length,numericPacketDigest:fixed.numericPacketDigests[cycle],nativeDatasetDigest:datasetDigest};
    }finally{busy=false;}
  }
  return {directory,runCycle,readCut:(arm:RoutedArm)=>copyRoutedCut(cuts.get(arm)!),replayRows:(cycle:number)=>fixtures[cycle]!.slice(16).flatMap(b=>decodePacket(b.bytes)),
    binding:()=>frozenCopy({schema:RR.schema,seed:fixed.seed,initialization:initial?'DIRECT_SYNTHETIC_STATE':'FRESH_RNG',historicalInputSha256:fixed.historicalInputSha256,
      numericPacketDigests:fixed.numericPacketDigests,cycles:fixed.cycles,nativeBlocks:Array.from(native.values())}),
    repeatLast(arm:RoutedArm){const r=last.get(arm);requireCP(r?.prepared&&r.handle,'ROUTED_NO_ATTEMPT');const count=submits;
      requireCP(owner.run(r.prepared)===r.handle&&submits===count,'ROUTED_REPEAT');return owner.status(r.handle);},
    stats:()=>({submits,publications,journalEvents:journal.status().events}),close(){journal.close();store.close();}};
}
