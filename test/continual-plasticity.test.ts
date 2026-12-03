import assert from 'node:assert/strict';
import { test, after } from 'node:test';
import { appendFileSync, mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { CP, CP_CONFIG_DIGEST, PlasticityBudget, copyCut, cpHash, createCut, cutEvidence, decodePacket, grid,
  objective, packet, predictiveFisher, predictLogits } from '../src/continual-plasticity-kernel.ts';
import { createPlasticityExperiment, freshPlasticityDirectory } from '../src/continual-plasticity-trainer.ts';
import { decidePlasticitySeed } from '../scripts/continual-plasticity-check.ts';

// One shared allowance for ALL selected numerical tests in this process. No per-test reset.
let budget:PlasticityBudget|undefined, evidence:string|undefined;
function meter() {
  if(!budget) {
    const parent=realpathSync(tmpdir());
    evidence=realpathSync(mkdtempSync(join(parent,'continual-plasticity-mechanism-')));
    writeFileSync(join(evidence,'work.jsonl'),'',{flag:'wx'});
    budget=new PlasticityBudget('MECHANISM',event=>appendFileSync(join(evidence!,'work.jsonl'),JSON.stringify(event)+'\n'));
    process.stdout.write('CP_MECHANISM_EVIDENCE '+evidence+'\n');
  }
  return budget;
}
after(()=>{
  if(budget && evidence) {
    const report=budget.report(); writeFileSync(join(evidence,'budget.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    process.stdout.write('CP_MECHANISM_BUDGET '+JSON.stringify(report)+'\n');
  }
});
function fixture(name:string,seed=17) { const m=meter(); return createPlasticityExperiment(join(evidence!,name),seed,m); }

test('zero-update: exact coordinates, four-row source packets and primary signed rule',()=>{
  const train=grid(0),dev=grid(0,true); assert.equal(train.length,64);assert.equal(dev.length,64);
  for(let i=0;i<64;i++) { assert.equal(dev[i]!.x,train[i]!.x+1/32);assert.equal(dev[i]!.y,train[i]!.y-1/32); }
  assert.equal(new Set([...train,...dev].map(r=>JSON.stringify([r.x,r.y]))).size,128);
  const decoded=Array.from({length:16},(_,k)=>decodePacket(packet(0,Math.floor(k/4),k%4))).flat();
  assert.equal(new Set(decoded.map(r=>r.i+','+r.j)).size,64);
  assert.throws(()=>decodePacket(packet(0,0,0)+' '),/CP_PACKET_BYTES/);
  const scores=[[.2,.2,.2],[.9,.2,.2],[.9,.9,.2],[1,1,.9]];
  const decision=decidePlasticitySeed({arm:0,accuracy:scores,outcomes:['COMPLETED','COMPLETED','COMPLETED']},
    {arm:10,accuracy:scores,outcomes:['COMPLETED','COMPLETED','COMPLETED']});
  assert.ok(decision.controlForgetting!==null && decision.controlForgetting<0);
  assert.equal(decision.status,'NO_FORGETTING_OPPORTUNITY');
  const failed=decidePlasticitySeed({arm:0,accuracy:[[0,0,0],[.84,0,0]],outcomes:['COMPLETED']},
    {arm:10,accuracy:[[0,0,0],[.84,0,0]],outcomes:['COMPLETED']});
  assert.equal(failed.status,'OLD_TASK_NOT_ESTABLISHED');
});

test('zero-update: CLI describe uses explicit portable tmp and does not start an experiment',()=>{
  const directory=realpathSync(mkdtempSync(join(realpathSync(tmpdir()),'cp-cli-describe-')));
  const child=spawnSync(process.execPath,['--v8-pool-size=1',fileURLToPath(new URL('../scripts/continual-plasticity-check.ts',import.meta.url)),'--describe'],{
    encoding:'utf8',timeout:15000,env:{...process.env,TEMP:directory,TMP:directory,TMPDIR:directory,UV_THREADPOOL_SIZE:'1',OMP_NUM_THREADS:'1'}});
  assert.equal(child.status,0,child.stderr); const report=JSON.parse(child.stdout) as {maximumUpdates:number;formalExecution:string};
  assert.equal(report.maximumUpdates,4800);assert.equal(report.formalExecution,'ROOT_AFTER_NON_AUTHOR_REVIEW');
  assert.throws(()=>freshPlasticityDirectory(directory)); // A consumed output directory cannot be reused.
});

test('numerical: finite differences close CE, replay KL and EWC through every MLP parameter',()=>{
  const m=meter(),s=createCut(17),rows=grid(1).slice(0,4),theta=s.theta.slice();
  theta[0]=theta[0]!+.07;theta[144]=theta[144]!-.04;
  const f=predictiveFisher(s.theta,rows,m),teacher=predictLogits(s.theta,rows.slice(2));
  let checked=0,maxError=0;
  for(const kind of ['CE','KL','EWC'] as const) {
    const old=kind==='CE'?[]:[2,3],t=kind==='CE'?[]:teacher,lambda=kind==='EWC'?10:0;
    const analytic=objective(theta,rows,old,t,f,s.theta,lambda);
    for(let i=0;i<147;i++) {
      const plus=theta.slice(),minus=theta.slice();plus[i]=plus[i]!+1e-5;minus[i]=minus[i]!-1e-5;
      m.work('finiteDifferenceObjectives',1);const a=objective(plus,rows,old,t,f,s.theta,lambda).loss;
      m.work('finiteDifferenceObjectives',1);const b=objective(minus,rows,old,t,f,s.theta,lambda).loss;
      const numerical=(a-b)/2e-5,error=Math.abs(numerical-analytic.gradient[i]!);maxError=Math.max(maxError,error);
      assert.ok(error<=1e-6*Math.max(1,Math.abs(numerical)),`${kind} parameter ${i}: ${error}`);checked++;
    }
  }
  assert.equal(checked,441);
  writeFileSync(join(evidence!,'gradient-check.json'),JSON.stringify({checked,finiteDifferenceObjectives:882,examplesPerObjective:4,
    analyticObjectives:3,maxAbsoluteError:maxError,updates:0})+'\n',{flag:'wx'});
});

test('numerical: predictive Fisher differs from squared batch gradients and owns its bytes',()=>{
  const m=meter(),zero=new Float64Array(147),rows=grid(0).slice(0,3).map((r,i)=>({...r,target:i}));
  const f=predictiveFisher(zero,rows,m),batch=objective(zero,rows,[],[],new Float64Array(147),zero,0);
  assert.ok(f.every(x=>x>=0 && Number.isFinite(x)));
  for(let c=0;c<3;c++) { assert.ok(Math.abs(batch.gradient[144+c]!)<1e-15);assert.ok(Math.abs(f[144+c]!-2/9)<1e-15); }
  const s=createCut(17),clone=copyCut(s),before=cutEvidence(s); clone.fisher[0]=1;
  assert.equal(cutEvidence(s).fullCutDigest,before.fullCutDigest);
  assert.notEqual(cutEvidence(clone).optimizerDigest,before.optimizerDigest);
  const alias={...s,anchor:s.theta};assert.throws(()=>copyCut(alias),/CP_CUT_ALIAS/);
  assert.equal(s.configDigest,CP_CONFIG_DIGEST);
  // Hand-check the sign in the frozen two-coordinate counterexample. No optimizer update.
  const fisher=.75*(1-.75),delta=-.1,lossGradient=10*.95*fisher*delta;
  assert.equal(fisher,3/16);assert.ok(lossGradient<0);assert.ok(-lossGradient>0);
});

test('numerical: original independent jobs consume continuous state; EWC first step agrees then separates',async()=>{
  const f=fixture('continuity');
  try {
    const frozen=f.frozenFixture();assert.deepEqual(frozen.cycles.map(c=>c.blocks.length),[16,18,18]);
    assert.deepEqual(frozen.cycles.map(c=>c.replay.length),[0,2,2]);
    assert.deepEqual(frozen.cycles[2]!.replay.map(b=>b.context),[0,1]);
    const a0=await f.runCycle(0,0,{steps:2}),a1=await f.runCycle(10,0,{steps:2});
    assert.equal(a0.outcome,'COMPLETED',a0.error??'');assert.equal(a1.outcome,'COMPLETED',a1.error??'');
    assert.equal(a0.after.fullCutDigest,a1.after.fullCutDigest);assert.equal(a0.after.metadata.globalStep,2);
    assert.notEqual(a0.after.tensors.m.sha256,a0.before.tensors.m.sha256);
    assert.ok(f.readCut(0).fisher.some(x=>x>0));
    const b0=await f.runCycle(0,1,{steps:2}),b1=await f.runCycle(10,1,{steps:2});
    assert.equal(b0.outcome,'COMPLETED',b0.error??'');assert.equal(b1.outcome,'COMPLETED',b1.error??'');
    assert.deepEqual(b0.before,a0.after);assert.deepEqual(b1.before,a1.after);
    assert.equal(b0.packetDigest,b1.packetDigest);assert.equal(b0.teacherDigest,b1.teacherDigest);
    assert.equal(b0.trace[0]!.fullCutDigest,b1.trace[0]!.fullCutDigest);assert.equal(b1.trace[0]!.ewc,0);
    assert.notEqual(b0.trace[1]!.fullCutDigest,b1.trace[1]!.fullCutDigest);assert.ok(b1.trace[1]!.ewc>0);
    assert.equal(b0.trace[0]!.learningRate,.01/(1+2/800));assert.equal(b0.checkpoint?.completedSteps,'2');
    assert.equal(b0.after.metadata.globalStep,4);assert.equal(b0.refs,18);assert.equal(b0.rows,72);
    assert.equal(b0.originalStatus.realTrainingPerformed,false);assert.equal(b0.candidate?.activation,'NOT_PERFORMED');
    const c0=await f.runCycle(0,2,{steps:1}),c1=await f.runCycle(10,2,{steps:1});
    assert.equal(c0.outcome,'COMPLETED',c0.error??'');assert.equal(c1.outcome,'COMPLETED',c1.error??'');
    assert.deepEqual(c1.before,b1.after);assert.equal(c1.after.metadata.globalStep,5);
    const before=meter().report().updatesCompleted;f.repeatLast(10);f.repeatLast(0);assert.equal(meter().report().updatesCompleted,before);
    assert.equal(f.stats().submits,6);assert.equal(f.stats().publications,6);assert.equal(f.stats().journalEvents,30);
    writeFileSync(join(evidence!,'continuity.json'),JSON.stringify({scope:'MECHANISM_STEPS_ONLY_NOT_FROZEN_LEARNING_EXPERIMENT',
      cuts:[a0,a1,b0,b1,c0,c1],stats:f.stats()},null,2)+'\n',{flag:'wx'});
  } finally {f.close();}
});

test('numerical: tampered Fisher, anchor and complete row packet refuse before any update',async()=>{
  for(const tamper of ['FISHER','ANCHOR','PACKET'] as const) {
    const f=fixture('tamper-'+tamper);
    try {
      const before=meter().report().updatesCompleted,result=await f.runCycle(0,0,{steps:1,tamper});
      assert.equal(result.outcome,'FAILED');assert.equal(result.actualNumericUpdates,0);assert.equal(result.publication,'NOT_PERFORMED');
      assert.equal(result.before.fullCutDigest,result.after.fullCutDigest);assert.equal(meter().report().updatesCompleted,before);
      assert.match(result.error??'',tamper==='PACKET'?/CP_PACKET_BINDING/:/CP_PARENT_BYTES/);
      f.repeatLast(0);assert.equal(f.stats().submits,1);
      await assert.rejects(f.runCycle(0,0,{steps:1}),/CP_NO_REPLAY_OR_SKIPPED_CYCLE/);
    } finally {f.close();}
  }
});

test('numerical: cancellation and UNKNOWN retain spent work but never publish or replay',async()=>{
  for(const kind of ['cancel','unknown'] as const) {
    const f=fixture(kind,29);
    try {
      const before=meter().report().updatesCompleted,result=await f.runCycle(0,0,{steps:3,...(kind==='cancel'?{cancelAfter:1}:{unknownAfter:1})});
      assert.equal(result.outcome,'UNKNOWN');assert.equal(result.consumerOutcome,kind==='cancel'?'ABORTED':'UNKNOWN');assert.equal(result.actualNumericUpdates,1);
      assert.equal(meter().report().updatesCompleted,before+1);assert.equal(result.publication,'NOT_PERFORMED');
      assert.equal(result.before.fullCutDigest,result.after.fullCutDigest);assert.notEqual(result.staged?.fullCutDigest,result.before.fullCutDigest);
      f.repeatLast(0);assert.equal(meter().report().updatesCompleted,before+1);assert.equal(f.stats().publications,0);
      await assert.rejects(f.runCycle(0,0,{steps:1}),/CP_NO_REPLAY_OR_SKIPPED_CYCLE/);
      writeFileSync(join(evidence!,kind+'.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
    } finally {f.close();}
  }
});
// CP_PROJECTION_V2: select ONLY ^projection zero: or ^projection numerical: for this slice.
import { ProjectionBudget, projectActualAdamDelta, projectionReferenceGradient } from '../src/continual-plasticity-kernel.ts';
import { createProjectionExperiment } from '../src/continual-plasticity-trainer.ts';
import type { ProjectionSeedInput } from '../src/continual-plasticity-trainer.ts';
import { loadProjectionHistory, projectionRegistration, verifyProjectionLegacyRegions } from '../scripts/continual-plasticity-check.ts';
import { mkdirSync } from 'node:fs';

let projectionBudget:ProjectionBudget|undefined,projectionEvidence:string|undefined;
function projectionMeter() {
  if(!projectionBudget) {
    projectionEvidence=realpathSync(mkdtempSync(join(realpathSync(tmpdir()),'cp-projection-mechanism-')));
    writeFileSync(join(projectionEvidence,'work.jsonl'),'',{flag:'wx'});
    projectionBudget=new ProjectionBudget('MECHANISM',event=>appendFileSync(join(projectionEvidence!,'work.jsonl'),JSON.stringify(event)+'\n'));
    process.stdout.write('PROJECTION_MECHANISM_EVIDENCE '+projectionEvidence+'\n');
  }
  return projectionBudget;
}
after(()=>{
  if(projectionBudget&&projectionEvidence){projectionBudget.check();const report=projectionBudget.report();
    writeFileSync(join(projectionEvidence,'budget.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
    process.stdout.write('PROJECTION_MECHANISM_BUDGET '+JSON.stringify(report)+'\n');}
});
function projectionInput(seed=17):ProjectionSeedInput {
  const blocks=Array.from({length:48},(_,i)=>({context:Math.floor(i/16),a:Math.floor((i%16)/4),b:i%4,bytes:packet(Math.floor(i/16),Math.floor((i%16)/4),i%4)}));
  const key=(b:typeof blocks[number])=>`${b.context}/${b.a}/${b.b}`;
  const cycles=[0,1,2].map(c=>[...blocks.filter(b=>b.context===c).map(key),...(c===0?[]:c===1?['0/0/0','0/3/3']:['0/0/0','1/3/3'])]);
  return {seed,blocks,cycles,numericPacketDigests:cycles.map(keys=>cpHash(keys.map(k=>blocks.find(b=>key(b)===k)!.bytes))),
    initialCutDigest:cutEvidence(createCut(seed)).fullCutDigest,c0CutDigest:null,historicalInputSha256:null};
}
function projectionFixture(name:string,input=projectionInput()) {
  const m=projectionMeter();return createProjectionExperiment(join(projectionEvidence!,name),input,m);
}

test('projection zero: preserved legacy bytes and both CLI descriptions are explicit and portable',()=>{
  assert.equal(verifyProjectionLegacyRegions().length,3);assert.equal(projectionRegistration.maximumUpdates,2400);
  assert.equal(projectionRegistration.legacyConfigDigest,CP_CONFIG_DIGEST);
  const outputs=[];
  for(const flag of ['--describe','--projection-describe']) {
    const directory=realpathSync(mkdtempSync(join(realpathSync(tmpdir()),'cp-projection-cli-')));
    const child=spawnSync(process.execPath,['--v8-pool-size=1',fileURLToPath(new URL('../scripts/continual-plasticity-check.ts',import.meta.url)),flag],{
      encoding:'utf8',timeout:15000,env:{...process.env,TEMP:directory,TMP:directory,TMPDIR:directory,UV_THREADPOOL_SIZE:'1',OMP_NUM_THREADS:'1'}});
    assert.equal(child.status,0,child.stderr);const output=JSON.parse(child.stdout) as {maximumUpdates:number;originalRealTrainingPerformed:boolean};
    assert.equal(output.maximumUpdates,flag==='--describe'?4800:2400);assert.equal(output.originalRealTrainingPerformed,false);outputs.push(output);
    assert.throws(()=>freshPlasticityDirectory(directory));
  }
  assert.equal(outputs.length,2);
});
test('projection zero: historical input is hash-bound before parsing or consuming source paths',()=>{
  const directory=realpathSync(mkdtempSync(join(realpathSync(tmpdir()),'cp-projection-bad-history-')));mkdirSync(join(directory,'run'));
  writeFileSync(join(directory,'run','summary.json'),'not JSON; untrusted paths are never followed\n',{flag:'wx'});
  assert.throws(()=>loadProjectionHistory(directory),/CP_NOT_COMPARABLE_HISTORY_SHA/);
});

test('projection numerical: Adam momentum counterexample, orthogonal safety, zero and stored Float64 residual',()=>{
  const m=projectionMeter(),theta=new Float64Array(147),d=new Float64Array(147),r=new Float64Array(147);
  // Algebra only: g1=-10 gives m1=-1,v1=.1; g2=+1 is raw-gradient safe against r=+1,
  // but continued Adam m2=-.8 makes its actual parameter proposal positive/harmful.
  const g=1,m2=.9*(-1)+.1*g,v2=.999*.1+.001*g*g,lr=.01/(1+1/800);
  r[0]=1;d[0]=-lr*(m2/(1-.9**2))/(Math.sqrt(v2/(1-.999**2))+1e-8);
  assert.ok(g*r[0]>0&&d[0]>0);const harmful=projectActualAdamDelta(theta,d,r);
  assert.equal(harmful.projected,true);assert.equal(harmful.delta[0],0);assert.ok(harmful.q<=harmful.tau);
  r[1]=1;d[0]=1;d[1]=-1;const safe=projectActualAdamDelta(theta,d,r);
  assert.equal(safe.projected,false);assert.deepEqual(Array.from(safe.delta.slice(0,2)),[1,-1]);
  const zero=projectActualAdamDelta(theta,d,new Float64Array(147));assert.equal(zero.status,'ZERO_REFERENCE');assert.deepEqual(zero.delta,d);
  // Opposite old-context gradients cancel: a mean constraint cannot protect each context.
  const first=1,second=-1;assert.equal((first+second)/2,0);assert.ok(first*zero.delta[0]!>0);
  theta[0]=2**45;theta[1]=-(2**45);d[0]=.013;d[1]=-.001;r[0]=3;r[1]=7;
  const rounded=projectActualAdamDelta(theta,d,r);assert.ok(rounded.valid&&rounded.q<=rounded.tau);
  assert.equal(rounded.delta[0],rounded.thetaNext[0]!-theta[0]!);
  const invalid=d.slice();invalid[2]=Infinity;assert.throws(()=>projectActualAdamDelta(theta,invalid,r),/CP_VECTOR/);
  const tiny=new Float64Array(147),unit=new Float64Array(147);tiny[0]=Number.MIN_VALUE;unit[0]=1;
  assert.equal(projectActualAdamDelta(new Float64Array(147),tiny,unit).projected,true); // No positive dead zone.
  const negative=unit.map(x=>-x),badStored=projectActualAdamDelta(new Float64Array(147),negative,unit,unit);
  assert.equal(badStored.valid,false);assert.equal(badStored.projected,false);assert.equal(badStored.q,1); // Never silently repair a failed audit.
  m.check();writeFileSync(join(projectionEvidence!,'algebra.json'),JSON.stringify({actualUpdates:0,rawGradient:g,continuedM:m2,continuedV:v2,
    harmfulProposal:harmful.proposalDot,storedAfterProjection:harmful.q,orthogonalProposal:safe.proposalDot,
    zeroReference:zero.status,rounded:{q:rounded.q,tau:rounded.tau},finiteStepGuarantee:'FIRST_ORDER_SELECTED_MEAN_ONLY'})+'\n',{flag:'wx'});
});
test('projection numerical: selected replay reference gradient has a bounded independent finite difference check',()=>{
  const m=projectionMeter(),s=createCut(29),rows=decodePacket(packet(0,1,2)),reference=projectionReferenceGradient(s.theta,rows,m);
  const indices=[0,5,40,79,80,95,96,144];let maxError=0;
  for(const i of indices) {
    const plus=s.theta.slice(),minus=s.theta.slice();plus[i]=plus[i]!+1e-5;minus[i]=minus[i]!-1e-5;
    m.work('finiteDifferenceObjectives',1);const a=objective(plus,rows,[],[],s.fisher,s.anchor,0).loss;
    m.work('finiteDifferenceObjectives',1);const b=objective(minus,rows,[],[],s.fisher,s.anchor,0).loss;
    const numerical=(a-b)/2e-5,error=Math.abs(numerical-reference.gradient[i]!);maxError=Math.max(maxError,error);
    assert.ok(error<=1e-6*Math.max(1,Math.abs(numerical)),`reference parameter ${i}: ${error}`);
  }
  writeFileSync(join(projectionEvidence!,'reference-gradient.json'),JSON.stringify({indices,finiteDifferenceObjectives:16,examplesPerObjective:4,
    diagnosticObjectiveForwards:64,diagnosticObjectiveBackwards:64,actualUpdates:0,maxAbsoluteError:maxError})+'\n',{flag:'wx'});
});
test('projection numerical: original jobs carry full state and projection preserves the unprojected Adam moments',async()=>{
  const m=projectionMeter(),input=projectionInput(),f=projectionFixture('projected',input),raw=projectionFixture('diagnostic-unprojected',input);
  try {
    const a=await f.runCycle(0,{steps:1}),aRaw=await raw.runCycle(0,{steps:1,proposalOnly:true});
    assert.equal(a.outcome,'COMPLETED',a.error??'');assert.equal(aRaw.outcome,'COMPLETED',aRaw.error??'');
    assert.equal(a.after.fullCutDigest,aRaw.after.fullCutDigest);
    const b=await f.runCycle(1,{steps:1}),bRaw=await raw.runCycle(1,{steps:1,proposalOnly:true});
    assert.equal(b.outcome,'COMPLETED',b.error??'');assert.equal(bRaw.outcome,'COMPLETED',bRaw.error??'');
    assert.equal(b.executedMechanism,'ACTUAL_ADAM_STEP_PROJECTION');assert.equal(bRaw.executedMechanism,'UNPROJECTED_ADAM_DIAGNOSTIC');
    assert.deepEqual(b.before,a.after);assert.deepEqual(bRaw.before,aRaw.after);
    assert.equal(b.after.tensors.m.sha256,bRaw.after.tensors.m.sha256);assert.equal(b.after.tensors.v.sha256,bRaw.after.tensors.v.sha256);
    assert.equal(b.after.metadata.globalStep,2);assert.equal(b.after.metadata.globalStep,bRaw.after.metadata.globalStep);
    assert.equal(b.numericPacketDigest,bRaw.numericPacketDigest);assert.notEqual(b.nativeDatasetDigest,bRaw.nativeDatasetDigest);
    assert.equal(b.checkpoint?.completedSteps,'1');assert.equal(b.rows,72);assert.equal(b.refs,18);
    assert.equal(b.originalStatus.realTrainingPerformed,false);assert.equal(b.candidate?.activation,'NOT_PERFORMED');
    const trace=b.trace[0]!;assert.ok('projection' in trace);assert.ok(trace.projection.storedDeltaDot<=trace.projection.tau);
    assert.equal(trace.projection.audit.length,1);assert.equal(trace.ewc,0);
    const c=await f.runCycle(2,{steps:1});assert.equal(c.outcome,'COMPLETED',c.error??'');assert.deepEqual(c.before,b.after);
    const last=c.trace[0]!;assert.ok('projection' in last);assert.deepEqual(last.projection.audit.map(x=>x.context),[0,1]);
    const spent=m.report().updatesCompleted;f.repeatLast();raw.repeatLast();assert.equal(m.report().updatesCompleted,spent);
    assert.equal(f.stats().submits,3);assert.equal(raw.stats().submits,2);
    const detached=f.readCut(),digest=cutEvidence(f.readCut()).fullCutDigest;detached.fisher[0]=detached.fisher[0]!+1;
    assert.equal(cutEvidence(f.readCut()).fullCutDigest,digest);
    writeFileSync(join(projectionEvidence!,'continuity.json'),JSON.stringify({scope:'MECHANISM_ONLY_NOT_FORMAL',cycles:[a,aRaw,b,bRaw,c],
      projectedBinding:f.binding(),referenceBinding:raw.binding(),countedDiagnosticUpdates:2},null,2)+'\n',{flag:'wx'});
  }finally{f.close();raw.close();}
});
test('projection numerical: cancellation and UNKNOWN keep spent work but cannot publish or replay',async()=>{
  const m=projectionMeter();
  for(const kind of ['cancel','unknown'] as const) {
    const f=projectionFixture(kind,projectionInput(43));
    try {
      const before=m.report().updatesCompleted,result=await f.runCycle(0,{steps:3,...(kind==='cancel'?{cancelAfter:1}:{unknownAfter:1})});
      assert.equal(result.outcome,'UNKNOWN');assert.equal(result.consumerOutcome,kind==='cancel'?'ABORTED':'UNKNOWN');
      assert.equal(result.actualNumericUpdates,1);assert.equal(m.report().updatesCompleted,before+1);
      assert.equal(result.before.fullCutDigest,result.after.fullCutDigest);assert.notEqual(result.staged?.fullCutDigest,result.before.fullCutDigest);
      assert.equal(result.publication,'NOT_PERFORMED');assert.equal(f.stats().publications,0);f.repeatLast();
      assert.equal(m.report().updatesCompleted,before+1);await assert.rejects(f.runCycle(0,{steps:1}),/CP_PROJECTION_NO_REPLAY/);
      writeFileSync(join(projectionEvidence!,kind+'.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
    }finally{f.close();}
  }
});
// CP_ROUTED_V3: this author session selects only ^routed zero: then ^routed numerical:.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { RR,RoutedBudget,copyRoutedCut,createRoutedCut,observeRouted,routedObjective,routedEvidence,routedBlocks,restoreRoutedCut,evaluateRouted } from '../src/continual-plasticity-kernel.ts';
import type { RoutedArm,RoutedCut } from '../src/continual-plasticity-kernel.ts';
import { createRoutedExperiment,validateRoutedInput } from '../src/continual-plasticity-trainer.ts';
import type { RoutedInput } from '../src/continual-plasticity-trainer.ts';
import { loadRoutedInputs,routedRegistration } from '../scripts/continual-plasticity-check.ts';
let rrBudget:RoutedBudget|undefined,rrEvidence:string|undefined;
function rrMeter(){
  if(!rrBudget){rrEvidence=realpathSync(mkdtempSync(join(realpathSync(tmpdir()),'routed-mechanism-')));
    writeFileSync(join(rrEvidence,'work.jsonl'),'',{flag:'wx'});rrBudget=new RoutedBudget('MECHANISM',event=>appendFileSync(join(rrEvidence!,'work.jsonl'),JSON.stringify(event)+'\n'));
    process.stdout.write('ROUTED_MECHANISM_EVIDENCE '+rrEvidence+'\n');}
  return rrBudget;
}
after(()=>{if(rrBudget&&rrEvidence){const report=rrBudget.report();writeFileSync(join(rrEvidence,'budget.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  process.stdout.write('ROUTED_MECHANISM_BUDGET '+JSON.stringify(report)+'\n');rrBudget.check();}});
function rrInput(seed=17):RoutedInput{
  const blocks=Array.from({length:48},(_,i)=>({context:Math.floor(i/16),a:Math.floor(i%16/4),b:i%4,bytes:packet(Math.floor(i/16),Math.floor(i%16/4),i%4)}));
  const key=(b:typeof blocks[number])=>`${b.context}/${b.a}/${b.b}`,
    cycles=[0,1,2].map(c=>[...blocks.filter(b=>b.context===c).map(key),...(c===0?[]:c===1?['0/0/0','0/3/3']:['0/0/0','1/3/3'])]);
  return {seed,blocks,cycles,numericPacketDigests:cycles.map(keys=>cpHash(keys.map(k=>blocks.find(b=>key(b)===k)!.bytes))),historicalInputSha256:null};
}
function rrFixture(name:string,input=rrInput(),initial?:Readonly<Record<RoutedArm,RoutedCut>>){const m=rrMeter();return createRoutedExperiment(join(rrEvidence!,name),input,m,initial);}
test('routed zero: v1/v2 numerical bytes and all three explicit describe routes remain distinct',()=>{
  for(const [path,expected] of [['../src/continual-plasticity-kernel.ts','f617e1d238158163b8b00b475f27b5b2ab3829ddefeaf8d10ec1a1413a892dcc'],
    ['../src/continual-plasticity-trainer.ts','ccd18e08933ad513e2e12341be73f199e8e1b06a1a45f93a9ff7b356ce3757fa']]){
    const bytes=readFileSync(new URL(path!,import.meta.url)),end=bytes.indexOf('// CP_ROUTED_V3');assert.ok(end>0);
    assert.equal(createHash('sha256').update(bytes.subarray(0,end)).digest('hex'),expected);}
  for(const flag of ['--describe','--projection-describe','--routed-describe']){
    const directory=realpathSync(mkdtempSync(join(realpathSync(tmpdir()),'routed-describe-'))),
      child=spawnSync(process.execPath,['--v8-pool-size=1',fileURLToPath(new URL('../scripts/continual-plasticity-check.ts',import.meta.url)),flag],
        {encoding:'utf8',timeout:15000,env:{...process.env,TEMP:directory,TMP:directory,TMPDIR:directory,UV_THREADPOOL_SIZE:'1',OMP_NUM_THREADS:'1'}});
    assert.equal(child.status,0,child.stderr);const output=JSON.parse(child.stdout) as {config:{parameters:number};maximumUpdates:number};
    assert.equal(output.config.parameters,flag==='--routed-describe'?141:147);assert.equal(output.maximumUpdates,flag==='--projection-describe'?2400:4800);
  }
  assert.equal(routedRegistration.routing,'EACH_ROW_EXISTING_CONTEXT');assert.equal(RR.parameters,33+3*36);
});
test('routed zero: packet boundaries and old checkpoint identities cannot be silently repurposed',()=>{
  const input=rrInput();validateRoutedInput(input);assert.throws(()=>validateRoutedInput({...input,cycles:[input.cycles[0]!,input.cycles[0]!,input.cycles[2]!]}));
  assert.throws(()=>restoreRoutedCut({schema:'routed-numeric-checkpoint/v2'},'0'.repeat(64)),/ROUTED_RELOAD_SCHEMA/);
  const directory=realpathSync(mkdtempSync(join(realpathSync(tmpdir()),'routed-bad-history-')));mkdirSync(join(directory,'run'));mkdirSync(join(directory,'run','seed-17'));
  writeFileSync(join(directory,'run','seed-17','frozen-input.json'),'not JSON; never follow source paths',{flag:'wx'});
  assert.throws(()=>loadRoutedInputs(directory),/ROUTED_HISTORY_SHA/);
});
test('routed numerical: row routing, representation collision and thirty-two finite-difference losses',()=>{
  const m=rrMeter(),cut=createRoutedCut(29,'CONTROL'),rows=[grid(0)[0]!,grid(1)[1]!,grid(2)[2]!],teacher=[[.2,-.1,.05]],
    analytic=routedObjective(cut.theta,rows,[0],teacher,m),indices=[0,1,4,21,22,32,33,35,63,68,69,74,101,104,105,140];let maxError=0;
  for(const i of indices){const plus=cut.theta.slice(),minus=cut.theta.slice();plus[i]=plus[i]!+1e-5;minus[i]=minus[i]!-1e-5;
    const a=routedObjective(plus,rows,[0],teacher,m,'FD').loss,b=routedObjective(minus,rows,[0],teacher,m,'FD').loss,
      numerical=(a-b)/2e-5,error=Math.abs(numerical-analytic.gradient[i]!);maxError=Math.max(maxError,error);
    assert.ok(error<=1e-6*Math.max(1,Math.abs(numerical)),`routed parameter ${i}: ${error}`);}
  const routed=new Float64Array(141);routed[66]=2;routed[103]=3;routed[140]=4;
  const sameXY=[0,1,2].map(context=>({...grid(context)[0]!,x:0,y:0,target:0})),observed=observeRouted(routed,sameXY,m);
  assert.deepEqual(observed.map(c=>c.logits.indexOf(Math.max(...c.logits))),[0,1,2]);
  assert.deepEqual(observeRouted(routed,[{...sameXY[0]!,target:2}],m)[0]!.logits,observed[0]!.logits);
  assert.throws(()=>observeRouted(routed,[{...sameXY[0]!,context:3}],m));
  const collision=cut.theta.slice();for(let h=0;h<11;h++){collision[h*2+1]=0;collision[22+h]=0;}
  const pair=[{...grid(1)[0]!,x:0,y:1,target:0},{...grid(1)[0]!,x:0,y:-1,target:1}],same=observeRouted(collision,pair,m);
  assert.deepEqual(same[0]!.hidden,same[1]!.hidden);assert.deepEqual(same[0]!.logits,same[1]!.logits);
  const correct=same.filter((c,i)=>c.logits.indexOf(Math.max(...c.logits))===pair[i]!.target).length;assert.ok(correct<=1);
  writeFileSync(join(rrEvidence!,'routing-gradient-collision.json'),JSON.stringify({indices,finiteDifferenceLossCalls:32,FDForwards:96,FDBackwards:0,
    maxAbsoluteError:maxError,routes:observed.map(c=>c.offset),collisionCorrect:correct,collisionRows:2,
    limitation:'Identical features at the same context cannot be separated by any deterministic head; no training claim',actualUpdates:0})+'\n',{flag:'wx'});
});
test('routed numerical: six original jobs preserve frozen state and reload the actual persisted checkpoint',async()=>{
  const m=rrMeter(),f=rrFixture('continuity'),outcomes=[];
  try{
    const c0=await f.runCycle('CONTROL',0,{steps:1}),s0=await f.runCycle('STABLE',0,{steps:1});outcomes.push(c0,s0);
    for(const r of [c0,s0])assert.equal(r.outcome,'COMPLETED',r.error??'');assert.deepEqual(c0.after.tensors,s0.after.tensors);
    assert.deepEqual(c0.after.metadata.clocks,[1,1,0,0]);assert.deepEqual(c0.after.metadata.frozen,[false,true,false,false]);assert.deepEqual(s0.after.metadata.frozen,[true,true,false,false]);
    const old=grid(0).slice(0,4),controlBefore=observeRouted(f.readCut('CONTROL').theta,old,m),stableBefore=observeRouted(f.readCut('STABLE').theta,old,m),
      controlBlocks=routedBlocks(f.readCut('CONTROL')),stableBlocks=routedBlocks(f.readCut('STABLE'));
    const c1=await f.runCycle('CONTROL',1,{steps:1}),s1=await f.runCycle('STABLE',1,{steps:1});outcomes.push(c1,s1);
    for(const r of [c1,s1])assert.equal(r.outcome,'COMPLETED',r.error??'');assert.deepEqual(c1.before,c0.after);assert.deepEqual(s1.before,s0.after);
    assert.deepEqual(routedBlocks(f.readCut('CONTROL'))[1],controlBlocks[1]);assert.deepEqual(routedBlocks(f.readCut('STABLE'))[0],stableBlocks[0]);
    assert.deepEqual(routedBlocks(f.readCut('STABLE'))[1],stableBlocks[1]);
    const controlAfter=observeRouted(f.readCut('CONTROL').theta,old,m),stableAfter=observeRouted(f.readCut('STABLE').theta,old,m);
    assert.notDeepEqual(controlAfter.map(c=>c.logits),controlBefore.map(c=>c.logits));assert.deepEqual(stableAfter.map(c=>c.logits),stableBefore.map(c=>c.logits));
    const twoOld=[...grid(0).slice(0,4),...grid(1).slice(0,4)],beforeC2=observeRouted(f.readCut('STABLE').theta,twoOld,m);
    const c2=await f.runCycle('CONTROL',2,{steps:1}),s2=await f.runCycle('STABLE',2,{steps:1});outcomes.push(c2,s2);
    for(const r of [c2,s2])assert.equal(r.outcome,'COMPLETED',r.error??'');assert.deepEqual(s2.before,s1.after);
    assert.deepEqual(observeRouted(f.readCut('STABLE').theta,twoOld,m).map(c=>c.logits),beforeC2.map(c=>c.logits));
    assert.deepEqual(c2.after.metadata.clocks,[3,1,1,1]);assert.deepEqual(s2.after.metadata.clocks,[1,1,1,1]);
    assert.equal(s2.checkpoint?.completedSteps,'1');assert.equal(s2.originalStatus.realTrainingPerformed,false);assert.equal(s2.candidate?.activation,'NOT_PERFORMED');
    const evaluations=(['CONTROL','STABLE'] as const).map(arm=>evaluateRouted(f.readCut(arm),f.replayRows(2),m));
    for(const e of evaluations){assert.deepEqual(e.train.map(t=>t.all.count),[64,64,64]);assert.deepEqual(e.train.map(t=>t.replaySelected?.count??0),[4,4,0]);
      assert.deepEqual(e.train.map(t=>t.replayUnselected?.count),[60,60,64]);assert.equal(e.dev.length,3);}
    const before=m.report().updatesCompleted;f.repeatLast('CONTROL');f.repeatLast('STABLE');assert.equal(m.report().updatesCompleted,before);
    assert.equal(f.stats().submits,6);assert.equal(f.stats().publications,6);assert.ok(s2.persistedCut);
    const directory=realpathSync(mkdtempSync(join(rrEvidence!,'cold-child-'))),child=spawnSync(process.execPath,['--v8-pool-size=1',
      fileURLToPath(new URL('../scripts/continual-plasticity-check.ts',import.meta.url)),'--routed-cold-check',s2.persistedCut,s2.after.fullCutDigest],
      {encoding:'utf8',timeout:10000,env:{...process.env,TEMP:directory,TMP:directory,TMPDIR:directory,UV_THREADPOOL_SIZE:'1',OMP_NUM_THREADS:'1'}});
    writeFileSync(join(rrEvidence!,'cold.stdout.json'),child.stdout,{flag:'wx'});writeFileSync(join(rrEvidence!,'cold.stderr.log'),child.stderr,{flag:'wx'});
    assert.equal(child.status,0,child.stderr);const cold=JSON.parse(child.stdout) as {actualState:{theta:number[];m:number[];v:number[];clocks:number[];frozen:boolean[]};resume:string;ownerRestored:boolean};
    const live=f.readCut('STABLE');assert.deepEqual(cold.actualState.theta,Array.from(live.theta));assert.deepEqual(cold.actualState.m,Array.from(live.m));
    assert.deepEqual(cold.actualState.v,Array.from(live.v));assert.deepEqual(cold.actualState.clocks,live.clocks);assert.deepEqual(cold.actualState.frozen,live.frozen);
    assert.equal(cold.resume,'NOT_ADMITTED');assert.equal(cold.ownerRestored,false);
    const damaged=JSON.parse(readFileSync(s2.persistedCut,'utf8')) as ReturnType<typeof routedEvidence>;
    damaged.tensors.theta.hex=(damaged.tensors.theta.hex[0]==='0'?'1':'0')+damaged.tensors.theta.hex.slice(1);
    writeFileSync(join(rrEvidence!,'damaged-cut.json'),JSON.stringify(damaged)+'\n',{flag:'wx'});
    assert.throws(()=>restoreRoutedCut(damaged,s2.after.fullCutDigest),/ROUTED_RELOAD_SHA/);
    m.check();writeFileSync(join(rrEvidence!,'continuity.json'),JSON.stringify({outcomes,evaluations,stats:f.stats(),
      oldHeadFrozenButControlEncoderChangesOutput:true,stableOutputUnchanged:true,authorScope:'ONE_STEP_PER_CYCLE_NOT_FORMAL'},null,2)+'\n',{flag:'wx'});
  }finally{f.close();}
});
test('routed numerical: actual zero-gradient momentum and terminal zero-work attempts respect frozen blocks',async()=>{
  const m=rrMeter(),control=createRoutedCut(43,'CONTROL');control.theta.fill(0,33);control.globalStep=1;control.cycle=0;control.cursor=1;
  control.clocks=[1,1,0,0];control.frozen=[false,true,false,false];control.m[0]=.5;control.v[0]=.25;
  const stable:RoutedCut={...copyRoutedCut(control),arm:'STABLE',frozen:[true,true,false,false]},f=rrFixture('residual-momentum',rrInput(43),{CONTROL:control,STABLE:stable});
  try{
    const a=await f.runCycle('CONTROL',1,{steps:1}),b=await f.runCycle('STABLE',1,{steps:1});
    for(const r of [a,b]){assert.equal(r.outcome,'COMPLETED',r.error??'');assert.equal(r.trace[0]!.gradientBlockMaxAbs[0],0);}
    assert.notEqual(f.readCut('CONTROL').theta[0],control.theta[0]);assert.equal(f.readCut('CONTROL').m[0],.45);assert.equal(f.readCut('CONTROL').clocks[0],2);
    assert.deepEqual(routedBlocks(f.readCut('STABLE'))[0],routedBlocks(stable)[0]);
    writeFileSync(join(rrEvidence!,'zero-gradient-momentum.json'),JSON.stringify({initialization:'DIRECT_SYNTHETIC_PARAMETERS_NOT_PRIOR_TRAINING',outcomes:[a,b]},null,2)+'\n',{flag:'wx'});
  }finally{f.close();}
  for(const kind of ['cancel','unknown'] as const){const terminal=rrFixture(kind);
    try{const before=m.report(),result=await terminal.runCycle('CONTROL',0,{steps:1,...(kind==='cancel'?{cancelImmediately:true}:{unknownBeforeWork:true})});
      assert.equal(result.outcome,'UNKNOWN');assert.equal(result.consumerOutcome,kind==='cancel'?'ABORTED':'UNKNOWN');assert.equal(result.actualNumericUpdates,0);
      assert.equal(result.before.fullCutDigest,result.after.fullCutDigest);assert.equal(result.publication,'NOT_PERFORMED');assert.deepEqual(result.after.metadata.frozen,[false,false,false,false]);
      terminal.repeatLast('CONTROL');assert.equal(m.report().updatesCompleted,before.updatesCompleted);assert.equal(m.report().encoderForwards,before.encoderForwards);
      await assert.rejects(terminal.runCycle('CONTROL',0,{steps:1}),/ROUTED_NO_REPLAY/);writeFileSync(join(rrEvidence!,kind+'.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
    }finally{terminal.close();}}
});
