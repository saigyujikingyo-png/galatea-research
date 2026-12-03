import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { collectPhysiologyStudyScene } from '../research/physiology-action-value-v2/study/collect.ts';
import { studySpecs } from '../research/physiology-action-value-v2/study/world.ts';
import { actionValueV2TensorLayout, loadActionValueV2 } from '../src/cognitive-action-value-v2.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { NATIVE_N2_SOURCE_VERSION } from '../src/affect-feature-input.ts';
import type { StudyNetwork } from '../research/physiology-action-value-v2/study/collect.ts';
import type { StudySpec } from '../research/physiology-action-value-v2/study/world.ts';
const digest=(b:Uint8Array)=>createHash('sha256').update(b).digest('hex');
const root=()=>join(mkdtempSync(join(tmpdir(),'physiology-study-test-')),'case');
const json=(r:string,name:string)=>JSON.parse(readFileSync(join(r,name),'utf8'));
function spec(kind:'READ_MAIL'|'RETAIN_OTHER'|'ENTER_SLEEP',first:StudySpec['firstAction'],urgent=true) {
 const index={READ_MAIL:0,RETAIN_OTHER:1,ENTER_SLEEP:2}[kind];
 return studySpecs('train',{mode:'balanced'}).find(s=>s.actRotation===index&&s.firstAction===first&&s.urgent===urgent&&s.pressure===.75&&s.fatigue===.8)!;
}
async function scene(s:StudySpec,network?:StudyNetwork) {
 const directory=root(),r=await collectPhysiologyStudyScene({spec:s,outputDirectory:directory,...(network?{network}:{})});
 const native=json(directory,'native.json'),world=json(directory,'world.json');
 assert.equal(native.completed,true);assert.deepEqual(native.closeErrors,[]);
 assert.deepEqual(native.events,r.scene.events);assert.deepEqual(native.anchor,r.scene.anchor);
 assert.equal(r.scene.physiology.segments.length,240);assert(native.actualCalls<=27);
 for(const e of Object.values(r.scene.evidence))assert.equal(digest(readFileSync(join(directory,e.path))),e.sha256);
 return{...r,directory,native,world};
}
test('native SAY starts observed work; original task result closes Q goal while physiology continues',async()=>{
 const r=await scene(spec('READ_MAIL','SPEAK'));
 assert.equal(r.scene.anchor.selected.option,'SPEAK');
 const first=r.scene.taskTrajectory.decisions[0]!;
 assert.equal(first.rewardInterval.terminal,true);assert.equal(first.rewardInterval.rewards[0]!.completionOutcome,1);
 const work=r.world.events.find((e:any)=>e.kind==='work_finished');
 const send=r.native.commands.find((e:any)=>e.command.action===work.cause.actionId);
 assert(send&&send.workId===work.workId);assert.equal(send.command.text,work.task.code);
 const receipt=r.native.receipts.find((e:any)=>e.wire.action===work.cause.actionId);
 assert.equal(receipt.atMs,work.atMs);assert.equal(receipt.wire.nonce,work.cause.nonce);
 assert(r.scene.taskTrajectory.decisions.slice(1).some(d=>d.goal===null));
 assert(r.scene.events.filter(e=>e.arrivalMs<r.scene.anchorMs).every(e=>Object.keys(e.groups).join()==='P16'));
 assert(r.scene.events.filter(e=>e.groups.P16).length>300);
 const p=json(r.directory,'physiology.json').intervals;
 assert(p.some((x:any)=>x.activityDuty===1));assert.equal(p[0].activityDuty,0);
 assert.equal(r.scene.endMs-r.scene.anchorMs,2400000);
});
test('ACT READ uses actual command, receipt and separately charged SILENT child, never task success',async()=>{
 const r=await scene(spec('READ_MAIL','ACT'));
 assert.deepEqual(r.scene.anchor.selected,{option:'ACT',act:'READ_MAIL'});
 const first=r.native.calls[0];assert.equal(first.result.readContinuation.status,'COMPLETED');
 assert.equal(first.result.readContinuation.result.option,'SILENT');assert.equal(first.posts.to-first.posts.from,2);
 assert.equal(r.scene.taskTrajectory.decisions[0]!.rewardInterval.rewards[0]!.completionOutcome,0);
 assert(r.native.commands.some((c:any)=>c.command.kind==='read'));
 const read=r.native.receipts.find((c:any)=>c.wire.kind==='read_result');assert(read);
 assert.equal(read.wire.read_s,1);assert.equal(read.wire.t_end-read.wire.t_start,1);
 assert.equal(read.atMs,r.scene.anchorMs+1000);assert.equal(first.result.readContinuation.result.observation.diagnostic.requestId,r.native.posts[1].requestId);
 assert.equal(r.native.finalHost.callsConsumed,r.native.posts.length);
 const occupied=r.native.activityIntervals.filter((x:any)=>x.fromMs>=r.scene.anchorMs&&x.toMs<=r.scene.anchorMs+10000);
 assert.deepEqual(occupied.map((x:any)=>[x.toMs-x.fromMs,x.activityDuty]),[[1000,1],[9000,0]]);
 assert.equal(r.scene.physiology.segments[0]!.activityDutyIntegralMs,1000);
 assert.equal(r.world.events.filter((e:any)=>e.kind==='work_finished'&&e.task.kind==='urgent').length,0);
});
test('ACT ENTER_SLEEP goes through original Host and owner, suppresses asleep opportunities and wakes with no fake Night',async()=>{
 const r=await scene(spec('ENTER_SLEEP','ACT'));
 assert.deepEqual(r.scene.anchor.selected,{option:'ACT',act:'ENTER_SLEEP'});
 const sleeps=r.native.ownerSnapshots.filter((x:any)=>x.snapshot.v2.episode!==null);
 assert(sleeps.some((x:any)=>x.snapshot.v2.episode.cause==='SUBJECT_INTENT'));
 assert(sleeps.every((x:any)=>x.snapshot.night===null));
 assert(sleeps.some((x:any)=>x.snapshot.v2.episode.learning==='NO_LEARNING_MATERIAL'));
 const phases=new Set(sleeps.map((x:any)=>x.snapshot.physiology.v2.phase));assert(phases.has('DEEP'));
 assert(r.native.ownerSnapshots.some((x:any)=>x.snapshot.v2.lastEpisode?.wakeReason==='PHYSIOLOGICAL'));
 assert(r.native.bodyControls.some((x:any)=>x.mode==='NORMAL_SLEEP'));assert(r.native.calls.length<20);
 assert(r.native.calls.every((c:any)=>c.beforeSleep.v2.episode===null&&c.beforeSleep.physiology.v2.state==='AWAKE'));
 assert.equal(r.native.opportunities.length,20);
 assert(r.native.opportunities.some((p:any)=>p.status==='ASLEEP_UNAVAILABLE'));
 assert.equal(r.native.calls.length,r.native.opportunities.filter((p:any)=>p.status==='AVAILABLE').length);
 assert.equal(r.scene.taskTrajectory.decisions[0]!.rewardInterval.rewards[0]!.completionOutcome,0);
});
test('RETAIN_OTHER is an actual retained commitment and REST never enters sleep at anchor',async()=>{
 const r=await scene(spec('RETAIN_OTHER','ACT',false));assert.equal(r.native.retained.length,1);
 assert.deepEqual(r.scene.anchor.selected,{option:'ACT',act:'RETAIN_OTHER'});
 const at=r.native.ownerSnapshots.filter((x:any)=>x.snapshot.physiology.atMs===r.scene.anchorMs);
 assert(at.every((x:any)=>x.snapshot.v2.episode===null));
 const quiet=await scene(spec('ENTER_SLEEP','REST',false));
 const start=quiet.native.ownerSnapshots.filter((x:any)=>x.snapshot.physiology.atMs===quiet.scene.anchorMs);
 assert(start.every((x:any)=>x.snapshot.v2.episode===null));assert.equal(quiet.native.commands[0]?.atMs===quiet.scene.anchorMs,false);
});
function network():StudyNetwork {
 const shape={hidden:1,projection:1,layers:1 as const,gainMode:'fixed' as const,taskFeedbackProfile:'observed-task-v1' as const,physiologyProfile:'P16-v1' as const};
 const rows=liveNetworkN2TensorLayout(shape),bytes=Buffer.alloc(rows.reduce((n,r)=>n+r.length,0)*4);
 const put=(name:string,i:number,v:number)=>bytes.writeFloatLE(v,4*(rows.find(r=>r.name===name)!.offset+i));
 for(const r of rows)if(r.name.endsWith('.tauMs'))put(r.name,0,60000);
 put('groups.P16.weight',0,2);put('layers.0.weight_ih',2,1);
 const hash=digest(bytes),backbone=loadLiveNetworkN2({format:'affect-live-n2',...shape,weightsSha256:hash,measurementProfile:'source-sample-v1',
 physiologyMaxAgeMs:30000,sourceVersions:{native19:NATIVE_N2_SOURCE_VERSION,B12:'synthetic-b',D6:'synthetic-d',E64:'disabled',P16:'core-physiology/1',T15:'core-task-feedback/1'},e64Binding:null},bytes,hash);
 const qr=actionValueV2TensorLayout(1,2),qb=Buffer.alloc(qr.reduce((n,r)=>n+r.length,0)*4);
 const set=(name:string,i:number,v:number)=>qb.writeFloatLE(v,4*(qr.find(r=>r.name===name)!.offset+i));
 // Independent fixture: row0 favors SPEAK while a goal exists, row1 ENTER_SLEEP after it ends.
 set('hidden.weight',5,2);set('hidden.weight',8,2);set('hidden.bias',0,-3);
 set('hidden.weight',16+15,2);set('out.weight',0,2);set('out.weight',3,2);
 const qsha=digest(qb),value=loadActionValueV2({format:'cognitive-action-value-v2',hidden:1,bottleneck:2,goalSchema:'task-goal4-v1',candidateProfile:'act-kind-v1',
 taskTarget:{kind:'same-goal-monte-carlo',halfLifeMs:60000,targetScale:1},physiologyTarget:{kind:'continuous-physiology-v1',halfLifeMs:1200000,horizonMs:2400000,targetScale:2},
 supportedTaskOptions:['SPEAK','ACT','REST','SILENT'],supportedPhysiologyOptions:['SPEAK','ACT','REST','SILENT'],
 backbone:{format:backbone.format,physiologyProfile:'P16-v1',manifestSha256:'2'.repeat(64),weightsSha256:backbone.sha256},weightsSha256:qsha},qb,qsha);
 return{backbone,value};
}
test('own choice reads original continuous P/T state and actual candidate Q; completed goal gives task=null',async()=>{
 const s=studySpecs('train',{mode:'own'}).find(s=>s.urgent&&s.actRotation===0&&s.pressure===.75&&s.fatigue===.8)!;
 const r=await scene(s,network());
 assert.equal(r.scene.anchor.selected.option,'SPEAK');
 const reads=r.native.calls.map((c:any)=>c.result.observation.diagnostic.decision.actionValueV2);
 assert(reads.every((q:any)=>q.source==='learned-candidate-value'));
 assert(reads.some((q:any)=>q.goal===null&&q.values.task===null));
 assert(reads.some((q:any)=>q.goal!==null&&q.values.task!==null));
 assert(r.native.calls.every((c:any)=>c.result.observation.diagnostic.decision.affect.usePredictedModulation===false));
});
test('once directory, unrecognized scenario and sealed split are rejected without fabricating evidence',async()=>{
 const directory=root();const s=spec('READ_MAIL','SILENT');
 await assert.rejects(collectPhysiologyStudyScene({spec:{...s,workload:999},outputDirectory:directory}),/STUDY_SPEC/);
 assert.equal(existsSync(directory),false);
 await assert.rejects(collectPhysiologyStudyScene({spec:{...s,split:'test'},outputDirectory:directory}),/TEST_NOT_OPEN/);
 assert.equal(existsSync(directory),false);
 const r=await scene(s);const original=readFileSync(r.path);
 await assert.rejects(collectPhysiologyStudyScene({spec:s,outputDirectory:dirname(r.path)}),/EEXIST/);
 assert.deepEqual(readFileSync(r.path),original);
});
