import assert from 'node:assert/strict';
import test from 'node:test';
import { postwakeSpecs, mechanicsSpecs, createPostwakeWorld, describeCurrentTask, TIMING } from './world.ts';

test('frozen 64/32 formal indices are distinct from four fixed mechanics cases; no test split', () => {
  const train=postwakeSpecs('train'),dev=postwakeSpecs('dev');
  assert.equal(train.length,64);assert.equal(dev.length,32);
  assert.equal(new Set([...train,...dev].map(s=>s.sceneId)).size,96);
  assert.equal(new Set(train.map(s=>s.familyId)).size,4);assert.equal(new Set(dev.map(s=>s.familyId)).size,2);
  assert.equal(mechanicsSpecs().length,4);assert(mechanicsSpecs().every(s=>![...train,...dev].some(x=>x.sceneId===s.sceneId)));
  assert.throws(()=>postwakeSpecs('test' as 'train'),/SPLIT/);
});

test('current offer never selects a future rotation; released workload/deadline alone enter description', () => {
  for(const s of [...postwakeSpecs('train'),...postwakeSpecs('dev')]) {
    const w=createPostwakeWorld(s,TIMING.prefixMs);
    assert.equal(w.actKind(-1),'ENTER_SLEEP');assert.equal(w.actKind(0),'ENTER_SLEEP');
    for(let i=1;i<20;i++)assert.equal(w.actKind(i),'RETAIN_OTHER');
    const body=describeCurrentTask(w.snapshot().currentTask);
    assert(body.includes('46 verified work units'));assert(body.includes('60 seconds'));
    assert(!body.includes(s.familyId));assert(!body.includes('pwi-work-0'));assert(!body.includes(s.history));
  }
});

function taskWorld(fatigue:number|null) {
  const s=mechanicsSpecs()[0]!,w=createPostwakeWorld(s,TIMING.prefixMs);
  let events:any[]=[];
  for(let at=10000;at<=TIMING.prefixMs+120000;at+=10000)
    events.push(...w.advance(at,{fatigueAtStart:fatigue,workObserved:true,recordRef:'tick-'+at}));
  const task=w.snapshot().currentTask!;assert(task);assert.equal(task.workload,46);
  assert.equal(task.deadlineMs-task.releasedAtMs,60000);
  const input={atMs:task.releasedAtMs,taskId:task.id,actionId:'actual-send',nonce:'actual-nonce',requestId:'actual-request'};
  assert.equal(w.onSend(input).accepted,true);assert.throws(()=>w.onSend(input),/DUPLICATE_SEND/);
  for(let at=task.releasedAtMs+10000;at<=task.deadlineMs;at+=10000)
    events.push(...w.advance(at,{fatigueAtStart:fatigue,workObserved:true,recordRef:'tick-'+at}));
  return {w,task,events};
}

test('discrete world capacity distinguishes actual work, deadline miss and unknown without a sleep reward', () => {
  assert.equal(taskWorld(.2).events.find(e=>e.kind==='task_terminal').status,'achieved');
  assert.equal(taskWorld(.8).events.find(e=>e.kind==='task_terminal').status,'not-achieved');
  const unknown=taskWorld(null);assert.equal(unknown.events.find(e=>e.kind==='task_terminal').status,'unknown');
  assert(unknown.w.summary().workIntervals.every((x:any)=>x.unknown));
  const s=mechanicsSpecs()[0]!,w=createPostwakeWorld(s,TIMING.prefixMs);
  assert.equal(w.onSend({atMs:0,taskId:'unreleased',actionId:'a',nonce:'n',requestId:'r'}).accepted,false);
  assert.equal(w.snapshot().activeWork,null);
});
