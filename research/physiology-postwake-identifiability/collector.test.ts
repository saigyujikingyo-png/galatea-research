import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {existsSync,mkdtempSync,readFileSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {collectPostwakeScene} from './collect.ts';
import {mechanicsSpecs} from './world.ts';
const sha=(b:Uint8Array)=>createHash('sha256').update(b).digest('hex');
const json=(p:string)=>JSON.parse(readFileSync(p,'utf8'));
function prefix(scene:any) {
  const rows=structuredClone(scene.events.slice(0,scene.anchor.eventCut));
  for(const e of rows){delete e.recordRef;if(e.groups.P16)e.groups.P16.measurement.sourceEpoch='<independent-owner>';}
  return rows;
}

test('four separate original Host branches and two causal histories; no formal index is consumed',async()=>{
  const root=mkdtempSync(join(tmpdir(),'postwake-native-mechanics-'));
  writeFileSync(join(root,'INDEX.json'),JSON.stringify({source:'MECHANICS_ONLY',cases:4,formalScenes:0,noModelOrMedia:true}),{flag:'wx'});
  const saved:any[]=[];
  for(const spec of mechanicsSpecs()) {
    const directory=join(root,spec.sceneId),r=await collectPostwakeScene({spec,outputDirectory:directory});
    const native=json(join(directory,'native.json')),world=json(join(directory,'world.json'));
    assert.equal(native.completed,true);assert.deepEqual(native.closeErrors,[]);assert.equal(world.completed,true);
    assert.equal(r.scene.anchor.selected.option,spec.firstAction);assert.equal(r.scene.anchor.context.goal,null);
    assert.equal(r.scene.endMs-r.scene.anchorMs,2400000);assert.equal(r.scene.anchorMs-r.scene.startMs,1260000);
    assert.equal(r.scene.physiology.segments.length,240);assert(native.actualCalls<=21);
    assert.equal(native.actualCalls,native.posts.length);assert.equal(native.actualCalls,native.finalHost.callsConsumed);
    assert.equal(native.opportunities.length,21);assert(native.calls.every((c:any)=>c.beforeSleep.v2.episode===null));
    const call=native.calls.find((c:any)=>c.recordRef===r.scene.anchor.traceRef);
    assert.equal(call.index,0);assert.deepEqual(call.beforeSleep,native.prefixProof.cutSleep);
    for(const a of ['SPEAK','ACT','REST','SILENT'])assert.equal(call.result.observation.diagnostic.decision.mask[a],true);
    if(spec.history==='naturally-woken') {
      assert.equal(call.beforeSleep.v2.lastEpisode.wakeReason,'PHYSIOLOGICAL');
      assert.equal(call.beforeSleep.v2.lastEpisode.cause,'SUBJECT_INTENT');
      assert(call.beforeSleep.physiology.v2.lastSleep.durationMs>=600000);
      assert(r.scene.anchorMs-call.beforeSleep.physiology.v2.lastSleep.wokeAtMs>=60000);
      assert(native.bodyControls.some((p:any)=>p.mode==='NORMAL_SLEEP'));
    } else {assert.equal(call.beforeSleep.v2.lastEpisode,null);assert.equal(call.beforeSleep.physiology.v2.lastSleep,null);}
    assert(native.ownerSnapshots.every((r:any)=>r.snapshot.night===null));
    assert.equal(world.events.filter((e:any)=>e.kind==='goal_set').length,3);
    assert.equal(world.events.filter((e:any)=>e.kind==='task_terminal').length,3);
    for(const release of world.events.filter((e:any)=>e.kind==='goal_set'))
      for(const post of native.posts.filter((p:any)=>p.atMs<release.atMs))assert(!JSON.stringify(post.body).includes(release.task.code));
    for(const post of native.posts)assert(!JSON.stringify(post.body).includes(spec.familyId));
    for(const e of Object.values(r.scene.evidence))assert.equal(sha(readFileSync(join(directory,e.path))),e.sha256);
    saved.push({...r,native,world});
  }
  assert.deepEqual(prefix(saved[0].scene),prefix(saved[1].scene));
  assert.deepEqual(saved[0].scene.anchor.context,saved[1].scene.anchor.context);
  const acted=saved[0],quiet=saved[1];
  assert(acted.native.opportunities.some((x:any)=>x.index>0&&x.status==='ASLEEP_UNAVAILABLE'));
  assert(acted.native.ownerSnapshots.some((x:any)=>x.snapshot.v2.episode?.enteredAtMs===acted.scene.anchorMs));
  assert(quiet.native.ownerSnapshots.filter((x:any)=>x.snapshot.physiology.atMs>=quiet.scene.anchorMs).every((x:any)=>x.snapshot.v2.episode===null));
  const original=readFileSync(saved[0].path);
  await assert.rejects(collectPostwakeScene({spec:mechanicsSpecs()[0]!,outputDirectory:join(root,mechanicsSpecs()[0]!.sceneId)}),/EEXIST/);
  assert.deepEqual(readFileSync(saved[0].path),original);
  const bad=join(root,'invalid');
  await assert.rejects(collectPostwakeScene({spec:{...mechanicsSpecs()[0]!,initialFatigue:.5 as .2},outputDirectory:bad}),/SPEC/);
  assert.equal(existsSync(bad),false);
  const entries=saved.map(x=>({path:x.path,sha256:x.sha256,sceneId:x.scene.sceneId}));
  writeFileSync(join(root,'mechanics.json'),JSON.stringify({schemaVersion:'postwake-mechanics-v1',entries},null,2)+'\n',{flag:'wx'});
  process.stdout.write(JSON.stringify({mechanicsRoot:root,cases:4,formalScenes:0,actualCalls:saved.reduce((n,x)=>n+x.native.actualCalls,0)})+'\n');
});
