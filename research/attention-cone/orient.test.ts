import assert from 'node:assert/strict';
import test from 'node:test';
import { OrientReturn } from './orient-return.ts';
import { constant } from './orient-fit.ts';
import { regulate, readRegulator } from './orient-regulator.ts';
import type { InternalState } from './orient-regulator.ts';
import { cases, donors, ticks } from './orient-scenes.ts';
import { arms, replay } from './orient-replay.ts';
import { PendingEpisodes } from '../temporal-continuity/resume.ts';

const claim={ref:{id:'main',revision:2},itemId:0,sourceKey:'original'};
const other={...claim,sourceKey:'other'};
const state:InternalState=[.4,.4,.1,.8,.3,.9], net=constant([-.72,.72,-.72]);
const base={episode:'study',anchor:claim,beganAt:0,seed:4,regulator:net,mode:'fixed' as const};
const frame=(seq:number,t:number,bright=true)=>({seq,t,home:{x:0,y:0},sides:bright?[{id:'window',x:.05,y:.05,salience:1}]:[],state});
const answer=(id:string,target:string|null,seq:number,t:number,support:number)=>({lookId:id,target,seq,measuredAt:t+3,receivedAt:t+5,support});

test('a spot to inspect can be proposed without evidence for switching; a flash is not two witnesses',()=>{
  for(const gate of ['dual','fast'] as const) {
    const o=new OrientReturn({...base,gate});
    let seen=false;
    for(let k=1;k<=20;k++) {
      const t=k*230, l=o.look(frame(k,t))!;
      if(l.target===null) continue;
      assert.equal(o.foreground,null);
      assert.equal(o.expose(answer('wrong',l.target,k,t,1)),null);
      assert.equal(o.expose({...answer(l.id,l.target,k,t,1),measuredAt:t}),null);
      const r=o.expose(answer(l.id,l.target,k,t,1));
      assert.equal(!!r,gate==='fast');
      assert.equal(o.expose(answer(l.id,l.target,k+1,t+10,1)),null);
      assert.equal(o.foreground,null);
      if(r){assert(o.accept(r,t+6));assert(!o.accept(r,t+7));}
      seen=true;break;
    }
    assert(seen);
  }
});

test('native cadence supports two distinct one-second looks, rejects early slots, expired and replayed readings',()=>{
  const o=new OrientReturn({...base,cadence:'native-look'});
  let won=false, sideReads=0;
  for(let k=1;k<12;k++){
    const t=k*1050, l=o.look(frame(2*k,t))!;
    assert(l);assert.equal(o.look(frame(2*k+1,t+60)),null);
    assert.equal(o.expose({...answer(l.id,l.target,k,t,.99),receivedAt:t+700}),null);
    if(l.target!==null)sideReads++;
    const r=o.expose(answer(l.id,l.target,k,t,.99));
    if(r){assert(sideReads>=2);assert(o.accept(r,t+6));won=true;break;}
  }
  assert(won);
});

test('owner accepts an exact resumption once; a later independent interruption can take the foreground',()=>{
  const o=new OrientReturn(base),p=new PendingEpisodes();
  p.mark({key:'job',order:1,at:0,cues:[1,0],pointer:claim},[1,0,0]);
  p.mark({key:'alternative',order:1,at:0,cues:[0,1],pointer:other},[0,1,0]);
  let seq=0;
  function interrupt(){
    for(let i=0;i<40;i++){
      seq++;const t=seq*250, l=o.look(frame(seq,t))!;
      const r=o.expose(answer(l.id,l.target,seq,t,1));
      if(r){assert(o.accept(r,t+6));return t+10;}
    }
    throw Error('no funded switch');
  }
  const at=interrupt();
  const input={completed:'window',at,pending:p,cues:[1,0],situation:[1,0,0],offered:[other,claim]};
  assert.equal(o.foreground,'window');
  assert.equal(o.resume({...input,offered:[other]}),null);
  assert.equal(o.resume({...input,cues:[0,1]}),null);
  const wanted=o.resume(input);assert.deepEqual(wanted,claim);assert.equal(o.foreground,'window');
  assert(!o.commitReturn(input,other));assert(o.commitReturn(input,wanted!));assert.equal(o.foreground,null);
  assert(!o.commitReturn(input,wanted!));assert.equal(o.resume(input),null);
  assert.equal(o.expose(answer('study/'+seq,'window',seq,at,1)),null);
  seq++;assert.equal(o.look(frame(seq,seq*250,false))!.target,null);
  const at2=interrupt();
  assert(p.close('job',2,claim));assert.equal(o.resume({...input,at:at2}),null);
});

test('bounded fitted residuals can change pull, visit rate and RMS step independently of measured target coordinates',()=>{
  const h=Array(56).fill(0),w=Array(27).fill(0);
  h[0]=1;w[0]=1;w[9]=-1;w[18]=.7;
  const model=readRegulator({version:1,base:[0,0,0],hidden:h,output:w});
  const low=regulate(model,[0,0,0,0,0,0],'learned'),high=regulate(model,[1,0,0,0,0,0],'learned');
  assert(high.pull>low.pull && high.frequency<low.frequency);
  assert(Math.sqrt(high.diffusion/high.frequency)>Math.sqrt(low.diffusion/low.frequency));
  assert.deepEqual(regulate(model,null,'learned'),regulate(model,state,'fixed'));
  assert.throws(()=>readRegulator({...model,success:[-1,0,1]}));
  const o=new OrientReturn({...base,regulator:model,mode:'learned'});
  const input=frame(1,500), stored=structuredClone(input.sides);
  const a=o.look(input)!;assert.deepEqual(input.sides,stored);assert.notDeepEqual(a.search,input.home);
  assert.equal(o.look(input),null);
});

test('quarter Kelly changes allocation only with a positive estimated edge and spends exactly one slot',()=>{
  const count=(p:number,kelly:boolean)=>{
    let peripheral=0;
    for(let seed=0;seed<600;seed++){
      const v=new OrientReturn({...base,seed,regulator:constant([0,0,0],[p,p,p]),kelly});
      if(v.look(frame(0,500))!.target!==null) peripheral++;
    }
    return peripheral;
  };
  assert.equal(count(.25,true),count(.25,false));assert(count(.9,true)>count(.9,false));
});

test('all arms pay the same number of real observation opportunities; the whole-state control has no self donors',()=>{
  const panels=cases(923,2,true), permutation=donors(panels,852);
  assert.equal(new Set(permutation.values()).size,panels.length);
  for(const {scene} of panels.slice(0,8)) {
    assert.notEqual(permutation.get(scene.id),scene.state);
    for(const arm of arms){
      const r=replay(scene,net,arm,arm==='shuffled'?permutation.get(scene.id)!:scene.state);
      assert.equal(r.visits.length,ticks);assert.equal(new Set(r.visits.map(v=>v.at)).size,ticks);
    }
  }
});
