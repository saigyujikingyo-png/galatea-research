import assert from 'node:assert/strict';
import test from 'node:test';
import type { Point } from './motion-cloud.ts';
import { attentionKernel, densityAt, forecast, gazeForField, planFieldRehearsal, prepareTrack } from './dynamic-field.ts';
import { randomStream } from './allocation.ts';
import type { Envelope, Forecast } from './dynamic-field.ts';

const image = {width:640, height:480};
const targetFrame = {...image,t:10.56};
function arc(t:number, sign=1) {
  const r=.30, omega=2.4;
  return {x:.50+r*Math.sin(omega*t), y:.40+sign*r*(1-Math.cos(omega*t)), t:10+t};
}
function path(sign=1) {
  return Array.from({length:8},(_,i)=>arc((i-7)*.1,sign));
}
const straight = [-.30,-.15,0].map(t=>({x:.43+.65*t,y:.50,t:10+t}));
const dist = (a:Point,b:Point) => Math.hypot(a.x-b.x,a.y-b.y);
function localPoint(e:Envelope, u:number, v:number) {
  const c=Math.cos(e.heading), s=Math.sin(e.heading);
  return {x:e.centre.x+e.along*u*c-e.across*v*s,y:e.centre.y+e.along*u*s+e.across*v*c};
}

test('the measured centreline drifts and turns in either direction; forecast sections also rotate and stretch', () => {
  for(const sign of [-1,1]) {
    const track=prepareTrack(path(sign),false)!;
    const a=forecast(track,{...image,t:10.1},null,'bend',true)!;
    const b=forecast(track,targetFrame,null,'bend',true)!;
    const linear=forecast(track,targetFrame,null,'straight',true)!;
    assert.ok(dist(b.envelope.centre,arc(.56,sign))<.006);
    assert.ok(dist(linear.envelope.centre,arc(.56,sign))>.10);
    assert.ok(dist(a.envelope.centre,b.envelope.centre)>.20);
    assert.ok(sign*(b.envelope.heading-a.envelope.heading)>.9);
    assert.ok(b.envelope.along>a.envelope.along && b.envelope.along>b.envelope.across);
    assert.equal(Math.sign(b.envelope.bend), sign);
    const u=.85, warp=b.envelope.bend*u*u;
    assert.ok(attentionKernel(b.envelope,localPoint(b.envelope,u,warp))>
      attentionKernel(b.envelope,localPoint(b.envelope,u,-warp)));
  }
});

test('changing only the shape or focus leaves the predicted probability density and mass unchanged', () => {
  const track=prepareTrack(path(),false)!;
  const a=forecast(track,targetFrame,null,'bend',true,0)!, b=forecast(track,targetFrame,null,'bend',true,1)!;
  const c=forecast(track,targetFrame,null,'neutral',true)!;
  assert.deepEqual(a.components,b.components); assert.deepEqual(b.components,c.components);
  assert.notDeepEqual(a.envelope,b.envelope);
  assert.equal(a.envelope.along,a.envelope.across); assert.equal(a.envelope.bend,0);
  assert.ok(Math.abs(attentionKernel(a.envelope,localPoint(a.envelope,.8,0))-
    attentionKernel(a.envelope,localPoint(a.envelope,0,.8)))<1e-12);
  for(const pt of [arc(.2),arc(.56),{x:.2,y:.3}]) {
    assert.equal(densityAt(a,pt),densityAt(c,pt));
  }
  assert.ok(Math.abs(b.components.reduce((s,g)=>s+g.mass,0)-1)<1e-12);
});

test('opposite peripheral cues tilt the two turning hypotheses without moving the geometric envelope', () => {
  const track=prepareTrack(straight,false)!;
  const up={x:.59,y:.655,t:10.38}, down={x:.59,y:.345,t:10.38};
  const a=forecast(track,targetFrame,up,'bend',true)!, b=forecast(track,targetFrame,down,'bend',true)!;
  assert.deepEqual(a.envelope,b.envelope);
  const [left,right]=[2,3];
  assert.ok(a.components[left]!.mass > 5*a.components[right]!.mass);
  assert.ok(b.components[right]!.mass > 5*b.components[left]!.mass);
  const optimumA=a.components[left]!.centre, optimumB=b.components[right]!.centre;
  assert.ok(densityAt(a,optimumA)>densityAt(b,optimumA));
  assert.ok(densityAt(b,optimumB)>densityAt(a,optimumB));
  assert.deepEqual(gazeForField(a,image,'focus'),gazeForField(b,image,'focus'));
  const gazeA=gazeForField(a,image,'reacquire'), gazeB=gazeForField(b,image,'reacquire');
  assert.equal(gazeA.zoom,4); assert.equal(gazeB.zoom,4);
  assert.ok(gazeA.y>gazeB.y); assert.deepEqual(a,forecast(track,targetFrame,up,'bend',true));
});

test('a later direct deviation opens the search; rereading the same observation cannot sharpen it', () => {
  const before=prepareTrack(straight,false)!;
  const last=straight.at(-1)!;
  const unexpected=[...straight.slice(0,-1),{...last,y:.60}];
  const after=prepareTrack(unexpected,false)!;
  const base=forecast(before,targetFrame,null,'bend',true)!, wider=forecast(after,targetFrame,null,'bend',true)!;
  assert.ok(wider.envelope.along*wider.envelope.across > 2*base.envelope.along*base.envelope.across);
  const prior=after.evidence.slice();
  for(let i=0;i<3;i++) gazeForField(wider,image);
  assert.deepEqual(after.evidence,prior);
  assert.deepEqual(forecast(after,targetFrame,null,'bend',true),wider);
});

test('a round attention section can coexist with two density peaks and an unlikely midpoint', () => {
  const state=forecast(prepareTrack(straight,false)!,targetFrame,null,'bend',true,0)!;
  const data:Forecast={...state,components:[.35,.65].map(x=>({
    centre:{x,y:.5}, heading:0, along:.025, across:.028, mass:.5,
  }))};
  assert.ok(densityAt(data,{x:.35,y:.5})>1e4*densityAt(data,{x:.5,y:.5}));
  assert.ok(Math.abs(densityAt(data,{x:.35,y:.5})-densityAt(data,{x:.65,y:.5}))<1e-9);
});

test('expired, moving-camera and mistimed observations cannot masquerade as a new direction', () => {
  assert.equal(prepareTrack(straight,true),null);
  const track=prepareTrack(straight,false)!;
  assert.equal(forecast(track,{...image,t:10.61},null,'bend',true),null);
  assert.equal(forecast(track,{...image,t:9.99},null,'bend',true),null);
  const plain=forecast(track,targetFrame,null,'bend',true)!;
  for(const t of [9.99,10,10.57]) {
    assert.deepEqual(forecast(track,targetFrame,{x:.59,y:.655,t},'bend',true),plain);
  }
  assert.deepEqual(forecast(track,targetFrame,{x:.59,y:.655,t:10.38},'bend',false),
    forecast(track,targetFrame,null,'bend',false));
});

test('the same finite posterior can direct private steps to opposite locations when the focus moves', () => {
  const source=forecast(prepareTrack(straight,false)!,targetFrame,null,'bend',true)!;
  const centres=[{x:.30,y:.50},{x:.70,y:.50}];
  const components=centres.map(centre=>({centre,heading:0,along:.015,across:.010,mass:.5}));
  const at=(i:number):Forecast=>({...source,components,
    envelope:{centre:centres[i]!,heading:0,along:.050,across:.040,bend:.25}});
  const a=planFieldRehearsal(at(0),12,randomStream(95)), b=planFieldRehearsal(at(1),12,randomStream(95));
  assert.deepEqual(a.visits,[12,0]); assert.deepEqual(b.visits,[0,12]);
  assert.ok(a.privateSteps[0]!>0 && b.privateSteps[1]!>0);
  assert.equal(a.privateSteps[1],0); assert.equal(b.privateSteps[0],0);
  assert.deepEqual(components.map(g=>g.mass),[.5,.5]);
});
