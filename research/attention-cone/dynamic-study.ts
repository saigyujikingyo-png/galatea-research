/** True paths are integrated separately from the forecasting model. Only the scorer receives their final coordinates. */
import { randomStream } from './allocation.ts';
import type { Rng } from './allocation.ts';
import { densityAt, forecast, gazeForField, prepareTrack } from './dynamic-field.ts';
import type { Geometry } from './dynamic-field.ts';
import { cropContains } from './motion-cloud.ts';
import type { Point } from './motion-cloud.ts';
import type { ScreenSample } from '../../src/visual-reinspection.ts';

const kinds = ['straight','curve','changing','abrupt','fork','flash','absent'] as const;
type Kind = typeof kinds[number];
const width = 640, height = 480, each = 160;
type State = { x:number; y:number; angle:number };
function integrate(state: State, start: number, duration: number, angular: (t:number)=>number, speed: (t:number)=>number) {
  const dt = duration/24;
  for (let i=0; i<24; i++) {
    const t = start + (i+.5)*dt, rotation = angular(t)*dt, angle = state.angle + rotation/2;
    state.x += dt*speed(t)*Math.cos(angle); state.y += dt*speed(t)*Math.sin(angle);
    state.angle += rotation;
  }
}
function scene(kind: Kind, index: number, rng: Rng) {
  const dt=.12+.055*rng(), horizon=.26+.32*rng(), baseAngle=2*Math.PI*rng();
  const sign=rng()<.5?-1:1, rate=1.8+1.65*rng(), phase=2*Math.PI*rng(), speed=.21+.17*rng();
  const angular=(t:number) => {
    if (kind==='straight') return .14*Math.sin(2*t+phase);
    if (kind==='changing') return sign*3.5*Math.sin(3.2*t+phase);
    if (kind==='abrupt') return t<.035 ? .1 : sign*6.5;
    if (kind==='fork') return t<.04 ? 0 : t<.26 ? sign*5.4 : 0;
    return sign*rate;
  };
  const velocity=(t:number) => speed*(1+.12*Math.sin(3*t+phase));
  const state:State = {x:0,y:0,angle:baseAngle}, observed:Point[] = [{x:0,y:0}];
  for(let i=0;i<7;i++){
    integrate(state,(i-7)*dt,dt,angular,velocity); observed.push({x:state.x,y:state.y});
  }
  const offset={x:.50+.08*(rng()-.5)-state.x,y:.50+.08*(rng()-.5)-state.y};
  const location=()=>({x:offset.x+state.x,y:offset.y+state.y});
  const past=observed.map((s,i)=>({x:s.x+offset.x+.006*(rng()-.5),y:s.y+offset.y+.006*(rng()-.5),t:10+(i-7)*dt}));
  integrate(state,0,horizon/2,angular,velocity);
  const middle=location();
  integrate(state,horizon/2,horizon/2,angular,velocity);
  const target=kind==='absent'?null:location();
  const clutter = kind==='flash' || kind==='absent' || index%4===1;
  const cue:ScreenSample|null = index%4===0 ? null : {
    x:clutter ? .5+.5*(rng()-.5) : Math.round((middle.x+.07*(rng()-.5))*16)/16,
    y:clutter ? .5+.5*(rng()-.5) : Math.round((middle.y+.07*(rng()-.5))*12)/12,
    t:10+horizon/2,
  };
  return { input:{past,frame:{width,height,t:10+horizon},cue},target };
}
const arms: { name:string; mode:Geometry; updated:boolean }[] = [
  {name:'03',mode:'straight',updated:false}, {name:'straight_fixed',mode:'straight',updated:false},
  {name:'bend_fixed',mode:'bend',updated:false}, {name:'straight_updated',mode:'straight',updated:true},
  {name:'bend_updated',mode:'bend',updated:true}, {name:'neutral_updated',mode:'neutral',updated:true},
];
function study(goalComparison:boolean) {
  const seed=goalComparison ? 1956211 : 7314409;
  const policies=goalComparison ? [...arms,{name:'bend_reacquire',mode:'bend' as const,updated:true}] : arms;
  const results=kinds.map((kind,j)=>{
    const rng=randomStream(seed+j*4909);
    const scenes=Array.from({length:each},(_,i)=>scene(kind,i,rng));
    const cases=scenes.map(s=>({...s,track:prepareTrack(s.input.past,false)!}));
    const metrics=policies.map(arm=>{
      let looks=0,present=0,hits=0,absent=0,sumLog2Density=0,clamped=0;
      for(const {input,track,target} of cases){
        const field=forecast(track,input.frame,input.cue,arm.mode,arm.updated)!;
        const goal=arm.name==='bend_reacquire' ? 'reacquire' : 'focus';
        const gaze=arm.name==='03'?field.original:gazeForField(field,input.frame,goal);
        looks++;
        if(target===null){absent++;continue;}
        present++;hits+=Number(cropContains(gaze,target,input.frame));
        if(arm.name!=='03'){
          const probabilityDensity=densityAt(field,target);
          clamped+=Number(probabilityDensity<1e-300);sumLog2Density+=Math.log2(Math.max(1e-300,probabilityDensity));
        }
      }
      return {arm:arm.name,looks,present,hits,absent,meanLog2Density:arm.name==='03'||present===0?null:sumLog2Density/present,clamped};
    });
    return {kind,metrics};
  });
  return {synthetic:true,independentlyIntegrated:true,width,height,zoom:4,uniqueCases:kinds.length*each,results};
}
function illustration() {
  const r=.30, omega=2.4;
  const past=Array.from({length:8},(_,i)=>{
    const t=(i-7)*.11;
    return {x:.50+r*Math.sin(omega*t),y:.40+r*(1-Math.cos(omega*t)),t:10+t};
  });
  const track=prepareTrack(past,false)!;
  const sections=[.10,.29,.52].map(h=>forecast(track,{width,height,t:10+h},null,'bend',true)!.envelope);
  const straight=[-.30,-.15,0].map(t=>({x:.43+.65*t,y:.50,t:10+t}));
  const otherTrack=prepareTrack(straight,false)!;
  const cases=[null,{x:.59,y:.655,t:10.38},{x:.59,y:.345,t:10.38}].map(cue=>
    forecast(otherTrack,{width,height,t:10.56},cue,'bend',true)!);
  return {past,sections,cases};
}
const result=process.argv.includes('--illustration')?illustration():study(process.argv.includes('--goal-comparison'));
process.stdout.write(JSON.stringify(result)+'\n');
