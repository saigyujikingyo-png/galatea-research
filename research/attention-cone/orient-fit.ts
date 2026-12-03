import { randomStream } from './allocation.ts';
import { clamp, layer, readRegulator, residualScale } from './orient-regulator.ts';
import type { InternalState, Regulator, Triple } from './orient-regulator.ts';
import { cases } from './orient-scenes.ts';
import { metrics, replay, utility } from './orient-replay.ts';

export function constant(base:Triple,success?:Triple):Regulator {
  return readRegulator({version:1,base,hidden:Array(56).fill(0),output:Array(27).fill(0),...(success?{success}:{})});
}

/** Offline only. Targets are reference policies selected by actual training episode outcomes,
 * not hidden test labels or a hand-written mapping from physiology to motion. */
export function fit(seed:number) {
  const training=cases(seed,48,false);
  const wins=[0,0,0], total=[0,0,0];
  for(const {scene,truth} of training) {
    const reached=new Set<string>();
    const run=replay(scene,constant([0,0,0]),'fixed',scene.state);
    for(const [i,v] of run.visits.entries()) {
      if(v.target===null || v.read===null) continue;
      const coarse=scene.slots[i]!.sides.find(x=>x.id===v.target)!.salience;
      const bin=coarse<.40?0:coarse<.70?1:2, key=v.target+'/'+bin;
      if(reached.has(key)) continue;
      reached.add(key); total[bin]!++;
      if(truth.real===v.target && v.at>=truth.start && v.at<truth.end) wins[bin]!++;
    }
  }
  const success=wins.map((n,i)=>(n+1)/(total[i]!+2)) as unknown as Triple;
  const library:Triple[]=[];
  for(const pull of [0,-.72,.72]) for(const rate of [0,-.72,.72]) for(const diffusion of [0,-.72,.72])
    library.push([pull,rate,diffusion]);
  const utilities=library.map(base=>{
    const net=constant(base,success), sums=[0,0];
    for(const {scene,truth} of training) {
      const trace=replay(scene,net,'fixed',scene.state);
      sums[scene.state[0]<.5?0:1]!+=utility(metrics(trace,truth,scene),truth);
    }
    return sums;
  });
  const best=(score:(row:number[])=>number)=>utilities.reduce((a,row,i)=>score(row)>score(utilities[a]!)+1e-9?i:a,0);
  const global=best(r=>r[0]!+r[1]!), groups=[best(r=>r[0]!),best(r=>r[1]!)];
  const base=library[global]!;
  const samples=training.map(({scene:{state}})=>({state,target:library[groups[state[0]<.5?0:1]!]!}));
  const {hidden:h,output:w,loss}=fitStateTargets(base,samples,seed);
  const net=readRegulator({version:1,base,success,hidden:h,output:w});
  return {net,report:{seed,episodes:training.length,library:library.length,base,groupTargets:groups.map(i=>library[i]),
    wins,total,success,meanResidualLoss:loss/(training.length*3),trainingUtilities:utilities}};
}

/** The interpolator sees measured state and targets selected by training-only task outcomes. */
export function fitStateTargets(base:Triple,examples:readonly {state:InternalState;target:Triple}[],seed:number){
  const rng=randomStream(seed+491);
  const h=Array.from({length:56},()=>.40*(rng()-.5)), w=Array(27).fill(0) as number[];
  let loss=0;
  for(let epoch=0;epoch<90;epoch++) {
    loss=0;
    const shift=Math.floor(rng()*examples.length);
    for(let j=0;j<examples.length;j++) {
      const {state:s,target:bestForState}=examples[(j+shift)%examples.length]!;
      const x=s.map(v=>2*v-1), mid=layer(x,h,8), y=layer(mid,w,3);
      const target=base.map((v,k)=>clamp((bestForState[k]!-v)/residualScale,-.98,.98));
      const dy=y.map((v,k)=>(v-target[k]!)*(1-v*v));
      const dh=mid.map((v,k)=>(1-v*v)*dy.reduce((z,d,a)=>z+d*w[a*9+k]!,0));
      const rate=.028/(1+epoch*.015);
      for(let a=0;a<3;a++){
        for(let k=0;k<8;k++) w[a*9+k]!-=rate*dy[a]!*mid[k]!;
        w[a*9+8]!-=rate*dy[a]!;
        loss+=(y[a]!-target[a]!)**2;
      }
      for(let a=0;a<8;a++){
        for(let k=0;k<6;k++) h[a*7+k]!-=rate*dh[a]!*x[k]!;
        h[a*7+6]!-=rate*dh[a]!;
      }
    }
  }
  return {hidden:h,output:w,loss};
}
