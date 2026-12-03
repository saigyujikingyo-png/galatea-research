import { constant, fitStateTargets } from './orient-fit.ts';
import { readRegulator } from './orient-regulator.ts';
import type { Triple } from './orient-regulator.ts';
import { replay } from './orient-replay.ts';
import { scoreWork, workCases } from './orient-work.ts';
import type { WorkCase } from './orient-work.ts';

function calibration(training:readonly WorkCase[]){
  const wins=[[0,0,0],[0,0,0]],counts=[[0,0,0],[0,0,0]];
  for(const {scene,truth} of training){
    const trace=replay(scene,constant([0,0,0]),'fixed',null);
    const seen=new Set<string>(),positiveAt=new Map<string,number>();
    let home=true;
    for(const [i,v] of trace.visits.entries()){
      if(v.returned){positiveAt.clear();home=true;}
      if(v.target!==null && v.read!==null){
        const salience=scene.slots[i]!.sides.find(x=>x.id===v.target)!.salience;
        const bin=salience<.4?0:salience<.7?1:2;
        const group=home && v.at-(positiveAt.get(v.target)??-Infinity)<800?1:0;
        const key=v.target+'/'+group+'/'+bin;
        if(!seen.has(key)){
          seen.add(key);counts[group]![bin]!++;
          if(v.target===truth.real && v.at>=truth.start && v.at<truth.end)wins[group]![bin]!++;
        }
        if(home){if(v.read>.25)positiveAt.set(v.target,v.at+12);else positiveAt.delete(v.target);}
      }
      if(v.switched)home=false;
    }
  }
  const rates=counts.map((row,g)=>row.map((n,b)=>n>=20?(wins[g]![b]!+1)/(n+2):
    (wins[0]![b]!+wins[1]![b]!+1)/(counts[0]![b]!+counts[1]![b]!+2)) as unknown as Triple);
  return {counts,wins,success:rates[0]!,afterPositive:rates[1]!};
}

export function trainWork(seed:number){
  const training=workCases(seed,48,false), cal=calibration(training), library:Triple[]=[];
  for(const p of [0,-.36,.36])for(const f of [0,-.36,.36])for(const d of [0,-.36,.36])library.push([p,f,d]);
  const utilities=library.map(base=>{
    const net=readRegulator({...constant(base,cal.success),afterPositive:cal.afterPositive}),sum=[0,0];
    for(const c of training){
      const trace=replay(c.scene,net,'fixed',null,undefined,c.states),score=scoreWork(c,trace);
      sum[0]!+=score.lowGain;sum[1]!+=score.highGain;
    }
    return sum;
  });
  const select=(value:(r:number[])=>number)=>utilities.reduce((best,r,i)=>value(r)>value(utilities[best]!)+1e-9?i:best,0);
  const base=library[select(r=>r[0]!+r[1]!)]!;
  const targets=[library[select(r=>r[0]!)]!,library[select(r=>r[1]!)]!];
  const samples=training.flatMap(c=>c.states.filter((_,i)=>i%4===0).map(state=>({state,target:targets[state[0]<.5?0:1]!})));
  const fitted=fitStateTargets(base,samples,seed);
  const model=readRegulator({version:1,base,success:cal.success,afterPositive:cal.afterPositive,hidden:fitted.hidden,output:fitted.output});
  return {model,report:{seed,trainingEpisodes:training.length,base,targets,calibration:cal,utilities,
    meanSquaredLoss:fitted.loss/(samples.length*3)}};
}
