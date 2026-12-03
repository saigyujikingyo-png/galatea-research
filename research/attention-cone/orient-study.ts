import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fit } from './orient-fit.ts';
import { readRegulator } from './orient-regulator.ts';
import { cases, donors } from './orient-scenes.ts';
import type { Scene, Truth } from './orient-scenes.ts';
import { arms, metrics, replay } from './orient-replay.ts';
import type { Arm, Trace } from './orient-replay.ts';

type View = Omit<Scene,'slots'> & {slots:Omit<Scene['slots'][number],'readings'>[]};
type Feedback = {id:string; exposures:Record<string,number|null>[]};
type Prediction = {id:string; byArm:Record<Arm,Trace>};
const [cmd,folder,subject,path]=process.argv.slice(2);
if(!folder || !subject) throw Error('orient-study.ts fit|bank|predict|score DIRECTORY SEED [WEIGHTS]');
const seed=Number(subject);
if(!Number.isSafeInteger(seed)||seed<0) throw Error('seed required');
const name=(suffix:string)=>join(folder,subject+'-'+suffix);
const load=<T>(suffix:string):T[]=>readFileSync(name(suffix),'utf8').trimEnd().split('\n').map(x=>JSON.parse(x) as T);
const save=(suffix:string,value:unknown)=>writeFileSync(name(suffix),JSON.stringify(value,null,2)+'\n',{flag:'wx'});
const rows=(suffix:string,r:unknown[])=>writeFileSync(name(suffix),r.map(x=>JSON.stringify(x)).join('\n')+'\n',{flag:'wx'});

if(cmd==='fit') {
  const result=fit(seed); save('weights.json',result.net); save('training.json',result.report);
  console.log(JSON.stringify({episodes:result.report.episodes,policyCount:result.report.library,calibration:result.report.success}));
} else if(cmd==='bank') {
  const bank=cases(seed,48,true);
  rows('views.ndjson',bank.map(({scene})=>({...scene,slots:scene.slots.map(({readings:_,...v})=>v)})));
  rows('exposures.ndjson',bank.map(({scene})=>({id:scene.id,exposures:scene.slots.map(s=>s.readings)})));
  rows('truth.ndjson',bank.map(c=>c.truth));console.log(bank.length+' independently generated episodes');
} else if(cmd==='predict') {
  if(!path) throw Error('frozen weights required');
  const net=readRegulator(JSON.parse(readFileSync(path,'utf8')));
  const views=load<View>('views.ndjson'), feedback=load<Feedback>('exposures.ndjson');
  if(views.length!==feedback.length) throw Error('bank sizes differ');
  const peers=donors(views.map(scene=>({scene})),seed+37511);
  const predictions=views.map((v,i)=>{
    const f=feedback[i]!;
    if(v.id!==f.id || v.slots.length!==f.exposures.length) throw Error('bad exposure binding');
    const scene:Scene={...v,slots:v.slots.map((s,j)=>({...s,readings:f.exposures[j]!}))};
    return {id:v.id,byArm:Object.fromEntries(arms.map(arm=>[arm,replay(scene,net,arm,arm==='shuffled'?peers.get(v.id)!:v.state)]))};
  });
  rows('decisions.ndjson',predictions);console.log(predictions.length+' paired predictions, '+arms.length+' arms');
} else if(cmd==='score') {
  const views=load<View>('views.ndjson'), truth=load<Truth>('truth.ndjson'), predictions=load<Prediction>('decisions.ndjson');
  if(views.length!==truth.length || truth.length!==predictions.length) throw Error('incomplete bank');
  const totals:Record<string,Record<string,Record<string,number>>>={};
  const paired:Record<string,Record<string,{win:number;loss:number;tie:number}>>={};
  for(const [i,t] of truth.entries()){
    const p=predictions[i]!, view=views[i]!;
    if(t.id!==p.id || t.id!==view.id) throw Error('bad score binding');
    const scores=Object.fromEntries(arms.map(arm=>[arm,metrics(p.byArm[arm],t,view)])) as Record<Arm,ReturnType<typeof metrics>>;
    const regime=t.shifted?'shifted':'nominal';
    for(const key of ['all',regime,regime+'/'+t.family,regime+'/state'+t.group]) {
      const group=totals[key]??={};
      for(const arm of arms) {
        const sum=group[arm]??={episodes:0};
        sum.episodes!++;
        for(const [name,value] of Object.entries(scores[arm])) sum[name]=(sum[name]??0)+value;
      }
      const comparisons=paired[key]??={};
      for(const other of ['fixed','shuffled','fast-only','kelly-off'] as const) {
        const du=utilityDifference(scores.learned,scores[other]);
        const a=comparisons[other]??={win:0,loss:0,tie:0};
        if(du===0) a.tie++; else if(du>0) a.win++; else a.loss++;
      }
    }
  }
  save('scores.json',{episodes:truth.length,totals,paired});
  console.log(JSON.stringify({episodes:truth.length,nominal:totals.nominal,shifted:totals.shifted}));
} else throw Error('unknown mode');

function utilityDifference(a:ReturnType<typeof metrics>,b:ReturnType<typeof metrics>) {
  // Paired net correct versus false commitments and unsafe returns, one vote per complete scene.
  return (a.timely-b.timely)-(a.wrong-b.wrong)-(a.unsafe-b.unsafe);
}
