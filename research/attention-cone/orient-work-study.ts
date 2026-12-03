import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { readRegulator } from './orient-regulator.ts';
import type { InternalState } from './orient-regulator.ts';
import { donors } from './orient-scenes.ts';
import type { Scene, Truth } from './orient-scenes.ts';
import { arms, replay } from './orient-replay.ts';
import type { StudyArm, Trace } from './orient-replay.ts';
import { trainWork } from './orient-work-fit.ts';
import { foregroundWorker, scoreWork, workCases } from './orient-work.ts';
import type { Workload, WorkReceipt } from './orient-work.ts';

type View={scene:Omit<Scene,'slots'> & {slots:Omit<Scene['slots'][number],'readings'>[]};states:InternalState[];reversed:boolean};
type Environment={id:string;exposures:Record<string,number|null>[];desk:Workload};
type Predictions={id:string;byArm:Record<StudyArm,{trace:Trace;receipts:WorkReceipt[]}>};
const variants:readonly StudyArm[]=[...arms,'fresh-two'];
const [cmd,directory,rawSeed,weights]=process.argv.slice(2);
const seed=Number(rawSeed);
if(!directory||!rawSeed||!Number.isSafeInteger(seed)||seed<0)throw Error('orient-work-study.ts fit|bank|predict|score DIRECTORY SEED [WEIGHTS]');
const path=(kind:string)=>join(directory,'work-'+seed+'-'+kind);
const rows=<T>(kind:string):T[]=>readFileSync(path(kind),'utf8').trimEnd().split('\n').map(s=>JSON.parse(s) as T);
const save=(kind:string,data:unknown)=>writeFileSync(path(kind),JSON.stringify(data,null,2)+'\n',{flag:'wx'});
const saveRows=(kind:string,data:unknown[])=>writeFileSync(path(kind),data.map(d=>JSON.stringify(d)).join('\n')+'\n',{flag:'wx'});
function restore(view:View,feedback:Environment):Scene{
  if(view.scene.id!==feedback.id||view.scene.slots.length!==feedback.exposures.length)throw Error('feedback mismatch');
  return {...view.scene,slots:view.scene.slots.map((s,i)=>({...s,readings:feedback.exposures[i]!}))};
}

if(cmd==='fit'){
  const {model,report}=trainWork(seed);save('weights.json',model);save('training.json',report);
  console.log(JSON.stringify({base:report.base,targets:report.targets,rates:[model.success,model.afterPositive]}));
}else if(cmd==='bank'){
  const bank=workCases(seed,48,true);
  saveRows('views.ndjson',bank.map(({scene,states,truth})=>({states,reversed:truth.shifted,scene:{...scene,
    slots:scene.slots.map(({readings:_,...s})=>s)}})));
  saveRows('environment.ndjson',bank.map(({scene,desk})=>({id:scene.id,desk,exposures:scene.slots.map(s=>s.readings)})));
  saveRows('truth.ndjson',bank.map(c=>c.truth));console.log(bank.length+' scenes in paired climates');
}else if(cmd==='predict'){
  if(!weights)throw Error('frozen weights file required');
  const model=readRegulator(JSON.parse(readFileSync(weights,'utf8'))),views=rows<View>('views.ndjson'),envs=rows<Environment>('environment.ndjson');
  if(views.length!==envs.length)throw Error('environment incomplete');
  const shuffled=new Map<string,InternalState[]>();
  for(const climate of [false,true]){
    const peers=donors(views.filter(v=>v.reversed===climate).map(v=>({scene:{id:v.scene.id,state:v.states}})),seed+49103);
    for(const [id,trajectory] of peers)shuffled.set(id,trajectory);
  }
  const results=views.map((view,i)=>{
    const env=envs[i]!,scene=restore(view,env);
    const pairs=variants.map(arm=>{
      const worker=foregroundWorker(env.desk,scene.original.sourceKey);
      const trajectory=arm==='shuffled'?shuffled.get(scene.id)!:view.states;
      const trace=replay(scene,model,arm,null,worker.observe,trajectory);
      return [arm,{trace,receipts:worker.receipts}] as const;
    });
    return {id:scene.id,byArm:Object.fromEntries(pairs)};
  });
  saveRows('predictions.ndjson',results);console.log(results.length+' complete runs x '+variants.length+' controls');
}else if(cmd==='score'){
  const views=rows<View>('views.ndjson'),envs=rows<Environment>('environment.ndjson'),truth=rows<Truth>('truth.ndjson');
  const results=rows<Predictions>('predictions.ndjson');
  if([envs,truth,results].some(a=>a.length!==views.length))throw Error('incomplete study');
  const totals:Record<string,Record<string,Record<string,number>>>={};
  const paired:Record<string,Record<string,{win:number;loss:number;tie:number;utility:number;differentVisits:number}>>={};
  for(const [i,view] of views.entries()){
    const env=envs[i]!,scene=restore(view,env),key=truth[i]!,prediction=results[i]!;
    if(key.id!==scene.id||prediction.id!==scene.id)throw Error('misaligned score');
    const c={scene,truth:key,states:view.states,desk:env.desk};
    const byArm=Object.fromEntries(variants.map(arm=>{
      const result=prediction.byArm[arm];return [arm,scoreWork(c,result.trace,result.receipts)];
    })) as Record<StudyArm,ReturnType<typeof scoreWork>>;
    const regime=key.shifted?'reversed':'ordinary';
    for(const label of [regime,regime+'/'+key.family]){
      const groups=totals[label]??={},pairs=paired[label]??={};
      for(const arm of variants){
        const sum=groups[arm]??={episodes:0};sum.episodes!++;
        for(const [k,v] of Object.entries(byArm[arm]))sum[k]=(sum[k]??0)+v;
        if(arm==='learned')continue;
        const p=pairs[arm]??={win:0,loss:0,tie:0,utility:0,differentVisits:0};
        const delta=byArm.learned.utility-byArm[arm].utility;
        p.utility+=delta;if(delta>0)p.win++;else if(delta<0)p.loss++;else p.tie++;
        p.differentVisits+=prediction.byArm.learned.trace.visits.filter((v,k)=>prediction.byArm[arm].trace.visits[k]!.target!==v.target).length;
      }
    }
  }
  save('scores.json',{seed,totals,paired});console.log(JSON.stringify({ordinary:paired.ordinary,reversed:paired.reversed}));
}else throw Error('unsupported command');
