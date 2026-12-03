import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { decodeAffectFeatures } from '../../src/affect-feature-input.ts';
import { AFFECT_RECOVERY_TIMING as T, advanceStimulusRecovery, createStimulusRecovery } from '../../src/affect-stimulus-recovery.ts';

const arms = ['fixed', 'recovery', 'zero', 'shifted'] as const;
type Arm = typeof arms[number];
type Observation = { atMs:number; record:unknown };
type Scene = { id:string; baseline:number; observations:Observation[] };
type Name = 'rise'|'fall'|'original';
type Truth = { id:string; references:{name:Name;usual:Name;phase:number;atMs:number}[] };
type Acoustic = {seq:number; contour:number; drive:number};
type Output = {atMs:number; seq:number; donor:number; available:boolean; gain:number; usualGain:number|null;
  before:number; after:number; response:number; drive:number|null; contour:number|null};
type Prediction = {id:string; baseline:number; byArm:Record<Arm,Output[]>};
const block = 14, hold = 700;
const clip = (x:number, lo:number, hi:number)=>Math.min(hi,Math.max(lo,x));
const [cmd,folder,seed]=process.argv.slice(2);
if(!folder || !seed || !/^\d+$/.test(seed))throw Error('study.ts predict|score RESULT_DIRECTORY SEED');
const path=(kind:string)=>join(folder,'prosody-'+seed+'-'+kind);
const rows=<V>(kind:string):V[]=>readFileSync(path(kind),'utf8').trimEnd().split('\n').map(s=>JSON.parse(s) as V);

function readScene(c:Scene):(Acoustic|null)[] {
  return c.observations.map((item,i)=>{
    const record=decodeAffectFeatures(item.record), g=record.groups.B12, m=g?.measurement;
    if(!g || !m || m.sampleSeq!==i+1 || m.sourceEpoch!==c.id || record.session!==c.id
      || Math.abs(record.t_end*1000-item.atMs)>1e-6)throw Error('B12 binding differs from the acquired observation');
    if(!g.mask[2] || !g.mask[4])return null;
    const contour=clip(g.values[2]!/6,-1,1);
    return {seq:m.sampleSeq,contour,drive:contour*clip((g.values[4]!+50)/25,0,1)};
  });
}

function run(c:Scene,acoustic:readonly (Acoustic|null)[],arm:Arm):Output[] {
  let state=createStimulusRecovery(c.baseline,0,c.id), previous:Acoustic|null=null;
  let fixedExcess=0, fixedAt=0;
  return c.observations.map(({atMs},i)=>{
    const index=arm==='shifted'?(i+acoustic.length-block)%acoustic.length:i;
    const data=acoustic[index]!;
    const support=data && {sourceEpoch:c.id,sampleSeq:i+1,contour:data.contour,drive:arm==='zero'?0:data.drive,
      validUntilMs:atMs+hold,reflex:false};
    const prior=advanceStimulusRecovery(state,atMs);
    const originalGain=previous && advanceStimulusRecovery(prior.state,atMs,{
      sourceEpoch:c.id,sampleSeq:i+1,contour:previous.contour,drive:arm==='zero'?0:previous.drive,
      validUntilMs:atMs+hold,reflex:false}).gain;
    const current=advanceStimulusRecovery(prior.state,atMs,support);
    const end=advanceStimulusRecovery(current.state,atMs+hold);
    const quiet=advanceStimulusRecovery(prior.state,atMs+hold).level;
    state=end.state;previous=data;
    let gain=current.gain, usualGain=originalGain, before=prior.level, after=end.level, response=end.level-quiet;
    if(arm==='fixed'){
      fixedExcess*=Math.exp(-(atMs-fixedAt)/T.levelMs);
      before=c.baseline+fixedExcess;
      const drive=support?.drive??0;
      const target=drive*(1-Math.sign(drive)*c.baseline)/(1+T.moodDepth);
      response=target*-Math.expm1(-hold/T.levelMs);
      fixedExcess=fixedExcess*Math.exp(-hold/T.levelMs)+response;fixedAt=atMs+hold;
      after=c.baseline+fixedExcess;gain=1;usualGain=originalGain===null?null:1;
    }
    return {atMs,seq:i+1,donor:index+1,available:data!==null,gain,usualGain,before,after,response,
      drive:support?.drive??null,contour:support?.contour??null};
  });
}

const median=(a:number[]):number|null=>{
  if(!a.length)return null;
  const ordered=[...a].sort((u,v)=>u-v),i=Math.floor(a.length/2);
  return ordered.length%2?ordered[i]!:(ordered[i-1]!+ordered[i]!)/2;
};

function score(answers:readonly Truth[],predictions:readonly Prediction[],arm:Arm){
  const ratios:number[]=[], recovery:number[]=[], specificity:number[]=[], returnError:number[]=[], contrasts:number[]=[];
  let paid=0,available=0,eligibleDirection=0,directionCorrect=0,repeatLower=0,novelMore=0,novelEligible=0;
  for (const [idx,t] of answers.entries()){
    const p=predictions[idx]!;
    if(t.id!==p.id)throw Error('answer key does not match prediction');
    const out=p.byArm[arm];
    if(out.length!==3*block||out.length!==t.references.length)throw Error('observation count changed');
    paid+=out.length;available+=out.filter(v=>v.available).length;
    const first:Partial<Record<Name,Output>>={};
    for(let start=0;start<out.length;start+=block){
      const usual=t.references[start]!.usual;
      const on=out[start]!,repeat=out[start+11]!,novel=out[start+12]!,recovered=out[start+13]!;
      first[usual]=on;
      for(let j=0;j<block;j++){
        const ref=t.references[start+j]!;
        if(ref.phase!==j || ref.usual!==usual || ref.atMs!==out[start+j]!.atMs)throw Error('trial/phase mismatch');
      }
      if(on.available && repeat.available && Math.abs(on.response)>1e-14){
        const ratio=Math.abs(repeat.response/on.response);ratios.push(ratio);
        if(ratio<1-1e-8)repeatLower++;
      }
      if(on.available && recovered.available){
        recovery.push(Math.abs(recovered.gain-on.gain));
        returnError.push(Math.abs(recovered.before-p.baseline));
      }
      if(usual!=='original' && novel.available && novel.usualGain!==null){
        const difference=novel.gain-novel.usualGain;
        specificity.push(difference);novelEligible++;
        if(difference>1e-8)novelMore++;
      }
    }
    if(first.rise?.available && first.fall?.available){
      eligibleDirection++;const difference=first.rise.response-first.fall.response;
      contrasts.push(difference);if(difference>1e-8)directionCorrect++;
    }
  }
  return {scenes:answers.length,paid,available,unavailable:paid-available,eligibleDirection,directionCorrect,
    medianSignedContrast:median(contrasts),repeatEligible:ratios.length,repeatLower,medianRepeatRatio:median(ratios),
    novelEligible,novelMore,medianNovelGainDifference:median(specificity),recoveryEligible:recovery.length,
    maxRecoveredGainError:recovery.length?Math.max(...recovery):null,maxRestLevelError:returnError.length?Math.max(...returnError):null};
}

if(cmd==='predict'){
  const predictions=rows<Scene>('inputs.ndjson').map(c=>{
    const a=readScene(c);
    return {id:c.id,baseline:c.baseline,byArm:Object.fromEntries(arms.map(arm=>[arm,run(c,a,arm)]))};
  });
  writeFileSync(path('predictions.ndjson'),predictions.map(p=>JSON.stringify(p)).join('\n')+'\n',{flag:'wx'});
  console.log(predictions.length+' scenes x '+arms.length+' arms');
}else if(cmd==='score'){
  const truth=rows<Truth>('truth.ndjson'),predictions=rows<Prediction>('predictions.ndjson');
  if(truth.length!==predictions.length)throw Error('incomplete bank');
  const result=Object.fromEntries(arms.map(arm=>[arm,score(truth,predictions,arm)]));
  writeFileSync(path('scores.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});console.log(JSON.stringify(result));
}else throw Error('unknown mode');
