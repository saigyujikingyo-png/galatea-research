/** Inputs and retrospective expectations are exported separately. Generated activity labels never enter the predictor. */
import { randomStream } from '../attention-cone/allocation.ts';
import type { Rng } from '../attention-cone/allocation.ts';
import type { Exposure } from './flow.ts';
import type { ClaimPointer } from './resume.ts';
import type { Expectation, FlowExpectation, FlowInput, MemoryEvent, MemoryExpectation, MemoryInput, Probe, ResponseWindow, StudyInput } from './types.ts';

const flows=['steady','gradual','interruption','switch','return','flash','silence'] as const;
const memories=['distinct','similar','ambiguous','missing','misleading','correction','completed','notOffered'] as const;
type FlowKind = typeof flows[number];
type MemoryKind = typeof memories[number];
const length=14_000;
const one=(index:number)=>Array.from({length:4},(_,i)=>Number(i===index));
function smooth(x:number) {const u=Math.max(0,Math.min(1,x)); return u*u*(3-2*u);}
function blend(a:number[],b:number[],mix:number) {return a.map((x,i)=>x*(1-mix)+b[i]!*mix);}
function feature(ids:number[],weights:number[]=[]) {
  const v=Array<number>(12).fill(0);
  ids.forEach((id,i)=>{v[id]=weights[i]??1;});
  return v;
}
function sensor(rng:Rng, ideal:number[], rival:number):number[] {
  const noise=.06+.20*rng();
  const v=ideal.map(x=>(1-noise)*x+noise*rng());
  if (rng()<.075) {
    const mix=.52+.36*rng();
    return blend(v,one(rival),mix);
  }
  return v;
}

function flowCase(id:string,kind:FlowKind,rng:Rng):[FlowInput,FlowExpectation] {
  const a=Math.floor(rng()*3), b=(a+1+Math.floor(rng()*2))%3, c=3-a-b;
  const start=4300+Math.floor(rng()*1100);
  const finish=start+(kind==='gradual'?3000:kind==='return'?3600:kind==='flash'?220+Math.floor(rng()*400):520+Math.floor(rng()*300));
  function target(t:number) {
    let orient=one(a),situation=one(a);
    if (kind==='gradual') orient=situation=blend(one(a),one(b),smooth((t-start)/(finish-start)));
    if (kind==='switch' && t>=start) orient=situation=one(b);
    if (kind==='return' && t>=start && t<finish) orient=situation=one(b);
    if (kind==='interruption' && t>=start && t<finish) orient=one(b);
    if (kind==='silence' && t>=start) orient=situation=one(3);
    return {orient,situation};
  }
  const exposures:Exposure[]=[];
  let sequence=0;
  for (let t=0;t<=length;t+=95+Math.floor(155*rng())) {
    if (kind==='silence' && t>=start || rng()<.05) continue;
    let drive=target(t).orient;
    if(kind==='flash' && t>=start && t<finish) drive=one(b);
    const lag=Math.floor(rng()*85+(rng()<.065?500+1100*rng():0));
    const sample={sequence:++sequence,measuredAt:t,receivedAt:t+lag,support:sensor(rng,drive,rng()<.5?b:c)};
    exposures.push(sample);
    if (rng()<.09) exposures.push({...sample,receivedAt:sample.receivedAt+40+Math.floor(rng()*220)});
  }
  exposures.sort((x,y)=>x.receivedAt-y.receivedAt || x.sequence-y.sequence);
  const probes:Probe[]=[];
  for(let t=0;t<=length;t+=100) {
    const awayFromEdges=t>2500 && Math.abs(t-start)>1700 && Math.abs(t-finish)>1700;
    const changing=kind==='gradual' && t>=start && t<=finish;
    probes.push({t,...target(t),quiet:awayFromEdges&&!changing,interrupt:kind==='interruption' && t>=start && t<finish});
  }
  const windows:ResponseWindow[]=[];
  if(kind==='interruption') windows.push({layer:'orient',target:b,start,end:finish});
  if(kind==='switch' || kind==='return') {
    for(const layer of ['orient','situation'] as const) windows.push({layer,target:b,start,end:start+3000});
  }
  if(kind==='return') for(const layer of ['orient','situation'] as const) windows.push({layer,target:a,start:finish,end:finish+3000});
  return [{id,type:'focus',topics:3,exposures,times:probes.map(p=>p.t)}, {id,type:'focus',family:kind,probes,windows}];
}

function memoryCase(id:string,kind:MemoryKind,index:number,rng:Rng):[MemoryInput,MemoryExpectation]{
  const dir=Math.floor(rng()*3),other=(dir+1+Math.floor(rng()*2))%3;
  const topics=[dir,other], winner=rng()<.5?0:1;
  const similar=['similar','ambiguous','misleading'].includes(kind);
  const features=similar?[feature([0,1,2]),feature([0,1,5])]:[feature([0,1,2]),feature([4,5,6])];
  // Randomly permute appearance features so decimal coordinate indices do not identify an event.
  const offset=Math.floor(rng()*12);
  const permute=(v:number[])=>v.slice(offset).concat(v.slice(0,offset));
  const a=permute(features[0]!), b=permute(features[1]!);
  const gap=[60_000,1_800_000,14_400_000][index%3]!, at=14_000+gap;
  const events:MemoryEvent[]=[], offered:ClaimPointer[]=[];
  let seq=0;
  function impressions(start:number,end:number,topic:number) {
    for(let t=start;t<end;t+=140+Math.floor(110*rng())) {
      const otherDirection=(topic+1+Math.floor(2*rng()))%3;
      events.push({type:'sense',input:{sequence:++seq,measuredAt:t,receivedAt:t+Math.floor(45*rng()),
        support:sensor(rng,one(topic),otherDirection)}});
    }
  }
  const pointer=(n:number,v:number):ClaimPointer=>({ref:{id:id+'-claim-'+n+'-'+v,revision:1},
    itemId:n,sourceKey:id+'-record-'+n+'-'+v});
  const keys=['slot-first','slot-second'];
  for (const n of [0,1]) {
    const start=n*6000, t=start+3900, cues=n===0?a:b;
    impressions(start,t,topics[n]!);
    const first=pointer(n,1); offered.push(first);
    events.push({type:'mark',input:{key:keys[n]!,order:1,at:t,cues,pointer:first}});
    if (kind==='correction' && n===winner) {
      const replacement=pointer(n,2); offered.push(replacement);
      events.push({type:'mark',input:{key:keys[n]!,order:2,at:t+100,cues,pointer:replacement,replaces:first}});
    }
  }
  if (kind==='completed') events.push({type:'close',key:keys[winner]!,order:3,at:13_000,expected:pointer(winner,1)});
  let query=winner===0?a.slice():b.slice();
  if (similar) {
    const detail=winner===0?2:5;
    query=permute(kind==='ambiguous'?feature([0,1]):feature([0,1,detail],[1,1,.10+.22*rng()]));
  }
  if (kind==='missing') query=permute(feature([8,9]));
  // No cue distinguishing the two situations is exposed on deliberately ambiguous returns.
  if (kind!=='ambiguous') impressions(at-2900,at-50,topics[kind==='misleading'?1-winner:winner]!);
  const time=(e:MemoryEvent)=>e.type==='sense'?e.input.receivedAt:e.type==='mark'?e.input.at:e.at;
  events.sort((x,y)=>time(x)-time(y));
  const target=pointer(winner,kind==='correction'?2:1);
  const pool=kind==='notOffered'?offered.filter(x=>x.ref.id!==target.ref.id):offered;
  if(rng()<.5) pool.reverse();
  const answer=['ambiguous','missing','completed','notOffered'].includes(kind)?null:target;
  return [{id,type:'recall',topics:3,events,at,query,offered:pool},{id,type:'recall',family:kind,gapMs:gap,target:answer}];
}

export function* generate(seed:number):Generator<[StudyInput,Expectation]> {
  const n=96;
  for(let i=0;i<n;i++){
    for(const [k,kind] of flows.entries()) {
      const id='f'+(i*flows.length+k).toString(36);
      yield flowCase(id,kind,randomStream(seed+104729*i+7027*k));
    }
    for(const [k,kind] of memories.entries()) {
      const id='m'+(i*memories.length+k).toString(36);
      yield memoryCase(id,kind,i,randomStream(seed+31013+7919*k+81839*i));
    }
  }
}
