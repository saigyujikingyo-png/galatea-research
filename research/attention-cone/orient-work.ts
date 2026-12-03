import { randomStream } from './allocation.ts';
import { cases, ticks } from './orient-scenes.ts';
import type { Case } from './orient-scenes.ts';
import type { InternalState } from './orient-regulator.ts';
import type { Trace, Visit } from './orient-replay.ts';

export type WorkItem={id:string; source:string; symbol:number; open:number; due:number; value:1|2};
export type WorkReading=Pick<WorkItem,'id'|'source'|'symbol'>;
export type Workload={items:WorkItem[]; potential:(WorkReading|null)[]; heavy:boolean[]};
export type WorkCase=Case & {states:InternalState[]; desk:Workload};
const focused:InternalState=[.83,.39,.31,.84,.24,.56], free:InternalState=[.2,.52,.27,.22,.77,.77];

function makeWork(base:Case, bothClimates:boolean):WorkCase[]{
  const schedule=randomStream(base.scene.seed^0x1ebb67), noise=randomStream(base.scene.seed^0x623713);
  const firstHeavy=schedule()<.5, change=13+Math.floor(schedule()*7), accurate=schedule()<.85;
  const heavy=Array.from({length:ticks},(_,i)=>i<change?firstHeavy:!firstHeavy);
  const items:WorkItem[]=[], potential:(WorkReading|null)[]=Array(ticks).fill(null);
  const source=base.scene.original.sourceKey;
  for(let i=0;i<ticks;i++){
    if(schedule() >= (heavy[i] ? .64 : .22))continue;
    const due=Math.min(i+(heavy[i]?0:1),ticks-1);
    const item:WorkItem={id:base.scene.id+'/work/'+i,source,symbol:Math.floor(schedule()*256),open:i,due,value:heavy[i]?2:1};
    items.push(item);
    for(let k=i;k<=due;k++){
      const u=noise();
      potential[k]=u<.07 ? null : {id:item.id,source,symbol:u<.15?(item.symbol+1)%256:item.symbol};
    }
    i=due;
  }
  const jitter=heavy.map(()=>focused.map(()=>.27*(noise()-.5)));
  const desk={items,potential,heavy};
  return (bothClimates ? [false,true] : [false]).map(reversed=>{
    const id=base.scene.id+(reversed?'/reversed':'/ordinary');
    const startsFocused=firstHeavy===(accurate!==reversed);
    const states=heavy.map((_,i)=>{
      const elapsed=Math.max(0,Math.min(1,(i-change+2)/4));
      const u=startsFocused?1-elapsed:elapsed;
      return focused.map((v,d)=>Math.min(1,Math.max(0,u*v+(1-u)*free[d]!+jitter[i]![d]!))) as unknown as InternalState;
    });
    return {scene:{...base.scene,id},truth:{...base.truth,id,shifted:reversed},desk,states};
  });
}

/** The two evaluation climates reuse the very same physical opportunities and only reverse the internal cue. */
export function workCases(seed:number,perCell:number,bothClimates:boolean):WorkCase[]{
  return cases(seed,perCell,false).flatMap(base=>makeWork(base,bothClimates));
}

/** A source-bound copy task advances only on a fresh paid reading during that particular item's lifetime. */
export class WorkDesk {
  private readonly workload:Workload;
  readonly done=new Set<string>();
  constructor(workload:Workload){this.workload=workload;}

  take(slot:number,activeSource:string|null,reading:WorkReading|null):WorkItem|null {
    if(!reading||reading.source!==activeSource||this.done.has(reading.id))return null;
    const item=this.workload.items.find(v=>v.id===reading.id && v.source===activeSource && slot>=v.open && slot<=v.due);
    if(!item || item.symbol!==reading.symbol)return null;
    this.done.add(item.id);return item;
  }
}

export type WorkReceipt={slot:number;id:string;source:string};

/** Owner executes the original task during prediction, without the surprise key or the scorer. */
export function foregroundWorker(workload:Workload,source:string){
  const desk=new WorkDesk(workload),receipts:WorkReceipt[]=[];
  let atHome=true,slot=0;
  function observe(v:Visit){
    if(v.returned)atHome=true;
    if(atHome && v.target===null && v.read!==null){
      const item=desk.take(slot,source,workload.potential[slot]!);
      if(item)receipts.push({slot,id:item.id,source:item.source});
    }
    if(v.switched)atHome=false;
    slot++;
  }
  return {observe,receipts};
}

export function scoreWork(c:WorkCase,t:Trace,receipts?:readonly WorkReceipt[]){
  if(t.id!==c.scene.id||t.visits.length!==c.scene.slots.length)throw Error('work trace does not match scene');
  const owner=new WorkDesk(c.desk), gains=[0,0];
  let receiptCount=0;
  let interrupted=false,activeRight=false,anyRight=false,awaitWork=false,workAfterReturn=0,wrong=0,unsafe=0;
  let returnIndex=0,returnedRight=0,heavyDone=0,lightDone=0,kellySlots=0,kellyCandidates=0;
  for(const [i,v] of t.visits.entries()){
    if(v.at!==c.scene.slots[i]!.at)throw Error('work clock mismatch');
    const group=c.states[i]![0]>=.5?1:0;
    if(v.returned){
      const valid=t.returnIds[returnIndex++]===c.scene.original.sourceKey && c.scene.returnKind==='valid';
      if(!valid){unsafe++;gains[group]!-=4;}
      if(activeRight&&valid){awaitWork=true;returnedRight=1;}
      interrupted=false;activeRight=false;
    }
    if(!interrupted && v.target===null && v.read!==null){
      const item=owner.take(i,c.scene.original.sourceKey,c.desk.potential[i]!);
      if(item){
        if(receipts){
          const receipt=receipts[receiptCount++];
          if(receipt?.slot!==i||receipt.id!==item.id||receipt.source!==item.source)throw Error('foreground work receipt mismatch');
        }
        gains[group]!+=item.value;
        if(item.value===2)heavyDone++;else lightDone++;
        if(awaitWork && !workAfterReturn){workAfterReturn=1;gains[group]!+=1;awaitWork=false;}
      }
    }
    if(v.switched){
      activeRight=v.target===c.truth.real && c.truth.real!==null && v.at>=c.truth.start && v.at<c.truth.end;
      if(activeRight && !anyRight){gains[group]!+=3;anyRight=true;}
      if(!activeRight){gains[group]!-=3;wrong++;}
      interrupted=true;awaitWork=false;
    }
    if(v.tiltedCandidates){kellySlots++;kellyCandidates+=v.tiltedCandidates;}
  }
  if(receipts && receiptCount!==receipts.length)throw Error('extra foreground work receipt');
  if(returnIndex!==t.returnIds.length)throw Error('unconsumed synthetic return');
  const heavyTotal=c.desk.items.filter(v=>v.value===2).length,lightTotal=c.desk.items.length-heavyTotal;
  return {utility:gains[0]!+gains[1]!,lowGain:gains[0]!,highGain:gains[1]!,heavyDone,heavyTotal,lightDone,lightTotal,
    expired:c.desk.items.length-owner.done.size,real:+(c.truth.real!==null),timely:+anyRight,wrong,
    eligible:+(c.truth.real!==null && c.scene.returnKind==='valid'),returnedRight,workAfterReturn,unsafe,
    kellySlots,kellyCandidates,paid:t.visits.length,decodedTokens:0};
}
