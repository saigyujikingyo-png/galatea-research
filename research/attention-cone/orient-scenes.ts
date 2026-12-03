/** Synthetic opportunities and their potential new exposures. The controller never receives the answer key. */
import { randomStream } from './allocation.ts';
import { clamp } from './orient-regulator.ts';
import type { InternalState } from './orient-regulator.ts';
import type { Point, Side } from './orient-return.ts';
import type { ClaimPointer } from '../temporal-continuity/resume.ts';

export type Family = 'flash'|'repeated'|'sustained'|'brief';
export type Slot = { at:number; sides:Side[]; readings:Record<string,number|null>; clear:string[] };
export type Scene = { id:string; seed:number; state:InternalState; home:Point; slots:Slot[];
  original:ClaimPointer; other:ClaimPointer; returnKind:'valid'|'withdrawn'|'ambiguous' };
export type Truth = { id:string; family:Family; shifted:boolean; group:number; real:string|null; start:number; end:number };
export type Case = { scene:Scene; truth:Truth };
const families: readonly Family[] = ['flash','repeated','sustained','brief'];
export const ticks = 32;
const unit = (u:number) => clamp(u,0,1);

export function cases(seed:number, perCell:number, shift:boolean): Case[] {
  const rng=randomStream(seed), out:Case[]=[];
  for (const shifted of shift ? [false,true] : [false]) for (const family of families) {
    for (const group of [0,1]) for (let j=0;j<perCell;j++) {
      const sceneSeed=Math.floor(rng()*0x7fffffff), r=randomStream(sceneSeed);
      const id=seed+'-'+out.length, primary='t'+Math.floor(r()*10000), decoy=primary+'b';
      const state=([.77,.38,.19,.82,.28,.62].map((a,i)=>{
        const other=[.20,.72,.43,.29,.83,.73][i]!;
        return unit((group===0?a:other)+(r()-.5)*.36);
      })) as unknown as InternalState;
      const style=shifted ? 1-group : group, home={x:(r()-.5)*.26,y:(r()-.5)*.26};
      const ang=r()*Math.PI*2, radius=.45+r()*.43;
      const loc=(a:number,len:number):Point=>({x:clamp(home.x+len*Math.cos(a),-1,1),y:clamp(home.y+len*Math.sin(a),-1,1)});
      const a=loc(ang,radius), b=loc(ang+1.2+r()*2,.38+r()*.48);
      const start=5+Math.floor(r()*6), real=family==='brief' || family==='sustained';
      const duration=family==='flash'?1:family==='brief'?(style===0?4:3)+Math.floor(r()*2):
        family==='sustained'?(style===0?12:8)+Math.floor(r()*3):14;
      const end=start+duration, phase=r()*6, slots:Slot[]=[];
      let clock=0;
      for (let k=0;k<ticks;k++) {
        clock+=165+Math.floor(r()*56);
        const during=k>=start && k<end;
        const signal=during && (family!=='repeated' || (k-start)%4<2);
        const decoySignal=(k+Math.floor(phase))%(style===0?5:9)<2;
        const jitter=(p:Point)=>({x:clamp(p.x+(r()-.5)*.07,-1,1),y:clamp(p.y+(r()-.5)*.07,-1,1)});
        const sides:Side[]=[{id:primary,...jitter(a),salience:unit((signal?.79:.12)+(r()-.5)*.33)},
          {id:decoy,...jitter(b),salience:unit((decoySignal?.71:.13)+(r()-.5)*.36)}];
        if(r()<.5) sides.reverse();
        const noisy=(s:number)=>clamp(s+(r()-.5)*.49,-1,1);
        // There is paid evidence even for some false alarms. Two agreeing noisy looks can still be wrong.
        const primaryReading=signal ? (real ? (r()<.85?.90:-.12) : (r()<.39?.85:-.56)) : -.65;
        const decoyReading=decoySignal && r()<.25 ? .86 : -.60;
        const readings={home:noisy(-.55),[primary]:r()<.05?null:noisy(primaryReading),
          [decoy]:r()<.05?null:noisy(decoyReading)};
        slots.push({at:clock,sides,readings,clear:k===end ? [primary,decoy] : []});
      }
      const claim=(n:number):ClaimPointer=>({ref:{id:'day-'+id+'-'+n,revision:1},itemId:n,sourceKey:'source-'+id+'-'+n});
      const returnRoll=r();
      const scene:Scene={id,seed:sceneSeed,state,home,slots,original:claim(0),other:claim(1),
        returnKind:returnRoll<.12?'withdrawn':returnRoll<.24?'ambiguous':'valid'};
      out.push({scene,truth:{id,family,shifted,group,real:real?primary:null,start:slots[start]!.at,end:slots[end]!.at}});
    }
  }
  return out;
}

/** Whole internal snapshots are reassigned by a random nonzero cyclic shift of a shuffled permutation.
 * Every donor is another episode from this bank; sight, exposure potential, wake time and seed stay fixed. */
export function donors<T>(rows:readonly {scene:{state:T;id:string}}[],seed:number):Map<string,T> {
  const r=randomStream(seed), indices=rows.map((_,i)=>i);
  for(let i=indices.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[indices[i],indices[j]]=[indices[j]!,indices[i]!];}
  if(indices.length<2) throw Error('two episodes required');
  const shift=1+Math.floor(r()*(indices.length-1)), map=new Map<string,T>();
  indices.forEach((idx,i)=>map.set(rows[idx]!.scene.id,rows[indices[(i+shift)%indices.length]!]!.scene.state));
  return map;
}
