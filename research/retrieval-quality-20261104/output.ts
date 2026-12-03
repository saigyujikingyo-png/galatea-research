import { byteSize, check } from './types.ts';
import type { Config, Ranked, State, Visible } from './types.ts';

export function pack(selected:readonly Visible[],ranked:readonly Ranked[],config:Config) {
  check(config.visibleBytes>=2&&config.visibleItems>=1,'PACK_CONFIG');
  const seen=new Set<number>();
  for(const hit of ranked){
    check(Number.isInteger(hit.ordinal)&&hit.ordinal>=0&&hit.ordinal<selected.length&&!seen.has(hit.ordinal),'RANK_INVALID');
    if(hit.score!==undefined)check(Number.isFinite(hit.score)&&hit.score>0,'RANK_SCORE');
    seen.add(hit.ordinal);
  }
  const delivered:number[]=[],visible:Visible[]=[];let budgetStopped=false;
  for(const {ordinal} of ranked){
    const item=selected[ordinal]!;
    if(visible.length===config.visibleItems||byteSize([...visible,item])>config.visibleBytes){budgetStopped=true;break;}
    delivered.push(ordinal);visible.push(item);
  }
  const state:State=ranked.length===0?'RETURNED_EMPTY':visible.length===0?'BUDGET_BLOCKED':'RETURNED_NONEMPTY';
  return {state,delivered,visible,visibleBytes:byteSize(visible),candidateBytes:byteSize(ranked.map(hit=>selected[hit.ordinal])),budgetStopped};
}