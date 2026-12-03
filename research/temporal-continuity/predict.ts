import { AttentionFlow } from './flow.ts';
import { PendingEpisodes, samePointer } from './resume.ts';
import { attentionArms, recallArms, SCALE } from './types.ts';
import type { Prediction, StudyInput } from './types.ts';

/** The predictor consumes neither scenario family nor expected labels. Absolute times come from each offered stream. */
export function predict(input:StudyInput):Prediction {
  if (input.type==='focus') {
    const arms:Record<string,number[][][]>={};
    const encode=(shares:readonly number[])=>shares.map(s=>Math.round(s*SCALE));
    for (const policy of attentionArms) {
      const flow=new AttentionFlow(input.topics,policy), rows:number[][][]=[];
      let next=0;
      for (const t of input.times) {
        while (next<input.exposures.length && input.exposures[next]!.receivedAt<=t) flow.observe(input.exposures[next++]!);
        const state=flow.at(t);
        rows.push([encode(state.orient),encode(state.situation)]);
      }
      arms[policy]=rows;
    }
    return {id:input.id,type:'focus',arms};
  }
  const flow=new AttentionFlow(input.topics), pending=new PendingEpisodes();
  for (const e of input.events) {
    const arrival = e.type === 'sense' ? e.input.receivedAt : e.type === 'mark' ? e.input.at : e.at;
    if (arrival > input.at) continue;
    if(e.type==='sense') flow.observe(e.input);
    else if(e.type==='mark') pending.mark(e.input,flow.at(e.input.at).situation);
    else pending.close(e.key,e.order,e.expected);
  }
  const current=flow.at(input.at);
  const arms=Object.fromEntries(recallArms.map(arm=>{
    const selected=pending.select(input.query,current.situation,input.at,arm);
    return [arm,selected && input.offered.some(other=>samePointer(other,selected))?selected:null];
  }));
  return {id:input.id,type:'recall',arms};
}
