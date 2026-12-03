/** Synthetic mechanism comparison. Never a GPU benchmark or learned-quality result. */
import { pathToFileURL } from 'node:url';
import { allocateBranchTree } from './state-conditioned-allocation.ts';
import type { BranchTreeCandidate, BranchTreeMode, BranchTreeState } from './state-conditioned-allocation.ts';

function random(seed:number){let x=seed>>>0;return ()=>{x=(Math.imul(1664525,x)+1013904223)>>>0;return x/4294967296;};}
export function runBranchTreeStudy(episodes=48,seed=73191){
  if(!Number.isInteger(episodes)||episodes<4||episodes>4096)throw new Error('STUDY_SIZE');
  const stateRng=random(seed),outcomeRng=random(seed^0x51a3),donorRng=random(seed^0x9ab1);
  // Donors are a separate pre-existing synthetic pool. Neither labels nor final inputs select them.
  const donors=Array.from({length:32},()=>({sleepPressure:donorRng(),activityFatigue:donorRng()}));
  const rows:Array<{episode:number;arm:string;branches:number;draftTokens:number;estimatedPreparationMs:number;
    reusedSyntheticTokens:number;chargedSyntheticWork:number;predictionDepth:number;donor:number|null}>=[];
  for(let episode=0;episode<episodes;episode++){
    const fatigue=stateRng(),pressure=stateRng(),sharp=episode%3===0;
    const probabilities=sharp?[.85,.05,.05,.05]:[.25,.25,.25,.25];
    const candidates:BranchTreeCandidate[]=probabilities.map((probability,i)=>({
      intent:'i'+i,segments:[i<2?'explain ':'share ',i%2?'sound ':'object ','detail'],
      probability,estimatedPreparationMs:1,estimatedSavedMs:100}));
    const observed:BranchTreeState={sleepPressure:pressure,activityFatigue:fatigue,sleeping:false,asOfMs:episode*1000};
    const donor=Math.floor(donorRng()*donors.length),shuffled={...observed,...donors[donor]!};
    let draw=outcomeRng(),truth=probabilities.length-1;
    for(let i=0;i<probabilities.length;i++){draw-=probabilities[i]!;if(draw<=0){truth=i;break;}}
    for(const arm of ['fixed','uncertainty','state','shuffled-state'] as const){
      const mode:BranchTreeMode=arm==='shuffled-state'?'state':arm;
      const p=allocateBranchTree({candidates,mode,
        ...(mode==='state'?{state:arm==='state'?observed:shuffled}:{}),
        budget:{maxBranches:2,maxDraftTokens:64,totalDraftTokens:64,preparationMs:2,computePrice:0}});
      const reusable=p.allocations.find(a=>a.intent==='i'+truth)?.maxDraftTokens??0;
      rows.push({episode,arm,branches:p.allocations.length,draftTokens:p.draftTokens,
        estimatedPreparationMs:p.estimatedPreparationMs,reusedSyntheticTokens:reusable,
        // Explicit toy work: one prepared token = 1, one request setup = 16, ordinary target = 64.
        chargedSyntheticWork:p.draftTokens+16*p.allocations.length+64-reusable,
        predictionDepth:p.allocations.reduce((sum,a)=>sum+a.hypothesisDepth,0),
        donor:arm==='shuffled-state'?donor:null});
    }
  }
  const summary=['fixed','uncertainty','state','shuffled-state'].map(arm=>{
    const selected=rows.filter(r=>r.arm===arm);
    return {arm,episodes:selected.length,requests:selected.reduce((s,r)=>s+r.branches,0),
      allocatedDraftTokens:selected.reduce((s,r)=>s+r.draftTokens,0),
      reusedSyntheticTokens:selected.reduce((s,r)=>s+r.reusedSyntheticTokens,0),
      chargedSyntheticWork:selected.reduce((s,r)=>s+r.chargedSyntheticWork,0)};
  });
  return {version:1,kind:'SYNTHETIC_MECHANISM_ONLY',seed,episodes,
    equalAllocatedDraftTokens:rows.every(r=>r.draftTokens===64),
    equalActualGpuCompute:'NOT_MEASURED',realQuality:'NOT_MEASURED',
    costModel:'declared toy units; setup 16/request, draft 1/token, target 64 minus matching synthetic prefix',
    shuffle:'whole modulation vector from prior independent pool; no final label or future input used',
    summary,rows};
}
if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url){
  process.stdout.write(JSON.stringify(runBranchTreeStudy(),null,2)+'\n');
}
