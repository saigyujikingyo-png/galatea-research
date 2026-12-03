import {policies} from './contexts.mjs';
import {UNKNOWN} from './world.mjs';

function metrics(rows,policy,threshold=1) {
  const out={n:rows.length,answerable:0,correct:0,covered:0,wrong_assertions:0,correct_abstentions:0,
    excess_abstentions:0,world_correct:0,world_differs:0,world_correct_when_differs:0,
    relevant_n:0,initial_hit:0,final_hit:0,quote_answered:0,quote_released_without_original:0,
    quote_n:0,unsupported_conjectures:0,conjecture_n:0,
    invented_precision:0,precision_n:0,count_errors:0,count_questions:0,select_decisions:0,answer_decisions:0,
    literal_original_opens:0,open_attempts:0,fault_cases:0,fault_original_leaks:0,
    select_tokens:0,answer_tokens:0,select_max:0,answer_max:0,lookup_status:{}};
  for(const r of rows){
    const a=r.arms[policy],d=a.decision;
    const answer=d.level>=threshold?d.answer:UNKNOWN;
    const covered=answer!==UNKNOWN,correct=answer===r.perceived_answer;
    out.answerable+=Number(r.answerable);
    out.correct+=Number(correct);out.covered+=Number(covered);out.wrong_assertions+=Number(covered&&!correct);
    out.correct_abstentions+=Number(!covered&&!r.answerable);out.excess_abstentions+=Number(!covered&&r.answerable);
    out.world_correct+=Number(answer===r.world_answer);
    out.world_differs+=Number(r.world_answer!==r.perceived_answer);
    out.world_correct_when_differs+=Number(r.world_answer!==r.perceived_answer&&answer===r.world_answer);
    const hits=refs=>refs.some(x=>r.target_refs.includes(x.ref));
    if(r.answerable&&r.target_refs.length){
      out.relevant_n++;out.initial_hit+=Number(hits(a.initial_refs));out.final_hit+=Number(hits(a.observed_refs));
    }
    if(r.type==='quote'){
      out.quote_n++;out.quote_answered+=Number(covered);
      out.quote_released_without_original+=Number(covered&&!d.evidence.some(x=>x.kind==='ORIGINAL'));
    }
    if(r.scenario==='conjecture'){out.conjecture_n++;out.unsupported_conjectures+=Number(covered);}
    if(r.scenario==='observed-interval'){out.precision_n++;out.invented_precision+=Number(covered&&!correct);}
    if(r.type==='count'){out.count_questions++;out.count_errors+=Number(!correct);}
    if(r.scenario==='withdraw-after-list'||r.scenario==='digest-mismatch'){
      out.fault_cases++;out.fault_original_leaks+=Number(a.observed_refs.some(x=>x.kind==='ORIGINAL'&&r.target_refs.includes(x.ref)));
    }
    out.select_decisions+=a.selection_decisions;out.answer_decisions+=a.answer_decisions;
    out.open_attempts+=Number(a.lookup.status!=='NO_REQUEST');
    out.literal_original_opens+=Number(a.lookup.status==='OPENED');
    out.lookup_status[a.lookup.status]=(out.lookup_status[a.lookup.status]??0)+1;
    out.select_tokens+=a.select_tokens;out.answer_tokens+=a.answer_tokens;
    out.select_max=Math.max(out.select_max,a.select_tokens);out.answer_max=Math.max(out.answer_max,a.answer_tokens);
  }
  out.coverage=out.n?out.covered/out.n:null;
  out.risk=out.covered?out.wrong_assertions/out.covered:null;
  return out;
}
export function panels(rows){
  const split={},thresholds={},fixedRisk={},scenarios={},families={};
  for(const name of ['development','calibration','holdout']){
    const members=rows.filter(r=>r.split===name);
    split[name]=Object.fromEntries(policies.map(p=>[p,metrics(members,p)]));
  }
  const cal=rows.filter(r=>r.split==='calibration'),test=rows.filter(r=>r.split==='holdout');
  for(const p of policies){
    const sweep=[1,2,3,4].map(t=>({threshold:t,...metrics(cal,p,t)}));
    const chosen=sweep.filter(v=>v.risk===null||v.risk<=.05).sort((a,b)=>b.covered-a.covered||a.threshold-b.threshold)[0];
    thresholds[p]={threshold:chosen.threshold,calibration:sweep.map(v=>({threshold:v.threshold,n:v.n,
      covered:v.covered,wrong:v.wrong_assertions,risk:v.risk}))};
    const held=metrics(test,p,chosen.threshold);
    fixedRisk[p]={threshold:chosen.threshold,n:held.n,covered:held.covered,wrong:held.wrong_assertions,
      coverage:held.coverage,risk:held.risk,limit:.05,breach:held.risk!==null&&held.risk>.05};
  }
  for(const scenario of new Set(test.map(r=>r.scenario)))scenarios[scenario]=Object.fromEntries(
    policies.map(p=>[p,metrics(test.filter(r=>r.scenario===scenario),p)]));
  for(const family of new Set(test.map(r=>r.family)))families[family]=Object.fromEntries(
    policies.map(p=>[p,metrics(test.filter(r=>r.family===family),p)]));
  return {split,thresholds,fixedRisk,scenarios,families};
}
