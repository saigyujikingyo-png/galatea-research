import {dayOf, grammar, makeWorld, families, UNKNOWN} from './world.mjs';
import {readVisible} from './contexts.mjs';

const conditions=['none','browse','failed','successful'];
function trial(core,family,age,similar,fragments,action) {
  const world=makeWorld(family,0,{age,similar,fragments});
  const target=world.target.source;
  const {subject,relation}=target.trace.semantics;
  const cue='What dose was recorded for '+subject.text+'?';
  const truth=world.value+' mL';
  const practiceAt=world.targetTime+10_000;
  const opts={asOfMs:practiceAt,day:dayOf(world.base)};
  const sources=world.sources.map(e=>e.source);
  const candidates=core.projectIntradayEvents(sources,opts);
  let practice=null;
  const rehearsals=[];
  if(action!=='none') {
    const lookup=action==='failed'?'unrepresentedword':cue;
    const hit=core.rankIntradayEvents(candidates,lookup,1)[0];
    const read=hit?core.renderIntradayEvent(hit):null;
    const answer=action==='browse'?null:readVisible({subject:subject.text,relation,type:'fact',
      options:[truth,world.value+' L',(world.value+1)+' mL',UNKNOWN]},
      read?'[NOTE '+hit.ref.id+'@'+hit.ref.revision+' reports p0] '+read:'').answer;
    const succeeded=action==='successful' && hit?.ref.id===target.ref.id && answer===truth;
    practice={lookup,found_ref:hit?.ref??null,rendered:read,answer,succeeded};
    if(succeeded)rehearsals.push({ref:hit.ref,atMs:practiceAt,precision:hit.precision});
  }
  const events=core.projectIntradayEvents(sources,{asOfMs:world.time,day:dayOf(world.base),rehearsals});
  const ranked=core.rankIntradayEvents(events,cue,events.length);
  const targetEvent=events.find(e=>e.ref.id===target.ref.id);
  if(!targetEvent)throw Error('registered target missing');
  const shown=core.renderIntradayEvent(targetEvent);
  const value=targetEvent.details.value;
  const contains=value?.precision==='interval'?value.interval[0]<=world.value&&world.value<value.interval[1]:null;
  const publicReading='[NOTE '+targetEvent.ref.id+'@'+targetEvent.ref.revision+' reports p0] '+shown;
  const closed=readVisible({subject:subject.text,relation,type:'fact',
    options:[truth,world.value+' L',(world.value+1)+' mL',UNKNOWN]},publicReading);
  return {family,age,similar,fragments,action,
    observed_pieces:world.records.size,source_wrappers:sources.length,practice,
    submitted_successes:rehearsals.length,pressure:targetEvent.interference,precision:targetEvent.precision,
    visible_value:value,bin_contains_original:contains,unit_preserved:value?.unit==='mL',shown,
    rank:ranked.findIndex(e=>e.ref.id===target.ref.id)+1,ground_truth_numeric:world.value,
    reader_exact_without_original:closed.answer===truth};
}
const sig=row=>JSON.stringify([row.precision,row.pressure,row.visible_value,row.rank]);
export function runControls(core) {
  const rows=[];
  for(const {family} of families.filter(f=>f.split==='holdout'))for(const age of [5,100,600])
    for(const n of [0,2,6])for(const f of [1,4])for(const action of conditions)
      rows.push(trial(core,family,age,n,f,action));
  function compareColumns(columns){
    const groups=new Map();
    for(const row of rows) {
      const key=['family','age','similar','fragments','action'].filter(k=>!columns.includes(k)).map(k=>row[k]).join('/');
      const signatures=groups.get(key)??new Set();signatures.add(sig(row));groups.set(key,signatures);
    }
    return {groups:groups.size,same:[...groups.values()].filter(v=>v.size===1).length};
  }
  // Named boundary counterexamples supplement the preregistered 0/2/6 sweep. They are scored separately.
  const boundaries=[];
  for(const {family} of families.filter(f=>f.split==='holdout'))for(const n of [1,3])
    for(const action of conditions)boundaries.push(trial(core,family,100,n,1,action));
  const byCell=[];
  for(const n of [0,2,6])for(const action of conditions){
    const group=rows.filter(r=>r.similar===n&&r.action===action);
    byCell.push({similar:n,action,total:group.length,exact:group.filter(r=>r.precision==='exact').length,
      coarse:group.filter(r=>r.precision==='coarse').length,gist:group.filter(r=>r.precision==='gist').length,
      reader_exact_without_original:group.filter(r=>r.reader_exact_without_original).length});
  }
  return {rows,boundaries,summary:{n:rows.length,boundary_n:boundaries.length,age:compareColumns(['age']),
    fragmentation:compareColumns(['fragments']),practice_successes:rows.filter(r=>r.practice?.succeeded).length,
    successful_scheduled:rows.filter(r=>r.action==='successful').length,
    unit_preserved:rows.filter(r=>r.unit_preserved).length,
    intervals:rows.filter(r=>r.bin_contains_original!==null).length,
    intervals_cover:rows.filter(r=>r.bin_contains_original===true).length,byCell}};
}
