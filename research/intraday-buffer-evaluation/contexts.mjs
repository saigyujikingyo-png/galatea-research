import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {dayOf, digest, grammar, terms, UNKNOWN} from './world.mjs';

export const policies=['recent','lexical','buffer','full'];
export const caps={selection:240,answer:300};
const stop=new Set('the a an on and or of at what which was were from to for did how many do is in it actually original exact distinct reports recorded confirmed current'.split(' '));
function overlap(cue,text) {
  const wanted=new Set(terms(cue).filter(t=>!stop.has(t))), actual=new Set(terms(text));
  return [...wanted].filter(t=>actual.has(t)).length;
}
const pointer = r=>'p'+r.historyIndex;
const key = r=>r.id+'@'+r.revision;
const asMap = list => new Map(list.map(x=>[x.source.ref.id,x]));
function approved(world,q) {
  return world.sources.filter(e=>e.source.publishedAtMs<=q.asOfMs && e.withdrawnAt>q.asOfMs);
}
function inDay(e,day) { return dayOf(Math.min(...e.physical.map(r=>r.receivedAtMs)))===day; }
function original(world, e, locator, q, final) {
  if(final && q.fault==='withdraw' && q.targetRefs.includes(e.source.ref.id)) return {status:'REVOKED'};
  const current=world.records.get(locator.historyIndex);
  if(!current || !e.physical.some(r=>r.historyIndex===locator.historyIndex))return {status:'MISSING'};
  const stored=current.locator;
  for(const field of ['journalId','bodyId','session','sequence','historyIndex','percept','receivedAtMs','observedAtMs','contentUnits','contentSha256'])
    if(stored[field]!==locator[field]) return {status:'MISMATCH'};
  const action=r=>r.action??r.readAction??null;
  if(action(stored)!==action(locator) || (locator.kind==='percept_record_ref' && locator.outcome!==stored.outcome)) return {status:'MISMATCH'};
  const text=q.fault==='digest' && q.targetRefs.includes(e.source.ref.id) ? current.text+'!' : current.text;
  if(digest(text)!==locator.contentSha256 || text.length!==locator.contentUnits) return {status:'DIGEST_MISMATCH'};
  return {status:'OPENED',text};
}
function block(e, origins, kind, text, order, locator) {
  const ids=origins.map(pointer);
  return {ref:e.source.ref.id,revision:e.source.ref.revision,ids,kind,order,locator,
    text:'['+kind+' '+key(e.source.ref)+' reports '+ids.join(',')+'] '+text};
}
function rawRows(world,q,events) {
  const rows=[], physicalSeen=new Set();
  for(const e of events.filter(e=>inDay(e,q.day)))for(const r of e.physical) {
    if(physicalSeen.has(r.historyIndex))continue;
    const checked=original(world,e,r,q,false);
    if(checked.status!=='OPENED')continue;
    physicalSeen.add(r.historyIndex);
    rows.push(block(e,[r],'ORIGINAL',checked.text,r.receivedAtMs,r));
  }
  return rows;
}
export function bufferRows(core,world,q,events,options={}) {
  const projected=core.projectIntradayEvents(events.map(e=>e.source),{asOfMs:q.asOfMs,day:q.day,...options});
  const sorted=core.rankIntradayEvents(projected,q.cue,projected.length);
  const byId=asMap(events);
  return sorted.map(ev=>block(byId.get(ev.ref.id),ev.origins,'NOTE',
    core.renderIntradayEvent(ev),ev.knownAtMs,ev.origins.at(-1)));
}
export function firstMessage(q,context) {
  return 'Select one listed source for optional original lookup.\nQuestion: '+q.query+'\nSources:\n'+context+'\nSource:';
}
export function finalMessage(q,context) {
  return 'Use only the evidence. Choose A, B, C or D.\nQuestion: '+q.query+'\n'+
    q.options.map((t,i)=>'ABCD'[i]+'. '+t).join('\n')+'\nEvidence:\n'+context+'\nAnswer:';
}
const display = rows=>rows.map(r=>r.text).join('\n');
function publicLocations(rows){return rows.map(r=>({ref:r.ref,revision:r.revision,origins:r.ids,kind:r.kind}));}

/** Count complete plain messages with the pinned offline tokenizer in one hidden child. */
export function tokenCounter(python, tokenizer, pythonPath) {
  const worker=spawn(python,['-B',fileURLToPath(new URL('./tokens.py',import.meta.url)),tokenizer,...(pythonPath?[pythonPath]:[])],
    {stdio:['pipe','pipe','inherit'],windowsHide:true,env:{...process.env,TOKENIZERS_PARALLELISM:'false',RAYON_NUM_THREADS:'1'}});
  const replies=[], cache=new Map();
  let failed=null;
  function rejectAll(error) { failed=error; for(const {reject} of replies.splice(0))reject(error); }
  const done=new Promise((resolve,reject)=>{
    worker.on('error',err=>{rejectAll(err);reject(err);});
    worker.on('exit',code=>{ if(code===0)resolve(); else {const e=Error('tokenizer exit '+code);rejectAll(e);reject(e);} });
  });
  done.catch(()=>{});
  createInterface({input:worker.stdout}).on('line',line=>{
    const req=replies.shift();if(!req)return;
    try {req.resolve(JSON.parse(line));}catch(e){req.reject(e);}
  });
  return {async count(messages) {
    if(failed)throw failed;
    const missing=[...new Set(messages.filter(s=>!cache.has(s)))];
    if(missing.length){
      const reply=new Promise((resolve,reject)=>replies.push({resolve,reject}));
      worker.stdin.write(JSON.stringify(missing)+'\n');
      const counts=await reply;
      if(counts.length!==missing.length)throw Error('tokenizer incomplete');
      missing.forEach((s,i)=>cache.set(s,counts[i]));
    }
    return messages.map(s=>cache.get(s));
  },reset(){cache.clear();},async close(){worker.stdin.end();await done;}};
}
async function pack(counter, ordered, q, render, cap) {
  if(!Number.isFinite(cap)){
    const context=display(ordered),msg=render(q,context);
    return {rows:ordered,context,msg,tokens:(await counter.count([msg]))[0]};
  }
  const choices=Array.from({length:ordered.length+1},(_,i)=>render(q,display(ordered.slice(0,i))));
  const counts=await counter.count(choices);
  let end=-1;
  counts.forEach((n,i)=>{if(n<=cap)end=i;});
  if(end<0)throw Error('question exceeds fixed budget');
  const rows=ordered.slice(0,end);
  return {rows,context:display(rows),msg:choices[end],tokens:counts[end]};
}

/** The readout inspects the final displayed blocks only. No source map, bit of the answer key, or unsurfaced values. */
export function readVisible(query,context) {
  const {subject,relation,type,options}=query;
  const evidence=[];
  for(const line of context.split('\n')) {
    const m=line.match(/^\[(ORIGINAL|NOTE) (\S+) reports ([\w,]+)\] (.+)$/u);if(!m)continue;
    const [,kind,ref,ids,text]=m;
    if(text.includes('Unverified conjecture.')) continue;
    const start='The '+relation+' for '+subject+' was ';
    let value=null;
    if(text.startsWith('{')){
      const d=JSON.parse(text);
      if(d.topic!==subject+' · '+relation || d.kind==='inference' || d.modality!=='asserted') continue;
      value=d.detail==null?null:String(d.detail)+(d.unit?' '+d.unit:'');
    }else{
      const pos=text.indexOf(start); if(pos<0)continue;
      const right=text.slice(pos+start.length);
      const end=right.indexOf('.');if(end<0)continue;
      value=right.slice(0,end);
    }
    if(type==='quote') {
      if(kind!=='ORIGINAL')continue;
      value=text.match(/Exact words: "([^"]+)"\./u)?.[1]??null;
    }
    if(value===null)continue;
    evidence.push({kind,ref,ids:ids.split(','),value});
  }
  let answer=UNKNOWN,level=0;
  if(type==='count') {
    const count=new Set(evidence.flatMap(e=>e.ids)).size;
    const counted=['zero','one','two','three'][count];
    if(count>0 && options.includes(counted)){answer=counted;level=count>=2?3:1;}
  }else{
    const matches=[...new Set(evidence.map(e=>e.value))];
    if(matches.length===1 && options.includes(matches[0])) {
      answer=matches[0];
      level=evidence.some(e=>e.kind==='ORIGINAL')?3:2;
    }
  }
  return {answer,level,evidence};
}

export async function evaluateCase(core,counter,world,q) {
  const active=approved(world,q), byId=asMap(active), raw=rawRows(world,q,active);
  const ranked=bufferRows(core,world,q,active);
  const recent=[...raw].sort((a,b)=>b.order-a.order || a.ref.localeCompare(b.ref));
  const lexical=[...raw].sort((a,b)=>overlap(q.cue,b.text)-overlap(q.cue,a.text) || b.order-a.order || a.ref.localeCompare(b.ref));
  const result={};
  for(const policy of policies) {
    const ordered=policy==='recent'?recent:policy==='lexical'?lexical:policy==='buffer'?ranked:raw;
    const initial=await pack(counter,ordered,q,firstMessage,policy==='full'?Infinity:caps.selection);
    const best=[...initial.rows].sort((a,b)=>overlap(q.cue,b.text)-overlap(q.cue,a.text))[0];
    const requested=best && overlap(q.cue,best.text)>0 ? best : null;
    let opened=null,lookup={status:'NO_REQUEST'};
    if(requested){
      const e=byId.get(requested.ref);
      const r=requested.locator, receipt=original(world,e,r,q,true);
      lookup={status:receipt.status,ref:requested.ref,revision:requested.revision,origin:pointer(r),sha256:r.contentSha256};
      if(receipt.status==='OPENED')opened=block(e,[r],'ORIGINAL',receipt.text,r.receivedAtMs,r);
    }
    // Recheck every source still visible in the answer after an intervening withdrawal.
    const authorized=initial.rows.filter(row=>!(q.fault==='withdraw' && q.targetRefs.includes(row.ref)));
    const rows=opened?[opened,...authorized.filter(row=>row.text!==opened.text)]:authorized;
    const final=await pack(counter,rows,q,finalMessage,policy==='full'?Infinity:caps.answer);
    const decision=readVisible({subject:q.subject,relation:q.relation,type:q.type,options:q.options},final.context);
    result[policy]={context:final.context,open_context:opened&&final.rows.includes(opened)?opened.text:'',
      initial_context:initial.context, first_prompt:initial.msg,prompt:final.msg,select_tokens:initial.tokens,answer_tokens:final.tokens,
      lookup,selection_decisions:1,answer_decisions:1,initial_refs:publicLocations(initial.rows),observed_refs:publicLocations(final.rows),
      selected_candidates:ordered.length,opened_ref:opened?.ref??null,decision};
  }
  return {case_id:q.id,split:q.split,family:q.family,day_id:q.dayId,scenario:q.scenario,query:q.query,options:q.options,
    gold_index:q.options.indexOf(q.gold),answerable:q.gold!==UNKNOWN,world_answer:q.world,perceived_answer:q.gold,
    target_refs:q.targetRefs,type:q.type,subject:q.subject,relation:q.relation,as_of_ms:q.asOfMs,scoped_day:q.day,
    arms:result};
}
