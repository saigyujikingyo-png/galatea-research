import assert from 'node:assert/strict';
import {readFileSync, writeFileSync, mkdirSync, existsSync, openSync, closeSync, writeSync} from 'node:fs';
import {resolve,join,dirname} from 'node:path';
import {pathToFileURL,fileURLToPath} from 'node:url';
import {performance} from 'node:perf_hooks';
import {parseArgs} from 'node:util';
import {digest,makeWorld,families,SEED,UNKNOWN} from './world.mjs';
import {evaluateCase,tokenCounter,policies,caps,firstMessage,finalMessage,readVisible} from './contexts.mjs';
import {runControls} from './controls.mjs';
import {panels} from './score.mjs';

const here=dirname(fileURLToPath(import.meta.url));
const checkedTokenizer='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4';
const protocolSha='32fa3ba7542a247e638e5fbaf03e47240d7cff58c549114890a2280becce4b26';
const sources=['world.mjs','contexts.mjs','score.mjs','controls.mjs','tokens.py','run.mjs','PROTOCOL.md'];
const digestFile=p=>digest(readFileSync(p));
const encode=x=>JSON.stringify(x)+'\n';
function readJson(p){return JSON.parse(readFileSync(p,'utf8'));}
function save(dir,name,data){writeFileSync(join(dir,name),JSON.stringify(data,null,2)+'\n',{flag:'wx'});}
function jsonl(dir,name,rows){writeFileSync(join(dir,name),rows.map(encode).join(''),{flag:'wx'});}
function inputs() {
  const data=[],questions=[];
  for(const {family} of families)for(const r of [0,1]){
    const w=makeWorld(family,r);
    data.push({family,split:w.split,day_id:w.dayId,sources:w.sources.map(e=>({...e,
      withdrawnAt:Number.isFinite(e.withdrawnAt)?e.withdrawnAt:null})),records:[...w.records]});
    questions.push(...w.cases);
  }
  return {data,questions};
}
function shaEntries(dir,files){return Object.fromEntries(files.map(name=>[name,digestFile(join(dir,name))]));}
function freeze(dir) {
  mkdirSync(dir);
  assert.equal(digestFile(join(here,'PROTOCOL.md')),protocolSha,'frozen protocol bytes');
  const {data,questions}=inputs();
  assert.equal(new Set(questions.map(q=>q.id)).size,questions.length);
  assert.equal(new Set(data.map(d=>d.day_id)).size,24);
  assert.ok(questions.every(q=>q.options.length===4&&q.options.includes(UNKNOWN)&&q.options.includes(q.gold)));
  jsonl(dir,'worlds.jsonl',data);jsonl(dir,'questions.jsonl',questions);
  const files=shaEntries(dir,['worlds.jsonl','questions.jsonl']);
  save(dir,'freeze.json',{protocol_sha256:protocolSha,tokenizer_sha256:checkedTokenizer,seed:SEED,
    sources:shaEntries(here,sources),files,n:questions.length,families,
    baseline:'0bddd2fccc93f84202f73b36272aaf0cbb1bed47',created_utc:new Date().toISOString()});
  return {freeze_sha256:digestFile(join(dir,'freeze.json')),files,n:questions.length};
}
function loadFrozen(dir) {
  const fr=readJson(join(dir,'freeze.json'));
  for(const [p,sha] of Object.entries(fr.files))assert.equal(digestFile(join(dir,p)),sha,p);
  assert.equal(fr.protocol_sha256,protocolSha);assert.equal(fr.tokenizer_sha256,checkedTokenizer);
  const load=name=>readFileSync(join(dir,name),'utf8').trimEnd().split('\n').map(line=>JSON.parse(line));
  const worlds=load('worlds.jsonl').map(d=>({family:d.family,split:d.split,dayId:d.day_id,
    sources:d.sources.map(e=>({...e,withdrawnAt:e.withdrawnAt??Infinity})),records:new Map(d.records)}));
  return {fr,worlds:new Map(worlds.map(w=>[w.dayId,w])),qs:load('questions.jsonl')};
}
async function evaluate(options) {
  const out=resolve(options.out), seal=resolve(options.freeze),module=resolve(options.module);
  if(existsSync(out))throw Error('output already exists');
  mkdirSync(out);const tmp=join(out,'tmp');mkdirSync(tmp);
  for(const k of ['TMP','TMPDIR','TEMP'])process.env[k]=tmp;
  process.env.PYTHONUTF8='1';process.env.PYTHONIOENCODING='utf-8';
  const started=performance.now(),rows=[];
  let counter=null,fd=null;
  try{
    const {fr,worlds,qs}=loadFrozen(seal);
    assert.equal(digestFile(module),options['module-sha'],'actual module SHA');
    assert.equal(digestFile(options.tokenizer),checkedTokenizer,'actual tokenizer bytes');
    const implementation=shaEntries(here,sources);
    if(!options['schema-only'])for(const p of sources)assert.equal(fr.sources[p],implementation[p],'frozen evaluator '+p);
    const core=await import(pathToFileURL(module));
    const tracing=await import(pathToFileURL(join(dirname(module),'memory-trace.ts')));
    for(const world of worlds.values())for(const wrapper of world.sources)tracing.captureMemoryTrace(wrapper.source.trace);
    save(out,'start.json',{utc:new Date().toISOString(),node:process.version,
      core_file_sha256:digestFile(module),core_commit:options['core-commit']??null,protocol_sha256:protocolSha,
      freeze_sha256:digestFile(join(seal,'freeze.json')),tokenizer_sha256:checkedTokenizer,
      implementation,split:options.split??'all',synthetic:true,model_calls:0,caps});
    if(options['schema-only']) return {status:'SCHEMA_CHECKED',n:qs.length};
    counter=tokenCounter(options.python,options.tokenizer,options['python-path']);
    fd=openSync(join(out,'model-inputs.jsonl'),'wx');
    for(const q of qs.filter(q=>!options.split||q.split===options.split)){
      counter.reset(); const r=await evaluateCase(core,counter,worlds.get(q.dayId),q);rows.push(r);writeSync(fd,encode(r));
      for(const p of policies) {
        const a=r.arms[p];
        assert.equal(finalMessage(q,a.context),a.prompt);
        assert.equal(firstMessage(q,a.initial_context),a.first_prompt);
        assert.deepEqual(readVisible(r,a.context),a.decision);
        if(p!=='full')assert.ok(a.select_tokens<=caps.selection&&a.answer_tokens<=caps.answer,'token ceiling');
      }
    }
    closeSync(fd);fd=null;
    const controls=runControls(core);jsonl(out,'factorial.jsonl',controls.rows);
    jsonl(out,'protection-boundaries.jsonl',controls.boundaries);
    save(out,'control-summary.json',controls.summary);
    const scoring=panels(rows);save(out,'scores.json',scoring);
    assert.equal(digestFile(module),options['module-sha'],'same source at end');
    await counter.close();counter=null;
    const files=shaEntries(out,['start.json','model-inputs.jsonl','factorial.jsonl','protection-boundaries.jsonl','control-summary.json','scores.json']);
    save(out,'complete.json',{status:'COMPLETE',n:rows.length,arms:policies.length,elapsed_ms:performance.now()-started,
      output_tokens_per_answer_max:1,choice_units:'one index for the extractive reader',
      conditional_original_lookup:true,model_calls:0,core_file_sha256:digestFile(module),
      core_commit:options['core-commit']??null,protocol_sha256:protocolSha,freeze_sha256:digestFile(join(seal,'freeze.json')),files});
    return {n:rows.length,complete_sha256:digestFile(join(out,'complete.json')),files};
  }catch(e){save(out,'failure.json',{error:String(e),stack:e.stack,completed_rows:rows.length});throw e;}
  finally{if(fd!==null)closeSync(fd);if(counter)await counter.close();}
}
function verify(dir) {
  const manifest=readJson(join(dir,'complete.json'));
  for(const [p,sha] of Object.entries(manifest.files))assert.equal(digestFile(join(dir,p)),sha,p);
  const rows=readFileSync(join(dir,'model-inputs.jsonl'),'utf8').trimEnd().split('\n').map(l=>JSON.parse(l));
  assert.equal(rows.length,manifest.n);assert.equal(new Set(rows.map(r=>r.case_id)).size,rows.length);
  for(const r of rows) for(const p of policies) assert.deepEqual(readVisible(r,r.arms[p].context),r.arms[p].decision);
  assert.deepEqual(panels(rows),readJson(join(dir,'scores.json')));
  return {verified_rows:rows.length,verified_arm_reads:rows.length*policies.length,files:Object.keys(manifest.files).length};
}
const {values:o,positionals}=parseArgs({allowPositionals:true,options:Object.fromEntries(
  ['out','freeze','module','module-sha','core-commit','python','tokenizer','python-path','split','schema-only'].map(
    k=>[k,k==='schema-only'?{type:'boolean',default:false}:{type:'string'}]))});
const action=positionals[0];
if(action==='freeze')console.log(JSON.stringify(freeze(resolve(o.out))));
else if(action==='run')console.log(JSON.stringify(await evaluate(o)));
else if(action==='verify')console.log(JSON.stringify(verify(resolve(o.out))));
else throw Error('use freeze, run or verify');
