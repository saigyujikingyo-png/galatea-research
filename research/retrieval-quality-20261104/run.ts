import { createHash } from 'node:crypto';
import { readFileSync,mkdirSync,writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { executionRoot } from './execution.ts';
import { performance } from 'node:perf_hooks';
import { DatabaseSync } from 'node:sqlite';
import { readJson } from './data.ts';
import { createFixture,createEngines,compareArm } from './fixture.ts';
import { evaluate,summarize } from './evaluate.ts';
import { check,METHODS } from './types.ts';
import type { ArmResult,Cohort,Config,GoldFile,Method } from './types.ts';

const root=fileURLToPath(new URL('../../',import.meta.url)),directory=fileURLToPath(new URL('./',import.meta.url));
const args=process.argv.slice(2),sha=(bytes:Buffer|string)=>createHash('sha256').update(bytes).digest('hex');
check(args.length===2&&args[0]==='--run'&&/^--freeze=[a-f0-9]{64}$/.test(args[1]??''),'EXPLICIT_FROZEN_RUN_REQUIRED');
const freezeBytes=readFileSync(join(directory,'freeze.json')),freeze=JSON.parse(freezeBytes.toString()) as {
  base:string;sourceDigest:string;records:{path:string;sha256:string}[]};
check(sha(freezeBytes)===args[1]!.slice(9),'FREEZE_MISMATCH');
for(const file of freeze.records)check(sha(readFileSync(join(root,file.path)))===file.sha256,'SOURCE_MISMATCH:'+file.path);
const config=readJson<Config>(join(directory,'config.json'));
check(process.execArgv.includes('--max-old-space-size='+config.oldSpaceMiB),'HEAP_FLAG_REQUIRED');
const [major,minor]=process.versions.node.split('.').map(Number);
check(major===24&&minor!>=16,'NODE_VERSION');
const output=executionRoot(config);
check(readJson<{status:string}>(join(directory,'byte-audit.json')).status==='PASS','BYTE_AUDIT_REQUIRED');
mkdirSync(output,{recursive:true});
writeFileSync(join(output,'started.json'),JSON.stringify({freezeSha256:sha(freezeBytes),start:new Date().toISOString()}),{flag:'wx'});
const started=performance.now(),cohort=readJson<Cohort>(join(directory,'cohort.json'));
const blank=(method:Method):ArmResult=>({method,state:'NOT_RUN',ranked:[],delivered:[],visible:[],visibleBytes:2,candidateBytes:2,budgetStopped:false,
  milliseconds:{preGate:0,rankingApi:0,nativeResolve:0,postGate:0,pack:0,total:0}});
const rows=cohort.panels.flatMap(panel=>panel.queries.map(query=>({id:query.id,panel:panel.id,query:query.text,roots:[] as string[],
  arms:{fts:blank('fts'),ar0:blank('ar0'),tfidf:blank('tfidf')}})));
const costs:unknown[]=[],failures:string[]=[];
function resourceGate(){
  check(performance.now()-started<=config.deadlineMs,'ELAPSED_LIMIT');
  check(process.resourceUsage().maxRSS*1024<=config.maxRssBytes,'RSS_LIMIT');
}
let globalOrdinal=0,stopped=false;
try{
  for(const panel of cohort.panels){
    if(stopped)break;
    const construction=performance.now(),f=createFixture(panel);
    try{
      const fixtureMs=performance.now()-construction,engines=createEngines(f,config);
      const image=f.store.snapshot(),copy=new DatabaseSync(':memory:');
      let ftsPages:unknown;
      try{
        copy.deserialize(image);
        const timestamps=copy.prepare("SELECT created_at FROM nodes WHERE scope_id=? AND type='memory' AND status='active' ORDER BY created_at,id").all(f.scope.id);
        check(timestamps.length===f.refs.length&&timestamps.every((row,i)=>i===0||Number(row.created_at)>Number(timestamps[i-1]!.created_at)),'FTS_POOL_TIME');
        try{ftsPages=copy.prepare("SELECT name,sum(pgsize) AS bytes FROM dbstat WHERE name LIKE 'memory_fts%' GROUP BY name").all();}
        catch{ftsPages={status:'UNAVAILABLE',reason:'dbstat not available in this build'};}
      }finally{copy.close();}
      costs.push({panel:panel.id,fixtureMs,sqliteBytes:image.byteLength,ftsPages,clock:f.wall(),...engines.cost});
      resourceGate();
      for(const query of panel.queries){
        const row=rows.find(row=>row.id===query.id)!;
        row.roots=f.expected.map(item=>item.rootEventRefs.map(ref=>ref.id+':'+ref.revision).join('|'));
        const rotation=globalOrdinal++%3,order=[...METHODS.slice(rotation),...METHODS.slice(0,rotation)];
        for(const method of order){
          row.arms[method]=compareArm(f,engines,method,query.text,config);
          const state=row.arms[method].state;
          if(state!=='RETURNED_EMPTY'&&state!=='RETURNED_NONEMPTY'){
            failures.push(query.id+':'+method+':'+state+':'+(row.arms[method].error??''));stopped=true;break;
          }
          resourceGate();
        }
        if(stopped)break;
      }
    }finally{f.close();}
  }
}catch(error){failures.push(error instanceof Error?error.message:'UNKNOWN_THROW');}
const rankingCompletedAt=new Date().toISOString();
// Gold is first parsed here, after all ranking has finished/stopped. Hash verification above only read opaque bytes.
const gold=readJson<GoldFile>(join(directory,'gold.json'));
const evaluated=rows.map(row=>{
  const g=gold.queries.find(g=>g.id===row.id);check(g,'GOLD_ID');
  return {id:row.id,panel:row.panel,category:g.category,arms:{
    fts:evaluate(row.arms.fts,g,row.roots),ar0:evaluate(row.arms.ar0,g,row.roots),tfidf:evaluate(row.arms.tfidf,g,row.roots)}};
});
let summary=summarize(evaluated,config);const peakRssBytes=process.resourceUsage().maxRSS*1024;
if(peakRssBytes>config.maxRssBytes)failures.push('RSS_LIMIT');
const elapsedMs=performance.now()-started;if(elapsedMs>config.deadlineMs)failures.push('ELAPSED_LIMIT');
if(failures.length)summary={...summary,complete:false,decision:'INCOMPLETE',fullSupportGain:null,noExtraUnknown:null};
const percentile=(values:number[],fraction:number)=>{const sorted=[...values].sort((a,b)=>a-b);return sorted[Math.max(0,Math.ceil(sorted.length*fraction)-1)]??null;};
const timing=Object.fromEntries(METHODS.map(method=>{
  const valid=rows.filter(row=>['RETURNED_EMPTY','RETURNED_NONEMPTY'].includes(row.arms[method].state));
  return [method,{observations:valid.length,...Object.fromEntries(['rankingApi','preGate','postGate','nativeResolve','pack','total'].map(key=>{
    const values=valid.map(row=>row.arms[method].milliseconds[key as keyof ArmResult['milliseconds']]);
    return [key,{p50:percentile(values,.5),p95:percentile(values,.95)}];
  }))}];
}));
const result={version:1,study:'retrieval-quality-20261104',freezeSha256:sha(freezeBytes),sourceDigest:freeze.sourceDigest,
  status:failures.length||!summary.complete?'INCOMPLETE':'COMPLETED',failures,
  environment:{node:process.version,platform:process.platform,arch:process.arch,peakRssBytes,elapsedMs},
  rankingCompletedAt,goldParsedAfterRanking:true,costs,timing,rows,evaluated,summary};
writeFileSync(join(output,'result.json'),JSON.stringify(result,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify({status:result.status,result:join(output,'result.json'),summary,peakRssBytes,elapsedMs}));
if(result.status!=='COMPLETED')process.exitCode=1;