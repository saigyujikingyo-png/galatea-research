/** Explicit formal run only. Import and --describe perform ZERO optimizer updates. */
import { appendFileSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { CP, PlasticityBudget, cutEvidence, evaluate, requireCP } from '../src/continual-plasticity-kernel.ts';
import type { Arm } from '../src/continual-plasticity-kernel.ts';
import { createPlasticityExperiment, freshPlasticityDirectory } from '../src/continual-plasticity-trainer.ts';
import type { CycleResult } from '../src/continual-plasticity-trainer.ts';

export type ArmScores = Readonly<{ arm:Arm; accuracy:readonly (readonly number[])[]; outcomes:readonly string[] }>;
export function decidePlasticitySeed(control:ArmScores,ewc:ArmScores) {
  requireCP(control.arm===0 && ewc.arm===10,'DECISION_ARMS');
  for(const a of [control,ewc]) for(const stage of a.accuracy) requireCP(stage.length===3 && stage.every(x=>Number.isFinite(x)&&x>=0&&x<=1),'SCORES');
  if([control,ewc].some(a=>a.accuracy.length>=2 && a.accuracy[1]![0]!<.85))
    return {status:'OLD_TASK_NOT_ESTABLISHED',quality:'FAILED',controlForgetting:null,ewcForgetting:null};
  if([control,ewc].some(a=>a.accuracy.length!==4 || a.outcomes.length!==3 || a.outcomes.some(x=>x!=='COMPLETED')))
    return {status:'INCOMPLETE',quality:'NOT_RUN',controlForgetting:null,ewcForgetting:null};
  const forgetting=(a:ArmScores)=>(a.accuracy[1]![0]!-a.accuracy[3]![0]!+a.accuracy[2]![1]!-a.accuracy[3]![1]!)/2;
  const controlForgetting=forgetting(control),ewcForgetting=forgetting(ewc);
  const acquired=(a:ArmScores)=>[1,2].every(c=>a.accuracy[c+1]![c]!>=.80 && a.accuracy[c+1]![c]!-a.accuracy[c]![c]!>=.20);
  const acquisition=acquired(control)&&acquired(ewc), retainedAcquisition=[1,2].every(c=>ewc.accuracy[c+1]![c]!>=control.accuracy[c+1]![c]!-.05);
  const status=!acquisition?'NO_BENEFIT':controlForgetting<.05?'NO_FORGETTING_OPPORTUNITY':
    controlForgetting-ewcForgetting>=.05 && retainedAcquisition?'LOCAL_BENEFIT':'NO_BENEFIT';
  return {status,quality:acquisition?'ACQUIRED':'ACQUISITION_FAILED',controlForgetting,ewcForgetting,retainedAcquisition};
}
const writeNew=(path:string,value:unknown)=>writeFileSync(path,JSON.stringify(value,null,2)+'\n',{flag:'wx',encoding:'utf8'});
function sourceHashes() {
  const paths=['../src/continual-plasticity-kernel.ts','../src/continual-plasticity-trainer.ts','./continual-plasticity-check.ts',
    '../test/continual-plasticity.test.ts','../research/core-sleep/CONTINUAL-PLASTICITY-PROTOCOL.md'];
  return paths.map(path=>({path,sha256:createHash('sha256').update(readFileSync(new URL(path,import.meta.url))).digest('hex')}));
}
export const plasticityRegistration=Object.freeze({scope:'SYNTHETIC_147_PARAMETER_CPU',config:CP,maximumOriginalJobs:18,maximumUpdates:4800,
  formalWallLimitMs:300000,authorValidation:{cumulativeUpdates:64,cumulativeWallMs:120000,finiteDifferenceObjectives:1200,maxExamplesPerObjective:4},
  formalExecution:'ROOT_AFTER_NON_AUTHOR_REVIEW',activation:'NOT_PERFORMED',originalRealTrainingPerformed:false});

/** Root's explicitly invoked, once-only finite experiment. Never called by the author tests. */
export async function runFormalPlasticity(path:string) {
  let directory:string|null=null;
  const budget=new PlasticityBudget('FORMAL',event=>{ requireCP(directory,'OUTPUT'); appendFileSync(join(directory,'work.jsonl'),JSON.stringify(event)+'\n'); });
  directory=freshPlasticityDirectory(path); writeNew(join(directory,'registration.json'),{...plasticityRegistration,sources:sourceHashes(),node:process.version});
  writeFileSync(join(directory,'work.jsonl'),'',{flag:'wx'});
  const seeds:Array<{seed:number;status:string;arms:Array<{arm:Arm;accuracy:number[][];outcomes:string[];cycles:CycleResult[]}>;decision:ReturnType<typeof decidePlasticitySeed>|null}>=
    CP.seeds.map(seed=>({seed,status:'NOT_RUN',arms:[],decision:null}));
  let error:string|null=null;
  try {
    for(const result of seeds) {
      budget.check(); const f=createPlasticityExperiment(join(directory,'seed-'+result.seed),result.seed,budget); result.status='RUNNING';
      try {
        writeNew(join(f.directory,'frozen-input.json'),f.frozenFixture());
        for(const arm of CP.arms) result.arms.push({arm,accuracy:[evaluate(f.readCut(arm).theta,budget)],outcomes:[],cycles:[]});
        for(let cycle=0;cycle<3;cycle++) {
          if(cycle>0 && result.arms.some(a=>a.accuracy[1]?.[0]!==undefined && a.accuracy[1]![0]!<.85)) {
            result.status='OLD_TASK_NOT_ESTABLISHED'; break;
          }
          for(const a of result.arms) {
            const outcome=await f.runCycle(a.arm,cycle); a.cycles.push(outcome); a.outcomes.push(outcome.outcome);
            writeNew(join(f.directory,`arm-${a.arm}-cycle-${cycle}.json`),outcome);
            requireCP(outcome.outcome==='COMPLETED','FORMAL_ATTEMPT_'+outcome.outcome);
            a.accuracy.push(evaluate(f.readCut(a.arm).theta,budget));
            writeNew(join(f.directory,`arm-${a.arm}-cycle-${cycle}-evaluation.json`),{accuracy:a.accuracy.at(-1),cut:cutEvidence(f.readCut(a.arm)).fullCutDigest});
          }
        }
        for(const a of result.arms) while(a.outcomes.length<3) a.outcomes.push('NOT_RUN');
        result.decision=decidePlasticitySeed(result.arms[0]!,result.arms[1]!); result.status=result.decision.status;
        writeNew(join(f.directory,'result.json'),{...result,stats:f.stats()});
      } finally { f.close(); }
    }
    budget.check();
  } catch(e) {
    error=e instanceof Error?e.message:'UNKNOWN_ERROR';
    for(const result of seeds) {
      if(result.status==='RUNNING') result.status='INCOMPLETE';
      for(const a of result.arms) while(a.outcomes.length<3) a.outcomes.push('NOT_RUN');
    }
  }
  const status=error?'INCOMPLETE':seeds.every(s=>s.status==='LOCAL_BENEFIT')?'LOCAL_BENEFIT':
    seeds.some(s=>s.status==='OLD_TASK_NOT_ESTABLISHED')?'OLD_TASK_NOT_ESTABLISHED':'NO_BENEFIT';
  const report={...plasticityRegistration,status,error,seeds,actualNumericalWork:budget.report(),
    resultMeaning:'FINITE_DEVELOPMENT_ONLY_NOT_INDEPENDENT_ACCEPTANCE',realModel:'NOT_RUN'};
  writeNew(join(directory,'summary.json'),report);
  // Output is included in the wall boundary; a late failure is retained separately, never overwrites summary.
  try { budget.check(); } catch(e) { writeNew(join(directory,'wall-limit-after-output.json'),{status:'INCOMPLETE',error:String(e),work:budget.report()}); throw e; }
  return report;
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url) && !['--projection-describe','--projection-formal'].includes(process.argv[2]??'') && !['--routed-describe','--routed-formal','--routed-cold-check'].includes(process.argv[2]??'')) {
  const args=process.argv.slice(2);
  if(args.length===1 && args[0]==='--describe') process.stdout.write(JSON.stringify(plasticityRegistration)+'\n');
  else if(args.length===2 && args[0]==='--formal') {
    runFormalPlasticity(args[1]!).then(report=>{process.stdout.write(JSON.stringify({status:report.status,work:report.actualNumericalWork})+'\n');
      if(report.status==='INCOMPLETE') process.exitCode=1;},error=>{process.stderr.write(String(error)+'\n');process.exitCode=1;});
  } else { process.stderr.write('Usage: --describe | --formal <new absolute external directory>\n'); process.exitCode=2; }
}
// CP_PROJECTION_V2
import { isAbsolute } from 'node:path';
import { CP_CONFIG_DIGEST, ProjectionBudget, cpHash, createCut, packet } from '../src/continual-plasticity-kernel.ts';
import { createProjectionExperiment } from '../src/continual-plasticity-trainer.ts';
import type { ProjectionSeedInput } from '../src/continual-plasticity-trainer.ts';

const historyFiles=Object.freeze([
  ['run/summary.json','372f51ad3a0befffd6113de16c8b0e86f099c3121c3d87266849d596a5a44605'],
  ['run/registration.json','0d335759faf2d59bd525861573f3d7e4dfd8459e5b584263e42600ca3b504f40'],
  ['run/seed-17/frozen-input.json','6cd1f6447096892acd751cbdcc00850909b3629037d794045970b7cec3ece67c'],
  ['run/seed-29/frozen-input.json','4a15b9d46c2f4b4ffd1452096ce66094a034de236012cfc28def90690e545de8'],
  ['run/seed-43/frozen-input.json','6ec43d5c2c88d29cbaaa39981dcd72d2d2fa75b84fe747d7f04b4079023ff7dc'],
] as const);
const sha=(bytes:Uint8Array)=>createHash('sha256').update(bytes).digest('hex');
/** Check the bytes actually used, never claim unchanged hashes for the expanded files. */
export function verifyProjectionLegacyRegions() {
  const regions=[
    ['../src/continual-plasticity-kernel.ts','// CP_PROJECTION_V2','181aff659c2ca2e7a9ed53c538e275aec8140fbe4bc305ae23896dc8f3f956b8'],
    ['../src/continual-plasticity-trainer.ts','// CP_PROJECTION_V2','3e58d7c143fcd8741a78750dc3ef371d0775f596e5338920d8732597017ace58'],
    ['./continual-plasticity-check.ts','if(process.argv[1]','de1c6b1733613ec25f33fd4f3e91755003020c33477eb2c157568de3ea527274'],
  ];
  return regions.map(([path,marker,expected])=>{
    const bytes=readFileSync(new URL(path!,import.meta.url)),end=bytes.indexOf(marker!);
    requireCP(end>0&&sha(bytes.subarray(0,end))===expected,'NOT_COMPARABLE_LEGACY_REGION');
    return {path,legacyBytes:end,legacySha256:expected,currentWholeFileSha256:sha(bytes)};
  });
}
export const projectionRegistration=Object.freeze({schema:'continual-projection/v2',method:'ACTUAL_ADAM_STEP_PROJECTION',
  config:CP,legacyConfigDigest:CP_CONFIG_DIGEST,ewcCoefficient:0,maximumOriginalJobs:9,maximumUpdates:2400,formalWallLimitMs:300000,
  authorValidation:{cumulativeUpdates:16,cumulativeWallMs:120000,finiteDifferenceObjectives:64},
  referenceForwardPolicy:'SEPARATE_PRE_STEP_FORWARD_CHARGED',momentPolicy:'UNCHANGED_UNPROJECTED_CE_KL_ADAM',
  formalExecution:'ROOT_AFTER_NON_AUTHOR_REVIEW',activation:'NOT_PERFORMED',originalRealTrainingPerformed:false,
  development:'ALREADY_SEEN_DEVELOPMENT',historicalControls:'READ_ONLY_NUMERICAL_REFERENCE_NOT_OWNER_AUTHORITY',
  maximumWork:{studentForwards:163200,studentBackwards:163200,referenceForwards:9600,referenceBackwards:9600,auditForwards:9600,
    teacherForwards:48,fisherForwards:576,fisherClassGradients:1728,evaluationForwards:2304},
  tolerance:'512*Number.EPSILON*max(1,sum_i abs(n_i)*(abs(theta_i)+abs(thetaNext_i)+abs(d0_i)))'});
type HistoricalBlock={context:number;a:number;b:number;bytes:string;ref:{id:string;revision:number};digest:string};
type HistoricalArm=ArmScores&{cycles:CycleResult[]};
type HistoricalSummary={config:typeof CP;error:string|null;seeds:Array<{seed:number;arms:HistoricalArm[]}>};
type HistoricalFixture={seed:number;blocks:HistoricalBlock[];cycles:Array<{cycle:number;fresh:HistoricalBlock[];replay:HistoricalBlock[];blocks:HistoricalBlock[];digest:string}>};

/** Exact approved bytes first. No source/path entry inside these records is followed. No forward or optimizer here. */
export function loadProjectionHistory(root:string) {
  requireCP(isAbsolute(root),'NOT_COMPARABLE_ABSOLUTE_HISTORY');
  const records=historyFiles.map(([path,expected])=>{
    const bytes=readFileSync(join(root,path));requireCP(bytes.length<=32*1024*1024&&sha(bytes)===expected,'NOT_COMPARABLE_HISTORY_SHA');
    return {path,sha256:expected,value:JSON.parse(bytes.toString('utf8')) as unknown};
  });
  const legacyRegions=verifyProjectionLegacyRegions(),summary=records[0]!.value as HistoricalSummary,
    registration=records[1]!.value as {config:typeof CP;node:string};
  requireCP(process.version===registration.node&&process.version==='v24.16.0'&&process.platform==='win32'&&process.arch==='x64'&&
    Float64Array.BYTES_PER_ELEMENT===8,'NOT_COMPARABLE_ENVIRONMENT');
  requireCP(cpHash(registration.config)===CP_CONFIG_DIGEST&&cpHash(summary.config)===CP_CONFIG_DIGEST&&summary.error===null,'NOT_COMPARABLE_CONFIG');
  const seeds=CP.seeds.map((seed,index)=>{
    const saved=summary.seeds.find(s=>s.seed===seed),input=records[index+2]!.value as HistoricalFixture;
    requireCP(saved&&input.seed===seed&&input.blocks.length===48&&input.cycles.length===3,'NOT_COMPARABLE_SEED');
    const control=saved.arms.find(a=>a.arm===0),ewc=saved.arms.find(a=>a.arm===10);
    requireCP(control&&ewc&&[control,ewc].every(a=>a.accuracy.length===4&&a.cycles.length===3&&
      a.outcomes.length===3&&a.outcomes.every(x=>x==='COMPLETED')),'NOT_COMPARABLE_COMPLETION');
    const key=(b:HistoricalBlock)=>`${b.context}/${b.a}/${b.b}`,byKey=new Map(input.blocks.map(b=>[key(b),b]));
    requireCP(byKey.size===48,'NOT_COMPARABLE_BLOCKS');
    for(let c=0;c<3;c++)for(let a=0;a<4;a++)for(let b=0;b<4;b++) {
      const item=byKey.get(`${c}/${a}/${b}`);requireCP(item&&item.bytes===packet(c,a,b)&&item.digest===cpHash(item.bytes),'NOT_COMPARABLE_GRAMMAR');
    }
    for(let c=0;c<3;c++) {
      const cycle=input.cycles[c]!;requireCP(cycle.cycle===c&&cycle.blocks.length===(c===0?16:18)&&cycle.fresh.length===16&&
        cycle.replay.length===(c===0?0:2)&&cpHash(cycle.blocks)===cpHash([...cycle.fresh,...cycle.replay]),'NOT_COMPARABLE_SELECTION');
      requireCP(new Set(cycle.blocks.map(key)).size===cycle.blocks.length&&cycle.blocks.every(b=>cpHash(b)===cpHash(byKey.get(key(b)))),'NOT_COMPARABLE_BLOCK_BINDING');
      for(let k=0;k<16;k++)requireCP(key(cycle.blocks[k]!)===`${c}/${Math.floor(k/4)}/${k%4}`,'NOT_COMPARABLE_NEW_ORDER');
      requireCP(cycle.replay.every(b=>b.context<c)&&(c!==2||(cycle.replay[0]!.context===0&&cycle.replay[1]!.context===1)),'NOT_COMPARABLE_REPLAY');
      requireCP(cycle.digest===cpHash(cycle.blocks.map(b=>({ref:b.ref,digest:b.digest,bytes:b.bytes})))&&
        [control,ewc].every(a=>a.cycles[c]!.packetDigest===cycle.digest&&a.cycles[c]!.actualNumericUpdates===CP.steps[c]),'NOT_COMPARABLE_PACKET_DIGEST');
    }
    const initial=cutEvidence(createCut(seed)).fullCutDigest;
    requireCP([control,ewc].every(a=>a.cycles[0]!.before.fullCutDigest===initial)&&
      control.cycles[0]!.after.fullCutDigest===ewc.cycles[0]!.after.fullCutDigest,'NOT_COMPARABLE_INITIAL');
    const numeric:ProjectionSeedInput={seed,blocks:input.blocks.map(({context,a,b,bytes})=>({context,a,b,bytes})),
      cycles:input.cycles.map(c=>c.blocks.map(key)),numericPacketDigests:input.cycles.map(c=>cpHash(c.blocks.map(b=>b.bytes))),
      initialCutDigest:initial,c0CutDigest:control.cycles[0]!.after.fullCutDigest,historicalInputSha256:records[index+2]!.sha256};
    return {seed,input:numeric,control:{arm:0 as const,accuracy:control.accuracy,outcomes:control.outcomes},
      ewc:{arm:10 as const,accuracy:ewc.accuracy,outcomes:ewc.outcomes},historicalNativePacketDigests:input.cycles.map(c=>c.digest)};
  });
  return {seeds,evidence:{status:'COMPARABLE_BEFORE_UPDATE',node:process.version,platform:process.platform,arch:process.arch,
    numericRepresentation:'ECMASCRIPT_NUMBER_FLOAT64',legacyConfigDigest:CP_CONFIG_DIGEST,legacyRegions,
    files:records.map(({path,sha256})=>({path,sha256})),sourcePin:'RECORDED_SEPARATELY_BY_ROOT_WITH_THESE_WHOLE_FILE_HASHES'}};
}

export async function runProjectionFormal(historyRoot:string,path:string) {
  let directory:string|null=null;
  const budget=new ProjectionBudget('FORMAL',event=>{requireCP(directory,'OUTPUT');appendFileSync(join(directory,'work.jsonl'),JSON.stringify(event)+'\n');});
  directory=freshPlasticityDirectory(path);writeFileSync(join(directory,'work.jsonl'),'',{flag:'wx'});
  writeNew(join(directory,'registration.json'),{...projectionRegistration,sources:[...sourceHashes(),{path:'../research/core-sleep/CONTINUAL-PROJECTION-PROTOCOL.md',
    sha256:sha(readFileSync(new URL('../research/core-sleep/CONTINUAL-PROJECTION-PROTOCOL.md',import.meta.url)))}],node:process.version});
  type ProjectionCycle=Awaited<ReturnType<ReturnType<typeof createProjectionExperiment>['runCycle']>>;
  type Decision=Omit<ReturnType<typeof decidePlasticitySeed>,'ewcForgetting'>&{projectionForgetting:number|null};
  const seeds:Array<{seed:number;status:string;accuracy:number[][];outcomes:string[];cycles:ProjectionCycle[];decision:Decision|null;
    historicalControl:ArmScores|null;historicalEwc:ArmScores|null}>=CP.seeds.map(seed=>({seed,status:'NOT_RUN',accuracy:[],outcomes:[],cycles:[],
      decision:null,historicalControl:null,historicalEwc:null}));
  let error:string|null=null,comparison:ReturnType<typeof loadProjectionHistory>['evidence']|null=null;
  try {
    const history=loadProjectionHistory(historyRoot);comparison=history.evidence;budget.check();writeNew(join(directory,'comparability.json'),comparison);
    for(const result of seeds) {
      const saved=history.seeds.find(s=>s.seed===result.seed)!;result.historicalControl=saved.control;result.historicalEwc=saved.ewc;
      const f=createProjectionExperiment(join(directory,'seed-'+result.seed),saved.input,budget);result.status='RUNNING';
      try {
        writeNew(join(f.directory,'new-native-binding.json'),{...f.binding(),historicalNativePacketDigests:saved.historicalNativePacketDigests,
          identityComparison:'NEW_NATIVE_REFS; ONLY_NUMERIC_PACKETS_MATCH'});
        result.accuracy.push(evaluate(f.readCut().theta,budget));
        for(let cycle=0;cycle<3;cycle++) {
          if(cycle>0&&result.accuracy[1]![0]!<.85){result.status='OLD_TASK_NOT_ESTABLISHED';break;}
          const outcome=await f.runCycle(cycle);result.cycles.push(outcome);result.outcomes.push(outcome.outcome);
          writeNew(join(f.directory,`projection-cycle-${cycle}.json`),outcome);
          requireCP(outcome.outcome==='COMPLETED',outcome.error?.includes('NOT_COMPARABLE')?'NOT_COMPARABLE_C0':'PROJECTION_ATTEMPT_'+outcome.outcome);
          result.accuracy.push(evaluate(f.readCut().theta,budget));
          writeNew(join(f.directory,`projection-cycle-${cycle}-evaluation.json`),{accuracy:result.accuracy.at(-1),cut:cutEvidence(f.readCut()).fullCutDigest});
        }
        while(result.outcomes.length<3)result.outcomes.push('NOT_RUN');
        // Reuse the frozen arithmetic/thresholds; arm=10 here is only its historical second-slot type.
        const {ewcForgetting,...decision}=decidePlasticitySeed(saved.control,{arm:10,accuracy:result.accuracy,outcomes:result.outcomes});
        result.decision={...decision,projectionForgetting:ewcForgetting};result.status=decision.status;
        writeNew(join(f.directory,'result.json'),{...result,stats:f.stats(),actualEwcCoefficient:0});
      }finally{f.close();}
    }
    budget.check();
  }catch(e){error=e instanceof Error?e.message:String(e);for(const r of seeds){if(r.status==='RUNNING')r.status=error.includes('NOT_COMPARABLE')?'NOT_COMPARABLE':'INCOMPLETE';
    while(r.outcomes.length<3)r.outcomes.push('NOT_RUN');}}
  const status=error?(comparison===null||error.includes('NOT_COMPARABLE')?'NOT_COMPARABLE':'INCOMPLETE'):
    seeds.every(s=>s.status==='LOCAL_BENEFIT')?'LOCAL_BENEFIT':seeds.some(s=>s.status==='OLD_TASK_NOT_ESTABLISHED')?'OLD_TASK_NOT_ESTABLISHED':'NO_BENEFIT';
  const report={...projectionRegistration,status,error,comparison,seeds,actualNumericalWork:budget.report(),
    historicalArmsExecuted:0,resultMeaning:'FINITE_ALREADY_SEEN_DEVELOPMENT; AUTHOR_SOURCE_NOT_INDEPENDENT_ACCEPTANCE',realModel:'NOT_RUN'};
  writeNew(join(directory,'summary.json'),report);
  try{budget.check();}catch(e){writeNew(join(directory,'wall-limit-after-output.json'),{status:'INCOMPLETE',error:String(e),work:budget.report()});throw e;}
  return report;
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)&&['--projection-describe','--projection-formal'].includes(process.argv[2]??'')) {
  const args=process.argv.slice(2);
  if(args.length===1&&args[0]==='--projection-describe')process.stdout.write(JSON.stringify({...projectionRegistration,legacyRegions:verifyProjectionLegacyRegions()})+'\n');
  else if(args.length===3&&args[0]==='--projection-formal')runProjectionFormal(args[1]!,args[2]!).then(report=>{
    process.stdout.write(JSON.stringify({status:report.status,work:report.actualNumericalWork})+'\n');
    if(['INCOMPLETE','NOT_COMPARABLE'].includes(report.status))process.exitCode=1;
  },e=>{process.stderr.write(String(e)+'\n');process.exitCode=1;});
  else{process.stderr.write('Usage: --projection-describe | --projection-formal <approved historical root> <new absolute external directory>\n');process.exitCode=2;}
}
// CP_ROUTED_V3
import { RR,RR_CONFIG,RR_LAYOUT,RoutedBudget,evaluateRouted,restoreRoutedCut,routedEvidence } from '../src/continual-plasticity-kernel.ts';
import type { RoutedArm } from '../src/continual-plasticity-kernel.ts';
import { createRoutedExperiment,validateRoutedInput } from '../src/continual-plasticity-trainer.ts';
import type { RoutedInput } from '../src/continual-plasticity-trainer.ts';
export const routedRegistration=Object.freeze({schema:RR.schema,config:RR,configDigest:RR_CONFIG,layoutDigest:RR_LAYOUT,
  arms:['CONTROL','STABLE'],maximumOriginalJobs:18,maximumUpdates:4800,formalWallLimitMs:300000,
  authorValidation:{maximumSessions:1,cumulativeUpdates:8,finiteDifferenceLosses:32,cumulativeWallMs:120000},
  routing:'EACH_ROW_EXISTING_CONTEXT',boundary:'EXPLICIT_SYNTHETIC_C0_C1_C2',old147Controls:'HISTORICAL_ONLY_NOT_REUSED',
  formalExecution:'ROOT_ONLY_AFTER_NON_AUTHOR_REVIEW',development:'ALREADY_SEEN_DEVELOPMENT',activation:'NOT_PERFORMED',originalRealTrainingPerformed:false,
  maximumRowWork:{studentForwards:326400,studentBackwards:326400,teacherForwards:96,developmentForwards:4608,learnedTrainingForwards:2304},
  realModel:'NOT_RUN',productionTaskRouting:'NOT_IMPLEMENTED'});
/** Three authenticated numeric input files only; never read historical checkpoints or labels for routing. */
export function loadRoutedInputs(root:string):RoutedInput[]{
  requireCP(isAbsolute(root),'ROUTED_ABSOLUTE_HISTORY');return historyFiles.slice(2).map(([path,expected],index)=>{
    const bytes=readFileSync(join(root,path));requireCP(bytes.length<=1024*1024&&sha(bytes)===expected,'ROUTED_HISTORY_SHA');
    const old=JSON.parse(bytes.toString('utf8')) as HistoricalFixture;
    requireCP(old.seed===RR.seeds[index]&&old.cycles.every((c,i)=>c.cycle===i),'ROUTED_HISTORY_SEED');
    const input:RoutedInput={seed:old.seed,blocks:old.blocks.map(({context,a,b,bytes})=>({context,a,b,bytes})),
      cycles:old.cycles.map(c=>c.blocks.map(b=>`${b.context}/${b.a}/${b.b}`)),numericPacketDigests:old.cycles.map(c=>cpHash(c.blocks.map(b=>b.bytes))),historicalInputSha256:expected};
    validateRoutedInput(input);return input;
  });
}
export function checkRoutedCold(path:string,expectedDigest:string){
  requireCP(isAbsolute(path),'ROUTED_ABSOLUTE_COLD_INPUT');const bytes=readFileSync(path);requireCP(bytes.length<=65536,'ROUTED_COLD_SIZE');
  const cut=restoreRoutedCut(JSON.parse(bytes.toString('utf8')) as unknown,expectedDigest);
  return {schema:'routed-cold-read/v3',fullCutDigest:routedEvidence(cut).fullCutDigest,actualState:{...cut,theta:Array.from(cut.theta),m:Array.from(cut.m),v:Array.from(cut.v)},
    resume:'NOT_ADMITTED',ownerRestored:false,forwards:0,updates:0};
}
export async function runRoutedFormal(historyRoot:string,path:string){
  let directory:string|null=null;const budget=new RoutedBudget('FORMAL',event=>{requireCP(directory,'ROUTED_OUTPUT');appendFileSync(join(directory,'work.jsonl'),JSON.stringify(event)+'\n');});
  directory=freshPlasticityDirectory(path);writeFileSync(join(directory,'work.jsonl'),'',{flag:'wx'});
  writeNew(join(directory,'registration.json'),{...routedRegistration,node:process.version,sources:[...sourceHashes(),
    {path:'../research/core-sleep/CONTINUAL-ROUTED-REPRESENTATION-PROTOCOL.md',sha256:sha(readFileSync(new URL('../research/core-sleep/CONTINUAL-ROUTED-REPRESENTATION-PROTOCOL.md',import.meta.url)))}]});
  type Cycle=Awaited<ReturnType<ReturnType<typeof createRoutedExperiment>['runCycle']>>;
  type Decision=Omit<ReturnType<typeof decidePlasticitySeed>,'ewcForgetting'>&{stableForgetting:number|null};
  const seeds:Array<{seed:number;status:string;arms:Array<{arm:RoutedArm;accuracy:number[][];outcomes:string[];cycles:Cycle[]}>;decision:Decision|null}>=
    RR.seeds.map(seed=>({seed,status:'NOT_RUN',arms:[],decision:null}));let error:string|null=null;
  try{
    const inputs=loadRoutedInputs(historyRoot);budget.check();
    for(const result of seeds){const f=createRoutedExperiment(join(directory,'seed-'+result.seed),inputs.find(i=>i.seed===result.seed)!,budget);result.status='RUNNING';
      try{
        writeNew(join(f.directory,'frozen-input-binding.json'),f.binding());
        for(const arm of ['CONTROL','STABLE'] as const){const evaluation=evaluateRouted(f.readCut(arm),[],budget);
          result.arms.push({arm,accuracy:[evaluation.accuracy],outcomes:[],cycles:[]});writeNew(join(f.directory,arm.toLowerCase()+'-initial-evaluation.json'),evaluation);}
        for(let cycle=0;cycle<3;cycle++){
          if(cycle>0&&result.arms.some(a=>a.accuracy[1]![0]!<.85)){result.status='OLD_TASK_NOT_ESTABLISHED';break;}
          for(const a of result.arms){const outcome=await f.runCycle(a.arm,cycle);a.cycles.push(outcome);a.outcomes.push(outcome.outcome);
            writeNew(join(f.directory,`${a.arm.toLowerCase()}-cycle-${cycle}.json`),outcome);requireCP(outcome.outcome==='COMPLETED','ROUTED_FORMAL_'+outcome.outcome);
            const evaluation=evaluateRouted(f.readCut(a.arm),f.replayRows(cycle),budget);a.accuracy.push(evaluation.accuracy);
            writeNew(join(f.directory,`${a.arm.toLowerCase()}-cycle-${cycle}-evaluation.json`),evaluation);}
          if(cycle===0){const a=result.arms[0]!.cycles[0]!.after,b=result.arms[1]!.cycles[0]!.after;
            requireCP(cpHash(a.tensors)===cpHash(b.tensors)&&cpHash(a.metadata.clocks)===cpHash(b.metadata.clocks),'ROUTED_C0_NUMERIC_MATCH');}
        }
        for(const a of result.arms)while(a.outcomes.length<3)a.outcomes.push('NOT_RUN');
        const control=result.arms[0]!,stable=result.arms[1]!,{ewcForgetting,...decision}=decidePlasticitySeed(
          {arm:0,accuracy:control.accuracy,outcomes:control.outcomes},{arm:10,accuracy:stable.accuracy,outcomes:stable.outcomes});
        result.decision={...decision,stableForgetting:ewcForgetting};result.status=decision.status;writeNew(join(f.directory,'result.json'),{...result,stats:f.stats()});
      }finally{f.close();}
    }
    budget.check();
  }catch(e){error=e instanceof Error?e.message:String(e);for(const r of seeds){if(r.status==='RUNNING')r.status='INCOMPLETE';for(const a of r.arms)while(a.outcomes.length<3)a.outcomes.push('NOT_RUN');}}
  const status=error?'INCOMPLETE':seeds.every(s=>s.status==='LOCAL_BENEFIT')?'LOCAL_BENEFIT':seeds.some(s=>s.status==='OLD_TASK_NOT_ESTABLISHED')?'OLD_TASK_NOT_ESTABLISHED':'NO_BENEFIT';
  const report={...routedRegistration,status,error,seeds,actualNumericalWork:budget.report(),oldFormalExecuted:false,
    resultMeaning:'FINITE_KNOWN_CONTEXT_DEVELOPMENT_ONLY_NOT_PRODUCTION_ROUTING_OR_GENERAL_CONTINUAL_LEARNING'};
  writeNew(join(directory,'summary.json'),report);try{budget.check();}catch(e){writeNew(join(directory,'wall-limit-after-output.json'),{status:'INCOMPLETE',error:String(e),work:budget.report()});throw e;}
  return report;
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)&&['--routed-describe','--routed-formal','--routed-cold-check'].includes(process.argv[2]??'')){
  const args=process.argv.slice(2);
  if(args.length===1&&args[0]==='--routed-describe')process.stdout.write(JSON.stringify(routedRegistration)+'\n');
  else if(args.length===3&&args[0]==='--routed-cold-check'){
    try{process.stdout.write(JSON.stringify(checkRoutedCold(args[1]!,args[2]!))+'\n');}catch(e){process.stderr.write(String(e)+'\n');process.exitCode=1;}
  }else if(args.length===3&&args[0]==='--routed-formal')runRoutedFormal(args[1]!,args[2]!).then(report=>{
    process.stdout.write(JSON.stringify({status:report.status,work:report.actualNumericalWork})+'\n');if(report.status==='INCOMPLETE')process.exitCode=1;
  },e=>{process.stderr.write(String(e)+'\n');process.exitCode=1;});
  else{process.stderr.write('Usage: --routed-describe | --routed-formal <approved numeric input root> <new output> | --routed-cold-check <numeric checkpoint> <expected digest>\n');process.exitCode=2;}
}
