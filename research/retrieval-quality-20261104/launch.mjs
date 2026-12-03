import { spawnSync } from 'node:child_process';
import { mkdirSync,existsSync,openSync,closeSync,writeFileSync,readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
import { executionRoot } from './execution.ts';
const arg=process.argv[2];
if(process.argv.length!==3||!/^--freeze=[a-f0-9]{64}$/.test(arg??''))throw new Error('EXPLICIT_FREEZE_REQUIRED');
const directory=fileURLToPath(new URL('./',import.meta.url));
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const freezeBytes=readFileSync(join(directory,'freeze.json'));
if(sha(freezeBytes)!==arg.slice(9))throw new Error('FREEZE_MISMATCH');
const freeze=JSON.parse(freezeBytes.toString()),configBytes=readFileSync(join(directory,'config.json'));
if(sha(configBytes)!==freeze.records.find(row=>row.path==='research/retrieval-quality-20261104/config.json')?.sha256)
  throw new Error('CONFIG_MISMATCH');
const output=executionRoot(JSON.parse(configBytes.toString()));
if(existsSync(output))throw new Error('EXECUTION_ROOT_ALREADY_EXISTS');
mkdirSync(output); // Parent study directory was prepared explicitly; this unique once directory must be new.
const stdout=openSync(join(output,'stdout.log'),'wx'),stderr=openSync(join(output,'stderr.log'),'wx');
let child;
try{
  child=spawnSync(process.execPath,['--max-old-space-size=128',fileURLToPath(new URL('./run.ts',import.meta.url)),'--run',arg],
    {cwd:fileURLToPath(new URL('../../',import.meta.url)),stdio:['ignore',stdout,stderr],timeout:60_000,windowsHide:true});
}finally{closeSync(stdout);closeSync(stderr);}
const report={status:child.status,signal:child.signal,error:child.error?.message??null,
  execution:child.error||child.signal?'UNKNOWN':'EXITED',output};
writeFileSync(join(output,'supervisor.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
console.log(JSON.stringify(report));
process.exitCode=child.status===0&&!child.error&&!child.signal?0:1;