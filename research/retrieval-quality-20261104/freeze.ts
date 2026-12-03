import { createHash } from 'node:crypto';
import { readFileSync,readdirSync,writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join,relative } from 'node:path';
import { execFileSync } from 'node:child_process';
import { check } from './types.ts';
const root=fileURLToPath(new URL('../../',import.meta.url)),directory=fileURLToPath(new URL('./',import.meta.url));
check(process.argv.slice(2).join(' ')==='--freeze','EXPLICIT_FREEZE_REQUIRED');
const sha=(bytes:Buffer|string)=>createHash('sha256').update(bytes).digest('hex');
function walk(path:string):string[]{return readdirSync(path,{withFileTypes:true}).flatMap(entry=>
  entry.isDirectory()?walk(join(path,entry.name)):entry.isFile()?[join(path,entry.name)]:[]);}
const paths=[...walk(join(root,'src')).filter(p=>p.endsWith('.ts')),
  ...walk(directory).filter(p=>/\.(ts|mjs)$/.test(p)),
  ...['PROTOCOL.md','cohort.json','gold.json','config.json','byte-audit.json'].map(p=>join(directory,p)),
  ...['package.json','package-lock.json','tsconfig.json'].map(p=>join(root,p))];
const records=paths.map(path=>({path:relative(root,path).replaceAll('\\','/'),sha256:sha(readFileSync(path))})).sort((a,b)=>a.path<b.path?-1:1);
const head=execFileSync('git',['--no-replace-objects','--no-optional-locks','rev-parse','HEAD'],{cwd:root,encoding:'utf8'}).trim();
const base='9f07cf74b797cc3ee85d51e077123e6241ed9bcc';
execFileSync('git',['--no-replace-objects','merge-base','--is-ancestor',base,head],{cwd:root});
const manifest={version:1,study:'retrieval-quality-20261104',base,preparedFromCommit:head,records,
  sourceDigest:sha(records.map(row=>row.path+'\0'+row.sha256+'\n').join(''))};
const bytes=JSON.stringify(manifest,null,2)+'\n';
writeFileSync(join(directory,'freeze.json'),bytes,{flag:'wx'});
console.log(JSON.stringify({freezeSha256:sha(bytes),sourceDigest:manifest.sourceDigest,files:records.length}));