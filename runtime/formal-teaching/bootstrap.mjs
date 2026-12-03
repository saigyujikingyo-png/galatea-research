const samePath=(a,b)=>process.platform==='win32'?a.toLowerCase()===b.toLowerCase():a===b;
// Trust starts with this independently pinned entrypoint; no project import is
// evaluated until the launcher-selected config and complete closure match.
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
const fail=code=>{throw Object.assign(new Error(code),{code});},sha=b=>createHash('sha256').update(b).digest('hex');
function bytes(file,max=4194304){const a=fs.lstatSync(file,{bigint:true});if(!path.isAbsolute(file)||!a.isFile()||a.isSymbolicLink()||a.nlink!==1n||a.size<1n||a.size>BigInt(max)||!samePath(fs.realpathSync.native(file),path.resolve(file)))fail('FPH_FILE');const b=fs.readFileSync(file),z=fs.lstatSync(file,{bigint:true});if(['dev','ino','size','mtimeNs','ctimeNs'].some(k=>a[k]!==z[k]))fail('FPH_FILE_CHANGED');return b;}
export function boot(input,entry){
 const raw=bytes(input.configPath,262144);if(!/^[a-f0-9]{64}$/.test(input.configSha256)||sha(raw)!==input.configSha256)fail('FPH_CONFIG_PIN');const c=JSON.parse(raw);if(!samePath(path.resolve(c.sourceRoot),path.resolve(fileURLToPath(new URL('../..',import.meta.url))))||!Array.isArray(c.sourcePins)||c.sourcePins.length>227)fail('FPH_SOURCE_ROOT');
 const seen=new Set();for(const p of c.sourcePins){if(!p||Object.keys(p).sort().join(',')!=='path,sha256'||typeof p.path!=='string'||p.path.includes('\\')||p.path.includes(':')||p.path.split('/').some(v=>!v||v==='.'||v==='..')||!/^([a-f0-9]{64})$/.test(p.sha256)||seen.has(p.path))fail('FPH_PINS');seen.add(p.path);}
 const check=name=>{const p=c.sourcePins.find(p=>p.path===name);if(!p||sha(bytes(path.join(c.sourceRoot,name)))!==p.sha256)fail('FPH_SOURCE_PIN');};
 const declaration=(name,pattern)=>{check(name);const m=bytes(path.join(c.sourceRoot,name)).toString('utf8').match(pattern);if(!m)fail('FPH_CLOSURE');return JSON.parse(m[1]);};
 ['runtime/formal-teaching/'+entry,'runtime/formal-teaching/bootstrap.mjs','runtime/formal-teaching/process.mjs'].forEach(check);
 if(input.action==='revoke'){for(const name of declaration('runtime/formal-teaching/revoke.mjs',/REVOKER_FILES=(\[[^\r\n]+\])/))check(name);}
 else{const required=[...new Set([...declaration('src/teaching-cycle-build.ts',/TEACHING_CYCLE_BUILD_FILES=(\[[^\r\n]+\]) as const/),...declaration('runtime/formal-teaching/bindings.mjs',/HOST_ADDITIONAL_FILES=(\[[^\r\n]+\])/)] )];if(required.length!==seen.size||required.some(f=>!seen.has(f)))fail('FPH_CLOSURE');required.forEach(check);}
 if(!samePath(path.resolve(process.execPath),path.resolve(c.launcher.nodePath))||sha(bytes(process.execPath,134217728))!==c.launcher.nodeSha256)fail('FPH_NODE_PIN');return c;
}
export async function anonymousInput(limit=524288){const chunks=[];let size=0,all;const timer=setTimeout(()=>process.stdin.destroy(Object.assign(new Error('FPH_STDIN_TIMEOUT'),{code:'FPH_STDIN_TIMEOUT'})),10000);timer.unref();try{for await(const chunk of process.stdin){size+=chunk.length;if(size>limit)fail('FPH_STDIN_LIMIT');chunks.push(Buffer.from(chunk));}all=Buffer.concat(chunks);return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(all));}finally{clearTimeout(timer);all?.fill(0);chunks.forEach(c=>c.fill(0));}}
export function safeFailure(error){return {version:'FormalHostFailure/0.1',status:'REFUSED_OR_UNKNOWN',code:typeof error?.code==='string'&&/^(FPH|FTP|FTG|FQA|FCI|TC|CPR|CQA|CME|CMT|WF1|WF2)_[A-Z0-9_]{1,80}$/.test(error.code)?error.code:'FPH_REFUSED_OR_UNKNOWN',automaticRetry:false,providerCalls:null,trainingReady:false,rawErrorPrinted:false};}
if(process.argv[2]==='--private-worker'){
 let payload,keys,watchdog;try{
  if(process.argv.length!==3)fail('FPH_ENTRY');payload=await anonymousInput();if(payload.version!=='FormalHostPrivateBootstrap/0.1')fail('FPH_BOOTSTRAP');const c=boot(payload,'bootstrap.mjs'),proc=await import('./process.mjs');const actualOwner=proc.exactOwner(process.pid);if(payload.owner.process.pid!==actualOwner.pid||payload.owner.process.birthId!==actualOwner.birthId||payload.owner.workers.length)fail('FPH_OWNER');
  if(process.platform==='linux'){
   const stat=fs.readFileSync('/proc/self/stat','utf8'),fields=stat.slice(stat.lastIndexOf(')')+2).trim().split(/\s+/);if(Number(fields[2])!==process.pid||process.ppid!==payload.parent?.pid||JSON.stringify(proc.exactOwner(payload.parent.pid))!==JSON.stringify(payload.parent))fail('FPH_PROCESS_GROUP');
   // A separate JS thread still observes parent death during synchronous offline
   // tokenization. The group was created for this exact worker, never inherited.
   watchdog=new Worker(`const {workerData}=require('node:worker_threads'),fs=require('node:fs');setInterval(()=>{try{const s=fs.readFileSync('/proc/'+workerData.parent.pid+'/stat','utf8'),f=s.slice(s.lastIndexOf(')')+2).trim().split(/\\s+/);if(['Z','X','x'].includes(f[0])||'linux-start-'+f[19]!==workerData.parent.birthId)throw Error();}catch{process.kill(-workerData.group,'SIGKILL');}},100);`,{eval:true,workerData:{parent:payload.parent,group:process.pid}});watchdog.unref();
  }
  if(payload.action!=='run-once'&&payload.credentials!==null)fail('FPH_COLD_CREDENTIALS');if(payload.action==='run-once'&&c.environment!=='NATIVE')fail('FPH_NATIVE_DISABLED');
  if(!payload.keys||typeof payload.keys!=='object'||Array.isArray(payload.keys))fail('FPH_KEY');const setCold=c.version==='FormalArchiveSetHost/0.1';if(setCold&&(!['metadata','cold-export','cold-verify','handoff'].includes(payload.action)||!Array.isArray(c.members)||c.members.length<1||c.members.length>8))throw Object.assign(new Error(),{code:'FPH_ACTION'});const wanted=setCold?[...c.members.flatMap((_,i)=>payload.action==='metadata'?['metadata'+i]:['metadata'+i,'body'+i]),...(payload.action==='metadata'?[]:['output'])]:payload.action==='run-once'?['body','cycle','metadata','output','production','qa']:payload.action==='metadata'?['metadata']:['cold-export','cold-verify','handoff'].includes(payload.action)?['body','metadata','output']:[];if(Object.keys(payload.keys).sort().join(',')!==wanted.sort().join(','))fail('FPH_KEY_SCOPE');keys=Object.create(null);for(const [name,value]of Object.entries(payload.keys)){if(typeof value!=='string'||!(/^[A-Za-z0-9+/]{43}=$/).test(value))fail('FPH_KEY');keys[name]=Buffer.from(value,'base64');}payload.keys=null;
  let result;if(payload.action==='revoke'){if(Object.keys(keys).length||payload.credentials!==null)fail('FPH_REVOKE_MATERIAL');result=(await import('./revoke.mjs')).revokeFormalHost(c);}
  else{const api=await import('./bindings.mjs');if(payload.action==='preflight'||payload.action==='initialize'){if(Object.keys(keys).length)fail('FPH_PREFLIGHT_MATERIAL');result=payload.action==='preflight'?api.preflightFormalHost(c):api.initializeFormalHost(c);}else if(payload.action==='run-once')result=await api.runFormalHostOnce(c,{keys,credentials:payload.credentials,owner:payload.owner});else result=api.coldFormalHost(c,{keys,credentials:null,custodyDigest:payload.custodyDigest,readerBuildDigest:payload.readerBuildDigest,exportReceiptDigest:payload.exportReceiptDigest},payload.action);}
  const output=JSON.stringify(result);if(Buffer.byteLength(output)>1048576)fail('FPH_STDOUT_LIMIT');process.stdout.write(output+'\n');
 }catch(error){process.stdout.write(JSON.stringify(safeFailure(error))+'\n');process.exitCode=1;}finally{await watchdog?.terminate();Object.values(keys??{}).forEach(k=>k.fill(0));if(payload){payload.credentials=null;payload.keys=null;}payload=null;}
}
