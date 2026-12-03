const samePath=(a,b)=>process.platform==='win32'?a.toLowerCase()===b.toLowerCase():a===b;
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
export const fail=code=>{throw Object.assign(new Error(code),{code});};
export const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
export function stableBytes(file,max=4194304,min=1){const a=fs.lstatSync(file,{bigint:true});if(!path.isAbsolute(file)||!a.isFile()||a.isSymbolicLink()||a.nlink!==1n||a.size<BigInt(min)||a.size>BigInt(max)||!samePath(fs.realpathSync.native(file),path.resolve(file)))fail('FPH_FILE');const bytes=fs.readFileSync(file),b=fs.lstatSync(file,{bigint:true});if(['dev','ino','size','mtimeNs','ctimeNs'].some(k=>a[k]!==b[k]))fail('FPH_FILE_CHANGED');return bytes;}
export function exactOwner(pid){
 if(!Number.isSafeInteger(pid)||pid<1)fail('FPH_OWNER');
 if(process.platform==='linux'){const data=fs.readFileSync('/proc/'+pid+'/stat','utf8'),fields=data.slice(data.lastIndexOf(')')+2).trim().split(/\s+/);if(!/^\d+$/.test(fields[19]??''))fail('FPH_OWNER');return {pid,birthId:'linux-start-'+fields[19]};}
 if(process.platform==='win32'){const shell=path.join(process.env.SystemRoot??'C:\\Windows','System32','WindowsPowerShell','v1.0','powershell.exe'),r=spawnSync(shell,['-NoProfile','-NonInteractive','-Command','(Get-Process -Id '+pid+').StartTime.ToUniversalTime().Ticks'],{encoding:'utf8',windowsHide:true,timeout:10000,maxBuffer:4096});if(r.status!==0||!/^\d+$/.test(r.stdout.trim()))fail('FPH_OWNER');return {pid,birthId:'windows-ticks-'+r.stdout.trim()};}fail('FPH_PLATFORM');
}
export function privateEnvironment(){const result={NODE_NO_WARNINGS:'1'};for(const k of ['SystemRoot','WINDIR','TEMP','TMP','TMPDIR','HOME','USERPROFILE'])if(process.env[k])result[k]=process.env[k];return result;}
export function writeExclusive(file,bytes){const fd=fs.openSync(file,'wx',0o600);try{fs.writeFileSync(fd,bytes);fs.fsyncSync(fd);}finally{fs.closeSync(fd);}if(!stableBytes(file,4194304,0).equals(Buffer.from(bytes)))fail('FPH_READBACK');}
export function verifyPins(c,revoke=false){
 const files=c.sourcePins;if(!Array.isArray(files)||files.length<16||files.length>227)fail('FPH_PINS');const seen=new Set();for(const p of files){if(Object.keys(p).sort().join(',')!=='path,sha256'||typeof p.path!=='string'||p.path.includes('\\')||p.path.includes(':')||p.path.split('/').some(v=>!v||v==='.'||v==='..')||!/^([a-f0-9]{64})$/.test(p.sha256)||seen.has(p.path))fail('FPH_PINS');seen.add(p.path);}
 const check=name=>{const pin=files.find(p=>p.path===name);if(!pin||sha(stableBytes(path.join(c.sourceRoot,name)))!==pin.sha256)fail('FPH_SOURCE_PIN');};
 const base=['runtime/formal-teaching/launch.mjs','runtime/formal-teaching/bootstrap.mjs','runtime/formal-teaching/process.mjs','runtime/formal-teaching/revoke.mjs'];base.forEach(check);
 const declared=(name,regexp)=>{check(name);const match=stableBytes(path.join(c.sourceRoot,name)).toString('utf8').match(regexp);if(!match)fail('FPH_CLOSURE');return JSON.parse(match[1]);};
 if(revoke){for(const file of declared('runtime/formal-teaching/revoke.mjs',/REVOKER_FILES=(\[[^\r\n]+\])/))check(file);}
 else{const required=[...new Set([...declared('src/teaching-cycle-build.ts',/TEACHING_CYCLE_BUILD_FILES=(\[[^\r\n]+\]) as const/),...declared('runtime/formal-teaching/bindings.mjs',/HOST_ADDITIONAL_FILES=(\[[^\r\n]+\])/)] )];if(required.length!==seen.size||required.some(f=>!seen.has(f)))fail('FPH_CLOSURE');required.forEach(check);}
 if(!samePath(path.resolve(c.launcher.nodePath),path.resolve(process.execPath))||sha(stableBytes(process.execPath,134217728))!==c.launcher.nodeSha256)fail('FPH_NODE_PIN');
}
