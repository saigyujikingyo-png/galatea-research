// Emergency control deliberately excludes plans, bodies, tokenizers and senders.
import fs from 'node:fs';
import path from 'node:path';
import { randomUUID } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { validateAuthority } from '../../src/wf1-contract.ts';
import { canonical,digest,stop } from '../../src/wf1-json.ts';
export const REVOKER_FILES=["runtime/formal-teaching/launch.mjs","runtime/formal-teaching/supervisor.ps1","runtime/formal-teaching/bootstrap.mjs","runtime/formal-teaching/process.mjs","runtime/formal-teaching/revoke.mjs","src/wf1-contract.ts","src/wf1-json.ts","src/wf1-types.ts","src/wf1-verifier.ts","src/wf2-fixed-slots.ts","src/wf2-named-data.ts","src/wf2-response-diagnostic.ts","src/wf2-strict-data.ts","src/wf2-teacher-policy.ts","src/wf2-together-pilot.ts","src/wf2-unit-pilot.ts"];
function plain(file,max){const s=fs.lstatSync(file);if(!path.isAbsolute(file)||!s.isFile()||s.isSymbolicLink()||s.nlink!==1||s.size>max||fs.realpathSync.native(file).toLowerCase()!==path.resolve(file).toLowerCase())stop('FPH_CONTROL_PATH');}
function authority(file,binding){plain(file,16384);const a=validateAuthority(JSON.parse(fs.readFileSync(file,'utf8')));if(a.campaignId!==binding.jobId||a.runtimeId!==binding.runtimeId||a.expiresAt!==binding.expiresAt||!(a.status==='ACTIVE'?a.revision===binding.revision:a.status==='PAUSED'?a.revision===binding.revision+1:[binding.revision+1,binding.revision+2].includes(a.revision)))stop('FPH_AUTHORITY');return a;}
/** Existing authority fencing protocol, exact head CAS, no TTL requirement for
 * urgent revocation. Already revoked matching bytes are left untouched. */
export function finalizeAuthority(file,binding,head){
 if(head!==null)digest(head);authority(file,binding);const lock=file+'.owner.sqlite';try{const fd=fs.openSync(lock,'wx',0o600);fs.closeSync(fd);}catch(e){if(e.code!=='EEXIST')throw e;}plain(lock,4096);const db=new DatabaseSync(lock,{timeout:1000});
 try{db.exec('PRAGMA trusted_schema=OFF; BEGIN IMMEDIATE');const a=authority(file,binding);if(a.head!==head)stop('FPH_HEAD');if(a.status==='REVOKED')return;const next={...a,status:'REVOKED',revision:a.revision+1},temp=file+'.revoke-'+randomUUID(),fd=fs.openSync(temp,'wx',0o600);try{fs.writeFileSync(fd,canonical(next));fs.fsyncSync(fd);}finally{fs.closeSync(fd);}fs.renameSync(temp,file);if(canonical(authority(file,binding))!==canonical(next))stop('FPH_REVOKE_UNKNOWN');}finally{db.close();}
}
export function revokeFormalHost(c){
 const jobs=[{file:c.planControl.authorityPath,binding:{jobId:c.plan.approval.approvalId,runtimeId:c.plan.approval.runtimeId,revision:c.plan.approval.revision,expiresAt:c.plan.approval.expiresAt}},{file:c.cycle.authorityPath,binding:{jobId:c.cycle.spec.cycleId,runtimeId:c.cycle.spec.runtimeId,revision:c.cycle.spec.authorityRevision,expiresAt:c.cycle.spec.expiresAt}},{file:c.production.authorityPath,binding:{jobId:c.production.spec.jobId,runtimeId:c.production.spec.runtimeId,revision:c.production.spec.authorityRevision,expiresAt:c.production.spec.expiresAt}},{file:c.qa.authorityPath,binding:{jobId:c.qa.auditId,runtimeId:c.production.spec.runtimeId,revision:c.production.spec.authorityRevision,expiresAt:c.production.spec.expiresAt}}];
 const results=[];for(const {file,binding}of jobs){const rel=path.relative(c.controlRoot,file);if(!rel||path.isAbsolute(rel)||rel==='..'||rel.startsWith('..'+path.sep))stop('FPH_CONTROL_PATH');if(!fs.existsSync(file)){results.push({jobId:binding.jobId,status:'MISSING_NOT_RECREATED'});continue;}const a=authority(file,binding);finalizeAuthority(file,binding,a.head);results.push({jobId:binding.jobId,head:a.head,status:'REVOKED'});}return {version:'FormalHostRevocation/0.1',jobs:results,providerCalls:0,trainingReady:false};
}
