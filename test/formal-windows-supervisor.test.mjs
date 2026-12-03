import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { formalHostFixture } from './formal-host-fixture.mjs';
import { hash } from '../src/wf1-json.ts';
import { exactOwner } from '../runtime/formal-teaching/process.mjs';

const windows={skip:process.platform!=='win32'},root=fileURLToPath(new URL('..',import.meta.url));
const shell=path.join(process.env.SystemRoot??'C:\\Windows','System32','WindowsPowerShell','v1.0','powershell.exe');
const body='SYNTHETIC 中文正文：你好，世界。🌱🧪\n第二行 e\u0301 / Ελληνικά';
const decode=bytes=>JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
const observation=r=>JSON.stringify({status:r.status,signal:r.signal,errorCode:r.error?.code??null,stdout:r.stdout?.toString('utf8'),stderr:r.stderr?.toString('utf8')});

// The worker is a bounded synthetic echo fixture, not a production bootstrap or
// teacher substitute. Invoke the actual supervisor unchanged with codepage 936.
function echoFixture({unicodePaths=true,output='valid'}={}){
 const base=fs.realpathSync.native(fs.mkdtempSync(path.join(os.tmpdir(),'formal-supervisor-synthetic-')));
 const sourceRoot=path.join(base,unicodePaths?'源码-🌱':'source'),controlRoot=path.join(base,unicodePaths?'控制-🌍':'control');
 fs.mkdirSync(path.join(sourceRoot,'runtime','formal-teaching'),{recursive:true});fs.mkdirSync(controlRoot);
 const started=path.join(base,'synthetic-worker-started'),configPath=path.join(controlRoot,unicodePaths?'配置.json':'config.json');
 const config={sourceRoot,controlRoot,launcher:{nodePath:process.execPath,timeoutMs:10000}};
 const configBytes=Buffer.from(JSON.stringify(config));fs.writeFileSync(configPath,configBytes,{flag:'wx'});
 fs.writeFileSync(path.join(sourceRoot,'runtime','formal-teaching','bootstrap.mjs'),`
import fs from 'node:fs';
fs.writeFileSync(${JSON.stringify(started)},'SYNTHETIC',{flag:'wx'});
const chunks=[];for await(const chunk of process.stdin)chunks.push(chunk);
const payload=JSON.parse(Buffer.concat(chunks).toString('utf8'));
if(payload.version!=='FormalHostPrivateBootstrap/0.1'||payload.credentials!==null)process.exit(7);
const value={version:'SyntheticUnicodeEcho/0.1',body:payload.probe,owner:payload.owner.process};
if(${JSON.stringify(output)}==='invalid-stdout')process.stdout.write(Buffer.concat([Buffer.from('{"body":"'),Buffer.from([0xc3,0x28]),Buffer.from('"}') ]));
else if(${JSON.stringify(output)}==='utf16-stdout')process.stdout.write(Buffer.concat([Buffer.from([0xff,0xfe]),Buffer.from(JSON.stringify(value),'utf16le')]));
else {if(${JSON.stringify(output)}==='invalid-stderr')process.stderr.write(Buffer.from([0xc3,0x28]));if(${JSON.stringify(output)}==='utf16-stderr')process.stderr.write(Buffer.concat([Buffer.from([0xff,0xfe]),Buffer.from('SYNTHETIC','utf16le')]));process.stdout.write(JSON.stringify(value)+'\\n');}
`,{flag:'wx'});
 const payload={version:'FormalHostPrivateBootstrap/0.1',action:'preflight',configPath,configSha256:hash(configBytes),parent:exactOwner(process.pid),owner:{},keys:{},credentials:null,probe:unicodePaths?body:'SYNTHETIC ASCII'};
 const command="[Console]::InputEncoding=[Text.Encoding]::GetEncoding(936);[Console]::OutputEncoding=[Text.Encoding]::GetEncoding(936);& '"+path.join(root,'runtime/formal-teaching/supervisor.ps1').replaceAll("'","''")+"'";
 const run=input=>spawnSync(shell,['-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-Command',command],{input,windowsHide:true,timeout:30000,maxBuffer:1048576});
 return {base,controlRoot,started,payload,run};
}

test('Windows full host preflight and revoke preserve Chinese control and corpus paths',windows,()=>{
 const f=formalHostFixture({unicodePaths:true}),pin=f.config();
 assert.match(f.c.controlRoot,/控制/);assert.match(f.c.approvedTrainingRoot,/语料/);
 for(const action of ['preflight','revoke']){
  const result=spawnSync(process.execPath,[path.join(f.c.sourceRoot,'runtime/formal-teaching/launch.mjs')],{input:Buffer.from(JSON.stringify({action,configPath:pin.path,configSha256:pin.sha256,keys:{},credentials:null,custodyDigest:null,readerBuildDigest:null,exportReceiptDigest:null})),windowsHide:true,timeout:45000,maxBuffer:1048576});
  assert.equal(result.status,0,observation(result));const receipt=decode(result.stdout);
  assert.equal(receipt.version,'FormalHostProcessReceipt/0.1');assert.equal(receipt.exactOwnedProcessExited,true);assert.equal(receipt.allOwnedProcessesExited,true);assert.equal(receipt.result.providerCalls,0);assert.equal(receipt.result.trainingReady,false);
 }
 assert.equal(fs.existsSync(path.join(f.c.controlRoot,'run-once.intent.json')),false);
 assert.equal(fs.existsSync(f.c.archive.receiptPath),false);
 assert.equal(fs.readdirSync(f.c.controlRoot).filter(n=>n.startsWith('process-owner-')).length,2);
});

test('Windows supervisor returns exact UTF-8 body through Chinese paths regardless of console codepage',windows,()=>{
 const f=echoFixture(),r=f.run(Buffer.from(JSON.stringify(f.payload),'utf8'));
 assert.equal(r.status,0,observation(r));assert.notDeepEqual([...r.stdout.subarray(0,3)],[0xef,0xbb,0xbf]);
 const result=decode(r.stdout);assert.equal(result.version,'FormalHostSupervised/0.1');assert.equal(result.allOwnedProcessesExited,true);assert.equal(result.result.body,body);assert.deepEqual(result.result.owner,result.owner);
 assert.equal(fs.readFileSync(f.started,'utf8'),'SYNTHETIC');assert.equal(fs.readdirSync(f.controlRoot).filter(n=>n.startsWith('process-owner-')).length,1);
});

test('Windows supervisor rejects invalid UTF-8 stdin before creating a worker',windows,()=>{
 const f=echoFixture({unicodePaths:false});f.payload.probe='INVALID_UTF8_HERE';const bytes=Buffer.from(JSON.stringify(f.payload)),marker=Buffer.from(f.payload.probe),at=bytes.indexOf(marker);
 const r=f.run(Buffer.concat([bytes.subarray(0,at),Buffer.from([0xc3,0x28]),bytes.subarray(at+marker.length)]));
 assert.equal(r.status,1,observation(r));assert.equal(decode(r.stdout).code,'FPH_SUPERVISOR_UNKNOWN');assert.equal(fs.existsSync(f.started),false);assert.equal(fs.readdirSync(f.controlRoot).some(n=>n.startsWith('process-owner-')),false);
});

test('Windows supervisor refuses malformed UTF-8 from either child output pipe',windows,()=>{
 for(const output of ['invalid-stdout','invalid-stderr']){
  const f=echoFixture({unicodePaths:false,output}),r=f.run(Buffer.from(JSON.stringify(f.payload)));
  assert.equal(r.status,1,observation(r));assert.equal(decode(r.stdout).code,'FPH_SUPERVISOR_UNKNOWN');assert.equal(fs.existsSync(f.started),true);
 }
});

test('Windows supervisor rejects child BOM switching away from UTF-8',windows,()=>{
 for(const output of ['utf16-stdout','utf16-stderr']){
  const f=echoFixture({unicodePaths:false,output}),r=f.run(Buffer.from(JSON.stringify(f.payload)));
  assert.equal(r.status,1,observation(r));assert.equal(decode(r.stdout).code,'FPH_SUPERVISOR_UNKNOWN');assert.equal(fs.existsSync(f.started),true);
 }
});
