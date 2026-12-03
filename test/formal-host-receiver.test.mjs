import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { canonical,hash } from '../src/wf1-json.ts';
import { deriveFormalReceiverRow,deriveFormalReceiverSplit } from '../runtime/formal-teaching/bindings.mjs';
import { stableBytes,writeExclusive } from '../runtime/formal-teaching/process.mjs';

const root=fileURLToPath(new URL('../',import.meta.url)),sha=value=>hash(canonical(value));
function padded(){
 const line=canonical({messages:[{role:'user',content:'SYNTHETIC prompt.'},{role:'assistant',content:'SYNTHETIC answer.'}]}),inputIds=[10,20,11,11,11],labels=[-100,20,11,-100,-100],attentionMask=[1,1,1,0,0];
 return {line,chunks:[{version:'CorpusMessagesLabelChunk/0.1',offset:0,inputIds,labels,attentionMask}],row:{metadata:{},messagesDigest:hash(line),promptTokens:1,answerTokens:2,fullTokens:3,paddingTokens:2,inputIdsDigest:sha(inputIds),labelsDigest:sha(labels),attentionMaskDigest:sha(attentionMask),jsonlRef:{},line:0,tokenChunks:[]}};
}
function refresh(f){for(const [field,values]of [['inputIdsDigest','inputIds'],['labelsDigest','labels'],['attentionMaskDigest','attentionMask']])f.row[field]=sha(f.chunks.flatMap(c=>c[values]));return f;}

test('receiver rows verify padded positions before deriving unpadded digests',()=>{
 const f=padded(),row=deriveFormalReceiverRow(f.row,f.chunks,f.line);assert.equal(row.inputIdsDigest,sha([10,20,11]));assert.equal(row.labelsDigest,sha([-100,20,11]));assert.notEqual(row.inputIdsDigest,f.row.inputIdsDigest);assert.notEqual(row.labelsDigest,f.row.labelsDigest);
 const split=deriveFormalReceiverSplit('train',[{line:f.line,row}],{rows:1,fullTokens:3,lossTokens:2},{kind:'SYNTHETIC_MEASUREMENT',trainingReady:false});assert.equal(split.data.toString(),f.line+'\n');assert.equal(split.manifest.file.sha256,hash(split.data));assert.deepEqual(split.manifest.rows,[{line:0,...row}]);
});

test('receiver derivation rejects wrong padding, masks, answer/EOS, offsets and retained digests',()=>{
 const mutations=[f=>{f.chunks[0].labels[3]=11;},f=>{f.chunks[0].attentionMask[3]=1;},f=>{f.chunks[0].inputIds[4]=12;},f=>{f.chunks[0].labels[0]=10;},f=>{f.chunks[0].labels[1]=19;},f=>{f.chunks[0].inputIds[1]=11;f.chunks[0].labels[1]=11;},f=>{f.chunks[0].inputIds[2]=12;f.chunks[0].labels[2]=12;},f=>{f.chunks[0].offset=1;}];
 for(const change of mutations){const f=padded();change(f);refresh(f);assert.throws(()=>deriveFormalReceiverRow(f.row,f.chunks,f.line));}
 const stale=padded();stale.chunks[0].inputIds[0]=12;assert.throws(()=>deriveFormalReceiverRow(stale.row,stale.chunks,stale.line),{code:'FPH_RECEIVER_PADDED_DIGEST'});
 const f=padded();assert.throws(()=>deriveFormalReceiverRow(f.row,f.chunks,f.line+' '));assert.throws(()=>deriveFormalReceiverSplit('dev',[],{rows:1,fullTokens:3,lossTokens:2},{}));
});

test('empty receiver split is explicitly bound and exclusively written/read back',()=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'formal-receiver-empty-')),result=deriveFormalReceiverSplit('dev',[],{rows:0,fullTokens:0,lossTokens:0},{trainingReady:false}),file=path.join(dir,'dev.jsonl');
 assert.equal(result.data.length,0);assert.deepEqual(result.manifest.rows,[]);assert.equal(result.manifest.file.sha256,hash(''));writeExclusive(file,result.data);assert.equal(fs.readFileSync(file).length,0);assert.throws(()=>stableBytes(file),{code:'FPH_FILE'});assert.throws(()=>writeExclusive(file,result.data),{code:'EEXIST'});
});

test('actual Linux watchdog rejects zombie/dead/reused/missing parents in the same stat snapshot',()=>{
 const source=fs.readFileSync(path.join(root,'runtime/formal-teaching/bootstrap.mjs'),'utf8'),match=source.match(/watchdog=new Worker\((`[^`]+`),\{eval:true/);assert.ok(match);const program=vm.runInNewContext(match[1]);
 const probe=(state,birth='4321',missing=false)=>{let tick;const kills=[],fields=Array(20).fill('0');fields[0]=state;fields[19]=birth;vm.runInNewContext(program,{require(name){if(name==='node:worker_threads')return {workerData:{parent:{pid:2468,birthId:'linux-start-4321'},group:1357}};if(name==='node:fs')return {readFileSync(){if(missing)throw Error('ESRCH');return '2468 (synthetic-parent) '+fields.join(' ');}};throw Error(name);},setInterval(fn,ms){assert.equal(ms,100);tick=fn;},process:{kill(...args){kills.push(args);}}});for(let i=0;i<20;i++)tick();for(const args of kills)assert.deepEqual(args,[-1357,'SIGKILL']);return kills.length;};
 assert.equal(probe('S'),0);assert.equal(probe('Z'),20);assert.equal(probe('X'),20);assert.equal(probe('x'),20);assert.equal(probe('S','9999'),20);assert.equal(probe('S','4321',true),20);
});

const receiver=process.env.FORMAL_RECEIVER_PREFLIGHT_SOURCE??path.join(root,'docs/evidence/tools/receiver-preflight/receiver_preflight.py');
test('neutral padded and empty manifests satisfy the real strict receiver static-only entrypoint',{skip:!process.env.CP0_TOKENIZER_PYTHON||!fs.existsSync(receiver)},()=>{
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'formal-receiver-strict-')),f=padded(),row=deriveFormalReceiverRow(f.row,f.chunks,f.line);
 for(const split of ['train','dev']){const entries=split==='train'?[{line:f.line,row}]:[],result=deriveFormalReceiverSplit(split,entries,{rows:entries.length,fullTokens:entries.length*3,lossTokens:entries.length*2},{kind:'SYNTHETIC_MEASUREMENT',trainingReady:false}),data=path.join(dir,split+'.jsonl'),manifest=path.join(dir,split+'.manifest.json'),out=path.join(dir,split+'.static.json');writeExclusive(data,result.data);writeExclusive(manifest,canonical(result.manifest)+'\n');
  const child=spawnSync(process.env.CP0_TOKENIZER_PYTHON,['-I','-B',receiver,'--profile',path.join(path.dirname(receiver),'receiver-profile-S1.json'),'--data',data,'--manifest',manifest,'--out',out,'--split',split,'--static-only'],{encoding:'utf8',windowsHide:true,timeout:30000,maxBuffer:65536});assert.equal(child.status,4,child.stdout+child.stderr);const report=JSON.parse(fs.readFileSync(out,'utf8'));assert.equal(report.verdict,'STATIC_ONLY');assert.equal(report.loaderCalls,0);assert.equal(report.mode.fixture,false);assert.equal(report.mode.staticOnly,true);
 }
});
