import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { archiveSetFixture,syntheticTokenizer,sha } from './formal-archive-set-fixture.mjs';
import { canonical,hash } from '../src/wf1-json.ts';
import { createArtifactBroker } from '../src/wf1-storage.ts';
import { formalArchiveSetCapability,openFormalArchiveSetAuthority } from '../src/formal-qa-archive-set.ts';
import { createFormalArchiveSetMessagesSourcePort,formalMessagesCapability } from '../src/corpus-messages-host-adapter.ts';
import { exportMessages,verifyMessagesExport } from '../src/corpus-messages-export.ts';
import { coldFormalHost,deriveFormalReceiverSplit,validateFormalArchiveSetHostConfig } from '../runtime/formal-teaching/bindings.mjs';

test('independent sealed archives use Root ordered complete union, explicit member bindings, export and bounded handoff',async()=>{
 const f=await archiveSetFixture();try{
  f.fixtures.forEach(x=>x.close());assert.throws(()=>validateFormalArchiveSetHostConfig({...f.config,members:Array(9).fill(f.config.members[0])}));const s=f.open();assert.equal(s.source.binding.version,'MessagesLiveSource/0.3');assert.equal(s.source.binding.members.length,3);assert.equal('descriptorDigest' in s.source.binding,false);assert.equal(s.source.eligibleMetadata().length,12);assert.equal(new Set(s.source.eligibleMetadata().map(r=>r.descriptorDigest)).size,3);
  assert.throws(()=>formalArchiveSetCapability({...s.authority}),{code:'FQA_SET_CAPABILITY'});assert.throws(()=>formalMessagesCapability({...s.source}),{code:'CME_FORMAL_CAPABILITY'});
  assert.throws(()=>createFormalArchiveSetMessagesSourcePort({authority:s.authority,members:s.inputs.slice(1)}),{code:'FQA_SET_MEMBERS'});
  assert.throws(()=>createFormalArchiveSetMessagesSourcePort({authority:s.authority,members:[...s.inputs].reverse()}),{code:'FQA_SET_MEMBER_BINDING'});s.close();
  const meta=coldFormalHost(f.config,f.material('metadata'),'metadata',{now:f.now});assert.equal(meta.rows.length,12);assert.equal(meta.provenance.members.length,3);
  const exported=syntheticTokenizer(()=>coldFormalHost(f.config,f.material(),'cold-export',{now:f.now}));assert.equal(exported.receipt.version,'CorpusMessagesExportReceipt/0.3');assert.equal(exported.receipt.train.rows,9);assert.equal(exported.receipt.dev.rows,3);assert.equal(exported.receiverBatchStatus,'BATCH_SUFFICIENT');assert.equal(exported.trainingReady,false);
  const checked=syntheticTokenizer(()=>coldFormalHost(f.config,{...f.material(),exportReceiptDigest:exported.receiptDigest},'cold-verify',{now:f.now}));assert.equal(checked.receiptDigest,exported.receiptDigest);
  f.write('set-handoff-grant.json',{version:'FormalReceiverHandoff/0.1',grantId:'synthetic-set-handoff',revision:1,scopeDigest:f.record.scopeDigest,exportReceiptDigest:exported.receiptDigest,destination:f.config.handoff.directory,status:'ACTIVE',readAllowed:true,handoffAllowed:true,validFrom:f.now()-1000,expiresAt:f.now()+3600000});
  const handoff=syntheticTokenizer(()=>coldFormalHost(f.config,{...f.material(),exportReceiptDigest:exported.receiptDigest},'handoff',{now:f.now}));assert.equal(handoff.files[0].rows,9);assert.equal(handoff.receiverBatchStatus,'BATCH_SUFFICIENT');assert.equal(handoff.receiverAccepted,false);assert.equal(handoff.provenance.members.length,3);assert.equal(handoff.provenance.sourceBinding.members.length,3);assert.equal('archiveDescriptorDigest' in handoff.provenance,false);
  const manifest=JSON.parse(fs.readFileSync(path.join(f.config.handoff.directory,'train.manifest.json'),'utf8'));assert.equal(manifest.source.kind,'CorpusMessagesExport/0.3');assert.equal(manifest.rows.length,9);assert.equal(manifest.source.trainingJobPolicy,'NOT_AUTHORIZED');
 }finally{f.close();}
});

test('a rejected cross-archive bridge still holds its entire train/dev component, and every member grant stays live',async()=>{
 const f=await archiveSetFixture(3,{configure:(g,i)=>{if(i===0){g.cases[0].roots=['bridge-a'];g.cases[0].split='train';}if(i===1){g.cases[0].roots=['bridge-a','bridge-b'];}if(i===2){g.cases[3].roots=['bridge-b'];}},change:(role,v,i)=>{if(role==='emotion'&&i===1)v.items.forEach(r=>r.disposition='REJECT');}});try{
  const s=f.open(),rows=s.source.eligibleMetadata();assert.ok(!rows.some(r=>r.sourceJobId===f.config.scope.groups[0].jobId&&r.caseId==='case-0'));assert.equal(rows.length,6);assert.ok(!rows.some(r=>r.sourceJobId===f.members[1].config.scope.groups[0].jobId));
  f.members[1].bodyAdmission.grants[0].readAllowed=false;assert.throws(()=>s.source.readEligible(rows[0].rowKey));f.members[1].bodyAdmission.grants[0].readAllowed=true;assert.throws(()=>s.source.check(),{code:'CME_CLOSED'});
 }finally{f.close();}
});

test('Root record replacement, grant replacement, expiry, and caller authority forgery cannot revive a source',async()=>{
 const f=await archiveSetFixture(1);try{
  assert.throws(()=>createFormalArchiveSetMessagesSourcePort({authority:{check(){},close(){}},members:[]}),{code:'FQA_SET_CAPABILITY'});
  for(const file of [f.setControl.recordPath,f.setControl.authorityPath]){const original=fs.readFileSync(file),s=f.open();fs.writeFileSync(file,Buffer.concat([original,Buffer.from(' ')]));assert.throws(()=>s.source.check());fs.writeFileSync(file,original);assert.throws(()=>s.source.check(),{code:'CME_CLOSED'});s.close();}
  const s=f.open();f.time(f.record.expiresAt);assert.throws(()=>s.source.eligibleMetadata());f.time(f.record.validFrom+1000);assert.throws(()=>s.source.check(),{code:'CME_CLOSED'});
  assert.throws(()=>openFormalArchiveSetAuthority({...f.setControl,recordDigest:hash('caller-picked-subset')}),{code:'FQA_SET_RECORD'});
 }finally{f.close();}
});

test('export refuses wrong exportId, forged 0.3 registration, and all-member revocation during tokenizer or output',async()=>{
 const f=await archiveSetFixture(2,{change:(role,v,i)=>{if(role==='emotion'&&i===1)v.items.forEach(r=>r.disposition='REJECT');}});try{
  const output=createArtifactBroker(f.config.output.runtimeRoot,f.record.exportId,Buffer.alloc(32,190)).train,opts={output,profile:f.profile,pythonPath:process.execPath,exportId:f.record.exportId,receiverMaxSequenceTokens:2048};
  let s=f.open();assert.throws(()=>exportMessages({...opts,source:s.source,exportId:'not-root-approved'}),{code:'CME_EXPORT_BINDING'});assert.throws(()=>exportMessages({...opts,source:{...s.source}}),{code:'CME_FORMAL_CAPABILITY'});s.close();
  for(const point of ['tokenizer','put','read']){
   s=f.open();let triggered=false;const revoke=()=>{f.members[1].bodyAdmission.grants[0].readAllowed=false;triggered=true;};
   const port={put(kind,bytes){const r=output.put(kind,bytes);if(point==='put')revoke();return r;},read(ref){const bytes=output.read(ref);if(point==='read')revoke();return bytes;}};
   assert.throws(()=>syntheticTokenizer(()=>exportMessages({...opts,source:s.source,output:port}),()=>{if(point==='tokenizer')revoke();}));assert.equal(triggered,true);f.members[1].bodyAdmission.grants[0].readAllowed=true;assert.throws(()=>s.source.check(),{code:'CME_CLOSED'});s.close();
  }
 }finally{f.close();}
});

test('actual cold launcher opens the collection using only per-member metadata keys and Root pin',async()=>{
 const f=await archiveSetFixture(2);try{
  const configPath=f.write('set-host.json',f.config),material=f.material('metadata');const request={configPath,configSha256:hash(fs.readFileSync(configPath)),action:'metadata',...material,keys:Object.fromEntries(Object.entries(material.keys).map(([k,v])=>[k,v.toString('base64')]))};
  const r=spawnSync(process.execPath,[path.join(f.config.sourceRoot,'runtime/formal-teaching/launch.mjs')],{input:JSON.stringify(request),encoding:'utf8',windowsHide:true,timeout:120000,maxBuffer:1048576});assert.equal(r.status,0,r.stdout);const result=JSON.parse(r.stdout);assert.equal(result.result.version,'FormalHostArchiveSetMetadata/0.1');assert.equal(result.result.rows.length,8);assert.equal(result.result.provenance.members.length,2);assert.equal(result.exactOwnedProcessExited,true);
 }finally{f.close();}
});

test('config and receiver remain bounded by eight groups and 32 rows',()=>{
 assert.throws(()=>deriveFormalReceiverSplit('train',Array.from({length:33},()=>({})),{rows:33,fullTokens:99,lossTokens:66},{}));
});


test('an earlier rejected duplicate in another archive cannot be replaced by a later PASS representative',async()=>{
 const f=await archiveSetFixture(2,{change:(role,v,i)=>{if(role==='main'){v.items[0].prompt='SYNTHETIC shared prompt';v.items[0].response='SYNTHETIC shared response';}if(role==='emotion'&&i===0)v.items[0].disposition='REJECT';}});try{
  const s=f.open(),rows=s.source.eligibleMetadata();assert.equal(rows.length,6);assert.ok(!rows.some(r=>r.caseId==='case-0'));
  const metadata=coldFormalHost(f.config,f.material('metadata'),'metadata',{now:f.now}),copies=metadata.rows.filter(r=>r.caseId==='case-0');assert.equal(copies[0].qaDisposition,'REJECT');assert.equal(copies[1].qaDisposition,'PASS');assert.ok(copies[1].duplicateOf);assert.equal(copies[1].eligibleForNextExport,false);s.close();
 }finally{f.close();}
});
