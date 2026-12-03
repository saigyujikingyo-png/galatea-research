// Explicit opt-in synthetic integration driver, not part of automatic test discovery.
// The host must first verify the clean exact S4 checkout below and supply its
// independently computed teachingCycleBuildDigest. No S4 code is copied here.
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdirSync,mkdtempSync,readFileSync,realpathSync,writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath,pathToFileURL } from 'node:url';
import { canonical } from '../../src/wf1-json.ts';
import { createArtifactBroker } from '../../src/wf1-storage.ts';
import { archiveCapability as mainArchiveCapability } from '../../src/corpus-qa-index-archive.ts';
import { QA_V2_PROFILE_DIGEST as mainQaProfile } from '../../src/corpus-qa-types.ts';
import { createMessagesSourcePort } from '../../src/corpus-messages-host-adapter.ts';
import { exportMessages,verifyMessagesExport } from '../../src/corpus-messages-export.ts';
import { MESSAGES_TOKENIZER_POLICY } from '../../src/corpus-messages-tokenizer.ts';

const expectedHead='73971668c54fc22a403a5c3e8e26b58dde5aa1a3';
const [mode,rootArg,expectedBuild,restorePath,receiptPath]=process.argv.slice(2);
assert.ok(mode==='create'||mode==='cold');assert.ok(rootArg);assert.match(expectedBuild??'',/^[a-f0-9]{64}$/);
const sourceRoot=realpathSync.native(rootArg),load=name=>import(pathToFileURL(join(sourceRoot,name)).href);
const [build,archiveModule,indexModule,bodyModule,qaModule,fixtureModule,runnerModule,tokenizerFixture]=await Promise.all([
  'src/teaching-cycle-build.ts','src/corpus-qa-index-archive.ts','src/corpus-qa-index.ts','src/corpus-qa-source.ts',
  'src/corpus-qa-types.ts','test/teaching-cycle-fixture.ts','src/teaching-cycle-runner.ts','test/teaching-tokenizer-fixture.ts',
].map(load));
const checkSourceClosure=()=>build.teachingCycleBuildDigest();
assert.equal(checkSourceClosure(),expectedBuild);assert.notEqual(qaModule.QA_V2_PROFILE_DIGEST,mainQaProfile);
const sourceApi={archiveCapability:archiveModule.archiveCapability,assemble:indexModule.assembleScopedIndexes,openQualityArchive:bodyModule.openQualityArchive};
const python=process.env.CP0_TOKENIZER_PYTHON,assetRoot=process.env.CPQ_TOKENIZER_ASSET_ROOT;
assert.ok(python&&assetRoot);
const version=spawnSync(python,['-I','-B','-c','import platform; print(platform.python_version())'],{encoding:'utf8',windowsHide:true});assert.equal(version.status,0);
const profile={...MESSAGES_TOKENIZER_POLICY,assetRoot:realpathSync.native(assetRoot),runtime:{python:version.stdout.trim(),tokenizers:'0.23.3',jinja2:'3.1.6',markupsafe:'3.0.4'}};
const f=fixtureModule.pipelineFixture(undefined,mode==='cold'?restorePath:undefined,{},false,mode==='cold');
let handles=[],source;
try{
  if(mode==='create'){
    // Only the OLD fixture's tokenizer is synthetic. Restore its interceptor
    // before the NEW exporter invokes the actual public-assets CPU worker.
    const restore=tokenizerFixture.installSyntheticTokenizer();
    try{const result=await runnerModule.runTeachingCycle(f.ports);assert.equal(result.status,'COMPLETE');}finally{restore();}
  }else assert.equal(f.store.snapshot().status,'COMPLETE');
  assert.equal(f.archives.size,4);
  const inputs=[...f.archives].map(([childId,options])=>{
    const archive=archiveModule.openQualityIndexArchive(options);handles.push(archive);
    const old=f.originals[Number(childId.slice(6))],audit=f.audits.get(childId);
    return {archive,descriptorDigest:options.descriptorDigest,body:{approvedTrainingRoot:old.options.approvedTrainingRoot,sourceRuntimeRoot:old.options.runtimeRoot,sourceAuthorityPath:old.options.authorityPath,sourceSpec:old.spec,key:Buffer.alloc(32,73),admission:()=>audit.admission}};
  });
  const base={sourceClosureDigest:expectedBuild,checkSourceClosure,sourceApi,inputs};
  assert.throws(()=>mainArchiveCapability(handles[0]),{code:'CQA_ARCHIVE_CAPABILITY'});
  assert.throws(()=>createMessagesSourcePort({...base,inputs:[{...inputs[0],archive:{...handles[0]}}]}),{code:'CQA_ARCHIVE_CAPABILITY'});
  let opened=0;
  const countedApi={...sourceApi,openQualityArchive:o=>{opened++;return sourceApi.openQualityArchive(o);}};
  assert.throws(()=>createMessagesSourcePort({...base,checkSourceClosure:()=> '0'.repeat(64),sourceApi:countedApi}),{code:'CME_SOURCE_PIN'});
  assert.throws(()=>createMessagesSourcePort({...base,sourceApi:countedApi,inputs:[{...inputs[0],body:undefined}]}));assert.equal(opened,0);
  source=createMessagesSourcePort(base);assert.equal(source.eligibleMetadata().length,16);
  const sends=f.sends,outputRoot=join(f.base,'messages-interop-output');
  if(mode==='create')mkdirSync(outputRoot);
  const output=createArtifactBroker(outputRoot,'synthetic-s4-messages',Buffer.alloc(32,29)).train;
  if(mode==='cold'){
    const receipt=JSON.parse(readFileSync(receiptPath,'utf8'));
    assert.equal(canonical(verifyMessagesExport({source,output,profile,pythonPath:python,receipt})),canonical(receipt));
    assert.equal(f.sends,0);f.audits.get('child-2').admission.sourceAllowed=false;
    assert.throws(()=>verifyMessagesExport({source,output,profile,pythonPath:python,receipt}));
    f.audits.get('child-2').admission.sourceAllowed=true;
    assert.throws(()=>source.check(),{code:'CME_CLOSED'});assert.throws(()=>source.eligibleMetadata(),{code:'CME_CLOSED'});
    process.stdout.write(canonical({result:'PASS',phase:'cold',sourceClosureDigest:expectedBuild,rows:receipt.train.rows+receipt.dev.rows,sourceWithdrawalDenied:true,oldPortRestorationDenied:true})+'\n');
  }else{
    const receipt=exportMessages({source,output,profile,pythonPath:python,exportId:'synthetic-s4-messages',receiverMaxSequenceTokens:2048});
    assert.equal(receipt.train.rows+receipt.dev.rows,16);assert.equal(f.sends,sends);
    const saved=f.persist(),savedReceipt=join(f.base,'messages-interop-receipt.json');writeFileSync(savedReceipt,canonical(receipt),{flag:'wx'});
    source.close();handles.forEach(h=>h.close());f.store.close();
    const cold=spawnSync(process.execPath,[fileURLToPath(import.meta.url),'cold',sourceRoot,expectedBuild,saved,savedReceipt],{encoding:'utf8',timeout:120000,maxBuffer:1048576,windowsHide:true});
    let proof;
    try{
      assert.equal(cold.status,0,'fresh-process synthetic cold verification failed; no success receipt');
      proof=JSON.parse(cold.stdout);assert.equal(proof.result,'PASS');assert.equal(proof.phase,'cold');assert.equal(proof.rows,16);
    }catch(error){
      // Preserve this synthetic child's output in new files, without replacing
      // previous evidence or masking the primary failure if diagnostics fail.
      try{const diagnosticRoot=mkdtempSync(join(f.base,'messages-cold-failure-'));writeFileSync(join(diagnosticRoot,'stdout.log'),cold.stdout??'',{flag:'wx'});writeFileSync(join(diagnosticRoot,'stderr.log'),cold.stderr??'',{flag:'wx'});}catch{/* Keep the original assertion/parse failure. */}
      throw error;
    }
    assert.equal(checkSourceClosure(),expectedBuild);
    process.stdout.write(canonical({result:'PASS',expectedHostVerifiedHead:expectedHead,sourceClosureDigest:expectedBuild,mainWeakMapDenied:true,unregisteredDenied:true,metadataOnlyDenied:true,wrongPinDenied:true,cold:proof,eligible:receipt.eligible,excluded:receipt.excluded,train:receipt.train,dev:receipt.dev,actualTrainerParity:'NOT_RUN',trainingReady:false})+'\n');
  }
}finally{source?.close();handles.forEach(h=>h.close());f.store.close();}
