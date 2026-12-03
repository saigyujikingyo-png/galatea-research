import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { syncBuiltinESMExports } from 'node:module';
import { archiveSetFixture } from './formal-archive-set-fixture.mjs';
import { formalMetadataCapability,formalBodyCapability } from '../src/formal-qa-archive.ts';

// Inject transitions at the actual encrypted read, not at a chosen number of
// guard calls: implementations may remove redundant checks but cannot miss this.
test('cold readers reject revocation during the actual metadata or body artifact read and stay closed',async()=>{
 const f=await archiveSetFixture(1),original=fs.readFileSync;
 try{for(const kind of ['metadata','body']){
  const s=f.open(),member=f.members[0],reader=kind==='metadata'?s.inputs[0].metadata:s.inputs[0].body,cap=kind==='metadata'?formalMetadataCapability(reader):formalBodyCapability(reader),caseKey=formalMetadataCapability(s.inputs[0].metadata).read().index.rows[0].caseKey,admission=kind==='metadata'?member.metadataAdmission:member.bodyAdmission,root=member[kind].runtimeRoot;let fired=false;
  fs.readFileSync=function(...args){const bytes=original.apply(this,args);if(!fired&&typeof args[0]==='string'&&path.dirname(args[0])===root&&args[0].endsWith('.bin')){fired=true;admission.grants[0].readAllowed=false;}return bytes;};syncBuiltinESMExports();
  try{assert.throws(()=>kind==='metadata'?cap.read():cap.read(caseKey));assert.equal(fired,true);admission.grants[0].readAllowed=true;assert.throws(()=>reader.check(),{code:'FQA_ARCHIVE_CLOSED'});}finally{fs.readFileSync=original;syncBuiltinESMExports();admission.grants[0].readAllowed=true;s.close();}
 }}finally{fs.readFileSync=original;syncBuiltinESMExports();f.close();}
});

test('cold collection does not reuse a prior source-build authorization after a successful read',async()=>{
 const f=await archiveSetFixture(1),original=fs.readFileSync;
 try{const s=f.open(),row=s.source.eligibleMetadata()[0];s.source.readEligible(row.rowKey);let fired=false;const source=new URL('../src/formal-qa-archive.ts',import.meta.url).href;
  fs.readFileSync=function(...args){const bytes=original.apply(this,args);if(!fired&&args[0] instanceof URL&&args[0].href===source){fired=true;return Buffer.concat([bytes,Buffer.from('\n// synthetic readback change')]);}return bytes;};syncBuiltinESMExports();
  try{assert.throws(()=>s.source.readEligible(row.rowKey),{code:'FQA_READER_CHANGED'});assert.equal(fired,true);}finally{fs.readFileSync=original;syncBuiltinESMExports();}
  assert.throws(()=>s.source.check(),{code:'CME_CLOSED'});
 }finally{fs.readFileSync=original;syncBuiltinESMExports();f.close();}
});
