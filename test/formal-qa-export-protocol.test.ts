import test from 'node:test';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import { resolve } from 'node:path';
import { exportMessages,verifyMessagesExport } from '../src/corpus-messages-export.ts';
import { formalMessagesCapability } from '../src/corpus-messages-host-adapter.ts';
import { MESSAGES_TOKENIZER_POLICY } from '../src/corpus-messages-tokenizer.ts';
import { canonical,hash } from '../src/wf1-json.ts';
import type { ArtifactPort } from '../src/wf1-storage.ts';
const formal={version:'MessagesLiveSource/0.2',boundary:'PINNED_FORMAL_ARCHIVE',scopeDigest:hash('synthetic-scope'),descriptorDigest:hash('synthetic-descriptor'),indexDigest:hash('synthetic-index'),assemblyDigest:hash('synthetic-assembly'),provenanceDigest:hash('synthetic-provenance')};
const profile={...MESSAGES_TOKENIZER_POLICY,assetRoot:resolve('SYNTHETIC-NOT-OPENED'),runtime:{python:'3.12.1',tokenizers:'0.22.0',jinja2:'3.1.6',markupsafe:'3.0.3'}};
function storage(){const objects=new Map<string,Buffer>();const output:ArtifactPort={put(kind,value){const bytes=Buffer.from(value),ref={id:randomUUID(),kind,partition:'train' as const,bytes:bytes.length,digest:hash(bytes)};objects.set(ref.id,bytes);return ref;},read(ref){return objects.get(ref.id)!;}};return {objects,output};}
function source(){let reads=0;return {get binding(){return ++reads<=2?{version:'MessagesLiveSource/0.1'}:formal;},check(){},eligibleMetadata(){return [];},readEligible(){throw new Error('No rows');},close(){}};}
const options={profile,pythonPath:'SYNTHETIC-NOT-EXECUTED',exportId:'synthetic-version-probe',receiverMaxSequenceTokens:2048 as const};
test('a legacy binding getter cannot promote an unregistered object into formal export',()=>{
 const forged=source(),{output}=storage();assert.throws(()=>formalMessagesCapability(forged),{code:'CME_FORMAL_CAPABILITY'});assert.throws(()=>exportMessages({...options,source:forged as any,output}),{code:'CME_EXPORT_BINDING'});
});
test('cold verification cannot choose legacy admission then switch to a forged formal receipt',()=>{
 const {output,objects}=storage(),legacy={binding:{version:'MessagesLiveSource/0.1'},check(){},eligibleMetadata(){return [];},readEligible(){throw new Error('No rows');},close(){}};
 const r=exportMessages({...options,source:legacy as any,output}),manifest=JSON.parse(output.read(r.manifestRef).toString());manifest.version='CorpusMessagesExport/0.2';manifest.sourceBinding=formal;manifest.sourceBindingDigest=hash(canonical(formal));const bytes=Buffer.from(canonical(manifest));objects.set(r.manifestRef.id,bytes);
 const receipt={...r,version:'CorpusMessagesExportReceipt/0.2' as const,manifestDigest:hash(bytes),sourceBindingDigest:manifest.sourceBindingDigest};assert.throws(()=>verifyMessagesExport({...options,source:source() as any,output,receipt}),{code:'CME_EXPORT_BINDING'});
});
test('binding drift during an output callback leaves no promoted receipt or manifest',()=>{
 const {output,objects}=storage();let binding:any={version:'MessagesLiveSource/0.1'};const legacy={get binding(){return binding;},check(){},eligibleMetadata(){return [];},readEligible(){throw new Error('No rows');},close(){}};
 const port={read:output.read,put:(kind:string,bytes:string|Uint8Array)=>{const ref=output.put(kind,bytes);binding=formal;return ref;}};
 assert.throws(()=>exportMessages({...options,source:legacy as any,output:port}),{code:'CME_EXPORT_BINDING'});assert.equal(objects.size,1);assert.equal(JSON.parse([...objects.values()][0]!.toString()).version,'CorpusMessagesExport/0.1');
});
