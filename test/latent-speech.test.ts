import assert from 'node:assert/strict';
import test from 'node:test';
import {createLatentSpeechDecoder} from '../src/latent-speech.ts';
const speak=[3,0,0,.1,-.2,.1,.3,2,0,0];
test('spoken words are immutable and control syntax cannot become their first token',()=>{
  const frames:unknown[]=[];
  const d=createLatentSpeechDecoder(f=>frames.push(f));
  d.push({kind:'readout',values:speak});d.push({kind:'clause',text:'不是107。'});d.push({kind:'tail',text:'我说的是陆琪。'});
  assert.equal(d.finish('不是107。我说的是陆琪。'),'不是107。我说的是陆琪。');assert.equal(frames.length,2);
  for(const text of ['<think>','{"say":"嗯"}','[点头]','。先说','\u0000先说']){
    const s=createLatentSpeechDecoder(()=>assert.fail('invalid word escaped'));s.push({kind:'readout',values:speak});
    assert.throws(()=>s.push({kind:'clause',text}));
  }
});
test('a quiet or sidecar intent does not leak a public lexical sequence',()=>{
  const result:string[]=[];
  const d=createLatentSpeechDecoder(f=>result.push(f.kind));
  d.push({kind:'readout',values:[2,0,0,0,0,0,0,0,3,0]});
  assert.deepEqual(result,[]);d.push({kind:'sidecar',proposal:{kind:'recall',value:'上次提到的钥匙'}});
  assert.deepEqual(result,['latent']);assert.equal(d.finish(''),'');
  const s=createLatentSpeechDecoder(()=>{});
  s.push({kind:'readout',values:[0,2,0,0,0,0,0,1,0,0]});
  assert.throws(()=>s.push({kind:'clause',text:'我来回答'}));
  assert.throws(()=>s.finish(''));
});
