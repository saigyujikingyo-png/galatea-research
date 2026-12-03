import assert from 'node:assert/strict';
import test from 'node:test';
import { composeCycleContext } from '../src/cognitive-cycle-context.ts';
import type { CycleContextInput, CycleContextOptions } from '../src/cognitive-cycle-context.ts';
import { RAW_IMAGE_INPUT_PROFILE, captureRawImageContent, summarizeRawImageMessages } from '../src/raw-image-content.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import { createPersistentExactCounter, readExactImageTokenization } from '../src/cp1-token-counter.ts';

const input: CycleContextInput = { identity: { english: 'Synthetic identity.', citations: [] }, currentInput: null,
  history: [], think: null, memory: [], openItems: [], body: null };
function pair(bytes = 33) {
  const head = Buffer.from([255,216,255,226,0,2,255,192,0,11,8,0,1,0,1,1,1,17,0,255,218,0,8,1,1,0,0,63,0,63]);
  const url = 'data:image/jpeg;base64,' + Buffer.concat([head, Buffer.alloc(Math.max(0, bytes-head.length-2)), Buffer.from([255,217])]).toString('base64');
  return [{type:'text', text:'Synthetic pair, not decoded pixels.'}, {type:'image_url',image_url:{url}}, {type:'image_url',image_url:{url}}];
}
function settings(protocolMessages: readonly RawTextMessage[], countMessages: CycleContextOptions['countMessages']): CycleContextOptions {
  return { strategy:'structured',maxInputTokens:1000,maxMessageBytes:260000,tokenizerId:'synthetic-exact-envelope',protocolMessages,countMessages };
}
const grammar: RawTextMessage = {role:'system',content:'Synthetic grammar.'};

test('ordinary text context remains byte exact, including its original empty-history counter calls',()=>{
  const calls:string[]=[], options=settings([grammar],messages=>{calls.push(JSON.stringify(messages));return 10;});
  const a=composeCycleContext(input,options);assert.equal(a.status,'available');
  const b=composeCycleContext(input,{...options,imageInputProfile:RAW_IMAGE_INPUT_PROFILE});assert.deepEqual(b,a);
  assert.equal(calls.length,8);assert.equal(calls[1],JSON.stringify([{role:'user',content:'{"history":[]}'}]));
  assert.equal(calls[3],calls[1]);
});

test('both images are mandatory before every measured envelope and detached before any counter callback',()=>{
  const original=pair(), content=captureRawImageContent(original);
  const saved:RawTextMessage[][]=[];
  const options=settings([grammar,{role:'user',content}],messages=>{
    saved.push([...messages]); original[0]!.text='caller changed';
    assert.equal(summarizeRawImageMessages(messages)?.images.length,2);return 17;
  });
  const result=composeCycleContext(input,{...options,imageInputProfile:RAW_IMAGE_INPUT_PROFILE});
  assert.equal(result.status,'available');if(result.status!=='available')return;
  assert.equal(result.tokenUsage.inputTokens,17);assert.equal(result.tokenUsage.historyTokens,0);
  assert.equal(saved.length,2);assert.deepEqual(saved[0],result.messages);assert.deepEqual(saved[1],result.messages);
  assert.equal(typeof result.messages[1]!.content,'object');assert.equal(Object.isFrozen(result.messages[1]!.content),true);
  assert.equal(JSON.stringify(result.messages).includes('caller changed'),false);
});

test('image-only byte allowance admits an actual pair beyond the legacy ceiling; text never gains that allowance',()=>{
  const protocol:RawTextMessage[]=[grammar,{role:'user',content:'x'.repeat(35000)},{role:'user',content:captureRawImageContent(pair(40000))}];
  const options=settings(protocol,()=>23);
  const yes=composeCycleContext(input,{...options,imageInputProfile:RAW_IMAGE_INPUT_PROFILE});assert.equal(yes.status,'available');
  if(yes.status==='available'){assert(yes.tokenUsage.requestBytes>131072);assert(yes.tokenUsage.requestBytes<262144);}
  assert.deepEqual(composeCycleContext(input,options),{status:'unavailable',reason:'INVALID_INPUT'});
  const text=composeCycleContext(input,{...settings([grammar,{role:'user',content:'x'.repeat(129000)}],()=>23),imageInputProfile:RAW_IMAGE_INPUT_PROFILE});
  assert.equal(text.status,'unavailable');
});

test('required image tokens and bytes cannot be trimmed to pass; malformed pairs are rejected before counting',()=>{
  const protocol:RawTextMessage[]=[grammar,{role:'user',content:captureRawImageContent(pair())}];
  for(const extra of [{maxInputTokens:16},{maxMessageBytes:64}]){
    const result=composeCycleContext(input,{...settings(protocol,()=>17),imageInputProfile:RAW_IMAGE_INPUT_PROFILE,...extra});
    assert.deepEqual(result,{status:'unavailable',reason:'REQUIRED_CONTEXT_EXCEEDS_BUDGET'});
  }
  let count=0;
  for(const invalid of [[grammar,{role:'system',content:pair()}],[grammar,{role:'user',content:pair().slice(0,2)}],
    [grammar,{role:'user',content:pair()},{role:'user',content:pair()}]]){
    const result=composeCycleContext(input,{...settings(invalid as readonly RawTextMessage[],()=>{count++;return 1;}),imageInputProfile:RAW_IMAGE_INPUT_PROFILE});
    assert.deepEqual(result,{status:'unavailable',reason:'INVALID_INPUT'});
  }
  assert.equal(count,0);
});

test('image-tokenizer provenance is read-only original function identity; copied wrappers cannot claim it',async()=>{
  const config={pythonPath:'unused-no-worker',assetRoot:'unused-no-assets',runtime:{python:'3.12.14',tokenizers:'unused',jinja2:'unused',markupsafe:'unused'}};
  const image={endpoint:'http://127.0.0.1:1/tokenize',model:'synthetic',maxModelLen:16384 as const,timeoutMs:1000};
  const counter=createPersistentExactCounter(config,'medium',{imageTokenization:image}),plain=createPersistentExactCounter(config,'off');
  try{image.model='changed';const proof=readExactImageTokenization(counter.countMessages);
    assert.deepEqual(proof,{endpoint:'http://127.0.0.1:1/tokenize',model:'synthetic',maxModelLen:16384,thinking:'medium'});
    assert(Object.isFrozen(proof));assert.equal(readExactImageTokenization(plain.countMessages),null);
    assert.equal(readExactImageTokenization(messages=>counter.countMessages(messages)),null);assert.equal(counter.missAttempts(),0);
  }finally{await counter.close();await plain.close();}
});
