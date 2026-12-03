import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { captureRawImageContent, summarizeRawImageMessages, RAW_IMAGE_INPUT_PROFILE, RAW_IMAGE_LIMITS } from '../src/raw-image-content.ts';
import { createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation, resolveRawTextHttpConfig, serializeRawTextRequest } from '../src/raw-text-http.ts';
import type { RawTextContentPart, RawTextHttpConfig, RawTextMessage } from '../src/raw-text-http.ts';

// Synthetic JPEG frame/scan headers test codec/transport only, not processor pixel decoding.
function jpeg(width = 384, height = 216, bytes = 32):string {
  const padding = Buffer.alloc(bytes - 32, 0x23), app = Buffer.alloc(4);
  app.writeUInt16BE(0xffe2); app.writeUInt16BE(padding.length + 2,2);
  const frame = Buffer.from([255,192,0,11,8,height >> 8,height & 255,width >> 8,width & 255,1,1,17,0]);
  return 'data:image/jpeg;base64,' + Buffer.concat([Buffer.from([255,216]),app,padding,frame,
    Buffer.from([255,218,0,8,1,1,0,0,63,0,63,255,217])]).toString('base64');
}
function parts(text = 'Synthetic shapes.', bytes = 32):RawTextContentPart[] {
  return [{ type:'text', text }, { type:'image_url', image_url:{ url:jpeg(384,216,bytes) } },
    { type:'image_url', image_url:{ url:jpeg(448,448,bytes) } }];
}
const config:RawTextHttpConfig = { endpoint:'http://127.0.0.1:1/v1/chat/completions', model:'fixture/model', protocol:'openai-chat-completions' };
const recipe = { kind:'nemotron-3.5-vllm-text-v1' as const, thinking:'high' as const, temperature:0.6, topP:0.95 };
const digest = (s:string) => createHash('sha256').update(s,'utf8').digest('hex');
const reply = () => new Response(JSON.stringify({ model:'fixture/model', choices:[{ index:0, finish_reason:'stop', message:{ role:'assistant', content:'Synthetic final.' } }] }),
  { status:200, headers:{ 'content-type':'application/json' } });
const input = (messages:readonly RawTextMessage[]) => ({ requestId:'fixture/image-pair', messages, signal:new AbortController().signal, validateBeforeSend:() => true });

test('two-JPEG codec captures owned parts and produces only ordered pixel-free metadata', () => {
  const original = parts(), captured = captureRawImageContent(original);
  assert.notEqual(captured,original); assert(Object.isFrozen(captured)); assert(Object.isFrozen(captured[2]));
  original[0] = { type:'text', text:'changed' }; original[1] = { type:'image_url', image_url:{ url:'file:///not-read' } };
  const summary = summarizeRawImageMessages([{ role:'system', content:'Context.' }, { role:'user', content:captured }])!;
  assert.equal(summary.profile,RAW_IMAGE_INPUT_PROFILE); assert(Object.isFrozen(summary.images));
  assert.deepEqual(summary.images.map(({role,bytes,width,height}) => ({role,bytes,width,height})), [
    { role:'coarse',bytes:32,width:384,height:216 }, { role:'detail',bytes:32,width:448,height:448 }]);
  assert.equal(summary.images[0]!.sha256,createHash('sha256').update(Buffer.from(jpeg().split(',')[1]!,'base64')).digest('hex'));
  assert.equal(JSON.stringify(summary).includes('base64'),false); assert.equal(JSON.stringify(summary).includes('Synthetic'),false);
  assert.equal(summarizeRawImageMessages([{ role:'user', content:'text only' }]),null);
});

test('closed codec rejects roles, extra parts, URL alternatives and hostile accessors without invoking them', () => {
  let touched = 0;
  const trap = () => { touched++; throw new Error('private'); };
  const bad:unknown[] = [[], parts().slice(0,2), [...parts(),{ type:'text',text:'extra' }],
    Object.assign(parts(),{ extra:true }), new Proxy(parts(),{ get:trap }),
    [{ type:'text',text:'ok',extra:true },...parts().slice(1)],
    [{ type:'text',text:'ok' },{ type:'image_url',image_url:{ url:'https://example.com/a.jpg' } },parts()[2]],
    [Object.defineProperty({ type:'text' },'text',{ enumerable:true,get:trap }),...parts().slice(1)]];
  for (const value of bad) assert.throws(() => captureRawImageContent(value),/RAW_IMAGE_/);
  for (const messages of [[{ role:'system',content:parts() }], [{ role:'user',content:parts() },{ role:'user',content:parts() }],
    [{ role:'assistant',content:'wrong role' }]]) assert.throws(() => summarizeRawImageMessages(messages),/RAW_IMAGE_/);
  assert.equal(touched,0);
});

test('JPEG pair charges decoded bytes, rejects noncanonical data and stays at the frozen 80000-byte ceiling', () => {
  const exact = parts('boundary',40000);
  assert.equal(summarizeRawImageMessages([{ role:'user',content:exact }])!.images.reduce((n,x) => n+x.bytes,0),80000);
  assert.throws(() => captureRawImageContent(parts('over',40001)),/RAW_IMAGE_LIMIT/);
  const bad = [jpeg().replace('jpeg','png'),jpeg()+'\n',jpeg().replace('base64,','base64, '),'data:image/jpeg;base64,AAAA'];
  for (const url of bad) assert.throws(() => captureRawImageContent([parts()[0],{ type:'image_url',image_url:{url} },parts()[2]]),/RAW_IMAGE_JPEG/);
});

test('text-only config and wire retain original shape, byte order and original limit even with image opt-in', () => {
  const messages:RawTextMessage[] = [{ role:'user',content:'Synthetic input.' }];
  const expected = '{"model":"fixture/model","stream":false,"max_tokens":17,"messages":[{"role":"user","content":"Synthetic input."}]}';
  assert.equal(serializeRawTextRequest({ model:config.model,messages,maxTokens:17 }),expected);
  assert.equal(serializeRawTextRequest({ model:config.model,messages,maxTokens:17,imageInputProfile:RAW_IMAGE_INPUT_PROFILE }),expected);
  assert(!Object.hasOwn(resolveRawTextHttpConfig(config),'imageInputProfile'));
  assert.throws(() => resolveRawTextHttpConfig({ ...config,maxRequestBytes:131073 }),/RAW_TEXT_LIMIT/);
  for (const option of [{}, { imageInputProfile:RAW_IMAGE_INPUT_PROFILE }]) assert.throws(() => serializeRawTextRequest({
    model:config.model,messages:[{ role:'user',content:'a'.repeat(131072) }],maxTokens:17,...option }),/RAW_TEXT_REQUEST_TOO_LARGE/);
});

test('opt-in actual pair has the larger request ceiling; omitted opt-in and excessive total messages do not', () => {
  const messages:RawTextMessage[] = [{ role:'user',content:parts('a'.repeat(40000),40000) }];
  assert.throws(() => serializeRawTextRequest({ model:config.model,messages,maxTokens:17 }),/RAW_TEXT_STRING/);
  const body = serializeRawTextRequest({ model:config.model,messages,maxTokens:17,imageInputProfile:RAW_IMAGE_INPUT_PROFILE });
  assert(Buffer.byteLength(body)>131072 && Buffer.byteLength(body)<=RAW_IMAGE_LIMITS.requestBytes);
  assert.deepEqual(JSON.parse(body).messages,messages); assert(!Object.hasOwn(JSON.parse(body),'imageInputProfile'));
  assert.throws(() => serializeRawTextRequest({ model:config.model,messages:[...messages,{ role:'user',content:'b'.repeat(120000) }],
    maxTokens:17,imageInputProfile:RAW_IMAGE_INPUT_PROFILE }),/RAW_TEXT_REQUEST_TOO_LARGE/);
});

test('actual image request diagnostics exclude body while binding exact bytes and effective recipe; following text call is unchanged', async () => {
  const sent:string[] = [], mutable = parts();
  const handle = createRawTextHttpPortWithDiagnostics({ ...config,requestRecipe:recipe,imageInputProfile:RAW_IMAGE_INPUT_PROFILE },
    { fetch:async (_url,init) => { sent.push(init!.body as string); return reply(); } });
  const request = handle.port.generate({ ...input([{ role:'user',content:mutable }]), effort:{ maxTokens:128,thinking:'off' },
    validateBeforeSend:() => { mutable[1] = { type:'image_url',image_url:{url:'file:///mutated'} }; return true; } });
  assert.equal(await request,'Synthetic final.');
  const observation = readRawTextRequestObservation(handle.port,request)!;
  assert.equal(observation.actualBodyUtf8,null); assert.equal(observation.actualBodyUtf8Sha256,digest(sent[0]!));
  assert.equal(observation.actualBodyUtf8Bytes,Buffer.byteLength(sent[0]!)); assert.equal(observation.actualMaxTokens,128);
  assert.deepEqual(observation.actualRequestRecipe,{ model:config.model,stream:false,maxTokens:128,requestRecipe:{...recipe,thinking:'off'} });
  assert.equal(observation.imageInput!.images.length,2); assert.equal(observation.postInvocationCount,1); assert.equal(observation.settlement,'OBSERVED');
  assert.equal(JSON.stringify(observation).includes('data:image'),false); assert.equal(JSON.stringify(observation).includes('Synthetic shapes'),false);
  assert.deepEqual(JSON.parse(sent[0]!).messages,[{ role:'user',content:parts() }]);
  const next = handle.port.generate(input([{ role:'user',content:'next, no image' }])); await next;
  const legacy = readRawTextRequestObservation(handle.port,next)!;
  assert.equal(legacy.actualBodyUtf8,sent[1]); assert(!Object.hasOwn(legacy,'imageInput')); assert(!Object.hasOwn(legacy,'actualRequestRecipe'));
  assert.equal(sent.length,2);
});

test('image shape rejection and original send gate never invoke transport or retry', async () => {
  let fetched = 0;
  const handle = createRawTextHttpPortWithDiagnostics({ ...config,imageInputProfile:RAW_IMAGE_INPUT_PROFILE },
    { fetch:async () => { fetched++; return reply(); } });
  await assert.rejects(handle.port.generate(input([{ role:'system',content:parts() }])),/RAW_IMAGE_SHAPE/);
  const request = handle.port.generate({ ...input([{ role:'user',content:parts() }]),validateBeforeSend:() => false });
  await assert.rejects(request,/RAW_TEXT_SEND_DENIED/);
  assert.equal(readRawTextRequestObservation(handle.port,request)!.sendGate,'REJECTED'); assert.equal(fetched,0);
  for (const profile of [undefined,null,'other']) assert.throws(() => resolveRawTextHttpConfig({ ...config,imageInputProfile:profile } as RawTextHttpConfig),/RAW_IMAGE_PROFILE/);
});
