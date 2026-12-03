import assert from 'node:assert/strict';
import { X509Certificate } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:https';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { Duplex } from 'node:stream';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createSecureContext } from 'node:tls';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createTier1Driver } from '../src/tier1-text-driver.ts';
import type { Tier1Plan, Tier1Receipt } from '../src/tier1-text-driver.ts';
import { createTier1GenerationTlsFetch } from '../src/tier1-generation-tls.ts';
import { fixture, hash, envelope, SOURCE_ROOT } from './fixtures/tier1-text-driver-fixture.ts';
import { admission, until } from './fixtures/text-instance-launcher-child.ts';
import { TLS_A, TLS_B, TLS_EXPIRED, TLS_SAME_KEY } from './fixtures/tier1-generation-tls-material.ts';

type Material = { key:string; certificate:string; serverName:string; token:string };
async function native(t:TestContext, material:Material = TLS_A,
  handle:(request:IncomingMessage,response:ServerResponse) => void = (_request,response) => {
    response.writeHead(200,{ 'content-type':'application/json' }); response.end(envelope());
  }, port = 0, handshake?:() => Promise<void>) {
  const sockets = new Set<Duplex>();
  const stats = { connections:0,closed:0,applicationBytes:0,posts:0,authorizedPosts:0,sni:'' };
  const context = createSecureContext({ key:material.key,cert:material.certificate });
  const server = createServer({ key:material.key,cert:material.certificate,
    SNICallback:(name,callback) => {
      stats.sni = name;
      if (handshake) void handshake().then(() => callback(null,context),() => callback(new Error('SYNTHETIC_HANDSHAKE')));
      else callback(null,context);
    },
  },(request,response) => {
    stats.posts++;
    if (request.headers.authorization === 'Bearer ' + TLS_A.token) stats.authorizedPosts++;
    handle(request,response);
  });
  server.on('tlsClientError',() => { /* expected native rejection, no raw errors */ });
  server.on('connection',socket => {
    stats.connections++; sockets.add(socket); socket.once('close',() => { stats.closed++; sockets.delete(socket); });
  });
  server.on('secureConnection',socket => { socket.on('data',(chunk:Buffer) => { stats.applicationBytes += chunk.length; }); });
  await new Promise<void>(resolve => server.listen(port,'127.0.0.1',resolve));
  const close = async ():Promise<void> => {
    for (const socket of sockets) socket.destroy();
    if (server.listening) await new Promise<void>(resolve => server.close(() => resolve()));
  };
  t.after(close);
  return { stats,port:(server.address() as AddressInfo).port,close };
}
function planFor(plan:Tier1Plan, port:number):Tier1Plan {
  return { ...plan,model:{ ...plan.model,endpoint:'https://127.0.0.1:' + port + '/v1/chat/completions' } };
}
function consumed(report:Tier1Receipt):void {
  assert.equal(report.counts.fetchDelegationsN,1); assert.equal(report.counts.S,1);
  assert.equal(report.counts.considerCalls,1); assert.equal(report.callsConsumed.after,1);
  assert.equal(report.durableReservedForRequest,'UNKNOWN'); assert.equal(report.counts.offers,0);
  assert.equal(report.raw?.settled,true); assert.equal(report.after?.live.actualPending,false);
  assert(!JSON.stringify(report).includes(TLS_A.token)); assert(!JSON.stringify(report).includes(TLS_B.token));
}

test('Tier1 generation TLS new native transport: one authenticated ENTER or REST and clean original EOF',async t => {
  for (const choice of ['ENTER','REST']) await t.test(choice,async t => {
    const f = await fixture(); let body:Record<string,unknown>|undefined;
    const server = await native(t,TLS_A,async (request,response) => {
      const chunks:Buffer[] = []; for await (const chunk of request) chunks.push(Buffer.from(chunk));
      body = JSON.parse(Buffer.concat(chunks).toString()) as Record<string,unknown>;
      response.writeHead(200,{ 'content-type':'application/json' }); response.end(envelope(choice));
    });
    const driver = createTier1Driver(f.input(planFor(f.plan,server.port)),{ memory:admission() });
    const original = driver.start(); assert.equal(driver.start(),original);
    const report = await original; consumed(report);
    assert.equal(report.verdict,'PASS'); assert.equal(report.hostTerminal?.choice,choice);
    assert.equal(report.raw?.eofObserved,true); assert.equal(report.raw?.cancelState,'NOT_REQUESTED');
    assert.equal(report.after?.state,'CLOSED'); assert.equal(server.stats.connections,1);
    assert.equal(server.stats.posts,1); assert.equal(server.stats.authorizedPosts,1);
    assert.equal(server.stats.sni,TLS_A.serverName); assert(server.stats.applicationBytes > 0);
    assert.equal(body?.stream,false); assert.equal(body?.max_tokens,256);
    assert.deepEqual(body?.chat_template_kwargs,{ enable_thinking:false,medium_effort:false });
    assert.equal(driver.start(),original); assert.equal(server.stats.posts,1);
  });
});

test('Tier1 generation TLS same-port replacement refuses generation B and same-key different leaf before application data',async t => {
  for (const material of [TLS_B,TLS_SAME_KEY]) await t.test(material === TLS_B ? 'different generation' : 'same key new leaf',async t => {
    const f = await fixture(), initial = await native(t), port = initial.port;
    const p = planFor(f.plan,port); await initial.close();
    const replacement = await native(t,material,undefined,port);
    const driver = createTier1Driver(f.input(p),{ memory:admission() });
    const original = driver.start(), report = await original; consumed(report);
    assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.notEqual(report.verdict,'PASS');
    assert.equal(report.raw?.failureStage,'FETCH'); assert.equal(report.raw?.fetchStarted,true);
    assert.equal(replacement.stats.connections,1); assert.equal(replacement.stats.posts,0);
    assert.equal(replacement.stats.applicationBytes,0); assert.equal(driver.start(),original);
  });
});

test('Tier1 generation TLS binding rejects missing/multiple/name/expiry/pin/token inputs before any connection',async t => {
  for (const fault of ['MISSING_TLS','MULTIPLE_CERTS','NAME','EXPIRED','PIN','TOKEN_HASH','TOKEN_NEWLINE','PLAINTEXT']) {
    await t.test(fault,async t => {
      const f = await fixture(), server = await native(t); let p = planFor(f.plan,server.port);
      if (fault === 'MISSING_TLS') {
        const { generationTls:_tls,...model } = p.model; p = { ...p,model } as Tier1Plan;
      } else if (fault === 'MULTIPLE_CERTS') writeFileSync(p.model.generationTls.certificatePath,TLS_A.certificate+TLS_B.certificate);
      else if (fault === 'NAME') p = { ...p,model:{ ...p.model,generationTls:{ ...p.model.generationTls,serverName:TLS_B.serverName } } };
      else if (fault === 'EXPIRED') {
        writeFileSync(p.model.generationTls.certificatePath,TLS_EXPIRED.certificate);
        p = { ...p,model:{ ...p.model,generationTls:{ ...p.model.generationTls,certificateSha256:hash(new X509Certificate(TLS_EXPIRED.certificate).raw) } } };
      } else if (fault === 'PIN') p = { ...p,model:{ ...p.model,generationTls:{ ...p.model.generationTls,certificateSha256:'0'.repeat(64) } } };
      else if (fault === 'TOKEN_HASH') p = { ...p,model:{ ...p.model,generationTls:{ ...p.model.generationTls,tokenSha256:hash(TLS_B.token) } } };
      else if (fault === 'PLAINTEXT') p = { ...p,model:{ ...p.model,endpoint:p.model.endpoint.replace('https:','http:') } };
      const input = f.input(p);
      const report = await createTier1Driver(fault === 'TOKEN_NEWLINE'
        ? { ...input,material:{ ...input.material,apiKey:TLS_A.token+'\n' } } : input,{ memory:admission() }).start();
      assert.equal(report.verdict,'NOT_RUN'); assert.equal(report.counts.G,0); assert.equal(report.counts.fetchDelegationsN,0);
      assert.equal(server.stats.connections,0); assert.equal(server.stats.posts,0);
    });
  }
});

test('Tier1 generation TLS correct local token hash but server 401 is consumed nonacceptance',async t => {
  const f = await fixture(), server = await native(t,TLS_A,(request,response) => {
    response.writeHead(request.headers.authorization === 'Bearer '+TLS_A.token ? 200 : 401,{ 'content-type':'application/json' });
    response.end('{}');
  });
  const p = planFor(f.plan,server.port);
  const input = f.input({ ...p,model:{ ...p.model,generationTls:{ ...p.model.generationTls,tokenSha256:hash(TLS_B.token) } } });
  const driver = createTier1Driver({ ...input,material:{ ...input.material,apiKey:TLS_B.token } },{ memory:admission() });
  const original = driver.start(), report = await original; consumed(report);
  assert.notEqual(report.verdict,'PASS'); assert.equal(report.raw?.httpStatus,401);
  assert.equal(server.stats.posts,1); assert.equal(server.stats.authorizedPosts,0); assert.equal(driver.start(),original);
});

test('Tier1 generation TLS never follows 307/308 or delegates a second POST',async t => {
  for (const status of [307,308]) await t.test(String(status),async t => {
    const target = await native(t), source = await native(t,TLS_A,(_request,response) => {
      response.writeHead(status,{ location:'https://127.0.0.1:'+target.port+'/v1/chat/completions' }); response.end();
    });
    const f = await fixture(), driver = createTier1Driver(f.input(planFor(f.plan,source.port)),{ memory:admission() });
    const report = await driver.start(); consumed(report);
    assert.notEqual(report.verdict,'PASS'); assert.equal(report.raw?.httpStatus,status);
    assert.equal(source.stats.posts,1); assert.equal(target.stats.connections,0); assert.equal(target.stats.posts,0);
  });
});

test('Tier1 generation TLS handshake stop/owner expiry/final fence reject after delegation and before HTTP',async t => {
  for (const fault of ['STOP','EVIDENCE_EXPIRED','FINAL_FENCE']) await t.test(fault,async t => {
    const f = await fixture(); let release!:() => void, waiting = false, wall = Date.now();
    const gate = new Promise<void>(resolve => { release = resolve; });
    const server = await native(t,TLS_A,undefined,0,() => { waiting = true; return gate; });
    const driver = createTier1Driver(f.input(planFor(f.plan,server.port)),{ memory:admission(),wall:() => wall });
    const original = driver.start(); await until(() => waiting);
    if (fault === 'STOP') driver.stop();
    else if (fault === 'EVIDENCE_EXPIRED') wall = f.evidence.expiresAtMs;
    else writeFileSync(f.evidence.generationFence.path,'SYNTHETIC REVOKED DURING TLS HANDSHAKE');
    release();
    const report = await original; consumed(report);
    assert.notEqual(report.verdict,'PASS'); assert.equal(report.hostTerminal?.kind,'UNKNOWN');
    assert.equal(server.stats.applicationBytes,0); assert.equal(server.stats.posts,0);
  });
});

test('Tier1 generation TLS complete POST then disconnect preserves UNKNOWN and consumed budget',async t => {
  let complete = false;
  const server = await native(t,TLS_A,async (request,response) => {
    for await (const _chunk of request) { /* consume the entire original request */ }
    complete = request.complete; response.destroy();
  });
  const f = await fixture(), driver = createTier1Driver(f.input(planFor(f.plan,server.port)),{ memory:admission() });
  const original = driver.start(), report = await original; consumed(report);
  assert(complete); assert.equal(server.stats.posts,1); assert(server.stats.applicationBytes > 0);
  assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.equal(report.verdict,'INCONCLUSIVE'); assert.equal(driver.start(),original);
});

test('Tier1 generation TLS body cancellation awaits original settlement and rejects late bytes',async t => {
  let late:ServerResponse|undefined;
  const server = await native(t,TLS_A,(_request,response) => {
    late = response; response.writeHead(200,{ 'content-type':'application/json' }); response.write('{"choices":[');
  });
  const f = await fixture(), driver = createTier1Driver(f.input(planFor(f.plan,server.port)),{ memory:admission() });
  const original = driver.start(); await until(() => driver.snapshot().raw?.stage === 'READ');
  assert.equal(driver.snapshot().raw?.settled,false); assert.equal(driver.snapshot().after?.live.actualPending,true);
  driver.stop(); late!.end(envelope());
  const report = await original; consumed(report);
  assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.notEqual(report.verdict,'PASS');
  assert.equal(report.raw?.abortObserved,true); assert.equal(report.raw?.cancelState,'FULFILLED');
  assert.equal(server.stats.posts,1); assert.equal(driver.start(),original);
});

test('Tier1 generation TLS native adapter returns only fixed errors and consumes duplicate entry',async t => {
  const server = await native(t,TLS_B), f = await fixture();
  const send = createTier1GenerationTlsFetch({ endpoint:planFor(f.plan,server.port).model.endpoint,
    binding:f.plan.model.generationTls,certificatePem:TLS_A.certificate,beforeWrite:() => undefined });
  const init = { method:'POST',redirect:'error' as const,signal:new AbortController().signal,body:'{}',
    headers:{ 'content-type':'application/json',accept:'application/json','accept-encoding':'identity',authorization:'Bearer '+TLS_A.token } };
  const endpoint = planFor(f.plan,server.port).model.endpoint;
  await assert.rejects(send(endpoint,init),error => error instanceof Error && error.message === 'TIER1_GENERATION_TLS_REFUSED');
  await assert.rejects(send(endpoint,init),error => error instanceof Error && error.message === 'TIER1_GENERATION_TLS_REFUSED');
  assert.equal(server.stats.connections,1); assert.equal(server.stats.applicationBytes,0);
});

test('Tier1 generation TLS handshake cannot extend the original 60s host deadline (new synthetic clock case)',() => {
  const script = `
    import { performance } from 'node:perf_hooks';
    import { pathToFileURL } from 'node:url';
    import { join } from 'node:path';
    import { createServer } from 'node:https';
    import { createSecureContext } from 'node:tls';
    const root=process.argv[1], now=performance.now.bind(performance); let offset=0;
    Object.defineProperty(performance,'now',{configurable:true,value:()=>now()+offset});
    const {createTier1Driver}=await import(pathToFileURL(join(root,'src/tier1-text-driver.ts')));
    const {fixture,envelope}=await import(pathToFileURL(join(root,'test/fixtures/tier1-text-driver-fixture.ts')));
    const {admission}=await import(pathToFileURL(join(root,'test/fixtures/text-instance-launcher-child.ts')));
    const {TLS_A}=await import(pathToFileURL(join(root,'test/fixtures/tier1-generation-tls-material.ts')));
    let posts=0,appBytes=0;const sockets=new Set();
    const context=createSecureContext({key:TLS_A.key,cert:TLS_A.certificate});
    const server=createServer({key:TLS_A.key,cert:TLS_A.certificate,SNICallback:(_name,callback)=>{offset=60100;callback(null,context);}},(_req,res)=>{posts++;res.end(envelope());});
    server.on('tlsClientError',()=>{});
    server.on('connection',s=>{sockets.add(s);s.on('close',()=>sockets.delete(s));});
    server.on('secureConnection',s=>s.on('data',chunk=>{appBytes+=chunk.length;}));
    await new Promise(r=>server.listen(0,'127.0.0.1',r));
    const f=await fixture(),p={...f.plan,model:{...f.plan.model,endpoint:'https://127.0.0.1:'+server.address().port+'/v1/chat/completions'}};
    const result=await createTier1Driver(f.input(p),{memory:admission(),monotonic:()=>0}).start();
    for(const s of sockets)s.destroy();await new Promise(r=>server.close(r));
    console.log(JSON.stringify({code:result.code,counts:result.counts,consumed:result.callsConsumed.after,host:result.hostTerminal?.kind,settled:result.raw?.settled,posts,appBytes}));
  `;
  const child = spawnSync(process.execPath,['--no-warnings','--input-type=module','-e',script,SOURCE_ROOT],
    { encoding:'utf8',timeout:15000,maxBuffer:32768,windowsHide:true });
  assert.equal(child.status,0,child.stderr); assert.equal(child.stderr,'');
  const result = JSON.parse(child.stdout) as { code:string; counts:{ fetchDelegationsN:number }; consumed:number; host:string; settled:boolean; posts:number; appBytes:number };
  assert.equal(result.code,'TIER1_CHOICE_DEADLINE'); assert.equal(result.counts.fetchDelegationsN,1);
  assert.equal(result.consumed,1); assert.equal(result.host,'UNKNOWN'); assert.equal(result.settled,true);
  assert.equal(result.posts,0); assert.equal(result.appBytes,0);
});


test('Tier1 generation TLS refuses credential-printing runtime before any TLS or HTTP and emits no token',async t => {
  const server = await native(t);
  const directory = mkdtempSync(join(tmpdir(),'tier1-generation-runtime-'));
  const script = `
    import {pathToFileURL} from 'node:url';import {join} from 'node:path';import {createHash,X509Certificate} from 'node:crypto';
    const [root,endpoint]=process.argv.slice(1);
    const {createTier1GenerationTlsFetch}=await import(pathToFileURL(join(root,'src/tier1-generation-tls.ts')));
    const {TLS_A}=await import(pathToFileURL(join(root,'test/fixtures/tier1-generation-tls-material.ts')));
    const sha=v=>createHash('sha256').update(v).digest('hex');
    try{
      createTier1GenerationTlsFetch({endpoint,certificatePem:TLS_A.certificate,binding:{serverName:TLS_A.serverName,certificatePath:'synthetic-not-read',certificateSha256:sha(new X509Certificate(TLS_A.certificate).raw),tokenSha256:sha(TLS_A.token)},beforeWrite:()=>{}});
      console.log('GUARD_ALLOWED');
    }catch(e){
      if(e?.message==='TIER1_GENERATION_TLS_REFUSED')console.log(e.message);
      else{console.log('UNEXPECTED_ERROR');process.exitCode=2;}
    }
  `;
  // These are real Node startup options in fresh processes, not a mocked argv.
  // Use forward slashes: Node unescapes backslashes inside NODE_OPTIONS quotes.
  const cases:ReadonlyArray<{
    name:string; argv?:(path:string) => string[]; nodeOptions?:(path:string) => string;
    debug?:string; allowed?:boolean;
  }> = [
    { name:'HTTP debug',debug:'http,https' },
    { name:'native canonical separate keylog value',argv:path => ['--tls-keylog',path] },
    { name:'native underscore keylog name',argv:path => ['--tls_keylog='+path] },
    { name:'NODE_OPTIONS whole quoted keylog',nodeOptions:path => '"--tls-keylog='+path+'"' },
    { name:'NODE_OPTIONS concatenated name fragments',nodeOptions:path => '--no-warnings --tls_"key"log="'+path+'"' },
    { name:'NODE_OPTIONS escaped name character',nodeOptions:path => '"--tls-\\keylog='+path+'"' },
    { name:'NODE_OPTIONS separate quoted value',nodeOptions:path => '"--tls_keylog" "'+path+'"' },
    { name:'native underscore TLS trace',argv:() => ['--trace_tls'] },
    { name:'NODE_OPTIONS escaped underscore TLS trace',nodeOptions:() => '"--trace\\_tls"' },
    { name:'inert native inspector settings',argv:() => ['--inspect_port=0','--inspect_publish_uid=stderr,http'],allowed:true },
    { name:'inert quoted settings and empty fragments',nodeOptions:() => '"" "--inspect_port=0" --inspect_"publish_uid"=stderr,http --no_trace_tls ""',allowed:true },
    { name:'instrumentation text is only an option value',nodeOptions:() => '--title=" --tls-keylog=synthetic_value "',allowed:true },
  ];
  for (const [index,entry] of cases.entries()) await t.test(entry.name,() => {
    const keylog = join(directory,'synthetic keylog '+index+'.keys').replace(/\\/gu,'/');
    const child = spawnSync(process.execPath,[...(entry.argv?.(keylog) ?? []),'--no-warnings','--input-type=module','-e',script,SOURCE_ROOT,
      'https://127.0.0.1:'+server.port+'/v1/chat/completions'],
      { encoding:'utf8',timeout:5000,maxBuffer:32768,windowsHide:true,
        env:{ ...process.env,NODE_OPTIONS:entry.nodeOptions?.(keylog) ?? '',NODE_DEBUG:entry.debug ?? '',NODE_DEBUG_NATIVE:'' } });
    assert.equal(child.status,0); assert.equal(child.stderr,'');
    assert.equal(child.stdout.trim(),entry.allowed ? 'GUARD_ALLOWED' : 'TIER1_GENERATION_TLS_REFUSED');
    assert(!child.stdout.includes(TLS_A.token)); assert.equal(existsSync(keylog),false);
  });
  assert.equal(server.stats.connections,0); assert.equal(server.stats.applicationBytes,0);
});

test('Tier1 generation TLS runtime preserves option-value roles before normalization',async t => {
  const directory = mkdtempSync(join(tmpdir(),'tier1-runtime-option-values-'));
  const ordinary = '__tls_keylog=synthetic', escaped = '\\--tls-keylog=synthetic';
  const script = `
    import {pathToFileURL} from 'node:url';import {join} from 'node:path';
    const {tier1GenerationRuntime}=await import(pathToFileURL(join(process.argv[1],'src/tier1-generation-tls.ts')));
    let guard='GUARD_ALLOWED';
    try{tier1GenerationRuntime();}catch(e){
      if(e?.message==='TIER1_GENERATION_TLS_REFUSED')guard=e.message;
      else{guard='UNEXPECTED_ERROR';process.exitCode=2;}
    }
    console.log(JSON.stringify({guard,title:process.title}));
  `;
  const cases:ReadonlyArray<{
    name:string; argv?:(path:string) => string[]; nodeOptions?:(path:string) => string;
    title:string; refused?:boolean;
  }> = [
    { name:'native underscore-prefixed separate value',argv:() => ['--title',ordinary],title:ordinary },
    { name:'NODE_OPTIONS underscore-prefixed separate value',nodeOptions:() => '--title '+ordinary,title:ordinary },
    { name:'native escaped dash separate value',argv:() => ['--title',escaped],title:escaped.slice(1) },
    { name:'NODE_OPTIONS escaped dash separate value',nodeOptions:() => '--title '+JSON.stringify(escaped),title:escaped.slice(1) },
    { name:'native real keylog after ordinary value',argv:path => ['--title',ordinary,'--tls_keylog='+path],title:ordinary,refused:true },
    { name:'NODE_OPTIONS real quoted keylog after ordinary value',nodeOptions:path => '--title '+ordinary+' '+JSON.stringify('--tls_keylog='+path),title:ordinary,refused:true },
  ];
  for (const [index,entry] of cases.entries()) await t.test(entry.name,() => {
    const keylog = join(directory,'synthetic '+index+'.keys').replace(/\\/gu,'/');
    const child = spawnSync(process.execPath,[...(entry.argv?.(keylog) ?? []),'--no-warnings','--input-type=module','-e',script,SOURCE_ROOT],
      { encoding:'utf8',timeout:5000,maxBuffer:32768,windowsHide:true,
        env:{ ...process.env,NODE_OPTIONS:entry.nodeOptions?.(keylog) ?? '',NODE_DEBUG:'',NODE_DEBUG_NATIVE:'' } });
    assert.equal(child.status,0); assert.equal(child.stderr,'');
    assert.deepEqual(JSON.parse(child.stdout),{ guard:entry.refused ? 'TIER1_GENERATION_TLS_REFUSED' : 'GUARD_ALLOWED',title:entry.title });
    assert.equal(existsSync(keylog),false);
  });
});
