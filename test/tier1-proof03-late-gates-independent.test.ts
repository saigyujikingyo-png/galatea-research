import assert from 'node:assert/strict';
import { randomUUID, X509Certificate } from 'node:crypto';
import filesystem, { appendFileSync, chmodSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:https';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { syncBuiltinESMExports } from 'node:module';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { isAbsolute, join, resolve } from 'node:path';
import type { Duplex } from 'node:stream';
import { createSecureContext } from 'node:tls';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createTier1Driver, tier1CodeDigest } from '../src/tier1-text-driver.ts';
import type { Tier1Input, Tier1OwnerEvidence, Tier1Proof03Plan, Tier1Receipt } from '../src/tier1-text-driver.ts';
import { ownerProofFixture, proofHash } from './fixtures/tier1-owner-proof-fixture.ts';
import { TLS_A } from './fixtures/tier1-generation-tls-material.ts';
import { AUTHORITY, CERT, KEY, WHO, freePort, provision, tick, until } from './fixtures/text-instance-launcher-child.ts';

// The production baseline is the ordinary f1ec516e + 705d40c4 merge. Tests do
// not bypass parse/source/resource/finalSend/TLS gates or expose new CLI seams.
const sourceRoot = fileURLToPath(new URL('..', import.meta.url));
const sourceCommit = 'ae856acc4857b70b39b2c60aec10e8e7fe4ac171';
const sourceTree = 'f01ab9bc7f5dae40d5399b7f12d3628e536de15a';
const codeSha256 = tier1CodeDigest(sourceRoot);
const lockSha256 = proofHash(readFileSync(join(sourceRoot, 'package-lock.json')));
const sufficientMemory = 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n';
const insufficientMemory = 'MemTotal: 8388608 kB\nMemAvailable: 0 kB\n';

function admission(readMeminfo:() => string = () => sufficientMemory) {
  return createLinuxMemoryAdmission({ minimumAvailableBytes:1024, maxSampleAgeMs:1000 },
    { platform:'linux', readMeminfo });
}
function envelope():string {
  return JSON.stringify({ model:'synthetic-proof03-unverified', choices:[{ index:0, finish_reason:'stop',
    message:{ role:'assistant', content:JSON.stringify({ version:1, choice:'ENTER' }), reasoning_content:null } }],
    usage:{ prompt_tokens:10, completion_tokens:4, total_tokens:14 } });
}
function leafFacts(report:Tier1Receipt) {
  return { phase:report.phase, verdict:report.verdict, code:report.code, counts:report.counts,
    callsConsumed:report.callsConsumed, hostTerminal:report.hostTerminal,
    hostTerminalObservation:report.hostTerminalObservation, events:report.events,
    localStopApplied:report.localStopApplied, durableReservedForRequest:report.durableReservedForRequest,
    remoteStopped:report.remoteStopped, raw:report.raw,
    after:report.after === null ? null : { state:report.after.state,
      actualPending:report.after.live.actualPending, logicalPending:report.after.live.logicalPending } };
}
async function fixture(label:string, modelPort:number, oldRaw = false) {
  const configured = process.env.GALATEA_TEST_ROOT ?? process.env.GALATEA_SYNTHETIC_TEST_ROOT ?? tmpdir();
  assert.ok(isAbsolute(configured), 'ABSOLUTE_TEST_PARENT_REQUIRED');
  const parent = realpathSync(configured);
  const directory = mkdtempSync(join(parent, 'proof03-late-' + label + '-'));
  if (process.platform !== 'win32') chmodSync(directory, 0o700);
  writeFileSync(join(directory, 'fixtures-created.jsonl'), JSON.stringify(directory) + '\n', { flag:'wx', mode:0o600 });
  const fixtureId = randomUUID();
  const proofDirectory = join(directory, 'proofs');
  mkdirSync(proofDirectory);
  provision(directory);
  const atMs = Date.now(), base = ownerProofFixture();
  const collectedAtMs = Math.floor(atMs / 1000) * 1000 - (oldRaw ? 200_000 : 0);
  const certificatePath = join(proofDirectory, 'generation-leaf.pem');
  writeFileSync(certificatePath, TLS_A.certificate, { flag:'wx' });
  const plan:Tier1Proof03Plan = { ...base.plan, version:2,
    requestId:'synthetic-late-' + fixtureId, ownerRequestId:'synthetic-owner-' + fixtureId,
    ownerProof:{ kind:'galatea-tier1-owner-attestation/0.3', entrySha256:base.input().entrySha256 },
    source:{ commit:sourceCommit, tree:sourceTree, codeSha256, lockSha256 },
    model:{ ...base.plan.model, repository:'nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4',
      adapter:'none', storage:'nvfp4', endpoint:'https://127.0.0.1:' + modelPort + '/v1/chat/completions',
      generationTls:{ ...base.plan.model.generationTls, certificatePath, tokenSha256:proofHash(TLS_A.token) } },
    runtime:{ directory, ...AUTHORITY, vaultId:'synthetic-vault-' + fixtureId, storageIdentity:'synthetic-late-storage',
      storageDomain:'synthetic-late-domain', identity:WHO, routeLease:'synthetic-late-route',
      sender:{ id:'synthetic-sender', displayName:'Synthetic sender' },
      channel:{ id:'synthetic-channel', displayName:'Synthetic channel' }, namespace:'synthetic-late',
      speakerId:'synthetic-external', tlsPort:await freePort(),
      tlsCertificateSha256:proofHash(new X509Certificate(CERT).raw),
      minimumAvailableBytes:1024, maxSampleAgeMs:1000, maxRssBytes:2_147_483_648 } };
  const proof = base.proof;
  proof.collected_at = new Date(collectedAtMs).toISOString().replace('.000Z', 'Z');
  proof.valid_until = new Date(Math.floor(atMs / 1000) * 1000 + 600_000).toISOString().replace('.000Z', 'Z');
  proof.generation_fence.endpoint = plan.model.endpoint;
  proof.generation_fence.generationTls.certificatePath = plan.model.generationTls.certificatePath;
  proof.generation_fence.generationTls.tokenSha256 = plan.model.generationTls.tokenSha256;
  const routeBytes = JSON.stringify(proof);
  const proofs = base.evidence.proofs.map(item => {
    const path = join(proofDirectory, item.kind + '.json');
    const bytes = item.kind === 'generation-route' ? routeBytes : 'SYNTHETIC ONLY ' + item.kind;
    writeFileSync(path, bytes, { flag:'wx' });
    return { kind:item.kind, path, sha256:proofHash(bytes) };
  });
  const fencePath = join(proofDirectory, 'current-fence.txt'), fenceBytes = 'SYNTHETIC CURRENT GENERATION';
  writeFileSync(fencePath, fenceBytes, { flag:'wx' });
  const planJson = JSON.stringify(plan), planSha256 = proofHash(planJson);
  const evidence:Tier1OwnerEvidence = { version:1, ownerRequestId:plan.ownerRequestId, requestSha256:planSha256,
    observedAtMs:atMs, notBeforeMs:collectedAtMs, expiresAtMs:atMs + 300_000,
    generationFence:{ path:fencePath, sha256:proofHash(fenceBytes) }, proofs };
  const evidenceJson = JSON.stringify(evidence);
  const input:Tier1Input = { planJson, planSha256, evidenceJson, evidenceSha256:proofHash(evidenceJson), sourceRoot,
    material:{ tlsKey:KEY, tlsCertificate:CERT, keys:generateKeySet(), apiKey:TLS_A.token } };
  const route = resolve(proofs.find(item => item.kind === 'generation-route')!.path);
  const replacement = JSON.stringify({ ...proof, service:{ ...proof.service, running:false } });
  const record = (stage:string, report:Tier1Receipt):void => {
    appendFileSync(join(directory, 'observations.jsonl'), JSON.stringify({ stage, ...leafFacts(report) }) + '\n');
  };
  return { directory, input, evidence, atMs, collectedAtMs, route, replacement, record };
}
async function native(t:TestContext, options:{
  handshake?:() => Promise<void> | void;
  handle?:(request:IncomingMessage, response:ServerResponse) => void;
} = {}) {
  const sockets = new Set<Duplex>();
  const stats = { connections:0, closed:0, handshakes:0, applicationBytes:0, posts:0, authorizedPosts:0 };
  const context = createSecureContext({ key:TLS_A.key, cert:TLS_A.certificate });
  const server = createServer({ key:TLS_A.key, cert:TLS_A.certificate,
    SNICallback:(_name, callback) => {
      stats.handshakes++;
      try {
        Promise.resolve(options.handshake?.()).then(() => callback(null, context),
          () => callback(new Error('SYNTHETIC_HANDSHAKE_REFUSED')));
      } catch { callback(new Error('SYNTHETIC_HANDSHAKE_REFUSED')); }
    },
  }, (request, response) => {
    stats.posts++;
    if (request.method === 'POST' && request.url === '/v1/chat/completions'
      && request.headers.authorization === 'Bearer ' + TLS_A.token) stats.authorizedPosts++;
    if (options.handle) options.handle(request, response);
    else { response.writeHead(200, { 'content-type':'application/json' }); response.end(envelope()); }
  });
  server.on('tlsClientError', () => { /* Fixed facts only; no raw TLS errors or material. */ });
  server.on('connection', socket => {
    stats.connections++; sockets.add(socket);
    socket.once('close', () => { stats.closed++; sockets.delete(socket); });
  });
  server.on('secureConnection', socket => {
    socket.on('data', (chunk:Buffer) => { stats.applicationBytes += chunk.length; });
  });
  await new Promise<void>((resolveListen, rejectListen) => {
    server.once('error', rejectListen); server.listen(0, '127.0.0.1', resolveListen);
  });
  t.after(async () => {
    for (const socket of sockets) socket.destroy();
    if (server.listening) await new Promise<void>(resolveClose => server.close(() => resolveClose()));
  });
  return { stats, port:(server.address() as AddressInfo).port };
}
function start(t:TestContext, driver:ReturnType<typeof createTier1Driver>) {
  const original = driver.start();
  assert.equal(driver.start(), original);
  t.after(async () => { driver.stop(); await original; });
  return original;
}
function terminal(report:Tier1Receipt, n:0|1, consumed:0|1):void {
  assert.equal(report.counts.G, 1);
  assert.equal(report.counts.considerCalls, 1);
  assert.equal(report.counts.fetchDelegationsN, n);
  assert.equal(report.counts.S, n);
  assert.equal(report.callsConsumed.before, 0);
  assert.equal(report.callsConsumed.after, consumed);
  assert.equal(report.counts.offers, 0);
  assert.equal(report.hostTerminalObservation, 'OBSERVED');
  assert.equal(report.durableReservedForRequest, 'UNKNOWN');
  assert.equal(report.remoteStopped, 'UNKNOWN');
  assert.equal(report.deviceIdentity, 'NOT_VERIFIED_BY_DRIVER');
  assert.equal(report.backendEvidence, 'NOT_VERIFIED');
}
function noHttp(stats:{ posts:number; applicationBytes:number }):void {
  assert.equal(stats.posts, 0);
  assert.equal(stats.applicationBytes, 0);
}

test('v2 late gates: native ENTER proves lawful launcher, finalSend and TLS reachability', { timeout:15_000 }, async t => {
  const server = await native(t), f = await fixture('control', server.port);
  const driver = createTier1Driver(f.input, { memory:admission(), observe:r => f.record('driver', r) });
  const original = start(t, driver), report = await original;
  terminal(report, 1, 1);
  assert.equal(report.verdict, 'PASS');
  assert.equal(report.sourceBytesMatched, true);
  assert.equal(report.hostTerminal?.kind, 'DECIDED');
  assert.equal(report.hostTerminal?.choice, 'ENTER');
  assert.equal(report.raw?.settled, true);
  assert.equal(report.raw?.eofObserved, true);
  assert.equal(report.after?.live.actualPending, false);
  assert.equal(server.stats.connections, 1);
  assert.equal(server.stats.authorizedPosts, 1);
  assert.equal(server.stats.posts, 1);
  assert.ok(server.stats.applicationBytes > 0);
  assert.equal(driver.start(), original);
});

test('v2 late gates: raw age expires after CHOOSING and refuses final delegation with consumed budget', { timeout:15_000 }, async t => {
  const server = await native(t), f = await fixture('final-age', server.port, true);
  let wall = f.atMs, armed = false;
  const driver = createTier1Driver(f.input, { memory:admission(), wall:() => wall,
    observe:r => {
      f.record('driver', r);
      if (!armed && r.phase === 'CHOOSING') { armed = true; wall = f.collectedAtMs + 300_000; }
    } });
  const original = start(t, driver), report = await original;
  assert.equal(armed, true);
  assert.ok(wall < f.evidence.expiresAtMs && wall - f.evidence.observedAtMs < 300_000);
  terminal(report, 0, 1);
  assert.equal(report.hostTerminal?.kind, 'UNKNOWN');
  assert.equal(report.code, 'TIER1_PROOF03_TIME');
  assert.notEqual(report.verdict, 'PASS');
  assert.equal(report.raw?.fetchStarted, true);
  assert.equal(server.stats.connections, 0);
  noHttp(server.stats);
  assert.equal(driver.start(), original);
});

async function handshakeRefusal(t:TestContext, fault:'age'|'replacement') {
  let release!:() => void, waiting = false;
  const gate = new Promise<void>(resolveGate => { release = resolveGate; });
  t.after(() => release());
  const server = await native(t, { handshake:() => { waiting = true; return gate; } });
  const f = await fixture(fault === 'age' ? 'tls-age' : 'tls-replace', server.port, fault === 'age');
  let wall = f.atMs;
  const driver = createTier1Driver(f.input, { memory:admission(), wall:() => wall, observe:r => f.record('driver', r) });
  const original = start(t, driver);
  await until(() => waiting, 'NATIVE_TLS_HANDSHAKE_NOT_REACHED');
  const held = driver.snapshot();
  f.record('handshake-held', held);
  assert.equal(held.counts.fetchDelegationsN, 1);
  assert.equal(held.callsConsumed.after, 1);
  assert.equal(held.raw?.settled, false);
  noHttp(server.stats);
  if (fault === 'age') {
    wall = f.collectedAtMs + 300_000;
    assert.ok(wall < f.evidence.expiresAtMs && wall - f.evidence.observedAtMs < 300_000);
  } else writeFileSync(f.route, f.replacement);
  release();
  const report = await original;
  terminal(report, 1, 1);
  assert.equal(report.hostTerminal?.kind, 'UNKNOWN');
  assert.equal(report.code, fault === 'age' ? 'TIER1_PROOF03_TIME' : 'TIER1_PROOF_HASH');
  assert.notEqual(report.verdict, 'PASS');
  assert.equal(report.raw?.failureStage, 'FETCH');
  assert.equal(report.raw?.settled, true);
  assert.equal(report.after?.live.actualPending, false);
  assert.equal(server.stats.connections, 1);
  assert.equal(server.stats.handshakes, 1);
  noHttp(server.stats);
  assert.equal(driver.start(), original);
}
test('v2 late gates: raw age expires during native TLS beforeWrite, before any HTTP bytes', { timeout:15_000 },
  async t => handshakeRefusal(t, 'age'));
test('v2 late gates: native TLS beforeWrite refuses the replaced original route', { timeout:15_000 },
  async t => handshakeRefusal(t, 'replacement'));

test('v2 late gates: one checked route Buffer survives its gate but the next TLS gate rejects replacement', { timeout:15_000 }, async t => {
  let routeReads = 0, handshakeReads = -1, terminalReads = -1, armed = false, replaced = false, lateWallSamples = 0;
  const server = await native(t, { handshake:() => { handshakeReads = routeReads; } });
  const f = await fixture('same-read', server.port);
  const originalRead = filesystem.readFileSync;
  // Observe the real read without changing its bytes or any gate return value.
  t.mock.method(filesystem, 'readFileSync', ((...args:Parameters<typeof readFileSync>) => {
    if (armed && typeof args[0] === 'string' && resolve(args[0]) === f.route) routeReads++;
    return Reflect.apply(originalRead, filesystem, args);
  }) as typeof readFileSync);
  syncBuiltinESMExports();
  const driver = createTier1Driver(f.input, { memory:admission(),
    wall:() => {
      if (armed && !replaced && ++lateWallSamples === 2) {
        // Entry wall -> actual route read/hash -> post-I/O wall. Replace only
        // now; post-I/O proof validation must retain that same checked Buffer.
        assert.equal(routeReads, 1);
        writeFileSync(f.route, f.replacement);
        replaced = true;
      }
      return f.atMs;
    },
    observe:r => {
      f.record('driver', r);
      if (!armed && r.phase === 'CHOOSING') armed = true;
      if (r.hostTerminalObservation === 'OBSERVED' && terminalReads < 0) terminalReads = routeReads;
    } });
  const original = start(t, driver);
  try {
    const report = await original;
    assert.equal(replaced, true);
    assert.equal(lateWallSamples, 2);
    assert.equal(handshakeReads, 1, 'final current must reuse its one checked route Buffer');
    assert.equal(terminalReads, 2, 'beforeWrite must reread the route at the next actual gate');
    terminal(report, 1, 1);
    assert.equal(report.hostTerminal?.kind, 'UNKNOWN');
    assert.equal(report.code, 'TIER1_PROOF_HASH');
    assert.notEqual(report.verdict, 'PASS');
    assert.equal(server.stats.connections, 1);
    noHttp(server.stats);
    assert.equal(driver.start(), original);
  } finally { t.mock.restoreAll(); syncBuiltinESMExports(); }
});

test('v2 late gates: original finalSend LOW_MEMORY denies before reservation and fetch', { timeout:15_000 }, async t => {
  const server = await native(t), f = await fixture('final-memory', server.port);
  let samples = 0;
  const memory = admission(() => ++samples === 1 ? sufficientMemory : insufficientMemory);
  const driver = createTier1Driver(f.input, { memory, observe:r => f.record('driver', r) });
  const original = start(t, driver), report = await original;
  // The first sample admitted preflight. The second is the original finalSend
  // after claim/raw entry, so its UNKNOWN does not imply a budget reservation.
  assert.equal(samples, 2);
  assert.equal(memory.snapshot().reason, 'LOW_MEMORY');
  terminal(report, 0, 0);
  assert.equal(report.hostTerminal?.kind, 'UNKNOWN');
  assert.equal(report.hostTerminal?.code, 'CURRENTNESS');
  assert.equal(report.raw?.fetchStarted, false);
  assert.equal(report.raw?.failureStage, 'SEND_GATE');
  assert.notEqual(report.verdict, 'PASS');
  assert.equal(server.stats.connections, 0);
  noHttp(server.stats);
  assert.equal(driver.start(), original);
});

test('v2 late gates: public stop during original finalSend sample revokes currentness before reservation', { timeout:15_000 }, async t => {
  const server = await native(t), f = await fixture('final-stop', server.port);
  let samples = 0, stopAtFinalSend = false;
  const memory = admission(() => {
    if (++samples === 2) { stopAtFinalSend = true; driver.stop(); }
    return sufficientMemory;
  });
  const driver = createTier1Driver(f.input, { memory, observe:r => f.record('driver', r) });
  const original = start(t, driver), report = await original;
  assert.equal(samples, 2);
  assert.equal(stopAtFinalSend, true);
  terminal(report, 0, 0);
  assert.equal(report.localStopApplied, true);
  assert.equal(report.hostTerminal?.kind, 'UNKNOWN');
  assert.equal(report.hostTerminal?.code, 'PAUSED');
  assert.equal(report.raw?.fetchStarted, false);
  assert.deepEqual(report.events.map(event => event.kind), ['STOP_APPLIED']);
  assert.notEqual(report.verdict, 'PASS');
  assert.equal(server.stats.connections, 0);
  noHttp(server.stats);
  assert.equal(driver.start(), original);
});

test('v2 late gates: native partial body remains physically held after route replacement and late EOF cannot erase UNKNOWN', { timeout:15_000 }, async t => {
  const body = envelope(), split = 20;
  let pending:ServerResponse|undefined;
  const server = await native(t, { handle:(_request, response) => {
    pending = response;
    response.writeHead(200, { 'content-type':'application/json' });
    response.write(body.slice(0, split));
  } });
  const f = await fixture('native-hold', server.port);
  const driver = createTier1Driver(f.input, { memory:admission(), observe:r => f.record('driver', r) });
  const original = start(t, driver);
  await until(() => driver.snapshot().raw?.stage === 'READ', 'NATIVE_PARTIAL_BODY_NOT_REACHED');
  const before = driver.snapshot();
  f.record('partial-body-held', before);
  assert.equal(before.raw?.settled, false);
  assert.equal(before.after?.live.actualPending, true);
  assert.equal(before.counts.fetchDelegationsN, 1);
  assert.equal(before.callsConsumed.after, 1);
  assert.equal(server.stats.authorizedPosts, 1);
  writeFileSync(f.route, f.replacement);
  await tick();
  const changed = driver.snapshot();
  f.record('changed-proof-still-held', changed);
  assert.equal(changed.raw?.stage, 'READ');
  assert.equal(changed.raw?.settled, false);
  assert.equal(changed.after?.live.actualPending, true);
  assert.equal(changed.counts.fetchDelegationsN, 1);
  assert.equal(driver.start(), original);
  driver.stop();
  assert.ok(pending);
  pending.end(body.slice(split)); // A complete late synthetic response, after the original public stop.
  const report = await original;
  terminal(report, 1, 1);
  assert.equal(report.hostTerminal?.kind, 'UNKNOWN');
  assert.notEqual(report.verdict, 'PASS');
  assert.equal(report.raw?.abortObserved, true);
  assert.equal(report.raw?.settled, true);
  assert.equal(report.after?.live.actualPending, false);
  assert.deepEqual(report.events.map(event => event.kind), ['FETCH_DELEGATED', 'STOP_APPLIED']);
  assert.equal(server.stats.posts, 1);
  assert.equal(server.stats.connections, 1);
  assert.equal(driver.start(), original);
  await tick();
  assert.equal(driver.snapshot().hostTerminal?.kind, 'UNKNOWN');
  assert.equal(report.hostTerminal?.kind, 'UNKNOWN');
  assert.equal(before.raw?.settled, false);
  assert.equal(changed.after?.live.actualPending, true);
  assert.equal(server.stats.posts, 1);
});