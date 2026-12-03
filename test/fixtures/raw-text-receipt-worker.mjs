// Synthetic peer, deliberately independent of the production verifier.
// Its ephemeral private key never leaves this OS process or reaches disk.
import { createHash, generateKeyPairSync, sign } from 'node:crypto';
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const { publicKey, privateKey } = generateKeyPairSync('ed25519');
const publicSpki = publicKey.export({ format:'der', type:'spki' });
const keyId = hash(publicSpki), seen = new Set();
let audience, accepted = 0, received = 0;
process.on('disconnect', () => process.exit(0));
process.on('message', msg => {
  if (msg.action === 'configure') {
    if (audience !== undefined || !/^https:\/\/127\.0\.0\.1:[0-9]+\/answer$/u.test(msg.audience)) throw Error('fixture audience');
    audience = msg.audience;
    process.send({ id:msg.id, ready:true });
    return;
  }
  if (msg.action === 'stats') {
    process.send({ id:msg.id, received, accepted, pid:process.pid });
    return;
  }
  if (msg.action !== 'complete') throw Error('fixture message');
  received++;
  const { headers, bodyUtf8, finalMode } = msg;
  const ref = headers['x-galatea-request-ref'], nonce = headers['x-galatea-request-nonce'];
  const receipted = headers['x-galatea-worker-key-id'] !== undefined;
  if (audience === undefined || (receipted && (headers['x-galatea-worker-key-id'] !== keyId ||
      !/^[a-f0-9]{64}$/u.test(ref ?? '') || !/^[A-Za-z0-9_-]{43}$/u.test(nonce ?? '') || seen.has(ref)))) {
    process.send({ id:msg.id, status:409, bodyUtf8:'{}' });
    return;
  }
  // The check, one-use claim and synthetic processing have no await/reentry gap.
  // This is only a process-lifetime fixture claim, not a durable service ledger.
  if (receipted) seen.add(ref);
  accepted++;
  const body = JSON.stringify({ choices:[{ index:0, finish_reason:finalMode === 'invalid' ? 'length' : 'stop',
    message:{ role:'assistant', content:`synthetic worker ${process.argv[2]}` } }] });
  const tuple = ['galatea-raw-text-worker-completed-v1', 'POST', audience, keyId,
    ref, nonce, hash(Buffer.from(bodyUtf8, 'utf8')), 200, hash(Buffer.from(body, 'utf8'))];
  const signature = sign(null, Buffer.from(JSON.stringify(tuple)), privateKey).toString('base64url');
  process.send({ id:msg.id, status:200, bodyUtf8:body, signature });
});
process.send({ ready:true, pid:process.pid, keyId, publicKeySpki:publicSpki.toString('base64url') });
