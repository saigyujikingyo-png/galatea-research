import { createHash, createPublicKey, randomBytes, verify } from 'node:crypto';
import { fail } from './validation.ts';

const sha256 = (bytes:string | Uint8Array):string => createHash('sha256').update(bytes).digest('hex');
export const RAW_TEXT_WORKER_RECEIPT_HEADER = 'x-galatea-worker-receipt';
export type RawTextWorkerRequestProof = Readonly<{
  headers:Readonly<Record<string,string>>;
  accepts:(signature:string | null, response:Uint8Array) => boolean;
}>;
export type RawTextWorkerEnrollment = (requestId:string, endpoint:string, bodyUtf8:string) => RawTextWorkerRequestProof;

/** The caller must provision this public key independently of the proxy/reply.
 * One fresh Ed25519 key belongs to one worker start; no private key is accepted.
 * This checks a peer's completion statement, not its actual model or execution. */
export function enrollRawTextWorker(publicKeySpki:string):RawTextWorkerEnrollment {
  if (typeof publicKeySpki !== 'string' || !/^[A-Za-z0-9_-]{59}$/u.test(publicKeySpki)) fail('RAW_TEXT_WORKER_ENROLLMENT');
  const key = (() => {
    try {
      const key = createPublicKey({ key:Buffer.from(publicKeySpki, 'base64url'), format:'der', type:'spki' });
      if (key.asymmetricKeyType !== 'ed25519' || key.export({ format:'der', type:'spki' }).toString('base64url') !== publicKeySpki) {
        fail('RAW_TEXT_WORKER_ENROLLMENT');
      }
      return key;
    } catch { return fail('RAW_TEXT_WORKER_ENROLLMENT'); }
  })();
  const keyId = sha256(key.export({ format:'der', type:'spki' }));
  return (requestId, endpoint, bodyUtf8) => {
    const requestRef = sha256(requestId), nonce = randomBytes(32).toString('base64url');
    // Fixed ordered JSON tuple; both endpoints must independently derive the
    // request and response digests from their own exact bytes, not echoed claims.
    const prefix = ['galatea-raw-text-worker-completed-v1', 'POST', endpoint, keyId,
      requestRef, nonce, sha256(bodyUtf8), 200];
    return Object.freeze({ headers:Object.freeze({
      'x-galatea-worker-key-id':keyId,
      'x-galatea-request-ref':requestRef,
      'x-galatea-request-nonce':nonce,
    }), accepts(signature:string | null, response:Uint8Array):boolean {
      if (signature === null || !/^[A-Za-z0-9_-]{86}$/u.test(signature)) return false;
      const bytes = Buffer.from(signature, 'base64url');
      if (bytes.toString('base64url') !== signature) return false;
      try { return verify(null, Buffer.from(JSON.stringify([...prefix, sha256(response)])), key, bytes); }
      catch { return false; }
    } });
  };
}
