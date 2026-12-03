import { execFileSync } from 'node:child_process';
import { generateKeyPairSync, randomBytes, X509Certificate } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

/** Construct a local test identity. Each invocation issues a fresh leaf, including for the same key. */
export function makeTestLeaf(serverName: string, options: { key?: string; expired?: boolean } = {}) {
  const key = options.key ?? generateKeyPairSync('ec', {
    namedCurve: 'prime256v1',
    privateKeyEncoding: { type: 'pkcs8', format: 'pem' },
    publicKeyEncoding: { type: 'spki', format: 'pem' },
  }).privateKey;
  const dir = mkdtempSync(join(tmpdir(), 'galatea-test-leaf-'));
  try {
    const command = (args: string[]) => execFileSync('openssl', args, {
      cwd: dir, stdio: ['ignore', 'ignore', 'pipe'], timeout: 10_000,
    });
    writeFileSync(join(dir, 'signing-key'), key, { mode: 0o600, flag: 'wx' });
    const san = serverName === 'localhost' ? 'DNS:localhost,IP:127.0.0.1' : 'DNS:' + serverName;
    writeFileSync(join(dir, 'leaf.conf'), [
      'basicConstraints=critical,CA:FALSE', 'keyUsage=critical,digitalSignature',
      serverName === 'localhost' ? 'extendedKeyUsage=serverAuth,clientAuth' : 'extendedKeyUsage=serverAuth',
      'subjectAltName=' + san,
    ].join('\n') + '\n', { mode: 0o600, flag: 'wx' });
    command(['req', '-new', '-key', 'signing-key', '-out', 'request', '-subj', '/CN=Galatea local test']);
    command(['x509', '-req', '-in', 'request', '-signkey', 'signing-key',
      '-set_serial', '0x' + randomBytes(18).toString('hex'), '-days', options.expired ? '-1' : '7',
      '-extfile', 'leaf.conf', '-out', 'leaf']);
    const certificate = readFileSync(join(dir, 'leaf'), 'utf8');
    return Object.freeze({ serverName, certificate, key, token: randomBytes(32).toString('hex'),
      fingerprint: new X509Certificate(certificate).fingerprint256 });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}
