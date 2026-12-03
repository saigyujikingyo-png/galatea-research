// Local identities generated for this test process.
import { makeTestLeaf } from './ephemeral-tls.ts';
const a = 'a'.repeat(32);
const b = 'b'.repeat(32);
const hostA = 'g-' + a + '.' + a + '.tier1.invalid';
const hostB = 'g-' + b + '.' + b + '.tier1.invalid';
export const TLS_A = makeTestLeaf(hostA);
export const TLS_B = makeTestLeaf(hostB);
export const TLS_SAME_KEY = makeTestLeaf(hostA, { key: TLS_A.key });
export const TLS_EXPIRED = makeTestLeaf(hostA, { expired: true });
