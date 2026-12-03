import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { decodeVerification, encodeVerification, greedyVerdict } from '../src/speech-verification-control.ts';
import type { VerificationFrame } from '../src/speech-verification-control.ts';

const hash = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
const binding = {edgeDomain:11n,coreDomain:12n,seq:7n,turn:42n,revision:3n,contextKey:'aa'.repeat(32),literal:'不是',canonicalIds:[11,4096]};
const draft: VerificationFrame = {kind:'draft',domain:11n,seq:1n,turn:42n,revision:3n,candidate:'11'.repeat(16),
  contextKey:binding.contextKey,digest:hash(binding.literal),width:2,matched:0,tokens:[11,4096]};

test('Python and TypeScript encode the same IDs, literal and full-draft digest', () => {
  const wire = encodeVerification(draft);
  assert.equal(hash(wire),'4bebabaefc4b951180c410da1e7060866139d85b207d6156025408a6d01060a7');
  assert.deepEqual(decodeVerification(wire),draft);
  const verdict = decodeVerification(greedyVerdict(wire,binding,[11,4096]));
  assert.equal(verdict.kind,'accept');
  assert.equal(verdict.matched,2);
  assert.equal(verdict.digest,hash(wire));
  assert.equal(verdict.domain,12n);
  assert.equal(verdict.tokens.length,0);
});

test('a partial lexical group, different context or different spelling cannot authorize the group', () => {
  const wire = encodeVerification(draft);
  const rejected = decodeVerification(greedyVerdict(wire,binding,[11,17]));
  assert.deepEqual([rejected.kind,rejected.matched],['reject',1]);
  for (const changes of [{literal:'布是'},{canonicalIds:[11,4095]},{turn:43n},{revision:4n},{contextKey:'ab'.repeat(32)},{edgeDomain:10n}]) {
    assert.throws(() => greedyVerdict(wire,{...binding,...changes},[11,4096]));
  }
  for (const deltas of [{tokens:[-1,2]},{width:3},{kind:'accept' as const,tokens:[],matched:1}]) {
    assert.throws(() => encodeVerification({...draft,...deltas}));
  }
  const extra = Buffer.concat([wire,new Uint8Array(1)]);
  assert.throws(() => decodeVerification(extra));
  const wrong = wire.slice();wrong[7]=1;assert.throws(() => decodeVerification(wrong));
});

// A tokenizer may allocate the expected output width before all positions are filled.
for (const input of ['draft', 'canonical', 'target'] as const) {
  test(`a missing ${input} token never stands for vocabulary ID zero`, () => {
    const sparse = Array<number>(2);
    sparse[0] = 11;
    const valid = [11, 0];
    const frame = {...draft, tokens: valid};
    const wire = encodeVerification(frame);
    const bound = {...binding, canonicalIds: valid};
    assert.equal(decodeVerification(greedyVerdict(wire, bound, valid)).kind, 'accept');
    const attempt = () => input === 'draft' ? encodeVerification({...frame, tokens: sparse})
      : greedyVerdict(wire, input === 'canonical' ? {...bound, canonicalIds: sparse} : bound,
        input === 'target' ? sparse : valid);
    assert.throws(attempt, RangeError);
  });
}
