import { createHash } from 'node:crypto';
import { wellFormed } from './live-choice-wire.ts';

/** Lexical control is a sibling of the numerical sensory bus. IDs use the
 * tokenizer pinned in the session's target/context key, never the draft vocabulary. */
export type VerificationFrame = Readonly<{
  kind: 'draft' | 'accept' | 'reject';
  domain: bigint;
  seq: bigint;
  turn: bigint;
  revision: bigint;
  candidate: string; // original first-reply proposal, 128 bits of identity
  contextKey: string; // negotiated target, tokenizer, adapter, canonical context and sampling policy
  digest: string; // UTF-8 anchor for a draft; SHA-256 of the exact draft frame for a verdict
  width: number;
  matched: number;
  tokens: readonly number[];
}>;

const headerBytes = 120;
const kinds = ['draft', 'accept', 'reject'] as const;
const maxU64 = (1n << 64n) - 1n;

function checkedTokens(input: readonly number[], width: number): number[] {
  if (input.length !== width) throw new RangeError('wrong token count');
  const copy: number[] = [];
  for (let i = 0; i < width; i++) {
    if (!Object.hasOwn(input, i)) throw new RangeError('missing token');
    const token = input[i];
    if (typeof token !== 'number' || !Number.isInteger(token) || token < 0 || token > 0xffffffff)
      throw new RangeError('invalid token ID');
    copy.push(token);
  }
  return copy;
}

export function encodeVerification(frame: VerificationFrame): Uint8Array {
  const {kind, tokens, width, matched} = frame;
  const code = kinds.indexOf(kind);
  if (code < 0 || !Number.isInteger(width) || width < 1 || width > 8 ||
      !Number.isInteger(matched) || matched < 0 || matched > width ||
      (kind === 'draft' && matched !== 0) ||
      (kind === 'accept' && matched !== width) || (kind === 'reject' && matched === width) ||
      !/^[a-f0-9]{32}$/u.test(frame.candidate) || !/^[a-f0-9]{64}$/u.test(frame.contextKey) ||
      !/^[a-f0-9]{64}$/u.test(frame.digest)) throw new RangeError('invalid lexical frame');
  const ids = [frame.domain,frame.seq,frame.turn,frame.revision];
  if (ids.some((v,i) => typeof v !== 'bigint' || v < (i < 3 ? 1n : 0n) || v > maxU64)) throw new RangeError('invalid identity');
  const tokenIds = checkedTokens(tokens, kind === 'draft' ? width : 0);
  const out = Buffer.alloc(headerBytes + 4 * tokenIds.length);
  out.write('LXV1',0,'ascii');
  out[4] = code + 1;
  out[5] = width;
  out[6] = matched;
  ids.forEach((v,i) => out.writeBigUInt64LE(v,8 + i*8));
  Buffer.from(frame.candidate,'hex').copy(out,40);
  Buffer.from(frame.contextKey,'hex').copy(out,56);
  Buffer.from(frame.digest,'hex').copy(out,88);
  tokenIds.forEach((v,i) => out.writeUInt32LE(v,headerBytes+i*4));
  return out;
}

export function decodeVerification(bytes: Uint8Array): VerificationFrame {
  if (bytes.byteLength > headerBytes + 32) throw new RangeError('oversize lexical frame');
  const b = Buffer.from(bytes);
  const kind = kinds[(b[4] ?? 0)-1];
  const width = b[5] ?? 0;
  if (b.length < headerBytes || b.readUInt32LE(0) !== 0x3156584c || b[7] !== 0 || !kind ||
      width < 1 || width > 8 || b.length !== headerBytes + (kind === 'draft' ? width*4 : 0)) {
    throw new RangeError('invalid lexical layout');
  }
  const value: VerificationFrame = {
    kind,width,matched:b[6]!,domain:b.readBigUInt64LE(8),seq:b.readBigUInt64LE(16),
    turn:b.readBigUInt64LE(24),revision:b.readBigUInt64LE(32),candidate:b.toString('hex',40,56),
    contextKey:b.toString('hex',56,88),digest:b.toString('hex',88,120),
    tokens:Object.freeze(kind === 'draft' ? Array.from({length:width},(_,i) => b.readUInt32LE(headerBytes+i*4)) : []),
  };
  encodeVerification(value);
  return Object.freeze(value);
}

/** Called only after target verification on an isolated branch. For greedy
 * decoding each entry is the target's argmax conditioned on previous draft IDs.
 * The caller independently binds the canonical peer/turn/context and exact
 * lexical decoding. A partial match never releases a fraction of a name or number. */
export function greedyVerdict(draftBytes: Uint8Array, binding: Readonly<{
  edgeDomain: bigint; coreDomain: bigint; seq: bigint; turn: bigint; revision: bigint;
  contextKey: string; literal: string; canonicalIds: readonly number[];
}>, targetTokens: readonly number[]): Uint8Array {
  const bytes = Uint8Array.from(draftBytes);
  const p = decodeVerification(bytes);
  if (p.kind !== 'draft' || p.domain !== binding.edgeDomain || p.turn !== binding.turn ||
      p.revision !== binding.revision || p.contextKey !== binding.contextKey ||
      !binding.literal.length || !wellFormed(binding.literal) ||
      p.digest !== createHash('sha256').update(binding.literal,'utf8').digest('hex')) {
    throw new RangeError('target binding mismatch');
  }
  const canonical = checkedTokens(binding.canonicalIds, p.width);
  const target = checkedTokens(targetTokens, p.width);
  if (canonical.some((token, i) => token !== p.tokens[i])) throw new RangeError('target binding mismatch');
  let matched = 0;
  while (matched < p.width && p.tokens[matched] === target[matched]) matched++;
  return encodeVerification({...p,kind:matched === p.width ? 'accept' : 'reject',domain:binding.coreDomain,
    seq:binding.seq,matched,tokens:[],digest:createHash('sha256').update(bytes).digest('hex')});
}
