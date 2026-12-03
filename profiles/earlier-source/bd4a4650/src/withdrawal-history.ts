import { timingSafeEqual } from 'node:crypto';
import type { Scope } from './contracts.ts';
import { fail } from './validation.ts';

export const WITHDRAWAL_HISTORY_MS = 300_000;
export const withdrawalKey = (scopeId: string) => `history:coupled-withdrawal:v1:${scopeId}`;
export type WithdrawalCell = {
  read(scope: Scope): string | null;
  clear(scopeId: string): void;
  write(scopeId: string, sample: WithdrawalSample, encoded: string): void;
};
export type WithdrawalSample = { scopeId:string; generation:number; consentRevision:number; observedRunEpoch:number; bindingId:string;
  asOf:number; expiresAt:number | null; permille:number };
export type LastWithdrawal = Readonly<{
  kind:'last-observation'; field:'withdrawal'; current:false; source:'coupled-background-state-v1';
  bindingId:string; scopeId:string; generation:number; consentRevision:number; observedRunEpoch:number;
  withdrawalPermille:number; observedAtWallMs:number; expiresAtWallMs:number;
}>;
type Digest = (body: string) => string;

export function sealWithdrawal(sample: WithdrawalSample, start: number, end: number, digest: Digest): string {
  const body = JSON.stringify([sample.bindingId,sample.generation,sample.consentRevision,
    sample.observedRunEpoch,sample.permille,start,end]);
  return `${digest(body)}:${body}`;
}

export function openWithdrawal(encoded: string, scope: Scope, digest: Digest): LastWithdrawal {
  if (encoded.length > 512 || !/^[0-9a-f]{64}:/.test(encoded)) fail('WITHDRAWAL_HISTORY_INVALID');
  const body = encoded.slice(65);
  if (!timingSafeEqual(Buffer.from(encoded.slice(0,64),'hex'),Buffer.from(digest(body),'hex'))) fail('WITHDRAWAL_HISTORY_INVALID');
  let fields: unknown;
  try { fields=JSON.parse(body); } catch { fail('WITHDRAWAL_HISTORY_INVALID'); }
  if (!Array.isArray(fields) || fields.length !== 7) fail('WITHDRAWAL_HISTORY_INVALID');
  const [bindingId,generation,consentRevision,observedRunEpoch,withdrawalPermille,observedAtWallMs,expiresAtWallMs] = fields;
  if (typeof bindingId !== 'string' || !/^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/.test(bindingId)
    || !fields.slice(1).every(value => Number.isSafeInteger(value) && value >= 0)
    || generation !== scope.generation || consentRevision !== scope.consentRevision || observedRunEpoch > scope.runtimeEpoch
    || withdrawalPermille > 1000 || expiresAtWallMs <= observedAtWallMs || expiresAtWallMs-observedAtWallMs > WITHDRAWAL_HISTORY_MS)
    fail('WITHDRAWAL_HISTORY_INVALID');
  return Object.freeze({kind:'last-observation',field:'withdrawal',current:false,source:'coupled-background-state-v1',
    bindingId,scopeId:scope.id,generation,consentRevision,observedRunEpoch,withdrawalPermille,observedAtWallMs,expiresAtWallMs});
}
