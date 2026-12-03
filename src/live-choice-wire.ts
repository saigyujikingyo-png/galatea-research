import { CHAT_HTTP_LIMITS } from './chat-http-service.ts';
import { RAW_TEXT_HTTP_LIMITS } from './raw-text-http.ts';

export function wellFormed(value: string): boolean { return !/[\ud800-\udfff]/u.test(value); }

export function parseChoiceFinal(raw: unknown): unknown {
  if (typeof raw !== 'string' || raw.length > RAW_TEXT_HTTP_LIMITS.finalBytes
    || Buffer.byteLength(raw, 'utf8') > RAW_TEXT_HTTP_LIMITS.finalBytes || !wellFormed(raw)) return null;
  try { return JSON.parse(raw) as unknown; } catch { return null; }
}

export function liveText(value: unknown): value is string {
  return typeof value === 'string' && value.length <= CHAT_HTTP_LIMITS.textUnits && value.trim() !== ''
    && Buffer.byteLength(value, 'utf8') <= CHAT_HTTP_LIMITS.textBytes && wellFormed(value);
}
