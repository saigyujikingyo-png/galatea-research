/** Two transient JPEGs for one main-model call. No file/URL fetching or image storage. */
import { createHash } from 'node:crypto';
import { types } from 'node:util';
import { fail } from './validation.ts';

export const RAW_IMAGE_INPUT_PROFILE = 'nemotron-look-pair-v2' as const;
export const RAW_IMAGE_LIMITS = Object.freeze({ images:2, totalJpegBytes:80000, requestBytes:262144 });
export type RawTextContentPart = Readonly<{ type:'text'; text:string }> |
  Readonly<{ type:'image_url'; image_url:Readonly<{ url:string }> }>;
export type RawImageInputSummary = Readonly<{
  profile:typeof RAW_IMAGE_INPUT_PROFILE;
  images:readonly Readonly<{ role:'coarse' | 'detail'; sha256:string; bytes:number; width:number; height:number }>[];
}>;
function data(value:unknown, keys:readonly string[]):Record<string,unknown> {
  if (typeof value !== 'object' || value === null || types.isProxy(value) ||
      ![Object.prototype,null].includes(Object.getPrototypeOf(value))) fail('RAW_IMAGE_SHAPE');
  const own = Reflect.ownKeys(value);
  if (own.length !== keys.length || keys.some(key => !Object.hasOwn(value,key))) fail('RAW_IMAGE_SHAPE');
  const result:Record<string,unknown> = Object.create(null);
  for (const key of own) {
    if (typeof key !== 'string' || !keys.includes(key)) fail('RAW_IMAGE_SHAPE');
    const descriptor = Object.getOwnPropertyDescriptor(value,key)!;
    if (!Object.hasOwn(descriptor,'value') || !descriptor.enumerable) fail('RAW_IMAGE_SHAPE');
    result[key] = descriptor.value;
  }
  return result;
}
function array(value:unknown, min:number, max:number):unknown[] {
  if (!Array.isArray(value) || types.isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype ||
      value.length < min || value.length > max || Reflect.ownKeys(value).length !== value.length + 1) fail('RAW_IMAGE_SHAPE');
  const result:unknown[] = [];
  for (let index = 0; index < value.length; index++) {
    const descriptor = Object.getOwnPropertyDescriptor(value,String(index));
    if (!descriptor || !Object.hasOwn(descriptor,'value') || !descriptor.enumerable) fail('RAW_IMAGE_SHAPE');
    result.push(descriptor.value);
  }
  return result;
}
function text(value:unknown):string {
  if (typeof value !== 'string' || value.length === 0 || value.length > 131072 ||
      /[\ud800-\udfff\u0000]/u.test(value) || Buffer.byteLength(value,'utf8') > 131072) fail('RAW_IMAGE_TEXT');
  return value;
}
function jpeg(url:unknown):{ url:string; sha256:string; bytes:number; width:number; height:number } {
  const prefix = 'data:image/jpeg;base64,';
  if (typeof url !== 'string' || !url.startsWith(prefix) || url.length > prefix.length + 4 * Math.ceil(RAW_IMAGE_LIMITS.totalJpegBytes / 3))
    fail('RAW_IMAGE_JPEG');
  const encoded = url.slice(prefix.length);
  if (encoded.length === 0 || encoded.length % 4 !== 0 || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/u.test(encoded))
    fail('RAW_IMAGE_JPEG');
  const bytes = Buffer.from(encoded,'base64');
  if (bytes.length > RAW_IMAGE_LIMITS.totalJpegBytes || bytes.toString('base64') !== encoded ||
      bytes.length < 16 || bytes.readUInt16BE(0) !== 0xffd8 || bytes.readUInt16BE(bytes.length - 2) !== 0xffd9) fail('RAW_IMAGE_JPEG');
  // Read the bounded JPEG frame header, not a client-side pixel decoder. Real
  // processor acceptance remains a separate same-service native check.
  let at = 2, width = 0, height = 0, scan = false;
  const frames = new Set([0xc0,0xc1,0xc2,0xc3,0xc5,0xc6,0xc7,0xc9,0xca,0xcb,0xcd,0xce,0xcf]);
  while (at < bytes.length - 2) {
    if (bytes[at++] !== 0xff) fail('RAW_IMAGE_JPEG');
    while (bytes[at] === 0xff) at++;
    const marker = bytes[at++];
    if (marker === undefined || marker === 0 || marker === 0xd8 || marker === 0xd9 || marker === 0x01 ||
        (marker >= 0xd0 && marker <= 0xd7) || at + 2 > bytes.length - 2) fail('RAW_IMAGE_JPEG');
    const length = bytes.readUInt16BE(at);
    if (length < 2 || at + length > bytes.length - 2) fail('RAW_IMAGE_JPEG');
    if (frames.has(marker)) {
      if (width !== 0 || length < 8) fail('RAW_IMAGE_JPEG');
      const components = bytes[at + 7]!;
      if (components < 1 || length !== 8 + 3 * components) fail('RAW_IMAGE_JPEG');
      height = bytes.readUInt16BE(at + 3); width = bytes.readUInt16BE(at + 5);
      if (width === 0 || height === 0) fail('RAW_IMAGE_JPEG');
    }
    if (marker === 0xda) { if (width === 0 || length < 6) fail('RAW_IMAGE_JPEG'); scan = true; break; }
    at += length;
  }
  if (!scan) fail('RAW_IMAGE_JPEG');
  return { url, sha256:createHash('sha256').update(bytes).digest('hex'), bytes:bytes.length, width, height };
}
/** Exactly [text, coarse JPEG, detail JPEG]; roles follow this order, not caller metadata. */
export function captureRawImageContent(value:unknown):readonly RawTextContentPart[] {
  const parts = array(value,3,3), first = data(parts[0],['type','text']);
  if (first.type !== 'text') fail('RAW_IMAGE_SHAPE');
  const result:RawTextContentPart[] = [Object.freeze({ type:'text', text:text(first.text) })];
  let total = 0;
  for (const part of parts.slice(1)) {
    const image = data(part,['type','image_url']);
    if (image.type !== 'image_url') fail('RAW_IMAGE_SHAPE');
    const decoded = jpeg(data(image.image_url,['url']).url); total += decoded.bytes;
    if (total > RAW_IMAGE_LIMITS.totalJpegBytes) fail('RAW_IMAGE_LIMIT');
    result.push(Object.freeze({ type:'image_url', image_url:Object.freeze({ url:decoded.url }) }));
  }
  return Object.freeze(result);
}
/** A pixel-free summary of a closed message array. At most one user image pair. */
export function summarizeRawImageMessages(value:unknown):RawImageInputSummary | null {
  let summary:RawImageInputSummary | null = null;
  for (const item of array(value,1,64)) {
    const message = data(item,['role','content']);
    if (message.role !== 'system' && message.role !== 'user') fail('RAW_IMAGE_SHAPE');
    if (typeof message.content === 'string') { text(message.content); continue; }
    if (message.role !== 'user' || summary !== null) fail('RAW_IMAGE_SHAPE');
    const content = captureRawImageContent(message.content);
    const images = content.slice(1).map((part,index) => {
      if (part.type !== 'image_url') return fail('RAW_IMAGE_SHAPE');
      const { sha256, bytes, width, height } = jpeg(part.image_url.url);
      return Object.freeze({ role:index === 0 ? 'coarse' as const : 'detail' as const, sha256, bytes, width, height });
    });
    summary = Object.freeze({ profile:RAW_IMAGE_INPUT_PROFILE, images:Object.freeze(images) });
  }
  return summary;
}
