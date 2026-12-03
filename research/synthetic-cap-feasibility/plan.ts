import { isProxy } from 'node:util/types';
import { canonical, hash } from '../../src/wf1-json.ts';
import { fail } from '../../src/validation.ts';
import type {
  CapArm, CapDatasetBinding, CapLanguageId, CapPlannedOpportunity,
  CapPromptMetadata, SyntheticCapPlan,
} from './contracts.ts';

/** Entire PROTOCOL.md, UTF-8 without BOM, CRLF normalized to LF. Not authority. */
export const SYNTHETIC_CAP_PROTOCOL_SHA256 = 'c817541daab3f3218f9eb5fa8e460a0a77559cf4f1f96cdedb3185d2f5cfea6b';
export const SYNTHETIC_CAP_ARMS: readonly CapArm[] = Object.freeze([
  Object.freeze({ capId: 'cap256', maxTokens: 256 } as const),
  Object.freeze({ capId: 'cap512', maxTokens: 512 } as const),
  Object.freeze({ capId: 'cap1024', maxTokens: 1024 } as const),
]);
const languages: readonly CapLanguageId[] = Object.freeze(['zh', 'en', 'ja']);
const promptKeys = ['promptId', 'languageId', 'split', 'templateFamilyId', 'promptSha256'] as const;
const opportunityKeys = ['opportunityId', 'promptId', 'languageId', 'capId'] as const;
const planKeys = ['format', 'status', 'execution', 'nativeCollector', 'protocolSha256', 'datasetSha256',
  'planId', 'caps', 'prompts', 'planned'] as const;

function record(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) fail('SYNTHETIC_CAP_SHAPE');
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Reflect.ownKeys(descriptors).length !== keys.length) fail('SYNTHETIC_CAP_SHAPE');
  const out: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  for (const key of keys) {
    const d = descriptors[key];
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) fail('SYNTHETIC_CAP_SHAPE');
    out[key] = d.value as unknown;
  }
  return out;
}
function array(value: unknown, length: number): unknown[] {
  if (!Array.isArray(value) || isProxy(value) || Object.getPrototypeOf(value) !== Array.prototype
    || value.length !== length || Reflect.ownKeys(value).length !== length + 1) fail('SYNTHETIC_CAP_SHAPE');
  const out: unknown[] = [];
  for (let index = 0; index < length; index++) {
    const d = Object.getOwnPropertyDescriptor(value, String(index));
    if (!d || !Object.hasOwn(d, 'value') || !d.enumerable) fail('SYNTHETIC_CAP_SHAPE');
    out.push(d.value);
  }
  return out;
}
function identifier(value: unknown): string {
  if (typeof value !== 'string' || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$/.test(value)) fail('SYNTHETIC_CAP_ID');
  return value;
}
function digest(value: unknown): string {
  if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value)) fail('SYNTHETIC_CAP_DIGEST');
  return value;
}
function ascii(a: string, b: string): number { return a < b ? -1 : a > b ? 1 : 0; }
function readPrompts(value: unknown): readonly CapPromptMetadata[] {
  const ids = new Set<string>(), familyLanguages = new Set<string>(), families = new Set<string>();
  const prompts = array(value, 18).map(item => {
    const p = record(item, promptKeys);
    const promptId = identifier(p.promptId), templateFamilyId = identifier(p.templateFamilyId);
    if (p.languageId !== 'zh' && p.languageId !== 'en' && p.languageId !== 'ja') fail('SYNTHETIC_CAP_LANGUAGE');
    if (p.split !== 'dev') fail('SYNTHETIC_CAP_SPLIT');
    const languageId = p.languageId, pair = `${templateFamilyId}/${languageId}`;
    if (ids.has(promptId) || familyLanguages.has(pair)) fail('SYNTHETIC_CAP_PAIRING');
    ids.add(promptId); familyLanguages.add(pair); families.add(templateFamilyId);
    return Object.freeze({ promptId, languageId, split: 'dev' as const, templateFamilyId,
      promptSha256: digest(p.promptSha256) });
  });
  if (families.size !== 6 || [...families].some(family => languages.some(language =>
    !familyLanguages.has(`${family}/${language}`)))) fail('SYNTHETIC_CAP_PAIRING');
  return Object.freeze(prompts);
}

/** Pure declaration builder. It does not read prompt/gold files or authenticate the external manifest pin. */
export function createSyntheticCapPlan(binding: CapDatasetBinding): SyntheticCapPlan {
  const b = record(binding, ['datasetSha256', 'prompts']);
  const datasetSha256 = digest(b.datasetSha256);
  const prompts = Object.freeze([...readPrompts(b.prompts)].sort((a, b) => ascii(a.promptId, b.promptId)));
  const protocolSha256 = SYNTHETIC_CAP_PROTOCOL_SHA256;
  const planId = 'scap-' + hash(canonical({ protocolSha256, datasetSha256, prompts }));
  const families = [...new Set(prompts.map(prompt => prompt.templateFamilyId))].sort(ascii);
  const planned: CapPlannedOpportunity[] = [];
  for (let ordinal = 0; ordinal < families.length; ordinal++) {
    for (const languageId of languages) {
      const prompt = prompts.find(p => p.templateFamilyId === families[ordinal] && p.languageId === languageId)!;
      for (let position = 0; position < SYNTHETIC_CAP_ARMS.length; position++) {
        const { capId } = SYNTHETIC_CAP_ARMS[(ordinal + position) % SYNTHETIC_CAP_ARMS.length]!;
        const promptId = prompt.promptId;
        const opportunityId = 'op-' + hash(canonical({ planId, promptId, languageId, capId }));
        planned.push(Object.freeze({ opportunityId, promptId, languageId, capId }));
      }
    }
  }
  return Object.freeze({ format: 'SYNTHETIC_CAP_PLAN_V1', status: 'NOT_RUN', execution: 'NOT_AUTHORIZED',
    nativeCollector: 'NOT_CONNECTED', protocolSha256, datasetSha256, planId, caps: SYNTHETIC_CAP_ARMS,
    prompts, planned: Object.freeze(planned) });
}

/** Rebuild against independently supplied metadata; no results, status transitions, dispatch, or replay. */
export function validateSyntheticCapPlan(value: unknown, binding: CapDatasetBinding): SyntheticCapPlan {
  const expected = createSyntheticCapPlan(binding), actual = record(value, planKeys);
  for (const key of ['format', 'status', 'execution', 'nativeCollector', 'protocolSha256', 'datasetSha256', 'planId'] as const)
    if (actual[key] !== expected[key]) fail('SYNTHETIC_CAP_PLAN_DRIFT');
  const caps = array(actual.caps, 3);
  for (let index = 0; index < caps.length; index++) {
    const cap = record(caps[index], ['capId', 'maxTokens']);
    if (cap.capId !== expected.caps[index]!.capId || cap.maxTokens !== expected.caps[index]!.maxTokens)
      fail('SYNTHETIC_CAP_PLAN_DRIFT');
  }
  if (canonical(readPrompts(actual.prompts)) !== canonical(expected.prompts)) fail('SYNTHETIC_CAP_PLAN_DRIFT');
  const planned = array(actual.planned, 54);
  for (let index = 0; index < planned.length; index++) {
    const row = record(planned[index], opportunityKeys), target = expected.planned[index]!;
    if (opportunityKeys.some(key => row[key] !== target[key])) fail('SYNTHETIC_CAP_PLAN_DRIFT');
  }
  return expected;
}
