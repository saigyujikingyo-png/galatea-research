import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { canonical, hash } from '../src/wf1-json.ts';
import { resolveRawTextHttpConfig } from '../src/raw-text-http.ts';
import { createSyntheticCapPlan, validateSyntheticCapPlan, SYNTHETIC_CAP_ARMS,
  SYNTHETIC_CAP_PROTOCOL_SHA256 } from '../research/synthetic-cap-feasibility/plan.ts';
import type { CapDatasetBinding, CapLanguageId } from '../research/synthetic-cap-feasibility/contracts.ts';

// Metadata-only mechanism fixtures, not Teaching prompts/facts, model replies or an evaluation dataset.
function fixture(): CapDatasetBinding {
  return { datasetSha256: hash('mechanism-only manifest placeholder'), prompts: Array.from({ length: 6 }, (_, index) => {
    const templateFamilyId = `mechanism-f${index + 1}`;
    return (['zh', 'en', 'ja'] as const).map(languageId => ({
      promptId: `${templateFamilyId}-${languageId}`, languageId, split: 'dev' as const, templateFamilyId,
      promptSha256: hash(`mechanism metadata placeholder ${index} ${languageId}`),
    }));
  }).flat() };
}
function changedPlan(change: (plan: Record<string, any>) => void) {
  const binding = fixture(), plan = structuredClone(createSyntheticCapPlan(binding));
  change(plan);
  assert.throws(() => validateSyntheticCapPlan(plan, binding));
}

test('protocol digest binds the full frozen policy and all three caps resolve unchanged', () => {
  const protocol = readFileSync(new URL('../research/synthetic-cap-feasibility/PROTOCOL.md', import.meta.url), 'utf8');
  assert.equal(protocol.charCodeAt(0) === 0xfeff, false);
  assert.equal(hash(protocol.replaceAll('\r\n', '\n')), SYNTHETIC_CAP_PROTOCOL_SHA256);
  const common = { endpoint: 'http://127.0.0.1/no-network', model: 'mechanism-only', protocol: 'openai-chat-completions' as const };
  assert.equal(resolveRawTextHttpConfig(common).maxTokens, 1024);
  assert.deepEqual(SYNTHETIC_CAP_ARMS.map(arm => resolveRawTextHttpConfig({ ...common, maxTokens: arm.maxTokens }).maxTokens),
    [256, 512, 1024]);
});

test('all 54 opportunities pair within prompt and balance cap position in each language', () => {
  const binding = fixture(), plan = createSyntheticCapPlan(binding);
  assert.equal(plan.prompts.length, 18);
  assert.equal(plan.planned.length, 54);
  assert.equal(new Set(plan.planned.map(row => row.opportunityId)).size, 54);
  for (const prompt of plan.prompts) {
    const rows = plan.planned.filter(row => row.promptId === prompt.promptId);
    assert.equal(rows.length, 3);
    assert.deepEqual(rows.map(row => row.capId).sort(), ['cap1024', 'cap256', 'cap512']);
    assert(rows.every(row => row.languageId === prompt.languageId));
  }
  for (const language of ['zh', 'en', 'ja'] as CapLanguageId[]) {
    const rows = plan.planned.filter(row => row.languageId === language);
    for (let position = 0; position < 3; position++) {
      for (const arm of SYNTHETIC_CAP_ARMS)
        assert.equal(rows.filter((row, index) => index % 3 === position && row.capId === arm.capId).length, 2);
    }
  }
  assert.equal(plan.status, 'NOT_RUN'); assert.equal(plan.execution, 'NOT_AUTHORIZED');
  assert.equal(plan.nativeCollector, 'NOT_CONNECTED');
  assert.match(plan.planId, /^scap-[a-f0-9]{64}$/);
  assert(plan.planned.every(row => /^op-[a-f0-9]{64}$/.test(row.opportunityId)));
  assert.deepEqual(validateSyntheticCapPlan(JSON.parse(JSON.stringify(plan)), binding), plan);
});

test('input order normalizes without changing the plan; manifest and prompt pins change all opportunity IDs', () => {
  const binding = fixture(), plan = createSyntheticCapPlan(binding);
  assert.deepEqual(createSyntheticCapPlan({ ...binding, prompts: [...binding.prompts].reverse() }), plan);
  for (const other of [
    { ...binding, datasetSha256: hash('different declared manifest') },
    { ...binding, prompts: binding.prompts.map((p, i) => i ? p : { ...p, promptSha256: hash('different declared prompt') }) },
  ]) {
    const changed = createSyntheticCapPlan(other);
    assert.notEqual(changed.planId, plan.planId);
    assert(changed.planned.every(row => !plan.planned.some(old => old.opportunityId === row.opportunityId)));
    assert.throws(() => validateSyntheticCapPlan(plan, other));
  }
});

test('metadata rejects missing languages, duplicate pairing, sealed/content fields and incomplete families', () => {
  const base = fixture();
  const invalid: unknown[] = [
    { ...base, prompts: base.prompts.slice(1) },
    { ...base, prompts: base.prompts.map((p, i) => i === 1 ? base.prompts[0] : p) },
    { ...base, prompts: base.prompts.map((p, i) => i ? p : { ...p, languageId: 'fr' }) },
    { ...base, prompts: base.prompts.map((p, i) => i ? p : { ...p, split: 'heldout' }) },
    { ...base, prompts: base.prompts.map((p, i) => i ? p : { ...p, text: 'not an allowed metadata field' }) },
    { ...base, prompts: base.prompts.map((p, i) => i ? p : { ...p, templateFamilyId: 'seventh-family' }) },
    { ...base, prompts: base.prompts.map((p, i) => i ? p : { ...p, promptSha256: 'unknown' }) },
    { ...base, datasetSha256: 'UNKNOWN' },
  ];
  for (const value of invalid) assert.throws(() => createSyntheticCapPlan(value as CapDatasetBinding));
});

test('plan validation refuses changed caps, pairing/order, IDs, pins and authorization-like state', () => {
  for (const change of [
    (p: Record<string, any>) => { p.caps[0].maxTokens = 128; },
    (p: Record<string, any>) => { p.caps.reverse(); },
    (p: Record<string, any>) => { p.planned.pop(); },
    (p: Record<string, any>) => { p.planned[1] = p.planned[0]; },
    (p: Record<string, any>) => { p.planned.reverse(); },
    (p: Record<string, any>) => { p.planned[0].opportunityId = 'native-request-like'; },
    (p: Record<string, any>) => { p.planned[0].languageId = 'en'; },
    (p: Record<string, any>) => { p.prompts.reverse(); },
    (p: Record<string, any>) => { p.protocolSha256 = hash('another protocol'); },
    (p: Record<string, any>) => { p.status = 'COMPLETE'; },
    (p: Record<string, any>) => { p.execution = 'AUTHORIZED'; },
    (p: Record<string, any>) => { p.nativeCollector = 'CONNECTED'; },
    (p: Record<string, any>) => { p.results = []; },
  ]) changedPlan(change);
});

test('plain-data inspection never runs getters, proxies or sparse-array lookups', () => {
  let callbacks = 0;
  const base = fixture();
  const getter = { datasetSha256: base.datasetSha256, get prompts() { callbacks++; return base.prompts; } };
  const proxy = new Proxy(base, { ownKeys() { callbacks++; return []; } });
  const sparse = [...base.prompts]; delete sparse[0];
  const arrayGetter = [...base.prompts];
  Object.defineProperty(arrayGetter, '0', { enumerable: true, get() { callbacks++; return base.prompts[0]; } });
  for (const binding of [getter, proxy, { ...base, prompts: sparse }, { ...base, prompts: arrayGetter }])
    assert.throws(() => createSyntheticCapPlan(binding));
  const plan = createSyntheticCapPlan(base);
  const planGetter = { ...plan, get planned() { callbacks++; return plan.planned; } };
  assert.throws(() => validateSyntheticCapPlan(planGetter, base));
  assert.equal(callbacks, 0);
});

test('returned copies are frozen independently of caller mutation; serialized JSON remains only a declaration', () => {
  const binding = structuredClone(fixture()), plan = createSyntheticCapPlan(binding), before = canonical(plan);
  Object.assign(binding.prompts[0]!, { promptSha256: hash('mutation after plan creation') });
  assert.equal(canonical(plan), before);
  assert(Object.isFrozen(plan) && Object.isFrozen(plan.prompts) && Object.isFrozen(plan.planned));
  assert(plan.prompts.every(Object.isFrozen) && plan.planned.every(Object.isFrozen) && plan.caps.every(Object.isFrozen));
  assert.throws(() => Object.assign(plan, { status: 'RAN' }));
  const reopened = validateSyntheticCapPlan(JSON.parse(JSON.stringify(plan)), fixture());
  assert.equal(reopened.status, 'NOT_RUN'); assert.equal(reopened.nativeCollector, 'NOT_CONNECTED');
});
