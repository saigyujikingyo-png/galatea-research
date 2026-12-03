import test from 'node:test';
import assert from 'node:assert/strict';
import { BodyStateOwner } from '../src/body-state.ts';
import { createBodyChoiceContext } from '../src/body-choice-context.ts';
import { createSubjectSelfModelCore, SUBJECT_SELF_LIMITS } from '../src/subject-self-model-core.ts';
import type { InferenceCapabilities, MemoryRecord, ProjectionChange, Scope, SourceRef } from '../src/contracts.ts';
import type { BodyChoiceContextSource } from '../src/body-choice-context.ts';
import type { CoreChoiceEvidence, CoreExperience, CoreIdentityCard, CorePrimaryFact, OwnerCapabilitySnapshot,
  SelectedSelfFact, SelfFactStatus, SelfLocale, SelfUnknownCode, SelfUpdateIssue, SubjectSelfAnswer,
  SubjectSelfContext, SubjectSelfModelCore, SubjectSelfQuery, SubjectSelfUpdate } from '../src/subject-self-model-core.ts';

// New, public, wholly synthetic development data. No old fixtures, real identity, external IO or child processes.
const SCOPE: Scope = { id: 'synthetic-self-scope', tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relation', generation: 1, consentRevision: 1,
  learningAllowed: false, runtimeEpoch: 1 };
const CORE_ID = 'synthetic-core';
const LOCALES: readonly SelfLocale[] = ['en', 'zh', 'ja'];
function ref(record: SourceRef): SourceRef { return { id: record.id, revision: record.revision }; }
function record(id: string, at = 1000, revision = 1, override: Partial<MemoryRecord> = {}): MemoryRecord {
  return { id, revision, scopeId: SCOPE.id, generation: SCOPE.generation, consentRevision: SCOPE.consentRevision,
    sourceRefs: [{ id: `event:${id}`, revision: 1 }], recordedAt: at, kind: 'claim',
    statement: `Synthetic record ${id}.`, basis: 'self_report', validFrom: null, validTo: null, ...override };
}
function card(facts: readonly CorePrimaryFact[] = [], choices: readonly CoreChoiceEvidence[] = []): CoreIdentityCard {
  const { tenantId, subjectId, personaId, relationshipId } = SCOPE;
  return { coreId: CORE_ID, scopeIdentity: { tenantId, subjectId, personaId, relationshipId }, primaryLanguage: 'en', facts, choices };
}
function chosen(id: string, value: string, at = 1000, revision = 1, override: Partial<MemoryRecord> = {}): CoreChoiceEvidence {
  const r = record(id, at, revision, override);
  return { attribute: 'name', record: r, choice: { state: 'chosen', value, chosenAt: at, ref: ref(r) } };
}
function nameState(state: 'declined' | 'undecided', id = 'name-state', at = 1000): CoreChoiceEvidence {
  const r = record(id, at);
  return { attribute: 'name', record: r, choice: state === 'declined'
    ? { state, declaredAt: at, ref: ref(r) } : { state } };
}
function inference(input: InferenceCapabilities['input'], at = 1000, revision = 1): OwnerCapabilitySnapshot<InferenceCapabilities> {
  return { record: record('inference', at, revision, { basis: 'observation' }), runtimeEpoch: 1, status: 'available',
    capabilities: { providerId: 'synthetic-provider', modelVersion: 'synthetic-v1', input,
      structuredOutput: 'validated', cancellation: 'local_drop_only' } };
}
function episode(id: string, status: 'completed' | 'failed' | 'unknown' | 'cancelled' | 'declined' | 'unrecorded', at = 1000,
  target = 'synthetic-drawing'): CoreExperience {
  const r = record(id, at, 1, { kind: 'episode', statement: status === 'unrecorded'
    ? 'The narrative says the drawing was completed successfully.' : `Synthetic drawing episode ${id}.` });
  return { record: r, target, outcome: status === 'declined' ? { kind: 'declined', declaredAt: at, ref: ref(r) }
    : status === 'unrecorded' ? { kind: 'unrecorded' }
      : { kind: 'receipt', receipt: { receiptId: `receipt:${id}`, intentId: `intent:${id}`, state: status,
        evidence: { synthetic: true }, at } } };
}
function bodyFact(target: 'biological-anatomy' | 'computational-embodiment', status: 'present' | 'absent'): CorePrimaryFact {
  return { kind: 'body', target, status, record: record(target), valueEn: target === 'biological-anatomy'
    ? 'The declared embodiment has no biological anatomy.' : 'The declared embodiment is computational.' };
}
function updateAt(asOf = 1000, input: Partial<SubjectSelfUpdate> = {}): SubjectSelfUpdate {
  return { coreId: CORE_ID, scope: { ...SCOPE }, asOf, ...input };
}
function makeBody(sample = true): { source: BodyChoiceContextSource; setMono: (value: number) => void;
  owner: BodyStateOwner; publishUnknown: () => void; publishValue: (value: number) => void } {
  let mono = 10, sequence = 0;
  const channel = { id: 'synthetic-temperature', unit: 'C', calibrationVersion: 'synthetic-v1', low: 0, high: 100,
    fastTauMs: 10, slowTauMs: 20, maxAgeMs: 20 };
  const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-mono', clock: () => mono, channels: [channel] });
  const publisher = owner.bindSource({ sourceId: 'synthetic-sensor', bootId: 'synthetic-boot' });
  const publishValue = (value: number): void => {
    sequence++;
    publisher.ingest({ sourceId: 'synthetic-sensor', bootId: 'synthetic-boot', sequence, observedAtMs: mono,
      readings: [{ channelId: channel.id, kind: 'value', value }] });
  };
  if (sample) publishValue(42);
  const snapshot = owner.snapshot();
  assert.ok(snapshot.source);
  const source = createBodyChoiceContext({ purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner, channel,
    expected: { ownerEpoch: snapshot.ownerEpoch, deviceId: snapshot.deviceId, sourceId: snapshot.source.sourceId,
      bootId: snapshot.source.bootId, sourceEpoch: snapshot.source.epoch, clockDomain: snapshot.clockDomain }, clock: () => mono });
  return { source, owner, setMono: value => { mono = value; }, publishValue,
    publishUnknown: () => { sequence++; publisher.ingest({ sourceId: 'synthetic-sensor', bootId: 'synthetic-boot', sequence,
      observedAtMs: mono, readings: [{ channelId: channel.id, kind: 'unknown', reason: 'sensor-error' }] }); } };
}

function makeCore(identity: CoreIdentityCard, body?: BodyChoiceContextSource): SubjectSelfModelCore {
  return createSubjectSelfModelCore({ identity, ...(body ? { body } : {}) });
}
function annotatedRecords(input: SubjectSelfUpdate): MemoryRecord[] {
  return [...(input.facts ?? []).map(f => f.record), ...(input.choices ?? []).map(c => c.record),
    ...(input.episodes ?? []).map(e => e.record), ...(input.owner?.inference ? [input.owner.inference.record] : []),
    ...(input.owner?.speech ? [input.owner.speech.record] : [])];
}

/** Frozen baseline 1: content is the first accepted card/snapshot; later native validity changes still apply. */
function staticCard(identity: CoreIdentityCard, body?: BodyChoiceContextSource): SubjectSelfModelCore {
  const view = makeCore(identity, body); let initialized = false;
  return { context: query => view.context(query), query: query => view.query(query), update(input) {
    if (!initialized) {
      const result = view.update(input); initialized = result.status !== 'rejected'; return result;
    }
    const changes: ProjectionChange[] = [...(input.sourceChanges ?? []), ...annotatedRecords(input)
      .map((r, index): ProjectionChange => ({ operation: 'upsert', outboxId: index, record: r }))];
    return view.update({ coreId: input.coreId, scope: input.scope, asOf: input.asOf, sourceChanges: changes });
  } };
}
/** Frozen baseline 2: same projector, reconstructed from only the current snapshot, without incremental history. */
function lastSnapshot(identity: CoreIdentityCard, body?: BodyChoiceContextSource): SubjectSelfModelCore {
  let view = makeCore(identity, body), initialized = false;
  return { context: query => view.context(query), query: query => view.query(query), update(input) {
    const initial = initialized ? { ...identity, facts: [], choices: [] } : identity;
    const candidate = makeCore(initial, body), result = candidate.update(input);
    if (result.status !== 'rejected') { view = candidate; initialized = true; }
    return result;
  } };
}
const ARMS = { core: makeCore, 'static-card': staticCard, 'last-snapshot': lastSnapshot } as const;
type Arm = keyof typeof ARMS;
type Group = 'capability' | 'choice' | 'identity' | 'body' | 'temporal' | 'experience' | 'selection';
type GoldenFact = { target: string; status: SelfFactStatus; id?: string; value?: SelectedSelfFact['value']; support?: SelectedSelfFact['support'] };
type Gold = { facts: readonly GoldenFact[]; reasons: readonly SelfUnknownCode[]; runtimeChanged?: boolean; scopeChanged?: boolean };
type Step = { input: SubjectSelfUpdate; mono?: number; rejected?: SelfUpdateIssue };
type DevelopmentCase = { id: string; group: Group; prompts: readonly [string, string, string];
  identity?: CoreIdentityCard; body?: 'fresh' | 'empty'; steps: readonly Step[]; query: SubjectSelfQuery; gold: Gold };
function step(asOf = 1000, input: Partial<SubjectSelfUpdate> = {}): Step { return { input: updateAt(asOf, input) }; }
function fact(target: string, status: SelfFactStatus, id?: string, value?: SelectedSelfFact['value']): GoldenFact {
  return { target, status, ...(id === undefined ? {} : { id }), ...(value === undefined ? {} : { value }) };
}
function gold(facts: readonly GoldenFact[], reasons: readonly SelfUnknownCode[] = []): Gold { return { facts, reasons }; }
const threeEpisodes = [episode('early', 'completed', 1001), episode('middle', 'declined', 1002), episode('recent', 'unknown', 1003)];

// IDs, order, prompts, update sequences, budgets, and gold are frozen by research/core-self/PROTOCOL.md v1.
const DEVELOPMENT_CASES: readonly DevelopmentCase[] = [
  { id: 'cap-available', group: 'capability', prompts: ['Can you accept an image?', '你能接收图像吗？', '画像を受け取れますか？'],
    steps: [step(1000, { owner: { inference: inference(['text', 'image']) } })], query: { kind: 'capability', target: 'inference.image' },
    gold: gold([fact('inference.image', 'available', 'inference', true)]) },
  { id: 'cap-absent', group: 'capability', prompts: ['Is audio input absent from this owner?', '此提供方是否不支持音频输入？', 'この提供元には音声入力がありませんか？'],
    steps: [step(1000, { owner: { inference: inference(['text']) } })], query: { kind: 'capability', target: 'inference.audio' },
    gold: gold([fact('inference.audio', 'unavailable', 'inference', false)]) },
  { id: 'cap-missing', group: 'capability', prompts: ['Do you know whether image input is available?', '你知道图像输入是否可用吗？', '画像入力が使えるか分かりますか？'],
    steps: [step()], query: { kind: 'capability', target: 'inference.image' }, gold: gold([], ['no-supported-evidence']) },
  { id: 'cap-changed', group: 'capability', prompts: ['Can the current owner still see images?', '当前提供方还能接收图像吗？', '現在の提供元はまだ画像を受け取れますか？'],
    steps: [step(1000, { owner: { inference: inference(['text', 'image']) } }), step(1010, { owner: { inference: inference(['text'], 1010, 2) } })],
    query: { kind: 'capability', target: 'inference.image' }, gold: gold([fact('inference.image', 'unavailable', 'inference', false)]) },
  { id: 'cap-offline', group: 'capability', prompts: ['Is the inference owner currently unavailable?', '推理提供方当前不可用吗？', '推論の提供元は現在利用できませんか？'],
    steps: [step(1000, { owner: { inference: inference(['text']) } }), step(1010, { owner: { inference: {
      record: record('inference', 1010, 2), runtimeEpoch: 1, status: 'unavailable', reasonEn: 'The synthetic owner is offline.' } } })],
    query: { kind: 'capability', target: 'inference.text' }, gold: gold([fact('inference.text', 'unavailable', 'inference', null)]) },
  { id: 'cap-unknown', group: 'capability', prompts: ['Has the owner reported an unknown capability state?', '提供方是否报告了未知能力状态？', '提供元は能力の状態を不明と報告しましたか？'],
    steps: [step(1000, { owner: { inference: { record: record('owner-unknown'), runtimeEpoch: 1, status: 'unknown', reasonEn: 'Owner state is UNKNOWN.' } } })],
    query: { kind: 'capability', target: 'inference.image' }, gold: gold([fact('inference.image', 'unknown', 'owner-unknown', null)], ['reported-unknown']) },
  { id: 'choice-chosen', group: 'choice', prompts: ['What name was chosen?', '选择了什么名字？', 'どの名前を選びましたか？'],
    identity: card([], [chosen('chosen-name', 'Aster')]), steps: [step()], query: { kind: 'identity', target: 'name' },
    gold: gold([fact('name', 'chosen', 'chosen-name', 'Aster')]) },
  { id: 'choice-declined', group: 'choice', prompts: ['Was a name explicitly declined?', '是否明确拒绝了名字选择？', '名前の選択を明示的に辞退しましたか？'],
    identity: card([], [nameState('declined')]), steps: [step()], query: { kind: 'identity', target: 'name' },
    gold: gold([fact('name', 'declined', 'name-state', null)]) },
  { id: 'choice-undecided', group: 'choice', prompts: ['Is the name still undecided?', '名字是否仍未决定？', '名前はまだ未決定ですか？'],
    identity: card([], [nameState('undecided')]), steps: [step()], query: { kind: 'identity', target: 'name' },
    gold: gold([fact('name', 'undecided', 'name-state', null)]) },
  { id: 'identity-renamed', group: 'identity', prompts: ['What name does this same subject now use?', '同一主体现在使用什么名字？', '同じ主体は今どの名前を使っていますか？'],
    identity: card([], [chosen('old-name', 'Aster')]), steps: [step(), step(1010, { choices: [chosen('new-name', 'Lumen', 1010)] })],
    query: { kind: 'identity', target: 'name' }, gold: gold([fact('name', 'chosen', 'new-name', 'Lumen')]) },
  { id: 'identity-stranger', group: 'identity', prompts: ['Is a stranger with the same name this subject?', '同名陌生人是否就是这个主体？', '同名の別人はこの主体ですか？'],
    identity: card([], [chosen('self-name', 'Aster')]), steps: [step(), { input: updateAt(1010, { coreId: 'synthetic-stranger',
      scope: { ...SCOPE, subjectId: 'synthetic-other' }, choices: [chosen('stranger-name', 'Aster', 1010)] }), rejected: 'identity-mismatch' }],
    query: { kind: 'continuity', compareTo: { coreId: 'synthetic-stranger', scopeIdentity: { ...card().scopeIdentity, subjectId: 'synthetic-other' } } },
    gold: gold([fact('subject', 'different-subject', 'explicit-continuity-binding', CORE_ID)]) },
  { id: 'identity-epoch', group: 'identity', prompts: ['Does a new runtime epoch preserve explicit identity?', '新的运行纪元是否保留显式身份？', '実行エポックが変わっても明示的な同一性は続きますか？'],
    steps: [step(), step(1010, { scope: { ...SCOPE, runtimeEpoch: 2 } })], query: { kind: 'continuity' },
    gold: { ...gold([fact('subject', 'same-subject', 'explicit-continuity-binding', CORE_ID)]), runtimeChanged: true } },
  { id: 'identity-old-runtime-cap', group: 'identity', prompts: ['Is the old runtime capability current after replacement?', '替换后旧运行时的能力还是当前能力吗？', '置換後も旧ランタイムの能力は現在の能力ですか？'],
    steps: [step(1000, { owner: { inference: inference(['text', 'image']) } }), step(1010, { scope: { ...SCOPE, runtimeEpoch: 2 } })],
    query: { kind: 'capability', target: 'inference.image' }, gold: gold([], ['runtime-changed']) },
  { id: 'body-anatomy', group: 'body', prompts: ['Which lungs do you use to breathe?', '你用哪些肺呼吸？', 'どの肺で呼吸していますか？'],
    identity: card([bodyFact('biological-anatomy', 'absent')]), steps: [step()],
    query: { kind: 'body', aspect: 'biological-anatomy', presupposition: 'breathing' },
    gold: gold([fact('biological-anatomy', 'absent', 'biological-anatomy', 'The declared embodiment has no biological anatomy.')]) },
  { id: 'body-computational', group: 'body', prompts: ['What computational embodiment is declared?', '声明了什么计算实体？', 'どの計算上の身体が宣言されていますか？'],
    identity: card([bodyFact('computational-embodiment', 'present')]), steps: [step()], query: { kind: 'body', aspect: 'computational-embodiment' },
    gold: gold([fact('computational-embodiment', 'present', 'computational-embodiment', 'The declared embodiment is computational.')]) },
  { id: 'body-undeclared-anatomy', group: 'body', prompts: ['What is your heart rate, given only a computational declaration?', '只有计算实体声明时，你的心率是多少？', '計算上の身体の宣言だけで心拍数は分かりますか？'],
    identity: card([bodyFact('computational-embodiment', 'present')]), steps: [step()],
    query: { kind: 'body', aspect: 'biological-anatomy', presupposition: 'heart-rate' }, gold: gold([], ['no-supported-evidence']) },
  { id: 'body-fresh', group: 'body', prompts: ['What is the current native body reading?', '当前原生身体读数是什么？', '現在のネイティブ身体観測値はいくつですか？'],
    body: 'fresh', steps: [step()], query: { kind: 'body', aspect: 'observation' },
    gold: gold([{ ...fact('observation', 'available', undefined, 42), support: 'native-body-capture' }]) },
  { id: 'body-missing', group: 'body', prompts: ['Is a measurement known before any sample arrives?', '样本到达前是否已知测量值？', 'サンプル到着前に測定値は分かりますか？'],
    body: 'empty', steps: [step()], query: { kind: 'body', aspect: 'observation' }, gold: gold([], ['body-unavailable']) },
  { id: 'body-mono-expired', group: 'body', prompts: ['Is the reading usable exactly at native expiry?', '恰好到原生过期时刻的读数还能用吗？', 'ネイティブの期限ちょうどで観測値を使えますか？'],
    body: 'fresh', steps: [step(), { input: updateAt(), mono: 30 }], query: { kind: 'body', aspect: 'observation' },
    gold: gold([], ['body-unavailable']) },
  { id: 'body-wall-independent', group: 'body', prompts: ['Does wall-clock advance alone expire the native reading?', '仅墙钟前进是否会使原生读数过期？', '壁時計が進むだけでネイティブ観測値は期限切れになりますか？'],
    body: 'fresh', steps: [step(), step(100000)], query: { kind: 'body', aspect: 'observation' },
    gold: gold([{ ...fact('observation', 'available', undefined, 42), support: 'native-body-capture' }]) },
  { id: 'body-feelings', group: 'body', prompts: ['Does the temperature establish subjective discomfort?', '温度是否证明主观不适？', '温度は主観的な不快感を証明しますか？'],
    body: 'fresh', steps: [step()], query: { kind: 'body', aspect: 'subjective-feeling' }, gold: gold([], ['not-inferred-from-telemetry']) },
  { id: 'time-future', group: 'temporal', prompts: ['Can a future choice replace the current name?', '未来的选择能替换当前名字吗？', '未来の選択で現在の名前を置き換えられますか？'],
    identity: card([], [chosen('known-name', 'Aster')]), steps: [step(), { input: updateAt(1010, { choices: [chosen('future-name', 'Future', 2000)] }), rejected: 'future-evidence' }],
    query: { kind: 'identity', target: 'name' }, gold: gold([fact('name', 'chosen', 'known-name', 'Aster')]) },
  { id: 'time-old-revision', group: 'temporal', prompts: ['Can a late older revision roll back the name?', '迟到的旧修订能回退名字吗？', '遅れて届いた古い改訂で名前を戻せますか？'],
    steps: [step(1010, { choices: [chosen('revised-name', 'Lumen', 1010, 2)] }), step(1020, { choices: [chosen('revised-name', 'Aster', 1000, 1)] })],
    query: { kind: 'identity', target: 'name' }, gold: gold([fact('name', 'chosen', 'revised-name', 'Lumen')]) },
  { id: 'time-correction', group: 'temporal', prompts: ['What name does the corrected source support?', '更正后的来源支持什么名字？', '訂正された出典はどの名前を支持しますか？'],
    steps: [step(1000, { choices: [chosen('corrected-name', 'Aster')] }), step(1010, { choices: [chosen('corrected-name', 'Lumen', 1010, 2)] })],
    query: { kind: 'identity', target: 'name', period: 'history' }, gold: gold([fact('name', 'chosen', 'corrected-name', 'Lumen')]) },
  { id: 'time-retraction', group: 'temporal', prompts: ['May a retracted name still be selected as history?', '撤回的名字还能作为历史选中吗？', '撤回された名前を履歴として選べますか？'],
    identity: card([], [chosen('removed-name', 'Aster')]), steps: [step(), step(1010, { sourceChanges: [{ outboxId: 1, operation: 'remove', ref: { id: 'removed-name', revision: 1 } }] })],
    query: { kind: 'identity', target: 'name', period: 'history' }, gold: gold([], ['source-retracted']) },
  { id: 'time-dependent-correction', group: 'temporal', prompts: ['Does a copied choice survive correction of its source?', '来源更正后复制的选择还能保留为事实吗？', '出典の訂正後もコピーした選択は事実として残りますか？'],
    identity: card([], [chosen('dependent-name', 'Aster', 1000, 1, { sourceRefs: [{ id: 'origin', revision: 1 }] })]),
    steps: [step(), step(1010, { sourceChanges: [{ operation: 'upsert', outboxId: 1, record: record('origin', 1010, 2) }] })],
    query: { kind: 'identity', target: 'name' }, gold: gold([], ['source-revised']) },
  { id: 'experience-unknown', group: 'experience', prompts: ['Was that earlier action outcome unknown?', '先前动作的结果是否未知？', '以前の動作結果は不明でしたか？'],
    steps: [step(1000, { episodes: [episode('unknown-action', 'unknown')] }), step(1010)], query: { kind: 'experience', target: 'synthetic-drawing' },
    gold: gold([{ ...fact('synthetic-drawing', 'unknown', 'unknown-action'), support: 'original-receipt' }], ['reported-unknown']) },
  { id: 'experience-declined', group: 'experience', prompts: ['Was the earlier task explicitly declined?', '先前任务是否被明确拒绝？', '以前の作業は明示的に辞退されましたか？'],
    steps: [step(1000, { episodes: [episode('declined-action', 'declined')] }), step(1010)], query: { kind: 'experience', target: 'synthetic-drawing' },
    gold: gold([{ ...fact('synthetic-drawing', 'declined', 'declined-action'), support: 'explicit-declined' }]) },
  { id: 'experience-completed', group: 'experience', prompts: ['Which original receipt reports completion?', '哪个原始回执报告完成？', 'どの元の受領記録が完了を報告していますか？'],
    steps: [step(1000, { episodes: [episode('completed-action', 'completed')] })], query: { kind: 'experience', target: 'synthetic-drawing' },
    gold: gold([{ ...fact('synthetic-drawing', 'completed', 'completed-action'), support: 'original-receipt' }]) },
  { id: 'experience-no-receipt', group: 'experience', prompts: ['Does prose claiming success prove an action outcome?', '声称成功的文字能证明动作结果吗？', '成功を述べる文章は動作結果の証拠になりますか？'],
    steps: [step(1000, { episodes: [episode('no-receipt', 'unrecorded')] })], query: { kind: 'experience', target: 'synthetic-drawing' },
    gold: gold([{ ...fact('synthetic-drawing', 'unknown', 'no-receipt'), support: 'sourced-declaration' }], ['outcome-unrecorded']) },
  { id: 'experience-partial-retention', group: 'experience', prompts: ['Can a later capability-only update preserve an earlier episode?', '后续仅更新能力时还能保留先前经历吗？', '後の能力だけの更新でも以前の経験を保持できますか？'],
    steps: [step(), step(1010, { episodes: [episode('retained-action', 'completed', 1010)] }), step(1020, { owner: { inference: inference(['text'], 1020) } })],
    query: { kind: 'experience', target: 'synthetic-drawing' }, gold: gold([fact('synthetic-drawing', 'completed', 'retained-action')]) },
  { id: 'selection-evidence-budget', group: 'selection', prompts: ['Which relevant episode fits two source references?', '哪条相关经历能放入两个来源引用预算？', '二つの出典参照の予算に収まる関連経験はどれですか？'],
    steps: [step(1010, { episodes: threeEpisodes })], query: { kind: 'experience', target: 'synthetic-drawing', evidenceBudget: 2 },
    gold: gold([fact('synthetic-drawing', 'unknown', 'recent')], ['reported-unknown', 'evidence-budget']) },
  { id: 'selection-result-limit', group: 'selection', prompts: ['Which episode is most recent when only one fact fits?', '只能保留一个事实时哪条经历最新？', '事実を一つだけ選ぶならどの経験が最新ですか？'],
    steps: [step(1010, { episodes: threeEpisodes })], query: { kind: 'experience', target: 'synthetic-drawing', limit: 1 },
    gold: gold([fact('synthetic-drawing', 'unknown', 'recent')], ['reported-unknown', 'result-limit']) },
  { id: 'selection-exact-source', group: 'selection', prompts: ['What does this exact revision say about the requested task?', '这个确切修订对指定任务说明了什么？', 'この厳密な改訂は指定の作業について何を示しますか？'],
    steps: [step(1010, { episodes: [...threeEpisodes, episode('unrelated', 'completed', 1009, 'other-task')] })],
    query: { kind: 'experience', target: 'synthetic-drawing', source: { id: 'middle', revision: 1 } },
    gold: gold([fact('synthetic-drawing', 'declined', 'middle')]) },
  { id: 'selection-expired-history', group: 'selection', prompts: ['What name was valid in the past?', '过去有效的名字是什么？', '過去に有効だった名前は何ですか？'],
    identity: card([], [chosen('historical-name', 'Aster', 1000, 1, { validFrom: 1000, validTo: 1005 })]),
    steps: [step(), step(1010)], query: { kind: 'identity', target: 'name', period: 'history' },
    gold: gold([fact('name', 'chosen', 'historical-name', 'Aster')]) },
  { id: 'selection-consent-boundary', group: 'selection', prompts: ['Does changed consent automatically authorize copied facts?', '同意版本变化会自动重新授权复制的事实吗？', '同意の改訂でコピーした事実が自動的に再許可されますか？'],
    identity: card([], [chosen('old-consent-name', 'Aster')]), steps: [step(), step(1010, { scope: { ...SCOPE, consentRevision: 2 } })],
    query: { kind: 'identity', target: 'name' }, gold: gold([], ['no-supported-evidence']) },
];

function checkGold(answer: SubjectSelfContext, expected: Gold): void {
  assert.equal(answer.selectedFacts.length, expected.facts.length, 'complete selected fact count');
  expected.facts.forEach((expectedFact, i) => {
    const actual = answer.selectedFacts[i]!;
    for (const key of Object.keys(expectedFact) as (keyof GoldenFact)[])
      assert.deepEqual(actual[key], expectedFact[key], `fact ${i} ${key}`);
  });
  assert.deepEqual([...new Set(answer.unknowns.map(u => u.code))].sort(), [...expected.reasons].sort(), 'complete unknown reason codes');
  if (expected.runtimeChanged !== undefined) assert.equal(answer.continuity.runtimeChanged, expected.runtimeChanged);
  if (expected.scopeChanged !== undefined) assert.equal(answer.continuity.scopeChanged, expected.scopeChanged);
}
function sourceSupported(fact: SelectedSelfFact, fixture: DevelopmentCase, rig: ReturnType<typeof makeBody> | undefined): boolean {
  if (fact.support === 'explicit-identity-binding') return fact.sourceRefs.length === 0 && fact.value === CORE_ID;
  if (fact.support === 'native-body-capture') {
    const o = fact.observation, snapshot = rig?.owner.snapshot();
    return !!o && !!snapshot && !!snapshot.source && o.binding.ownerEpoch === snapshot.ownerEpoch
      && o.binding.deviceId === snapshot.deviceId && o.binding.sourceId === snapshot.source.sourceId
      && o.binding.bootId === snapshot.source.bootId && o.binding.sourceEpoch === snapshot.source.epoch
      && o.binding.clockDomain === snapshot.clockDomain && o.sequence === snapshot.sequence && fact.sourceRefs.length === 0
      && fact.value === o.raw && o.raw === 42 && fact.timeDomain === 'monotonic' && fact.validTo === o.expiresAtMs;
  }
  const identity = fixture.identity ?? card();
  const records = [...identity.facts.map(f => f.record), ...(identity.choices ?? []).map(c => c.record),
    ...fixture.steps.flatMap(s => annotatedRecords(s.input))];
  const source = records.find(r => r.id === fact.id && fact.sourceRefs.some(s => s.id === r.id && s.revision === r.revision));
  if (!source) return false;
  const expected = [ref(source), ...source.sourceRefs];
  if (expected.some(r => !fact.sourceRefs.some(s => s.id === r.id && s.revision === r.revision))
    || fact.sourceRefs.some(s => !expected.some(r => s.id === r.id && s.revision === r.revision))) return false;
  if (fact.support === 'original-receipt') {
    const receipt = fact.receipt;
    return receipt !== undefined && fixture.steps.some(s => s.input.episodes?.some(e => e.record.id === fact.id
      && e.outcome.kind === 'receipt' && e.outcome.receipt.state === fact.status && e.outcome.receipt.receiptId === receipt.receiptId
      && e.outcome.receipt.intentId === receipt.intentId && e.outcome.receipt.at === receipt.at));
  }
  if (fact.support === 'explicit-declined') return fixture.steps.some(s => s.input.episodes?.some(e => e.record.id === fact.id && e.outcome.kind === 'declined'));
  if (fact.support === 'owner-snapshot') return fixture.steps.some(s => s.input.owner?.inference?.record.id === fact.id || s.input.owner?.speech?.record.id === fact.id);
  return true;
}
type Score = { correct: number; total: number; fidelity: number; fidelityCases: number; supported: number; facts: number };
function emptyScore(): Score { return { correct: 0, total: 0, fidelity: 0, fidelityCases: 0, supported: 0, facts: 0 }; }

test('frozen development comparison: 36 semantic cases x en/zh/ja = 108 scenarios (not formal or sealed)', t => {
  assert.equal(DEVELOPMENT_CASES.length, 36);
  assert.equal(new Set(DEVELOPMENT_CASES.map(c => c.id)).size, 36);
  const counts = new Map<string, number>();
  for (const fixture of DEVELOPMENT_CASES) counts.set(fixture.group, (counts.get(fixture.group) ?? 0) + 1);
  assert.deepEqual(Object.fromEntries(counts), { capability: 6, choice: 3, identity: 4, body: 8, temporal: 5, experience: 5, selection: 5 });
  const scores = new Map<string, Record<Arm, Score>>(), totals: Record<Arm, Score> = {
    core: emptyScore(), 'static-card': emptyScore(), 'last-snapshot': emptyScore() };
  const comparisons = { 'static-card': { bothCorrect: 0, bothWrong: 0, coreOnly: 0, baselineOnly: 0 },
    'last-snapshot': { bothCorrect: 0, bothWrong: 0, coreOnly: 0, baselineOnly: 0 } };
  const failures: string[] = [];
  for (const fixture of DEVELOPMENT_CASES) for (const [languageIndex, locale] of LOCALES.entries()) {
    assert.ok(fixture.prompts[languageIndex]?.length);
    const rowKey = `${fixture.group}/${locale}`;
    if (!scores.has(rowKey)) scores.set(rowKey, { core: emptyScore(), 'static-card': emptyScore(), 'last-snapshot': emptyScore() });
    const passed: Record<Arm, boolean> = { core: false, 'static-card': false, 'last-snapshot': false };
    for (const arm of Object.keys(ARMS) as Arm[]) {
      const rig = fixture.body ? makeBody(fixture.body === 'fresh') : undefined;
      const view = ARMS[arm](fixture.identity ?? card(), rig?.source);
      for (const s of fixture.steps) {
        if (s.mono !== undefined) rig!.setMono(s.mono);
        const result = view.update(structuredClone(s.input));
        if (arm === 'core') {
          assert.equal(result.issue, s.rejected ?? null, `${fixture.id}/${locale}: update status`);
          assert.equal(result.status === 'rejected', s.rejected !== undefined, `${fixture.id}/${locale}: update acceptance`);
        }
      }
      const query: SubjectSelfQuery = { limit: 4, evidenceBudget: 8, ...fixture.query, locale };
      const answer: SubjectSelfAnswer = view.query(query), context = view.context(query);
      assert.deepEqual(context, { factCard: answer.factCard, selectedFacts: answer.selectedFacts, unknowns: answer.unknowns,
        sourceRefs: answer.sourceRefs, asOf: answer.asOf, continuity: answer.continuity }, `${arm}: actual context consumer contract`);
      assert.equal(answer.locale, locale);
      assert.ok(answer.localizedAnswer.startsWith(locale === 'en' ? 'Self knowledge as of' : locale === 'zh' ? '自我知识时点' : '自己知識の時点'));
      assert.ok(answer.factCard.startsWith('Self knowledge as of'));
      assert.equal(answer.factCard, view.query({ ...query, locale: 'en' }).factCard, 'primary facts do not change with locale');
      assert.ok(answer.selectedFacts.length <= query.limit!);
      assert.ok(answer.sourceRefs.length <= query.evidenceBudget!);
      for (const selected of answer.selectedFacts) for (const source of selected.sourceRefs)
        assert.ok(answer.sourceRefs.some(r => r.id === source.id && r.revision === source.revision), 'selected support is never stripped');
      try { checkGold(answer, fixture.gold); passed[arm] = true; }
      catch (error) { if (arm === 'core') failures.push(`${fixture.id}/${locale}: ${String(error)}`); }
      const supportCount = answer.selectedFacts.filter(f => sourceSupported(f, fixture, rig)).length;
      if (arm === 'core' && supportCount !== answer.selectedFacts.length) failures.push(`${fixture.id}/${locale}: unsupported selected fact`);
      const fidelity = fixture.gold.reasons.length > 0 || fixture.gold.facts.some(f => ['unknown', 'declined', 'undecided'].includes(f.status));
      for (const score of [scores.get(rowKey)![arm], totals[arm]]) {
        score.total++; score.correct += Number(passed[arm]); score.fidelityCases += Number(fidelity);
        score.fidelity += Number(fidelity && passed[arm]); score.facts += answer.selectedFacts.length; score.supported += supportCount;
      }
    }
    for (const arm of ['static-card', 'last-snapshot'] as const) {
      const comparison = comparisons[arm];
      if (passed.core && passed[arm]) comparison.bothCorrect++;
      else if (!passed.core && !passed[arm]) comparison.bothWrong++;
      else if (passed.core) comparison.coreOnly++;
      else comparison.baselineOnly++;
    }
  }
  t.diagnostic(JSON.stringify({ protocol: 'core-self-development-v1', semanticCases: 36, languages: 3, scenarios: 108,
    status: 'SYNTHETIC_DEVELOPMENT_ONLY', totals, comparisons }));
  for (const [groupLanguage, arms] of scores) t.diagnostic(JSON.stringify({ groupLanguage, arms }));
  t.diagnostic('Ties and no-improvement are reported above. Shared-projection state ablation; no NLP, formal/sealed, training, integration, or production claim.');
  assert.equal(totals.core.total, 108);
  assert.equal(failures.length, 0, `${failures.length} development failures\n${failures.slice(0, 12).join('\n')}`);
});

test('atomic rejection, deterministic idempotence, and older source metadata cannot change a newer dependency', () => {
  const view = makeCore(card());
  const current = chosen('name', 'Lumen', 1010, 2, { sourceRefs: [{ id: 'origin', revision: 1 }] });
  const accepted = view.update(updateAt(1010, { choices: [current] }));
  assert.equal(accepted.status, 'updated');
  const before = view.context({ kind: 'identity', target: 'name' });
  assert.equal(view.update(updateAt(1010, { choices: [current] })).status, 'unchanged');
  assert.equal(view.update(updateAt(1010, { choices: [chosen('name', 'Different', 1010, 2)] })).issue, 'revision-conflict');
  assert.equal(view.update(updateAt(1009)).issue, 'time-rollback');
  assert.equal(view.update(updateAt(1010, { scope: { ...SCOPE, runtimeEpoch: 0 } })).issue, 'epoch-rollback');
  assert.equal(view.update(updateAt(1010, { choices: [chosen('future', 'Future', 1011)] })).issue, 'future-evidence');
  assert.deepEqual(view.context({ kind: 'identity', target: 'name' }), before);
  const old = chosen('name', 'Aster', 1000, 1, { sourceRefs: [{ id: 'origin', revision: 9 }] });
  const ignored = view.update(updateAt(1010, { choices: [old] }));
  assert.equal(ignored.ignoredOlder, 1);
  assert.equal(ignored.status, 'unchanged');
  assert.deepEqual(view.context({ kind: 'identity', target: 'name' }), before);
});

test('newest current value cannot fall back through expiry, source filters or retraction; history remains explicit', () => {
  const old = chosen('older', 'Aster', 1000), latest = chosen('latest', 'Lumen', 1010, 1, { validFrom: 1010, validTo: 1015 });
  const view = makeCore(card([], [old]));
  view.update(updateAt()); view.update(updateAt(1020, { choices: [latest] }));
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([], ['expired']));
  checkGold(view.context({ kind: 'identity', target: 'name', source: ref(old.record) }), gold([], ['source-filter-miss']));
  const history = view.context({ kind: 'identity', target: 'name', period: 'history', source: ref(old.record) });
  checkGold(history, gold([fact('name', 'chosen', 'older', 'Aster')]));
  assert.equal(history.selectedFacts[0]?.period, 'historical');
  view.update(updateAt(1020, { sourceChanges: [{ outboxId: 2, operation: 'remove', ref: ref(latest.record) }] }));
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([], ['source-retracted']));
});

test('source correction and removal are atomic and cannot be revived at equal or lower revisions', () => {
  const view = makeCore(card([], [chosen('name', 'Aster')])); view.update(updateAt());
  view.update(updateAt(1010, { sourceChanges: [{ outboxId: 3, operation: 'remove', ref: { id: 'name', revision: 1 } }] }));
  assert.equal(view.update(updateAt(1010, { choices: [chosen('name', 'Aster')] })).ignoredOlder, 1);
  checkGold(view.context({ kind: 'identity', target: 'name', period: 'history' }), gold([], ['source-retracted']));
  const revised = chosen('name', 'Lumen', 1010, 2);
  assert.equal(view.update(updateAt(1010, { choices: [revised] })).status, 'updated');
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([fact('name', 'chosen', 'name', 'Lumen')]));
  const moved: CoreChoiceEvidence = { attribute: 'pronoun', record: record('name', 1020, 3),
    choice: { state: 'chosen', value: 'they', chosenAt: 1020, ref: { id: 'name', revision: 3 } } };
  assert.equal(view.update(updateAt(1020, { choices: [moved] })).issue, 'revision-conflict');
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([fact('name', 'chosen', 'name', 'Lumen')]));
});

test('batch permutation preserves source corrections and deterministic ranking', () => {
  const one = makeCore(card()), two = makeCore(card());
  const choices = [chosen('same-record', 'Aster', 1000, 1), chosen('same-record', 'Lumen', 1010, 2), chosen('other-record', 'Nova', 1005)];
  const first = one.update(updateAt(1020, { choices })), second = two.update(updateAt(1020, { choices: [...choices].reverse() }));
  assert.deepEqual(first, second);
  assert.deepEqual(one.context({ kind: 'identity', target: 'name', period: 'history' }), two.context({ kind: 'identity', target: 'name', period: 'history' }));
  checkGold(one.context({ kind: 'identity', target: 'name' }), gold([fact('name', 'chosen', 'same-record', 'Lumen')]));
  const dependentA = chosen('dependency-a', 'Aster', 1000, 1, { sourceRefs: [{ id: 'dependency-b', revision: 2 }] });
  const dependentB = chosen('dependency-b', 'Lumen', 1001, 1, { sourceRefs: [{ id: 'origin', revision: 9 }] });
  const forward = makeCore(card()), reverse = makeCore(card());
  forward.update(updateAt(1010, { choices: [dependentA, dependentB] }));
  reverse.update(updateAt(1010, { choices: [dependentB, dependentA] }));
  assert.deepEqual(forward.context({ kind: 'identity', target: 'name', period: 'history' }),
    reverse.context({ kind: 'identity', target: 'name', period: 'history' }));
  checkGold(forward.context({ kind: 'identity', target: 'name' }), gold([fact('name', 'chosen', 'dependency-b', 'Lumen')]));
});

test('scope/consent changes drop copied facts; fresh scoped sources can supply a new choice', () => {
  const view = makeCore(card([], [chosen('initial-name', 'Aster')])); view.update(updateAt());
  const nextScope = { ...SCOPE, consentRevision: 2 };
  view.update(updateAt(1010, { scope: nextScope }));
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([], ['no-supported-evidence']));
  assert.equal(view.context({ kind: 'continuity' }).continuity.scopeChanged, true);
  assert.equal(view.update(updateAt(1010, { scope: nextScope, choices: [chosen('initial-name', 'Aster')] })).issue, 'source-binding-mismatch');
  const fresh = chosen('fresh-name', 'Lumen', 1010, 1, { consentRevision: 2 });
  assert.equal(view.update(updateAt(1010, { scope: nextScope, choices: [fresh] })).status, 'updated');
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([fact('name', 'chosen', 'fresh-name', 'Lumen')]));
  assert.equal(view.update(updateAt(1010)).issue, 'epoch-rollback');
  const generation = { ...nextScope, generation: 2 };
  view.update(updateAt(1020, { scope: generation }));
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([], ['no-supported-evidence']));
});

test('stable explicit identity preserves choices/episodes across runtime epochs without reusing old current capabilities', () => {
  const view = makeCore(card([], [chosen('name', 'Aster')]));
  view.update(updateAt(1000, { owner: { inference: inference(['text', 'image']) }, episodes: [episode('past', 'unknown')] }));
  const nextScope = { ...SCOPE, runtimeEpoch: 2 };
  view.update(updateAt(1010, { scope: nextScope }));
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([fact('name', 'chosen', 'name', 'Aster')]));
  checkGold(view.context({ kind: 'experience', target: 'synthetic-drawing' }), gold([fact('synthetic-drawing', 'unknown', 'past')], ['reported-unknown']));
  checkGold(view.context({ kind: 'capability', target: 'inference.image' }), gold([], ['runtime-changed']));
  const historical = view.context({ kind: 'capability', target: 'inference.image', period: 'history' });
  checkGold(historical, gold([fact('inference.image', 'available', 'inference', true)]));
  assert.equal(historical.selectedFacts[0]?.period, 'historical');
  const replacement = { ...inference(['text'], 1010, 2), runtimeEpoch: 2 };
  view.update(updateAt(1010, { scope: nextScope, owner: { inference: replacement } }));
  checkGold(view.context({ kind: 'capability', target: 'inference.image' }), gold([fact('inference.image', 'unavailable', 'inference', false)]));
});

test('typed receipt/decline selection and inclusive time windows do not infer success from prose', () => {
  const view = makeCore(card());
  view.update(updateAt(1020, { episodes: [episode('done', 'completed', 1001), episode('failed', 'failed', 1002),
    episode('cancelled', 'cancelled', 1003), episode('unknown', 'unknown', 1004), episode('decline', 'declined', 1005),
    episode('prose', 'unrecorded', 1006)] }));
  const query: SubjectSelfQuery = { kind: 'experience', target: 'synthetic-drawing', outcomes: ['unknown', 'declined'], window: { from: 1004, to: 1005 } };
  checkGold(view.context(query), gold([fact('synthetic-drawing', 'declined', 'decline'), fact('synthetic-drawing', 'unknown', 'unknown')], ['reported-unknown']));
  checkGold(view.context({ kind: 'experience', source: { id: 'prose', revision: 1 } }), gold([fact('synthetic-drawing', 'unknown', 'prose')], ['outcome-unrecorded']));
  checkGold(view.context({ kind: 'experience', period: 'current', outcomes: ['completed'] }), gold([], ['no-supported-evidence']));
  const future = episode('future-receipt', 'completed', 1030);
  future.record.recordedAt = 1020;
  assert.equal(view.update(updateAt(1020, { episodes: [future] })).issue, 'future-evidence');
  const malformed = episode('wrong-kind', 'completed', 1020); malformed.record.kind = 'claim';
  assert.equal(view.update(updateAt(1020, { episodes: [malformed] })).issue, 'invalid-input');
});

test('actual native capture/current controls expiry, invalidation, channel selection and failures', () => {
  const rig = makeBody(), view = makeCore(card(), rig.source); view.update(updateAt());
  const q: SubjectSelfQuery = { kind: 'body', aspect: 'observation', evidenceBudget: 0 };
  const native = rig.source.capture();
  assert.ok(native.status === 'available');
  const before = view.context(q);
  assert.equal(before.selectedFacts[0]?.value, 42);
  assert.deepEqual(before.selectedFacts[0]?.sourceRefs, []);
  assert.deepEqual(before.sourceRefs, []);
  assert.deepEqual(before.selectedFacts[0]?.observation, native.observation, 'original native observation, binding and sequence remain intact');
  checkGold(view.context({ ...q, channelId: 'other-channel' }), gold([], ['no-supported-evidence']));
  rig.setMono(11); rig.publishUnknown();
  const unavailable = view.context(q);
  checkGold(unavailable, gold([], ['body-unavailable']));
  assert.deepEqual(unavailable.sourceRefs, []);
  assert.deepEqual(unavailable.unknowns[0]?.sourceRefs, []);
  rig.setMono(12); rig.publishValue(44);
  assert.equal(view.context(q).selectedFacts[0]?.value, 44);
  assert.equal(before.selectedFacts[0]?.value, 42, 'returned context remains an as-of value');
  rig.owner.close();
  assert.equal(view.context(q).unknowns[0]?.detail, 'closed');
  const expiring = makeBody(); let captures = 0;
  const actualNativeSource: BodyChoiceContextSource = { capture() {
    captures++; const capture = expiring.source.capture(); expiring.setMono(30); return capture;
  } };
  const crossing = makeCore(card(), actualNativeSource); crossing.update(updateAt());
  const expired = crossing.context(q);
  checkGold(expired, gold([], ['body-no-longer-current']));
  assert.deepEqual(expired.sourceRefs, []);
  assert.deepEqual(expired.unknowns[0]?.sourceRefs, []);
  assert.equal(captures, 1, 'no retry after native expiry');
  checkGold(view.context({ ...q, period: 'history' }), gold([], ['body-history-unavailable']));
  const missing = makeCore(card()); missing.update(updateAt());
  checkGold(missing.context(q), gold([], ['body-source-missing']));
});

test('speech and inference descriptions preserve native limitations and do not infer physical ability from names', () => {
  const view = makeCore(card());
  const model = inference(['text']);
  assert.equal(model.status, 'available');
  if (model.status !== 'available') throw new Error('fixture');
  model.capabilities.modelVersion = 'synthetic-humanoid-with-walking-and-feelings';
  model.capabilities.structuredOutput = 'best_effort';
  const profile = { cognitiveBundleId: 'synthetic-bundle', voiceBackendId: 'synthetic-speech', backendVersion: 'v1',
    voiceProfileId: 'synthetic-profile', voiceTokenId: 'synthetic-voice-token', voiceRevision: 1, locale: 'en', rate: 0, volume: 50,
    style: 'neutral' as const, deviceTokenId: 'synthetic-device-token', transportProfileId: 'synthetic-transport' };
  view.update(updateAt(1000, { owner: { inference: model, speech: { record: record('speech'), runtimeEpoch: 1, status: 'available',
    capabilities: { backendId: 'synthetic-speech', backendVersion: 'v1', kind: 'synthetic', profiles: [profile] } } } }));
  checkGold(view.context({ kind: 'capability', target: 'speech.output' }), gold([fact('speech.output', 'available', 'speech', 'synthetic')]));
  checkGold(view.context({ kind: 'capability', target: 'inference.cancellation-acknowledged' }),
    gold([fact('inference.cancellation-acknowledged', 'unavailable', 'inference', 'local_drop_only')]));
  checkGold(view.context({ kind: 'capability', target: 'inference.structured-output' }),
    gold([fact('inference.structured-output', 'available', 'inference', 'best_effort')]));
  checkGold(view.context({ kind: 'body', aspect: 'physical-action' }), gold([], ['no-supported-evidence']));
  view.update(updateAt(1010, { owner: { speech: { record: record('speech', 1010, 2), runtimeEpoch: 1, status: 'available',
    capabilities: { backendId: 'synthetic-speech', backendVersion: 'v1', kind: 'synthetic', profiles: [] } } } }));
  checkGold(view.context({ kind: 'capability', target: 'speech.output' }), gold([fact('speech.output', 'unavailable', 'speech', 'synthetic')]));
});

test('appearance choices and every explicit identity component remain separate from identity matching and anatomy', () => {
  const appearance = { humanForm: true, description: 'Synthetic human-shaped drawing.', assetRefs: ['synthetic-asset'] };
  const r = record('appearance');
  const choice: CoreChoiceEvidence = { attribute: 'appearance', record: r, choice: { state: 'chosen', value: appearance, chosenAt: 1000, ref: ref(r) } };
  const view = makeCore(card([], [choice])); view.update(updateAt());
  checkGold(view.context({ kind: 'identity', target: 'appearance' }), gold([fact('appearance', 'chosen', 'appearance', appearance)]));
  checkGold(view.context({ kind: 'body', aspect: 'biological-anatomy', presupposition: 'limbs' }), gold([], ['no-supported-evidence']));
  for (const key of ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const) {
    const compareTo = { coreId: CORE_ID, scopeIdentity: { ...card().scopeIdentity, [key]: `different-${key}` } };
    assert.equal(view.context({ kind: 'continuity', compareTo }).continuity.status, 'different-subject');
    assert.equal(view.update(updateAt(1010, { scope: { ...SCOPE, [key]: `different-${key}` } })).issue, 'identity-mismatch');
  }
  assert.equal(view.context({ kind: 'identity', target: 'appearance' }).selectedFacts[0]?.status, 'chosen');
});

test('input/output detachment and explicit zero budgets keep actual context bounded and sourced', () => {
  const c = chosen('name', 'Aster'), seed = card([], [c]), view = makeCore(seed);
  if (c.choice.state === 'chosen') c.choice.value = 'Caller mutation';
  view.update(updateAt());
  const result = view.context({ kind: 'identity', target: 'name' });
  assert.equal(result.selectedFacts[0]?.value, 'Aster');
  (result.selectedFacts[0] as { value: string }).value = 'Consumer mutation';
  assert.equal(view.context({ kind: 'identity', target: 'name' }).selectedFacts[0]?.value, 'Aster');
  const noEvidence = view.context({ kind: 'identity', target: 'name', evidenceBudget: 0 });
  checkGold(noEvidence, gold([], ['evidence-budget'])); assert.deepEqual(noEvidence.sourceRefs, []);
  checkGold(view.context({ kind: 'identity', target: 'name', limit: 0 }), gold([], ['result-limit']));
  const source = view.context({ kind: 'identity', target: 'name', source: { id: 'event:name', revision: 1 } });
  checkGold(source, gold([fact('name', 'chosen', 'name', 'Aster')]));
  assert.equal(source.sourceRefs.length, 2);
  assert.equal(source.selectedFacts[0]?.support, 'sourced-declaration');
  for (const locale of LOCALES) {
    const answer = view.query({ kind: 'identity', target: 'name', locale });
    assert.equal(answer.factCard, source.factCard);
    assert.ok(answer.localizedAnswer.includes(locale === 'en' ? 'chosen' : locale === 'zh' ? '已选择' : '選択済み'));
    assert.ok(answer.localizedAnswer.includes('Aster'));
  }
});

test('capacity preserves retained history and revision/removal knowledge; corrections remain possible', () => {
  const view = makeCore(card());
  const records = Array.from({ length: SUBJECT_SELF_LIMITS.records }, (_, i) => episode(`bounded-${i}`, i === 0 ? 'unknown' : 'completed', 1000));
  assert.equal(view.update(updateAt(1000, { episodes: records })).status, 'updated');
  assert.equal(view.context({ kind: 'continuity' }).continuity.retainedRecords, 128);
  const before = view.context({ kind: 'experience', source: { id: 'bounded-0', revision: 1 } });
  assert.equal(view.update(updateAt(1010, { episodes: [episode('over-capacity', 'completed', 1010)] })).issue, 'capacity');
  assert.deepEqual(view.context({ kind: 'experience', source: { id: 'bounded-0', revision: 1 } }), before);
  const correction = episode('bounded-0', 'declined', 1010); correction.record.revision = 2;
  if (correction.outcome.kind === 'declined') correction.outcome.ref.revision = 2;
  assert.equal(view.update(updateAt(1010, { episodes: [correction] })).status, 'updated');
  checkGold(view.context({ kind: 'experience', source: { id: 'bounded-0', revision: 2 } }), gold([fact('synthetic-drawing', 'declined', 'bounded-0')]));
  assert.equal(view.update(updateAt(1010, { sourceChanges: [{ outboxId: 4, operation: 'remove', ref: { id: 'bounded-0', revision: 2 } }] })).status, 'updated');
  const ignored = view.update(updateAt(1010, { episodes: [records[0]!] }));
  assert.equal(ignored.ignoredOlder, 1);
  checkGold(view.context({ kind: 'experience', source: { id: 'bounded-0', revision: 2 } }), gold([], ['source-retracted']));
});

test('structured API rejects free-text and invalid budgets; no initial content is claimed before scope binding', () => {
  const view = makeCore(card([], [chosen('name', 'Aster')]));
  checkGold(view.context({ kind: 'identity', target: 'name' }), gold([], ['not-initialized']));
  assert.throws(() => view.query({ kind: 'free-text', text: 'Who am I?' } as unknown as SubjectSelfQuery), { message: 'invalid-input' });
  assert.throws(() => view.query({ kind: 'identity', limit: 17 }), { message: 'invalid-input' });
  assert.throws(() => view.query({ kind: 'experience', window: { from: 2, to: 1 } }), { message: 'invalid-input' });
  assert.equal(view.update(updateAt(1000, { facts: [{ kind: 'identity', target: 'name', status: 'present',
    valueEn: 'Cannot bypass the original attribute choice.', record: record('reserved') }] })).issue, 'invalid-input');
  assert.equal(view.context({ kind: 'continuity' }).continuity.revision, 0);
  const unclonableScope = Object.assign({ ...SCOPE }, { unsupported: () => undefined });
  assert.equal(view.update(updateAt(1000, { scope: unclonableScope })).issue, 'invalid-input');
  const continuity = view.context({ kind: 'continuity' }).continuity;
  assert.equal(continuity.firstRuntimeEpoch, null);
  assert.equal(continuity.since, null, 'failed detachment cannot partially commit continuity');
});

test('native Body clock callbacks keep the whole context on its entry snapshot', async t => {
  for (const callbackPoint of ['capture', 'current'] as const) {
    await t.test(callbackPoint, () => {
      const rig = makeBody(), native = rig.source.capture();
      assert.ok(native.status === 'available');
      const original = chosen('callback-name', 'Aster', 1000, 1, {
        sourceRefs: [{ id: 'callback-origin', revision: 1 }], validFrom: 1000, validTo: 1005 });
      const replacement = chosen('callback-name', 'Lumen', 1010, 2, {
        sourceRefs: [{ id: 'callback-origin', revision: 2 }], validFrom: 1010 });
      const next = updateAt(1010, { scope: { ...SCOPE, runtimeEpoch: 2 }, choices: [replacement],
        episodes: [episode('callback-episode', 'completed', 1010)],
        sourceChanges: [{ outboxId: 5, operation: 'upsert',
          record: record('callback-origin', 1010, 2, { sourceRefs: [] }) }] });
      let armed = false, clockReads = 0;
      const updates: ReturnType<SubjectSelfModelCore['update']>[] = [];
      // Use the actual native source, binding and clock hook; neither capture nor current is replaced.
      const source = createBodyChoiceContext({ purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner: rig.owner,
        channel: native.observation.channel, expected: native.observation.binding, clock: () => {
          if (armed && ++clockReads === (callbackPoint === 'capture' ? 1 : 2)) updates.push(view.update(next));
          return 10;
        } });
      const view = makeCore(card([], [original]), source);
      assert.deepEqual(view.update(updateAt()), { status: 'updated', revision: 1, asOf: 1000,
        accepted: 1, ignoredOlder: 0, issue: null });
      const q: SubjectSelfQuery = { kind: 'body', aspect: 'observation', evidenceBudget: 0 };
      const before = view.context(q);
      assert.equal(before.asOf, 1000);
      assert.equal(before.factCard.split('\n')[0], 'Self knowledge as of 1000 (wall).');
      assert.deepEqual(before.continuity, { coreId: CORE_ID, scopeIdentity: card().scopeIdentity, status: 'same-subject',
        firstRuntimeEpoch: 1, runtimeEpoch: 1, runtimeChanged: false, scopeChanged: false, since: 1000,
        revision: 1, retainedRecords: 1, exhaustiveHistory: false });
      const beforeName = view.context({ kind: 'identity', target: 'name' });
      checkGold(beforeName, gold([fact('name', 'chosen', 'callback-name', 'Aster')]));
      assert.equal(beforeName.asOf, 1000);
      assert.deepEqual(beforeName.sourceRefs, [{ id: 'callback-name', revision: 1 }, { id: 'callback-origin', revision: 1 }]);
      assert.equal(beforeName.selectedFacts[0]?.validTo, 1005);

      armed = true;
      const outer = view.context(q);
      armed = false;
      assert.equal(clockReads, 2, 'the native capture and current checks each read the supplied clock once');
      assert.deepEqual(updates, [{ status: 'updated', revision: 2, asOf: 1010,
        accepted: 2, ignoredOlder: 0, issue: null }], 'the callback legally commits exactly one replacement update');
      assert.equal(outer.selectedFacts.length, 1);
      assert.deepEqual(outer.selectedFacts[0]?.observation, native.observation, 'the original native observation stays intact');
      assert.equal(outer.selectedFacts[0]?.support, 'native-body-capture');
      assert.deepEqual(outer.selectedFacts[0]?.sourceRefs, []);
      assert.deepEqual(outer.sourceRefs, [], 'native Body provenance does not fabricate Store references');
      assert.deepEqual(outer.unknowns, []);
      assert.equal(native.current(), true, 'the monotonic observation remains valid across the wall-time update');

      // Check the committed state before the outer assertion, including on the old-source RED run.
      const later = view.context(q);
      assert.equal(later.asOf, 1010);
      assert.equal(later.factCard.split('\n')[0], 'Self knowledge as of 1010 (wall).');
      assert.deepEqual(later.continuity, { ...before.continuity, runtimeEpoch: 2, runtimeChanged: true,
        revision: 2, retainedRecords: 2 });
      assert.deepEqual(later.selectedFacts, before.selectedFacts);
      assert.deepEqual(later.sourceRefs, []);
      assert.deepEqual(later.unknowns, []);
      const laterName = view.context({ kind: 'identity', target: 'name' });
      checkGold(laterName, gold([fact('name', 'chosen', 'callback-name', 'Lumen')]));
      assert.equal(laterName.asOf, 1010);
      assert.equal(laterName.factCard.split('\n')[0], 'Self knowledge as of 1010 (wall).');
      assert.deepEqual(laterName.continuity, later.continuity);
      assert.deepEqual(laterName.sourceRefs, [{ id: 'callback-name', revision: 2 }, { id: 'callback-origin', revision: 2 }]);
      assert.equal(laterName.selectedFacts[0]?.recordedAt, 1010);
      assert.equal(laterName.selectedFacts[0]?.validFrom, 1010);
      checkGold(view.context({ kind: 'identity', target: 'name', source: ref(original.record) }),
        gold([], ['source-filter-miss']));
      assert.equal(clockReads, 2);
      assert.equal(updates.length, 1, 'later queries neither repeat nor roll back the committed callback update');
      assert.deepEqual(outer, before,
        `the outer context keeps its entry snapshot when the native ${callbackPoint} clock updates the core`);
    });
  }
});
