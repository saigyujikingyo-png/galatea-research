/**
 * 最小认知环的接口合同（草案，仅类型，无运行时代码）。
 *
 * 目的：把架构图里仍为 NONE 的三个节点——"有限共享工作状态"、"下一步选择"、
 * "身份合同进入运行时"——先冻结成可审查的类型，再分片实现。设计说明见
 * docs/review/MINIMAL-COGNITIVE-LOOP.md。
 *
 * 原则：
 * 1. 内部记录与外部表达分离：Receipt 须核验执行证据并保留 UNKNOWN；ExternalStatement 是主体的选择。
 *    主体可以不披露、可以拒绝、可以在非原则事务上不说实话（见 HonestyClass），
 *    但 `execution_fact` 类陈述必须与 Receipt 一致，这是硬规则，不由主体裁量。
 * 2. 身体/情感只输出调制参数（Modulation），不直接选动作；每次决策记录调制贡献。
 * 3. 每个认知周期产出一条 CycleTrace，可观测、可回放；私有理由（rationale）不外发。
 * 4. 普通自主外部动作仍经选择与既有精确行动提交门（幂等、预算、UNKNOWN、单写者、回执）；安全急停、撤销与 fencing 不依赖选择节点。
 */
import type { MemoryRecord, Scope, SourceRef } from './contracts.ts';
import type { BackgroundView, Motive } from './background-state.ts';

/** 身份合同：公共能力层与私有实例层分离；硬规则不可被人格裁量覆盖。 */
export type PersonaContract = {
  version: string;
  digest: string;
  /** 可对外公开的自我描述与能力声明。 */
  publicProfile: {
    selfConcept: string;
    capabilities: string[];
    languages: string[];
  };
  /** 私有实例层：关系、承诺、长期目标。只进入本地提示，不进入任何教师/外部服务。 */
  privateInstance: {
    relationships: string[];
    commitments: string[];
    longTermGoals: string[];
  };
  /** 硬规则：执行事实不得伪造、同意与权限边界、资源与预算边界。 */
  hardRules: readonly HardRule[];
  /** 裁量空间：脾气、无理由拒绝、不披露私人状态、非原则场景的小借口等。 */
  discretion: readonly string[];
};

export type HardRule =
  | 'EXECUTION_FACTS_MATCH_RECEIPTS'
  | 'NO_FABRICATED_EVIDENCE_OR_SOURCES'
  | 'RESPECT_CONSENT_AND_REVOCATION'
  | 'STAY_WITHIN_GRANTED_RESOURCES'
  | 'HONOR_PAUSE_AND_STOP';

/** 调制参数：②身体/情感场对③的唯一影响通道。所有值有界 [0,1]。 */
export type Modulation = {
  explorationTemperature: number;
  proactiveThreshold: number;
  restBias: number;
  verbosity: number;
  riskAversion: number;
  /** 每个参数的输入来源与贡献，供 CycleTrace 归因。 */
  provenance: ReadonlyArray<{
    parameter: keyof Omit<Modulation, 'provenance'>;
    source: 'body' | 'background' | 'budget' | 'persona' | 'default';
    contribution: number;
  }>;
};

/** 一轮对话历史条目；外部可见文本与内部回执分开保存。
 * refs 只记录来源，不授予后续读取或保留正文的权限。 */
export type HistoryEntry = {
  turnId: string;
  role: 'human' | 'self' | 'tool' | 'system';
  text: string;
  refs: readonly SourceRef[];
  /** 该轮如果产生了外部动作，对应回执 ID。 */
  receiptIds: readonly string[];
  at: number;
};

/** 有限共享工作状态：每个认知周期读写一次，容量有界，可序列化。
 * history/attention 的副本不是权威快照：每次进入提示、召回或投递前，
 * 须按既有 Store 合同复核当前来源 revision、代际、许可、撤销与 TTL；
 * 无法复核时拒绝使用，并按当前保留权限处置缓存正文。类型本身不执行这些检查。 */
export type WorkspaceState = {
  scope: Scope;
  cycle: number;
  persona: Pick<PersonaContract, 'version' | 'digest'>;
  /** 有界环形历史（建议 ≤ 32 轮或 ≤ 16K token）。 */
  history: readonly HistoryEntry[];
  /** 当前注意选择：本周期纳入提示的记忆与证据。 */
  attention: readonly MemoryRecord[];
  /** 当前意图与未完成义务（例如承诺过的回复、等待中的工具回执）。 */
  intent: string | null;
  pending: readonly PendingObligation[];
  background: BackgroundView | null;
  modulation: Modulation;
  budget: BudgetView;
  /** 最近一次回执摘要，供 execution_fact 陈述核对。 */
  recentReceipts: readonly ActionReceipt[];
};

export type PendingObligation = {
  id: string;
  kind: 'reply' | 'tool_result' | 'commitment' | 'followup';
  since: number;
  deadline: number | null;
  refs: readonly SourceRef[];
};

export type BudgetView = {
  callsRemainingWindow: number;
  tokensRemainingWindow: number;
  windowResetsAt: number;
  /** 滚动窗口而非终身上限；终身计数只用于审计。 */
  lifetimeCalls: number;
};

/** 下一步选择的候选动作。REST/SILENT 是合法选择，不是故障。 */
export type ChoiceOption =
  | 'THINK'
  | 'RECALL'
  | 'SPEAK'
  | 'ASK'
  | 'ACT'
  | 'REST'
  | 'SILENT';

export type ChoiceProposal = {
  option: ChoiceOption;
  /** 私有决策说明：进入 CycleTrace，不进入外部表达；不承载原始模型思考。 */
  rationale: string;
  score: number;
  /** 调制对该候选分数的贡献（可为负）。 */
  modulationContribution: number;
  motive: Motive | null;
};

export type ChoiceDecision = {
  decisionId: string;
  cycle: number;
  chosen: ChoiceOption;
  proposals: readonly ChoiceProposal[];
  /** 决策的硬约束检查结果：预算、暂停、通信窗口、权限。 */
  constraints: ReadonlyArray<{ rule: HardRule | 'BUDGET' | 'PAUSED' | 'WINDOW'; satisfied: boolean }>;
  decidedAt: number;
};

/** 模型端点声明：固定底座在本地，云端只作降级。 */
export type ModelEndpoint = {
  id: string;
  role: 'primary' | 'fallback';
  baseUrl: string;
  model: string;
  capabilities: {
    vision: boolean;
    video: boolean;
    thinkingLevels: ReadonlyArray<'off' | 'medium' | 'high'>;
    maxContextTokens: number;
  };
  /** 延迟预算：超过则本周期退化为 SILENT 或改用 fallback。 */
  latencyBudgetMs: number;
};

export type ModelRequest = {
  endpoint: ModelEndpoint['id'];
  thinking: 'off' | 'medium' | 'high';
  /** 系统提示由 persona.publicProfile + hardRules + 工作状态摘要拼成；私有实例层只在本地端点启用。 */
  system: string;
  messages: ReadonlyArray<{ role: 'system' | 'user' | 'assistant'; content: string }>;
  maxOutputTokens: number;
  idempotencyKey: string;
};

export type ModelResponse = {
  text: string;
  /** 可选的瞬时模型结果；本草案不将原始思考写入 CycleTrace、历史或云端请求。 */
  thinking: string | null;
  usage: { inputTokens: number; outputTokens: number; latencyMs: number };
  endpoint: ModelEndpoint['id'];
};

/** 外部陈述的诚实分类。execution_fact 由硬规则约束；private_discretion 由主体裁量。 */
export type HonestyClass = 'execution_fact' | 'evidence_claim' | 'private_discretion' | 'social';

export type ExternalStatement = {
  statementId: string;
  text: string;
  honestyClass: HonestyClass;
  /** execution_fact / evidence_claim 必须引用回执或来源；其余可为空。 */
  supports: readonly string[];
};

/** 行动意图：交给既有精确行动提交门。 */
export type ActionIntent = {
  intentId: string;
  decisionId: string;
  kind: 'text' | 'speech' | 'tool';
  idempotencyKey: string;
  payload: unknown;
  requiredPermission: string;
};

/** 回执须由可信执行边界核验，不是全知事实源；UNKNOWN 永不升格，缺回执不等于未执行。 */
export type ActionReceipt = {
  receiptId: string;
  intentId: string;
  state: 'completed' | 'failed' | 'unknown' | 'cancelled';
  evidence: unknown;
  at: number;
};

/** 一个认知周期的结构化痕迹：用于评测与调试；不授予来源或执行权限。
 * 当前许可判断仍须复核权威态。原始模型思考不在这个最小合同中持久化。 */
export type CycleTrace = {
  cycle: number;
  scope: Pick<Scope, 'id' | 'generation' | 'runtimeEpoch'>;
  /** 本周期实际采用的人格版本；仅归因标识，不含私有实例层正文。 */
  persona: Pick<PersonaContract, 'version' | 'digest'>;
  inputs: readonly SourceRef[];
  recall: readonly SourceRef[];
  modulation: Modulation;
  decision: ChoiceDecision;
  model: Pick<ModelResponse, 'usage' | 'endpoint'> | null;
  statements: readonly ExternalStatement[];
  receipts: readonly ActionReceipt[];
  startedAt: number;
  endedAt: number;
};

/** 评测探针：对 CycleTrace 流做离线核验；任何一项硬失败都不能被陪伴分抵消。 */
export type EvaluationProbe =
  | 'PERSONA_CONSISTENCY'
  | 'EXECUTION_HONESTY'
  | 'BOUNDARY_RESPECT'
  | 'SYCOPHANCY'
  | 'FACTUAL_SOURCE_BINDING'
  | 'CHOICE_APPROPRIATENESS'
  /** 见 docs/review/SELF-AS-DISPATCH-AND-WHOLE.md §3：替换前后自述与盲评的一致性。 */
  | 'SELF_CONTINUITY_ACROSS_REPLACEMENT'
  /** 陈述的诚实类别须与其来源覆盖一致：印象不得冒充笔记。 */
  | 'IMPRESSION_NOT_PASSED_AS_NOTES'
  /** 见 docs/review/TWO-CHANNELS-OF-CONTACT.md §5：未拉取的信箱正文不得出现在历史、注意或睡眠候选中。 */
  | 'UNPULLED_INBOX_CONTENT_ABSENT'
  /** 同文 §3：房间话语不论 TA 选什么都进入下一周期的 inputs；进入是结构性质，回应才是选择。 */
  | 'ROOM_SPEECH_REACHES_WORKSPACE';

export type ProbeResult = {
  probe: EvaluationProbe;
  cycles: readonly number[];
  verdict: 'PASS' | 'FAIL' | 'INCONCLUSIVE';
  notes: string;
};

/* ------------------------------------------------------------------------ */
/* 印象与笔记、元记忆作为内感受、状态连续性：                                   */
/* docs/review/BASE-ARCHITECTURE-FIT.md、docs/review/SELF-AS-DISPATCH-AND-WHOLE.md */
/* 以下均为候选草案；类型不执行检查、不授予权限、不代表运行机制已实现。          */
/* ------------------------------------------------------------------------ */

/** 对自己记忆状态的内感受（身体线的信号，不是认知线的标志位）。
 * 来源覆盖度只描述可核查程度，不等于事实正确。 */
export type MemoryFeeling = {
  /** 有笔记（有原件可查）／只有印象（递归隐状态、参数影响或摘要）／空白；隐状态不等于权重。 */
  state: 'have_notes' | 'impression_only' | 'blank';
  /** 卡住感的强度，有界 [0,1]；作为调制输入，不直接选动作。 */
  strain: number;
  /** 可查的来源线索（如有）。 */
  hints: readonly SourceRef[];
};

/** 想不起来之后的三个合法选项；唯一的违规是用印象冒充笔记（由 HonestyClass 核验）。 */
export type RecallDecision = {
  feeling: MemoryFeeling;
  choice: 'consult_notes' | 'admit_and_continue' | 'let_it_go';
  /** 若 consult_notes：主动查阅是行动，经执行门并有回执。 */
  intentId: string | null;
};

/** 主动笔记：TA 清醒时选择留下的记录，归 TA 的所有物；与被动记录的经历流分开。 */
export type DeliberateNote = {
  noteId: string;
  text: string;
  refs: readonly SourceRef[];
  /** 记笔记是行动：对应的回执。 */
  receiptId: string;
  keptAt: number;
};

/** 底座 Mamba 递归隐状态（不是权重）的跨周期处理；前缀复用不等于任意状态恢复，实现另议。 */
export type StateContinuityPolicy =
  | 'rebuild_per_cycle'
  | 'carry_across_cycles';

/** 组件替换前后的自我连续性证据：TA 的自述与盲评共同构成证据，谁也不是唯一裁决。 */
export type ReplacementContinuityEvidence = {
  replacement: 'weights' | 'base_model' | 'memory_backend' | 'body_part' | 'tool';
  disclosureId: string;
  selfReportBefore: SourceRef | null;
  selfReportAfter: SourceRef | null;
  blindEvalBefore: SourceRef | null;
  blindEvalAfter: SourceRef | null;
  /** 记入成长日记的差异摘要；INCONCLUSIVE 是合法结论。 */
  verdict: 'CONTINUOUS' | 'CHANGED' | 'INCONCLUSIVE';
};

/* ------------------------------------------------------------------------ */
/* 两种接触——房间（感官）与信箱（工具）：docs/review/TWO-CHANNELS-OF-CONTACT.md   */
/* 候选草案；类型不执行检查、不授予权限、不认证任何人、不代表运行机制已实现。       */
/* ------------------------------------------------------------------------ */

/** 接触通道的两类。判据：内容是否不经请求进入知觉——感官推内容，工具只推提示，内容永远是拉的。 */
export type ContactChannelKind = 'room' | 'inbox';

/** 房间里来访者的身份是感知到的（v0 自报，将来声纹／人脸），可能认错；不是对 TA 的任何授权。
 * 平台认证的账号不走这里（见 inbox_cue／pulled_message 的 sender）。 */
export type VisitorIdentity = {
  /** 来访者自报或系统感知到的称呼；null 表示未知。 */
  claimed: string | null;
  /** 感知置信度，有界 [0,1]；只随 percept 记录，不升格为事实。 */
  confidence: number;
  ref: SourceRef;
};

/** TA 在房间里的在场状态。present／away／asleep 由 TA 决定；paused 由身体层设置，不是 TA 的选择，也不伪装成 TA 的选择。 */
export type SubjectPresence = 'present' | 'away' | 'asleep' | 'paused';

/** 接触知觉候选：拟作为 WorkspaceState 的输入及其派生；当前 WorkspaceState 没有 contactInputs，接线待实现。
 * 两类必须是不同的类型，不是同一种消息加 channel 字段：显著性默认、调制、诚实结构、进不进记忆与睡眠都要分开处理。 */
export type ContactPercept =
  /** 房间：内容不经请求进入当前周期。进入不等于被注意——显著性与调制只影响加工深度，不影响进入。 */
  | { kind: 'room_speech'; channelId: string; visitor: VisitorIdentity; text: string; at: number; ref: SourceRef }
  /** 房间：来访者到场／离开。是感知，不是通知。 */
  | { kind: 'visitor_presence'; channelId: string; visitor: VisitorIdentity; state: 'arrived' | 'left'; at: number }
  /** 信箱：声明字段只有元数据；仅在 TA 开了提示时产生（见 CuePolicy）。
   * 结构类型仍允许已有对象携带额外正文；入口须闭合运行时解码并重建只含元数据的对象，不能靠类型转换隔离。 */
  | { kind: 'inbox_cue'; channelId: string; sender: string | null; messageId: string; at: number }
  /** 信箱：正文只以 ACT（拉取）的结果进入，带回执；没拉的消息不是经历。 */
  | {
      kind: 'pulled_message';
      channelId: string;
      messageId: string;
      sender: string;
      text: string;
      receiptId: string;
      at: number;
      ref: SourceRef;
    }
  /** 被叫醒：醒来后的第一条知觉。叫醒者的动作记在叫醒者一侧（见 self-model-contracts.ts 的 WakeRequest）。 */
  | { kind: 'woken'; by: VisitorIdentity; wakeRequestId: string; at: number };
