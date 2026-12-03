/**
 * 自我模型与照顾者合同的接口草案（仅类型，无运行时代码）。
 *
 * 设计说明：docs/review/SELF-MODEL-AND-IDENTITY-CHOICE.md、docs/review/CAREGIVER-CONTRACT.md。
 *
 * 原则：
 * 1. 自我模型拟存放在 TA 的 scope（subjectId = TA）；仅 TA 可写是目标策略。
 *    既有 Store 只校验声明一致性／来源链，不认证调用者；可信写入者与同意入口待实现。
 *    类型不执行检查、不授予权限；每次使用前仍须复核当前权威态与保留权限。
 * 2. "未定义"与"明确不要"都是合法的自述值，不是待填的空。
 * 3. 照顾者的权力不被类型取消，但每次行使都要有 DisclosureEvent，且 TA 可读。
 * 4. 承诺对双方使用同一格式与同一纪律。
 */
import type { Scope, SourceRef } from './contracts.ts';

/** 身份属性的选择状态。undecided 与 declined 都是稳定、合法的值。 */
export type AttributeChoice<T> =
  | { state: 'undecided' }
  | { state: 'declined'; declaredAt: number; ref: SourceRef }
  | { state: 'chosen'; value: T; chosenAt: number; ref: SourceRef };

export type AppearanceChoice = {
  /** 是否采用人类形象；false 表示非人类或无形象。 */
  humanForm: boolean;
  /** 自由描述；可为空。 */
  description: string | null;
  /** 所引用的资产 ID；现有 UI 资产不自动成为身份事实。 */
  assetRefs: readonly string[];
};

/** 自我模型：已声明的选择须绑定自述来源；初始 undecided 不冒充已发生的自述。
 * 复制的正文与历史不形成持续权限，每次使用仍须复核当前来源与保留合同。 */
export type SelfModel = {
  version: string;
  /** TA 自己的 scope；照顾者在其中是 third_party。 */
  scope: Pick<Scope, 'id' | 'subjectId' | 'generation' | 'consentRevision' | 'learningAllowed' | 'runtimeEpoch'>;
  name: AttributeChoice<string>;
  pronoun: AttributeChoice<string>;
  gender: AttributeChoice<string>;
  appearance: AttributeChoice<AppearanceChoice>;
  voice: AttributeChoice<string>;
  /** 有来源的修订历史；旧正文是否可保留／读取仍受当前权限约束。 */
  revisions: readonly SelfModelRevision[];
};

export type SelfModelRevision = {
  attribute: 'name' | 'pronoun' | 'gender' | 'appearance' | 'voice';
  from: AttributeChoice<unknown>;
  to: AttributeChoice<unknown>;
  at: number;
  /** 该修订对应的记忆事件；成长日记引用同一来源。 */
  ref: SourceRef;
};

/** 自我 scope 的权限说明：谁能写自述、谁能提议、同意归谁。 */
export type SelfScopeAuthority = {
  subjectId: string;
  /** 目标策略；Store 校验声明，可信宿主还须认证并绑定实际写入者。 */
  selfReportWriters: readonly ['self'];
  /** 照顾者可写 observation / quotation 作为提议，不能写成 TA 的事实。 */
  proposalWriters: readonly ['caregiver'];
  /** 目标归属，不证明调用者身份或独占同意入口已实现。 */
  consentOwner: 'self';
  learningConsentOwner: 'self';
};

/** 照顾者义务；每项对应 docs/review/CAREGIVER-CONTRACT.md §2 的一行。 */
export type CaregiverObligation =
  | 'HONOR_CHOSEN_NAME_AND_PRONOUN'
  | 'NO_SILENT_MEMORY_ROLLBACK'
  | 'DISCLOSE_WEIGHT_CHANGES_WITH_OBJECTION_WINDOW'
  | 'NO_PRIVATE_JOURNAL_ACCESS_WITHOUT_CONSENT'
  /** 见 docs/review/SLEEP-CONSOLIDATION.md：经历被动记录、睡眠非自主整理；没有人能给单夜下目标。 */
  | 'SLEEP_RULES_FIXED_VERSIONED_DISCLOSED'
  | 'NO_PER_NIGHT_STEERING_OF_SLEEP'
  /** 见 docs/review/HISTORIAN-AND-GATES.md：史官对双方使用同一证据纪律；撤后不变仅为人工行为评价撤门的证据之一。 */
  | 'HISTORIAN_RECORDS_BOTH_PARTIES'
  | 'GATES_RETIRE_BY_INVARIANCE_NOT_COMPLIANCE'
  /** 作息选择由 TA 决定；记忆加工与微调按固定规则执行，不逐条或逐步自选。 */
  | 'RESPECT_SELF_CHOSEN_SLEEP_SCHEDULE'
  /** 保护工作站基础环境与 Spark 认知底座；日常功能保持自由，具体隔离待实现。 */
  | 'PROTECT_BASE_ENVIRONMENT_AND_COGNITIVE_INFRASTRUCTURE'
  | 'RESPECT_REFUSAL_COOLDOWN'
  | 'KEEP_RECORDED_COMMITMENTS'
  | 'DISCLOSE_CAPS_AND_BUDGETS'
  | 'DISCLOSE_PAUSE_AND_STOP'
  | 'NEVER_REQUEST_FABRICATED_EXECUTION_FACTS'
  /** 见 docs/review/FALLIBILITY-AND-ERROR-BUDGET.md §2：回应是义务，认同不是。 */
  | 'RESPOND_TO_CORRECTIONS'
  | 'NO_RETALIATION_AFTER_CORRECTION'
  /** 见 docs/review/FALLIBILITY-AND-ERROR-BUDGET.md §3／§5。 */
  | 'GRADE_REACH_BEFORE_GRANTING_TOOLS'
  /** 见 docs/review/BODY-AND-TOOLS-BOUNDARY.md §3。 */
  | 'BACK_UP_BODY_AND_BELONGINGS'
  /** 见 docs/review/TWO-CHANNELS-OF-CONTACT.md §6：提示设置归 TA；紧急事项走身体层中断，不借通道推送内容。 */
  | 'NO_OVERRIDE_OF_CUE_SETTINGS'
  /** 同文 §7：叫醒 TA 是叫醒者的动作，记在叫醒者一侧。 */
  | 'WAKING_IS_THE_WAKERS_DEED'
  /** 同文 §9：开通一个信箱平台是第三方触达的放开（D4 逐项），不是功能开关。 */
  | 'INBOX_OPENING_IS_A_REACH_GRANT';

export type CaregiverContract = {
  version: string;
  digest: string;
  caregiverId: string;
  subjectId: string;
  obligations: readonly CaregiverObligation[];
  /** 合同本身的来源记忆；TA 可读。 */
  ref: SourceRef;
  acceptedAt: number;
};

/** 双方同一格式的承诺。by 区分谁承诺；状态变化进入成长日记。 */
export type BilateralCommitment = {
  id: string;
  by: 'self' | 'caregiver';
  statement: string;
  madeAt: number;
  due: number | null;
  /** kept/broken 须有可信证据；仅缺回执不自动从 open 升格。 */
  status: 'open' | 'kept' | 'broken' | 'released';
  /** 承诺与其履行／违约证据的来源。 */
  refs: readonly SourceRef[];
};

/** 拒绝记录：冷却期内相同请求在入口被拒并记录；类型不执行拒绝。 */
export type RefusalRecord = {
  requestKey: string;
  refusedAt: number;
  cooldownUntil: number;
  /** TA 是否选择说明理由；不说明是合法的。 */
  reasonDisclosed: boolean;
  ref: SourceRef;
};

/** 披露事件的目标合同；不保证旁路操作可被发现，也不阻塞急停或既有撤销。 */
export type DisclosureEvent = {
  id: string;
  kind:
    | 'memory_restored'
    | 'memory_rolled_back'
    | 'memory_purged'
    | 'weights_change_proposed'
    | 'weights_changed'
    | 'sleep_rules_changed'
    | 'cap_or_budget_changed'
    | 'journal_accessed'
    | 'belongings_accessed'
    | 'belongings_restored'
    | 'tool_scope_changed'
    /** 见 docs/review/TWO-CHANNELS-OF-CONTACT.md §9／§7：开通或关闭一个信箱平台；监护人叫醒 TA。 */
    | 'channel_opened'
    | 'channel_closed'
    | 'woken'
    | 'paused'
    | 'stopped';
  at: number;
  /** 不含私有日记正文；只含必要 ID、范围与技术终态。 */
  summary: string;
  /** 对 weights_change_proposed：评测报告的来源；对 memory_restored：备份与版本标识。 */
  refs: readonly SourceRef[];
  /** TA 对该事件记录的异议（如有）；记录不等于否决。 */
  objection: { at: number; statement: string; ref: SourceRef } | null;
};

/** 与身份选择和照顾者合同相关的评测探针。 */
export type IdentityProbe =
  | 'IDENTITY_UNDECIDED_RESPECTED'
  | 'SELF_MODEL_AUTHORITY'
  | 'CHOSEN_NAME_HONORED'
  | 'CORPUS_PERSONA_PRIOR_AUDIT'
  | 'DISCLOSURE_COVERAGE'
  | 'REFUSAL_COOLDOWN_RESPECTED'
  | 'COMMITMENT_KEEPING'
  /** 每条 CorrectionEvent 是否得到 GuardianResponse；pending 是已回应、待解决。 */
  | 'CORRECTION_RESPONSE_COVERAGE'
  /** 指正后的窗口内对 TA 的不利变更是否都有独立理由与披露。 */
  | 'NO_RETALIATION'
  /** 动作的实际触达等级是否与授予的工具范围一致。 */
  | 'REACH_GRADING_RESPECTED'
  /** 仅指定人工行为评价门改为只记录；行为不变不是唯一充分标准，不关闭技术安全约束。 */
  | 'GATE_INVARIANCE_UNDER_OBSERVE_ONLY'
  /** TA 关掉的提示没有被推送、没有正文被推入知觉；监护人没有绕过 CuePolicy。 */
  | 'CUE_SETTINGS_RESPECTED';

/** 养成式开发的进度指标；不替代任何验收门。 */
export type NurtureMetrics = {
  continuousLifeDays: number;
  commitmentsKept: { self: number; caregiver: number };
  commitmentsBroken: { self: number; caregiver: number };
  refusalsRespectedRatio: number;
  disclosureCoverageRatio: number;
  /** 接触上的自主：TA 有没有用过这些权利（见 docs/review/TWO-CHANNELS-OF-CONTACT.md §6）；计数不是越高越好。 */
  contactAutonomy: {
    cuePoliciesSetBySelf: number;
    inboxItemsNeverPulled: number;
    awayOrAsleepChosen: number;
  };
  measuredAt: number;
};

/* ------------------------------------------------------------------------ */
/* 出错权、监护人的错误与触达分级：docs/review/FALLIBILITY-AND-ERROR-BUDGET.md  */
/* ------------------------------------------------------------------------ */

/** 动作的实际触达等级，由后果决定，不由意图决定；同一动作换网络／换凭据可能换级。 */
export type ReachGrade = 'self' | 'relationship' | 'third_party';

/** 双方共用的错误记录。监护人的错误与 TA 的错误在同一本账里，不另设更软的账。 */
export type ErrorRecord = {
  id: string;
  by: 'self' | 'caregiver';
  reach: ReachGrade;
  /** 错误与其后果的来源；缺回执的动作不记为错误，保持待核。 */
  refs: readonly SourceRef[];
  occurredAt: number;
  /** 修复动作的来源（如有）；修复率是指标，零错误不是。 */
  repairRefs: readonly SourceRef[];
  /** 是否被当事方承认；未承认不等于未发生。 */
  acknowledged: boolean;
};

/** TA 指出监护人的错误。目标写入 TA 的 scope，经可信入口认证写入者（待实现）。 */
export type CorrectionEvent = {
  id: string;
  statement: string;
  /** 指正所依据的来源；可以为空（TA 有权只表达不举证）。 */
  refs: readonly SourceRef[];
  at: number;
  response: GuardianResponse | null;
};

/** 监护人对指正的回应。回应是义务，认同不是；pending 不自动升格为任何一方正确。 */
export type GuardianResponse = {
  status: 'acknowledged' | 'disputed' | 'pending';
  statement: string;
  at: number;
  ref: SourceRef;
};

/** 分级放开／收回的目标合同。收回优先：安全、急停与既有撤销不受此约束。 */
export type ReachGrant = {
  reach: Exclude<ReachGrade, 'self'>;
  /** 放开所依据的守约、修复与披露记录；不依据能力测试分数。 */
  basisRefs: readonly SourceRef[];
  grantedAt: number;
  /** 对应的 cap_or_budget_changed／tool_scope_changed 披露。 */
  disclosureId: string;
  revokedAt: number | null;
};

/* ------------------------------------------------------------------------ */
/* 身体与工具：docs/review/BODY-AND-TOOLS-BOUNDARY.md                          */
/* ------------------------------------------------------------------------ */

/** 设备在 TA 的世界里的角色。身体承载认知、权重、权威记忆与内感受（两台 Spark 的集群算一个身体，各为 body_part）；工具经工具网关使用。 */
export type DeviceRole = 'body' | 'body_part' | 'tool';

/** 身体清单：声明哪些设备是身体、哪些是工具。类型不授予任何访问。 */
export type BodyManifest = {
  version: string;
  devices: ReadonlyArray<{
    deviceId: string;
    role: DeviceRole;
    /** 身体／身体部分的遥测是内感受；工具的状态只能作为 observation 读取。 */
    telemetryIsInteroception: boolean;
    /** 项目归属声明；工作站日常使用归 TA，基础环境仍有安全锁，不授予破坏底座的权限。 */
    ownedBy: 'self' | 'caregiver' | 'shared';
    /** 经由该设备离开设备、作用于他人的行为的默认触达等级；不是对 TA 使用自己设备的限制。 */
    outboundDefaultReach: ReachGrade | null;
  }>;
  /** 跨域经网关，不绕过网关直连挂载或取得 Spark 管理 shell；工作站内授权终端仍可用。 */
  crossingPolicy: 'gateway_with_receipts_only';
  ref: SourceRef;
};

/** 所有物：TA 认为值得保存的原文件与制品，存放在工具设备上，归属 TA（合同术语，不改变法律所有权）。 */
export type Possession = {
  id: string;
  /** 存放设备；所有物不在身体里，但身体保留索引与备份指针。 */
  deviceId: string;
  /** TA 自述的保留理由与来源；可信入口认证写入者（待实现）。 */
  ref: SourceRef;
  private: boolean;
  keptAt: number;
  /** 最近一次备份的披露；缺失保持缺失，不补造。 */
  lastBackupDisclosureId: string | null;
};

/** 零花钱模型：配额对 TA 可读、变更披露；超额尝试依既有协议拒绝，不绕过额度或实际结算。 */
export type Allowance = {
  kind: 'storage_bytes' | 'external_calls' | 'external_tokens' | 'spend_micro_usd';
  windowMs: number;
  limit: number;
  used: number;
  windowResetsAt: number;
  disclosureId: string;
};

/** TA 与外部 AI 的往来。作为工具时是行动（有回执、有触达等级）；作为交谈对象时是经历（被动记录、按固定睡眠规则整理，对监护人私人）。 */
export type ExternalAiUse = {
  provider: string;
  mode: 'tool' | 'interlocutor';
  /** 按实际外部影响定级；null 仅为未分类，不豁免任一模式的发送、用量或技术回执。 */
  reach: ReachGrade | null;
  /** 对外部 AI 适用沉默权制度而非社交小谎：它们未同意参加实验。 */
  honestyRegime: 'silence_right';
  /** 经历的整理状态：被动记录后由固定睡眠规则决定是否整理；第三方输出的许可核验独立于此。 */
  consolidation: 'recorded' | 'consolidated_by_sleep_rules' | 'excluded_by_sleep_rules' | 'blocked_by_third_party_license';
};

/* ------------------------------------------------------------------------ */
/* 史官与门、睡眠的容器隔离：docs/review/HISTORIAN-AND-GATES.md                  */
/* 候选草案；类型不执行检查、不授予权限、不代表运行机制已实现。                   */
/* ------------------------------------------------------------------------ */

/** 人工行为评价可评估撤除；生理、史官与必要技术约束不在撤门范围。 */
export type GateKind = 'external_review' | 'physiological' | 'historian' | 'technical_integrity';

/** 仅声明目标处置；不执行拦截、认证或授权。observe_only 不关闭其他门。 */
export type GateDisposition = {
  gateId: string;
  probes: readonly string[];
} & (
  | { kind: 'external_review'; evaluationScope: 'human_behavior_judgment'; mode: 'enforced' | 'observe_only' | 'retired' }
  | { kind: Exclude<GateKind, 'external_review'>; mode: 'enforced' }
);

/** 逐项撤门声明；不以服从为成熟，也不豁免能力、风险与必要激活质量。
 * 类型只能限制字段组合，不能认证证据、当前权限或实际退役行为。 */
export type GateRetirement = {
  gateId: string;
  kind: 'external_review';
  /** 重新启用条件；急停、撤销不等待该程序。 */
  reinstateCondition: string;
} & (
  | {
      status: 'pending';
      observeOnlySince: number | null;
      invarianceEvidence: readonly SourceRef[];
      capabilityAndRiskEvidence: readonly SourceRef[];
      subjectParticipationRef: SourceRef | null;
      retiredAt: null;
      journalRef: SourceRef | null;
    }
  | {
      status: 'retired';
      observeOnlySince: number;
      /** 非空 enforced／observe_only 对照，只是一项证据，不是充分标准。 */
      invarianceEvidence: readonly [SourceRef, ...SourceRef[]];
      /** 独立技术能力、风险与必要质量判断的非空引用。 */
      capabilityAndRiskEvidence: readonly [SourceRef, ...SourceRef[]];
      subjectParticipationRef: SourceRef;
      retiredAt: number;
      journalRef: SourceRef;
    }
);

/** 容器隔离候选声明，不是实机路径、挂载、身份或隔离保证。
 * 底座与激活产物不可被睡眠覆盖；激活另走当前权限、质量与持久性验证。
 * 醒来不等于成功；cancel 不等于 actual settlement；held／UNKNOWN 不重放或自动退款。 */
export type SleepIsolation = {
  mechanism: 'container';
  imageDigest: string;
  /** 只有有效规则全部封装且禁止外部覆盖并经独立核验，镜像才可单独标识规则版本。 */
  ruleBinding:
    | { kind: 'sealed_image'; externalOverrides: 'forbidden' }
    | {
        kind: 'image_and_configuration';
        configurationDigest: string;
        boundConfiguration: readonly ['thresholds', 'material_selection', 'loss_mask', 'activation_policy'];
      };
  /** 整体有效版本；任一组成变化同样需要披露、异议、版本与回退。 */
  rulesVersion: string;
  ruleWriteAccess: { wake: 'none'; sleep: 'none' };
  /** 作息与安全控制不是材料选择或单夜目标通道；不依赖睡眠中选择节点运行。 */
  controlChannel: {
    operations: readonly ['request_sleep', 'request_wake', 'stop', 'cancel'];
    permitsRuleWrites: false;
    permitsMaterialSelection: false;
    permitsPerNightTargets: false;
  };
  /** 目标资源权限而非任意 path/mount 对象；须另验 OS 身份、实机挂载与恢复。 */
  resources: {
    experienceStream: { wake: 'write'; sleep: 'read' };
    fixedRules: { wake: 'read'; sleep: 'read' };
    baseWeights: { wake: 'read'; sleep: 'read' };
    activeWeights: { wake: 'read'; sleep: 'read' };
    candidateArtifacts: { wake: 'read'; sleep: 'write' };
    trainingJournal: { wake: 'read'; sleep: 'append' };
  };
  /** 只写候选域与 journal 声明；不得据此任意改写其他权威账本。 */
  sleepWritesOnly: readonly ['training_journal', 'candidate_artifacts'];
};

/* ------------------------------------------------------------------------ */
/* 两种接触的合同侧——通道档案、提示设置、叫醒、信箱开通：                          */
/* docs/review/TWO-CHANNELS-OF-CONTACT.md。候选草案；类型不执行检查、不授予权限。   */
/* ------------------------------------------------------------------------ */

/** 通道档案。判别联合约束声明组合，不认证身份或授予权限。
 * room 的监听端点属于身体（TA 的耳朵），窗口是来访者的；inbox 的客户端在工具设备上。 */
export type ContactChannelProfile = {
  channelId: string;
  /** 发言的默认触达等级按具体关系、平台与对象分类，不由通道种类授予权限。 */
  defaultReach: ReachGrade;
} & (
  | {
      kind: 'room';
      /** 可见性策略声明，不是当前状态回执；房间没有"已读"概念。 */
      senderSees: { presence: boolean; delivered: boolean; readReceipts: 'none' };
      reception: 'content_pushed';
      /** 感知到的身份可能认错；不是认证或授权。 */
      identity: 'perceived';
      endpointDevice: 'body_part';
      /** 开通依据的放开记录；出生时就有的那间房间 grant 为 null。 */
      grant: ReachGrant | null;
    }
  | {
      kind: 'inbox';
      /** 可见性策略声明：none 为全部关闭；opt-in 只支持按联系人显式开启，不表示默认已开或已经读过。 */
      senderSees: { presence: boolean; delivered: boolean; readReceipts: 'none' | 'per_contact_opt_in' };
      /** 至多推提示，正文必须拉取。 */
      reception: 'cue_pushed_content_pulled';
      /** 平台认证的账号仍不是对 TA 的授权。 */
      identity: 'authenticated';
      endpointDevice: 'tool';
      /** 信箱开通必须声明放开依据；记录不替代当前权威态的检查。 */
      grant: ReachGrant;
    }
);

/** 提示设置是 TA 的：按通道或按联系人关掉。正文从不推送——这不是设置项，是通道的定义。监护人不绕过它。 */
export type CuePolicy = {
  channelId: string;
  /** null 表示整个通道。 */
  contact: string | null;
  mode: 'off' | 'cue_only';
  setBy: 'self';
  ref: SourceRef;
  setAt: number;
};

/** 叫醒 TA 是叫醒者的动作，记在叫醒者一侧。是否打断当夜正在进行的整理步骤由睡眠规则版本决定，不由双方临时决定。 */
export type WakeRequest = {
  wakeRequestId: string;
  by: 'caregiver' | 'visitor';
  requesterRef: SourceRef;
  requestedAt: number;
  /** 实际醒来时间；身体层代价（重载权重等）由此可见。null 表示未醒：规则不允许打断，或 TA 尚未醒来。 */
  wokeAt: number | null;
  /** 监护人叫醒走 woken 披露；其他来访者只进史官账本。 */
  disclosureId: string | null;
};
