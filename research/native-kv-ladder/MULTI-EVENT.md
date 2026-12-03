# 多事件原生注意力与公开输入

本轮在两个 Gemma4 TP1 实例之间传每件事件的 30 层原生 K/V。B 单独编码每件，A 保留自己的用户轮前缀、题面和本请求已经生成的词。独立编码的隐藏态与教师连续阅读的隐藏态由模型比较。输入词元相同、位置正确或 CPU 算子通过，都不能代替这个读数。

## 两端各自收到的词元

`ring_inputs.PublicRingInputs(acceptance_root, tokenizer_root)` 打开原公开设备六件、原模板及分词器，按原登记的 SHA-256 核对。通过 `ring_inputs.ref_for(event_id)` 还原公开来源的 EventRef。下表中的 ids 都是原词表的整数序列。

| 请求 | 实际物理输入 | 可复查入口 |
| --- | --- | --- |
| B 独立捕获 | 单独一个来源的用户轮，含原编号和原文。每件从自己的位置 0 开始。保留 `[3,len(ids)-2)` 内的原生 K/V，含该行的起始换行 | `donor(event_id) -> (ref, ids, (start,end))` |
| A2 桥开 | 仅本题实际显示 u 或 v 的完整提示，分别独立发。A→B 聚焦只读纯题干，不含候选及顺序 | `receiver(qid, "u" 或 "v", state=...) -> (ids, focus_ids, layout)` |
| A3 桥开 | 仅该开放追问，每条用单独的新请求，彼此不见回答 | `receiver(pid, None, state=...)` |
| 关桥 | 同一份 A 的实际 ids，本次没有外部事件，正常调用原引擎 | `receiver(ident, display, state=..., bridge=False)` |
| 连续教师 | 在一个新请求内，按原序把当前获准的来源和同题实际提示交 A | `teacher(ident, display, state=...) -> ids` |
| 实时 A 续词 | 原 A 的实际输入加本请求已经授权、由引擎实际生成的词元，按该请求真实工作位置进入后续步 | 沿同一个请求更新 `Layout.local_tokens` 与本层 local K/V，依次调用 `receiver_query_positions`、`attend_queries` |

`public_index()` 只派生原件摘要、半开词位和输入计数。原登记包含 60 情境、780 份独立事件、600 个实际选择显示和 120 个开放追问。撤回前、后的 1,440 份渲染均以相同方式核对。把 A 的前三词、按序 B 事件的词位及 A 其余词元拼接，逐词得到同一状态的原生连续教师输入。移位前后的 A 物理输入相同。每个 A2 双序对共用同一份纯题干聚焦。登记指数用于核输入与位置，不提供答案。

## 原生算子

`ring_attention.ABI_VERSION` 为 `galatea.native-ring/1`。每个 `Layout.ordered(local_tokens, [(EventRef, source_start, source_end), ...], prefix=3)` 最多接 16 个已获准、有序、独立编码的事件。不能同时放同一来源同一件的两个版本。B 的源位置始终保存在原捕获上。A 的位置 0 至 2 保留原生用户轮前缀 `[2,105,2364]`，随后依次安置 B 的事件范围，再接 A 的第 3 个零基词位与其余实际词元。

- `receiver_positions(physical, layout)` 核对完整单请求预填。多词后端可调用 `receiver_query_positions(physical,layout)`，将本次实际物理位置转成同一布局的模型位置。执行原 Gemma4 的 Q/K 旋转前传入这些位置。引擎的物理 token IDs、slot 和累计长度照实际请求登记。
- `attend_queries(depth, query, local, captured, layout, *, query_positions, rotary, scale, window, cap=None)` 返回 BF16 `[nquery,16,width]`。Q 为原生 norm、RoPE 后本步的一个或多个真实行。query_positions 是这些 Q 实际使用的 int64 逻辑位置，严格递增，只能落在 A 词位。local 是本请求本层截至当前的全部原生 post-RoPE K、post-norm V，以及对应的实际逻辑位置。`captured[EventRef]` 是本层 B 捕获的源坐标 EventKV。Q、local、captured 与 rotary 表在同一计算设备。原预填入口 `attend_layer(..., *, rotary,scale,window,cap=None)` 传入全部 A 的 Q。
- 1 至 30 为一基层号。6、12、18、24、30 各有 2 个 KV 头、宽 512，使用原生部分旋转。其余 25 层各 8 个 KV 头、宽 256。每次从 B 的原始 K 移到本次 A 的实际位置，V 保持原值。每个 Q 只看 `age=qpos-kpos>=0`；滑窗还要求 `age<1024`。本地与所有外部来源共用一个 FP32 归一化分母，只在输出转回 BF16。原权重的注意力 scale 是 1，注意力软封顶为空，输出词表的 30.0 软封顶另在模型末端。
- `ring_prefill.ring_prefill(inner,runner,*,ids,nonce,layout,captures)` 给单请求、全预填、一次发词提供原生接点。已借用的 `captures[ref][depth]` 来自完整 event30 挂载。实际模型的 rotary 消费位置逐层核实，每个 O 投影实收替换张量才计一次。共享的 rotary 模块只挂一个见证钩子。A 的原头部使用原内核输出。实况多词后端调用上面的 `attend_queries`，按会话生命周期管理真实本地 K/V、发词与 abort。

## 实际来源的使用和撤回

`PublicRingInputs.actions(context,clean=False)` 按已登记的事件先 ingest，在注销通知前给出 `before_withdraw`。先完成有读数的使用，再按 `withdraw_source(SourceRevision)` 撤回该来源版本，接着 ingest 独立的注销通知。`clean=True` 从全空会话按原序只装保留件和通知。新旧状态的 A 请求、local K/V、待发结果、实际卸载和来源补录分别留痕。跨来源的派生件随祖先一起失效，单件撤回用原桥的 `retract(EventRef)`，保留同一个来源的独立兄弟件。

`with_live_ring(peer, ordered_message_ids, layout, operation)` 在原 Peer 的前后使用检查内逐件比对实际回执的 ref、event30 和源范围。发布仍用同一不可变消息 ID 元组交给 `publish_live_ring(peer,ids,port)`，在宿主队列有容量时才作最后一次原子核权并写出。一次多词请求中只允许增加本地词数。若来源、环顺序或挂载失效，立即中止这次生成并清理已经依赖它的本地 K/V 和待发结果。重新推理须从仍获准的原始输入和新挂载开始。

## 实测范围

`check_ring_attention.py` 使用原 vLLM 的旋转代码，在一个登记情境的 12 件、30 层 CPU 合成张量上，与直接在目标坐标生成 K 的独立密集注意力比较，同时检查三步累计本地 K/V、单词与两词同块、错供和 1023/1024 边界。`check_ring_prefill.py` 用镜像原 `Gemma4Attention.forward` 与 CPU 合成投影验证实际调用链。`check_public_withdraw.py` 按 60 个原公开情境实走两端 Peer、B 索引、A 的挂载/卸载和独立重放，载荷取实际捕获的输入词元字节。`check_ring_grants.py` 另测两来源、同源兄弟、间接撤回、在途迟到和输出排队时失权。真实模型读出、跨机 ACK、实测时延与真人交互各由对应运行回件验收。

## 模块 3 换权重、预取与撤回

在受权日账范围内，K/V、模块 3 索引和视觉嵌入均作可删除、可由获准原件重建的运行时缓存。感知的逐字依据是日账。浅睡形成的新痕迹按独立批准保存，需备份。文字回忆和睡眠产出都保留通往原件的指针。

`event_index.EventCacheKey(journal_root, event_id, version, journal_seq, weight_digest)` 为缓存身份。和来源权限的 `source_id`、`epoch` 分别核验。`journal_root` 逐字采用 Core 的 UTF-8 JSON 数组 `["PERCEPTUAL_JOURNAL_V1",journalId,bodyId]` 的 SHA-256。序号是同一日账所有 stream 已提交的正安全整数。事件重传、重编码和物理到达乱序都保留原序号。未知发生时间保留空值。

`event_index.loaded_weight_digest(checkpoint_sha256, adapters)` 接收 worker 实际验证的检查点和按应用顺序排列的记录。每条含 `enabled`、`weights_sha256`、`config_file_sha256`、`scale`、`targets`。活动配置的 SHA-256 输入为紧凑 ASCII JSON 数组 `["galatea-adapter-application-v1",config_file_sha256,scale_hex,sorted_targets]`，无换行。scale_hex 为 IEEE 754 binary64 的八个大端字节、十六个小写十六进制字符。目标为实际展开的模块路径，按 ASCII 排序。最终摘要的输入是 `["galatea-runtime-weights-v1",checkpoint_sha256,[[adapter_weights_sha256,adapter_config_digest],...]]`，编码相同，依实际启用顺序取值。全部停用时该列表为空。当前无适配器，原十件文件规范映射摘要 b2099a4e…72be5 对应活动摘要 ae54278cf8cc55f44594ee8480741bff5be93ae0ace87639928acf54ce4ff533。可塑层或合并权重有变化时须重新实核实际加载的完整检查点。A、B 各自见证本地实装。

B 构造 `bridge_index.ArchiveIndex(session, allows_source, read_payload, *, active_weights, journal_root, now_ns)`。独立控制的 `register_capture(ref, *, sha256, cues, sources, expires_ns, parents=(), cache_key, occurred_at_ms, lexical_terms=())` 录入原件键、词项和来源闭包。`read_payload(ref, cache_key)` 从按整键存放的模型库预取并返回保有采集键的原 `EventPacket`，未命中返回 `None`。索引实际核其 ref、键、SHA、闭包和更早截止，并在读完再次核权。

桥调用 `select(source_id, epoch, focus, *, request_id, expires_ns, receiver_weight_digest, lexical_terms, occurred_range_ms)`。时间取发生时刻，半开区间以 UTC 毫秒计。名称、数字及其他获准结构化词项按 NFKC 和大小写归一后精确合取。允许只给事件 ID，版本可选。有歧义返回空。错范围、已撤源或不同权重均不能跳选其他事件。向量可提供额外线索，单选还须满足这些条件。装载、实际消费和发表均复核独立控制键及实时权重。换版由宿主调用 `retire()` 卸全批，已建选择、挂载和未发表消费随同失效。冷启从仍获准原件重编，按新键登记。

CPU 复验使用桥 796a045e047cad06589e13dee548386a90493a3b 的实际帧编解码、两端 Peer 和同一 ArchiveIndex。check_cache_identity.py 包含 72 个时段/错供查询、存储包键或来源替换和换权重控制。另用只改变 O 的三层合成算子验证旧 K/V 被拒和获准原文重编，独立清洁计算逐位核 1,200 个 BF16。实际双 Spark 的加载签名和新代捕获按新物理票回件。
