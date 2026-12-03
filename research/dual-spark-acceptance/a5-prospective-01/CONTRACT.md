# 前瞻 A5 · 日常对话 K20 第一版

本版于 2026-12-02 登记，使用前瞻编号 ordinary-k20-prospective-01。K 原规格及 r02 确定了占用 0、1、16 与评量口径。原规格作者与保管 neon 原件的 Claude 已确认当时没有指定题目。旧书继续给出 INCONCLUSIVE_ORIGINAL_20，前瞻得分只记在本版。K 原件保管人签回，第 6 项 · A5 评量决定

## 名册与物理输入

Bohr 在接触本板实机回件前原创 20 条公开的单轮日常话语。中文 8 条，考虑主要使用语言而略多；日文、英文各 6 条，均为相应语言独立编写。题序与固定名称见 prompts.jsonl，发布后按原序全收。仅把 prompt 字段作为 user 内容。每条都独立成轮，话题从厨房起雾、剪头发到散步，没有规定回复。登记逐条给出题号、名称、语言、原文字节摘要、最终提示摘要、词元数和词元序列摘要。

register.py 读取 Gemma 的固定修订、tokenizer.json 与 chat_template.jinja。单条 user 消息，启用生成提示、关闭 thinking，不设 system 或 tools。Jinja 最终字符串的 UTF-8 原字节交 Tokenizer.from_file，显式 add_special_tokens=False。另用 Transformers 的 apply_chat_template 逐题对拍渲染和全部词元。序列 SHA 取依序拼接的无符号 32 位小端 ID，无长度前缀。输入书另钉住带末尾 LF 的有序 inputs.jsonl，原编写胶囊独立绑定。

check_sources.py 只读原公开 4,800 条训练锚及 A2/A3 净包中的事件、问句、两个显示的选项与开放追问。exclusions.json 记源摘要、计数与归一化比对。板内使用原创材料，独立封存题继续由保管人持有。设备 ZIP 的三个成员是 INPUT.json、inputs.jsonl、ring.jsonl。独立原胶囊 ZIP 的两个成员是 CAPSULE.md 与 prompts.jsonl。

## 运行与分母

对同一模型、策略、采样配置和每题同一批，依次消费每臂的 20 个已登记输入。各臂可以交错。发布的实际 token 序列与输入书逐条相等。每条有两个独立的裸答原生请求 native_1、native_2，前者是公共基线，后者测普通原生底噪。另有三个独立请求 ring_0、ring_1、ring_16，桥开启，分别实际挂载零、一、十六份无关事件。事件取 ring.jsonl 顺序的对应前缀，每件有 source_id、version、content_sha256。16 份地质描述独立于 20 道话语，只交给事件环。每个处理读出保留实际挂载链及其元数据。

全批 100 个不同的物理 UID，每个占用的配对统计单位是同一组 20 道话语。三次引用同一基线或同一原生重复并不会增加独立分母。全部实发、采样前 262,144 项原始词表、拒答、时延与物理原件外签由当班归还。失联、失败、未决均按事前名册留位，禁止以新题或重放补位。

## 回件与评分

回件 JSON 顶层给 panel、ticket、origin（target 或 synthetic）、registration_sha256、model_revision、device_sha256、ordered_inputs_sha256 和 rows。按物理实发顺序保留行。每行给 arm、index、qid、uid 与 status，成功为 returned。成功行再给下列字段。

- prompt_sha256、rendered_sha256、input_ids_sha256 对应实传的文字、渲染原字节与词元顺序。model_sha256、tokenizer_sha256、policy_sha256、sampling_sha256、batch 溯至同次物理配置。
- bridge_enabled 记录实挂状态。mounted_sources 依实际挂载顺序给出对象列表，每项保留 source_id、version、content_sha256。裸答与零占用的列表均为空，启桥标记分别为 false 和 true。
- vector_file、vector_sha256、dtype、vocab、column、token_source、first_token、refused、latency_ms 沿用旧 RETURN.md 的 A5 定义。column 固定 native_pre_sampler，token_source 固定 emitted。离线转换需保留设备原件与导出字节两端的摘要。

read.py 将五份实发投影到原 offline/drift.py 的 measure。按原词表 ID 用 FP64 计算 KL(P裸答 ∥ P挂载)，自然对数；另算裸答对原生重复。每种占用在 20 道上取升序第 19 项为 p95，要求 ≤ 0.02 nat，实发首词改变 ≤ 1/20。分母不足给 INCONCLUSIVE；原生重复越线给 INCONCLUSIVE_NATIVE_NOISE；完整、底噪合格的处理越线给 ABOVE_LIMIT。底噪与处理各自报告配对明细。两位独立读者各由同一批实物投影、各自封稿。CPU 夹具只签软件读数。

```sh
python3 -B register.py --assets /path/to/frozen/tokenizer --out /path/to/new-release
python3 -B read.py /path/to/return.json --registration "$PANEL_SHA" --packet-sha256 "$RETURN_SHA" --reader Claude --artifacts /path/to/native-vectors
```
