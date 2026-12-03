# Galatea

Galatea is a local systems and cognitive-memory architecture for a continuously running embodied agent. Its perception journal records what the system received, when it was received, and under which source authority. A later correction, a model inference, and a missing receipt have distinct representations. On two DGX Spark nodes, the visual encoder and the language receiver can exchange a recent event as native attention keys and values (K/V). Kingyo releases the first-party implementation under Apache-2.0. The research checkpoint is **2026-12-02 UTC**. [License](LICENSE) · [Research timeline](RESEARCH_TIMELINE.md)

## Architecture

1. **Two model processes.** Each Spark runs one Gemma 4 instance with tensor parallelism set to one. B can prefill an event, A can attach its layer-specific K/V at the receiver's token positions, and A can send an event query in the other direction. A RoCE transport carries typed messages. The receiver acknowledges usable data after the GPU read fence. Edge vision can supply projected image tokens. The first dual-node experiment captured three events and consumed one 30-layer event on A. [Transport](research/dual-spark-bridge/native/) · [Receiver](research/native-kv-ladder/ring_attention.py)
2. **Verbatim observations and derived state.** The append-only perception journal preserves the received bytes and their order. An independently held head can detect a truncated suffix. Records distinguish a person's report, the agent's inference and the absence of a receipt. Some indexes and views can be rebuilt. Approved, model-produced memory traces retain their serving-generation provenance and require backup as secondary state. [Journal](src/perceptual-journal.ts) · [Memory traces](docs/PERCEPTUAL-MEMORY-TRACE.md)
3. **Finding the right event.** Core combines full-text search, BM25, dense similarity and time features. Module 3 can select a uniquely authorized event by event ID, lexical terms and a half-open time range. In the morning/afternoon regression a cue alone is ambiguous. Withdrawing the morning event leaves the morning lookup empty. [Hybrid retrieval](src/memory-hybrid-retrieval.ts) · [Event index](research/native-kv-ladder/event_index.py)
4. **Withdrawal across causal dependencies.** A source change invalidates affected index entries, outstanding transfers and unpublished language output. In a short continuous window, later tokens can depend on an earlier event. In 60 public synthetic contexts, a shifted pairing exposed 23 such cases. Re-encoding the affected windows from authorized inputs matched the clean computation across 3,071,232 BF16 values on CPU. Erasure of verbatim originals across journals, backups and exports is outside the demonstrated guarantee. [Window inputs](research/native-kv-ladder/window_inputs.py) · [Window capture](research/native-kv-ladder/window_capture.py)
5. **Binding the cache to the producer.** The event cache key carries journal identity, event ID and version, committed sequence and an effective weight digest. Enabled adapters, their order, configuration and scale enter the weight identity. The runtime rechecks active rights and weights before consumption and publication. In a separate target-device repeatability test, the native CUTLASS expert backend reproduced both complete vocabulary tables bit for bit in 15 paired comparisons over six ordinary requests. [Identity checks](research/native-kv-ladder/check_cache_identity.py) · [Expert comparison](research/native-kv-diagnostic/expert_repair.py)

## Measurements and limits

| Measurement | Unit and scope | Result |
|---|---|---|
| Dual-Spark sealed shared buffer | 100 warm observations per route, to the receiver's GPU-readable acknowledgment | p95 of 30.010 ms for the small payload, 240.867 ms for the full 30 layers and 271.510 ms for cue-to-content retrieval. The registered targets are 5, 20 and 20 ms. |
| Vision prefill | One 192 × 192 image, 10 timed pixel requests per profile after warm-up | Budgets of 70, 140 and 280 yielded 64, 121 and 256 visual tokens. Preparation-to-first-token medians were 126.170, 170.120 and 290.273 ms. |
| Public correction and withdrawal | One development context, five questions, two displayed orders each | Both orders correct on 3/5 questions for the continuous teacher and 2/5 for the full bridge. The bridge-off control abstained on 5/5. |
| Native CUTLASS teacher rerun | The same ten public displays on A | 7/10 displays correct, 3/5 questions correct in both orders. All ten output-token sequences matched the earlier run. The earlier teacher's selected expert backend was unrecorded. |

The first public real-time rehearsal reached projected-image ingestion on B and ended before A generated a turn. There is no human-conversation or speaker-playback result from that run. Family-held-out accuracy, end-to-end speech latency and the latency target remain open. The sealed 96-pair final evaluation and all its indices, answers and derived data are outside this distribution. [Measurement definitions and UTCs](RESEARCH_TIMELINE.md)

## Run a synthetic check

Use Node.js 24.16 or later within the 24.x series and npm. The journal demo uses a new temporary SQLite database. The TLS fixture tests require the OpenSSL CLI and generate short-lived test identities.

```sh
npm ci --ignore-scripts
npm run typecheck
npm run demo
node --test test/perceptual-journal-anchor.test.ts
```

With Python and CPU PyTorch installed, run the module 3 check from the repository root. The output filename must be new. It exercises time and lexical ambiguity, source withdrawal, weight changes, and clean re-encoding on synthetic tensors.

```sh
out="$(mktemp -d)"
PYTHONPATH="research/dual-spark-bridge:research/native-kv-ladder" \
  python3 -B research/native-kv-ladder/check_cache_identity.py "$out/module3.json"
```

To regenerate the registered public A2/A3 synthetic board, run `python3 -B research/dual-spark-acceptance/offline/build_board.py "$out/board"` after creating the temporary directory above. Its twelve authored templates produce 60 contexts, 300 questions and 120 open probes. Keep the generated offline keys separate from the device input.

| Directory | Use |
|---|---|
| [src](src/) and [test](test/) | Core journal, retrieval, sleep and authority logic, with synthetic tests |
| [research/dual-spark-bridge](research/dual-spark-bridge/) | Native transport, model hooks, receiver and live-station components |
| [research/native-kv-ladder](research/native-kv-ladder/) and [research/native-kv-diagnostic](research/native-kv-diagnostic/) | Multi-event attention, lookup, repeatability and same-source refill checks |
| [research/gemma4-edge-image-embeds](research/gemma4-edge-image-embeds/) | Pixel geometry, edge projection and trusted projected-input adapter |
| [research/dual-spark-acceptance](research/dual-spark-acceptance/) | Public protocol, generators and offline scoring tools |
| [profiles](profiles/) | Selected historical source profiles for comparisons that used different interfaces |

The public edge startup uses a deterministic two-crop calibration pattern generated from coordinates. Its image and source have separate hashes. Measured historical runs used their original calibration input. Live integration also needs a site-provided Field16 `core_link` client and `look_frame.look_pair` two-crop producer. The Core demo and module 3 regression run locally with the dependencies listed above.

Target-machine reproduction also needs the operator's authorized model files, compatible engine and kernels, two configured devices, site-local transport and an independent runtime authorization. Site bindings in this export are examples or required local inputs. The release omits issued deployment bundles, live device identities and private evidence. Citation metadata and file hashes are included. [Citation](CITATION.cff) · [Attribution](NOTICE) · [Manifest](RELEASE-MANIFEST.sha256)

## 中文简介

Galatea 面向本地常驻具身智能体。Core 以只追加的逐字感知日账记录收到的内容、来源和顺序，用独立保存的链头核查截尾。事后更正、模型推断和回执缺失各有记录。检索结合全文、BM25、向量与时间特征。模块 3 可用事件 ID、词项和半开时段选择唯一仍获准的事件。模型形成并获批准的记忆痕迹保留生成代次，作为二级状态备份。

两台 Spark 各跑一份模型。B 捕获近期事件的原生 K/V，A 在自己的词位挂载并读取，也可反向发线索取件。事件键绑定日账、事件版本、提交序号，以及基座与有序适配器共同决定的有效权重摘要。撤回会沿事件依赖传至索引、在途帧和待发表语句。短连续窗的 CPU 对照覆盖了 23 个受前件影响的情境，重编后 3,071,232 个 BF16 值与干净重算逐位相同。日账原文、备份和导出的物理擦除另行处置。

第一轮已经实测双 Spark 全 30 层事件传递与消费、三档视觉首词时间和原生 CUTLASS 的重复性。全层载荷到显存可读确认的 p95 为 240.867 毫秒，仍高于 20 毫秒目标。公开五题上原生 CUTLASS 教师逐面 7/10、双序 3/5，范围限于一个开发情境。真人对话、留出家系质量和物理扬声器效果尚待验证。上方命令可在本地复现合成软件检查。第三方权重、私人日账与封存 96 对终验材料由原保管方持有。[研究时间线](RESEARCH_TIMELINE.md)
