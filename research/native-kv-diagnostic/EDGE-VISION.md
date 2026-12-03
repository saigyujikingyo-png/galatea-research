# 边缘视觉嵌入与右脑高刷裁定

生产方向为 Azure Kinect 的原始画面留在边缘机。边缘端对粗全景和清晰裁片分别执行同版图像处理、Gemma 视觉塔、池化、有效位置筛选及 `embed_vision` 投影。向 Spark B 发送按裁片排序的 BF16 语言空间向量、来源句柄、裁片几何、采集时刻、模板及权重版本。左 A 和右 B 各 TP1，Spark 间的语言 K/V 传输沿自己的电缆单独计时。开发验证用公开合成画面。用户与实验员的新讨论

## Spark 原镜像的接口

从上窗已退出的实际业务容器和独立只读 CPU 容器各取源码，镜像 ID 为 `sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2`。Gemma 多模态实现 SHA-256 是 `21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4`。它与 v0.32.0 标签的提交 `5df63a7203cdb9328d824a27b682e77c7b9928be` 对应。CPU 从导出文件执行真实的 `_parse_and_validate_image_input`，提供 image_embeds 触发明确拒收。图像处理器的普通入口期望 image_processor_items 和原始图像尺寸以展开占位符。单开通用 mm embeds 标志不足以接收 Gemma 图像张量。[模型解析及视觉塔](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/gemma4_mm.py#L1190)

启用 `--enable-prompt-embeds` 可让接收端消费语言空间软行。0.32.0 的 HF renderer 在只有文本与 prompt_embeds 时生成 EmbedsPrompt、全长张量与 token/embed 掩码；在混有其他模态时另建含 mm_kwargs、哈希与位置的模态条目。runner 可将已投影张量直接注入编码器缓存。Gemma 26B 此配置的 PLE 维为 0，视觉双向注意力却已打开。runner 依赖真实多模态区间构造滑窗层图像双向块，模型对全局层清除这些区间。直接把视觉软行当普通文本位置会丢失这项语义。[renderer 两条路径](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/renderers/hf.py#L1094) · [runner 区间](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_model_runner.py#L2354) · [实际检查点配置](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4/blob/a19cfe00be84568a6867111c9a68c9c44fdcffe6/config.json)

优先试一个受控的接收适配器：从每份投影向量构造真实模板的 BOI、N 个图像位置与 EOI，按图区间给出原始 offset、length、is_embed 及 mm_feature，并复用 runner 已编码张量的缓存通路。原生占位的两个包围符保留为文本嵌入，每一块图片保持独立 span。若所在入口只接受用户侧预拼 EmbedsPrompt，改在模型适配器接入具名图像嵌入项，补输入解析、嵌入项处理与 prompt update、字段校验、已投影直通和多裁片顺序。裁片各自核实际有效长度、宽 2816、dtype、权重和处理器摘要、边界与撤回句柄。两条路径都要以实机 A/B 验证，不给生产接口预签通过。[缓存直通](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/worker/gpu_model_runner.py#L2797) · [图像词元展开](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/gemma4_mm.py#L333)

先在 B 用同一公开图取得真塔的投影，原字节回送 B，逐处比较 token IDs、BOI/EOI、各 span 的起止、旋转位置、25 个滑窗与 5 个全局层的掩码和实际输入嵌入。新增路径上的视觉塔调用计数应为 0；多块各自重排、少行和错误检查点均须可检出。普通重跑的实测波动单独列出。之后再把同版视觉分片与投影加载到边缘，按相同 dtype、图像与预处理比较 B 原产向量，记录跨 GPU 精度差、峰值显存、编码时延、接收时延与内容对照。粗全景加细裁片另验来源关联、带宽与视觉质量。估普通接收原型与 CPU 回归 0.5–1 工程日，若需原生 Gemma 适配估 1–2 工程日；边缘一致性与双端接通再估 1–2 工程日。两端同时实测用正式窗口，当前新增云费 0。[冻结的投影读点](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/model_executor/models/gemma4_mm.py#L1441)

## 高刷小票的独立估单

准予准备公开输入的零更新测速票，在当前重复性诊断之外单独签发。固定相同的一张方形公开图和同一短文本；三档按平衡顺序交错。每档一组图文和一组等长纯文本时序对照，每格 1 次预热、10 次测量，共 66 请求。等长文本只用于语言预填成本。每次完整预填、最多一个采样词，TP1、单并发、禁前缀与图像编码缓存复用。一次预填已经产生首词 logits，采样与主机回传单列。冷启与预热单列。接受计数、未回请求与分母均留档。

| max_soft_tokens | 方图尺寸 | 有效 patch / 容量 | 有效软行 | 每帧单裁片 BF16 净载荷 |
| ---: | ---: | ---: | ---: | ---: |
| 70 | 384² | 576 / 630 | 64 | 360,448 B |
| 140 | 528² | 1,089 / 1,260 | 121 | 681,472 B |
| 280 | 768² | 2,304 / 2,520 | 256 | 1,441,792 B |

方图数值由原镜像函数在 CPU 实算；其它宽高比按每张图重新计算。在 2.5 Gbit/s 下三档单方向净字节理论耗时约 1.15、2.18、4.61 ms。既有 1.46 ms 是另一种小载荷的边缘至 B 实测。边缘直连接口已允许 B 主动连回；连接方向根据采集与回压逻辑确定。已测网络与边缘负载 · 直连复验

读取主机预处理与 H2D、视觉塔、池化和投影、语言预填、logits/首词采样与回传各自时点。GPU 段用同流 CUDA 事件及明确的完成边界；host 用 monotonic，时钟跨机用源端就绪到目标可用 ACK。报实际 patches、软词位、文字长度、命中缓存数、每格 n、p50 及最大值，保留逐行原件供分位复算。计时开销与各段可能重叠另列。每帧真实编码、网络及右脑截止期均有证据后再算可持续 Hz。首窗 307–323 ms 含看护及归档，无法直接分出视觉塔份额。工作量估 2–4 工程小时和 Spark B 一个不超过 30 分钟新窗，本阶段仅估单。
