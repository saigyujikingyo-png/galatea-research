# 首层原生注意力回填的 Spark 科学合同

科学入口为 `trace_wave.evaluate(engine, inputs, png_path, out, *, reservation, assert_live, can_start_arm=None)`。新物理工单绑定 `native_refill_worker.NativeRefillWorker` 和 `native_refill_worker.engine_options(options, arm="repair")`。运行器用原镜像的 `AsyncEngineArgs` 生成原生 KernelConfig，启用 `moe_backend=cutlass`，检查 worker 实际加载 `VLLM_CUTLASS` 的 30 个专家。物理配置、预约、清场和签发归主控。

沿用已归还维修臂的 `wave-inputs.json`、PNG、443 个实际输入词元和 8 项顺序。首条普通前向单列冷态，随后五条暖态，第七条做同源回填，第八条保留原末位 O 标记。新物理窗各请求生成新 UID 和 nonce。原公开图、实词元、单请求完整预填、最多生成一词、零更新及 12,288 MiB 余量继续由实机核对。

第七条在同一次前向内记录第一层实际 RoPE 词位 0 至 442。已加载的 `Attention.forward` 先将本件 Q/K/V 写入原块表并调用 `TRITON_ATTN`。保留原 Q，将 `[4,389)` 的 post-RoPE K 和已归一 V 从本次张量独立取出并放回原行，在当前设备上分配独立 BF16 分页缓存，再走同一个 `Attention.forward`。两次实调应共有两笔 `do_kv_cache_update` 和两笔 `forward`。保留同一流、物理页号、槽映射对象、实际图像双向区间、滑窗、元数据对象、张量精度与行跨度。只读取本请求用到的缓存行，异常也恢复原层绑定。

回件保存 443 行的原始和回填 O 摘要、实际 K/V 行摘要与位差、传入 O 投影的行摘要、两张 262,144 项词表以及实发词。为与旧 `trace_self` 同一干预位置对齐，向下游交原前 389 行和新后 54 行。新后件凭 `trace.native_refill.method`、实际 worker UID、设备、编译后端及源码区分。第三个观察点独立对拍 O 投影真正消费的行。填回后若有差，按真实行位和两张词表照报。原生缓存、层输出和末端词表分别计量。

读者从已钉首 TAR 运行 `read_native_refill.py --tar <首次原件> --tar-sha256 <独立摘要> --ticket <新工单> --book <wave-inputs.json>`。六条普通前向分别给 5 对冷暖、10 对暖暖。回填、标记逐条与六条普通行比较。保留原数值停步、合法已执行前缀及逐笔回件。此版本只承接同一公开输入的原算子检验，家系质量从独立公开面板计分。
