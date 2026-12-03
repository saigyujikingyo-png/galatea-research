# 实时边缘话轮适配

首条接线从 CP1 的定向、当前、final 听觉记录和原 LOOK 开始，到 B 选事件、A 可读 ACK、Core 的 SAY、音箱游标和 Core 的已说历史结束。每轮持有自己的 requestId、body、对话 session、来源修订和 consent revision。Spark 预约 session 单独校验。B 用 Root 生成的 Focus message_id 作检索 request_id，事件回复该 Focus，ready 回复该事件。首个 focus_send 将这个 transportRequestId 同本轮人声 seq、track 和 requestId 对上。原 v0.3 感知和播放帧保持闭合字段。

## 挂接宿主

1. 在原感知入口，可信宿主先调用 LiveTurn.permits 核当轮 hear 或 vision 权限，再把原记录交给 hear 或 see。admit 接原 PerceptualCycle.receive，已经过该入口的记录传入其绑定的原回执。heard 的 origin 由协商过的来源通道给出。只有指向 TA 的获准词句送 A。同步登记者沿用 see。双机宿主调用 await see_async，以 register_projected_look 连接同一次 Core 准入、边缘投影、B 采集和 A 登记。边缘由 publish_edge_pin 通过控制路径交投影摘要；capture_on_b 在 B 取该独立摘要，register_on_a 在 A 独立取 B 控制件的摘要并返回已登记的 EventRef。登记完成前话轮保持 REGISTERING_LOOK。宿主取消等待时立即封住该轮。A 若已登记，晚到的回执保存在原物理记录中。A 从本地 Core 接受这次 LOOK 起，按确切来源、事件版本和租约监听 B 的授权撤回帧，先登记撤回版本，再通知仍在等待的话轮。gaze_focus 复用 field16 的 check_gaze。B 在真实捕获完成后调用 M3 的 ArchiveIndex.register_capture，使用独立捕获的 SHA、来源闭包、谱系和有效期。
2. 将已登记的 Peer(A) 传入 LiveTurn。focus 经 Root 的链路去 B。普通 SocketChannel 用 receive_event；RegisteredLink.receive 已完成一次受体挂载时，将原 Inbound 按 Focus 父 ID 路由给 accept_inbound。传入 RegisteredLink.clock_id 记录到达和准入所在的单调时钟域。B 的原 ArchiveIndex.select 按 transportRequestId 读事件。A 的 with_mount 检查消费前后权限。consume_station 调用原 station.business.Business.consume，只允许本轮的 A/event30。该工位的单词元原生回执供诊断；能产生长话轮的左脑须另行提供其真实选择。沉默同样有终态。
3. 已选择的 Speech 走 publish_selection。publication(scope, selected) 返回拥有实际接纳点的宿主端口；已有 Python 工作队列可用 galatea_duplex.publication.QueuePublication。Root 的 publish_if_current 等待容量在锁外，checked 回调内只执行本地 put_nowait。Core 从已接纳队列取出选择，用 createTurnOutput.commit 调原 port.commit，宿主在最终发送时再次检查当前授权。把同一 createTurnOutput.send 安装为该 cycle 的发送者，forward 沿原通道携带私有 scope 和原 SAY。原 Core journal 按 requestId 消费一次。网络、合成、设备调用及回复等待都在发表锁外。已交接和传输结果不明分别送 dispatch_result。
4. 边缘同一轮的 CP1Output 安装在已有 CoreMode 上。队列入口是原 Dialog.ev_q 的 put_nowait，提交原 core_cmd 事件。收到原 action/nonce 的命令在 CP1Output.queue 投递一次。原 Dialog 出队调用 CoreMode.command，忙时稍后由 start_say 开始。两处均重核本轮权限。源端与边缘分机时，各宿主必须绑定自身最终队列的当前授权和撤回通知；排入远端网络发送队列只证明本地交接。注册宿主不能提供边缘当前授权时，不发表到音箱。
5. 设备 owner 将原 SAY 建立的 native_turn 和原 link 绑定到 CP1Playback。say_start 表示 TTS 分块已入队，play_start 表示设备送出首样本，floor_acoustic 的 matched 表示这次输出在麦克风的声学抵达。原 Dialog 处理 play_end 后调用 progress，依据 confirmed_speech 的连续、精确、已完整合成并实播的分块保留码点下限。原 playback 经 Core 的 nonce 准入后才交 terminal，Core ledger 决定已说和未说文本。一个 cut 分块内部的字词保留未知。人声末尾采用绑定到同一输入 seq/track 的 floor_mouth_end 区间。时钟域或证据缺失时，差值为 null。听者主观听清程度需本人证据。
6. 宿主把 consent 失效、打断、链路丢失分别送 invalidate、invalidate("speech_to_her")、lost。把 Root 接受的 retract/withdraw 回调送 on_retracted/on_source_withdrawn，包含实际 ArchiveIndex 撤回和 RPCReceiver.retract 的原事务。tick 在等待或发声期间复核来源、挂载和时限。停播只针对同一 body/session/action/nonce，原回执可在 UNKNOWN 后到达。只有传输能证明原 Focus 尚未领取提交身份且零字节交接，才允许同一帧重试。SAY 和结果未知的提交沿用原 once 行为。

## 实时边缘视觉启动

`public_edge.py` 为公开排练启动原 Core，在链路回声成功后加载当次登记的 EdgeTower。它在同一工作线程用 `warmup_pattern.py` 生成的固定合成色块图（本公开版本独立校准样本） 做一次两裁片预热。粗图、细图各用本票对应的 `max_soft_tokens`；结果在本次调用结束时释放。首个获准 LOOK 使用同一塔、线程、画像和预算。`vision/warmup.json`、`vision/first-business.json` 各自记录两次真实 `encode` 的单调起止及返回 CPU 的有效行数。横向比较取两裁片 `encode_sum_ns`；另存各自完整墙钟端点和是否同几何、不同内容。`edge-ready.json` 的预热前后总序取自 Core 的原日账读口。

实机启动使用物理包的 ISSUE、双租约绑定及中央目录中的两端 register 回件。`edge_artifacts.py source --out <新文件>` 生成工单使用的边缘源码清单。边缘进程退出后，`edge_artifacts.py seal --run <本次目录> --out <新归还目录>` 封原始四行及获准的业务投影回执。整包的 `physical/edge_return.py` 用各端首次原件和独立摘要合读。只见意图的调用保留实际意图时刻，时长留空。以 CPU 启动的本地公开排练单记 CPU 作用域。

## 运行依赖和 CPU 复验

Root 通道需要容量感知的 Peer.publish_if_current(event_message_id, port)、RegisteredLink 和 QueuePublication。M3 使用侧边 7e134ab 的 bridge_index.ArchiveIndex。视觉投影入口由侧边维护在 944610d 的 research/gemma4-edge-image-embeds/projected_input.py。真实 A/B 各自持有原 Gemma-4-26B-A4B-NVFP4、修订 a19cfe00be84568a6867111c9a68c9c44fdcffe6、各 TP1，A4 依赖已签 event30 登记、模型 worker、EnginePort 和独立 CUDA 可读回执。

field16 的 voice_app.PATHS、listen.run、speak.run、tts_stream.Speaker、audio_io.run 和 CoreMode 是已有设备入口。实时听觉使用 Silero VAD、Smart Turn v3.2、sherpa-onnx Qwen3-ASR 0.6B，中文优先路径还使用原 SenseVoice。该宿主的 TTS 使用 Qwen3-TTS-12Hz-0.6B-Base、按语言核验的音色指针与参考摘要、流式解码和音频路由。交接手册 H22/H23 保留中英 V1 和日语独立音色验证。该 field16 历史指针为 v6-bright，zh/ja 用 x-vector、en 用 ICL。正式场次由语音 owner 绑定当场批准的三语版本；设备首包、声学首声和真人整轮各有自己的证据。

合成入口是 simulate_turn.py。Python 需要 Pillow、NumPy、Root 的 dual-spark-bridge、侧边 native-kv-ladder 和 field16/source。Node 使用项目指定的 24.16。下面从已建 INDEX 的独立测试根执行，GALATEA_NODE 可指向已登记的 Node 可执行文件。

```sh
export TMPDIR="$PWD/tmp" TMP="$PWD/tmp" TEMP="$PWD/tmp" CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$BRIDGE_SOURCE:$M3_SOURCE:$FIELD16_SOURCE"
python3 -B "$LIVE_SOURCE/simulate_turn.py" > turn-evidence.jsonl
```

合成数据使用真实 M3 与 Root Peer，真实 Core 进程、SQLite journal 和 field16 的命令分派、断句回执。模型数值、音频工作线程、设备时点均由合成夹具提供。测试输出中的声学区间只用于核对端点关联和换算。
