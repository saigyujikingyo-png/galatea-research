# 公开 A2、A3 的双机执行

`public_runner.target.run_booked(ctx, endpoint, link, board, allocation_raw, recipe)` 是 Cedar 两台常驻 station 各调用一次的异步入口。它在已核身份的控制连接和已登记的 RoCE QP 上工作。调度者在同一物理根提供当票的 `Context`、endpoint 和 `RegisteredLink`。ISSUE 绑定 `ticket`、`public_allocation_sha256`、`registration_sha256`、`public_science_sha256`、双机租约和时钟界限。两端以各自的实际设备、权重原文件、进程身份和剩余时间入场。冷装后按分配书的原序完成整情境，两端报错都结算已经消费的请求。

## 登记和原件

运行环境提供同版 `galatea_duplex`、`model`、`station`、`duplex_contract`、pilot 模块，以及已签多事件科学包的 `source`。科学包保留原目录结构与 `MANIFEST.json`。两个 Spark 使用原镜像。冷装从原签 `reference/diagnostic_entry.py` 取 engine options，使用 `public_runner.worker.PublicWorker`。每份录取材料均由当班在票内绑定。设备侧登记入口可直接用以下命令调用。

```sh
python -B -m public_runner --device-zip "$DEVICE_ZIP" --registration "$REGISTRATION" \
  --tokenizer "$TOKENIZER" --prepared "$NEW_PREP" --out "$ALLOCATION" \
  register --ticket "$TICKET" --generation "$GENERATION" --contexts "$CONTEXT"
```

`--contexts` 接受公开 runs 原序中的一个或多个完整情境，`--all` 展开全板。登记器从六个原成员和原词表展开每个物理 UID，并用科学作者的 `bind` 核教师、接收器词元及坐标。生成配置随分配书冻结。工作进程按 SHA 重建分配书，A/B 冷装的是同一 checkpoint。CPU 登记与展开设备书也可直接调用 `book.open_board`。

B 的纯文本供体由 `public_runner.donors.capture_schedule` 登记。分配书只列会话顺序、EventRef、版本、UID、nonce 和注销位置。词元与来源跨度直接引用侧边签定的 `PUBLIC-INPUTS.json`。B worker 独立从本机物理 ISSUE、完整租约及 supervisor 收据核到该分配书，再按行打开纯文本供体。实际词元、无多模态/预置 embedding、原生 RoPE 坐标和每层 K/V 均在 worker 前向内验。捕获回件含独立来源 UTF-8 SHA、client/worker UID、nonce、event30 头及 60 份 BF16 段摘要。

B 每次只编码一个获准来源的文本，从原生 attention 调用截取 30 层 K/V。A 用独立收到的小清单登记，再以实际传输字节、设备拷回见证及 stream fence 建立挂载。全环在当前授权下按序使用。A→B 的反向线索在控制连接上只传本次不透明 UID 和纯题干词元。教师以原件顺序和题面生成，关桥以裸题面生成。每条开放答复和每个显示各用一个多词元请求，预填和续词共享该请求的 UID。各层在真实 RoPE 位置调用科学包的 `attend_queries`，原 O 投影实收的结果才计入见证。由 station 监控 STOP 和时窗，单次 forward 的本地 K/V 随请求结束或 abort 释放。

活环在注销前实际读取被撤件，同时先接住一份已经发出的同源载荷。注销后以原消息和原句柄分别尝试消费，再查询源索引、待发及未来请求和设备注册。B 的独立供体编码没有跨来源派生。干净臂在新的 worker scope、Peer、索引和活动挂载下，从保留原件与通知逐件重捕。新推理的请求身份各自登记。

## 归还

A、B 在各自 `job/TICKET/ROLE` 写 `allocation.json`、`original.jsonl`。每次模型调用前持久化其意图，以原客户端、worker UID、原词元、发出文本、实际可见输入和证据闭合。目标机角色日志记录原物理身份和引擎文件摘要。Cedar 同时保管各自的 cold-once、引擎、租约与清场原件。A 的读出丢失后按 UNKNOWN 封住原 UID。未启动项继续占分配书的原位置。两份原日志按角色归还，并从独立渠道供应其原字节 SHA，随后可装配 RETURN.md 的两个投影。

```sh
python -B -m public_runner --device-zip "$DEVICE_ZIP" --registration "$REGISTRATION" \
  --tokenizer "$TOKENIZER" --prepared "$NEW_RETURN_PREP" --out "$FIRST_TAR" \
  return --raw-root "$OWNER_RETURNS" --allocation "$ALLOCATION" --allocation-sha256 "$ALLOC_SHA" \
  --origin target --a-sha256 "$A_RAW_SHA" --b-sha256 "$B_RAW_SHA"
```

TAR 收两份原日志、事前分配书、A2/A3 投影和成员摘要。原请求中存逐件来源、题面、实际 token 及完整渲染文本。工程归还保留 stop/length、原发出词元与文本，内容质量由独立读者判定。科学接收范围见原 `MULTI-EVENT.md` 和 Bohr `RETURN.md`。
