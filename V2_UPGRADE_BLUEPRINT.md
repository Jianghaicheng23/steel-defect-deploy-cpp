# steel_defect_deploy_cpp v2 升级蓝图与实施规范（v2.1 定稿版）

> 版本：v2.1 定稿版（更新日期：2026-12-26）  
> 目标：把 `steel_defect_deploy_cpp` 从离线三线程批处理 CLI，升级为面向**嵌入式 Linux 应用开发**与**通用 C++ Linux 系统开发**岗位的树莓派端侧守护服务 + PC 上位机双向管控闭环。  
> 状态：Stage 0 已完成并冻结推送；v2.1 工程护栏已收敛定稿，按 Stage 1 → Stage 4 分阶段落地与验收。

---

## 1. 文档用途与决策快照

### 1.1 仓库与 Git 状态快照（核查于 2026-12-26）

- 主项目路径：`/home/jiang/Code/steel_defect_deploy_cpp`（在 `linux_lab` 中软链接为 `/home/jiang/linux_lab/ref_project/steel_defect_deploy_cpp`）。
- 远程仓库：`git@github.com:Jianghaicheng23/steel-defect-deploy-cpp.git`（公开仓库，完整保留 v1 基线与 v2 演进轨迹）。
- Stage 0 已完成：
  - `main` 与远程 `origin/main` 锁定纯 v1 基线提交 `21f4034`（`21f40348b884a046d147ed139896f756e4b09748`）。
  - 附注标签 `v1.0-baseline` 指向 `21f4034` 并已推送至 `origin`。
  - 当前开发分支：`feat/v2-edge-service`（基于 `v1.0-baseline` 切出，随时可无损回退）。
  - 模型权重（`models/*.onnx`、`models/*.mnn`）保持 `.gitignore` 忽略，可在 GitHub Release（基于 `v1.0-baseline`）作为附件留存。

### 1.2 已拍板执行参数

- **协作开发模式**：授权按 Stage 1–4 分阶段由 Agent 直接修改源码，每阶段完成后运行验证门禁，由用户复盘、编译与实测验收。
- **协议载荷编码**：**6 字节大端二进制帧头 + 紧凑零依赖扁平 JSON 文本载荷**（仅单层基础标量键值对，无嵌套对象或嵌套数组，防递归爆栈且兼顾联调可读性）。
- **蓝图修订结论**：已整合初版可行性分析的 7 项改进建议与二次复盘的 5 项设计纠偏/护栏，形成本 v2.1 定稿版。

---

## 2. 项目定位、岗位目标与现有硬件边界

### 2.1 目标岗位与能力对齐

- **主投方向**：嵌入式 Linux 应用开发、通用 C++ Linux 系统开发。
- **技术侧重**：优先沉淀 OS/POSIX 系统编程、异步信号安全退出与 `eventfd` 唤醒、并发同步与分层 TSan/ASan 质量门禁、非阻塞 TCP 状态机与协议设计、`systemd` 服务化、运行期可观测性与长稳压测能力，而非继续堆砌纯算法调优。
- **前置训练底座**：`linux_lab` 全部 10 讲微实验已通关（虚拟内存布局、RAII 智能指针、动态库链接、文件描述符、互斥锁、死锁与 GDB、条件变量与 `BoundedSafeQueue`、Valgrind/ASan、TCP 长度前缀/防 `SIGPIPE`/断线重连、`sigaction` 与 `/proc` 采样）。

### 2.2 现有硬件条件（零额外采购）

| 设备 | 硬件与系统规格 | 在 v2 中的职责分工 |
| :--- | :--- | :--- |
| PC（开发/上位机） | Windows 宿主机 + WSL2 Ubuntu 22.04（AMD Ryzen 5 3500U，4 物理核 / 8 逻辑线程） | 代码开发、分层 ASan/TSan 质量门禁、运行零依赖 PC 上位机 `tools/edge_console.py` 与 SQLite 落库 |
| 树莓派 4B（端侧） | 4 核 Cortex-A72（600–1800 MHz），4 GB RAM，Debian 13 `aarch64`（`Linux 6.18.34+rpt-rpi-v8`），`g++ 14.2.0`，MNN 2.7.0 | v1 实测 360 张 NEU-DET MNN 4 线程异步吞吐 `20.85 FPS`；v2 部署为 `systemd` 常驻守护进程并执行长稳压测 |
| 商用 USB 摄像头 | 标准免驱 UVC 摄像头，Linux 内核 `uvcvideo` 自动挂载 `/dev/video0` | 实时采图、上位机远程热改阈值效果演示与远程抓拍（`snap`）；可复现的吞吐/P99/长稳压测仍使用本地图片目录/视频 `--loop` 回放 |
| 局域网 | PC 与树莓派连入同一 Wi-Fi / 热点 / 网线直连 | 承载 TCP 遥测与控制长连接；因 **WSL2 默认 NAT 网络隔离**，联调优先直接在 **Windows 宿主机** 运行 `tools/edge_console.py`，或提前配置端口转发 |

> 供电与散热提示：树莓派跑 15–30 分钟长稳压测时确认使用稳定 5V 3A 电源。Stage 2 的 SoC 温度采样会如实记录温升与延迟变化，可用于分析热降频对 P99 尾延迟的影响。

---

## 3. v2.1 核心架构评估与设计护栏（12 项收敛规则）

### 3.1 四块 `linux_lab` 成果的改造要点

| 模块 | 决策 | 原版源码核查锚点 | v2.1 工程改造标准 |
| :--- | :---: | :--- | :--- |
| 异步信号安全退出 | **必合入** | `src/main.cpp` 原先仅用 `std::signal(SIGINT, ...)`，漏捕 `SIGTERM` | 改用 POSIX `sigaction` 捕获 `SIGINT` 与 `SIGTERM`；采用**双 fd 隔离**：全局 `signal_eventfd` 全生命周期不关闭、只由信号处理器写入；每个 `TelemetryClient` 独占 RAII `wakeup_fd` 处理普通结束与入队唤醒 |
| 运行期可观测性 | **必合入并重构** | `PipelineStats` 原先仅在退出时输出全程均值 | 固定容量 512 的延迟环形缓冲算 `P50/P95/P99`；**单采样驱动者原则**：开启遥测时唯一由 `t4_telemetry` 定时调用 `SystemSampler`，关闭遥测时唯一由 `t3_post`（异步）或同步主循环按 `steady_clock` 间隔低频采样 |
| 网络遥测与隔离 | **必合入并重构** | `include/bounded_safe_queue.hpp` 已内置 `kBlock` 与 `kDropOldest` | 可选第 4 线程 `t4_telemetry`，不传 `--telemetry-host`/`--telemetry-port` 时不创建线程；独立 `BoundedSafeQueue`（强制 `kDropOldest`）；`O_NONBLOCK` + `poll(200ms)` + `MSG_NOSIGNAL`；仅传轻量事件与周期心跳，绝不传原图 |
| 内存与并发门禁 | **去冗余并分层** | WSL2 Valgrind 已验证单测/ORT/MNN `definitely lost: 0` | 第一层严格零告警的 `build_asan` 与 `build_tsan` 关闭 `ENABLE_ORT=OFF -DENABLE_MNN=OFF`，从动态加载层剔除未插桩第三方库；用 Mock `IDetector` 覆盖完整三线程流水线；链接 ORT/MNN 的完整二进制预留 `lsan.supp`/`tsan.supp` |

### 3.2 v2.1 关键设计护栏清单

1. **双 fd 信号与业务唤醒分离**：全局 `signal_eventfd`（`EFD_NONBLOCK | EFD_CLOEXEC`）通过 `std::call_once` 在注册信号前创建一次，进程生命周期内永不关闭；handler 仅写无锁原子标志与 1 次 `uint64_t{1}`，读端唤醒后**不清空**以维持电平有效（`compare` 多轮运行与进程内单测互不污染，单测结束通过 `reset_stop_for_test()` 显式排空重置）。`TelemetryClient` 实例另持独立 RAII `wakeup_fd`。
2. **单入口排空与实时模式小队列上限**：仅由 `t1_prep` 响应停止信号并关闭 `q_prep_to_infer`，`t2_infer`/`t3_post` 自然排空残余帧再关闭下游队列，杜绝 `kBlock` 队列满时下游先退导致的死锁。两级队列加两个在途帧上限为 `2 * queue_cap + 2`（默认 cap=8 时最多 18 帧）。因此摄像头模式（`--camera`）在未显式指定参数时默认 `--queue-cap 2 --overflow drop`（最多 6 帧在途，树莓派 MNN 46.3 ms/帧下排空上限约 280 ms；cap=1 约 185 ms）。若 USB 摄像头在 V4L2 `cap_.read()` 内核态卡死，由 `systemd` 的 `TimeoutStopSec=10` 作为最后兜底。
3. **单采样驱动者原则**：开启遥测时唯一由 `t4_telemetry` 的 `poll` 定时器调用 `SystemSampler` 并驱动 `--metrics-csv` 与 `0x02` 心跳，`t3_post` 仅向线程安全 `MetricsAggregator` 写耗时与计数、绝不碰 `/proc`；关闭遥测时唯一由 `t3_post`（异步）或同步主循环按 `steady_clock` 周期触发采样，不额外引入空转线程。`/proc/stat` 仅解析前 8 列避免重复计入 `guest`/`guest_nice`，WSL2 等无温度节点返回 `-1.0`。
4. **热更新克制边界**：`RuntimeConfigSnapshot` 使用独立 `std::optional<float>` 分别控制全局 `conf` 与 `iou`，附带 `reset_thresholds` 恢复启动期 6 类默认阈值（**不做** 6 类单类阈值热更新命令，避免扁平 JSON 解析与 CLI 膨胀），另含 `save_images` 与 `metrics_interval_ms`。修改 `iou` 不破坏默认 6 类置信度阈值；下发全局 `conf` 明确覆盖分类别阈值。范围校验：`conf` ∈ `[0.01, 0.99]`、`iou` ∈ `[0.05, 0.95]`、`metrics_interval_ms >= 500`，越界拒绝并返回 `CMD_ACK ok=false`。
5. **严禁修改预处理数学逻辑**：v2 全程禁止改动 `src/preprocess.cpp` 中的 `std::round` 缩放取整方式，死守 v1 已验证的 360 图 798/798 绝对一致基线。
6. **输出目录懒创建与防 SD 卡打满**：只要 `output_dir` 非空，写图前懒创建目录并缓存状态，规避初始关闭存图后远程开启 `save on` 或 `snap` 抛异常拖垮推理；写盘失败仅降级告警与上报错误。离线非循环图片目录批处理保持原文件名兼容 v1；视频/摄像头/`--loop` 模式下连续存图采用滚动覆写上限（默认最多保留最近 200 张），远程 `0x11 SNAPSHOT` 单独落盘至 `<output_dir>/snapshots/` 并带独立滚动上限（默认 100 张）。
7. **空检出过滤与心跳语义**：默认仅在检出缺陷数 `> 0` 时发送 `0x01 DetectionEvent` 并写入 SQLite；无缺陷静默期由 `0x02 HeartbeatMetrics` 报活并携带 `FPS`、`P50/P95/P99`、`RSS`、`CPU%`、`SoC Temp` 与丢包计数，防止 30 分钟 36,000 帧空包刷爆数据库并掩盖心跳验证价值。
8. **协议健壮性与上位机动态看门狗**：6 字节大端帧头强制校验 `body_len <= 65536` 且 `version == 1`，非法帧立即断开重连防 OOM。扁平 JSON 解析拒绝 `NaN`/`Inf`/非法语法/缺失必选键，上行序列化转义 `device_id`。进入 `kConnected` 后立即发送首条心跳注册设备；心跳携带 `metrics_interval_ms`，上位机按该设备间隔的 `3x` 动态计算离线超时。SQLite 开启 `WAL` 模式并按周期或批量阈值提交事务。
9. **分层 Sanitizer 门禁与零告警编译**：`build_asan` 与 `build_tsan` 互斥且默认 `-DENABLE_ORT=OFF -DENABLE_MNN=OFF`，从动态加载层隔离第三方库；`src/main.cpp` 中 `create_detector` 形参标记 `[[maybe_unused]]` 确保关闭双后端时 `-Wall -Wextra` 零告警。链接 ORT/MNN 的完整二进制预留 `lsan.supp` 与 `tsan.supp`。
10. **实时部署与权限**：`deploy/steel-detect.service` 补齐 `SupplementaryGroups=video`、`WorkingDirectory`、绝对路径与 `libMNN.so` 加载路径（或依赖构建 RPATH）。
11. **方向选择固化**：聚焦“端侧守护服务化 + TCP 双向控制面”（共享同一条非阻塞长连接），暂缓 RTSP 自愈/内存池/ARM NEON/INT8 量化（留待后续独立分支）。
12. **零回归基线**：不传 `--telemetry-host` 时不启动 `t4_telemetry`，确保 ORT FP32 仍精确 `798/798`、树莓派 MNN FP32 仍精确 `791/791`。

---

## 4. v2.1 目标系统架构

```mermaid
flowchart TD
    SRC["IFrameSource (ImageDir / Loop / Video / USB UVC Camera)"]
    T1["t1_prep Thread (Capture + LetterBox + HWC to CHW)"]
    Q1["BoundedSafeQueue PrepTask (kBlock or kDropOldest; camera default cap=2 drop)"]
    T2["t2_infer Thread (IDetector run_raw: ORT or MNN)"]
    Q2["BoundedSafeQueue InferTask"]
    T3["t3_post Thread (Decode + NMS + Lazy Draw/RollingSave + Push Metrics)"]
    RC["RuntimeConfig (optional conf / optional iou / reset / save / interval / snap)"]
    AGG["MetricsAggregator (Thread-Safe LatencyRingBuffer 512 + Counters)"]
    SYS["SystemSampler (Single Owner: t4 if telemetry ON, else t3/sync)"]
    QT["BoundedSafeQueue TelemetryEvent (Forced kDropOldest, cap=64)"]
    T4["t4_telemetry Thread (Optional Non-Blocking poll State Machine)"]
    SEFD["Global signal_eventfd (SIGINT/SIGTERM, never closed, level-triggered)"]
    WFD["Per-Client RAII wakeup_fd (Enqueue & Normal Stop)"]
    PC["PC Upper Computer (tools/edge_console.py + SQLite WAL)"]

    SRC --> T1
    T1 --> Q1
    Q1 --> T2
    T2 --> Q2
    Q2 --> T3
    RC --> T3
    T3 --> AGG
    T3 --> QT
    SYS --> AGG
    AGG --> T4
    QT --> T4
    SEFD -.-> T1
    SEFD -.-> T4
    WFD -.-> T4
    T4 -- "Uplink: 0x01 DetectionEvent (count>0) / 0x02 HeartbeatMetrics / 0x20 CMD_ACK" --> PC
    PC -- "Downlink: 0x10 SET_CONFIG / 0x11 SNAPSHOT / 0x12 GET_STATUS" --> T4
    T4 -- "Validated Update" --> RC
```

### 线程所有权与无竞争边界

- **`t1_prep`**：独占调用 `IFrameSource::next()` 与 `detector.preprocess()`；唯一响应停止信号的推理管线入口，退出时关闭 `q_prep_to_infer`。
- **`t2_infer`**：独占调用 `detector.run_raw()`；仅在 `abort_flag` 置位时提前中断，正常退出时排空 `q_prep_to_infer` 后关闭 `q_infer_to_post`。
- **`t3_post`**：每帧从 `RuntimeConfig` 拷贝轻量值快照并执行无状态阈值覆盖解码；向 `MetricsAggregator` 写入帧耗时与计数；仅在 `defect_count > 0` 时投递 `TelemetryEvent` 至 `q_post_to_telemetry`（强制 `kDropOldest`）；仅在**未启用遥测**时低频调用 `SystemSampler`。
- **`t4_telemetry`**（可选）：独占管理 Socket `fd`、发送缓冲、接收 `FrameDecoder`、实例级 `wakeup_fd` 与三态重连状态机；在**启用遥测**时唯一调用 `SystemSampler` 并驱动 `--metrics-csv` 与 `0x02` 心跳；解析下行指令、校验边界后写入 `RuntimeConfig` 并回发 `CMD_ACK`。
- **信号处理器**：仅写无锁原子变量与 `signal_eventfd`，零堆分配、零加锁、零标准库 IO。

---

## 5. 分阶段详细实施规范（Stage 0 – Stage 4）

### Stage 0：原版项目公开全量留存与分支冻结（已完成）

- 已完成 `main` 提交 `21f4034`、附注标签 `v1.0-baseline` 推送至 `origin`、清理 `Zone.Identifier` 与追加 `.gitignore`（`build_asan/`、`build_tsan/`、`*.db`、`*.db-wal`、`*.db-shm`），并切出开发分支 `feat/v2-edge-service`。

---

### Stage 1：异步信号安全退出、双 fd `eventfd`、CMake Sanitizer 门禁与 `--loop`

#### `[MODIFY] CMakeLists.txt`
- 新增互斥开关 `ENABLE_ASAN` 与 `ENABLE_TSAN`（同时开启触发 `FATAL_ERROR`）。
- 注册 `src/signal_handler.cpp` 至 `STEEL_CORE_SOURCES`。
- 对 `steel_core` 以 `PUBLIC` 传播 `-fsanitize=address,undefined -fno-omit-frame-pointer` 或 `-fsanitize=thread -fno-omit-frame-pointer` 编译与链接选项。

#### `[NEW] include/signal_handler.hpp` & `src/signal_handler.cpp`
- 使用 `::sigaction` 注册 `SIGINT` 与 `SIGTERM`。
- 全局无锁原子状态 + 一次性创建、永不关闭的 `signal_eventfd`（`EFD_NONBLOCK | EFD_CLOEXEC`）。
- 对外接口：`install_signal_handlers()`、`is_stop_requested()`、`received_signal()`、`signal_event_fd()`、`request_stop_for_test()`、`reset_stop_for_test()`。

#### `[MODIFY] include/frame_source.hpp` & `src/frame_source.cpp`
- 为 `ImageListSource` 与 `VideoCaptureSource(video_path, ...)` 增加 `bool loop = false`。
- `ImageListSource` 在全列表均读取失败时防死循环退出；`VideoCaptureSource` 仅在视频文件源（非摄像头）且 `loop=true` 时通过 `CAP_PROP_POS_FRAMES` 回卷。

#### `[MODIFY] src/async_pipeline.cpp` & `src/main.cpp`
- 统一桥接 `steel::is_stop_requested()`；保持单入口排空退出，异常 `catch` 块关闭双队列；使用 `memory_order_release/acquire` 同步 `abort_flag`。
- `src/main.cpp` 移除 `std::signal`；新增 `--loop`；摄像头模式未显式传参时默认 `--queue-cap 2 --overflow drop`；为 `create_detector` 形参加 `[[maybe_unused]]`；收到信号后打印退出信号并正常返回 `0`。

#### `[MODIFY] tests/test_core.cpp`（6 → 9 项）
- 新增 `test_signal_handler_and_eventfd`、`test_frame_source_loop_and_max_frames`、`test_async_pipeline_mock_detector_and_signal_stop`（使用 `cv::setNumThreads(1)` 与 Mock `IDetector`，覆盖同步/异步一致、阻塞队列下信号快速退出、异常回传）。

---

### Stage 2：低开销运行期可观测性与单采样驱动者

#### `[NEW] include/metrics_collector.hpp` & `src/metrics_collector.cpp`
- `LatencyRingBuffer`：固定容量 `512` 个 `double`（约 4 KB），复用暂存缓冲配合 `std::nth_element` 计算 `p50_ms`、`p95_ms`、`p99_ms`。
- `SystemSampler`：读取 `/proc/self/statm`（RSS MB）、`/proc/self/stat`（utime+stime 进程 CPU%）、`/proc/stat`（前 8 列整机 CPU%，剔除重复 `guest`/`guest_nice`）、`/sys/class/thermal/thermal_zone0/temp`（无节点返回 `-1.0`）。
- `MetricsAggregator`：线程安全封装环形缓冲、窗口帧数/缺陷计数与丢包计数，供 `t3_post` 写入、唯一采样驱动者定期生成 `MetricsSnapshot`。

#### `[MODIFY] include/async_pipeline.hpp`, `src/async_pipeline.cpp`, `src/main.cpp`
- `PipelineConfig` 新增 `metrics_interval_ms = 2000`、`metrics_csv_path`、`loop_source = false`；`PipelineStats` 新增 `p50_total_ms`、`p95_total_ms`、`p99_total_ms`、`peak_rss_mb`、`dropped_telemetry`。
- 未启用遥测时唯一由 `t3_post`（异步）或同步主循环按 `steady_clock` 周期调用 `SystemSampler` 并输出指标行与可选 `--metrics-csv`。

---

### Stage 3：非阻塞双向 TCP 遥测、扁平 JSON 控制面、热配置与存图防呆

#### `[NEW] include/runtime_config.hpp`
- `RuntimeConfigSnapshot`：
  - `std::optional<float> conf_override`（范围 `[0.01f, 0.99f]`）
  - `std::optional<float> iou_override`（范围 `[0.05f, 0.95f]`）
  - `bool save_images = true`
  - `int metrics_interval_ms = 2000`（范围 `>= 500`）
- 提供 `set_config`（支持 `reset_thresholds` 清空 `conf_override`/`iou_override` 恢复启动期 6 类默认阈值）、`snapshot()`、`request_snapshot()` 与 `consume_snapshot_request()`（原子 `exchange(false)` 一次性触发）。

#### `[MODIFY] include/detector.hpp`、三后端与 `yolov5_lite_decoder`
- 保留原有双参数 `decode_and_postprocess(raw, lb)` 兼容；新增无状态重载接受 `const DecodeOverride* override_cfg`（独立 `std::optional<float> conf_threshold` 与 `std::optional<float> iou_threshold`），运行期绝不修改检测器内部 `config_`。

#### `[NEW] include/telemetry_protocol.hpp` & `src/telemetry_protocol.cpp`
- **6 字节大端二进制帧头**：
  - Byte `0..3`：`uint32_t body_len`（网络字节序，`<= 65536` `kMaxFrameSize`）
  - Byte `4`：`uint8_t msg_type`（`0x01` `DetectionEvent`、`0x02` `HeartbeatMetrics`、`0x10` `CmdSetConfig`、`0x11` `CmdTriggerSnapshot`、`0x12` `CmdGetStatus`、`0x20` `CmdAck`）
  - Byte `5`：`uint8_t version`（固定 `1`）
  - Byte `6..`：零依赖紧凑 UTF-8 扁平 JSON 载荷（拒绝 `NaN`/`Inf`/嵌套对象/非法语法/缺失必选键；序列化转义 `device_id`）。
- 提供 `encode_frame()` 与增量 `FrameDecoder`（完整处理粘包、单字节半包、版本错误与超长帧拒绝）。

#### `[NEW] include/telemetry_client.hpp` & `src/telemetry_client.cpp`
- 可选第 4 线程 `t4_telemetry`（仅传入 `--telemetry-host` 与 `--telemetry-port` 时启动）。
- 输入队列 `BoundedSafeQueue<TelemetryEvent>`，容量 `64`，强制 `OverflowPolicy::kDropOldest`。
- 独占 RAII `wakeup_fd` 与全局 `signal_eventfd` 一并接入三态 `poll`：
  1. `kDisconnected`：指数退避 `1s → 2s → 4s → 最大 10s`，用 `poll([signal_eventfd, wakeup_fd], backoff_ms)` 等待，收到退出信号毫秒级唤醒。
  2. `kConnecting`：`SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC` + `poll(POLLOUT | signal_eventfd | wakeup_fd, 200ms)` + `getsockopt(SO_ERROR)` 校验。
  3. `kConnected`：建连成功**立即发送首条 `0x02` 心跳注册设备**；单次 `poll` 监听 `POLLIN`、按需 `POLLOUT`、`signal_eventfd` 与 `wakeup_fd`；统一 `MSG_NOSIGNAL`；**唯一驱动** `SystemSampler`、周期心跳与 `--metrics-csv`；处理下行指令回发 `0x20 CMD_ACK`。

#### `[MODIFY] src/async_pipeline.cpp` & `src/main.cpp`
- 新增 CLI 参数：`--telemetry-host`、`--telemetry-port`、`--device-id`（默认 `"rpi4b-line1"`）、`--metrics-interval-ms`（默认 `2000`）、`--metrics-csv`、`--save-ring-limit`（默认 `200`）。
- 输出目录写图前懒创建并缓存状态；写盘失败降级告警不中止服务。
- 离线非循环图片目录批处理保持原文件名；视频/摄像头/`--loop` 连续存图按滚动上限覆写；远程 `0x11 SNAPSHOT` 单独写入 `<output_dir>/snapshots/`（独立滚动上限 `100` 张）。
- 仅在 `defect_count > 0` 时发送 `0x01 DetectionEvent`。

---

### Stage 4：PC 上位机控制台、SQLite 持久化与树莓派 `systemd` 服务化

#### `[NEW] tools/edge_console.py`
- **零第三方依赖**（仅 Python 3 标准库），支持 Windows 宿主机 / WSL2 / Linux。
- 非阻塞多设备 TCP 服务端（`selectors`），解码 6 字节大端帧头 + 扁平 JSON。
- 按每个设备上报的 `metrics_interval_ms` 的 `3x` 动态计算离线看门狗超时。
- SQLite `WAL` 模式 + 周期/批量事务提交，三张表：`defect_events`、`device_metrics`、`command_audit`。
- 交互控制命令：`list`、`conf <device_id> <float>`、`iou <device_id> <float>`、`reset <device_id>`、`save <device_id> <on|off>`、`snap <device_id>`、`status <device_id>`。

#### `[NEW] deploy/steel-detect.service` & `deploy/README_DEPLOY.md`
- `systemd` 单元：`Type=simple`、`Restart=on-failure`、`RestartSec=3`、`KillSignal=SIGTERM`、`TimeoutStopSec=10`、`MemoryMax=512M`、`SupplementaryGroups=video`、`WorkingDirectory` 与绝对路径、显式配置 `Environment=LD_LIBRARY_PATH=...`（如未依赖 RPATH）、`StandardOutput=journal`、`StandardError=journal`。
- 配套部署文档涵盖 UVC 摄像头检查、服务启停与日志排查、Windows 宿主机运行 `edge_console.py` 局域网联调。

---

## 6. 完整验证与验收标准

### 6.1 自动化单元测试（`tests/test_core.cpp`：6 项扩容至 12+ 项）

- **Stage 1（6 → 9 项）**：
  1. 原有 6 项核心算子与并发队列测试
  2. `test_signal_handler_and_eventfd`
  3. `test_frame_source_loop_and_max_frames`
  4. `test_async_pipeline_mock_detector_and_signal_stop`
- **Stage 2–3 追加**：
  5. `test_latency_ring_buffer_percentiles`
  6. `test_protocol_framing_sticky_partial_and_json_bounds`
  7. `test_runtime_config_concurrent_rw_and_independent_overrides`
  8. `test_telemetry_loopback_register_reconnect_and_cmd_ack`

### 6.2 WSL2 分层 Sanitizer 质量门禁命令

```bash
# 第一层（严格零告警）：关闭 ORT/MNN 从链接层隔离第三方库
cmake -S . -B build_asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ORT=OFF -DENABLE_MNN=OFF -DENABLE_ASAN=ON
cmake --build build_asan -j$(nproc)
ctest --test-dir build_asan --output-on-failure -V

cmake -S . -B build_tsan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ORT=OFF -DENABLE_MNN=OFF -DENABLE_TSAN=ON
cmake --build build_tsan -j$(nproc)
ctest --test-dir build_tsan --output-on-failure -V

# 完整 Release 构建（ORT + MNN ON）与零回归验证
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_MNN=ON
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure -V

# 360 张完整验证集实际路径（或使用仓库内 data/neu_det_sample60 快速冒烟）
./build/steel_detect --backend ort_v5lite --use-v5-class-thresh \
  --model ./models/best_se_sim.onnx \
  --input ../YOLOv5-Lite-master/new_datasets/valid/images \
  --mode compare --threads 2 --save-images 0
```

- **验收线**：`build_asan` 与 `build_tsan` 均 `0` 编译告警、全部 CTest 通过、`0` ASan/UBSan/LSan 报错、`0` TSan DATA RACE。`CMakeLists.txt` 已自动为 `ctest` 注入系统库最小抑制规则 `tests/lsan.supp`（系统 `libtbb.so.2` 静态池）与 `tests/tsan.supp`（系统 `libgdal.so.30` 锁序告警）及 `setarch -R`（兼容 GCC 11 `libtsan.so.0` 高熵 ASLR 映射），不抑制任何业务代码符号或竞态；链接 ORT/MNN 的完整二进制后续如需跑 Sanitizer，再按需扩展抑制规则。

### 6.3 零回归基线与树莓派 4B 真机联调清单

1. **零回归基线**：不传 `--telemetry-host` 跑 `--mode compare`，确认 ORT FP32 仍精确 `798/798`、树莓派 MNN FP32 仍精确 `791/791`，吞吐无回退。
2. **USB 摄像头实机联调**：树莓派接入 `/dev/video0`（默认 `--queue-cap 2 --overflow drop`），Windows 宿主机启动 `tools/edge_console.py`，验证实时非空缺陷事件推送、建连即注册、`conf`/`iou`/`reset`/`save`/`snap`/`status` 闭环收到 `CMD_ACK` 且行为生效。
3. **故障隔离与自动重连**：运行中强杀 `edge_console.py` 或断网，确认 FPS 不跌、RSS 不涨、`dropped_telemetry` 安全累加；重启上位机后在退避窗口内自动重连恢复。
4. **`systemd` 优雅退出**：执行 `sudo systemctl stop steel-detect` 发送 `SIGTERM`，确认退出码为 `0`、`< 1s` 完成退出（无 V4L2 阻塞时）、CSV 与日志无损。
5. **15–30 分钟长稳压测**：开启 `--loop --save-images 0 --metrics-interval-ms 2000 --metrics-csv ./output/soak_rpi4b.csv --telemetry-host <PC_IP> --telemetry-port 9000`，验证 RSS 曲线平稳、空帧不刷爆 SQLite、滚动存图不打满 SD 卡，产出 `P50/P95/P99` 延迟分布与 SoC 温度曲线。

---

## 7. 新对话开场快捷指令模板

在 `/home/jiang/Code/steel_defect_deploy_cpp` 开启新对话后，可直接引用本文件：

```text
请先读取 /home/jiang/Code/steel_defect_deploy_cpp/V2_UPGRADE_BLUEPRINT.md（v2.1 定稿版），严格按其中的架构护栏与阶段规范继续推进当前分支 feat/v2-edge-service。
```
