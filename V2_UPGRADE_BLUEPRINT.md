# steel_defect_deploy_cpp v2 升级蓝图与新对话交接文档

> 生成日期：2026-12-26  
> 目标：把 `steel_defect_deploy_cpp` 从离线三线程批处理 CLI，升级为面向**嵌入式 Linux 应用开发**与**通用 C++ Linux 系统开发**岗位的树莓派端侧守护服务 + PC 上位机双向管控闭环。  
> 使用方式：在 `/home/jiang/Code/steel_defect_deploy_cpp` 打开新对话后，直接让 Agent 读取本文件即可无缝衔接前期讨论结论并开始 Stage 0。

---

## 1. 文档用途与新对话无缝衔接指南

### 1.1 仓库与 Git 状态快照（核查于 2026-12-26）

- 主项目路径：`/home/jiang/Code/steel_defect_deploy_cpp`（在 `linux_lab` 中软链接为 `/home/jiang/linux_lab/ref_project/steel_defect_deploy_cpp`）。
- 远程仓库：`git@github.com:Jianghaicheng23/steel-defect-deploy-cpp.git`。
- 可见性决策：用户决定保持 GitHub 仓库**公开（Public）**，完整留存原版 v1 基线与后续 v2 演进记录，便于面试官查看工程迭代轨迹。
- 当前 Git 引用快照：
  - `HEAD` 位于分支 `perf/edge-opt`
  - 本地 `main`、`perf/edge-opt` 与远程 `origin/main` 均指向提交 `2d47d9ab1f98ff95c00ce41e2853a82aedd92f5a`
  - 既有分支：`main`、`lab/gdb-valgrind`、`feat/realtime-net-stream`、`perf/edge-opt`

### 1.2 进入新对话后的首要动作与待拍板项

进入项目新对话后，**先执行以下两步确认，再开始改代码**：

1. **完成 Stage 0 核查与冻结**：在 `/home/jiang/Code/steel_defect_deploy_cpp` 执行 `git status -sb` 与 `du -sh *`，确认工作区无编译产物/超大二进制/敏感文件误入暂存区后，完成 `v1.0-baseline` 标签冻结、推送公开仓库并切出 `feat/v2-edge-service` 分支。
2. **向用户确认两个尚未最终拍板的执行参数**：
   - **协作开发模式**：
     - 选项 A（陪练手写模式，延续 `linux_lab/AGENTS.md` 规则）：核心 Linux/并发/网络模块由用户亲手编写，Agent 分步引导与验收。
     - 选项 B（授权直接落盘模式）：用户明确授权 Agent 按 Stage 1–4 逐阶段修改 `steel_defect_deploy_cpp` 源码，每阶段完成后由用户复盘、编译与实测验收。
   - **协议载荷编码格式**：
     - 默认方案：**6 字节大端二进制帧头 + 紧凑零依赖 JSON 文本载荷**（兼顾粘包/半包底层解析深度与上位机联调可读性）。
     - 备选方案：帧头与载荷全部采用纯二进制结构体（仅当用户明确要求时切换）。

---

## 2. 项目定位、岗位目标与现有硬件边界

### 2.1 目标岗位与能力对齐

- **主投方向**：嵌入式 Linux 应用开发、通用 C++ Linux 系统开发。
- **技术侧重**：优先沉淀 OS/POSIX 系统编程、异步信号安全退出、并发同步与 TSan/ASan 质量门禁、非阻塞 TCP 状态机与协议设计、`systemd` 服务化、运行期可观测性与长稳压测能力，而不是继续堆砌纯算法调优。
- **已完成的前置训练底座**：`linux_lab` 全部 10 讲微实验已通关（`01_mem_layout` 至 `10_signal_procfs`），涵盖虚拟内存布局、RAII 智能指针、动态库链接、文件描述符、互斥锁、死锁与 GDB、条件变量与 `BoundedSafeQueue`、Valgrind/ASan、TCP 长度前缀/防 `SIGPIPE`/断线重连、`sigaction` 与 `/proc` 采样。

### 2.2 现有硬件条件（零额外采购）

| 设备 | 硬件与系统规格 | 在 v2 中的职责分工 |
| :--- | :--- | :--- |
| PC（开发/上位机） | Windows 宿主机 + WSL2 Ubuntu 22.04（AMD Ryzen 5 3500U，4 物理核 / 8 逻辑线程） | 代码开发、ASan/TSan 质量门禁、运行零依赖 PC 上位机 `tools/edge_console.py` 与 SQLite 落库 |
| 树莓派 4B（端侧） | 4 核 Cortex-A72（600–1800 MHz），4 GB RAM，Debian 13 `aarch64`（`Linux 6.18.34+rpt-rpi-v8`），`g++ 14.2.0`，MNN 2.7.0 | v1 实测 360 张 NEU-DET MNN 4 线程异步吞吐 `20.85 FPS`；v2 部署为 `systemd` 常驻守护进程并执行长稳压测 |
| 商用 USB 摄像头 | 标准免驱 UVC 摄像头，Linux 内核 `uvcvideo` 自动挂载 `/dev/video0` | 用于实时采图、上位机远程热改阈值效果演示与远程抓拍（`snap`）；可复现的吞吐/P99/长稳压测仍使用本地图片目录/视频 `--loop` 回放 |
| 局域网 | PC 与树莓派连入同一 Wi-Fi / 热点 / 网线直连 | 承载 TCP 遥测与控制长连接；注意 **WSL2 默认 NAT 网络隔离**，联调时优先直接在 **Windows 宿主机** 运行 `tools/edge_console.py`，或提前配置端口转发 |

> 供电与散热提示：树莓派跑 15–30 分钟长稳压测时确认使用稳定 5V 3A 电源。即使无主动风扇，Stage 2 的 SoC 温度采样也会如实记录温升与延迟变化，可用于分析热降频对 P99 尾延迟的影响。

---

## 3. 前期架构探讨结论与裁剪理由（基于真实源码核查）

### 3.1 四块 `linux_lab` 成果的逐项评估

| 模块 | 决策 | 原版源码核查锚点 | 必须进行的工程改造 |
| :--- | :---: | :--- | :--- |
| 异步信号安全退出 | **必合入** | `src/main.cpp:36-40, 440` 仅用 `std::signal(SIGINT, handle_sigint)`，漏捕 `SIGTERM`；`src/async_pipeline.cpp:57, 265-268, 297, 329` 中仅 `t1_prep` 轮询 `external_stop`，`t2_infer`/`t3_post` 只检查 `abort_flag` | 改用 POSIX `sigaction` 同时捕获 `SIGINT` 与 `SIGTERM`，handler 内仅写 `volatile sig_atomic_t`；接入统一退出判断与队列/网络可中断唤醒，确保按 `Ctrl+C` 或 `systemctl stop` 无卡死、无 core dump 且 CSV 正常落盘 |
| 运行期可观测性 | **必合入并重构** | `include/async_pipeline.hpp:32-50` 的 `PipelineStats` 与 `src/async_pipeline.cpp:79, 391-395` 仅在退出时输出全程平均耗时 | 禁止每帧读 `/proc`，禁止无限增长 `std::vector` 存延迟。改为固定容量 512 的环形缓冲算 `P50/P95/P99`，低频周期（默认 `2000 ms`）采集 `/proc/self/statm`（RSS MB）、`/proc/self/stat`（本进程 CPU%）、`/proc/stat`（前 8 列整机 CPU%，剔除重复计数的 `guest`/`guest_nice`）及 `/sys/class/thermal/thermal_zone0/temp`（WSL2 无节点时返回 `-1.0`） |
| 网络遥测与隔离 | **必合入并重构** | `include/bounded_safe_queue.hpp:12-15` 已内置 `OverflowPolicy::kBlock` 与 `OverflowPolicy::kDropOldest` | 必须做成**可选线程 `t4_telemetry`**（不传 `--telemetry-host`/`--telemetry-port` 时不创建线程，零回归影响离线基准）；经独立 `BoundedSafeQueue`（强制 `kDropOldest`）与 `t3_post` 解耦；禁止阻塞 `connect` 和裸 `sleep`，改用 `O_NONBLOCK` + `poll(200ms)` + `MSG_NOSIGNAL` + 条件变量可中断指数退避；仅传输轻量检测事件与周期心跳（用于探测无缺陷静默期的 TCP 半开连接），绝不传原图 |
| 真机/WSL2 体检报告 | **去冗余并补强** | `README.md:179-182` 已记录 WSL2 Debug `-g` 下 `steel_tests`、`ort_v5lite`、`mnn` 的 Valgrind `definitely lost: 0 bytes` / `indirectly lost: 0 bytes` 体检结果 | **跳过重复对 360 张图跑慢速 Valgrind**（解释执行慢 20–50 倍且不擅长查多线程竞态）。改为在 `CMakeLists.txt` 集成互斥的 `ENABLE_ASAN`（ASan+UBSan，查栈/堆/全局越界与泄漏）与 `ENABLE_TSAN`（TSan，查多线程数据竞争与同步缺陷），并补做树莓派 4B 15–30 分钟长稳压测（RSS 平稳曲线、P99 稳定性、温度记录） |

### 3.2 三个进阶拓展方向对比与选型结论

| 维度 | 方向一：端侧服务化与上位机闭环 | 方向二：实时视频流自愈与推理加速 | 方向三：TCP 双向控制面与配置热更新 |
| :--- | :--- | :--- | :--- |
| 核心产出 | 树莓派 `systemd` 守护进程 + 零依赖 Python 上位机 + SQLite 落库 | 摄像头/RTSP 断流重连 + 帧内存池 + ARM NEON 预处理 / INT8 量化 | 上位机下发控制指令 + 端侧不停机热修改阈值/存图开关/抓拍状态 + `CMD_ACK` |
| 核心技术栈 | POSIX Socket、`poll` 非阻塞 IO、长度前缀协议、`systemd`、`sqlite3` | V4L2 调优、对象池、ARM NEON、MNN INT8 校准 | 全双工状态机、协议设计、读写同步/无锁快照、指令应答与参数校验 |
| 目标岗位匹配度 | **极高**（嵌入式 Linux 应用 + 通用 C++ 系统） | 偏端侧 AI 算法部署，通用系统岗位覆盖面较窄 | **极高**（协议设计 + 并发安全 + 在线运维） |
| 额外硬件需求 | 无 | 无 | 无 |
| 本次决策 | **已选定** | **暂缓（后续按需另开分支）** | **已选定（复用方向一同一条 TCP 长连接）** |

> 关键设计取舍：方向一与方向三共享同一条非阻塞 TCP 长连接和 6 字节帧头协议，合在一起投入产出比最高，且完全命中目标岗位面试高频考点。

---

## 4. v2 目标系统架构

```mermaid
flowchart TD
    SRC["IFrameSource (ImageDir / Loop / Video / USB UVC Camera)"]
    T1["t1_prep Thread (Capture + LetterBox + HWC to CHW)"]
    Q1["BoundedSafeQueue PrepTask (kBlock or kDropOldest)"]
    T2["t2_infer Thread (IDetector run_raw: ORT or MNN)"]
    Q2["BoundedSafeQueue InferTask"]
    T3["t3_post Thread (Decode + NMS + Draw + Metrics RingBuffer)"]
    RC["RuntimeConfig (Thread-Safe Hot Reload Snapshot)"]
    QT["BoundedSafeQueue TelemetryEvent (Forced kDropOldest, cap=64)"]
    T4["t4_telemetry Thread (Optional Non-Blocking poll State Machine)"]
    SIG["POSIX sigaction Handler (SIGINT / SIGTERM -> volatile sig_atomic_t)"]
    SYS["SystemSampler (/proc/self/statm, /proc/self/stat, /proc/stat, thermal)"]
    PC["PC Upper Computer (tools/edge_console.py + SQLite DB)"]

    SRC --> T1
    T1 --> Q1
    Q1 --> T2
    T2 --> Q2
    Q2 --> T3
    RC --> T3
    T3 --> QT
    SYS --> T4
    QT --> T4
    SIG -.-> T1
    SIG -.-> T4
    T4 -- "Uplink: 0x01 DetectionEvent / 0x02 HeartbeatMetrics / 0x20 CMD_ACK" --> PC
    PC -- "Downlink: 0x10 SET_CONFIG / 0x11 SNAPSHOT / 0x12 GET_STATUS" --> T4
    T4 -- "Validated Update" --> RC
```

### 线程所有权与无竞争边界（TSan Clean 设计保证）

- **`t1_prep`**：独占调用 `IFrameSource::next()` 和 `detector.preprocess()`；响应 `abort_flag` 与外部信号 `is_stop_requested()`，退出时关闭 `q_prep_to_infer`。
- **`t2_infer`**：独占调用 `detector.run_raw()`；推理期间绝不修改检测器内部 `config_`，与 `t3_post` 的热配置更新零共享可变状态。
- **`t3_post`**：每帧仅从 `RuntimeConfig` 拷贝一次轻量值快照（`std::mutex` 保护约几十纳秒），使用无状态阈值覆盖重载执行 `decode_and_postprocess()`；将单帧耗时写入固定容量 512 的 `LatencyRingBuffer`；若启用遥测，将轻量 `TelemetryEvent` 推入 `q_post_to_telemetry`（强制 `kDropOldest`，队列满时仅丢旧遥测事件并累加丢包计数，绝不阻塞推理）。
- **`t4_telemetry`**（可选）：仅在传入 `--telemetry-host` 与 `--telemetry-port` 时启动；独占管理 Socket `fd`、发送缓冲、接收 `FrameDecoder` 与三态重连状态机；收到下行控制指令后校验参数边界，再写入 `RuntimeConfig` 并回发 `CMD_ACK`。
- **信号处理器**：仅写入 `volatile sig_atomic_t`，零堆分配、零加锁、零标准库 IO。

---

## 5. 分阶段详细实施规范（Stage 0 – Stage 4）

### Stage 0：原版项目公开全量留存与分支冻结

**公开上传边界规则**：
- **必须纳入 Git 提交**：全部 `src/`、`include/`、`tests/`、`CMakeLists.txt`、`python_benchmark.py`、`README.md` 及少量演示用测试图片。
- **严禁提交进 Git**：`build/`、`build_debug/`、`build_asan/`、`build_tsan/`、`third_party/`、`output/`、`.vscode/`、`.cache/`、`*.o`、`*.a`、`*.so`、`*.db`、`*.db-wal`、`*.db-shm`、`*:Zone.Identifier`（第三方 SDK 体积大且会触及 GitHub 单文件 100 MB 硬上限）。
- **模型权重（`.onnx` / `.mnn`）最佳实践**：保持 `.gitignore` 忽略模型文件；推送 `v1.0-baseline` 标签后，在 GitHub 网页端基于该标签创建 **Release**，把 3 MB–12 MB 的模型权重作为附件上传，实现可复现全量留存且不污染 Git 历史。

#### `[MODIFY] .gitignore`
在现有忽略列表末尾追加：
```gitignore
build_asan/
build_tsan/
*.db
*.db-wal
*.db-shm
```

#### 冻结与分支命令
```bash
cd /home/jiang/Code/steel_defect_deploy_cpp
# 1. 先核查未提交文件与各目录体积，确认无误后再 add
git status -sb
du -sh *

# 2. 切回 main，提交原版改动，打不可变基线标签并推送到公开仓库
git checkout main
git add -A
git commit -m "chore: freeze complete v1 baseline"
git tag -a v1.0-baseline -m "Original v1 steel_defect_deploy_cpp baseline"
git push origin main --tags

# 3. 从基线标签切出 v2 专属开发分支（随时可 git checkout v1.0-baseline 无损回退）
git checkout -b feat/v2-edge-service v1.0-baseline
```

---

### Stage 1：异步信号安全退出、CMake Sanitizer 门禁与循环回放

#### `[MODIFY] CMakeLists.txt`
- 新增两个互斥开关：
  - `option(ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)`
  - `option(ENABLE_TSAN "Enable ThreadSanitizer" OFF)`
- 同时开启时调用 `message(FATAL_ERROR ...)` 拦截（二者影子内存机制互斥，必须分建目录运行）。
- 启用 `ENABLE_ASAN` 时为 `steel_core`、`steel_detect`、`steel_tests` 注入 `-fsanitize=address,undefined -fno-omit-frame-pointer`（编译与链接选项）。
- 启用 `ENABLE_TSAN` 时为上述目标注入 `-fsanitize=thread -fno-omit-frame-pointer`（编译与链接选项）。
- 将 Stage 1–3 新增 `.cpp` 文件注册进 `STEEL_CORE_SOURCES`。

#### `[NEW] include/signal_handler.hpp` & `src/signal_handler.cpp`
- 使用 POSIX `sigaction` 注册 `SIGINT` 与 `SIGTERM`。
- Handler 仅操作 `volatile sig_atomic_t`，严格遵守 async-signal-safe 约束。
- 对外接口：
  ```cpp
  namespace steel {
  void install_signal_handlers();
  bool is_stop_requested() noexcept;
  int received_signal() noexcept;
  void request_stop_for_test() noexcept;
  void reset_stop_for_test() noexcept;
  }
  ```

#### `[MODIFY] include/frame_source.hpp` & `src/frame_source.cpp`
- 为 `ImageListSource` 和 `VideoCaptureSource` 增加可选参数 `bool loop = false`，便于使用离线数据集/视频进行 15–30 分钟树莓派长稳压测，直到 `SIGINT`/`SIGTERM` 或 `--max-frames` 触发停止。

#### `[MODIFY] src/main.cpp` & `src/async_pipeline.cpp`
- 用 `steel::install_signal_handlers()` 替代 `src/main.cpp:440` 的 `std::signal(SIGINT, handle_sigint)`。
- 新增 CLI 参数 `--loop`。
- 将 `steel::is_stop_requested()` 统一桥接至 `run_sync_pipeline` 与 `run_async_pipeline`；保证收到 `SIGINT`/`SIGTERM` 后上游停产、级联唤醒并 `close()` 队列、所有线程经 `ThreadJoinGuard` 完整 `join()`，统计信息与 CSV 完整刷盘。

---

### Stage 2：低开销运行期可观测性

#### `[NEW] include/metrics_collector.hpp` & `src/metrics_collector.cpp`
- **`LatencyRingBuffer`**：固定容量（默认 `512` 个 `double`，约 4 KB，零长跑内存增长）；按需用可复用暂存缓冲 + `std::nth_element` 计算 `p50_ms`、`p95_ms`、`p99_ms`。
- **`SystemSampler`**：
  - `/proc/self/statm` 结合 `sysconf(_SC_PAGESIZE)` 计算本进程 RSS（MB）与峰值 `peak_rss_mb`。
  - `/proc/self/stat`（第 14、15 字段 `utime + stime`）与墙钟时间差计算本进程 CPU%。
  - `/proc/stat`（前 8 列差值，剔除重复计数的 `guest`/`guest_nice`）计算整机 CPU%。
  - `/sys/class/thermal/thermal_zone0/temp` 读取树莓派 SoC 温度（°C）；WSL2 等无节点环境优雅返回 `-1.0`。
- **`MetricsSnapshot` 结构体**：包含 `timestamp_ms`、`window_fps`、`p50_ms`、`p95_ms`、`p99_ms`、`rss_mb`、`peak_rss_mb`、`proc_cpu_pct`、`sys_cpu_pct`、`soc_temp_c`、`total_frames`、`total_defects`、`dropped_s1`、`dropped_s2`、`dropped_telemetry`。

#### `[MODIFY] include/async_pipeline.hpp`, `src/async_pipeline.cpp`, `src/main.cpp`
- `PipelineConfig` 新增：`int metrics_interval_ms = 2000`、`std::string metrics_csv_path`、`bool loop_source = false`。
- `PipelineStats` 新增：`p50_total_ms`、`p95_total_ms`、`p99_total_ms`、`peak_rss_mb`、`dropped_telemetry`。
- 在 `t3_post` 记录每帧耗时进环形缓冲；仅在周期时间到达（默认 `2000 ms`）时触发 `SystemSampler`，打印紧凑指标行并可选追加至 `--metrics-csv`。

---

### Stage 3：非阻塞双向 TCP 遥测、控制面与线程安全热配置

#### `[NEW] include/runtime_config.hpp`
- 管理热更新配置快照 `RuntimeConfigSnapshot`：
  - `float conf_threshold = 0.25f`（范围校验 `0.01f`–`0.99f`）
  - `float iou_threshold = 0.45f`（范围校验 `0.05f`–`0.95f`）
  - `bool override_thresholds = false`
  - `bool save_images = true`
  - `int metrics_interval_ms = 2000`（范围校验 `>= 500`）
- 轻量 `std::mutex` 保护快照读/写拷贝（每帧 `t3_post` 仅拷贝一次，无竞争）；远程抓拍使用 `std::atomic<bool> snapshot_requested_` 配 `exchange(false)` 实现一次性触发。

#### `[MODIFY] include/detector.hpp`, `src/ort_yolov8_detector.cpp`, `src/ort_yolov5lite_detector.cpp`, `src/mnn_yolov5lite_detector.cpp`, `include/yolov5_lite_decoder.hpp`, `src/yolov5_lite_decoder.cpp`
- 保留原有双参数 `decode_and_postprocess(raw, lb)` 完全向后兼容。
- 新增无状态重载接受 `const DecodeOverride* override_cfg`（携带热更新的 `conf_threshold` 与 `iou_threshold`），运行期绝不修改检测器内部 `config_` 成员，彻底避免多线程数据竞争。

#### `[NEW] include/telemetry_protocol.hpp` & `src/telemetry_protocol.cpp`
- **6 字节大端二进制帧头**：
  - Byte `0..3`：`uint32_t body_len`（网络字节序 `htonl`/`ntohl`，强制 `<= 65536` `kMaxFrameSize` 防恶意/错乱流触发 OOM）
  - Byte `4`：`uint8_t msg_type`
    - `0x01`：`kDetectionEvent`（端侧 → PC，帧号、时间戳、缺陷数量与框摘要）
    - `0x02`：`kHeartbeatMetrics`（端侧 → PC，定期健康指标与活跃配置）
    - `0x10`：`kCmdSetConfig`（PC → 端侧，热改 `conf`/`iou`/`save_images`/`metrics_interval_ms`）
    - `0x11`：`kCmdTriggerSnapshot`（PC → 端侧，触发单帧带框抓拍保存）
    - `0x12`：`kCmdGetStatus`（PC → 端侧，立即返回当前心跳与配置）
    - `0x20`：`kCmdAck`（端侧 → PC，返回 `cmd_id`、`ok`、`msg` 与生效配置）
  - Byte `5`：`uint8_t version`（固定 `1`）
  - Byte `6..`：零依赖紧凑 UTF-8 JSON 载荷（如后续拍板纯二进制，仅替换载荷编解码函数，帧头与状态机不变）。
- 提供 `encode_frame()` 与增量 `FrameDecoder`（完整处理任意 TCP 粘包、单字节半包拆分与超长帧拒绝）。

#### `[NEW] include/telemetry_client.hpp` & `src/telemetry_client.cpp`
- 可选第 4 线程 `t4_telemetry`，**仅当传入 `--telemetry-host` 与 `--telemetry-port` 时启动**。
- 输入队列：`BoundedSafeQueue<TelemetryEvent>`，容量 `64`，强制 `OverflowPolicy::kDropOldest`。
- **三态非阻塞状态机**：
  1. `kDisconnected`：指数退避 `1s -> 2s -> 4s -> 最大 10s`，使用 `std::condition_variable::wait_for` 等待，收到退出信号瞬间唤醒。
  2. `kConnecting`：创建 `SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC`，发起 `connect()`，经 `poll(POLLOUT, 200ms)` 轮询并检查退出标记，就绪后用 `getsockopt(SOL_SOCKET, SO_ERROR, ...)` 校验真实结果。
  3. `kConnected`：单次 `poll(POLLIN | (has_tx ? POLLOUT : 0), 200ms)` 驱动全双工收发：
     - 发送端统一使用 `send(..., MSG_NOSIGNAL)` 免疫 `SIGPIPE`，正确处理 `EAGAIN`/`EINTR`/短写。
     - 即使产线无缺陷，仍按 `metrics_interval_ms` 周期发送 `kHeartbeatMetrics`，主动探测 TCP 半开连接。
     - 接收端 `recv()` 喂入 `FrameDecoder`，解析控制指令、校验并更新 `RuntimeConfig`，回发 `kCmdAck`。
     - 遇 EOF 或任意套接字错误立刻关闭 `fd` 并转入 `kDisconnected`。

#### `[MODIFY] src/main.cpp` & `src/async_pipeline.cpp`
- 新增 CLI 参数：
  - `--telemetry-host <ip>`
  - `--telemetry-port <int>`
  - `--device-id <name>`（默认 `"rpi4b-line1"`）
  - `--metrics-interval-ms <int>`（默认 `2000`）
  - `--metrics-csv <path>`
  - `--loop`

---

### Stage 4：PC 上位机控制台、SQLite 持久化与树莓派 `systemd` 服务化

#### `[NEW] tools/edge_console.py`
- **零第三方依赖**：仅使用 Python 3 标准库（`socket`、`selectors`、`struct`、`json`、`sqlite3`、`threading`、`argparse`），Windows 宿主机 / WSL2 / Linux 均可直接运行。
- **核心能力**：
  - 非阻塞多设备 TCP 服务端，精确解码 6 字节大端帧头（`kMaxFrameSize = 65536`）。
  - 实时打印缺陷告警与设备心跳指标（`FPS`、`P50/P99`、`RSS`、`CPU%`、`Temp`、`dropped`）。
  - 心跳超时看门狗：设备超过 `3x` 心跳周期（默认 `6s`）无消息即标记 `OFFLINE` 并记录时间。
  - SQLite 持久化（`--db ./edge_telemetry.db`）三张表：
    - `defect_events(id, device_id, frame_id, ts_ms, infer_ms, defect_count, payload_json)`
    - `device_metrics(id, device_id, ts_ms, fps, p50_ms, p95_ms, p99_ms, rss_mb, proc_cpu_pct, sys_cpu_pct, soc_temp_c, dropped_total)`
    - `command_audit(id, device_id, cmd_id, cmd_type, req_json, ack_ok, ack_msg, ts_ms)`
  - 交互控制命令：
    - `list`：查看在线/离线设备列表
    - `conf <device_id> <float>`：热改置信度阈值
    - `iou <device_id> <float>`：热改 NMS IoU 阈值
    - `save <device_id> <on|off>`：开关标注图落盘
    - `snap <device_id>`：触发单帧远程抓拍
    - `status <device_id>`：立即查询设备状态与当前配置

#### `[NEW] deploy/steel-detect.service` & `deploy/README_DEPLOY.md`
- `systemd` 单元配置要点：`Type=simple`、`Restart=on-failure`、`RestartSec=3`、`KillSignal=SIGTERM`、`TimeoutStopSec=10`、`MemoryMax=512M`、`StandardOutput=journal`、`StandardError=journal`。
- 配套部署文档涵盖：USB UVC 摄像头检查（`v4l2-ctl --list-devices`）、`systemctl` 启停与 `journalctl -u steel-detect -f` 实时排障、Windows 宿主机运行 `edge_console.py` 的局域网互通说明。

---

## 6. 完整验证与验收标准

### 6.1 自动化单元测试（`tests/test_core.cpp`：6 项扩容至 11 项）

保留原有 6 项核心测试，并新增 5 项：
1. `test_latency_ring_buffer_percentiles`：向容量 512 环形缓冲写入 10,000 次样本，校验 `P50/P95/P99` 精度与覆盖写无越界。
2. `test_protocol_framing_sticky_and_partial`：多帧粘包拼接与单字节拆分喂入 `FrameDecoder`，校验精确还原与 `body_len > kMaxFrameSize` 拒绝。
3. `test_runtime_config_concurrent_rw`：多线程高频并发修改阈值与读取快照及抓拍标记（TSan 零竞态）。
4. `test_detector_override_thresholds`：校验无状态阈值覆盖改变解码输出框数且不篡改检测器基础配置。
5. `test_telemetry_loopback_reconnect_and_cmd_ack`：进程内启动 localhost 回环 TCP 服务端，验证事件/心跳上报、`SET_CONFIG` -> `CMD_ACK` 闭环、服务端强关（`MSG_NOSIGNAL` 不崩）、断线自动重连以及停止信号下 `< 500ms` 快速退出。

### 6.2 WSL2 Sanitizer 质量门禁命令

```bash
# 1. ASan + UBSan：内存越界、泄漏与未定义行为门禁
cmake -S . -B build_asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
cmake --build build_asan -j$(nproc)
ctest --test-dir build_asan --output-on-failure -V
./build_asan/steel_detect --backend ort_v5lite --use-v5-class-thresh \
  --model ./models/best_se_sim.onnx --input ./data/neu_det_valid360 \
  --mode async --threads 2 --save-images 0

# 2. TSan：多线程数据竞争门禁
cmake -S . -B build_tsan -DCMAKE_BUILD_TYPE=Debug -DENABLE_TSAN=ON
cmake --build build_tsan -j$(nproc)
ctest --test-dir build_tsan --output-on-failure -V
./build_tsan/steel_detect --backend ort_v5lite --use-v5-class-thresh \
  --model ./models/best_se_sim.onnx --input ./data/neu_det_valid360 \
  --mode async --threads 2 --save-images 0
```
- **验收线**：`11/11 PASS`，0 个 ASan/UBSan 报错，0 个泄漏，0 个 TSan DATA RACE。

### 6.3 零回归基线与树莓派 4B 真机联调清单

1. **零回归基线**：不传 `--telemetry-host` 跑 `--mode compare`，确认 ORT FP32 仍精确 `798/798`、树莓派 MNN FP32 仍精确 `791/791`，吞吐无回退。
2. **USB 摄像头实机联调**：树莓派接入 `/dev/video0`，Windows 宿主机启动 `tools/edge_console.py`，验证实时检测事件推送、执行 `conf`/`save`/`snap` 指令即时收到 `CMD_ACK` 且行为生效。
3. **故障隔离与自动重连**：推理运行中强杀 `edge_console.py` 或断网，确认树莓派 FPS 不跌、RSS 不涨、`dropped_telemetry` 安全累加；重启上位机后在退避窗口内自动重连恢复。
4. **`systemd` 优雅退出**：执行 `sudo systemctl stop steel-detect` 发送 `SIGTERM`，确认退出码为 `0`、`< 1s` 完成线程汇合退出、CSV 与日志无损。
5. **15–30 分钟长稳压测（核心简历数据）**：开启 `--loop --save-images 0 --metrics-interval-ms 2000 --metrics-csv ./output/soak_rpi4b.csv --telemetry-host <PC_IP> --telemetry-port 9000`，验证 RSS 曲线平稳无泄漏爬升，产出 `P50/P95/P99` 延迟分布、SoC 温度曲线及 PC 端 SQLite 落库统计。

---

## 7. 新对话开场快捷指令模板

在 `/home/jiang/Code/steel_defect_deploy_cpp` 开启新对话后，直接复制粘贴以下内容即可无缝启动：

```text
请先读取 /home/jiang/linux_lab/V2_UPGRADE_BLUEPRINT.md，严格按其中的调研结论、架构边界与 Stage 0–4 计划接续工作。
先帮我执行 Stage 0 的本地 Git 状态检查（确认原版 v1 公开全量留存且不误提大文件/编译产物），并在动手修改源码前向我确认协作开发模式（手写陪练 vs 授权分阶段落盘）与协议载荷编码（6 字节帧头 + 紧凑 JSON vs 纯二进制）。
```
