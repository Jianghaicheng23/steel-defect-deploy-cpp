# 排障与工程归因案例（Troubleshooting）

## 案例 1：MNN FP16 掉 12 框与跨平台 FP32 791/798 框差异的源码级定位
- **异常现象**：360 张 NEU-DET 验证集上，WSL2 下 `best_se.mnn` (FP16) 检出 786 框（比 ORT/MNN FP32 少 12 框）；而同一份 `best_se_sim_fp32.mnn` 模型在 WSL2 检出 798 框、在树莓派 4B 上检出 791 框。早期冷启动记录还曾出现 FP16 耗时 34.47 ms 慢于 FP32 的表象，需要定位是否由 `Precision_Low` 硬编码导致。
- **排查手段**：解除 `mnn_yolov5lite_detector.cpp` 中 `Precision_Low` 硬编码并新增 `--mnn-precision <normal|low>` 开关；在 WSL2 对 FP32/FP16 模型执行 2×2 热机控变量 A/B 实验，同时核查 MNN 3.6.2 后端源码。
- **根因定位**：
  1. **12 框差异源于离线权重 FP16 量化**：WSL2 同机 4 组 A/B 实测中，FP32 模型无论 `normal`（42.61/43.82 FPS）还是 `low`（40.27 FPS）均稳定检出 **798/798 框**，FP16 模型无论 `normal`（40.48 FPS）还是 `low`（46.95/48.38 FPS）均稳定检出 **786 框**（`crazing` -6、`patches` -4 阈值 0.85、`scratches` -2 阈值 0.80），证明掉框来自模型权重 10-bit 尾数舍入而非运行期参数；
  2. **x86_64 实测 FP16 未慢于 FP32 的源码真相**：核查本地 MNN 3.6.2 `CPUBackend.cpp` 与 `AVX2Backend.cpp` 发现，x86_64 命中 `AVX2Backend` 时构造函数直接固定 `Precision_Low`；预热后 FP16（20.06 ms）因模型体积减半（6 MB → 3 MB）反而略快于 MNN FP32（21.52 ms），纠偏了早期冷启动波动引起的误判；
  3. **跨平台 791 vs 798 框差异定位**：树莓派 ARMv8.0-A（`fp16:0`）既不进入 `Arm82Backend` 也不进入 `AVX2Backend`，而是走 `CPUBackend` 通用分支真正响应 `precision`（此前硬编码 `Precision_Low` 会触发 `CPUUnary.cpp` 中的 `MNNSigmoidLowp` / `MNNSiLuLowp` 低精度激活分支），叠加 ARM64 预编译 MNN 2.7.0 与 WSL2 MNN 3.6.2 版本差异及两系统 OpenCV/libjpeg 解码舍入，导致 7 个高阈值边缘框波动。
- **结论与取舍**：通过 `--mnn-precision` 解耦精度配置，x86 宿主机以 FP32 `normal` 做 798/798 零漂移基准；ARM 端侧保留 FP16（3 MB 减半体积）换取部署与带宽收益，并对边缘高阈值类别微调校准。

## 案例 2：Python 重构后处理提速与多核异步核数抢占调优
- **异常现象**：原 Python 纯循环基线仅 21.45 FPS（即便移植为 NumPy 向量化后处理仍为 36.67 FPS）；重构三线程异步后，4 物理核 CPU 上设置推理 `--threads 4` 时异步吞吐（38.74 FPS）反不如 `--threads 2`（39.10 FPS），且 640×640 YOLOv8n 异步加速比仅 1.04x。
- **排查手段**：使用 `std::chrono::steady_clock` 拆解 `read / prep / infer / post / draw+save` 五阶段耗时并对比线程配比。
- **根因定位**：
  1. 原 Python 纯循环瓶颈在于 6300 个 Anchor 遍历与 PyObject 动态分配（后处理 22.50 ms），移植为 NumPy 向量化后后处理降至 0.87 ms，但仍受跨边界调用与临时数组分配拖累；
  2. 受阿姆达尔定律约束，YOLOv8n 推理占比 97% 限制并行收益，轻量 YOLOv5-Lite 推理降至 ~20 ms 后，三线程异步在落盘模式达 1.27x（39.10 FPS），纯检测吞吐达 **51.01 FPS**（较 Python 纯循环 2.38x、较 NumPy 向量化 1.39x）；
  3. 4 核 CPU 上给推理开 4 线程会与 Stage 1/3 前后处理线程抢核，引发上下文切换与 Cache 抖动。
- **修复与验证**：C++ 行指针前处理 + 前置置信度过滤 + `std::vector<uint8_t>` 手写 NMS 将 Sync 后处理压至 **0.05 ms**（较 NumPy 向量化仍快 17.4x）；推理线程收敛为 `--threads 2`，吞吐反超 `--threads 4` 且 Sync/Async 798 框精确一致。

## 案例 3：多后端资源生命周期、Valgrind 误报判读与 GDB 多线程死锁定位
- **风险与现象**：三线程流水线同时管理 ORT/MNN 底层句柄与跨线程有界队列；Debug `-g` 模式用 Valgrind 体检 MNN 时出现 `Conditional jump depends on uninitialised value` 告警。
- **排查工具**：`valgrind --leak-check=full --track-origins=yes` 与 `gdb`（`info threads` / `thread apply all bt` / `p mtx` 查看 `__owner` LWP）。
- **根因定位与加固**：
  1. 借助 `-g` 符号栈与 `--track-origins=yes` 定位告警源头在 `libMNN.so` 内部 `MNN::GeometryImageOp::onCompute`（非业务代码），单测 / ORT / MNN 三路均验证 **`definitely lost: 0 bytes, indirectly lost: 0 bytes`**；
  2. 严格按 `host_tensor → releaseSession → Interpreter::destroy` 逆序析构防 Use-After-Free，并在基类 `IDetector` 中 `= delete` 禁用拷贝/移动防 Double Free；
  3. 队列采用条件变量 Lambda 谓词 + `close()` 全员唤醒 + RAII `ThreadJoinGuard` 杜绝退出死锁，并用 GDB 验证了通过 `thread apply all bt` 与互斥锁 `__owner` LWP 锁定 AB-BA 环路等待行号的排障链路。
