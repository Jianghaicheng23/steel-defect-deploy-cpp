# Raspberry Pi 4B 端侧守护服务与 PC 上位机部署指南（v2.1）

本文档说明如何在树莓派 4B 上编译部署 `steel_detect` 常驻守护进程，并在 Windows 宿主机或 Linux PC 上运行零依赖上位机 `tools/edge_console.py` 完成遥测落库、远程热配置、抓拍与长稳压测。

## 1. 树莓派 4B ARM64 编译与自检

在树莓派上拉取 `feat/v2-edge-service` 分支后，关闭 ONNX Runtime 仅启用 MNN：

```bash
cd /home/pi/steel_defect_deploy_cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_ORT=OFF -DENABLE_MNN=ON \
  -DMNN_ROOT=/home/pi/steel_defect_deploy_cpp/third_party/MNN
cmake --build build -j4
ctest --test-dir build --output-on-failure -V
```

预期：`steel_core_tests` 全部通过（15/15 PASS）。

## 2. USB UVC 摄像头检查与权限

插入免驱 USB 摄像头后，确认设备节点与 `video` 组权限：

```bash
v4l2-ctl --list-devices
ls -l /dev/video0
id pi
```

若 `pi` 用户不在 `video` 组内，执行：

```bash
sudo usermod -aG video pi
```

`steel_detect` 在 `--camera` 模式下若未显式传参，会自动使用 `--queue-cap 2 --overflow drop`，将两级队列加在途帧上限收敛到 6 帧（树莓派 MNN 46.3 ms/帧下排空上限约 280 ms）。

## 3. 启动 PC 上位机控制台（规避 WSL2 NAT）

因 WSL2 默认采用 NAT 网络隔离，局域网联调时建议**直接在 Windows 宿主机**运行零第三方依赖的 `tools/edge_console.py`：

```powershell
python .\tools\edge_console.py --host 0.0.0.0 --port 9000 --db .\edge_telemetry.db
```

若 Windows 防火墙拦截入站连接，在管理员 PowerShell 中放行 TCP 9000（局域网专用网络）：

```powershell
New-NetFirewallRule -DisplayName "SteelEdgeConsole9000" -Direction Inbound -Protocol TCP -LocalPort 9000 -Action Allow -Profile Private
```

上位机支持以下交互命令：

- `list`：查看已注册设备的在线状态、心跳间隔、FPS 与 P99
- `conf <device_id> <0.01-0.99>`：热更新全局置信度阈值（覆盖默认 6 类阈值）
- `iou <device_id> <0.05-0.95>`：热更新 NMS IoU 阈值（不破坏 6 类置信度阈值）
- `reset <device_id>`：清空覆盖项，恢复启动期 6 类默认阈值
- `interval <device_id> <>=500>`：调整心跳周期（ms），上位机自动按 `3x` 更新离线超时
- `save <device_id> <on|off>`：开关连续存图（视频/摄像头/循环模式滚动上限默认 200 张）
- `snap <device_id>`：触发单帧远程抓拍（单独写入 `<output_dir>/snapshots/`，滚动上限 100 张）
- `status <device_id>`：立即请求设备上报最新心跳与生效配置
- `quit`：安全提交 SQLite WAL 事务并退出

## 4. 安装与管理 `systemd` 守护服务

先按实际用户名、项目路径、MNN 动态库路径及 PC 局域网 IP 修改 [steel-detect.service](steel-detect.service)，再执行：

```bash
sudo cp deploy/steel-detect.service /etc/systemd/system/steel-detect.service
sudo systemctl daemon-reload
sudo systemctl enable --now steel-detect
sudo systemctl status steel-detect
```

实时查看运行日志与优雅退出验证：

```bash
# 跟踪实时日志与指标输出
journalctl -u steel-detect -f

# 发送 SIGTERM 验证优雅退出（无 V4L2 卡死时应 < 1s 且退出码为 0）
time sudo systemctl stop steel-detect
sudo systemctl status steel-detect --no-pager
```

若 USB 摄像头在运行期间被意外拔出并阻塞于 V4L2 内核 `read()`，`TimeoutStopSec=10` 会作为最后兜底终止进程，避免服务无限挂起。

## 5. 15–30 分钟长稳压测与 SQLite 核查

可复现的长稳压测建议关闭摄像头改用本地目录/视频 `--loop` 回放，默认关闭连续存图：

```bash
./build/steel_detect \
  --backend mnn_v5lite --use-v5-class-thresh --mnn-precision low \
  --model ./models/best_se.mnn \
  --input ./data/neu_det_sample60 --loop \
  --mode async --threads 4 --queue-cap 2 --overflow drop \
  --save-images 0 --output ./output/soak \
  --metrics-interval-ms 2000 --metrics-csv ./output/soak_rpi4b.csv \
  --telemetry-host <PC_LAN_IP> --telemetry-port 9000 --device-id rpi4b-soak
```

压测验收重点：

1. **故障隔离与自动重连**：压测途中直接退出上位机等待 5–10 秒，确认树莓派 FPS 不降、RSS 不涨、`dropped_telemetry` 正常累加；重启上位机后自动重连并恢复 `ONLINE`。
2. **空检出过滤**：对着无缺陷背景运行时，仅应按期收到 `0x02` 心跳，`defect_events` 表不会写入 `defect_count <= 0` 的空帧。
3. **SQLite WAL 核查**：

```bash
sqlite3 edge_telemetry.db "PRAGMA journal_mode;"
sqlite3 edge_telemetry.db "SELECT COUNT(*) FROM defect_events WHERE defect_count <= 0;"
sqlite3 edge_telemetry.db "SELECT COUNT(*), MIN(rss_mb), MAX(rss_mb), MAX(p99_ms), MAX(soc_temp_c) FROM device_metrics;"
sqlite3 edge_telemetry.db "SELECT cmd_id, cmd_type, ack_ok, ack_msg FROM command_audit ORDER BY id;"
```
