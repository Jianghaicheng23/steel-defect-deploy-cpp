#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <string>

#include "bounded_safe_queue.hpp"
#include "detector.hpp"
#include "frame_source.hpp"
#include "runtime_config.hpp"
#include "types.hpp"

namespace steel {

// 流水线运行配置。使用默认构造即可，之后按需修改配置项；没有自定义构造函数。
// 可复制：
//   PipelineConfig cfg;
//   PipelineConfig copy = cfg;  // 允许：拷贝构造
//   copy = cfg;                 // 允许：拷贝赋值
// 没有因本结构体定义而禁止的拷贝操作。
struct PipelineConfig {
    size_t queue_capacity = 8;
    OverflowPolicy overflow_policy = OverflowPolicy::kBlock;
    bool save_images = true;
    std::string output_dir = "./output";
    std::string csv_report_path;
    bool verbose = false;
    int metrics_interval_ms = 2000;
    std::string metrics_csv_path;
    bool loop_source = false;
    bool is_stream_source = false;
    int save_ring_limit = 200;
    int snapshot_ring_limit = 100;
    std::string telemetry_host;
    int telemetry_port = 0;
    std::string device_id = "rpi4b-line1";
    RuntimeConfig* external_runtime_cfg = nullptr;
};

// 一次流水线运行的统计结果。可默认构造，成员提供各阶段耗时、丢帧数和类别计数。
// 未自定义或删除拷贝/赋值操作，故可复制和赋值；例如 PipelineStats copy = stats;。
struct PipelineStats {
    int processed_frames = 0;
    size_t dropped_stage1 = 0;
    size_t dropped_stage2 = 0;
    size_t dropped_telemetry = 0;
    double wall_clock_ms = 0.0;
    double avg_read_ms = 0.0;
    double avg_preprocess_ms = 0.0;
    double avg_infer_ms = 0.0;
    double avg_postprocess_ms = 0.0;
    double avg_draw_save_ms = 0.0;
    double p50_total_ms = 0.0;
    double p95_total_ms = 0.0;
    double p99_total_ms = 0.0;
    double peak_rss_mb = 0.0;
    std::array<int, kNumClasses> class_counts{};

    // 返回处理帧率（帧/秒）；总耗时或已处理帧数无效时返回 0。
    double fps() const {
        if (wall_clock_ms <= 0.0 || processed_frames <= 0) {
            return 0.0;
        }
        return static_cast<double>(processed_frames) * 1000.0 / wall_clock_ms;
    }
};

// 将统计结果导出为 CSV；append 为 false 时覆盖写入，为 true 时追加。
bool export_csv_report(const std::string& csv_path,
                       const PipelineStats& stats,
                       const std::string& mode_label,
                       bool append = false);

// 同步执行流水线并返回统计结果。external_stop 可为空；非空时用于接收外部停止请求。
PipelineStats run_sync_pipeline(IDetector& detector,
                                IFrameSource& source,
                                const PipelineConfig& cfg,
                                std::atomic<bool>* external_stop = nullptr);

// 异步执行流水线并返回统计结果。external_stop 可为空；非空时用于接收外部停止请求。
PipelineStats run_async_pipeline(IDetector& detector,
                                 IFrameSource& source,
                                 const PipelineConfig& cfg,
                                 std::atomic<bool>* external_stop = nullptr);

}  // namespace steel
