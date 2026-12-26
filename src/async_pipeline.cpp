#include "async_pipeline.hpp"

#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <thread>
#include <utility>

#include "metrics_collector.hpp"
#include "postprocess.hpp"
#include "runtime_config.hpp"
#include "signal_handler.hpp"
#include "telemetry_client.hpp"

namespace fs = std::filesystem;

namespace steel {

namespace {

struct PrepTask {
    int frame_id = 0;
    std::string name;
    cv::Mat orig_image;
    PreprocessedData prep;
    double read_ms = 0.0;
    double prep_ms = 0.0;
};

struct InferTask {
    int frame_id = 0;
    std::string name;
    cv::Mat orig_image;
    LetterBoxInfo lb_info;
    RawOutput raw;
    double read_ms = 0.0;
    double prep_ms = 0.0;
    double infer_ms = 0.0;
};

class ThreadJoinGuard {
public:
    explicit ThreadJoinGuard(std::thread& t) : thread_(t) {}
    ~ThreadJoinGuard() {
        if (thread_.joinable()) {
            thread_.join();//析构自动收尾
        }
    }
    ThreadJoinGuard(const ThreadJoinGuard&) = delete;
    ThreadJoinGuard& operator=(const ThreadJoinGuard&) = delete;

private:
    std::thread& thread_;
};

bool stop_requested(const std::atomic<bool>& abort_flag,
                    const std::atomic<bool>* external_stop) {
    if (abort_flag.load(std::memory_order_acquire)) {
        return true;
    }
    if (steel::is_stop_requested()) {
        return true;
    }
    return external_stop != nullptr && external_stop->load(std::memory_order_acquire);
}

void log_frame_detections(const std::string& name, const std::vector<Detection>& dets) {
    std::cout << "[" << name << "] Detections: " << dets.size() << "\n";
    std::cout << std::fixed << std::setprecision(3);
    for (size_t i = 0; i < dets.size(); ++i) {
        const auto& d = dets[i];
        const std::string cls_name =
            (d.class_id >= 0 && d.class_id < kNumClasses) ? kClassNames[d.class_id] : "unknown";
        std::cout << "  #" << i + 1 << " [" << cls_name << "] score=" << d.score
                  << " box=(" << std::setprecision(1)
                  << d.x1 << ", " << d.y1 << ", " << d.x2 << ", " << d.y2 << ")"
                  << std::setprecision(3) << "\n";
    }
}

void finalize_averages(PipelineStats& stats,
                       double sum_read,
                       double sum_prep,
                       double sum_infer,
                       double sum_post,
                       double sum_draw_save) {
    if (stats.processed_frames <= 0) {
        return;
    }
    const double n = static_cast<double>(stats.processed_frames);
    stats.avg_read_ms = sum_read / n;
    stats.avg_preprocess_ms = sum_prep / n;
    stats.avg_infer_ms = sum_infer / n;
    stats.avg_postprocess_ms = sum_post / n;
    stats.avg_draw_save_ms = sum_draw_save / n;
}

class SafeImageSaver {
public:
    SafeImageSaver(std::string output_dir,
                   bool rolling_mode,
                   int save_ring_limit,
                   int snapshot_ring_limit)
        : output_dir_(std::move(output_dir)),
          rolling_mode_(rolling_mode),
          save_ring_limit_(save_ring_limit > 0 ? static_cast<size_t>(save_ring_limit) : 200),
          snapshot_ring_limit_(snapshot_ring_limit > 0 ? static_cast<size_t>(snapshot_ring_limit)
                                                       : 100) {}

    void save_frame(const cv::Mat& vis, const std::string& orig_name) {
        if (output_dir_.empty()) {
            return;
        }
        if (!ensure_dir(fs::path(output_dir_), main_dir_ready_)) {
            return;
        }

        fs::path out_path;
        if (rolling_mode_) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "recent_%03zu.jpg",
                          save_cursor_ % save_ring_limit_);
            ++save_cursor_;
            out_path = fs::path(output_dir_) / buf;
        } else {
            out_path = fs::path(output_dir_) / orig_name;
        }
        write_image_safe(out_path, vis);
    }

    void save_snapshot(const cv::Mat& vis) {
        if (output_dir_.empty()) {
            std::cerr << "[Snapshot] Warning: output_dir is empty, skipping snapshot.\n";
            return;
        }
        const fs::path snap_dir = fs::path(output_dir_) / "snapshots";
        if (!ensure_dir(snap_dir, snap_dir_ready_)) {
            return;
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "snap_%03zu.jpg",
                      snap_cursor_ % snapshot_ring_limit_);
        ++snap_cursor_;
        write_image_safe(snap_dir / buf, vis);
    }

private:
    static bool ensure_dir(const fs::path& dir, bool& cached_ready) {
        if (cached_ready) {
            return true;
        }
        std::error_code ec;
        if (fs::create_directories(dir, ec) || fs::is_directory(dir, ec)) {
            cached_ready = true;
            return true;
        }
        std::cerr << "[Save] Warning: failed to create directory " << dir << ": "
                  << ec.message() << "\n";
        return false;
    }

    static void write_image_safe(const fs::path& path, const cv::Mat& vis) {
        try {
            if (!cv::imwrite(path.string(), vis)) {
                std::cerr << "[Save] Warning: cv::imwrite returned false for " << path << "\n";
            }
        } catch (const std::exception& e) {
            std::cerr << "[Save] Warning: failed to write " << path << ": " << e.what() << "\n";
        }
    }

    std::string output_dir_;
    bool rolling_mode_ = false;
    size_t save_ring_limit_ = 200;
    size_t snapshot_ring_limit_ = 100;
    bool main_dir_ready_ = false;
    bool snap_dir_ready_ = false;
    size_t save_cursor_ = 0;
    size_t snap_cursor_ = 0;
};

void count_detections(const std::vector<Detection>& dets,
                      std::array<int, kNumClasses>& out_counts) {
    out_counts.fill(0);
    for (const auto& d : dets) {
        if (d.class_id >= 0 && d.class_id < kNumClasses) {
            out_counts[d.class_id] += 1;
        }
    }
}

DetectionEventPayload make_detection_event(const std::string& device_id,
                                           int frame_id,
                                           const std::string& frame_name,
                                           double infer_ms,
                                           int defect_count,
                                           const std::array<int, kNumClasses>& counts) {
    DetectionEventPayload ev;
    ev.device_id = device_id;
    ev.frame_id = frame_id;
    ev.frame_name = frame_name;
    ev.timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::system_clock::now().time_since_epoch())
                          .count();
    ev.infer_ms = infer_ms;
    ev.defect_count = defect_count;
    ev.class_counts = counts;
    return ev;
}

}  // namespace

bool export_csv_report(const std::string& csv_path,
                       const PipelineStats& stats,
                       const std::string& mode_label,
                       bool append) {
    if (csv_path.empty()) {
        return false;
    }

    const fs::path p(csv_path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }

    const bool write_header = !append || !fs::exists(p) || fs::file_size(p) == 0;
    std::ofstream ofs(csv_path, append ? (std::ios::out | std::ios::app)
                                       : (std::ios::out | std::ios::trunc));
    if (!ofs.is_open()) {
        return false;
    }

    if (write_header) {
        ofs << "mode,processed_frames,wall_clock_ms,fps,"
            << "avg_read_ms,avg_preprocess_ms,avg_infer_ms,avg_postprocess_ms,avg_draw_save_ms,"
            << "dropped_stage1,dropped_stage2";
        for (const auto& cls : kClassNames) {
            ofs << "," << cls;
        }
        ofs << ",total_defects\n";
    }

    int total_defects = 0;
    for (int c : stats.class_counts) {
        total_defects += c;
    }

    ofs << std::fixed << std::setprecision(2)
        << mode_label << ","
        << stats.processed_frames << ","
        << stats.wall_clock_ms << ","
        << stats.fps() << ","
        << stats.avg_read_ms << ","
        << stats.avg_preprocess_ms << ","
        << stats.avg_infer_ms << ","
        << stats.avg_postprocess_ms << ","
        << stats.avg_draw_save_ms << ","
        << stats.dropped_stage1 << ","
        << stats.dropped_stage2;
    for (int c : stats.class_counts) {
        ofs << "," << c;
    }
    ofs << "," << total_defects << "\n";
    return ofs.good();
}

PipelineStats run_sync_pipeline(IDetector& detector,
                                IFrameSource& source,
                                const PipelineConfig& cfg,
                                std::atomic<bool>* external_stop) {
    using Clock = std::chrono::steady_clock;

    PipelineStats stats;
    stats.class_counts.fill(0);

    RuntimeConfig local_runtime_cfg(
        RuntimeConfigSnapshot{std::nullopt, std::nullopt, cfg.save_images, cfg.metrics_interval_ms});
    RuntimeConfig& runtime_cfg =
        (cfg.external_runtime_cfg != nullptr) ? *cfg.external_runtime_cfg : local_runtime_cfg;

    SafeImageSaver saver(cfg.output_dir, cfg.is_stream_source || cfg.loop_source,
                         cfg.save_ring_limit, cfg.snapshot_ring_limit);
    MetricsAggregator metrics_agg(512);

    const bool telemetry_enabled = !cfg.telemetry_host.empty() && cfg.telemetry_port > 0;
    std::unique_ptr<TelemetryClient> telemetry;
    std::unique_ptr<SystemSampler> local_sampler;
    if (telemetry_enabled) {
        TelemetryConfig tcfg;
        tcfg.host = cfg.telemetry_host;
        tcfg.port = cfg.telemetry_port;
        tcfg.device_id = cfg.device_id;
        tcfg.metrics_csv_path = cfg.metrics_csv_path;
        telemetry = std::make_unique<TelemetryClient>(
            std::move(tcfg), runtime_cfg, metrics_agg,
            []() { return std::pair<uint64_t, uint64_t>{0, 0}; });
        telemetry->start();
    } else {
        local_sampler = std::make_unique<SystemSampler>();
        (void)local_sampler->sample();  // Prime CPU baseline (single owner in sync loop).
    }

    auto last_metrics_tp = Clock::now();
    bool metrics_header_written = false;
    size_t snapshots_emitted = 0;

    double sum_read = 0.0;
    double sum_prep = 0.0;
    double sum_infer = 0.0;
    double sum_post = 0.0;
    double sum_draw_save = 0.0;

    const auto wall_start = Clock::now();

    FramePacket pkt;
    while (!steel::is_stop_requested() &&
           (external_stop == nullptr || !external_stop->load(std::memory_order_acquire))) {
        if (!source.next(pkt)) {
            break;
        }

        const RuntimeConfigSnapshot rcfg = runtime_cfg.snapshot();
        const DecodeOverride ov = RuntimeConfig::to_decode_override(rcfg);
        const bool snap_req = runtime_cfg.consume_snapshot_request();

        const auto t0 = Clock::now();
        PreprocessedData prep = detector.preprocess(pkt.image);
        const auto t1 = Clock::now();
        RawOutput raw = detector.run_raw(prep.blob);
        const auto t2 = Clock::now();
        std::vector<Detection> dets = detector.decode_and_postprocess(raw, prep.lb_info, &ov);
        const auto t3 = Clock::now();

        std::array<int, kNumClasses> frame_counts{};
        frame_counts.fill(0);
        if (rcfg.save_images || snap_req) {
            cv::Mat vis = draw_detections(pkt.image, dets, frame_counts);
            if (rcfg.save_images) {
                saver.save_frame(vis, pkt.name);
            }
            if (snap_req) {
                saver.save_snapshot(vis);
            }
        } else {
            count_detections(dets, frame_counts);
        }
        const auto t4 = Clock::now();

        if (cfg.verbose) {
            log_frame_detections(pkt.name, dets);
        }

        int frame_defects = 0;
        for (int c = 0; c < kNumClasses; ++c) {
            stats.class_counts[c] += frame_counts[c];
            frame_defects += frame_counts[c];
        }
        stats.processed_frames += 1;

        const double prep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double post_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double draw_save_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();

        sum_read += pkt.read_ms;
        sum_prep += prep_ms;
        sum_infer += infer_ms;
        sum_post += post_ms;
        sum_draw_save += draw_save_ms;

        metrics_agg.record_frame(pkt.read_ms + prep_ms + infer_ms + post_ms + draw_save_ms,
                                 frame_defects);
        if (telemetry && frame_defects > 0) {
            (void)telemetry->enqueue_event(make_detection_event(
                cfg.device_id, pkt.frame_id, pkt.name, infer_ms, frame_defects, frame_counts));
        }
        if (!telemetry && rcfg.metrics_interval_ms > 0 &&
            (t4 - last_metrics_tp) >= std::chrono::milliseconds(rcfg.metrics_interval_ms)) {
            const SystemSample sys = local_sampler->sample();
            const MetricsSnapshot snap = metrics_agg.make_snapshot(sys, 0, 0, 0);
            print_metrics_snapshot(snap);
            if (!cfg.metrics_csv_path.empty()) {
                (void)append_metrics_csv(cfg.metrics_csv_path, snap, metrics_header_written);
            }
            last_metrics_tp = t4;
            ++snapshots_emitted;
        }
    }

    const auto wall_end = Clock::now();
    const LatencyPercentiles pct = metrics_agg.percentiles();
    stats.wall_clock_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    stats.p50_total_ms = pct.p50_ms;
    stats.p95_total_ms = pct.p95_ms;
    stats.p99_total_ms = pct.p99_ms;
    if (telemetry) {
        telemetry->stop();
        stats.dropped_telemetry = telemetry->dropped_count();
        stats.peak_rss_mb = telemetry->peak_rss_mb();
    } else {
        const SystemSample end_sys = local_sampler->sample();
        stats.peak_rss_mb = end_sys.peak_rss_mb;
        stats.dropped_telemetry = 0;
        if (!cfg.metrics_csv_path.empty() && stats.processed_frames > 0 &&
            snapshots_emitted == 0) {
            const MetricsSnapshot final_snap = metrics_agg.make_snapshot(end_sys, 0, 0, 0);
            (void)append_metrics_csv(cfg.metrics_csv_path, final_snap, metrics_header_written);
        }
    }
    finalize_averages(stats, sum_read, sum_prep, sum_infer, sum_post, sum_draw_save);
    return stats;
}

PipelineStats run_async_pipeline(IDetector& detector,
                                 IFrameSource& source,
                                 const PipelineConfig& cfg,
                                 std::atomic<bool>* external_stop) {
    using Clock = std::chrono::steady_clock;

    BoundedSafeQueue<PrepTask> q_prep_to_infer(cfg.queue_capacity, cfg.overflow_policy);
    BoundedSafeQueue<InferTask> q_infer_to_post(cfg.queue_capacity, cfg.overflow_policy);

    std::atomic<bool> abort_flag{false};
    std::exception_ptr exc_t1 = nullptr;
    std::exception_ptr exc_t2 = nullptr;
    std::exception_ptr exc_t3 = nullptr;

    PipelineStats stats;
    stats.class_counts.fill(0);

    RuntimeConfig local_runtime_cfg(
        RuntimeConfigSnapshot{std::nullopt, std::nullopt, cfg.save_images, cfg.metrics_interval_ms});
    RuntimeConfig& runtime_cfg =
        (cfg.external_runtime_cfg != nullptr) ? *cfg.external_runtime_cfg : local_runtime_cfg;

    SafeImageSaver saver(cfg.output_dir, cfg.is_stream_source || cfg.loop_source,
                         cfg.save_ring_limit, cfg.snapshot_ring_limit);
    MetricsAggregator metrics_agg(512);

    const bool telemetry_enabled = !cfg.telemetry_host.empty() && cfg.telemetry_port > 0;
    std::unique_ptr<TelemetryClient> telemetry;
    std::unique_ptr<SystemSampler> local_sampler;
    if (telemetry_enabled) {
        TelemetryConfig tcfg;
        tcfg.host = cfg.telemetry_host;
        tcfg.port = cfg.telemetry_port;
        tcfg.device_id = cfg.device_id;
        tcfg.metrics_csv_path = cfg.metrics_csv_path;
        telemetry = std::make_unique<TelemetryClient>(
            std::move(tcfg), runtime_cfg, metrics_agg,
            [&q_prep_to_infer, &q_infer_to_post]() {
                return std::pair<uint64_t, uint64_t>{q_prep_to_infer.dropped_count(),
                                                     q_infer_to_post.dropped_count()};
            });
        telemetry->start();
    } else {
        local_sampler = std::make_unique<SystemSampler>();
        (void)local_sampler->sample();  // Prime CPU baseline before spawning t3_post.
    }

    bool metrics_header_written = false;
    size_t snapshots_emitted = 0;

    double sum_read = 0.0;
    double sum_prep = 0.0;
    double sum_infer = 0.0;
    double sum_post = 0.0;
    double sum_draw_save = 0.0;

    const auto wall_start = Clock::now();

    std::thread t1_prep;
    std::thread t2_infer;
    std::thread t3_post;

    {
        ThreadJoinGuard guard_t1(t1_prep);
        ThreadJoinGuard guard_t2(t2_infer);
        ThreadJoinGuard guard_t3(t3_post);

        // Stage 1: Frame capture + letterbox + HWC->CHW normalize
        t1_prep = std::thread([&]() {
            try {
                FramePacket pkt;
                while (!stop_requested(abort_flag, external_stop)) {
                    if (!source.next(pkt)) {
                        break;
                    }
                    const auto t0 = Clock::now();
                    PreprocessedData prep = detector.preprocess(pkt.image);
                    const auto t1 = Clock::now();

                    PrepTask task;
                    task.frame_id = pkt.frame_id;
                    task.name = std::move(pkt.name);
                    task.orig_image = std::move(pkt.image);
                    task.prep = std::move(prep);
                    task.read_ms = pkt.read_ms;
                    task.prep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                    if (!q_prep_to_infer.push(std::move(task))) {
                        break;
                    }
                }
            } catch (...) {
                exc_t1 = std::current_exception();
                abort_flag.store(true, std::memory_order_release);
                q_prep_to_infer.close();
                q_infer_to_post.close();
            }
            q_prep_to_infer.close();
        });

        // Stage 2: Dedicated inference engine worker
        t2_infer = std::thread([&]() {
            try {
                PrepTask in_task;
                while (!abort_flag.load(std::memory_order_acquire) &&
                       q_prep_to_infer.pop(in_task)) {
                    const auto t0 = Clock::now();
                    RawOutput raw = detector.run_raw(in_task.prep.blob);
                    const auto t1 = Clock::now();

                    InferTask out_task;
                    out_task.frame_id = in_task.frame_id;
                    out_task.name = std::move(in_task.name);
                    out_task.orig_image = std::move(in_task.orig_image);
                    out_task.lb_info = in_task.prep.lb_info;
                    out_task.raw = std::move(raw);
                    out_task.read_ms = in_task.read_ms;
                    out_task.prep_ms = in_task.prep_ms;
                    out_task.infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                    if (!q_infer_to_post.push(std::move(out_task))) {
                        break;
                    }
                }
            } catch (...) {
                exc_t2 = std::current_exception();
                abort_flag.store(true, std::memory_order_release);
                q_prep_to_infer.close();
                q_infer_to_post.close();
            }
            q_infer_to_post.close();
        });

        // Stage 3: Decode + NMS + lazy draw/rolling save + metrics push
        t3_post = std::thread([&]() {
            try {
                // Single sampler owner: when telemetry is ON, t3_post never touches /proc.
                auto last_metrics_tp = Clock::now();
                InferTask task;
                while (!abort_flag.load(std::memory_order_acquire) &&
                       q_infer_to_post.pop(task)) {
                    const RuntimeConfigSnapshot rcfg = runtime_cfg.snapshot();
                    const DecodeOverride ov = RuntimeConfig::to_decode_override(rcfg);
                    const bool snap_req = runtime_cfg.consume_snapshot_request();

                    const auto t0 = Clock::now();
                    std::vector<Detection> dets =
                        detector.decode_and_postprocess(task.raw, task.lb_info, &ov);
                    const auto t1 = Clock::now();

                    std::array<int, kNumClasses> frame_counts{};
                    frame_counts.fill(0);
                    if (rcfg.save_images || snap_req) {
                        cv::Mat vis = draw_detections(task.orig_image, dets, frame_counts);
                        if (rcfg.save_images) {
                            saver.save_frame(vis, task.name);
                        }
                        if (snap_req) {
                            saver.save_snapshot(vis);
                        }
                    } else {
                        count_detections(dets, frame_counts);
                    }
                    const auto t2 = Clock::now();

                    if (cfg.verbose) {
                        log_frame_detections(task.name, dets);
                    }

                    int frame_defects = 0;
                    for (int c = 0; c < kNumClasses; ++c) {
                        stats.class_counts[c] += frame_counts[c];
                        frame_defects += frame_counts[c];
                    }
                    stats.processed_frames += 1;

                    const double post_ms =
                        std::chrono::duration<double, std::milli>(t1 - t0).count();
                    const double draw_save_ms =
                        std::chrono::duration<double, std::milli>(t2 - t1).count();

                    sum_read += task.read_ms;
                    sum_prep += task.prep_ms;
                    sum_infer += task.infer_ms;
                    sum_post += post_ms;
                    sum_draw_save += draw_save_ms;

                    metrics_agg.record_frame(
                        task.read_ms + task.prep_ms + task.infer_ms + post_ms + draw_save_ms,
                        frame_defects);
                    if (telemetry && frame_defects > 0) {
                        (void)telemetry->enqueue_event(make_detection_event(
                            cfg.device_id, task.frame_id, task.name, task.infer_ms,
                            frame_defects, frame_counts));
                    }
                    if (!telemetry && rcfg.metrics_interval_ms > 0 &&
                        (t2 - last_metrics_tp) >=
                            std::chrono::milliseconds(rcfg.metrics_interval_ms)) {
                        const SystemSample sys = local_sampler->sample();
                        const MetricsSnapshot snap = metrics_agg.make_snapshot(
                            sys, q_prep_to_infer.dropped_count(),
                            q_infer_to_post.dropped_count(), 0);
                        print_metrics_snapshot(snap);
                        if (!cfg.metrics_csv_path.empty()) {
                            (void)append_metrics_csv(cfg.metrics_csv_path, snap,
                                                     metrics_header_written);
                        }
                        last_metrics_tp = t2;
                        ++snapshots_emitted;
                    }
                }
            } catch (...) {
                exc_t3 = std::current_exception();
                abort_flag.store(true, std::memory_order_release);
                q_prep_to_infer.close();
                q_infer_to_post.close();
            }
        });
    }  // All 3 worker threads guaranteed joined before stopping telemetry / inspecting stats.

    if (telemetry) {
        telemetry->stop();
    }

    if (exc_t1) {
        std::rethrow_exception(exc_t1);
    }
    if (exc_t2) {
        std::rethrow_exception(exc_t2);
    }
    if (exc_t3) {
        std::rethrow_exception(exc_t3);
    }

    const auto wall_end = Clock::now();
    const LatencyPercentiles pct = metrics_agg.percentiles();
    stats.wall_clock_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    stats.dropped_stage1 = q_prep_to_infer.dropped_count();
    stats.dropped_stage2 = q_infer_to_post.dropped_count();
    stats.p50_total_ms = pct.p50_ms;
    stats.p95_total_ms = pct.p95_ms;
    stats.p99_total_ms = pct.p99_ms;
    if (telemetry) {
        stats.dropped_telemetry = telemetry->dropped_count();
        stats.peak_rss_mb = telemetry->peak_rss_mb();
    } else {
        const SystemSample end_sys = local_sampler->sample();
        stats.peak_rss_mb = end_sys.peak_rss_mb;
        stats.dropped_telemetry = 0;
        if (!cfg.metrics_csv_path.empty() && stats.processed_frames > 0 &&
            snapshots_emitted == 0) {
            const MetricsSnapshot final_snap = metrics_agg.make_snapshot(
                end_sys, stats.dropped_stage1, stats.dropped_stage2, stats.dropped_telemetry);
            (void)append_metrics_csv(cfg.metrics_csv_path, final_snap, metrics_header_written);
        }
    }
    finalize_averages(stats, sum_read, sum_prep, sum_infer, sum_post, sum_draw_save);
    return stats;
}

}  // namespace steel
