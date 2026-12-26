#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <netinet/in.h>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "async_pipeline.hpp"
#include "bounded_safe_queue.hpp"
#include "detector.hpp"
#include "frame_source.hpp"
#include "metrics_collector.hpp"
#include "postprocess.hpp"
#include "preprocess.hpp"
#include "runtime_config.hpp"
#include "signal_handler.hpp"
#include "telemetry_client.hpp"
#include "telemetry_protocol.hpp"
#include "types.hpp"
#include "yolov5_lite_decoder.hpp"

#define TEST_CHECK(cond)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::ostringstream oss;                                            \
            oss << "Assertion failed at " << __FILE__ << ":" << __LINE__       \
                << " (" #cond ")";                                             \
            throw std::runtime_error(oss.str());                               \
        }                                                                      \
    } while (false)

namespace {

void test_bounded_queue_fifo_and_block() {
    steel::BoundedSafeQueue<int> q(4, steel::OverflowPolicy::kBlock);
    constexpr int kCount = 200;
    std::vector<int> consumed;
    consumed.reserve(kCount);

    std::thread producer([&]() {
        for (int i = 0; i < kCount; ++i) {
            TEST_CHECK(q.push(i));
        }
        q.close();
    });

    std::thread consumer([&]() {
        int val = -1;
        while (q.pop(val)) {
            consumed.push_back(val);
        }
    });

    producer.join();
    consumer.join();

    TEST_CHECK(consumed.size() == static_cast<size_t>(kCount));
    for (int i = 0; i < kCount; ++i) {
        TEST_CHECK(consumed[static_cast<size_t>(i)] == i);
    }
    TEST_CHECK(q.dropped_count() == 0);
    TEST_CHECK(q.is_closed());
}

void test_bounded_queue_drop_oldest() {
    steel::BoundedSafeQueue<int> q(4, steel::OverflowPolicy::kDropOldest);
    for (int i = 0; i < 50; ++i) {
        TEST_CHECK(q.push(i));
    }
    q.close();

    TEST_CHECK(q.dropped_count() == 46);
    TEST_CHECK(q.size() == 4);

    std::vector<int> out;
    int val = -1;
    while (q.pop(val)) {
        out.push_back(val);
    }
    TEST_CHECK(out == (std::vector<int>{46, 47, 48, 49}));
}

void test_bounded_queue_close_unblocks_waiters() {
    // Empty queue pop waiter
    steel::BoundedSafeQueue<int> empty_q(2, steel::OverflowPolicy::kBlock);
    std::atomic<bool> pop_result{true};
    std::thread t_pop([&]() {
        int v = 0;
        pop_result.store(empty_q.pop(v));
    });

    // Full queue push waiter
    steel::BoundedSafeQueue<int> full_q(1, steel::OverflowPolicy::kBlock);
    TEST_CHECK(full_q.push(1));
    std::atomic<bool> push_result{true};
    std::thread t_push([&]() {
        push_result.store(full_q.push(2));
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    empty_q.close();
    full_q.close();

    t_pop.join();
    t_push.join();

    TEST_CHECK(!pop_result.load());
    TEST_CHECK(!push_result.load());
}

void test_letterbox_and_restore_roundtrip() {
    cv::Mat src(480, 640, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat dst;
    steel::LetterBoxInfo lb = steel::letterbox(src, dst, 320, 320, 114);

    TEST_CHECK(dst.cols == 320 && dst.rows == 320);
    TEST_CHECK(std::fabs(lb.scale - 0.5f) < 1e-5f);
    TEST_CHECK(lb.pad_x == 0);
    TEST_CHECK(lb.pad_y == 40);

    // Check top gray border and center content pixel
    const cv::Vec3b top_border = dst.at<cv::Vec3b>(0, 160);
    TEST_CHECK(top_border == cv::Vec3b(114, 114, 114));
    const cv::Vec3b center_px = dst.at<cv::Vec3b>(160, 160);
    TEST_CHECK(center_px == cv::Vec3b(10, 20, 30));

    // Round-trip coordinate restoration: (100, 120) in 640x480 -> (50, 60 + 40) = (50, 100) in 320x320
    std::vector<steel::Detection> dets;
    dets.push_back(steel::Detection{50.0f, 100.0f, 200.0f, 220.0f, 0.9f, 0});
    steel::restore_coordinates(dets, lb);

    TEST_CHECK(std::fabs(dets[0].x1 - 100.0f) < 1e-3f);
    TEST_CHECK(std::fabs(dets[0].y1 - 120.0f) < 1e-3f);
    TEST_CHECK(std::fabs(dets[0].x2 - 400.0f) < 1e-3f);
    TEST_CHECK(std::fabs(dets[0].y2 - 360.0f) < 1e-3f);
}

void test_nms_per_class_and_agnostic() {
    std::vector<steel::Detection> cands = {
        {10.0f, 10.0f, 50.0f, 50.0f, 0.90f, 0},  // top crazing
        {12.0f, 12.0f, 52.0f, 52.0f, 0.70f, 0},  // overlaps heavily, same class -> suppress
        {11.0f, 11.0f, 51.0f, 51.0f, 0.85f, 1},  // overlaps heavily, diff class -> keep in per-class
        {100.0f, 100.0f, 140.0f, 140.0f, 0.60f, 2}
    };

    auto per_cls = steel::nms(cands, 0.45f, false);
    TEST_CHECK(per_cls.size() == 3);
    TEST_CHECK(per_cls[0].score == 0.90f && per_cls[0].class_id == 0);
    TEST_CHECK(per_cls[1].score == 0.85f && per_cls[1].class_id == 1);
    TEST_CHECK(per_cls[2].score == 0.60f && per_cls[2].class_id == 2);

    auto agnostic = steel::nms(cands, 0.45f, true);
    TEST_CHECK(agnostic.size() == 2);
    TEST_CHECK(agnostic[0].score == 0.90f);
    TEST_CHECK(agnostic[1].score == 0.60f);
}

void test_yolov5_lite_decoder_math() {
    steel::YoloV5LiteDecoder decoder(320, 320);
    TEST_CHECK(decoder.total_anchors() == 6300);

    steel::RawOutput raw;
    raw.shape = {1, 6300, 11};
    raw.data.assign(6300 * 11, 0.0f);

    // Helper to index into (layer, anchor, gy, gx)
    auto set_pred = [&](int offset_base, int ny, int nx, int a, int gy, int gx,
                        float tx, float ty, float tw, float th, float obj, int cls, float prob) {
        const int idx = offset_base + ((a * ny + gy) * nx + gx);
        float* p = raw.data.data() + static_cast<size_t>(idx) * 11;
        p[0] = tx;
        p[1] = ty;
        p[2] = tw;
        p[3] = th;
        p[4] = obj;
        p[5 + cls] = prob;
    };

    // Layer 0: stride=8, ny=40, nx=40, base=0
    // Anchor 1 = (16, 30), gy=5, gx=10:
    // cx = (0.5*2 - 0.5 + 10) * 8 = 84; cy = (0.5*2 - 0.5 + 5) * 8 = 44
    // w  = (0.5*2)^2 * 16 = 16; h = (0.5*2)^2 * 30 = 30
    // score = 0.8 * 0.30 = 0.24 (> crazing thresh 0.20)
    set_pred(0, 40, 40, 1, 5, 10, 0.5f, 0.5f, 0.5f, 0.5f, 0.8f, 0, 0.30f);

    // Overlapping duplicate box in Layer 0, anchor 0, same cell, lower score (0.7 * 0.30 = 0.21) -> IoU ~0.88, NMS drops it
    set_pred(0, 40, 40, 0, 5, 10, 0.5f, 0.5f, 0.6f, 0.75f, 0.7f, 0, 0.30f);

    // Layer 1: stride=16, ny=20, nx=20, base=4800
    // Class 2 (patches) score = 0.9 * 0.8 = 0.72 <= per-class thresh 0.85 -> must be filtered out
    set_pred(4800, 20, 20, 0, 3, 3, 0.5f, 0.5f, 0.5f, 0.5f, 0.9f, 2, 0.80f);

    // Layer 2: stride=32, ny=10, nx=10, base=4800+1200=6000
    // Anchor 2 = (373, 326), gy=4, gx=6:
    // cx = (0.75*2 - 0.5 + 6) * 32 = 7 * 32 = 224
    // cy = (0.25*2 - 0.5 + 4) * 32 = 4 * 32 = 128
    // w  = (0.25*2)^2 * 373 = 0.25 * 373 = 93.25
    // h  = (0.25*2)^2 * 326 = 0.25 * 326 = 81.5
    // Class 5 (scratches) score = 0.95 * 0.90 = 0.855 > 0.80 -> kept!
    set_pred(6000, 10, 10, 2, 4, 6, 0.75f, 0.25f, 0.25f, 0.25f, 0.95f, 5, 0.90f);

    steel::LetterBoxInfo lb;
    lb.scale = 1.6f;  // 200x200 -> 320x320
    lb.pad_x = 0;
    lb.pad_y = 0;
    lb.orig_w = 200;
    lb.orig_h = 200;
    lb.target_w = 320;
    lb.target_h = 320;

    steel::DetectorConfig cfg;
    cfg.input_w = 320;
    cfg.input_h = 320;
    cfg.iou_threshold = 0.45f;
    cfg.class_conf_thresholds = steel::YoloV5LiteDecoder::default_class_thresholds();

    std::vector<steel::Detection> dets = decoder.decode(raw, lb, cfg);
    TEST_CHECK(dets.size() == 2);

    // Sorted descending by score: scratches (0.855) first, crazing (0.24) second
    TEST_CHECK(dets[0].class_id == 5);
    TEST_CHECK(std::fabs(dets[0].score - 0.855f) < 1e-4f);
    // Expected in 320x320: x1=224-46.625=177.375, y1=128-40.75=87.25, x2=270.625, y2=168.75 -> /1.6
    TEST_CHECK(std::fabs(dets[0].x1 - (177.375f / 1.6f)) < 1e-2f);
    TEST_CHECK(std::fabs(dets[0].y1 - (87.25f / 1.6f)) < 1e-2f);
    TEST_CHECK(std::fabs(dets[0].x2 - (270.625f / 1.6f)) < 1e-2f);
    TEST_CHECK(std::fabs(dets[0].y2 - (168.75f / 1.6f)) < 1e-2f);

    TEST_CHECK(dets[1].class_id == 0);
    TEST_CHECK(std::fabs(dets[1].score - 0.24f) < 1e-4f);
    // Expected in 320x320: x1=84-8=76, y1=44-15=29, x2=92, y2=59 -> /1.6
    TEST_CHECK(std::fabs(dets[1].x1 - (76.0f / 1.6f)) < 1e-2f);
    TEST_CHECK(std::fabs(dets[1].y1 - (29.0f / 1.6f)) < 1e-2f);
    TEST_CHECK(std::fabs(dets[1].x2 - (92.0f / 1.6f)) < 1e-2f);
    TEST_CHECK(std::fabs(dets[1].y2 - (59.0f / 1.6f)) < 1e-2f);
}

struct SignalResetGuard {
    SignalResetGuard() { steel::reset_stop_for_test(); }
    ~SignalResetGuard() { steel::reset_stop_for_test(); }
};

void test_signal_handler_and_eventfd() {
    steel::install_signal_handlers();
    SignalResetGuard guard;

    const int efd = steel::signal_event_fd();
    TEST_CHECK(efd >= 0);
    TEST_CHECK(!steel::is_stop_requested());
    TEST_CHECK(steel::received_signal() == 0);

    struct pollfd pfd{};
    pfd.fd = efd;
    pfd.events = POLLIN;
    TEST_CHECK(::poll(&pfd, 1, 0) == 0);

    TEST_CHECK(std::raise(SIGTERM) == 0);
    TEST_CHECK(steel::is_stop_requested());
    TEST_CHECK(steel::received_signal() == SIGTERM);

    pfd.revents = 0;
    TEST_CHECK(::poll(&pfd, 1, 0) == 1 && (pfd.revents & POLLIN) != 0);
    // Must remain readable without draining (level-triggered).
    pfd.revents = 0;
    TEST_CHECK(::poll(&pfd, 1, 0) == 1 && (pfd.revents & POLLIN) != 0);

    steel::reset_stop_for_test();
    TEST_CHECK(!steel::is_stop_requested());
    TEST_CHECK(steel::received_signal() == 0);
    pfd.revents = 0;
    TEST_CHECK(::poll(&pfd, 1, 0) == 0);
}

void test_frame_source_loop_and_max_frames() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("steel_test_loop_" + std::to_string(::getpid()));
    struct DirCleanup {
        fs::path dir;
        ~DirCleanup() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{tmp_dir};

    fs::create_directories(tmp_dir);
    const fs::path path_a = tmp_dir / "a.png";
    const fs::path path_b = tmp_dir / "b.png";
    const cv::Mat tiny(32, 32, CV_8UC3, cv::Scalar(100, 110, 120));
    TEST_CHECK(cv::imwrite(path_a.string(), tiny));
    TEST_CHECK(cv::imwrite(path_b.string(), tiny));

    // Non-loop emits exactly 2 frames.
    steel::ImageListSource single_pass({path_a, path_b}, 0, false);
    steel::FramePacket pkt;
    int count = 0;
    while (single_pass.next(pkt)) {
        ++count;
    }
    TEST_CHECK(count == 2);

    // Loop with max_frames=5 cycles a, b, a, b, a.
    steel::ImageListSource looped({path_a, path_b}, 5, true);
    std::vector<std::string> names;
    while (looped.next(pkt)) {
        names.push_back(pkt.name);
    }
    TEST_CHECK(names == (std::vector<std::string>{"a.png", "b.png", "a.png", "b.png", "a.png"}));

    // Loop with only missing paths returns false after one pass instead of spinning forever.
    steel::ImageListSource missing(
        {tmp_dir / "missing_1.png", tmp_dir / "missing_2.png"}, 0, true);
    TEST_CHECK(!missing.next(pkt));
}

class MockDetector final : public steel::IDetector {
public:
    MockDetector(int delay_ms, int throw_on_call)
        : delay_ms_(delay_ms), throw_on_call_(throw_on_call) {}

    steel::PreprocessedData preprocess(const cv::Mat& bgr_image) const override {
        steel::PreprocessedData prep;
        prep.blob = {static_cast<float>(bgr_image.cols)};
        prep.lb_info.orig_w = bgr_image.cols;
        prep.lb_info.orig_h = bgr_image.rows;
        prep.lb_info.target_w = bgr_image.cols;
        prep.lb_info.target_h = bgr_image.rows;
        return prep;
    }

    steel::RawOutput run_raw(const std::vector<float>& input_blob) override {
        const int idx = call_count_.fetch_add(1, std::memory_order_relaxed);
        if (throw_on_call_ >= 0 && idx == throw_on_call_) {
            throw std::runtime_error("mock infer failure");
        }
        if (delay_ms_ > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
        }
        steel::RawOutput raw;
        raw.shape = {1};
        raw.data = {input_blob.empty() ? 0.0f : input_blob[0]};
        return raw;
    }

    std::vector<steel::Detection> decode_and_postprocess(
        const steel::RawOutput& /*raw*/,
        const steel::LetterBoxInfo& /*lb*/) const override {
        return {steel::Detection{1.0f, 2.0f, 10.0f, 12.0f, 0.9f, 0}};
    }

    std::string backend_name() const override { return "MockDetector"; }
    void print_model_info() const override {}

private:
    int delay_ms_ = 0;
    int throw_on_call_ = -1;
    std::atomic<int> call_count_{0};
};

class SyntheticFrameSource final : public steel::IFrameSource {
public:
    explicit SyntheticFrameSource(int total_frames) : total_frames_(total_frames) {}

    bool next(steel::FramePacket& out) override {
        if (total_frames_ >= 0 && emitted_ >= total_frames_) {
            return false;
        }
        out.frame_id = emitted_++;
        out.name = "syn_" + std::to_string(out.frame_id) + ".png";
        out.image = cv::Mat(32, 32, CV_8UC3, cv::Scalar(10, 20, 30));
        out.read_ms = 0.05;
        return true;
    }

private:
    int total_frames_ = 0;
    int emitted_ = 0;
};

void test_async_pipeline_mock_detector_and_signal_stop() {
    cv::setNumThreads(1);
    steel::install_signal_handlers();
    SignalResetGuard guard;

    steel::PipelineConfig cfg;
    cfg.queue_capacity = 4;
    cfg.overflow_policy = steel::OverflowPolicy::kBlock;
    cfg.save_images = false;

    // Subtest A: sync vs async exact parity on 30 synthetic frames.
    {
        MockDetector det_sync(0, -1);
        SyntheticFrameSource src_sync(30);
        const auto s_stats = steel::run_sync_pipeline(det_sync, src_sync, cfg);

        MockDetector det_async(0, -1);
        SyntheticFrameSource src_async(30);
        const auto a_stats = steel::run_async_pipeline(det_async, src_async, cfg);

        TEST_CHECK(s_stats.processed_frames == 30);
        TEST_CHECK(a_stats.processed_frames == 30);
        TEST_CHECK(s_stats.class_counts[0] == 30);
        TEST_CHECK(a_stats.class_counts == s_stats.class_counts);
    }

    // Subtest B: infinite source with small kBlock queue stops cleanly within 500ms on signal.
    {
        steel::PipelineConfig stop_cfg = cfg;
        stop_cfg.queue_capacity = 2;

        MockDetector det(3, -1);
        SyntheticFrameSource infinite_src(-1);

        std::atomic<bool> stopper_fired{false};
        std::thread stopper([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            stopper_fired.store(true, std::memory_order_release);
            steel::request_stop_for_test();
        });

        const auto t_start = std::chrono::steady_clock::now();
        const auto stats = steel::run_async_pipeline(det, infinite_src, stop_cfg);
        const auto t_end = std::chrono::steady_clock::now();
        stopper.join();

        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
        TEST_CHECK(stopper_fired.load(std::memory_order_acquire));
        TEST_CHECK(stats.processed_frames > 0);
        TEST_CHECK(elapsed_ms < 500.0);

        steel::reset_stop_for_test();
    }

    // Subtest C: exception thrown in t2_infer propagates cleanly without deadlock.
    {
        MockDetector failing_det(0, 4);
        SyntheticFrameSource src(20);
        bool caught_expected = false;
        try {
            (void)steel::run_async_pipeline(failing_det, src, cfg);
        } catch (const std::runtime_error& e) {
            caught_expected = (std::string(e.what()) == "mock infer failure");
        }
        TEST_CHECK(caught_expected);
    }
}

void test_latency_ring_buffer_percentiles() {
    steel::LatencyRingBuffer empty_buf(8);
    const auto ep = empty_buf.compute_percentiles();
    TEST_CHECK(ep.p50_ms == 0.0 && ep.p95_ms == 0.0 && ep.p99_ms == 0.0);

    steel::LatencyRingBuffer small_buf(4);
    small_buf.push(12.5);
    const auto sp = small_buf.compute_percentiles();
    TEST_CHECK(sp.p50_ms == 12.5 && sp.p95_ms == 12.5 && sp.p99_ms == 12.5);

    // Invalid NaN / negative values clamp safely to 0.0.
    steel::LatencyRingBuffer sanitize_buf(4);
    sanitize_buf.push(std::numeric_limits<double>::quiet_NaN());
    sanitize_buf.push(-5.0);
    const auto zp = sanitize_buf.compute_percentiles();
    TEST_CHECK(zp.p50_ms == 0.0 && zp.p95_ms == 0.0 && zp.p99_ms == 0.0);

    // Push 10,000 samples into capacity-512 ring buffer -> active window is [9489..10000].
    steel::LatencyRingBuffer ring(512);
    for (int i = 1; i <= 10000; ++i) {
        ring.push(static_cast<double>(i));
    }
    TEST_CHECK(ring.size() == 512);
    TEST_CHECK(ring.capacity() == 512);
    const auto p = ring.compute_percentiles();
    TEST_CHECK(std::fabs(p.p50_ms - 9744.0) < 1e-6);
    TEST_CHECK(std::fabs(p.p95_ms - 9975.0) < 1e-6);
    TEST_CHECK(std::fabs(p.p99_ms - 9995.0) < 1e-6);
}

void test_system_sampler_and_metrics_csv() {
    namespace fs = std::filesystem;

    // 1. /proc/stat parser must use ONLY first 8 columns (ignore guest & guest_nice).
    uint64_t total = 0;
    uint64_t idle = 0;
    const std::string stat_line = "cpu  100 10 20 300 40 5 6 7 999999 888888";
    TEST_CHECK(steel::SystemSampler::parse_proc_stat_first8(stat_line, total, idle));
    TEST_CHECK(total == 488);
    TEST_CHECK(idle == 340);
    TEST_CHECK(!steel::SystemSampler::parse_proc_stat_first8("cpu0 1 2 3 4 5 6 7 8", total, idle));
    TEST_CHECK(!steel::SystemSampler::parse_proc_stat_first8("cpu  1 2 3 4", total, idle));

    // 2. /proc/self/stat parser must handle spaces and nested parentheses inside comm.
    uint64_t proc_ticks = 0;
    const std::string self_stat =
        "42 (steel (test) app) R 1 2 3 4 5 6 7 8 9 10 123 456 0 0";
    TEST_CHECK(steel::SystemSampler::parse_proc_self_stat_ticks(self_stat, proc_ticks));
    TEST_CHECK(proc_ticks == 579);
    TEST_CHECK(!steel::SystemSampler::parse_proc_self_stat_ticks("42 invalid line", proc_ticks));

    // 3. Live sampler sanity checks (WSL2 lacks thermal zone -> returns -1.0).
    steel::SystemSampler sampler;
    (void)sampler.sample();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const steel::SystemSample live = sampler.sample();
    TEST_CHECK(live.rss_mb > 0.0);
    TEST_CHECK(live.peak_rss_mb >= live.rss_mb);
    TEST_CHECK(live.proc_cpu_pct >= 0.0);
    TEST_CHECK(live.sys_cpu_pct >= 0.0 && live.sys_cpu_pct <= 100.0);
    TEST_CHECK(live.soc_temp_c == -1.0 || live.soc_temp_c > -50.0);

    // 4. MetricsAggregator + append_metrics_csv writes header + 2 rows cleanly.
    const fs::path csv_path =
        fs::temp_directory_path() / ("steel_test_metrics_" + std::to_string(::getpid()) + ".csv");
    struct FileCleanup {
        fs::path path;
        ~FileCleanup() {
            std::error_code ec;
            fs::remove(path, ec);
        }
    } cleanup{csv_path};
    std::error_code ec;
    fs::remove(csv_path, ec);

    steel::MetricsAggregator agg(16);
    agg.record_frame(10.0, 2);
    agg.record_frame(20.0, 1);
    bool header_written = false;
    const auto s1 = agg.make_snapshot(live, 1, 2, 3);
    TEST_CHECK(s1.total_frames == 2 && s1.total_defects == 3);
    TEST_CHECK(steel::append_metrics_csv(csv_path.string(), s1, header_written));
    agg.record_frame(30.0, 0);
    const auto s2 = agg.make_snapshot(live, 1, 2, 3);
    TEST_CHECK(steel::append_metrics_csv(csv_path.string(), s2, header_written));

    {
        std::ifstream ifs(csv_path);
        std::string line;
        int line_count = 0;
        while (std::getline(ifs, line)) {
            if (!line.empty()) {
                ++line_count;
            }
        }
        TEST_CHECK(line_count == 3);
    }

    // 5. Pipeline populates percentiles, peak RSS, and emits final metrics CSV row.
    fs::remove(csv_path, ec);
    steel::PipelineConfig cfg;
    cfg.queue_capacity = 4;
    cfg.save_images = false;
    cfg.metrics_interval_ms = 5000;
    cfg.metrics_csv_path = csv_path.string();

    MockDetector det(1, -1);
    SyntheticFrameSource src(10);
    const auto p_stats = steel::run_async_pipeline(det, src, cfg);
    TEST_CHECK(p_stats.processed_frames == 10);
    TEST_CHECK(p_stats.p50_total_ms > 0.0);
    TEST_CHECK(p_stats.p95_total_ms >= p_stats.p50_total_ms);
    TEST_CHECK(p_stats.p99_total_ms >= p_stats.p95_total_ms);
    TEST_CHECK(p_stats.peak_rss_mb > 0.0);
    TEST_CHECK(fs::exists(csv_path) && fs::file_size(csv_path) > 0);
}

void test_protocol_framing_sticky_partial_and_json_bounds() {
    // 1. Sticky multi-frame decode.
    const auto f1 = steel::encode_frame(steel::MsgType::kCmdGetStatus, R"({"cmd_id":1})");
    const auto f2 = steel::encode_frame(steel::MsgType::kCmdTriggerSnapshot, R"({"cmd_id":2})");
    std::vector<uint8_t> combined;
    combined.insert(combined.end(), f1.begin(), f1.end());
    combined.insert(combined.end(), f2.begin(), f2.end());

    steel::FrameDecoder dec;
    dec.feed(combined.data(), combined.size());
    steel::DecodedFrame out;
    TEST_CHECK(dec.next_frame(out) == steel::DecodeStatus::kOk);
    TEST_CHECK(out.type == steel::MsgType::kCmdGetStatus && out.body == R"({"cmd_id":1})");
    TEST_CHECK(dec.next_frame(out) == steel::DecodeStatus::kOk);
    TEST_CHECK(out.type == steel::MsgType::kCmdTriggerSnapshot && out.body == R"({"cmd_id":2})");
    TEST_CHECK(dec.next_frame(out) == steel::DecodeStatus::kIncomplete);

    // 2. Single-byte partial streaming decode.
    dec.reset();
    for (size_t i = 0; i < f1.size(); ++i) {
        dec.feed(&f1[i], 1);
        const auto st = dec.next_frame(out);
        if (i + 1 < f1.size()) {
            TEST_CHECK(st == steel::DecodeStatus::kIncomplete);
        } else {
            TEST_CHECK(st == steel::DecodeStatus::kOk);
            TEST_CHECK(out.body == R"({"cmd_id":1})");
        }
    }

    // 3. Reject oversized payload (> 65536), bad version, and unknown msg_type.
    const uint32_t too_big = static_cast<uint32_t>(steel::kMaxFrameSize + 1);
    const uint8_t hdr_big[6] = {
        static_cast<uint8_t>((too_big >> 24) & 0xFFU),
        static_cast<uint8_t>((too_big >> 16) & 0xFFU),
        static_cast<uint8_t>((too_big >> 8) & 0xFFU),
        static_cast<uint8_t>(too_big & 0xFFU),
        static_cast<uint8_t>(steel::MsgType::kCmdGetStatus),
        steel::kProtocolVersion
    };
    dec.reset();
    dec.feed(hdr_big, sizeof(hdr_big));
    TEST_CHECK(dec.next_frame(out) == steel::DecodeStatus::kPayloadTooLarge);

    const uint8_t hdr_ver[6] = {0, 0, 0, 2, 0x02, 2};
    dec.reset();
    dec.feed(hdr_ver, sizeof(hdr_ver));
    TEST_CHECK(dec.next_frame(out) == steel::DecodeStatus::kUnsupportedVersion);

    const uint8_t hdr_type[6] = {0, 0, 0, 2, 0xFE, steel::kProtocolVersion};
    dec.reset();
    dec.feed(hdr_type, sizeof(hdr_type));
    TEST_CHECK(dec.next_frame(out) == steel::DecodeStatus::kInvalidHeader);

    // 4. Flat JSON strict validation + escaping.
    std::map<std::string, steel::FlatJsonValue> kv;
    std::string err;
    TEST_CHECK(steel::parse_flat_json_object(
        R"({"cmd_id":7,"conf":0.35,"save_images":false,"note":"a\"b\\c"})", kv, err));
    TEST_CHECK(kv.at("cmd_id").int_val == 7);
    TEST_CHECK(std::fabs(kv.at("conf").float_val - 0.35) < 1e-6);
    TEST_CHECK(!kv.at("save_images").bool_val);
    TEST_CHECK(kv.at("note").str_val == "a\"b\\c");

    TEST_CHECK(!steel::parse_flat_json_object(R"({"nested":{"a":1}})", kv, err));
    TEST_CHECK(!steel::parse_flat_json_object(R"({"arr":[1,2]})", kv, err));
    TEST_CHECK(!steel::parse_flat_json_object(R"({"x":NaN})", kv, err));
    TEST_CHECK(!steel::parse_flat_json_object(R"({"x":Inf})", kv, err));
    TEST_CHECK(!steel::parse_flat_json_object(R"({"x":Infinity})", kv, err));
    TEST_CHECK(!steel::parse_flat_json_object(R"({"x":1,"x":2})", kv, err));
    TEST_CHECK(!steel::parse_flat_json_object(R"({"x":1,})", kv, err));
    TEST_CHECK(!steel::parse_flat_json_object(R"({"x":1} trailing)", kv, err));

    steel::DetectionEventPayload ev;
    ev.device_id = "pi\"4\\line\n1";
    ev.frame_id = 3;
    ev.frame_name = "test.jpg";
    ev.defect_count = 1;
    ev.class_counts[0] = 1;
    const std::string ev_json = steel::serialize_detection_event(ev);
    TEST_CHECK(steel::parse_flat_json_object(ev_json, kv, err));
    TEST_CHECK(kv.at("device_id").str_val == "pi\"4\\line\n1");
}

void test_runtime_config_concurrent_rw_and_independent_overrides() {
    steel::RuntimeConfig rc;
    std::string err;
    steel::RuntimeConfigSnapshot eff;

    // Invalid patches rejected atomically without altering existing state.
    steel::RuntimeConfigPatch bad_conf;
    bad_conf.conf = 0.005f;
    bad_conf.save_images = false;
    TEST_CHECK(!rc.apply_patch(bad_conf, err, &eff));
    TEST_CHECK(rc.snapshot().save_images);

    steel::RuntimeConfigPatch bad_iou;
    bad_iou.iou = 0.99f;
    TEST_CHECK(!rc.apply_patch(bad_iou, err));

    steel::RuntimeConfigPatch bad_interval;
    bad_interval.metrics_interval_ms = 200;
    TEST_CHECK(!rc.apply_patch(bad_interval, err));

    // Verify independent iou vs conf vs reset on YoloV5LiteDecoder without mutating cfg.
    steel::YoloV5LiteDecoder decoder(320, 320);
    steel::RawOutput raw;
    raw.shape = {1, 6300, 11};
    raw.data.assign(6300 * 11, 0.0f);
    // Cell (0,0), anchor 0, class 2 (patches, default thresh 0.85): score = 0.70.
    raw.data[4] = 1.0f;
    raw.data[5 + 2] = 0.70f;
    // Cell (0,0), anchor 1, class 0 (crazing, default thresh 0.20): score = 0.30, heavily overlaps anchor 0.
    const size_t row1 = 40 * 40 * 11;
    raw.data[row1 + 0] = 0.5f;
    raw.data[row1 + 1] = 0.5f;
    raw.data[row1 + 2] = 0.5f;
    raw.data[row1 + 3] = 0.5f;
    raw.data[row1 + 4] = 1.0f;
    raw.data[row1 + 5 + 0] = 0.30f;

    steel::LetterBoxInfo lb;
    lb.scale = 1.6f;
    lb.orig_w = 200;
    lb.orig_h = 200;
    lb.target_w = 320;
    lb.target_h = 320;

    steel::DetectorConfig dcfg;
    dcfg.input_w = 320;
    dcfg.input_h = 320;
    dcfg.conf_threshold = 0.25f;
    dcfg.iou_threshold = 0.45f;
    dcfg.class_conf_thresholds = steel::YoloV5LiteDecoder::default_class_thresholds();

    // Default per-class thresholds: patches(0.70 <= 0.85) filtered out, crazing(0.30 > 0.20) kept.
    TEST_CHECK(decoder.decode(raw, lb, dcfg).size() == 1);

    // Override ONLY iou -> must NOT clobber per-class confidence thresholds!
    steel::RuntimeConfigPatch iou_only;
    iou_only.iou = 0.30f;
    TEST_CHECK(rc.apply_patch(iou_only, err, &eff));
    TEST_CHECK(!eff.conf_override.has_value() && eff.iou_override.has_value());
    auto ov = steel::RuntimeConfig::to_decode_override(eff);
    const auto d_iou = decoder.decode(raw, lb, dcfg, &ov);
    TEST_CHECK(d_iou.size() == 1 && d_iou[0].class_id == 0);

    // Override global conf=0.50 -> overrides per-class thresholds (patches 0.70 kept, crazing 0.30 dropped).
    steel::RuntimeConfigPatch conf_patch;
    conf_patch.conf = 0.50f;
    TEST_CHECK(rc.apply_patch(conf_patch, err, &eff));
    ov = steel::RuntimeConfig::to_decode_override(eff);
    const auto d_conf = decoder.decode(raw, lb, dcfg, &ov);
    TEST_CHECK(d_conf.size() == 1 && d_conf[0].class_id == 2);

    // Reset restores startup per-class behavior and leaves dcfg untouched.
    steel::RuntimeConfigPatch reset_patch;
    reset_patch.reset_thresholds = true;
    TEST_CHECK(rc.apply_patch(reset_patch, err, &eff));
    TEST_CHECK(!eff.conf_override.has_value() && !eff.iou_override.has_value());
    ov = steel::RuntimeConfig::to_decode_override(eff);
    const auto d_reset = decoder.decode(raw, lb, dcfg, &ov);
    TEST_CHECK(d_reset.size() == 1 && d_reset[0].class_id == 0);

    // Snapshot atomic one-shot consumption.
    TEST_CHECK(!rc.consume_snapshot_request());
    rc.request_snapshot();
    TEST_CHECK(rc.consume_snapshot_request());
    TEST_CHECK(!rc.consume_snapshot_request());

    // Multi-threaded concurrent read/write stress test (TSan clean).
    std::atomic<bool> done{false};
    std::thread writer([&]() {
        for (int i = 0; i < 200; ++i) {
            steel::RuntimeConfigPatch p;
            if (i % 3 == 0) {
                p.reset_thresholds = true;
            } else {
                p.conf = 0.10f + 0.002f * static_cast<float>(i % 100);
                p.iou = 0.20f + 0.002f * static_cast<float>(i % 100);
                p.save_images = (i % 2 == 0);
            }
            std::string werr;
            (void)rc.apply_patch(p, werr);
            rc.request_snapshot();
        }
        done.store(true, std::memory_order_release);
    });
    std::thread reader1([&]() {
        while (!done.load(std::memory_order_acquire)) {
            const auto snap = rc.snapshot();
            TEST_CHECK(snap.metrics_interval_ms >= 500);
            (void)rc.consume_snapshot_request();
        }
    });
    std::thread reader2([&]() {
        while (!done.load(std::memory_order_acquire)) {
            const auto snap = rc.snapshot();
            TEST_CHECK(snap.metrics_interval_ms >= 500);
        }
    });
    writer.join();
    reader1.join();
    reader2.join();
}

void test_lazy_save_dir_rolling_cap_and_snapshot() {
    namespace fs = std::filesystem;
    const fs::path out_dir =
        fs::temp_directory_path() / ("steel_test_lazy_save_" + std::to_string(::getpid()));
    struct DirCleanup {
        fs::path dir;
        ~DirCleanup() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } cleanup{out_dir};
    std::error_code ec;
    fs::remove_all(out_dir, ec);

    steel::RuntimeConfig rc(steel::RuntimeConfigSnapshot{std::nullopt, std::nullopt, false, 2000});
    steel::PipelineConfig cfg;
    cfg.queue_capacity = 2;
    cfg.save_images = false;
    cfg.is_stream_source = true;
    cfg.save_ring_limit = 3;
    cfg.snapshot_ring_limit = 2;
    cfg.output_dir = out_dir.string();
    cfg.external_runtime_cfg = &rc;

    MockDetector det(15, -1);
    SyntheticFrameSource src(12);

    std::thread controller([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        steel::RuntimeConfigPatch p;
        p.save_images = true;
        std::string err;
        (void)rc.apply_patch(p, err);
        rc.request_snapshot();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        rc.request_snapshot();
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        rc.request_snapshot();
    });

    const auto stats = steel::run_async_pipeline(det, src, cfg);
    controller.join();
    TEST_CHECK(stats.processed_frames == 12);

    int main_jpgs = 0;
    for (const auto& entry : fs::directory_iterator(out_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".jpg") {
            ++main_jpgs;
        }
    }
    TEST_CHECK(main_jpgs >= 1 && main_jpgs <= 3);

    int snap_jpgs = 0;
    const fs::path snap_dir = out_dir / "snapshots";
    TEST_CHECK(fs::is_directory(snap_dir));
    for (const auto& entry : fs::directory_iterator(snap_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".jpg") {
            ++snap_jpgs;
        }
    }
    TEST_CHECK(snap_jpgs >= 1 && snap_jpgs <= 2);
}

void test_telemetry_loopback_register_reconnect_and_cmd_ack() {
    steel::install_signal_handlers();
    SignalResetGuard guard;

    const int listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    TEST_CHECK(listen_fd >= 0);
    struct FdGuard {
        int fd = -1;
        ~FdGuard() {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    } listen_guard{listen_fd};

    int opt = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    TEST_CHECK(::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0);
    TEST_CHECK(::listen(listen_fd, 4) == 0);

    socklen_t alen = sizeof(addr);
    TEST_CHECK(::getsockname(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), &alen) == 0);
    const int port = ntohs(addr.sin_port);

    std::atomic<int> connections{0};
    std::atomic<int> heartbeats{0};
    std::atomic<int> events{0};
    std::atomic<int> acks_ok{0};
    std::atomic<int> acks_fail{0};
    std::atomic<bool> server_stop{false};

    auto send_all = [](int fd, const std::vector<uint8_t>& buf) -> bool {
        size_t off = 0;
        while (off < buf.size()) {
            const ssize_t n = ::send(fd, buf.data() + off, buf.size() - off, MSG_NOSIGNAL);
            if (n > 0) {
                off += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                return false;
            }
        }
        return true;
    };

    std::thread server([&]() {
        auto wait_accept = [&](int timeout_ms) -> int {
            struct pollfd pfd{};
            pfd.fd = listen_fd;
            pfd.events = POLLIN;
            const int rc = ::poll(&pfd, 1, timeout_ms);
            if (rc <= 0) {
                return -1;
            }
            return ::accept(listen_fd, nullptr, nullptr);
        };

        auto pump_conn = [&](int cfd, bool send_cmds, int target_hb) {
            steel::FrameDecoder dec;
            uint8_t buf[2048];
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            bool cmds_sent = false;
            while (!server_stop.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < deadline) {
                struct pollfd pfd{};
                pfd.fd = cfd;
                pfd.events = POLLIN;
                const int rc = ::poll(&pfd, 1, 50);
                if (rc > 0 && (pfd.revents & POLLIN) != 0) {
                    const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
                    if (n <= 0) {
                        break;
                    }
                    dec.feed(buf, static_cast<size_t>(n));
                    steel::DecodedFrame f;
                    while (dec.next_frame(f) == steel::DecodeStatus::kOk) {
                        if (f.type == steel::MsgType::kHeartbeatMetrics) {
                            heartbeats.fetch_add(1, std::memory_order_relaxed);
                            if (send_cmds && !cmds_sent) {
                                cmds_sent = true;
                                (void)send_all(
                                    cfd, steel::encode_frame(
                                             steel::MsgType::kCmdSetConfig,
                                             R"({"cmd_id":1,"conf":0.42,"iou":0.33})"));
                                (void)send_all(
                                    cfd, steel::encode_frame(steel::MsgType::kCmdSetConfig,
                                                             R"({"cmd_id":2,"conf":1.5})"));
                                (void)send_all(
                                    cfd, steel::encode_frame(steel::MsgType::kCmdTriggerSnapshot,
                                                             R"({"cmd_id":3})"));
                                (void)send_all(
                                    cfd, steel::encode_frame(steel::MsgType::kCmdGetStatus,
                                                             R"({"cmd_id":4})"));
                            }
                        } else if (f.type == steel::MsgType::kDetectionEvent) {
                            events.fetch_add(1, std::memory_order_relaxed);
                        } else if (f.type == steel::MsgType::kCmdAck) {
                            std::map<std::string, steel::FlatJsonValue> kv;
                            std::string err;
                            if (steel::parse_flat_json_object(f.body, kv, err) &&
                                kv.count("ok") > 0 && kv.at("ok").bool_val) {
                                acks_ok.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                acks_fail.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                if (send_cmds && acks_ok.load(std::memory_order_relaxed) >= 3 &&
                    acks_fail.load(std::memory_order_relaxed) >= 1 &&
                    events.load(std::memory_order_relaxed) >= 1 &&
                    heartbeats.load(std::memory_order_relaxed) >= target_hb) {
                    break;
                }
                if (!send_cmds && heartbeats.load(std::memory_order_relaxed) >= target_hb) {
                    break;
                }
            }
        };

        const int c1 = wait_accept(3000);
        if (c1 >= 0) {
            connections.fetch_add(1, std::memory_order_relaxed);
            pump_conn(c1, true, 1);
            ::close(c1);  // Abrupt server close -> client must survive (MSG_NOSIGNAL) and reconnect.
        }
        const int c2 = wait_accept(3000);
        if (c2 >= 0) {
            connections.fetch_add(1, std::memory_order_relaxed);
            pump_conn(c2, false, 2);
            ::close(c2);
        }
    });

    steel::RuntimeConfig rc;
    steel::MetricsAggregator agg(64);
    steel::TelemetryConfig tcfg;
    tcfg.host = "127.0.0.1";
    tcfg.port = port;
    tcfg.device_id = "test-pi";
    tcfg.initial_backoff_ms = 150;
    tcfg.max_backoff_ms = 400;

    steel::TelemetryClient client(tcfg, rc, agg,
                                  []() { return std::pair<uint64_t, uint64_t>{0, 0}; });
    client.start();

    steel::DetectionEventPayload ev;
    ev.device_id = "test-pi";
    ev.frame_id = 1;
    ev.frame_name = "f1.jpg";
    ev.defect_count = 2;
    ev.class_counts[0] = 2;
    TEST_CHECK(client.enqueue_event(ev));

    const auto wait_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < wait_end &&
           (connections.load(std::memory_order_relaxed) < 2 ||
            acks_ok.load(std::memory_order_relaxed) < 3 ||
            acks_fail.load(std::memory_order_relaxed) < 1 ||
            events.load(std::memory_order_relaxed) < 1 ||
            heartbeats.load(std::memory_order_relaxed) < 2)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    server_stop.store(true, std::memory_order_release);
    server.join();
    // Stop client during disconnected backoff and verify fast wakeup (< 500 ms).
    const auto t_stop0 = std::chrono::steady_clock::now();
    client.stop();
    const double stop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stop0)
            .count();

    TEST_CHECK(connections.load() == 2);
    TEST_CHECK(heartbeats.load() >= 2);
    TEST_CHECK(events.load() >= 1);
    TEST_CHECK(acks_ok.load() == 3);
    TEST_CHECK(acks_fail.load() == 1);
    TEST_CHECK(stop_ms < 500.0);

    const auto final_cfg = rc.snapshot();
    TEST_CHECK(final_cfg.conf_override.has_value() &&
               std::fabs(*final_cfg.conf_override - 0.42f) < 1e-4f);
    TEST_CHECK(final_cfg.iou_override.has_value() &&
               std::fabs(*final_cfg.iou_override - 0.33f) < 1e-4f);
    TEST_CHECK(rc.consume_snapshot_request());
}

}  // namespace

int main() {
    struct TestCase {
        const char* name;
        void (*fn)();
    };

    const TestCase tests[] = {
        {"test_bounded_queue_fifo_and_block", test_bounded_queue_fifo_and_block},
        {"test_bounded_queue_drop_oldest", test_bounded_queue_drop_oldest},
        {"test_bounded_queue_close_unblocks_waiters", test_bounded_queue_close_unblocks_waiters},
        {"test_letterbox_and_restore_roundtrip", test_letterbox_and_restore_roundtrip},
        {"test_nms_per_class_and_agnostic", test_nms_per_class_and_agnostic},
        {"test_yolov5_lite_decoder_math", test_yolov5_lite_decoder_math},
        {"test_signal_handler_and_eventfd", test_signal_handler_and_eventfd},
        {"test_frame_source_loop_and_max_frames", test_frame_source_loop_and_max_frames},
        {"test_async_pipeline_mock_detector_and_signal_stop",
         test_async_pipeline_mock_detector_and_signal_stop},
        {"test_latency_ring_buffer_percentiles", test_latency_ring_buffer_percentiles},
        {"test_system_sampler_and_metrics_csv", test_system_sampler_and_metrics_csv},
        {"test_protocol_framing_sticky_partial_and_json_bounds",
         test_protocol_framing_sticky_partial_and_json_bounds},
        {"test_runtime_config_concurrent_rw_and_independent_overrides",
         test_runtime_config_concurrent_rw_and_independent_overrides},
        {"test_lazy_save_dir_rolling_cap_and_snapshot",
         test_lazy_save_dir_rolling_cap_and_snapshot},
        {"test_telemetry_loopback_register_reconnect_and_cmd_ack",
         test_telemetry_loopback_register_reconnect_and_cmd_ack},
    };

    const int total = static_cast<int>(sizeof(tests) / sizeof(tests[0]));
    int failed = 0;
    for (const auto& t : tests) {
        try {
            t.fn();
            std::cout << "[PASS] " << t.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cerr << "[FAIL] " << t.name << ": " << e.what() << "\n";
        }
    }

    std::cout << "Summary: " << (total - failed) << "/" << total << " tests passed.\n";
    return failed == 0 ? 0 : 1;
}
