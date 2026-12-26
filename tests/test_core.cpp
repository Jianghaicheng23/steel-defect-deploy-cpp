#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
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
#include "signal_handler.hpp"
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
