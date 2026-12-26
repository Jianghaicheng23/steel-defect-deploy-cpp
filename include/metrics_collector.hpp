#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace steel {

struct LatencyPercentiles {
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
};

/**
 * @brief Fixed-capacity ring buffer for frame latency percentiles (zero growth).
 */
class LatencyRingBuffer {
public:
    explicit LatencyRingBuffer(size_t capacity = 512);

    void push(double latency_ms);
    LatencyPercentiles compute_percentiles() const;

    size_t size() const noexcept { return count_; }
    size_t capacity() const noexcept { return capacity_; }

private:
    size_t capacity_ = 512;
    size_t head_ = 0;
    size_t count_ = 0;
    std::vector<double> buffer_;
    mutable std::vector<double> scratch_;
};

struct SystemSample {
    double rss_mb = 0.0;
    double peak_rss_mb = 0.0;
    double proc_cpu_pct = 0.0;
    double sys_cpu_pct = 0.0;
    double soc_temp_c = -1.0;
};

/**
 * @brief Low-frequency Linux /proc and thermal zone sampler.
 *        Single-owner per pipeline run: callers must not invoke sample() concurrently.
 */
class SystemSampler {
public:
    SystemSampler();

    SystemSample sample();
    double peak_rss_mb() const noexcept { return peak_rss_mb_; }

    /**
     * @brief Parse the aggregate "cpu ..." line from /proc/stat using ONLY the first 8 columns
     *        (user, nice, system, idle, iowait, irq, softirq, steal) to avoid double-counting guest.
     */
    static bool parse_proc_stat_first8(const std::string& line,
                                       uint64_t& total_ticks,
                                       uint64_t& idle_ticks);

    /**
     * @brief Parse utime + stime (fields 14 and 15) from /proc/self/stat, handling spaces and
     *        parentheses inside the process comm field.
     */
    static bool parse_proc_self_stat_ticks(const std::string& line,
                                           uint64_t& utime_plus_stime);

private:
    long page_size_ = 4096;
    long clk_tck_ = 100;
    double peak_rss_mb_ = 0.0;

    bool has_proc_baseline_ = false;
    uint64_t prev_proc_ticks_ = 0;
    std::chrono::steady_clock::time_point prev_sample_tp_{};

    bool has_sys_baseline_ = false;
    uint64_t prev_sys_total_ = 0;
    uint64_t prev_sys_idle_ = 0;
};

struct MetricsSnapshot {
    int64_t timestamp_ms = 0;
    double window_fps = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double rss_mb = 0.0;
    double peak_rss_mb = 0.0;
    double proc_cpu_pct = 0.0;
    double sys_cpu_pct = 0.0;
    double soc_temp_c = -1.0;
    uint64_t total_frames = 0;
    uint64_t total_defects = 0;
    uint64_t dropped_s1 = 0;
    uint64_t dropped_s2 = 0;
    uint64_t dropped_telemetry = 0;
};

/**
 * @brief Thread-safe aggregator combining frame latency ring buffer and cumulative counters.
 */
class MetricsAggregator {
public:
    explicit MetricsAggregator(size_t ring_capacity = 512);

    void record_frame(double total_frame_ms, int frame_defects);

    MetricsSnapshot make_snapshot(const SystemSample& sys,
                                  uint64_t dropped_s1,
                                  uint64_t dropped_s2,
                                  uint64_t dropped_telemetry);

    LatencyPercentiles percentiles() const;
    uint64_t total_frames() const;
    uint64_t total_defects() const;

private:
    mutable std::mutex mtx_;
    LatencyRingBuffer ring_;
    uint64_t total_frames_ = 0;
    uint64_t total_defects_ = 0;
    uint64_t last_snapshot_frames_ = 0;
    std::chrono::steady_clock::time_point last_snapshot_tp_{};
};

void print_metrics_snapshot(const MetricsSnapshot& snap);

bool append_metrics_csv(const std::string& csv_path,
                        const MetricsSnapshot& snap,
                        bool& header_written);

}  // namespace steel
