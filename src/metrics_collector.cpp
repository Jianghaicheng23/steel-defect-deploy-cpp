#include "metrics_collector.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;

namespace steel {

LatencyRingBuffer::LatencyRingBuffer(size_t capacity)
    : capacity_(capacity), buffer_(capacity, 0.0), scratch_(capacity, 0.0) {
    if (capacity_ == 0) {
        throw std::invalid_argument("LatencyRingBuffer capacity must be > 0");
    }
}

void LatencyRingBuffer::push(double latency_ms) {
    const double sanitized = (!std::isfinite(latency_ms) || latency_ms < 0.0) ? 0.0 : latency_ms;
    buffer_[head_] = sanitized;
    head_ = (head_ + 1) % capacity_;
    if (count_ < capacity_) {
        ++count_;
    }
}

LatencyPercentiles LatencyRingBuffer::compute_percentiles() const {
    if (count_ == 0) {
        return {};
    }

    std::copy_n(buffer_.begin(), count_, scratch_.begin());

    auto rank_index = [n = count_](double q) -> size_t {
        const size_t r = static_cast<size_t>(std::ceil(q * static_cast<double>(n)));
        return (r == 0) ? 0 : std::min(r - 1, n - 1);
    };

    const size_t idx99 = rank_index(0.99);
    const size_t idx95 = rank_index(0.95);
    const size_t idx50 = rank_index(0.50);

    auto begin = scratch_.begin();
    std::nth_element(begin, begin + static_cast<std::ptrdiff_t>(idx99),
                     begin + static_cast<std::ptrdiff_t>(count_));
    std::nth_element(begin, begin + static_cast<std::ptrdiff_t>(idx95),
                     begin + static_cast<std::ptrdiff_t>(idx99 + 1));
    std::nth_element(begin, begin + static_cast<std::ptrdiff_t>(idx50),
                     begin + static_cast<std::ptrdiff_t>(idx95 + 1));

    LatencyPercentiles p;
    p.p50_ms = scratch_[idx50];
    p.p95_ms = scratch_[idx95];
    p.p99_ms = scratch_[idx99];
    return p;
}

SystemSampler::SystemSampler() {
    const long ps = ::sysconf(_SC_PAGESIZE);
    page_size_ = (ps > 0) ? ps : 4096;
    const long ct = ::sysconf(_SC_CLK_TCK);
    clk_tck_ = (ct > 0) ? ct : 100;
}

bool SystemSampler::parse_proc_stat_first8(const std::string& line,
                                           uint64_t& total_ticks,
                                           uint64_t& idle_ticks) {
    if (line.size() < 4 || line.compare(0, 3, "cpu") != 0 ||
        !std::isspace(static_cast<unsigned char>(line[3]))) {
        return false;
    }

    std::istringstream iss(line.substr(3));
    uint64_t cols[8]{};
    for (int i = 0; i < 8; ++i) {
        if (!(iss >> cols[i])) {
            return false;
        }
    }

    uint64_t sum = 0;
    for (int i = 0; i < 8; ++i) {
        sum += cols[i];
    }
    total_ticks = sum;
    idle_ticks = cols[3] + cols[4];  // idle + iowait
    return true;
}

bool SystemSampler::parse_proc_self_stat_ticks(const std::string& line,
                                               uint64_t& utime_plus_stime) {
    const size_t rparen = line.rfind(')');
    if (rparen == std::string::npos) {
        return false;
    }

    std::istringstream iss(line.substr(rparen + 1));
    std::string skip;
    // Skip field 3 (state) and fields 4..13 (ppid through cmajflt).
    for (int i = 0; i < 11; ++i) {
        if (!(iss >> skip)) {
            return false;
        }
    }

    uint64_t utime = 0;
    uint64_t stime = 0;
    if (!(iss >> utime >> stime)) {
        return false;
    }

    utime_plus_stime = utime + stime;
    return true;
}

SystemSample SystemSampler::sample() {
    using Clock = std::chrono::steady_clock;

    SystemSample out;
    const auto now = Clock::now();

    // 1. RSS from /proc/self/statm (field 2 = resident pages).
    {
        std::ifstream ifs("/proc/self/statm");
        uint64_t size_pages = 0;
        uint64_t rss_pages = 0;
        if (ifs >> size_pages >> rss_pages) {
            out.rss_mb = (static_cast<double>(rss_pages) * static_cast<double>(page_size_)) /
                         (1024.0 * 1024.0);
            peak_rss_mb_ = std::max(peak_rss_mb_, out.rss_mb);
        }
    }
    out.peak_rss_mb = peak_rss_mb_;

    // 2. Process CPU% from /proc/self/stat (fields 14 + 15).
    {
        std::ifstream ifs("/proc/self/stat");
        std::string line;
        uint64_t proc_ticks = 0;
        if (std::getline(ifs, line) && parse_proc_self_stat_ticks(line, proc_ticks)) {
            if (has_proc_baseline_) {
                const double dt_sec = std::chrono::duration<double>(now - prev_sample_tp_).count();
                if (dt_sec > 0.0 && proc_ticks >= prev_proc_ticks_) {
                    const double cpu_sec =
                        static_cast<double>(proc_ticks - prev_proc_ticks_) /
                        static_cast<double>(clk_tck_);
                    out.proc_cpu_pct = (cpu_sec / dt_sec) * 100.0;
                }
            }
            prev_proc_ticks_ = proc_ticks;
            has_proc_baseline_ = true;
        }
    }
    prev_sample_tp_ = now;

    // 3. System CPU% from /proc/stat (first 8 columns only).
    {
        std::ifstream ifs("/proc/stat");
        std::string line;
        uint64_t total_ticks = 0;
        uint64_t idle_ticks = 0;
        if (std::getline(ifs, line) && parse_proc_stat_first8(line, total_ticks, idle_ticks)) {
            if (has_sys_baseline_ && total_ticks >= prev_sys_total_ &&
                idle_ticks >= prev_sys_idle_) {
                const uint64_t d_total = total_ticks - prev_sys_total_;
                const uint64_t d_idle = idle_ticks - prev_sys_idle_;
                if (d_total > 0) {
                    const uint64_t d_busy = (d_total >= d_idle) ? (d_total - d_idle) : 0;
                    const double pct = (static_cast<double>(d_busy) /
                                        static_cast<double>(d_total)) * 100.0;
                    out.sys_cpu_pct = std::clamp(pct, 0.0, 100.0);
                }
            }
            prev_sys_total_ = total_ticks;
            prev_sys_idle_ = idle_ticks;
            has_sys_baseline_ = true;
        }
    }

    // 4. SoC temperature in Celsius (-1.0 when thermal zone is unavailable, e.g. WSL2).
    {
        std::ifstream ifs("/sys/class/thermal/thermal_zone0/temp");
        double milli_c = 0.0;
        if (ifs >> milli_c && std::isfinite(milli_c)) {
            out.soc_temp_c = milli_c / 1000.0;
        } else {
            out.soc_temp_c = -1.0;
        }
    }

    return out;
}

MetricsAggregator::MetricsAggregator(size_t ring_capacity)
    : ring_(ring_capacity), last_snapshot_tp_(std::chrono::steady_clock::now()) {}

void MetricsAggregator::record_frame(double total_frame_ms, int frame_defects) {
    std::lock_guard<std::mutex> lock(mtx_);
    ring_.push(total_frame_ms);
    ++total_frames_;
    if (frame_defects > 0) {
        total_defects_ += static_cast<uint64_t>(frame_defects);
    }
}

MetricsSnapshot MetricsAggregator::make_snapshot(const SystemSample& sys,
                                                 uint64_t dropped_s1,
                                                 uint64_t dropped_s2,
                                                 uint64_t dropped_telemetry) {
    using SteadyClock = std::chrono::steady_clock;
    using SysClock = std::chrono::system_clock;

    MetricsSnapshot snap;
    snap.timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            SysClock::now().time_since_epoch())
                            .count();
    snap.rss_mb = sys.rss_mb;
    snap.peak_rss_mb = sys.peak_rss_mb;
    snap.proc_cpu_pct = sys.proc_cpu_pct;
    snap.sys_cpu_pct = sys.sys_cpu_pct;
    snap.soc_temp_c = sys.soc_temp_c;
    snap.dropped_s1 = dropped_s1;
    snap.dropped_s2 = dropped_s2;
    snap.dropped_telemetry = dropped_telemetry;

    const auto now = SteadyClock::now();
    std::lock_guard<std::mutex> lock(mtx_);
    const double dt_sec = std::chrono::duration<double>(now - last_snapshot_tp_).count();
    if (dt_sec > 0.0 && total_frames_ >= last_snapshot_frames_) {
        snap.window_fps =
            static_cast<double>(total_frames_ - last_snapshot_frames_) / dt_sec;
    }
    last_snapshot_frames_ = total_frames_;
    last_snapshot_tp_ = now;

    const LatencyPercentiles p = ring_.compute_percentiles();
    snap.p50_ms = p.p50_ms;
    snap.p95_ms = p.p95_ms;
    snap.p99_ms = p.p99_ms;
    snap.total_frames = total_frames_;
    snap.total_defects = total_defects_;
    return snap;
}

LatencyPercentiles MetricsAggregator::percentiles() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return ring_.compute_percentiles();
}

uint64_t MetricsAggregator::total_frames() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return total_frames_;
}

uint64_t MetricsAggregator::total_defects() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return total_defects_;
}

void print_metrics_snapshot(const MetricsSnapshot& snap) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "[Metrics] fps=" << snap.window_fps
        << " p50=" << snap.p50_ms << "ms"
        << " p95=" << snap.p95_ms << "ms"
        << " p99=" << snap.p99_ms << "ms"
        << " rss=" << snap.rss_mb << "MB"
        << " peak_rss=" << snap.peak_rss_mb << "MB"
        << " proc_cpu=" << snap.proc_cpu_pct << "%"
        << " sys_cpu=" << snap.sys_cpu_pct << "%"
        << " temp=" << snap.soc_temp_c << "C"
        << " frames=" << snap.total_frames
        << " defects=" << snap.total_defects
        << " drop=" << snap.dropped_s1 << "/" << snap.dropped_s2
        << "/" << snap.dropped_telemetry << "\n";
    std::cout << oss.str();
}

bool append_metrics_csv(const std::string& csv_path,
                        const MetricsSnapshot& snap,
                        bool& header_written) {
    if (csv_path.empty()) {
        return false;
    }

    const fs::path p(csv_path);
    if (p.has_parent_path() && !p.parent_path().empty()) {
        fs::create_directories(p.parent_path());
    }

    const bool need_header = !header_written && (!fs::exists(p) || fs::file_size(p) == 0);
    std::ofstream ofs(csv_path, std::ios::out | std::ios::app);
    if (!ofs.is_open()) {
        return false;
    }

    if (need_header) {
        ofs << "timestamp_ms,window_fps,p50_ms,p95_ms,p99_ms,"
            << "rss_mb,peak_rss_mb,proc_cpu_pct,sys_cpu_pct,soc_temp_c,"
            << "total_frames,total_defects,dropped_s1,dropped_s2,dropped_telemetry\n";
    }
    header_written = true;

    ofs << snap.timestamp_ms << ","
        << std::fixed << std::setprecision(2)
        << snap.window_fps << ","
        << snap.p50_ms << ","
        << snap.p95_ms << ","
        << snap.p99_ms << ","
        << snap.rss_mb << ","
        << snap.peak_rss_mb << ","
        << snap.proc_cpu_pct << ","
        << snap.sys_cpu_pct << ","
        << snap.soc_temp_c << ","
        << snap.total_frames << ","
        << snap.total_defects << ","
        << snap.dropped_s1 << ","
        << snap.dropped_s2 << ","
        << snap.dropped_telemetry << "\n";
    ofs.flush();
    return ofs.good();
}

}  // namespace steel
