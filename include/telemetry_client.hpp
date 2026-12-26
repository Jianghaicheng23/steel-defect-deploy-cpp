#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bounded_safe_queue.hpp"
#include "metrics_collector.hpp"
#include "runtime_config.hpp"
#include "telemetry_protocol.hpp"

namespace steel {

struct TelemetryConfig {
    std::string host;
    int port = 0;
    std::string device_id = "rpi4b-line1";
    size_t queue_capacity = 64;
    std::string metrics_csv_path;
    int initial_backoff_ms = 1000;
    int max_backoff_ms = 10000;
    int connect_timeout_ms = 3000;
};

/**
 * @brief Optional 4th thread (t4_telemetry) implementing a non-blocking 3-state TCP client.
 *        Uses global signal_event_fd() for SIGINT/SIGTERM and a dedicated RAII wakeup_fd_
 *        for event enqueue and normal stop(). Owns SystemSampler solely when telemetry is ON.
 */
class TelemetryClient {
public:
    using DropReader = std::function<std::pair<uint64_t, uint64_t>()>;

    TelemetryClient(TelemetryConfig cfg,
                    RuntimeConfig& runtime_cfg,
                    MetricsAggregator& metrics_agg,
                    DropReader drop_reader);
    ~TelemetryClient();

    TelemetryClient(const TelemetryClient&) = delete;
    TelemetryClient& operator=(const TelemetryClient&) = delete;
    TelemetryClient(TelemetryClient&&) = delete;
    TelemetryClient& operator=(TelemetryClient&&) = delete;

    void start();
    void stop();
    bool enqueue_event(DetectionEventPayload ev);

    size_t dropped_count() const;
    double peak_rss_mb() const noexcept { return final_peak_rss_mb_; }

private:
    enum class ConnState { kDisconnected, kConnecting, kConnected };

    void run_loop();
    void signal_wakeup() noexcept;
    void drain_wakeup() noexcept;
    bool should_stop() const noexcept;

    bool begin_connect();
    void poll_connecting();
    void poll_connected();
    void enter_connected();
    void disconnect_with_backoff();

    bool queue_frame(MsgType type, const std::string& body);
    void flush_tx();
    void read_rx();
    void handle_command(MsgType type, const std::string& body);
    void drain_event_queue();
    void maybe_sample_periodic(bool force_send_heartbeat);

    TelemetryConfig cfg_;
    RuntimeConfig& runtime_cfg_;
    MetricsAggregator& metrics_agg_;
    DropReader drop_reader_;

    BoundedSafeQueue<DetectionEventPayload> event_queue_;
    SystemSampler sampler_;
    double final_peak_rss_mb_ = 0.0;
    bool metrics_header_written_ = false;
    std::chrono::steady_clock::time_point last_metrics_tp_{};

    int wakeup_fd_ = -1;
    int sock_fd_ = -1;
    ConnState state_ = ConnState::kDisconnected;
    int current_backoff_ms_ = 1000;
    std::chrono::steady_clock::time_point next_connect_tp_{};
    std::chrono::steady_clock::time_point connect_deadline_{};

    std::vector<uint8_t> tx_buf_;
    size_t tx_offset_ = 0;
    FrameDecoder decoder_;

    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> started_{false};
    std::thread worker_;
};

}  // namespace steel
