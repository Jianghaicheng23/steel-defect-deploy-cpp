#include "telemetry_client.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <netdb.h>
#include <poll.h>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include "signal_handler.hpp"

namespace steel {

namespace {

constexpr size_t kMaxTxBufferBytes = 256 * 1024;
constexpr int kPollSliceMs = 200;

int remaining_ms_until(const std::chrono::steady_clock::time_point& target,
                       const std::chrono::steady_clock::time_point& now) {
    if (now >= target) {
        return 0;
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(target - now).count();
    return static_cast<int>(std::clamp<int64_t>(ms, 1, kPollSliceMs));
}

void write_one_eventfd(int fd) noexcept {
    if (fd < 0) {
        return;
    }
    const uint64_t one = 1;
    const ssize_t rc = ::write(fd, &one, sizeof(one));
    (void)rc;
}

void drain_eventfd(int fd) noexcept {
    if (fd < 0) {
        return;
    }
    uint64_t val = 0;
    while (::read(fd, &val, sizeof(val)) > 0) {
    }
}

}  // namespace

TelemetryClient::TelemetryClient(TelemetryConfig cfg,
                                 RuntimeConfig& runtime_cfg,
                                 MetricsAggregator& metrics_agg,
                                 DropReader drop_reader)
    : cfg_(std::move(cfg)),
      runtime_cfg_(runtime_cfg),
      metrics_agg_(metrics_agg),
      drop_reader_(std::move(drop_reader)),
      event_queue_(cfg_.queue_capacity, OverflowPolicy::kDropOldest),
      current_backoff_ms_(std::max(100, cfg_.initial_backoff_ms)) {
    wakeup_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (wakeup_fd_ < 0) {
        throw std::runtime_error("Failed to create TelemetryClient wakeup eventfd");
    }
    if (cfg_.max_backoff_ms < current_backoff_ms_) {
        cfg_.max_backoff_ms = current_backoff_ms_;
    }
}

TelemetryClient::~TelemetryClient() {
    stop();
    if (sock_fd_ >= 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
    if (wakeup_fd_ >= 0) {
        ::close(wakeup_fd_);
        wakeup_fd_ = -1;
    }
}

void TelemetryClient::start() {
    bool expected = false;
    if (!started_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return;
    }
    stop_flag_.store(false, std::memory_order_release);
    (void)sampler_.sample();  // Prime CPU baseline solely owned by t4_telemetry.
    last_metrics_tp_ = std::chrono::steady_clock::now();
    next_connect_tp_ = last_metrics_tp_;
    worker_ = std::thread(&TelemetryClient::run_loop, this);
}

void TelemetryClient::stop() {
    stop_flag_.store(true, std::memory_order_release);
    event_queue_.close();
    signal_wakeup();
    if (worker_.joinable()) {
        worker_.join();
    }
    started_.store(false, std::memory_order_release);
}

bool TelemetryClient::enqueue_event(DetectionEventPayload ev) {
    if (!event_queue_.push(std::move(ev))) {
        return false;
    }
    signal_wakeup();
    return true;
}

size_t TelemetryClient::dropped_count() const {
    return event_queue_.dropped_count();
}

void TelemetryClient::signal_wakeup() noexcept {
    write_one_eventfd(wakeup_fd_);
}

void TelemetryClient::drain_wakeup() noexcept {
    drain_eventfd(wakeup_fd_);
}

bool TelemetryClient::should_stop() const noexcept {
    return stop_flag_.load(std::memory_order_acquire) || steel::is_stop_requested();
}

bool TelemetryClient::queue_frame(MsgType type, const std::string& body) {
    if (state_ != ConnState::kConnected) {
        return false;
    }
    std::vector<uint8_t> frame;
    try {
        frame = encode_frame(type, body);
    } catch (const std::exception& e) {
        std::cerr << "[Telemetry] Failed to encode frame: " << e.what() << "\n";
        return false;
    }

    if (tx_offset_ == tx_buf_.size()) {
        tx_buf_.clear();
        tx_offset_ = 0;
    }
    const size_t pending = tx_buf_.size() - tx_offset_;
    if (pending + frame.size() > kMaxTxBufferBytes) {
        std::cerr << "[Telemetry] TX buffer cap exceeded, reconnecting.\n";
        disconnect_with_backoff();
        return false;
    }
    tx_buf_.insert(tx_buf_.end(), frame.begin(), frame.end());
    return true;
}

void TelemetryClient::drain_event_queue() {
    DetectionEventPayload ev;
    while (state_ == ConnState::kConnected && event_queue_.try_pop(ev)) {
        const std::string body = serialize_detection_event(ev);
        if (!queue_frame(MsgType::kDetectionEvent, body)) {
            break;
        }
    }
}

void TelemetryClient::maybe_sample_periodic(bool force_send_heartbeat) {
    using Clock = std::chrono::steady_clock;

    const auto now = Clock::now();
    const RuntimeConfigSnapshot rcfg = runtime_cfg_.snapshot();
    const bool periodic_due =
        (now - last_metrics_tp_) >= std::chrono::milliseconds(rcfg.metrics_interval_ms);
    if (!periodic_due && !force_send_heartbeat) {
        return;
    }

    const SystemSample sys = sampler_.sample();
    uint64_t d1 = 0;
    uint64_t d2 = 0;
    if (drop_reader_) {
        const auto drops = drop_reader_();
        d1 = drops.first;
        d2 = drops.second;
    }
    const MetricsSnapshot snap =
        metrics_agg_.make_snapshot(sys, d1, d2, event_queue_.dropped_count());

    if (periodic_due) {
        print_metrics_snapshot(snap);
        if (!cfg_.metrics_csv_path.empty()) {
            (void)append_metrics_csv(cfg_.metrics_csv_path, snap, metrics_header_written_);
        }
        last_metrics_tp_ = now;
    }
    if (state_ == ConnState::kConnected && (periodic_due || force_send_heartbeat)) {
        const std::string body = serialize_heartbeat_metrics(cfg_.device_id, snap, rcfg);
        (void)queue_frame(MsgType::kHeartbeatMetrics, body);
    }
}

void TelemetryClient::enter_connected() {
    state_ = ConnState::kConnected;
    current_backoff_ms_ = std::max(100, cfg_.initial_backoff_ms);
    tx_buf_.clear();
    tx_offset_ = 0;
    decoder_.reset();
    // Register device_id immediately upon connection rather than waiting a full heartbeat interval.
    maybe_sample_periodic(true);
    drain_event_queue();
    flush_tx();
}

void TelemetryClient::disconnect_with_backoff() {
    using Clock = std::chrono::steady_clock;

    if (sock_fd_ >= 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
    tx_buf_.clear();
    tx_offset_ = 0;
    decoder_.reset();
    state_ = ConnState::kDisconnected;

    const auto now = Clock::now();
    next_connect_tp_ = now + std::chrono::milliseconds(current_backoff_ms_);
    current_backoff_ms_ = std::min(current_backoff_ms_ * 2, cfg_.max_backoff_ms);
}

bool TelemetryClient::begin_connect() {
    using Clock = std::chrono::steady_clock;

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_NUMERICSERV | AI_NUMERICHOST;

    const std::string port_str = std::to_string(cfg_.port);
    struct addrinfo* res = nullptr;
    int gai = ::getaddrinfo(cfg_.host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0) {
        hints.ai_flags = AI_NUMERICSERV;
        gai = ::getaddrinfo(cfg_.host.c_str(), port_str.c_str(), &hints, &res);
    }
    if (gai != 0 || res == nullptr) {
        disconnect_with_backoff();
        return false;
    }

    int fd = -1;
    int last_errno = 0;
    bool immediate_ok = false;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        fd = ::socket(rp->ai_family, rp->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC,
                      rp->ai_protocol);
        if (fd < 0) {
            last_errno = errno;
            continue;
        }
        const int rc = ::connect(fd, rp->ai_addr, rp->ai_addrlen);
        if (rc == 0) {
            immediate_ok = true;
            break;
        }
        if (errno == EINPROGRESS) {
            break;
        }
        last_errno = errno;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);

    if (fd < 0) {
        (void)last_errno;
        disconnect_with_backoff();
        return false;
    }

    sock_fd_ = fd;
    if (immediate_ok) {
        enter_connected();
        return true;
    }

    state_ = ConnState::kConnecting;
    connect_deadline_ = Clock::now() + std::chrono::milliseconds(cfg_.connect_timeout_ms);
    return true;
}

void TelemetryClient::poll_connecting() {
    using Clock = std::chrono::steady_clock;

    const auto now = Clock::now();
    if (now >= connect_deadline_) {
        disconnect_with_backoff();
        return;
    }

    struct pollfd pfds[3]{};
    nfds_t nfds = 0;
    pfds[nfds].fd = sock_fd_;
    pfds[nfds].events = POLLOUT;
    ++nfds;
    const nfds_t idx_sig = nfds;
    const int sig_fd = steel::signal_event_fd();
    if (sig_fd >= 0) {
        pfds[nfds].fd = sig_fd;
        pfds[nfds].events = POLLIN;
        ++nfds;
    }
    const nfds_t idx_wake = nfds;
    pfds[nfds].fd = wakeup_fd_;
    pfds[nfds].events = POLLIN;
    ++nfds;

    const int timeout_ms = remaining_ms_until(connect_deadline_, now);
    const int rc = ::poll(pfds, nfds, timeout_ms);
    if (rc < 0) {
        if (errno == EINTR) {
            return;
        }
        disconnect_with_backoff();
        return;
    }

    if (sig_fd >= 0 && (pfds[idx_sig].revents & POLLIN) != 0) {
        // Do not drain global signal_eventfd (level-triggered).
        return;
    }
    if ((pfds[idx_wake].revents & POLLIN) != 0) {
        drain_wakeup();
    }
    if (should_stop()) {
        return;
    }

    if ((pfds[0].revents & (POLLOUT | POLLERR | POLLHUP | POLLNVAL)) != 0) {
        int so_err = 0;
        socklen_t len = sizeof(so_err);
        if (::getsockopt(sock_fd_, SOL_SOCKET, SO_ERROR, &so_err, &len) != 0 || so_err != 0) {
            disconnect_with_backoff();
            return;
        }
        enter_connected();
    }
}

void TelemetryClient::flush_tx() {
    while (state_ == ConnState::kConnected && tx_offset_ < tx_buf_.size()) {
        const size_t remaining = tx_buf_.size() - tx_offset_;
        const ssize_t sent =
            ::send(sock_fd_, tx_buf_.data() + tx_offset_, remaining, MSG_NOSIGNAL);
        if (sent > 0) {
            tx_offset_ += static_cast<size_t>(sent);
            continue;
        }
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
        }
        disconnect_with_backoff();
        return;
    }
    if (tx_offset_ == tx_buf_.size()) {
        tx_buf_.clear();
        tx_offset_ = 0;
    } else if (tx_offset_ >= 8192 && tx_offset_ * 2 >= tx_buf_.size()) {
        tx_buf_.erase(tx_buf_.begin(), tx_buf_.begin() + static_cast<std::ptrdiff_t>(tx_offset_));
        tx_offset_ = 0;
    }
}

void TelemetryClient::handle_command(MsgType type, const std::string& body) {
    ParsedCommand cmd;
    std::string err;
    if (!parse_command_payload(type, body, cmd, err)) {
        const RuntimeConfigSnapshot rcfg = runtime_cfg_.snapshot();
        (void)queue_frame(MsgType::kCmdAck,
                          serialize_cmd_ack(cfg_.device_id, cmd.cmd_id, false, err, rcfg));
        return;
    }

    if (type == MsgType::kCmdSetConfig) {
        RuntimeConfigSnapshot effective;
        const bool ok = runtime_cfg_.apply_patch(cmd.config_patch, err, &effective);
        if (!ok) {
            effective = runtime_cfg_.snapshot();
        }
        const std::string ack_msg = ok ? "config applied" : err;
        (void)queue_frame(MsgType::kCmdAck,
                          serialize_cmd_ack(cfg_.device_id, cmd.cmd_id, ok, ack_msg, effective));
        return;
    }

    if (type == MsgType::kCmdTriggerSnapshot) {
        runtime_cfg_.request_snapshot();
        const RuntimeConfigSnapshot rcfg = runtime_cfg_.snapshot();
        (void)queue_frame(
            MsgType::kCmdAck,
            serialize_cmd_ack(cfg_.device_id, cmd.cmd_id, true, "snapshot scheduled", rcfg));
        return;
    }

    if (type == MsgType::kCmdGetStatus) {
        const RuntimeConfigSnapshot rcfg = runtime_cfg_.snapshot();
        maybe_sample_periodic(true);
        (void)queue_frame(
            MsgType::kCmdAck,
            serialize_cmd_ack(cfg_.device_id, cmd.cmd_id, true, "status sent", rcfg));
        return;
    }
}

void TelemetryClient::read_rx() {
    uint8_t buf[4096];
    while (state_ == ConnState::kConnected) {
        const ssize_t n = ::recv(sock_fd_, buf, sizeof(buf), 0);
        if (n > 0) {
            decoder_.feed(buf, static_cast<size_t>(n));
            DecodedFrame frame;
            while (state_ == ConnState::kConnected) {
                const DecodeStatus st = decoder_.next_frame(frame);
                if (st == DecodeStatus::kIncomplete) {
                    break;
                }
                if (st != DecodeStatus::kOk) {
                    std::cerr << "[Telemetry] Invalid incoming frame, reconnecting.\n";
                    disconnect_with_backoff();
                    return;
                }
                handle_command(frame.type, frame.body);
            }
            continue;
        }
        if (n == 0) {
            disconnect_with_backoff();
            return;
        }
        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            break;
        }
        disconnect_with_backoff();
        return;
    }
}

void TelemetryClient::poll_connected() {
    drain_event_queue();
    if (state_ != ConnState::kConnected) {
        return;
    }

    struct pollfd pfds[3]{};
    nfds_t nfds = 0;
    const bool has_tx = tx_offset_ < tx_buf_.size();
    pfds[nfds].fd = sock_fd_;
    pfds[nfds].events = static_cast<short>(POLLIN | (has_tx ? POLLOUT : 0));
    ++nfds;
    const nfds_t idx_sig = nfds;
    const int sig_fd = steel::signal_event_fd();
    if (sig_fd >= 0) {
        pfds[nfds].fd = sig_fd;
        pfds[nfds].events = POLLIN;
        ++nfds;
    }
    const nfds_t idx_wake = nfds;
    pfds[nfds].fd = wakeup_fd_;
    pfds[nfds].events = POLLIN;
    ++nfds;

    const int rc = ::poll(pfds, nfds, kPollSliceMs);
    if (rc < 0) {
        if (errno == EINTR) {
            return;
        }
        disconnect_with_backoff();
        return;
    }

    if (sig_fd >= 0 && (pfds[idx_sig].revents & POLLIN) != 0) {
        // Keep global signal_eventfd readable.
        return;
    }
    if ((pfds[idx_wake].revents & POLLIN) != 0) {
        drain_wakeup();
    }
    if (should_stop()) {
        return;
    }

    const short rev = pfds[0].revents;
    if ((rev & (POLLERR | POLLNVAL)) != 0) {
        disconnect_with_backoff();
        return;
    }
    if ((rev & POLLIN) != 0) {
        read_rx();
    }
    if (state_ == ConnState::kConnected && (rev & POLLHUP) != 0) {
        disconnect_with_backoff();
        return;
    }
    if (state_ == ConnState::kConnected) {
        drain_event_queue();
        maybe_sample_periodic(false);
        flush_tx();
    }
}

void TelemetryClient::run_loop() {
    using Clock = std::chrono::steady_clock;

    while (!should_stop()) {
        maybe_sample_periodic(false);

        if (state_ == ConnState::kDisconnected) {
            const auto now = Clock::now();
            if (now >= next_connect_tp_) {
                (void)begin_connect();
                continue;
            }
            struct pollfd pfds[2]{};
            nfds_t nfds = 0;
            const nfds_t idx_sig = nfds;
            const int sig_fd = steel::signal_event_fd();
            if (sig_fd >= 0) {
                pfds[nfds].fd = sig_fd;
                pfds[nfds].events = POLLIN;
                ++nfds;
            }
            const nfds_t idx_wake = nfds;
            pfds[nfds].fd = wakeup_fd_;
            pfds[nfds].events = POLLIN;
            ++nfds;

            const int wait_ms = remaining_ms_until(next_connect_tp_, now);
            const int rc = ::poll(pfds, nfds, wait_ms);
            if (rc > 0 && (pfds[idx_wake].revents & POLLIN) != 0) {
                drain_wakeup();
            }
            if (rc > 0 && sig_fd >= 0 && (pfds[idx_sig].revents & POLLIN) != 0) {
                break;
            }
        } else if (state_ == ConnState::kConnecting) {
            poll_connecting();
        } else {
            poll_connected();
        }
    }

    if (sock_fd_ >= 0) {
        ::close(sock_fd_);
        sock_fd_ = -1;
    }
    (void)sampler_.sample();
    final_peak_rss_mb_ = sampler_.peak_rss_mb();
}

}  // namespace steel
