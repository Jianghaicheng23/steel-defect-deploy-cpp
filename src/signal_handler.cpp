#include "signal_handler.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <sys/eventfd.h>
#include <unistd.h>

namespace steel {

namespace {

static_assert(std::atomic<int>::is_always_lock_free,
              "std::atomic<int> must be lock-free for async-signal safety");

std::atomic<int> g_stop_requested{0};
std::atomic<int> g_received_signal{0};
// Process-lifetime eventfd created once and intentionally never closed until process exit,
// so concurrent signal delivery can never write to a closed or reused descriptor.
std::atomic<int> g_signal_efd{-1};
std::once_flag g_efd_once;

void ensure_signal_eventfd() noexcept {
    std::call_once(g_efd_once, []() noexcept {
        const int fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        g_signal_efd.store(fd, std::memory_order_release);
    });
}

void write_eventfd_once(int fd) noexcept {
    if (fd < 0) {
        return;
    }
    const uint64_t one = 1;
    const ssize_t rc = ::write(fd, &one, sizeof(one));
    (void)rc;
}

void handle_posix_signal(int signum) noexcept {
    const int saved_errno = errno;
    g_received_signal.store(signum, std::memory_order_relaxed);
    g_stop_requested.store(1, std::memory_order_release);
    // Keep the eventfd readable (do not drain on poll wakeup) for level-triggered notification.
    write_eventfd_once(g_signal_efd.load(std::memory_order_acquire));
    errno = saved_errno;
}

}  // namespace

void install_signal_handlers() {
    ensure_signal_eventfd();

    struct sigaction sa{};
    sa.sa_handler = handle_posix_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;

    if (::sigaction(SIGINT, &sa, nullptr) != 0) {
        throw std::runtime_error("Failed to install SIGINT handler via sigaction");
    }
    if (::sigaction(SIGTERM, &sa, nullptr) != 0) {
        throw std::runtime_error("Failed to install SIGTERM handler via sigaction");
    }
}

bool is_stop_requested() noexcept {
    return g_stop_requested.load(std::memory_order_acquire) != 0;
}

int received_signal() noexcept {
    return g_received_signal.load(std::memory_order_relaxed);
}

int signal_event_fd() noexcept {
    ensure_signal_eventfd();
    return g_signal_efd.load(std::memory_order_acquire);
}

void request_stop_for_test() noexcept {
    ensure_signal_eventfd();
    g_stop_requested.store(1, std::memory_order_release);
    write_eventfd_once(g_signal_efd.load(std::memory_order_acquire));
}

void reset_stop_for_test() noexcept {
    ensure_signal_eventfd();
    const int fd = g_signal_efd.load(std::memory_order_acquire);
    if (fd >= 0) {
        uint64_t val = 0;
        while (::read(fd, &val, sizeof(val)) > 0) {
        }
    }
    g_received_signal.store(0, std::memory_order_relaxed);
    g_stop_requested.store(0, std::memory_order_release);
}

}  // namespace steel
