#pragma once

namespace steel {

/**
 * @brief Install POSIX sigaction handlers for SIGINT and SIGTERM and initialize
 *        the process-lifetime global signal eventfd.
 */
void install_signal_handlers();

/**
 * @brief Check whether a termination signal (or test stop request) has been received.
 */
bool is_stop_requested() noexcept;

/**
 * @brief Return the signal number captured by the handler, or 0 if none.
 */
int received_signal() noexcept;

/**
 * @brief Return the global level-triggered signal eventfd (never closed by callers).
 *        Returns -1 if eventfd creation failed.
 */
int signal_event_fd() noexcept;

/**
 * @brief Trigger the stop flag and signal eventfd for unit tests.
 */
void request_stop_for_test() noexcept;

/**
 * @brief Clear the stop flag, signal number, and drain the signal eventfd for unit tests.
 */
void reset_stop_for_test() noexcept;

}  // namespace steel
