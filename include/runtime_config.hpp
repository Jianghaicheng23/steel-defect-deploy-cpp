#pragma once

#include <atomic>
#include <cmath>
#include <mutex>
#include <optional>
#include <string>

#include "types.hpp"

namespace steel {

inline constexpr float kMinConfThreshold = 0.01f;
inline constexpr float kMaxConfThreshold = 0.99f;
inline constexpr float kMinIouThreshold = 0.05f;
inline constexpr float kMaxIouThreshold = 0.95f;
inline constexpr int kMinMetricsIntervalMs = 500;

struct RuntimeConfigSnapshot {
    std::optional<float> conf_override;
    std::optional<float> iou_override;
    bool save_images = true;
    int metrics_interval_ms = 2000;
};

struct RuntimeConfigPatch {
    std::optional<float> conf;
    std::optional<float> iou;
    bool reset_thresholds = false;
    std::optional<bool> save_images;
    std::optional<int> metrics_interval_ms;

    bool has_any_change() const noexcept {
        return conf.has_value() || iou.has_value() || reset_thresholds ||
               save_images.has_value() || metrics_interval_ms.has_value();
    }
};

/**
 * @brief Thread-safe hot-reload configuration store.
 *        Uses independent optional overrides for global conf and iou, plus reset_thresholds
 *        to restore startup per-class thresholds. Intentionally omits per-class updates.
 */
class RuntimeConfig {
public:
    explicit RuntimeConfig(RuntimeConfigSnapshot initial = {}) : state_(initial) {
        if (state_.metrics_interval_ms < kMinMetricsIntervalMs) {
            state_.metrics_interval_ms = kMinMetricsIntervalMs;
        }
    }

    RuntimeConfig(const RuntimeConfig&) = delete;
    RuntimeConfig& operator=(const RuntimeConfig&) = delete;
    RuntimeConfig(RuntimeConfig&&) = delete;
    RuntimeConfig& operator=(RuntimeConfig&&) = delete;

    RuntimeConfigSnapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return state_;
    }

    bool apply_patch(const RuntimeConfigPatch& patch,
                     std::string& out_err,
                     RuntimeConfigSnapshot* out_effective = nullptr) {
        if (!patch.has_any_change()) {
            out_err = "config patch is empty";
            return false;
        }
        if (patch.conf.has_value()) {
            const float c = *patch.conf;
            if (!std::isfinite(c) || c < kMinConfThreshold || c > kMaxConfThreshold) {
                out_err = "conf must be finite and in [0.01, 0.99]";
                return false;
            }
        }
        if (patch.iou.has_value()) {
            const float iou = *patch.iou;
            if (!std::isfinite(iou) || iou < kMinIouThreshold || iou > kMaxIouThreshold) {
                out_err = "iou must be finite and in [0.05, 0.95]";
                return false;
            }
        }
        if (patch.metrics_interval_ms.has_value() &&
            *patch.metrics_interval_ms < kMinMetricsIntervalMs) {
            out_err = "metrics_interval_ms must be >= 500";
            return false;
        }

        std::lock_guard<std::mutex> lock(mtx_);
        if (patch.reset_thresholds) {
            state_.conf_override.reset();
            state_.iou_override.reset();
        }
        if (patch.conf.has_value()) {
            state_.conf_override = *patch.conf;
        }
        if (patch.iou.has_value()) {
            state_.iou_override = *patch.iou;
        }
        if (patch.save_images.has_value()) {
            state_.save_images = *patch.save_images;
        }
        if (patch.metrics_interval_ms.has_value()) {
            state_.metrics_interval_ms = *patch.metrics_interval_ms;
        }
        if (out_effective != nullptr) {
            *out_effective = state_;
        }
        out_err.clear();
        return true;
    }

    void request_snapshot() noexcept {
        snapshot_requested_.store(true, std::memory_order_release);
    }

    bool consume_snapshot_request() noexcept {
        return snapshot_requested_.exchange(false, std::memory_order_acq_rel);
    }

    static DecodeOverride to_decode_override(const RuntimeConfigSnapshot& snap) noexcept {
        DecodeOverride ov;
        ov.conf_threshold = snap.conf_override;
        ov.iou_threshold = snap.iou_override;
        return ov;
    }

private:
    mutable std::mutex mtx_;
    RuntimeConfigSnapshot state_;
    std::atomic<bool> snapshot_requested_{false};
};

}  // namespace steel
