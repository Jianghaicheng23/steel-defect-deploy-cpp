#pragma once

#include <chrono>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "types.hpp"

namespace steel {

/**
 * @brief 钢材缺陷检测的策略接口。
 *        将预处理、推理和后处理分离，使多后端切换与三阶段异步流水线解耦
 *        都能复用完全相同的接口约定。
 *
 * 派生类负责实现三个检测阶段及后端信息接口；该类含纯虚函数，不能直接实例化。
 * 构造函数为默认构造，不需要额外参数。析构函数为虚函数，确保通过基类指针销毁
 * 派生对象时能正确调用派生类析构函数。
 *
 * 对象不可拷贝、不可移动：拷贝构造、拷贝赋值、移动构造和移动赋值均被禁用。
 * 例如 `IDetector b(a)`、`b = a`、`IDetector b(std::move(a))` 均不允许；
 * 通常通过 `std::unique_ptr<IDetector>` 持有派生实例并传递/移动智能指针。
 */
class IDetector {
public:
    // 默认构造；IDetector 是抽象接口，实际应构造其具体派生类。
    IDetector() = default;
    virtual ~IDetector() = default;

    // 禁止复制与移动，避免接口对象被意外复制或转移其后端资源状态。
    IDetector(const IDetector&) = delete;
    IDetector& operator=(const IDetector&) = delete;
    IDetector(IDetector&&) = delete;
    IDetector& operator=(IDetector&&) = delete;

    // 将 BGR 图像转换为模型输入数据，并记录还原检测框所需的 letterbox 信息。
    virtual PreprocessedData preprocess(const cv::Mat& bgr_image) const = 0;
    // 使用预处理后的输入张量执行模型推理，返回后处理所需的原始输出。
    virtual RawOutput run_raw(const std::vector<float>& input_blob) = 0;
    // 按 letterbox 信息解码原始输出并完成后处理，返回最终检测结果。
    virtual std::vector<Detection> decode_and_postprocess(const RawOutput& raw,
                                                          const LetterBoxInfo& lb) const = 0;

    // 可选无状态阈值覆盖重载；不修改检测器内部 config_，供热更新安全调用。
    virtual std::vector<Detection> decode_and_postprocess(
        const RawOutput& raw,
        const LetterBoxInfo& lb,
        const DecodeOverride* override_cfg) const {
        (void)override_cfg;
        return decode_and_postprocess(raw, lb);
    }

    // 顺序执行预处理、推理和后处理，并分别记录三个阶段的耗时（毫秒）。
    InferResult infer(const cv::Mat& bgr_image) {
        using Clock = std::chrono::steady_clock;

        InferResult result;
        const auto t0 = Clock::now();
        PreprocessedData prep = preprocess(bgr_image);
        const auto t1 = Clock::now();
        RawOutput raw = run_raw(prep.blob);
        const auto t2 = Clock::now();
        result.detections = decode_and_postprocess(raw, prep.lb_info);
        const auto t3 = Clock::now();

        result.timing.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.timing.infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        result.timing.postprocess_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        return result;
    }

    // 返回当前实现所使用的推理后端名称，并输出模型相关信息。
    virtual std::string backend_name() const = 0;
    virtual void print_model_info() const = 0;
};

}  // namespace steel
