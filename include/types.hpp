#pragma once

#include <array>
#include <cstdint>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace steel {

inline constexpr int kNumClasses = 6;

inline const std::array<std::string, kNumClasses> kClassNames = {
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
};

inline const std::array<cv::Scalar, kNumClasses> kClassColors = {
    cv::Scalar(0, 255, 0),      // crazing: 绿色；OpenCV 通常按 BGR 顺序填写，三个值分别是蓝、绿、红（范围通常为 0～255）
    cv::Scalar(255, 128, 0),    // inclusion: blue-cyan
    cv::Scalar(0, 0, 255),      // patches: red
    cv::Scalar(0, 220, 255),    // pitted_surface: yellow
    cv::Scalar(255, 0, 255),    // rolled-in_scale: magenta
    cv::Scalar(255, 255, 0)     // scratches: cyan
};

struct Detection {
    float x1 = 0.0f;  // 检测框左上角的 x 坐标
    float y1 = 0.0f;  // 检测框左上角的 y 坐标
    float x2 = 0.0f;  // 检测框右下角的 x 坐标
    float y2 = 0.0f;  // 检测框右下角的 y 坐标
    float score = 0.0f;  // 模型给出的检测置信度
    int class_id = -1;   // 类别索引；-1 表示尚未指定
};

struct LetterBoxInfo {
    float scale = 1.0f;  // 原图缩放到目标尺寸时使用的统一比例
    int pad_x = 0;       // letterbox 后水平方向的填充偏移量（像素）
    int pad_y = 0;       // letterbox 后垂直方向的填充偏移量（像素）
    int orig_w = 0;      // 原图宽度（像素）
    int orig_h = 0;      // 原图高度（像素）
    int target_w = 0;    // 网络输入目标宽度（像素）
    int target_h = 0;    // 网络输入目标高度（像素）
};

// 预处理后的模型输入及其 letterbox 参数，供推理和坐标还原使用。
struct PreprocessedData {
    std::vector<float> blob;  // 按模型要求排列的输入张量数据。
    LetterBoxInfo lb_info;    // 输入图像缩放、填充及原始尺寸信息。
};

// 模型输出的原始张量数据及其维度。
struct RawOutput {
    std::vector<float> data;      // 展平存储的输出数值。
    std::vector<int64_t> shape;  // 张量各维度的大小。
};

// 记录推理各阶段耗时，单位为毫秒。
struct StageTiming {
    double preprocess_ms = 0.0;   // 输入预处理耗时。
    double infer_ms = 0.0;         // 模型推理耗时。
    double postprocess_ms = 0.0;  // 输出后处理耗时。

    // 返回预处理、推理和后处理的总耗时。
    double total_ms() const {
        return preprocess_ms + infer_ms + postprocess_ms;
    }
};

// 一次推理的检测结果及性能统计。
struct InferResult {
    std::vector<Detection> detections;  // 检测到的目标列表。
    StageTiming timing;                 // 各阶段耗时。
};

// 检测器模型、输入处理和后处理的配置。
struct DetectorConfig {
    std::string model_path;       // 模型文件路径。
    int input_w = 640;            // 模型输入宽度。
    int input_h = 640;            // 模型输入高度。
    float conf_threshold = 0.25f; // 默认置信度阈值。
    float iou_threshold = 0.45f;  // NMS 的 IoU 阈值。
    int num_threads = 4;          // 推理使用的线程数。
    bool swap_rb = true;              // true for YOLOv8 (RGB); false for YOLOv5-Lite MNN (BGR)
    bool class_agnostic_nms = false;  // false: per-class NMS; true: global NMS
    std::vector<float> class_conf_thresholds;  // 可选：各类别单独的置信度阈值。
    bool mnn_low_precision = false;            // 是否启用 MNN 低精度推理。
};

// 无状态解码阈值覆盖参数；独立 optional 控制 conf 与 iou，避免误覆盖分类别阈值。
struct DecodeOverride {
    std::optional<float> conf_threshold;
    std::optional<float> iou_threshold;
};

}  // namespace steel
