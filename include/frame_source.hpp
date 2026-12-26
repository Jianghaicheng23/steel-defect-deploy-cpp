#pragma once

#include <filesystem>
#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <vector>

namespace steel {

struct FramePacket {
    int frame_id = 0;       // 帧序号
    std::string name;       // 图片文件名或帧来源标识
    cv::Mat image;          // 帧图像数据
    double read_ms = 0.0;   // 读取耗时（毫秒）
};

// 帧源统一接口：成功读取时填充 out 并返回 true；无可用帧时返回 false。
// 抽象类：包含至少一个纯虚函数即可
// 用于定义帧源的统一接口；派生类实现 next() 后才能实例化。
class IFrameSource {
public:
    virtual ~IFrameSource() = default;
    virtual bool next(FramePacket& out) = 0;
};

// 按路径列表依次读取图片；max_frames 为 0 时不限制读取数量；loop 为 true 时循环回放。
class ImageListSource final : public IFrameSource {
public:
    explicit ImageListSource(std::vector<std::filesystem::path> image_paths,
                             int max_frames = 0,
                             bool loop = false);

    bool next(FramePacket& out) override;

private:
    std::vector<std::filesystem::path> paths_;  // 图片路径列表
    int max_frames_ = 0;                        // 最大输出帧数，0 表示不限制
    bool loop_ = false;                         // 是否在列表结尾后循环回放
    size_t cursor_ = 0;                         // 当前待读取路径的索引
    int emitted_ = 0;                           // 已输出帧数
};

// 从视频文件或摄像头读取帧；max_frames 为 0 时不限制读取数量；视频文件支持 loop 循环回放。
class VideoCaptureSource final : public IFrameSource {
public:
    // explicit 允许直接初始化：VideoCaptureSource video("video.mp4");
    // 禁止隐式转换/拷贝初始化：VideoCaptureSource video = "video.mp4";。
    explicit VideoCaptureSource(const std::string& video_path,
                                int max_frames = 0,
                                bool loop = false);
    // 摄像头构造也一样：VideoCaptureSource camera(0); 允许，VideoCaptureSource camera = 0; 禁止。
    explicit VideoCaptureSource(int camera_index, int max_frames = 0);
    ~VideoCaptureSource() override;

    // 禁止拷贝构造和拷贝赋值，
    // 例如 `VideoCaptureSource b(a);`、`b = a;` 均无法编译。
    VideoCaptureSource(const VideoCaptureSource&) = delete;
    VideoCaptureSource& operator=(const VideoCaptureSource&) = delete;

    bool next(FramePacket& out) override;

private:
    cv::VideoCapture cap_;  // OpenCV 视频/摄像头捕获器
    int max_frames_ = 0;    // 最大输出帧数，0 表示不限制
    bool loop_ = false;     // 视频文件源是否在结尾处回卷
    bool is_file_ = false;  // 是否为视频文件源
    int emitted_ = 0;       // 已输出帧数
};

}  // namespace steel
