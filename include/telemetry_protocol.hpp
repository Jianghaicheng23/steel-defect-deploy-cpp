#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "metrics_collector.hpp"
#include "runtime_config.hpp"
#include "types.hpp"

namespace steel {

inline constexpr uint8_t kProtocolVersion = 1;
inline constexpr size_t kFrameHeaderSize = 6;
inline constexpr size_t kMaxFrameSize = 65536;

enum class MsgType : uint8_t {
    kDetectionEvent = 0x01,
    kHeartbeatMetrics = 0x02,
    kCmdSetConfig = 0x10,
    kCmdTriggerSnapshot = 0x11,
    kCmdGetStatus = 0x12,
    kCmdAck = 0x20
};

bool is_valid_msg_type(uint8_t raw) noexcept;

enum class DecodeStatus {
    kOk,
    kIncomplete,
    kInvalidHeader,
    kPayloadTooLarge,
    kUnsupportedVersion
};

struct DecodedFrame {
    MsgType type = MsgType::kHeartbeatMetrics;
    std::string body;
};

/**
 * @brief Encode a 6-byte big-endian header (uint32 body_len, uint8 msg_type, uint8 version)
 *        followed by UTF-8 flat JSON payload. Throws if body.size() > kMaxFrameSize.
 */
std::vector<uint8_t> encode_frame(MsgType type, const std::string& body);

/**
 * @brief Incremental TCP stream decoder handling sticky packets, partial reads,
 *        unsupported versions, unknown message types, and oversized frames.
 */
class FrameDecoder {
public:
    void feed(const uint8_t* data, size_t len);
    DecodeStatus next_frame(DecodedFrame& out);
    void reset();
    size_t buffered_bytes() const noexcept { return buf_.size() - read_pos_; }

private:
    void compact();

    std::vector<uint8_t> buf_;
    size_t read_pos_ = 0;
};

std::string json_escape(const std::string& input);

struct FlatJsonValue {
    enum class Kind { kNull, kBool, kInt, kFloat, kString };

    Kind kind = Kind::kNull;
    bool bool_val = false;
    int64_t int_val = 0;
    double float_val = 0.0;
    std::string str_val;
};

/**
 * @brief Strict zero-dependency parser for single-level flat JSON objects.
 *        Rejects nested objects/arrays, NaN/Inf, duplicate keys, trailing commas,
 *        unescaped control chars, and trailing garbage.
 */
bool parse_flat_json_object(const std::string& json,
                            std::map<std::string, FlatJsonValue>& out,
                            std::string& out_err);

struct DetectionEventPayload {
    std::string device_id;
    int frame_id = 0;
    std::string frame_name;
    int64_t timestamp_ms = 0;
    double infer_ms = 0.0;
    int defect_count = 0;
    std::array<int, kNumClasses> class_counts{};
};

std::string serialize_detection_event(const DetectionEventPayload& ev);

std::string serialize_heartbeat_metrics(const std::string& device_id,
                                        const MetricsSnapshot& snap,
                                        const RuntimeConfigSnapshot& cfg);

std::string serialize_cmd_ack(const std::string& device_id,
                              uint64_t cmd_id,
                              bool ok,
                              const std::string& msg,
                              const RuntimeConfigSnapshot& cfg);

struct ParsedCommand {
    uint64_t cmd_id = 0;
    RuntimeConfigPatch config_patch;
};

bool parse_command_payload(MsgType type,
                           const std::string& body,
                           ParsedCommand& out,
                           std::string& out_err);

}  // namespace steel
