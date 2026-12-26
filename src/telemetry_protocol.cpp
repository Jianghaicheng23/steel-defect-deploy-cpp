#include "telemetry_protocol.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace steel {

namespace {

double sanitize_finite(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

void write_optional_float(std::ostringstream& oss, const std::optional<float>& opt) {
    if (opt.has_value() && std::isfinite(*opt)) {
        oss << static_cast<double>(*opt);
    } else {
        oss << "null";
    }
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class FlatJsonParser {
public:
    explicit FlatJsonParser(const std::string& input) : s_(input) {}

    bool parse_object(std::map<std::string, FlatJsonValue>& out, std::string& err) {
        out.clear();
        skip_ws();
        if (!consume('{')) {
            err = "expected '{' at start of JSON object";
            return false;
        }
        skip_ws();
        if (consume('}')) {
            skip_ws();
            if (pos_ != s_.size()) {
                err = "unexpected trailing characters after '}'";
                return false;
            }
            return true;
        }

        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) {
                return false;
            }
            skip_ws();
            if (!consume(':')) {
                err = "expected ':' after JSON key";
                return false;
            }
            skip_ws();
            FlatJsonValue val;
            if (!parse_scalar(val, err)) {
                return false;
            }
            if (out.find(key) != out.end()) {
                err = "duplicate JSON key: " + key;
                return false;
            }
            out.emplace(std::move(key), std::move(val));

            skip_ws();
            if (consume(',')) {
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] == '}') {
                    err = "trailing comma in JSON object";
                    return false;
                }
                continue;
            }
            if (consume('}')) {
                break;
            }
            err = "expected ',' or '}' in JSON object";
            return false;
        }

        skip_ws();
        if (pos_ != s_.size()) {
            err = "unexpected trailing characters after '}'";
            return false;
        }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool consume(char ch) {
        if (pos_ < s_.size() && s_[pos_] == ch) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool match_literal(const char* lit, size_t len) {
        if (pos_ + len > s_.size()) {
            return false;
        }
        if (s_.compare(pos_, len, lit) != 0) {
            return false;
        }
        pos_ += len;
        return true;
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > s_.size()) {
            return false;
        }
        uint32_t val = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            val <<= 4;
            if (c >= '0' && c <= '9') {
                val |= static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                val |= static_cast<uint32_t>(10 + c - 'a');
            } else if (c >= 'A' && c <= 'F') {
                val |= static_cast<uint32_t>(10 + c - 'A');
            } else {
                return false;
            }
        }
        out = val;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        out.clear();
        if (!consume('"')) {
            err = "expected '\"' for JSON string";
            return false;
        }
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20) {
                err = "unescaped control character in JSON string";
                return false;
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= s_.size()) {
                err = "unterminated escape sequence in JSON string";
                return false;
            }
            const char esc = s_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp)) {
                        err = "invalid \\uXXXX escape in JSON string";
                        return false;
                    }
                    if (cp >= 0xD800 && cp <= 0xDFFF) {
                        err = "surrogate pairs are not supported in flat JSON payload";
                        return false;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    err = "invalid escape character in JSON string";
                    return false;
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(FlatJsonValue& out, std::string& err) {
        const size_t start = pos_;
        if (pos_ < s_.size() && s_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "invalid JSON number";
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "leading zero not allowed in JSON number";
                return false;
            }
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }

        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "missing fractional digits in JSON number";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "missing exponent digits in JSON number";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                ++pos_;
            }
        }

        const char* begin = s_.data() + start;
        const char* end = s_.data() + pos_;
        if (!is_float) {
            int64_t iv = 0;
            const auto res = std::from_chars(begin, end, iv);
            if (res.ec != std::errc{} || res.ptr != end) {
                err = "JSON integer out of range";
                return false;
            }
            out.kind = FlatJsonValue::Kind::kInt;
            out.int_val = iv;
            return true;
        }

        const std::string token(begin, end);
        size_t consumed = 0;
        double dv = 0.0;
        try {
            dv = std::stod(token, &consumed);
        } catch (...) {
            err = "JSON float parse error";
            return false;
        }
        if (consumed != token.size() || !std::isfinite(dv)) {
            err = "non-finite or invalid JSON float";
            return false;
        }
        out.kind = FlatJsonValue::Kind::kFloat;
        out.float_val = dv;
        return true;
    }

    bool parse_scalar(FlatJsonValue& out, std::string& err) {
        if (pos_ >= s_.size()) {
            err = "unexpected end of JSON value";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{' || c == '[') {
            err = "nested objects and arrays are rejected in flat JSON";
            return false;
        }
        if (c == '"') {
            out.kind = FlatJsonValue::Kind::kString;
            return parse_string(out.str_val, err);
        }
        if (c == 't') {
            if (match_literal("true", 4)) {
                out.kind = FlatJsonValue::Kind::kBool;
                out.bool_val = true;
                return true;
            }
            err = "invalid literal in JSON";
            return false;
        }
        if (c == 'f') {
            if (match_literal("false", 5)) {
                out.kind = FlatJsonValue::Kind::kBool;
                out.bool_val = false;
                return true;
            }
            err = "invalid literal in JSON";
            return false;
        }
        if (c == 'n') {
            if (match_literal("null", 4)) {
                out.kind = FlatJsonValue::Kind::kNull;
                return true;
            }
            err = "invalid literal in JSON (NaN rejected)";
            return false;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number(out, err);
        }
        err = "unexpected token in JSON value";
        return false;
    }

    const std::string& s_;
    size_t pos_ = 0;
};

}  // namespace

bool is_valid_msg_type(uint8_t raw) noexcept {
    switch (static_cast<MsgType>(raw)) {
        case MsgType::kDetectionEvent:
        case MsgType::kHeartbeatMetrics:
        case MsgType::kCmdSetConfig:
        case MsgType::kCmdTriggerSnapshot:
        case MsgType::kCmdGetStatus:
        case MsgType::kCmdAck:
            return true;
        default:
            return false;
    }
}

std::vector<uint8_t> encode_frame(MsgType type, const std::string& body) {
    if (body.size() > kMaxFrameSize) {
        throw std::invalid_argument("Protocol frame payload exceeds kMaxFrameSize (65536)");
    }

    const uint32_t body_len = static_cast<uint32_t>(body.size());
    std::vector<uint8_t> frame;
    frame.reserve(kFrameHeaderSize + body.size());
    frame.push_back(static_cast<uint8_t>((body_len >> 24) & 0xFFU));
    frame.push_back(static_cast<uint8_t>((body_len >> 16) & 0xFFU));
    frame.push_back(static_cast<uint8_t>((body_len >> 8) & 0xFFU));
    frame.push_back(static_cast<uint8_t>(body_len & 0xFFU));
    frame.push_back(static_cast<uint8_t>(type));
    frame.push_back(kProtocolVersion);
    frame.insert(frame.end(), body.begin(), body.end());
    return frame;
}

void FrameDecoder::feed(const uint8_t* data, size_t len) {
    if (data == nullptr || len == 0) {
        return;
    }
    if (read_pos_ == buf_.size()) {
        buf_.clear();
        read_pos_ = 0;
    }
    buf_.insert(buf_.end(), data, data + len);
}

void FrameDecoder::compact() {
    if (read_pos_ == 0) {
        return;
    }
    if (read_pos_ == buf_.size()) {
        buf_.clear();
        read_pos_ = 0;
    } else if (read_pos_ >= 4096 && read_pos_ * 2 >= buf_.size()) {
        buf_.erase(buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(read_pos_));
        read_pos_ = 0;
    }
}

DecodeStatus FrameDecoder::next_frame(DecodedFrame& out) {
    const size_t avail = buf_.size() - read_pos_;
    if (avail < kFrameHeaderSize) {
        return DecodeStatus::kIncomplete;
    }

    const uint8_t* h = buf_.data() + read_pos_;
    const uint32_t body_len = (static_cast<uint32_t>(h[0]) << 24) |
                              (static_cast<uint32_t>(h[1]) << 16) |
                              (static_cast<uint32_t>(h[2]) << 8) |
                              static_cast<uint32_t>(h[3]);
    const uint8_t raw_type = h[4];
    const uint8_t version = h[5];

    if (version != kProtocolVersion) {
        return DecodeStatus::kUnsupportedVersion;
    }
    if (!is_valid_msg_type(raw_type)) {
        return DecodeStatus::kInvalidHeader;
    }
    if (body_len > kMaxFrameSize) {
        return DecodeStatus::kPayloadTooLarge;
    }
    if (avail < kFrameHeaderSize + body_len) {
        return DecodeStatus::kIncomplete;
    }

    out.type = static_cast<MsgType>(raw_type);
    const char* body_ptr = reinterpret_cast<const char*>(h + kFrameHeaderSize);
    out.body.assign(body_ptr, body_len);
    read_pos_ += kFrameHeaderSize + body_len;
    compact();
    return DecodeStatus::kOk;
}

void FrameDecoder::reset() {
    buf_.clear();
    read_pos_ = 0;
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (unsigned char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

bool parse_flat_json_object(const std::string& json,
                            std::map<std::string, FlatJsonValue>& out,
                            std::string& out_err) {
    FlatJsonParser parser(json);
    return parser.parse_object(out, out_err);
}

std::string serialize_detection_event(const DetectionEventPayload& ev) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "{\"device_id\":\"" << json_escape(ev.device_id) << "\""
        << ",\"frame_id\":" << ev.frame_id
        << ",\"frame_name\":\"" << json_escape(ev.frame_name) << "\""
        << ",\"ts_ms\":" << ev.timestamp_ms
        << ",\"infer_ms\":" << sanitize_finite(ev.infer_ms)
        << ",\"defect_count\":" << ev.defect_count;
    for (int c = 0; c < kNumClasses; ++c) {
        oss << ",\"" << kClassNames[c] << "\":" << ev.class_counts[c];
    }
    oss << "}";
    return oss.str();
}

std::string serialize_heartbeat_metrics(const std::string& device_id,
                                        const MetricsSnapshot& snap,
                                        const RuntimeConfigSnapshot& cfg) {
    const uint64_t dropped_total = snap.dropped_s1 + snap.dropped_s2 + snap.dropped_telemetry;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "{\"device_id\":\"" << json_escape(device_id) << "\""
        << ",\"ts_ms\":" << snap.timestamp_ms
        << ",\"fps\":" << sanitize_finite(snap.window_fps)
        << ",\"p50_ms\":" << sanitize_finite(snap.p50_ms)
        << ",\"p95_ms\":" << sanitize_finite(snap.p95_ms)
        << ",\"p99_ms\":" << sanitize_finite(snap.p99_ms)
        << ",\"rss_mb\":" << sanitize_finite(snap.rss_mb)
        << ",\"peak_rss_mb\":" << sanitize_finite(snap.peak_rss_mb)
        << ",\"proc_cpu_pct\":" << sanitize_finite(snap.proc_cpu_pct)
        << ",\"sys_cpu_pct\":" << sanitize_finite(snap.sys_cpu_pct)
        << ",\"soc_temp_c\":" << sanitize_finite(snap.soc_temp_c)
        << ",\"total_frames\":" << snap.total_frames
        << ",\"total_defects\":" << snap.total_defects
        << ",\"dropped_s1\":" << snap.dropped_s1
        << ",\"dropped_s2\":" << snap.dropped_s2
        << ",\"dropped_telemetry\":" << snap.dropped_telemetry
        << ",\"dropped_total\":" << dropped_total
        << ",\"conf_override\":";
    write_optional_float(oss, cfg.conf_override);
    oss << ",\"iou_override\":";
    write_optional_float(oss, cfg.iou_override);
    oss << ",\"save_images\":" << (cfg.save_images ? "true" : "false")
        << ",\"metrics_interval_ms\":" << cfg.metrics_interval_ms
        << "}";
    return oss.str();
}

std::string serialize_cmd_ack(const std::string& device_id,
                              uint64_t cmd_id,
                              bool ok,
                              const std::string& msg,
                              const RuntimeConfigSnapshot& cfg) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2)
        << "{\"device_id\":\"" << json_escape(device_id) << "\""
        << ",\"cmd_id\":" << cmd_id
        << ",\"ok\":" << (ok ? "true" : "false")
        << ",\"msg\":\"" << json_escape(msg) << "\""
        << ",\"conf_override\":";
    write_optional_float(oss, cfg.conf_override);
    oss << ",\"iou_override\":";
    write_optional_float(oss, cfg.iou_override);
    oss << ",\"save_images\":" << (cfg.save_images ? "true" : "false")
        << ",\"metrics_interval_ms\":" << cfg.metrics_interval_ms
        << "}";
    return oss.str();
}

bool parse_command_payload(MsgType type,
                           const std::string& body,
                           ParsedCommand& out,
                           std::string& out_err) {
    out = ParsedCommand{};
    std::map<std::string, FlatJsonValue> kv;
    if (!parse_flat_json_object(body, kv, out_err)) {
        return false;
    }

    const auto cmd_it = kv.find("cmd_id");
    if (cmd_it == kv.end() || cmd_it->second.kind != FlatJsonValue::Kind::kInt ||
        cmd_it->second.int_val < 0) {
        out_err = "missing or invalid non-negative integer cmd_id";
        return false;
    }
    out.cmd_id = static_cast<uint64_t>(cmd_it->second.int_val);

    if (type == MsgType::kCmdTriggerSnapshot || type == MsgType::kCmdGetStatus) {
        if (kv.size() != 1) {
            out_err = "unexpected extra field in command payload";
            return false;
        }
        out_err.clear();
        return true;
    }

    if (type != MsgType::kCmdSetConfig) {
        out_err = "message type is not a downlink command";
        return false;
    }

    for (const auto& [k, v] : kv) {
        if (k == "cmd_id") {
            continue;
        } else if (k == "conf") {
            double val = 0.0;
            if (v.kind == FlatJsonValue::Kind::kFloat) {
                val = v.float_val;
            } else if (v.kind == FlatJsonValue::Kind::kInt) {
                val = static_cast<double>(v.int_val);
            } else {
                out_err = "conf must be a finite number";
                return false;
            }
            if (!std::isfinite(val)) {
                out_err = "conf must be finite";
                return false;
            }
            out.config_patch.conf = static_cast<float>(val);
        } else if (k == "iou") {
            double val = 0.0;
            if (v.kind == FlatJsonValue::Kind::kFloat) {
                val = v.float_val;
            } else if (v.kind == FlatJsonValue::Kind::kInt) {
                val = static_cast<double>(v.int_val);
            } else {
                out_err = "iou must be a finite number";
                return false;
            }
            if (!std::isfinite(val)) {
                out_err = "iou must be finite";
                return false;
            }
            out.config_patch.iou = static_cast<float>(val);
        } else if (k == "reset_thresholds") {
            if (v.kind != FlatJsonValue::Kind::kBool) {
                out_err = "reset_thresholds must be a boolean";
                return false;
            }
            out.config_patch.reset_thresholds = v.bool_val;
        } else if (k == "save_images") {
            if (v.kind != FlatJsonValue::Kind::kBool) {
                out_err = "save_images must be a boolean";
                return false;
            }
            out.config_patch.save_images = v.bool_val;
        } else if (k == "metrics_interval_ms") {
            if (v.kind != FlatJsonValue::Kind::kInt ||
                v.int_val < static_cast<int64_t>(std::numeric_limits<int>::min()) ||
                v.int_val > static_cast<int64_t>(std::numeric_limits<int>::max())) {
                out_err = "metrics_interval_ms must be a 32-bit integer";
                return false;
            }
            out.config_patch.metrics_interval_ms = static_cast<int>(v.int_val);
        } else {
            out_err = "unknown field in SET_CONFIG: " + k;
            return false;
        }
    }

    if (!out.config_patch.has_any_change()) {
        out_err = "SET_CONFIG must include at least one config field";
        return false;
    }

    out_err.clear();
    return true;
}

}  // namespace steel
