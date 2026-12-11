#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>

namespace a1_serial {

inline constexpr std::size_t kArmJointCount = 6;
inline constexpr std::size_t kMotorCount = kArmJointCount + 1;
inline constexpr std::uint8_t kGripperMotorId = kMotorCount;
inline constexpr std::uint8_t kStartOfFrame = 0xa5;
inline constexpr std::uint8_t kFeedbackType = 0x01;
inline constexpr std::size_t kHeaderSize = 4;
inline constexpr std::size_t kCrcSize = 2;
inline constexpr std::size_t kFeedbackRecordSize = 10;
inline constexpr std::size_t kFirstFeedbackCount = 3;
inline constexpr std::size_t kSecondFeedbackCount = kMotorCount - kFirstFeedbackCount;
inline constexpr std::size_t kMaxFeedbackFrameSize =
    kHeaderSize + kFeedbackRecordSize * kSecondFeedbackCount + kCrcSize;

using ControlFrame = std::array<std::uint8_t, 17>;
using FunctionFrame = std::array<std::uint8_t, 7>;

struct MitCommand {
  float position = 0;
  float velocity = 0;
  float torque = 0;
  float kp = 0;
  float kd = 0;
};

struct MotorFeedback {
  double position = 0;
  double velocity = 0;
  double torque = 0;
  std::uint32_t error = 0;
  std::uint8_t id = 0;
};

struct FeedbackPacket {
  std::array<MotorFeedback, kSecondFeedbackCount> motors{};
  std::size_t count = 0;
};

struct Feedback {
  std::array<MotorFeedback, kMotorCount> motors{};
};

// Status descriptions in libsignal_arm_lib.so's bit-indexed table at 0x6b800.
inline constexpr std::array<std::string_view, 21> kErrorDescriptions{
    "ACU Feedback: Disabled",
    "ACU Feedback: Enabled",
    "ACU Feedback: Motor Disconnected",
    "ACU Feedback: Position Jump",
    "ACU Feedback: Continuous High Current",
    "ACU Feedback: Large Torque",
    "ACU Feedback: ECU -> ACU Timeout",
    "ACU Feedback: Position Limit Exceeded",
    "ACU Feedback: Speed Limit Exceeded",
    "ACU Feedback: Torque Limit Exceeded",
    "ACU Feedback: Overvoltage",
    "ACU Feedback: Undervoltage",
    "ACU Feedback: Overcurrent",
    "ACU Feedback: MOS Overtemperature",
    "ACU Feedback: Motor Coil Overtemperature",
    "ACU Feedback: Communication Lost",
    "ACU Feedback: Overload",
    "Driver Feedback: Serial Connection Lost (No Device File)",
    "Driver Feedback: Device File Connected but No Messages",
    "Driver Feedback: Serial Read/Write Fault",
    "Driver Feedback: Feedback Reception Limit Exceeded",
};

enum class ParseResult { incomplete, packet, bad_crc, bad_packet };

namespace detail {

inline constexpr std::uint8_t kMitType = 0x10;
inline constexpr std::uint8_t kFunctionType = 0x11;

constexpr auto crc16_table() noexcept {
  std::array<std::uint16_t, 256> table{};
  for (std::size_t i = 0; i < table.size(); ++i) {
    auto remainder = static_cast<std::uint16_t>(i);
    for (unsigned bit = 0; bit < 8; ++bit) {
      remainder = static_cast<std::uint16_t>((remainder >> 1) ^ ((remainder & 1) ? 0x8408 : 0));
    }
    table[i] = remainder;
  }
  return table;
}

inline constexpr auto kCrc16Table = crc16_table();

inline constexpr std::uint16_t read_be16(const std::uint8_t* bytes) noexcept {
  return static_cast<std::uint16_t>((bytes[0] << 8) | bytes[1]);
}

inline constexpr void store_be16(std::uint8_t* bytes, std::uint16_t value) noexcept {
  bytes[0] = static_cast<std::uint8_t>(value >> 8);
  bytes[1] = static_cast<std::uint8_t>(value);
}

inline constexpr bool valid_feedback_length(std::size_t length) noexcept {
  return length == kFirstFeedbackCount * kFeedbackRecordSize ||
         length == kSecondFeedbackCount * kFeedbackRecordSize;
}

inline constexpr bool valid_motor_id(std::uint8_t id) noexcept {
  return id >= 1 && id <= kMotorCount;
}

inline constexpr unsigned motor_bit(std::uint8_t id) noexcept {
  return 1U << (id - 1);
}

struct Quantization {
  float scale;
  float offset;
};

// These five affine pairs appear at libsignal_arm_lib.so 0x5ccd0–0x5ccec.
inline constexpr Quantization kPosition{1000.0f, 15.0f};
inline constexpr Quantization kVelocity{600.0f, 50.0f};
inline constexpr Quantization kTorque{500.0f, 60.0f};
inline constexpr Quantization kKp{10.0f, 1000.0f};
inline constexpr Quantization kKd{100.0f, 100.0f};

}  // namespace detail

inline constexpr std::uint16_t crc16(const std::uint8_t* bytes, std::size_t count) noexcept {
  std::uint16_t remainder = 0xffff;
  if (bytes == nullptr) return remainder;
  for (std::size_t i = 0; i < count; ++i) {
    const auto index = static_cast<std::uint8_t>(remainder ^ bytes[i]);
    remainder = static_cast<std::uint16_t>((remainder >> 8) ^ detail::kCrc16Table[index]);
  }
  return remainder;
}

template <std::size_t Size>
inline constexpr void append_crc16(std::array<std::uint8_t, Size>& frame) noexcept {
  static_assert(Size >= kHeaderSize + kCrcSize);
  const auto crc = crc16(frame.data(), Size - kCrcSize);
  frame[Size - kCrcSize] = static_cast<std::uint8_t>(crc);
  frame[Size - 1] = static_cast<std::uint8_t>(crc >> 8);
}

inline std::uint16_t quantize(float value, float scale, float offset) noexcept {
  const float shifted = value + offset;
  const float scaled = shifted * scale;
  // The SDK's truncating signed-32 conversion produces zero low bits on overflow or NaN.
  if (!(scaled >= -0x1p31f && scaled < 0x1p31f)) return 0;
  return static_cast<std::uint16_t>(static_cast<std::int32_t>(scaled));
}

inline float dequantize(std::uint16_t code, float scale, float offset) noexcept {
  const float scaled = static_cast<float>(code) / scale;
  return scaled - offset;
}

template <std::size_t Size>
inline constexpr auto frame(std::uint8_t command,
                            const std::array<std::uint8_t, Size>& payload) noexcept {
  static_assert(Size <= 255);
  std::array<std::uint8_t, kHeaderSize + Size + kCrcSize> bytes{
      kStartOfFrame, command, static_cast<std::uint8_t>(Size), 0};
  for (std::size_t i = 0; i < Size; ++i) bytes[kHeaderSize + i] = payload[i];
  append_crc16(bytes);
  return bytes;
}

inline constexpr ControlFrame motor_frame(
    std::uint8_t motor_id, const std::array<std::uint16_t, 5>& words) noexcept {
  std::array<std::uint8_t, 11> payload{motor_id};
  for (std::size_t i = 0; i < words.size(); ++i) {
    detail::store_be16(payload.data() + 1 + 2 * i, words[i]);
  }
  return frame(detail::kMitType, payload);
}

inline ControlFrame encode_arm_mit(std::uint8_t motor_id, const MitCommand& command) noexcept {
  const std::array<float, 5> fields{command.position, command.velocity, command.torque,
                                    command.kp, command.kd};
  const std::array<detail::Quantization, 5> pairs{
      detail::kPosition, detail::kVelocity, detail::kTorque, detail::kKp, detail::kKd};
  std::array<std::uint16_t, 5> words{};
  for (std::size_t i = 0; i < fields.size(); ++i) {
    words[i] = quantize(fields[i], pairs[i].scale, pairs[i].offset);
  }
  return motor_frame(motor_id, words);
}

inline constexpr std::optional<FunctionFrame> encode_function_frame(std::uint8_t command) noexcept {
  if (command < 1 || command > 4) return std::nullopt;
  return frame(detail::kFunctionType, std::array<std::uint8_t, 1>{command});
}

namespace detail {

// Binary64 geometry constants from libsignal_arm_lib.so 0x5fee0–0x5ffe8.
inline constexpr double kG1Angle = 0x1.46dc5d6388659p+1;
inline constexpr double kG1Length = 0x1.2071758e21965p+4;
inline constexpr double kG2Zero = 0x1.be16e306c65e8p-4;
inline constexpr double kG2Length = 17.5;
inline constexpr double kG2HalfSector = 0x1.921fb54442d18p-2;
inline constexpr std::array<double, 5> kG2Bounds{
    -0x1.999999999999ap-4, 0x1.921fb54442d18p-1, 0x1.921fb54442d18p+0,
    0x1.2d97c7f3321d2p+1, 0x1.921fb54442d18p+1};
inline constexpr std::array<double, 4> kG2FeedbackOffsets{
    0.0, 0x1.921fb52713c02p-1, 0x1.921fb52713c02p+0, 0x1.2d97c7f2c85f0p+1};
inline constexpr std::array<double, 4> kG2FeedbackBases{
    0x1.ac9afe64f0944p+2, 0x1.41743ecbb46f3p+4, 0x1.0be0deff165cbp+5,
    0x1.77079e985281cp+5};

inline std::size_t g2_segment(double angle) noexcept {
  for (std::size_t i = 0; i < kG2FeedbackBases.size(); ++i) {
    if (angle > kG2Bounds[i] && angle < kG2Bounds[i + 1]) return i;
  }
  return kG2FeedbackBases.size();
}

template <typename Geometry>
inline double invert_stroke(double angle, Geometry geometry) noexcept {
  constexpr double tolerance = 0x1.0c6f7a0b5ed8dp-20;
  for (unsigned iteration = 0; iteration < 1000; ++iteration) {
    const auto [residual, derivative] = geometry(angle);
    if (std::abs(derivative) < tolerance) break;
    const double next = angle - residual / derivative;
    const bool converged = std::abs(next - angle) < tolerance;
    angle = next;
    if (converged) break;
  }
  return angle;
}

inline ControlFrame encode_stroke_angle(float angle) noexcept {
  return motor_frame(kGripperMotorId, {
      quantize(angle, kPosition.scale, kPosition.offset), 0x758a, 0x7530, 0x2729, 0x2738
  });
}

}  // namespace detail

inline double g1_stroke_mm(double motor_position) noexcept {
  return 2.0 * ((std::sin(motor_position) * detail::kG1Length) /
                std::sin(detail::kG1Angle - motor_position));
}

inline double g2_stroke_mm(double motor_position) noexcept {
  const double angle = detail::kG2Zero - motor_position;
  const auto segment = detail::g2_segment(angle);
  if (segment == detail::kG2FeedbackBases.size()) return 0.0;
  const double sector_angle = angle - detail::kG2FeedbackOffsets[segment];
  const volatile double projected = detail::kG2Length * std::sin(detail::kG2HalfSector - sector_angle);
  return 2.0 * (detail::kG2FeedbackBases[segment] - projected);
}

inline double g1_motor_position(float stroke_mm) noexcept {
  const float half_stroke = 0.5f * stroke_mm;
  return detail::invert_stroke(1.0, [half_stroke](double angle) {
    const double other_angle = detail::kG1Angle - angle;
    const double sine = std::sin(other_angle);
    const double length_sine = std::sin(angle) * detail::kG1Length;
    const double residual = length_sine / sine - half_stroke;
    const volatile double product_a = (std::cos(angle) * detail::kG1Length) * sine;
    const volatile double product_b = length_sine * std::cos(other_angle);
    return std::pair{residual, (product_a + product_b) / (sine * sine)};
  });
}

inline double g2_motor_position(float stroke_mm) noexcept {
  return detail::invert_stroke(-1.0, [stroke_mm](double position) {
    const double angle = detail::kG2Zero - position;
    const auto segment = detail::g2_segment(angle);
    if (segment == detail::kG2FeedbackBases.size()) return std::pair{0.0, 0.0};
    const double sector_angle = segment == 0 ? angle : angle - detail::kG2Bounds[segment];
    const double sine_angle = detail::kG2HalfSector - sector_angle;
    const volatile double projected = detail::kG2Length * std::sin(sine_angle);
    const double radius = (2.0 * static_cast<double>(segment) + 1.0) * detail::kG2Length;
    const volatile double base = radius * std::sin(detail::kG2HalfSector);
    return std::pair{2.0 * (base - projected) - stroke_mm, -35.0 * std::cos(sine_angle)};
  });
}

inline ControlFrame encode_gripper_g1_position(float stroke_mm) noexcept {
  return detail::encode_stroke_angle(static_cast<float>(g1_motor_position(stroke_mm)));
}

inline ControlFrame encode_gripper_g2_position(float stroke_mm) noexcept {
  return detail::encode_stroke_angle(static_cast<float>(g2_motor_position(stroke_mm)));
}

inline ParseResult decode_packet(const std::uint8_t* frame, std::size_t size,
                                   FeedbackPacket& result) noexcept {
  if (frame == nullptr || size < kHeaderSize + kCrcSize || frame[0] != kStartOfFrame ||
      frame[1] != kFeedbackType || frame[2] > kSecondFeedbackCount * kFeedbackRecordSize ||
      frame[2] % kFeedbackRecordSize != 0 ||
      size != kHeaderSize + frame[2] + kCrcSize) {
    return ParseResult::bad_packet;
  }
  const std::uint16_t expected = static_cast<std::uint16_t>(frame[size - 2] | (frame[size - 1] << 8));
  if (crc16(frame, size - kCrcSize) != expected) return ParseResult::bad_crc;

  FeedbackPacket packet;
  packet.count = frame[2] / kFeedbackRecordSize;
  unsigned seen = 0;
  for (std::size_t i = 0; i < packet.count; ++i) {
    const auto* record = frame + kHeaderSize + i * kFeedbackRecordSize;
    const auto id = record[0];
    if (!detail::valid_motor_id(id) || (seen & detail::motor_bit(id))) {
      return ParseResult::bad_packet;
    }
    seen |= detail::motor_bit(id);
    packet.motors[i] = {
        dequantize(detail::read_be16(record + 1), detail::kPosition.scale, detail::kPosition.offset),
        dequantize(detail::read_be16(record + 3), detail::kVelocity.scale, detail::kVelocity.offset),
        dequantize(detail::read_be16(record + 5), detail::kTorque.scale, detail::kTorque.offset),
        (static_cast<std::uint32_t>(record[7] & 1) << 16) | detail::read_be16(record + 8), id};
  }
  result = packet;
  return ParseResult::packet;
}

class FeedbackParser {
 public:
  ParseResult push(std::uint8_t byte, FeedbackPacket& packet) noexcept {
    if (size_ == 0 && byte != kStartOfFrame) return ParseResult::incomplete;
    bytes_[size_++] = byte;
    std::size_t frame_size = 0;
    const auto status = inspect(0, packet, frame_size);
    if (status == ParseResult::incomplete) return status;
    if (status == ParseResult::bad_crc || frame_size == 0) return recover(packet, status);
    discard_through(frame_size);
    return status;
  }

  void reset() noexcept { size_ = 0; }

 private:
  ParseResult inspect(std::size_t offset, FeedbackPacket& packet, std::size_t& frame_size) const noexcept {
    const auto* frame = bytes_.data() + offset;
    const std::size_t available = size_ - offset;
    if (available >= 2 && frame[1] != kFeedbackType) return ParseResult::bad_packet;
    if (available < 3) return ParseResult::incomplete;
    if (!detail::valid_feedback_length(frame[2])) return ParseResult::bad_packet;
    frame_size = kHeaderSize + frame[2] + kCrcSize;
    if (available < frame_size) return ParseResult::incomplete;
    return decode_packet(frame, frame_size, packet);
  }

  ParseResult recover(FeedbackPacket& packet, ParseResult rejected) noexcept {
    // A valid shorter frame can already be complete inside a rejected candidate.
    std::size_t first_partial = size_;
    for (std::size_t offset = 1; offset < size_; ++offset) {
      if (bytes_[offset] != kStartOfFrame) continue;
      std::size_t frame_size = 0;
      const auto status = inspect(offset, packet, frame_size);
      if (status == ParseResult::packet) {
        discard_through(offset + frame_size);
        return status;
      }
      if (status == ParseResult::incomplete && first_partial == size_) first_partial = offset;
    }
    discard_through(first_partial);
    return rejected;
  }

  void discard_through(std::size_t start) noexcept {
    while (start < size_ && bytes_[start] != kStartOfFrame) ++start;
    size_ -= start;
    if (size_ != 0) std::memmove(bytes_.data(), bytes_.data() + start, size_);
  }

  std::array<std::uint8_t, kMaxFeedbackFrameSize> bytes_{};
  std::size_t size_ = 0;
};

class FeedbackMerger {
 public:
  std::optional<Feedback> push(const FeedbackPacket& packet) noexcept {
    if (packet.count == kFirstFeedbackCount) {
      first_ = packet;
    } else if (packet.count == kSecondFeedbackCount) {
      second_ = packet;
    } else {
      return std::nullopt;
    }
    if (first_.count == 0 || second_.count == 0) return std::nullopt;

    Feedback result;
    unsigned seen = 0;
    const FeedbackPacket* halves[] = {&first_, &second_};
    for (const auto* half : halves) {
      for (std::size_t i = 0; i < half->count; ++i) {
        const auto& motor = half->motors[i];
        if (!detail::valid_motor_id(motor.id) || (seen & detail::motor_bit(motor.id))) {
          reset();
          return std::nullopt;
        }
        seen |= detail::motor_bit(motor.id);
        result.motors[motor.id - 1] = motor;
      }
    }
    reset();
    return result;
  }

  void reset() noexcept { first_.count = second_.count = 0; }

 private:
  FeedbackPacket first_{};
  FeedbackPacket second_{};
};

}  // namespace a1_serial
