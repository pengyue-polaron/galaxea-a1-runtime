#include "a1_msgpack.hpp"
#include "a1_serial_transport.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace a1_serial;
using namespace std::chrono_literals;
using Result = A1SerialPort::Result;
using Clock = A1SerialPort::Clock;
using Bytes = std::vector<std::uint8_t>;

constexpr ControlFrame kZeroMit{
    0xa5, 0x10, 0x0b, 0, 1, 0x3a, 0x98, 0x75, 0x30, 0x75, 0x30, 0x27, 0x10, 0x27, 0x10,
    0xc5, 0x95};
constexpr ControlFrame kClosedG2{
    0xa5, 0x10, 0x0b, 0, 7, 0x3b, 0x04, 0x75, 0x8a, 0x75, 0x30, 0x27, 0x29, 0x27, 0x38,
    0x03, 0x39};
constexpr std::array<FunctionFrame, 4> kFunctions{{
    {0xa5, 0x11, 1, 0, 1, 0x57, 0x68},
    {0xa5, 0x11, 1, 0, 2, 0xcc, 0x5a},
    {0xa5, 0x11, 1, 0, 3, 0x45, 0x4b},
    {0xa5, 0x11, 1, 0, 4, 0xfa, 0x3f},
}};
constexpr std::array<std::uint8_t, 36> kFeedback{
    0xa5, 0x01, 0x1e, 0,
    1, 0x3a, 0x98, 0x75, 0x30, 0x75, 0x30, 0x81, 0x12, 0x34,
    2, 0, 0, 0, 1, 0, 2, 0x80, 0, 1,
    3, 0xff, 0xff, 0xff, 0xfe, 0xff, 0xfd, 0, 0xff, 0xff,
    0xf8, 0x63};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::uint16_t bitwise_crc16(const std::uint8_t* data, std::size_t count) {
    std::uint16_t state = 0xffff;
    while (count-- > 0) {
        state ^= *data++;
        for (int bit = 0; bit < 8; ++bit) {
            state = static_cast<std::uint16_t>((state >> 1) ^ ((state & 1) ? 0x8408 : 0));
        }
    }
    return state;
}

template <typename Frame>
bool valid_crc(const Frame& frame) {
    const std::size_t data_size = frame.size() - 2;
    const auto expected = static_cast<std::uint16_t>(frame[data_size] | (frame[data_size + 1] << 8));
    return crc16(frame.data(), data_size) == expected;
}

template <typename Frame>
void test_bit_flips(const Frame& fixture) {
    require(valid_crc(fixture), "golden frame CRC rejected");
    for (std::size_t offset = 0; offset < fixture.size(); ++offset) {
        for (unsigned bit = 0; bit < 8; ++bit) {
            auto corrupted = fixture;
            corrupted[offset] ^= static_cast<std::uint8_t>(1 << bit);
            require(!valid_crc(corrupted), "CRC16 accepted one-bit corruption");
        }
    }
}

void test_crc() {
    constexpr std::array<std::uint8_t, 9> digits{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    require(crc16(digits.data(), digits.size()) == 0x6f91, "CRC16 check value differs");
    for (unsigned value = 0; value < 256; ++value) {
        const auto byte = static_cast<std::uint8_t>(value);
        require(crc16(&byte, 1) == bitwise_crc16(&byte, 1), "CRC16 one-byte mismatch");
    }
    test_bit_flips(kZeroMit);
    test_bit_flips(kClosedG2);
    test_bit_flips(kFeedback);
    for (const auto& function : kFunctions) {
        test_bit_flips(function);
    }
}

double reference_dequantize(std::uint16_t word, float scale, float offset) {
    const float quotient = static_cast<float>(static_cast<double>(word) / scale);
    return static_cast<float>(static_cast<double>(quotient) - offset);
}

void test_quantizers() {
    constexpr std::array<std::array<float, 2>, 5> constants{{
        {1000, 15}, {600, 50}, {500, 60}, {10, 1000}, {100, 100},
    }};
    std::array<unsigned, constants.size()> non_inverse{};
    for (std::size_t field = 0; field < constants.size(); ++field) {
        const auto [scale, offset] = constants[field];
        for (unsigned code = 0; code <= 0xffff; ++code) {
            const auto word = static_cast<std::uint16_t>(code);
            const double decoded = dequantize(word, scale, offset);
            require(decoded == reference_dequantize(word, scale, offset), "dequantize mismatch");

            const float shifted = static_cast<float>(decoded + offset);
            const float product = static_cast<float>(static_cast<double>(shifted) * scale);
            const auto expected = static_cast<std::uint16_t>(static_cast<std::uint32_t>(product));
            const unsigned encoded = quantize(static_cast<float>(decoded), scale, offset);
            require(encoded == expected, "quantize mismatch");
            require(encoded == code || (code != 0 && encoded + 1 == code), "quantizer exceeds one code");
            non_inverse[field] += encoded != code;
        }
    }
    std::cout << "All 65,536 codes per field matched. One-code truncation counts (P V T KP KD)";
    for (const unsigned count : non_inverse) {
        std::cout << ' ' << count;
    }
    std::cout << '\n';
}

void test_golden_frames() {
    require(encode_arm_mit(1, MitCommand{}) == kZeroMit, "zero MIT frame mismatch");
    require(encode_gripper_g2_position(0) == kClosedG2, "zero-stroke G2 frame mismatch");
    for (std::size_t i = 0; i < kFunctions.size(); ++i) {
        require(*encode_function_frame(static_cast<std::uint8_t>(i + 1)) == kFunctions[i], "function frame mismatch");
    }

    require(!encode_function_frame(0) && !encode_function_frame(5) &&
            !encode_function_frame(255), "invalid function code accepted");

    constexpr std::array<std::uint8_t, 16> single_record{
        0xa5, 0x01, 0x0a, 0x00, 0x07, 0x3a, 0x98, 0x75,
        0x30, 0x75, 0x30, 0xff, 0x12, 0x34, 0x0c, 0x2e};
    FeedbackPacket packet;
    require(decode_packet(single_record.data(), single_record.size(), packet) == ParseResult::packet &&
            packet.count == 1 && packet.motors[0].id == 7 && packet.motors[0].position == 0 &&
            packet.motors[0].velocity == 0 && packet.motors[0].torque == 0 &&
            packet.motors[0].error == 0x11234, "single-record RX reference differs");
    test_bit_flips(single_record);
    FeedbackParser parser;
    for (std::size_t i = 0; i < kFeedback.size(); ++i) {
        const auto result = parser.push(kFeedback[i], packet);
        const auto expected = i + 1 == kFeedback.size() ? ParseResult::packet : ParseResult::incomplete;
        require(result == expected, "unexpected golden feedback parse result");
    }
    require(packet.count == 3, "golden feedback packet count differs");
    require(packet.motors[0].id == 1 && packet.motors[0].position == 0 && packet.motors[0].velocity == 0 &&
            packet.motors[0].torque == 0 && packet.motors[0].error == 0x11234,
            "golden feedback motor 1 differs");
    require(packet.motors[1].id == 2 && packet.motors[1].position == -15 &&
            packet.motors[1].velocity == reference_dequantize(1, 600, 50) &&
            packet.motors[1].torque == reference_dequantize(2, 500, 60) && packet.motors[1].error == 1,
            "golden feedback motor 2 differs");
    require(packet.motors[2].id == 3 && packet.motors[2].position == reference_dequantize(0xffff, 1000, 15) &&
            packet.motors[2].velocity == reference_dequantize(0xfffe, 600, 50) &&
            packet.motors[2].torque == reference_dequantize(0xfffd, 500, 60) && packet.motors[2].error == 0xffff,
            "golden feedback motor 3 differs");
}

void test_g2() {
    double geometry_error = 0;
    double encoded_error = 0;
    for (int micrometers = 0; micrometers <= 104000; ++micrometers) {
        const float stroke = static_cast<float>(micrometers) / 1000.0f;
        const double position = g2_motor_position(stroke);
        const auto frame = encode_gripper_g2_position(stroke);
        const auto encoded = static_cast<std::uint16_t>((frame[5] << 8) | frame[6]);
        const double decoded = dequantize(encoded, 1000, 15);
        const double geometry_delta = std::abs(g2_stroke_mm(position) - stroke);
        const double encoded_delta = std::abs(g2_stroke_mm(decoded) - stroke);
        require(std::isfinite(geometry_delta) && geometry_delta < 1e-4, "G2 inverse geometry exceeds 0.0001 mm");
        require(std::isfinite(encoded_delta) && encoded_delta < 0.035, "G2 wire round-trip exceeds 0.035 mm");
        geometry_error = std::max(geometry_error, geometry_delta);
        encoded_error = std::max(encoded_error, encoded_delta);
    }
    std::cout << "G2 max stroke error over 0–104 mm at 0.001 mm intervals, geometry "
              << geometry_error << " mm, after wire quantization " << encoded_error << " mm\n";
}

class Pty {
public:
    Pty() : master(::posix_openpt(O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC)) {
        require(master >= 0, "open test PTY master");
        std::array<char, 256> name{};
        if (::grantpt(master) != 0 || ::unlockpt(master) != 0 || ::ptsname_r(master, name.data(), name.size()) != 0) {
            ::close(master);
            throw std::runtime_error("configure test PTY");
        }
        slave = name.data();
    }

    ~Pty() { close_master(); }
    Pty(const Pty&) = delete;
    Pty& operator=(const Pty&) = delete;

    void close_master() {
        if (master >= 0) {
            ::close(master);
            master = -1;
        }
    }

    int master;
    std::string slave;
};

void pty_write(int master, const std::uint8_t* data, std::size_t size) {
    require(::write(master, data, size) == static_cast<ssize_t>(size), "write PTY fixture");
}

template <typename Frame>
void pty_write(int master, const Frame& frame) {
    pty_write(master, frame.data(), frame.size());
}

Bytes feedback_fixture(std::uint8_t first_id, std::uint8_t count) {
    Bytes frame{0xa5, 1, static_cast<std::uint8_t>(count * 10), 0};
    for (std::uint8_t id = first_id; id < first_id + count; ++id) {
        frame.insert(frame.end(), {id, 0x3a, 0x98, 0x75, 0x30, 0x75, 0x30, 0, 0, id});
    }
    const std::uint16_t trailer = bitwise_crc16(frame.data(), frame.size());
    frame.push_back(static_cast<std::uint8_t>(trailer));
    frame.push_back(static_cast<std::uint8_t>(trailer >> 8));
    return frame;
}

void test_pty_read() {
    Pty pty;
    A1SerialPort port(pty.slave, true);
    FeedbackPacket packet;
    bool second_owner_rejected = false;
    try {
        A1SerialPort duplicate(pty.slave);
    } catch (const std::system_error&) {
        second_owner_rejected = true;
    }
    require(second_owner_rejected, "second serial owner was accepted");
    require(port.write_all(kFunctions[0], Clock::now() + 100ms) == Result::io_error &&
            port.error_number() == EBADF, "read-only serial write was accepted");
    pollfd descriptor{pty.master, POLLIN, 0};
    require(::poll(&descriptor, 1, 0) == 0, "read-only serial emitted bytes");

    const auto part3 = feedback_fixture(1, 3);
    const auto part4 = feedback_fixture(4, 4);
    auto bad_crc = part3;
    bad_crc.back() ^= 0x01;
    pty_write(pty.master, Bytes{0x00, 0xa4, 0x11, 0xa5, 0x01, 0xff, 0x00});
    pty_write(pty.master, bad_crc);
    require(port.read_packet(packet, Clock::now() + 5ms) == Result::timeout, "bad CRC accepted or timeout lost");
    pty_write(pty.master, part3.data(), 7);
    require(port.read_packet(packet, Clock::now() + 5ms) == Result::timeout, "partial feedback accepted");
    pty_write(pty.master, part3.data() + 7, part3.size() - 7);
    require(port.read_packet(packet, Clock::now() + 100ms) == Result::ok && packet.count == 3 &&
            packet.motors[0].id == 1, "fragmented feedback was not recovered");

    Bytes overlapping{0xa5, 0x01, 40, 0, 0, 0, 0, 0, 0, 0};
    overlapping.insert(overlapping.end(), part3.begin(), part3.end());
    require(!valid_crc(overlapping), "invalid overlap fixture unexpectedly has valid CRC");
    pty_write(pty.master, overlapping);
    require(port.read_packet(packet, Clock::now() + 100ms) == Result::ok && packet.count == 3,
            "complete feedback buffered after a bad header was not recovered");

    for (bool reversed : {false, true}) {
        FeedbackMerger merger;
        const Bytes& first = reversed ? part4 : part3;
        const Bytes& second = reversed ? part3 : part4;
        Bytes both = first;
        both.insert(both.end(), second.begin(), second.end());
        pty_write(pty.master, both);
        require(port.read_packet(packet, Clock::now() + 100ms) == Result::ok, "first split packet missing");
        require(!merger.push(packet), "incomplete split packet merged");
        require(port.read_packet(packet, Clock::now() + 100ms) == Result::ok, "second split packet missing");
        const auto feedback = merger.push(packet);
        require(feedback.has_value(), "split feedback did not merge");
        for (std::size_t i = 0; i < feedback->motors.size(); ++i) {
            require(feedback->motors[i].id == i + 1 && feedback->motors[i].error == i + 1,
                    "merged feedback motor is out of order");
        }
    }
    pty.close_master();
    require(port.read_packet(packet, Clock::now() + 100ms) == Result::io_error && port.error_number() != 0,
            "PTY hangup reported as a timeout");
}

void test_pty_write() {
    Pty pty;
    A1SerialPort port(pty.slave);
    require(port.write_all(kZeroMit, Clock::now() + 100ms) == Result::ok, "write serial test frame");
    pollfd descriptor{pty.master, POLLIN, 0};
    require(::poll(&descriptor, 1, 100) == 1, "serial test frame not readable");
    ControlFrame observed{};
    require(::read(pty.master, observed.data(), observed.size()) == static_cast<ssize_t>(observed.size()) &&
            observed == kZeroMit, "PTY received different serial bytes");
    const Bytes blocked(1 << 20, 0);
    require(port.write_all(blocked, Clock::now() + 10ms) == Result::timeout, "blocked serial write lost its deadline");
}

void test_msgpack() {
    const Bytes fixture{
        0x82, 0xa9, 'o', 'p', 'e', 'r', 'a', 't', 'i', 'o', 'n',
        0xa8, 's', 'n', 'a', 'p', 's', 'h', 'o', 't',
        0xae, 's', 'c', 'h', 'e', 'm', 'a', '_', 'v', 'e', 'r', 's', 'i', 'o', 'n', 1};
    const a1_ipc::Value request = a1_ipc::Value::Map{{"operation", "snapshot"}, {"schema_version", 1}};
    require(a1_ipc::encode(request) == fixture, "MessagePack wire fixture mismatch");
    require(a1_ipc::is_snapshot_request(a1_ipc::decode(fixture)), "MessagePack snapshot request rejected");

    auto truncated = fixture;
    truncated.pop_back();
    bool rejected = false;
    try {
        a1_ipc::decode(truncated);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "truncated MessagePack accepted");
}

}  // namespace

int a1_protocol_selftest() {
    try {
        test_crc();
        test_quantizers();
        test_golden_frames();
        test_g2();
        test_pty_read();
        test_pty_write();
        test_msgpack();
        std::cout << "A1 native protocol self-test passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "A1 native protocol self-test failed: " << error.what() << '\n';
        return 1;
    }
}

#ifndef A1_PROTOCOL_SELFTEST_NO_MAIN
int main() { return a1_protocol_selftest(); }
#endif
