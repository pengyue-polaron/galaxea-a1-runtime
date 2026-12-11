#pragma once

#include "a1_serial_protocol.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <system_error>
#include <termios.h>
#include <unistd.h>

namespace a1_serial {

class A1SerialPort {
public:
    using Clock = std::chrono::steady_clock;
    enum class Result { ok, timeout, io_error };

    explicit A1SerialPort(const std::string& path, bool read_only = false)
        : read_only_(read_only) {
        const int access = read_only ? O_RDONLY : O_RDWR;
        fd_ = ::open(path.c_str(), access | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) {
            throw std::system_error(errno, std::generic_category(), "open " + path);
        }
        if (::flock(fd_, LOCK_EX | LOCK_NB) < 0) {
            setup_failure("lock ", path);
        }
        if (::ioctl(fd_, TIOCEXCL) < 0) {
            setup_failure("claim ", path);
        }
        exclusive_ = true;

        termios options{};
        if (::tcgetattr(fd_, &options) < 0) {
            setup_failure("read termios for ", path);
        }
        ::cfmakeraw(&options);
        options.c_iflag |= IGNPAR;
        options.c_cflag |= CS8 | CLOCAL | CREAD;
        options.c_cc[VMIN] = 1;
        options.c_cc[VTIME] = 0;
        if (::cfsetspeed(&options, B1000000) < 0 || ::tcsetattr(fd_, TCSANOW, &options) < 0) {
            setup_failure("configure termios for ", path);
        }
    }

    ~A1SerialPort() { close_port(); }
    A1SerialPort(const A1SerialPort&) = delete;
    A1SerialPort& operator=(const A1SerialPort&) = delete;

    Result read_packet(FeedbackPacket& packet,
                       Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(20)) {
        error_number_ = 0;
        for (;;) {
            while (input_begin_ < input_end_) {
                const auto parsed = parser_.push(input_[input_begin_++], packet);
                if (parsed == ParseResult::packet) return Result::ok;
                if (parsed == ParseResult::bad_crc) ++bad_crc_;
                if (parsed == ParseResult::bad_packet) ++bad_packet_;
            }

            const Result ready = wait_for(POLLIN, deadline);
            if (ready != Result::ok) {
                return ready;
            }
            const ssize_t count = ::read(fd_, input_.data(), input_.size());
            if (count > 0) {
                input_begin_ = 0;
                input_end_ = static_cast<std::size_t>(count);
            } else if (count == 0) {
                return fail(EIO);
            } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return fail(errno);
            }
        }
    }

    Result write_all(const std::uint8_t* data, std::size_t size, Clock::time_point deadline) {
        error_number_ = 0;
        if (read_only_) {
            return fail(EBADF);
        }
        while (size > 0) {
            const Result ready = wait_for(POLLOUT, deadline);
            if (ready != Result::ok) {
                return ready;
            }
            const ssize_t count = ::write(fd_, data, size);
            if (count > 0) {
                const auto written = static_cast<std::size_t>(count);
                data += written;
                size -= written;
            } else if (count == 0) {
                return fail(EIO);
            } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                return fail(errno);
            }
        }
        return Result::ok;
    }

    template <typename Bytes>
    Result write_all(const Bytes& bytes, Clock::time_point deadline) {
        return write_all(bytes.data(), bytes.size(), deadline);
    }

    std::uint64_t bad_crc() const noexcept { return bad_crc_; }
    std::uint64_t bad_packet() const noexcept { return bad_packet_; }
    int error_number() const noexcept { return error_number_; }

private:
    Result wait_for(short events, Clock::time_point deadline) {
        for (;;) {
            const auto remaining = deadline - Clock::now();
            if (remaining <= Clock::duration::zero()) {
                return Result::timeout;
            }
            const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(remaining);
            const auto nanoseconds = std::chrono::ceil<std::chrono::nanoseconds>(remaining - seconds);
            timespec timeout{static_cast<time_t>(seconds.count()), static_cast<long>(nanoseconds.count())};
            pollfd descriptor{fd_, events, 0};
            const int ready = ::ppoll(&descriptor, 1, &timeout, nullptr);
            if (ready == 0) {
                return Result::timeout;
            }
            if (ready < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return fail(errno);
            }
            if ((descriptor.revents & POLLNVAL) != 0) {
                return fail(EBADF);
            }
            if ((descriptor.revents & (POLLERR | POLLHUP)) != 0) {
                return fail(EIO);
            }
            if ((descriptor.revents & events) != 0) {
                return Clock::now() < deadline ? Result::ok : Result::timeout;
            }
        }
    }

    Result fail(int error_number) noexcept {
        error_number_ = error_number;
        return Result::io_error;
    }

    [[noreturn]] void setup_failure(const char* operation, const std::string& path) {
        const int error_number = errno;
        close_port();
        throw std::system_error(error_number, std::generic_category(), operation + path);
    }

    void close_port() noexcept {
        if (fd_ >= 0) {
            ::tcflush(fd_, TCOFLUSH);
            if (exclusive_) {
                ::ioctl(fd_, TIOCNXCL);
            }
            ::close(fd_);
            fd_ = -1;
        }
    }

    int fd_ = -1;
    const bool read_only_;
    bool exclusive_ = false;
    int error_number_ = 0;
    std::uint64_t bad_crc_ = 0, bad_packet_ = 0;
    FeedbackParser parser_;
    std::array<std::uint8_t, 256> input_{};
    std::size_t input_begin_ = 0;
    std::size_t input_end_ = 0;
};

}  // namespace a1_serial
