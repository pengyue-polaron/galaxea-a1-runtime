#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace a1_ipc {

inline constexpr std::size_t kMaxTelemetryRequestBytes = 128;
inline constexpr std::size_t kMaxTelemetrySnapshotBytes = 256 * 1024;
inline constexpr std::size_t kMaxPacketBytes = kMaxTelemetrySnapshotBytes;

struct Value {
  using Binary = std::vector<std::uint8_t>;
  using Array = std::vector<Value>;
  using Map = std::map<std::string, Value, std::less<>>;
  using Storage = std::variant<std::monostate, bool, std::int64_t, std::uint64_t,
                               float, double, std::string, Binary, Array, Map>;

  Value() = default;
  Value(std::nullptr_t) {}
  Value(bool value) : storage_(value) {}
  template <typename Integer, std::enable_if_t<std::is_integral_v<Integer> &&
                                                !std::is_same_v<Integer, bool>, int> = 0>
  Value(Integer value) : storage_(static_cast<
      std::conditional_t<std::is_signed_v<Integer>, std::int64_t, std::uint64_t>>(value)) {}
  Value(float value) : storage_(value) {}
  Value(double value) : storage_(value) {}
  Value(const char* value) : storage_(std::string(value)) {}
  Value(std::string value) : storage_(std::move(value)) {}
  Value(std::string_view value) : storage_(std::string(value)) {}
  Value(Binary value) : storage_(std::move(value)) {}
  Value(Array value) : storage_(std::move(value)) {}
  Value(Map value) : storage_(std::move(value)) {}

  template <typename T>
  const T* get_if() const { return std::get_if<T>(&storage_); }

  const Value* find(std::string_view key) const {
    const auto* map = get_if<Map>();
    if (!map) return nullptr;
    const auto entry = map->find(key);
    return entry == map->end() ? nullptr : &entry->second;
  }

  const Storage& storage() const { return storage_; }

 private:
  Storage storage_;
};

using MsgPackValue = Value;

namespace detail {

inline constexpr std::size_t kMaxDepth = 32;

inline bool valid_utf8(std::string_view text) {
  for (std::size_t offset = 0; offset < text.size();) {
    const auto lead = static_cast<std::uint8_t>(text[offset++]);
    if (lead < 0x80) continue;
    std::size_t continuation;
    std::uint32_t scalar;
    std::uint32_t minimum;
    if (lead >= 0xc2 && lead <= 0xdf) {
      continuation = 1;
      scalar = lead & 0x1f;
      minimum = 0x80;
    } else if (lead >= 0xe0 && lead <= 0xef) {
      continuation = 2;
      scalar = lead & 0x0f;
      minimum = 0x800;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
      continuation = 3;
      scalar = lead & 0x07;
      minimum = 0x10000;
    } else {
      return false;
    }
    if (continuation > text.size() - offset) return false;
    while (continuation > 0) {
      --continuation;
      const auto byte = static_cast<std::uint8_t>(text[offset++]);
      if ((byte & 0xc0) != 0x80) return false;
      scalar = (scalar << 6) | (byte & 0x3f);
    }
    if (scalar < minimum || scalar > 0x10ffff ||
        (scalar >= 0xd800 && scalar <= 0xdfff)) {
      return false;
    }
  }
  return true;
}

template <typename To, typename From>
To copy_bits(From value) {
  static_assert(sizeof(To) == sizeof(From));
  To result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

class Encoder {
 public:
  explicit Encoder(std::size_t limit) : limit_(limit) {}

  Value::Binary encode(const Value& value) {
    write(value, 0);
    return std::move(bytes_);
  }

 private:
  void require(std::size_t count) const {
    if (count > limit_ - bytes_.size()) {
      throw std::runtime_error("local IPC packet exceeds size limit");
    }
  }

  void big_endian(std::uint64_t value, unsigned width) {
    require(width);
    for (unsigned index = width; index > 0; --index) {
      bytes_.push_back(static_cast<std::uint8_t>(value >> (8 * (index - 1))));
    }
  }

  void byte(std::uint8_t value) { big_endian(value, 1); }

  void write(const Value& value, std::size_t depth) {
    if (depth > kMaxDepth) throw std::runtime_error("MessagePack nesting exceeds limit");
    std::visit([this, depth](const auto& item) { write_item(item, depth); }, value.storage());
  }

  void write_item(std::monostate, std::size_t) { byte(0xc0); }
  void write_item(bool value, std::size_t) { byte(value ? 0xc3 : 0xc2); }

  void write_item(std::uint64_t value, std::size_t) {
    if (value <= 0x7f) {
      byte(static_cast<std::uint8_t>(value));
    } else if (value <= 0xff) {
      byte(0xcc);
      big_endian(value, 1);
    } else if (value <= 0xffff) {
      byte(0xcd);
      big_endian(value, 2);
    } else if (value <= 0xffffffff) {
      byte(0xce);
      big_endian(value, 4);
    } else {
      byte(0xcf);
      big_endian(value, 8);
    }
  }

  void write_item(std::int64_t value, std::size_t depth) {
    const auto bits = static_cast<std::uint64_t>(value);
    if (value >= 0) {
      write_item(bits, depth);
    } else if (value >= -32) {
      byte(static_cast<std::uint8_t>(bits));
    } else if (value >= std::numeric_limits<std::int8_t>::min()) {
      byte(0xd0);
      big_endian(bits, 1);
    } else if (value >= std::numeric_limits<std::int16_t>::min()) {
      byte(0xd1);
      big_endian(bits, 2);
    } else if (value >= std::numeric_limits<std::int32_t>::min()) {
      byte(0xd2);
      big_endian(bits, 4);
    } else {
      byte(0xd3);
      big_endian(bits, 8);
    }
  }

  void write_item(float value, std::size_t) {
    static_assert(std::numeric_limits<float>::is_iec559);
    byte(0xca);
    big_endian(copy_bits<std::uint32_t>(value), 4);
  }

  void write_item(double value, std::size_t) {
    static_assert(std::numeric_limits<double>::is_iec559);
    byte(0xcb);
    big_endian(copy_bits<std::uint64_t>(value), 8);
  }

  void size_header(std::size_t size, std::uint8_t tag16, std::uint8_t tag32) {
    require(size);
    if (size <= 0xffff) {
      byte(tag16);
      big_endian(size, 2);
    } else {
      byte(tag32);
      big_endian(size, 4);
    }
  }

  void write_item(const std::string& value, std::size_t) {
    require(value.size());
    if (!valid_utf8(value)) throw std::runtime_error("invalid MessagePack UTF-8 string");
    if (value.size() <= 0x1f) {
      byte(static_cast<std::uint8_t>(0xa0 | value.size()));
    } else if (value.size() <= 0xff) {
      byte(0xd9);
      big_endian(value.size(), 1);
    } else {
      size_header(value.size(), 0xda, 0xdb);
    }
    require(value.size());
    bytes_.insert(bytes_.end(), value.begin(), value.end());
  }

  void write_item(const Value::Binary& value, std::size_t) {
    require(value.size());
    if (value.size() <= 0xff) {
      byte(0xc4);
      big_endian(value.size(), 1);
    } else {
      size_header(value.size(), 0xc5, 0xc6);
    }
    require(value.size());
    bytes_.insert(bytes_.end(), value.begin(), value.end());
  }

  void write_item(const Value::Array& value, std::size_t depth) {
    require(value.size());
    if (value.size() <= 0x0f) {
      byte(static_cast<std::uint8_t>(0x90 | value.size()));
    } else {
      size_header(value.size(), 0xdc, 0xdd);
    }
    for (const auto& item : value) write(item, depth + 1);
  }

  void write_item(const Value::Map& value, std::size_t depth) {
    if (value.size() > (limit_ - bytes_.size()) / 2) {
      throw std::runtime_error("local IPC packet exceeds size limit");
    }
    if (value.size() <= 0x0f) {
      byte(static_cast<std::uint8_t>(0x80 | value.size()));
    } else {
      size_header(value.size(), 0xde, 0xdf);
    }
    for (const auto& [key, item] : value) {
      write_item(key, depth + 1);
      write(item, depth + 1);
    }
  }

  std::size_t limit_;
  Value::Binary bytes_;
};

class Decoder {
 public:
  explicit Decoder(const Value::Binary& bytes) : bytes_(bytes) {}

  Value decode() {
    auto value = read(0);
    if (remaining() != 0) throw std::runtime_error("trailing bytes in MessagePack packet");
    return value;
  }

 private:
  std::size_t remaining() const { return bytes_.size() - offset_; }

  void require(std::size_t count) const {
    if (count > remaining()) throw std::runtime_error("truncated MessagePack value");
  }

  std::uint64_t big_endian(unsigned width) {
    require(width);
    std::uint64_t bits = 0;
    for (unsigned index = 0; index < width; ++index) {
      bits = (bits << 8) | bytes_[offset_++];
    }
    return bits;
  }

  static std::int64_t signed_bits(std::uint64_t bits, unsigned width) {
    const auto sign_shift = 8 * width - 1;
    const auto sign = std::uint64_t{1} << sign_shift;
    if (!(bits & sign)) return static_cast<std::int64_t>(bits);
    const auto mask = sign | (sign - 1);
    return -1 - static_cast<std::int64_t>((~bits) & mask);
  }

  std::string string(std::size_t count) {
    require(count);
    const auto* data = reinterpret_cast<const char*>(bytes_.data() + offset_);
    const std::string_view text(data, count);
    if (!valid_utf8(text)) throw std::runtime_error("invalid MessagePack UTF-8 string");
    offset_ += count;
    return std::string(text);
  }

  Value binary(std::size_t count) {
    require(count);
    const auto* data = bytes_.data() + offset_;
    offset_ += count;
    return Value::Binary(data, data + count);
  }

  Value array(std::size_t count, std::size_t depth) {
    require(count);
    Value::Array array;
    for (std::size_t index = 0; index < count; ++index) {
      array.push_back(read(depth + 1));
    }
    return array;
  }

  Value map(std::size_t count, std::size_t depth) {
    if (count > remaining() / 2) throw std::runtime_error("truncated MessagePack map");
    Value::Map map;
    for (std::size_t index = 0; index < count; ++index) {
      const auto key_value = read(depth + 1);
      const auto* key = key_value.get_if<std::string>();
      if (!key) throw std::runtime_error("local IPC map keys must be strings");
      auto value = read(depth + 1);
      if (!map.emplace(*key, std::move(value)).second) {
        throw std::runtime_error("duplicate key in local IPC map");
      }
    }
    return map;
  }

  Value read(std::size_t depth) {
    if (depth > kMaxDepth) throw std::runtime_error("MessagePack nesting exceeds limit");
    const auto tag = big_endian(1);
    if (tag <= 0x7f) return tag;
    if ((tag & 0xf0) == 0x80) return map(tag & 0x0f, depth);
    if ((tag & 0xf0) == 0x90) return array(tag & 0x0f, depth);
    if ((tag & 0xe0) == 0xa0) return string(tag & 0x1f);
    if (tag >= 0xe0) return signed_bits(tag, 1);
    switch (tag) {
      case 0xc0: return nullptr;
      case 0xc2: return false;
      case 0xc3: return true;
      case 0xc4: return binary(big_endian(1));
      case 0xc5: return binary(big_endian(2));
      case 0xc6: return binary(big_endian(4));
      case 0xca: return copy_bits<float>(static_cast<std::uint32_t>(big_endian(4)));
      case 0xcb: return copy_bits<double>(big_endian(8));
      case 0xcc: return big_endian(1);
      case 0xcd: return big_endian(2);
      case 0xce: return big_endian(4);
      case 0xcf: return big_endian(8);
      case 0xd0: return signed_bits(big_endian(1), 1);
      case 0xd1: return signed_bits(big_endian(2), 2);
      case 0xd2: return signed_bits(big_endian(4), 4);
      case 0xd3: return signed_bits(big_endian(8), 8);
      case 0xd9: return string(big_endian(1));
      case 0xda: return string(big_endian(2));
      case 0xdb: return string(big_endian(4));
      case 0xdc: return array(big_endian(2), depth);
      case 0xdd: return array(big_endian(4), depth);
      case 0xde: return map(big_endian(2), depth);
      case 0xdf: return map(big_endian(4), depth);
      default: throw std::runtime_error("unsupported MessagePack type");
    }
  }

  const Value::Binary& bytes_;
  std::size_t offset_ = 0;
};

[[noreturn]] inline void system_failure(const char* action) {
  throw std::system_error(errno, std::generic_category(), action);
}

class FileDescriptor {
 public:
  explicit FileDescriptor(int fd) : fd_(fd) {}
  ~FileDescriptor() { if (fd_ >= 0) ::close(fd_); }
  FileDescriptor(const FileDescriptor&) = delete;
  FileDescriptor& operator=(const FileDescriptor&) = delete;

  int get() const { return fd_; }
  int release() { return std::exchange(fd_, -1); }

 private:
  int fd_;
};

}  // namespace detail

inline Value::Binary encode(const Value& value, std::size_t max_bytes = kMaxPacketBytes) {
  return detail::Encoder(std::min(max_bytes, kMaxPacketBytes)).encode(value);
}

inline Value decode(const Value::Binary& bytes) {
  if (bytes.empty() || bytes.size() > kMaxPacketBytes) {
    throw std::runtime_error("invalid local IPC packet size");
  }
  return detail::Decoder(bytes).decode();
}

inline bool is_snapshot_request(const Value& value) {
  const auto* request = value.get_if<Value::Map>();
  if (!request || request->size() != 2) return false;
  const auto* operation = value.find("operation");
  const auto* schema_version = value.find("schema_version");
  if (!operation || !schema_version) return false;
  const auto* name = operation->get_if<std::string>();
  const auto* unsigned_version = schema_version->get_if<std::uint64_t>();
  const auto* signed_version = schema_version->get_if<std::int64_t>();
  return name && *name == "snapshot" &&
         ((unsigned_version && *unsigned_version == 1) ||
          (signed_version && *signed_version == 1));
}

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
inline constexpr auto kPacketTimeout = std::chrono::milliseconds(200);

inline Deadline packet_deadline() { return Clock::now() + kPacketTimeout; }

namespace detail {

inline Clock::duration time_remaining(Deadline deadline) {
  const auto now = Clock::now();
  if (now >= deadline) {
    throw std::system_error(std::make_error_code(std::errc::timed_out), "local IPC");
  }
  return deadline - now;
}

inline void wait_ready(int fd, short events, Deadline deadline) {
  pollfd socket{fd, events, 0};
  for (;;) {
    const auto remaining = time_remaining(deadline);
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(remaining);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(remaining - seconds);
    const timespec timeout{static_cast<time_t>(seconds.count()), static_cast<long>(ns.count())};
    const auto ready = ::ppoll(&socket, 1, &timeout, nullptr);
    if (ready > 0) return;
    if (ready < 0 && errno != EINTR) system_failure("poll local IPC");
  }
}

inline bool receive_exact(int fd, std::uint8_t* output, std::size_t size, Deadline deadline) {
  std::size_t offset = 0;
  while (offset < size) {
    time_remaining(deadline);
    const auto count = ::recv(fd, output + offset, size - offset, MSG_DONTWAIT);
    if (count > 0) {
      offset += static_cast<std::size_t>(count);
    } else if (count == 0) {
      if (offset == 0) return false;
      throw std::runtime_error("local IPC connection ended mid-packet");
    } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
      wait_ready(fd, POLLIN, deadline);
    } else if (errno != EINTR) {
      system_failure("read local IPC");
    }
  }
  return true;
}

inline void send_exact(int fd, const std::uint8_t* input, std::size_t size, Deadline deadline) {
  std::size_t offset = 0;
  while (offset < size) {
    time_remaining(deadline);
    const auto count = ::send(fd, input + offset, size - offset, MSG_DONTWAIT | MSG_NOSIGNAL);
    if (count > 0) {
      offset += static_cast<std::size_t>(count);
    } else if (count == 0) {
      throw std::runtime_error("local IPC write ended mid-packet");
    } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
      wait_ready(fd, POLLOUT, deadline);
    } else if (errno != EINTR) {
      system_failure("write local IPC");
    }
  }
}

inline int open_unix_socket() {
  const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (fd < 0) system_failure("open local IPC socket");
  return fd;
}

inline bool matches_socket(const struct stat& current, const struct stat& expected) {
  return S_ISSOCK(current.st_mode) && current.st_dev == expected.st_dev &&
         current.st_ino == expected.st_ino && current.st_uid == expected.st_uid;
}

}  // namespace detail

inline std::optional<Value> receive_packet(int fd, std::size_t max_bytes,
                                           Deadline deadline = packet_deadline()) {
  deadline = std::min(deadline, packet_deadline());
  std::array<std::uint8_t, 4> header{};
  if (!detail::receive_exact(fd, header.data(), header.size(), deadline)) return std::nullopt;
  std::uint32_t size = 0;
  for (const auto byte : header) size = (size << 8) | byte;
  if (size == 0 || size > std::min(max_bytes, kMaxPacketBytes)) {
    throw std::runtime_error("invalid local IPC packet size");
  }
  Value::Binary bytes(size);
  if (!detail::receive_exact(fd, bytes.data(), bytes.size(), deadline)) {
    throw std::runtime_error("local IPC packet ended early");
  }
  return decode(bytes);
}

inline void send_packet(int fd, const Value& value, Deadline deadline = packet_deadline()) {
  deadline = std::min(deadline, packet_deadline());
  const auto bytes = encode(value);
  const auto size = static_cast<std::uint32_t>(bytes.size());
  const std::array<std::uint8_t, 4> header{
      static_cast<std::uint8_t>(size >> 24), static_cast<std::uint8_t>(size >> 16),
      static_cast<std::uint8_t>(size >> 8), static_cast<std::uint8_t>(size)};
  detail::send_exact(fd, header.data(), header.size(), deadline);
  detail::send_exact(fd, bytes.data(), bytes.size(), deadline);
}

class UnixServer {
 public:
  explicit UnixServer(std::filesystem::path path)
      : path_(std::filesystem::absolute(std::move(path))) {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    const auto& name = path_.native();
    if (name.size() >= sizeof(address.sun_path) || name.find('\0') != std::string::npos ||
        path_.filename().empty() || path_.filename() == "." || path_.filename() == "..") {
      throw std::runtime_error("invalid local IPC socket path");
    }
    std::memcpy(address.sun_path, name.c_str(), name.size() + 1);
    const auto length = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + name.size() + 1);
    const auto parent = path_.parent_path();
    if (::mkdir(parent.c_str(), 0700) < 0 && errno != EEXIST) {
      if (errno != ENOENT) detail::system_failure("create local IPC directory");
      std::filesystem::create_directories(parent.parent_path());
      if (::mkdir(parent.c_str(), 0700) < 0 && errno != EEXIST) {
        detail::system_failure("create local IPC directory");
      }
    }
    const detail::FileDescriptor directory(
        ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    if (directory.get() < 0) detail::system_failure("open local IPC directory");
    struct stat attributes {};
    if (::fstat(directory.get(), &attributes) < 0) detail::system_failure("stat local IPC directory");
    if (attributes.st_uid != ::geteuid() || (attributes.st_mode & 0777) != 0700) {
      throw std::runtime_error("local IPC directory must be owned by the service and have mode 0700");
    }
    // Serialize native listeners across the interval between bind and listen.
    if (::flock(directory.get(), LOCK_EX | LOCK_NB) < 0) {
      detail::system_failure("lock local IPC directory");
    }
    detail::FileDescriptor listener(detail::open_unix_socket());
    remove_stale(address, length);
    if (::bind(listener.get(), reinterpret_cast<const sockaddr*>(&address), length) < 0) {
      detail::system_failure("bind local IPC socket");
    }
    try {
      if (::lstat(path_.c_str(), &identity_) < 0) detail::system_failure("stat local IPC socket");
      if (!S_ISSOCK(identity_.st_mode) || identity_.st_uid != ::geteuid()) {
        throw std::runtime_error("local IPC socket path changed during bind");
      }
      if (::chmod(path_.c_str(), 0600) < 0) detail::system_failure("set local IPC socket permissions");
      if (::listen(listener.get(), 8) < 0) detail::system_failure("listen on local IPC socket");
    } catch (...) {
      unlink_owned();
      throw;
    }
    fd_ = listener.release();
  }

  ~UnixServer() {
    unlink_owned();
    if (fd_ >= 0) ::close(fd_);
  }

  UnixServer(const UnixServer&) = delete;
  UnixServer& operator=(const UnixServer&) = delete;

  int fd() const { return fd_; }

  // The caller closes accepted descriptors. An empty queue or rejected peer returns -1.
  int accept_peer() const {
    const auto deadline = packet_deadline();
    for (;;) {
      detail::time_remaining(deadline);
      detail::FileDescriptor peer(::accept4(fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC));
      if (peer.get() < 0) {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED) return -1;
        detail::system_failure("accept local IPC connection");
      }
      struct ucred credentials {};
      socklen_t length = sizeof(credentials);
      if (::getsockopt(peer.get(), SOL_SOCKET, SO_PEERCRED, &credentials, &length) < 0) {
        detail::system_failure("read local IPC peer credentials");
      }
      if (length == sizeof(credentials) && credentials.uid == ::geteuid()) return peer.release();
      return -1;
    }
  }

 private:
  void remove_stale(const sockaddr_un& address, socklen_t length) const {
    struct stat original {};
    if (::lstat(path_.c_str(), &original) < 0) {
      if (errno == ENOENT) return;
      detail::system_failure("stat existing local IPC path");
    }
    if (!S_ISSOCK(original.st_mode) || original.st_uid != ::geteuid()) {
      throw std::runtime_error("local IPC path is occupied by a non-owned socket or another file");
    }

    const detail::FileDescriptor probe(detail::open_unix_socket());
    if (::connect(probe.get(), reinterpret_cast<const sockaddr*>(&address), length) == 0) {
      throw std::runtime_error("local IPC service is already listening");
    }
    // A full backlog can return EAGAIN on a live listener. Preserve that path.
    if (errno != ECONNREFUSED) detail::system_failure("probe existing local IPC socket");

    struct stat current {};
    if (::lstat(path_.c_str(), &current) < 0) {
      if (errno == ENOENT) return;
      detail::system_failure("recheck existing local IPC path");
    }
    if (!detail::matches_socket(current, original)) {
      throw std::runtime_error("local IPC socket path changed during stale check");
    }
    if (::unlink(path_.c_str()) < 0) detail::system_failure("remove stale local IPC socket");
  }

  void unlink_owned() const noexcept {
    struct stat current {};
    if (::lstat(path_.c_str(), &current) == 0 && detail::matches_socket(current, identity_)) {
      ::unlink(path_.c_str());
    }
  }

  std::filesystem::path path_;
  struct stat identity_ {};
  int fd_ = -1;
};

}  // namespace a1_ipc
