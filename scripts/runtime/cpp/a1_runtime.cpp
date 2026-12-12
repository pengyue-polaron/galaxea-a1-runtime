#include "a1_model.hpp"
#include "a1_planner.hpp"
#include "a1_trajectories.hpp"
#include "a1_serial_protocol.hpp"
#include "a1_serial_transport.hpp"
#include "a1_msgpack.hpp"
#include "a1_runtime_config.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <poll.h>
#include <sys/socket.h>
#include <sys/prctl.h>
#include <unistd.h>

int a1_protocol_selftest();

namespace {
namespace cfg = a1_runtime_config;
using a1_ipc::Value;
using a1_serial::A1SerialPort;
using a1_smooth::DOF;
using a1_smooth::DynamicsModel;
using a1_smooth::Mat4;
using a1_smooth::Vec6;
using Clock = std::chrono::steady_clock;

constexpr auto kPeriod = std::chrono::milliseconds(2);
constexpr auto kTxTimeout = std::chrono::milliseconds(20);
constexpr int kMaxConsecutiveTxTimeouts = 3;
constexpr auto kHalfAge = std::chrono::milliseconds(100);
constexpr std::size_t kControlRequestBytes = 4096;
volatile std::sig_atomic_t stop_requested = 0;

void stop_signal(int) { stop_requested = 1; }

double seconds(Clock::time_point time) {
  return std::chrono::duration<double>(time.time_since_epoch()).count();
}

struct Options {
  std::string device = cfg::kDevice;
  std::filesystem::path urdf = cfg::kUrdfPath;
  std::string profile = "normal";
  std::filesystem::path control, telemetry;
  bool readonly = false, self_test = false;
};

bool valid_profile(std::string_view value) {
  return value == "teleop" || value == "normal" || value == "fast" || value == "gentle";
}

std::filesystem::path process_directory() {
  if (const char* configured = std::getenv("A1_PROCESS_STATE_ROOT")) {
    std::string path(configured);
    const auto first = path.find_first_not_of(" \t\r\n");
    if (first != std::string::npos) {
      path = path.substr(first, path.find_last_not_of(" \t\r\n") - first + 1);
      if (path == "~" || path.rfind("~/", 0) == 0) {
        const char* home = std::getenv("HOME");
        if (!home) throw std::invalid_argument("cannot expand A1_PROCESS_STATE_ROOT");
        path.replace(0, 1, home);
      }
      return std::filesystem::weakly_canonical(path);
    }
  }
  const char* runtime = std::getenv("XDG_RUNTIME_DIR");
  return std::filesystem::weakly_canonical(
      std::filesystem::path(runtime ? runtime : "/tmp") /
      ("galaxea-a1-runtime-" + std::to_string(::getuid())));
}

Options parse_options(int argc, char** argv) {
  Options out;
  for (int i = 1; i < argc; ++i) {
    const std::string_view key(argv[i]);
    if (key == "--readonly") out.readonly = true;
    else if (key == "--self-test") out.self_test = true;
    else {
      if (++i == argc) throw std::invalid_argument("missing value for " + std::string(key));
      const std::string value(argv[i]);
      if (value.empty()) throw std::invalid_argument("empty CLI value");
      if (key == "--device") out.device = value;
      else if (key == "--urdf") out.urdf = value;
      else if (key == "--profile" && valid_profile(value)) out.profile = value;
      else if (key == "--control-socket") out.control = value;
      else if (key == "--telemetry-socket") out.telemetry = value;
      else throw std::invalid_argument("unknown option or invalid value for " + std::string(key));
    }
  }
  const auto root = process_directory();
  if (out.control.empty()) out.control = root / "a1-control.sock";
  if (out.telemetry.empty()) out.telemetry = root / "a1-telemetry.sock";
  return out;
}

bool matches_source(const std::filesystem::path& path, std::string_view expected) {
  std::ifstream file(path);
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (expected.substr(0, line.size()) != line) return false;
    expected.remove_prefix(line.size());
    if (!file.eof()) {
      if (expected.empty() || expected.front() != '\n') return false;
      expected.remove_prefix(1);
    }
  }
  return file.eof() && !file.bad() && expected.empty();
}

DynamicsModel load_model(const Options& options) {
  if (!matches_source(options.urdf, cfg::kUrdfSource)) {
    throw std::runtime_error("URDF differs from build input. Use build_a1_runtime.sh --urdf PATH.");
  }
  if (!matches_source(cfg::kSystemPath, cfg::kSystemSource)) {
    throw std::runtime_error("System configuration differs from build input. Rebuild the runtime.");
  }
  std::istringstream input(cfg::kModel);
  DynamicsModel model;
  if (!model.loadFromStream(input) || !model.lower.allFinite() || !model.upper.allFinite() ||
      (model.lower.array() >= model.upper.array()).any() || !model.effort_limits.allFinite() ||
      (model.effort_limits.array() <= 0.0).any()) {
    throw std::runtime_error("invalid A1 dynamics model");
  }
  for (const auto& joint : model.joints) {
    if (!joint.axis.allFinite() || !joint.origin_xyz.allFinite() ||
        !joint.origin_rot.allFinite() || !joint.com.allFinite() ||
        !joint.inertia_com.allFinite() || !std::isfinite(joint.mass) || joint.mass < 0.0) {
      throw std::runtime_error("invalid A1 dynamics joint");
    }
  }
  return model;
}

struct Target {
  Vec6 joints = Vec6::Zero();
  std::optional<double> gripper;
  double time = 0.0;
};

struct Observation {
  Vec6 joints = Vec6::Zero(), velocity = Vec6::Zero(), torque = Vec6::Zero();
  std::array<std::uint32_t, a1_serial::kMotorCount> errors{};
  double gripper = 0.0, time = 0.0;
};

bool joints_in_limits(const Vec6& joints, const DynamicsModel& model) {
  return joints.allFinite() && (joints.array() >= model.lower.array()).all() &&
         (joints.array() <= model.upper.array()).all();
}

bool valid_stroke(double value) {
  return std::isfinite(value) && value >= cfg::kGripperMin && value <= cfg::kGripperMax;
}

enum class State { locked, arming, active, fault };

const char* state_name(State state) {
  switch (state) {
    case State::locked: return "LOCKED";
    case State::arming: return "ARMING";
    case State::active: return "ACTIVE";
    case State::fault: return "FAULT";
  }
  return "FAULT";
}

bool idle_or_ok(std::uint32_t code) { return code == 0 || code == cfg::kIdleTimeout; }

class Relay {
 public:
  explicit Relay(bool readonly) : readonly_(readonly) { disarm(); }

  bool owns(pid_t pid, double now) const {
    return pid > 0 && pid == owner_ && now - lease_time_ <= cfg::kLeaseTimeout;
  }

  bool owned_by_other(pid_t pid, double now) const {
    return owner_ != pid && owns(owner_, now);
  }

  const char* command(pid_t pid, Target next, double now, const DynamicsModel& model) {
    if (owned_by_other(pid, now)) {
      return "command lease belongs to another process";
    }
    if (!joints_in_limits(next.joints, model) || (next.gripper && !valid_stroke(*next.gripper))) {
      if (owns(pid, now)) fault("invalid or out-of-range target");
      return "invalid or out-of-range target";
    }
    if (enabled_ && !owns(pid, now)) {
      fault("command lease expired");
    }
    owner_ = pid;
    lease_time_ = now;
    target_ = next;
    return nullptr;
  }

  const char* arm(pid_t pid, bool enable, double now) {
    if (!enable) {
      // A delayed client cleanup cannot revoke a newer command lease.
      if (owned_by_other(pid, now)) return "command lease belongs to another process";
      disarm();
      return nullptr;
    }
    if (readonly_) return "read-only serial port";
    if (!owns(pid, now)) return "fresh command lease required";
    if (now - target_.time > cfg::kInputAge) return "tracker command stale";
    if (enabled_) return nullptr;
    enabled_ = true;
    arming_since_ = now;
    state_ = State::arming;
    reason_ = "awaiting aligned feedback";
    return nullptr;
  }

  void evaluate(const Observation& obs, double now) {
    if (!enabled_) return;
    const char* blocked = nullptr;
    if (!owns(owner_, now)) blocked = "command lease expired";
    else if (obs.time == 0.0) blocked = "joint feedback unavailable";
    else if (now - target_.time > cfg::kInputAge) blocked = "tracker command stale";
    else if (now - obs.time > cfg::kStatusAge) blocked = "motor status stale";
    else if (now - obs.time > cfg::kInputAge) blocked = "joint feedback stale";
    else if (!obs.joints.allFinite()) blocked = "non-finite joint feedback";
    else if (!std::all_of(obs.errors.begin(), obs.errors.begin() + DOF, idle_or_ok)) {
      blocked = "arm motor errors";
    } else if (target_.gripper &&
               (obs.errors.back() & ~(cfg::kIdleTimeout | cfg::kGripperIgnore))) {
      fault("gripper motor error");
      return;
    }
    if (blocked) {
      if (state_ == State::active || now - arming_since_ > cfg::kArmingTimeout) {
        fault(blocked);
      } else {
        state_ = State::arming;
        reason_ = blocked;
      }
      return;
    }
    if (state_ == State::arming &&
        (target_.joints - obs.joints).cwiseAbs().maxCoeff() > cfg::kAlignment) {
      fault("initial command error exceeds alignment tolerance");
      return;
    }
    state_ = State::active;
    reason_ = "";
  }

  void fault(const char* reason) {
    enabled_ = false;
    state_ = State::fault;
    reason_ = reason;
    owner_ = 0;
  }

  void disarm() {
    enabled_ = false;
    owner_ = 0;
    state_ = State::locked;
    reason_ = readonly_ ? "read-only" : "locked";
  }

  bool enabled() const { return enabled_; }
  bool active() const { return state_ == State::active; }
  State state() const { return state_; }
  const char* reason() const { return reason_; }
  const Target& target() const { return target_; }

 private:
  bool readonly_, enabled_ = false;
  State state_ = State::locked;
  const char* reason_ = "locked";
  pid_t owner_ = 0;
  double lease_time_ = 0.0, arming_since_ = 0.0;
  Target target_{};
};

class OptControl {
 public:
  OptControl(const DynamicsModel& model, std::string profile)
      : model_(model), profile_(std::move(profile)), limits_(model.profile(profile_)),
        kp_(model.ctrl.kp_base), kd_(model.ctrl.kd_base),
        nominal_mass_((model.massMatrixDiag(model.ctrl.q_nominal) + model.ctrl.i_rotor).cwiseMax(1e-3)),
        torque_cap_(model.ctrl.max_tff_effort_fraction * model.effort_limits) {}

  void set_profile(const std::string& name) {
    profile_ = name;
    limits_ = model_.profile(name);
  }

  void reset(const Vec6& joints) {
    p_ = joints.cwiseMax(model_.lower).cwiseMin(model_.upper);
    v_.setZero();
    a_.setZero();
    dob_.setZero();
    target_ = last_raw_ = p_;
    last_target_ = 0.0;
    trajectory_.reset();
  }

  void request_target(const Target& input) {
    const double dt = last_target_ > 0.0 ? input.time - last_target_ : 1.0;
    const double step_previous = (input.joints - last_raw_).cwiseAbs().maxCoeff();
    const double step_current = (input.joints - p_).cwiseAbs().maxCoeff();
    if (step_previous < 1e-4) {
      if (trajectory_) last_target_ = input.time;
      else if (dt > 0.025) target_ = input.joints;
      return;
    }
    last_raw_ = input.joints;
    last_target_ = input.time;
    if (profile_ != "teleop" &&
        (step_previous > 0.22 || (dt > 0.35 && step_current > 0.12))) {
      if (v_.cwiseAbs().maxCoeff() < 0.03 && a_.cwiseAbs().maxCoeff() < 0.15) {
        trajectory_ = std::make_unique<a1_smooth::SCurveJointTraj>(p_, input.joints, limits_, 0.16);
      } else {
        trajectory_ = std::make_unique<a1_smooth::QuinticJointTraj>(
            p_, v_, a_, input.joints, limits_, model_.lower, model_.upper, 0.16);
      }
      trajectory_time_ = 0.0;
      target_ = input.joints;
      return;
    }
    trajectory_.reset();
    if (dt > 0.001 && dt < 0.2) {
      const double tau = profile_ == "teleop" ? 0.006 : 0.025;
      const double beta = std::clamp(dt / (dt + tau), 0.25, 0.92);
      target_ = (1.0 - beta) * target_ + beta * input.joints;
    } else {
      target_ = input.joints;
    }
  }

  Vec6 step(const Vec6& measured, double dt) {
    if (trajectory_) {
      trajectory_time_ += dt;
      trajectory_->eval(trajectory_time_, p_, v_, a_);
      p_ = p_.cwiseMax(model_.lower).cwiseMin(model_.upper);
      if (trajectory_time_ >= trajectory_->duration()) trajectory_.reset();
    } else {
      a1_smooth::stepStreamBraking(target_, p_, v_, a_, limits_, model_.lower, model_.upper,
                                  dt, profile_ == "teleop");
    }
    const auto& cp = model_.ctrl;
    const Vec6 error = p_ - measured;
    if (error.cwiseAbs().maxCoeff() < cp.dob_max_track_err_rad) {
      for (int i = 0; i < DOF; ++i) {
        const double e = std::abs(error[i]) > cp.dob_deadband_rad
            ? error[i] - std::copysign(cp.dob_deadband_rad, error[i]) : 0.0;
        dob_[i] += (cp.dob_ki[i] * e - cp.dob_leak_rate * dob_[i]) * dt;
        dob_[i] = std::clamp(dob_[i], -cp.dob_max[i], cp.dob_max[i]);
      }
    } else {
      dob_ *= std::exp(-dt / 0.15);
    }

    Vec6 friction;
    for (int i = 0; i < DOF; ++i) {
      friction[i] = cp.f_coulomb[i] * std::tanh(v_[i] / std::max(cp.coulomb_vel_scale, 0.01)) +
                    cp.b_viscous[i] * v_[i] + cp.i_rotor[i] * a_[i];
    }
    if ((tick_++ % 5) == 0) {
      const Vec6 mass = (model_.massMatrixDiag(p_) + cp.i_rotor).cwiseMax(1e-3);
      for (int i = 0; i < DOF; ++i) {
        const double ratio = std::clamp(mass[i] / nominal_mass_[i], 0.80, 1.15);
        kp_[i] = 0.85 * kp_[i] + 0.15 * (cp.kp_base[i] * ratio);
        kd_[i] = 0.85 * kd_[i] + 0.15 * (cp.kd_base[i] * std::sqrt(ratio));
      }
    }
    return (model_.rnea(p_, v_, a_, true) + friction + dob_)
        .cwiseMax(-torque_cap_).cwiseMin(torque_cap_);
  }

  const std::string& profile() const { return profile_; }
  const Vec6& position() const { return p_; }
  const Vec6& velocity() const { return v_; }
  const Vec6& kp() const { return kp_; }
  const Vec6& kd() const { return kd_; }

 private:
  const DynamicsModel& model_;
  std::string profile_;
  a1_smooth::MotionLimits limits_;
  Vec6 kp_, kd_, nominal_mass_, torque_cap_;
  Vec6 p_ = Vec6::Zero(), v_ = Vec6::Zero(), a_ = Vec6::Zero(), dob_ = Vec6::Zero();
  Vec6 target_ = Vec6::Zero(), last_raw_ = Vec6::Zero();
  double last_target_ = 0.0, trajectory_time_ = 0.0;
  std::uint64_t tick_ = 0;
  std::unique_ptr<a1_smooth::Trajectory> trajectory_;
};

struct Snapshot {
  Observation measured;
  Target requested;
  Vec6 staged = Vec6::Zero(), forwarded = Vec6::Zero();
  double staged_time = 0.0, forwarded_time = 0.0, gripper_time = 0.0;
  double forwarded_gripper = 0.0, hz = 0.0;
  State relay = State::locked;
  const char* reason = "locked";
  std::array<char, 8> profile{};
  bool enabled = false, readonly = false;
  std::uint64_t packets = 0, merges = 0, rx_errors = 0, bad_crc = 0, bad_packet = 0;
  std::uint64_t tx_frames = 0, tx_errors = 0;
};

class SnapshotSlot {
 public:
  bool publish(const Snapshot& snapshot) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock) return false;
    snapshot_ = snapshot;
    return true;
  }

  Snapshot read() {
    std::lock_guard lock(mutex_);
    return snapshot_;
  }

 private:
  std::mutex mutex_;
  Snapshot snapshot_;
};

enum class Operation { arm, command, invalid_command, set_profile, function };
struct Request {
  Operation op{};
  pid_t pid = 0;
  Target target;
  std::string profile;
  bool enable = false;
  std::uint8_t code = 0;
};

class Mailbox {
 public:
  struct Work {
    Request request;
    Clock::time_point deadline;
    const char* error = nullptr;
    bool complete = false;
  };

  const char* submit(Request request, Clock::time_point deadline) {
    auto work = std::make_shared<Work>(Work{std::move(request), deadline});
    std::unique_lock lock(mutex_);
    pending_ = work;
    if (!done_.wait_until(lock, deadline, [&] { return work->complete; })) {
      if (pending_ == work) pending_.reset();
      return "control request timed out";
    }
    return work->error;
  }

  std::shared_ptr<Work> take() {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock || !pending_) return {};
    auto work = std::move(pending_);
    if (Clock::now() >= work->deadline) return {};
    return work;
  }

  // One completion awaiting acknowledgment at most. Retry on the next tick if
  // the listener holds its lock while entering or leaving the timed wait.
  bool finish(const std::shared_ptr<Work>& work, const char* error) {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock) return false;
    work->error = error;
    work->complete = true;
    done_.notify_one();
    return true;
  }

 private:
  std::mutex mutex_;
  std::condition_variable done_;
  std::shared_ptr<Work> pending_;
};

template <class Range>
Value::Array array_values(const Range& range) {
  Value::Array result;
  for (const auto& item : range) result.emplace_back(item);
  return result;
}

Value::Array joint_values(const Vec6& joints) {
  return Value::Array(joints.data(), joints.data() + DOF);
}

Value signal(double at, Value::Array values) {
  return Value::Map{{"received_at_s", at}, {"source_stamp_ns", 0}, {"values", std::move(values)}};
}

Value::Map pose(double at, const Mat4& transform) {
  Eigen::Quaterniond rotation(transform.block<3, 3>(0, 0));
  rotation.normalize();
  if (rotation.w() < 0.0) rotation.coeffs() = -rotation.coeffs();
  return {{"received_at_s", at}, {"source_stamp_ns", 0},
          {"position", Value::Array{transform(0, 3), transform(1, 3), transform(2, 3)}},
          {"quaternion", Value::Array{rotation.x(), rotation.y(), rotation.z(), rotation.w()}}};
}

Value transform_sample(double at, const char* parent, const char* child, bool fixed,
                       const Mat4& transform) {
  auto result = pose(at, transform);
  result.emplace("parent", parent);
  result.emplace("child", child);
  result.emplace("static", fixed);
  return result;
}

Value diagnostic(const char* name, int level, std::string message, Value::Map values = {}) {
  return Value::Map{{"name", name}, {"level", level}, {"message", std::move(message)},
                    {"values", std::move(values)}, {"hardware_id", "galaxea-a1"}};
}

std::string relay_json(const Snapshot& s, double now) {
  std::ostringstream out;
  const auto age = [now](double at) { return std::max(0.0, now - at); };
  out << std::fixed << std::setprecision(3)
      << "{\"state\":\"" << state_name(s.relay) << "\",\"reason\":\"" << s.reason
      << "\",\"enabled_requested\":" << (s.enabled ? "true" : "false")
      << ",\"joint_age_s\":" << age(s.measured.time)
      << ",\"source_age_s\":" << age(s.requested.time)
      << ",\"status_age_s\":" << age(s.measured.time)
      << ",\"joint_count\":" << (s.measured.time > 0.0 ? DOF : 0)
      << ",\"source_count\":" << (s.requested.time > 0.0 ? DOF : 0)
      << ",\"gripper_age_s\":";
  if (s.requested.gripper) out << age(s.requested.time);
  else out << "null";
  out << ",\"gripper_forwarding\":"
      << (s.relay == State::active && s.requested.gripper && s.gripper_time >= s.requested.time
              ? "true" : "false")
      << ",\"motor_error_codes\":[";
  if (s.measured.time > 0.0) {
    for (std::size_t i = 0; i < s.measured.errors.size(); ++i) {
      if (i) out << ',';
      out << s.measured.errors[i];
    }
  }
  out << "]}";
  return out.str();
}

Value::Map telemetry(const Snapshot& s, const DynamicsModel& model, double now) {
  Value::Array names;
  for (const auto& joint : model.joints) names.emplace_back(joint.name);
  Value::Map signals;
  Value eef, motor_status;
  Value::Array transforms;
  for (const auto& fixed : cfg::kFixedTransforms) {
    const auto& rpy = fixed.rpy;
    Mat4 tf = Mat4::Identity();
    tf.block<3, 3>(0, 0) =
        (Eigen::AngleAxisd(rpy[2], Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(rpy[1], Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(rpy[0], Eigen::Vector3d::UnitX())).toRotationMatrix();
    tf.block<3, 1>(0, 3) = Eigen::Vector3d(fixed.xyz.data());
    transforms.push_back(transform_sample(now, fixed.parent, fixed.child, true, tf));
  }
  Value::Map motor_values;
  std::string motor_message;
  if (s.measured.time > 0.0) {
    signals.emplace("measured_joints", signal(s.measured.time, joint_values(s.measured.joints)));
    if (valid_stroke(s.measured.gripper)) {
      signals.emplace("measured_gripper", signal(s.measured.time, {s.measured.gripper}));
    }
    motor_status = Value::Map{{"received_at_s", s.measured.time}, {"source_stamp_ns", 0},
                              {"error_codes", array_values(s.measured.errors)}};
    auto eef_pose = pose(s.measured.time, model.fk(s.measured.joints));
    eef_pose.emplace("frame_id", cfg::kBaseLink);
    eef = std::move(eef_pose);
    for (int i = 0; i < DOF; ++i) {
      const auto& joint = model.joints[i];
      Mat4 tf = Mat4::Identity();
      tf.block<3, 3>(0, 0) = joint.origin_rot * a1_smooth::rotAxisAngle(joint.axis, s.measured.joints[i]);
      tf.block<3, 1>(0, 3) = joint.origin_xyz;
      transforms.push_back(transform_sample(s.measured.time,
          i == 0 ? cfg::kBaseLink : cfg::kLinkNames[i - 1], cfg::kLinkNames[i], false, tf));
    }
    for (std::size_t i = 0; i < s.measured.errors.size(); ++i) {
      const auto code = s.measured.errors[i];
      motor_values.emplace("motor_" + std::to_string(i + 1) + "_error", std::to_string(code));
      const bool gripper = i == DOF;
      const bool valid = gripper ? (code & ~(cfg::kIdleTimeout | cfg::kGripperIgnore)) == 0
                                 : idle_or_ok(code);
      if (!valid) {
        if (!motor_message.empty()) motor_message += ", ";
        motor_message += (gripper ? "gripper" : "J" + std::to_string(i + 1));
        motor_message += "=" + std::to_string(code);
      }
    }
  }
  if (s.requested.time > 0.0) {
    signals.emplace("requested_joints", signal(s.requested.time, joint_values(s.requested.joints)));
    if (s.requested.gripper) {
      signals.emplace("requested_gripper", signal(s.requested.time, {*s.requested.gripper}));
    }
  }
  if (s.staged_time > 0.0) {
    signals.emplace("staged_joints", signal(s.staged_time, joint_values(s.staged)));
  }
  if (s.forwarded_time > 0.0) {
    auto action = signal(s.forwarded_time, joint_values(s.forwarded));
    signals.emplace("forwarded_joints", action);
    signals.emplace("action", std::move(action));
  }
  if (s.gripper_time > 0.0) {
    auto action = signal(s.gripper_time, {s.forwarded_gripper});
    signals.emplace("forwarded_gripper", action);
    signals.emplace("gripper_action", std::move(action));
  }

  const auto relay_name = state_name(s.relay);
  const int relay_level = s.relay == State::fault ? 2 : s.relay == State::arming ? 1 : 0;
  std::string relay_message = relay_name;
  if (*s.reason) relay_message += std::string(": ") + s.reason;
  const bool motors_stale = s.measured.time == 0.0 || now - s.measured.time > cfg::kStatusAge;
  const bool motors_ok = !motors_stale && motor_message.empty();
  Value::Array diagnostics{
      diagnostic("A1/Relay", relay_level, std::move(relay_message),
                 {{"state", relay_name}, {"reason", s.reason}}),
      diagnostic("A1/Motors", motors_ok ? 0 : 2,
                 motors_stale ? "motor status unavailable or stale" :
                     motors_ok ? "motor status healthy" : "motor errors: " + motor_message,
                 std::move(motor_values)),
      diagnostic("A1/Telemetry", 0, "read-only telemetry healthy"),
  };
  return {{"schema_version", 1}, {"captured_at_s", now}, {"joint_names", std::move(names)},
          {"signals", std::move(signals)}, {"eef_pose", std::move(eef)},
          {"transforms", std::move(transforms)}, {"motor_status", std::move(motor_status)},
          {"relay_status", Value::Map{{"received_at_s", now}, {"payload", relay_json(s, now)}}},
          {"diagnostics", std::move(diagnostics)}};
}

Value status(const Snapshot& s, const DynamicsModel& model, const char* error = nullptr) {
  auto out = telemetry(s, model, seconds(Clock::now()));
  out.emplace("ok", !error);
  if (error) out.emplace("error", error);
  out.emplace("relay_state", state_name(s.relay));
  out.emplace("profile", s.profile.data());
  out.emplace("readonly", s.readonly);
  out.emplace("hz", s.hz);
  out.emplace("motor_errors", s.measured.time > 0.0 ? array_values(s.measured.errors) : Value::Array{});
  out.emplace("joint_velocities", s.measured.time > 0.0 ? joint_values(s.measured.velocity) : Value::Array{});
  out.emplace("joint_torques", s.measured.time > 0.0 ? joint_values(s.measured.torque) : Value::Array{});
  out.emplace("counters", Value::Map{{"good_packets", s.packets}, {"merges", s.merges},
                                      {"rx_errors", s.rx_errors}, {"bad_crc", s.bad_crc},
                                      {"bad_packet", s.bad_packet}, {"tx_frames", s.tx_frames},
                                      {"tx_errors", s.tx_errors}});
  return out;
}

template <class T>
const T* get(const Value* value) { return value ? value->get_if<T>() : nullptr; }

double number(const Value& value) {
  if (auto n = value.get_if<double>()) return *n;
  if (auto n = value.get_if<float>()) return *n;
  if (auto n = value.get_if<std::int64_t>()) return static_cast<double>(*n);
  if (auto n = value.get_if<std::uint64_t>()) return static_cast<double>(*n);
  throw std::invalid_argument("expected numeric input");
}

Request parse_request(const Value& value, pid_t pid) {
  const auto* map = value.get_if<Value::Map>();
  const auto* op = get<std::string>(value.find("op"));
  if (!map || !op) throw std::invalid_argument("expected control operation");
  Request result{};
  result.pid = pid;
  if (*op == "arm" && map->size() == 2) {
    const auto* enable = get<bool>(value.find("enable"));
    if (!enable) throw std::invalid_argument("enable must be a boolean");
    result.op = Operation::arm;
    result.enable = *enable;
  } else if (*op == "set_profile" && map->size() == 2) {
    const auto* profile = get<std::string>(value.find("profile"));
    if (!profile || !valid_profile(*profile)) throw std::invalid_argument("unknown profile");
    result.op = Operation::set_profile;
    result.profile = *profile;
  } else if (*op == "command" && map->size() == 3) {
    result.op = Operation::command;
    const auto* joints = get<Value::Array>(value.find("joints"));
    const auto* gripper = value.find("gripper_mm");
    if (!joints || joints->size() != DOF || !gripper) {
      throw std::invalid_argument("expected six joints and gripper_mm");
    }
    for (int i = 0; i < DOF; ++i) result.target.joints[i] = number((*joints)[i]);
    if (!gripper->get_if<std::monostate>()) result.target.gripper = number(*gripper);
  } else if (*op == "function" && map->size() == 2) {
    const auto* code = value.find("code");
    if (!get<std::uint64_t>(code) && !get<std::int64_t>(code)) {
      throw std::invalid_argument("function code must be an integer");
    }
    const auto n = number(*code);
    if (n < 1 || n > 4) throw std::invalid_argument("function code must be 1 through 4");
    result.op = Operation::function;
    result.code = static_cast<std::uint8_t>(n);
  } else {
    throw std::invalid_argument("unknown operation or incorrect fields");
  }
  return result;
}

class Listeners {
 public:
  Listeners(const Options& options, const DynamicsModel& model, SnapshotSlot& slot, Mailbox& mailbox)
      : control_(options.control), telemetry_(options.telemetry),
        model_(model), slot_(slot), mailbox_(mailbox) {
    try {
      control_worker_ = std::thread([this] { serve(control_, false); });
      telemetry_worker_ = std::thread([this] { serve(telemetry_, true); });
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ~Listeners() { shutdown(); }
  bool control_failed() const { return control_failed_.load(); }

 private:
  void shutdown() {
    stopping_.store(true);
    if (control_worker_.joinable()) control_worker_.join();
    if (telemetry_worker_.joinable()) telemetry_worker_.join();
  }

  void serve(a1_ipc::UnixServer& server, bool read_only) {
    try {
      while (!stopping_.load()) {
        pollfd descriptor{server.fd(), POLLIN, 0};
        const int ready = ::poll(&descriptor, 1, 20);
        if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0 || (descriptor.revents & (POLLERR | POLLHUP | POLLNVAL))) {
          throw std::runtime_error("IPC listener poll failed");
        }
        const int peer = server.accept_peer();
        if (peer < 0) continue;
        const auto deadline = a1_ipc::packet_deadline();
        try {
          auto input = a1_ipc::receive_packet(peer, read_only ? a1_ipc::kMaxTelemetryRequestBytes
                                                            : kControlRequestBytes, deadline);
          if (input) {
            if (read_only) {
              const auto* shorthand = get<std::string>(input->find("request"));
              const auto* map = input->get_if<Value::Map>();
              if (a1_ipc::is_snapshot_request(*input) ||
                  (shorthand && *shorthand == "snapshot" && map->size() == 1)) {
                a1_ipc::send_packet(peer, telemetry(slot_.read(), model_, seconds(Clock::now())), deadline);
              }
            } else {
              const auto* op = get<std::string>(input->find("op"));
              const bool status_only = op && *op == "status" && input->get_if<Value::Map>()->size() == 1;
              const char* error = nullptr;
              if (!status_only) {
                ucred credentials{};
                socklen_t size = sizeof(credentials);
                if (::getsockopt(peer, SOL_SOCKET, SO_PEERCRED, &credentials, &size) != 0 ||
                    size != sizeof(credentials) || credentials.pid <= 0) {
                  throw std::runtime_error("control peer credentials unavailable");
                }
                Request request;
                try {
                  request = parse_request(*input, credentials.pid);
                } catch (const std::invalid_argument&) {
                  if (!op || *op != "command") throw;
                  request.op = Operation::invalid_command;
                  request.pid = credentials.pid;
                }
                error = mailbox_.submit(std::move(request), deadline);
              }
              a1_ipc::send_packet(peer, status(slot_.read(), model_, error), deadline);
            }
          }
        } catch (const std::exception& error) {
          if (!read_only && Clock::now() < deadline) {
            try {
              a1_ipc::send_packet(peer, Value::Map{{"ok", false}, {"error", error.what()}}, deadline);
            } catch (const std::exception&) {}
          }
        }
        ::close(peer);
      }
    } catch (const std::exception& error) {
      std::cerr << (read_only ? "A1 telemetry" : "A1 control") << " listener failed: " << error.what() << '\n';
      if (!read_only) control_failed_.store(true);
    }
  }

  a1_ipc::UnixServer control_, telemetry_;
  const DynamicsModel& model_;
  SnapshotSlot& slot_;
  Mailbox& mailbox_;
  std::atomic<bool> stopping_{false}, control_failed_{false};
  std::thread control_worker_, telemetry_worker_;
};

void update_observation(Observation& observed, const a1_serial::Feedback& feedback, double now) {
  for (int i = 0; i < DOF; ++i) {
    const auto& motor = feedback.motors[i];
    observed.joints[i] = motor.position;
    observed.velocity[i] = motor.velocity;
    observed.torque[i] = motor.torque;
  }
  for (std::size_t i = 0; i < observed.errors.size(); ++i) {
    observed.errors[i] = feedback.motors[i].error;
  }
  observed.gripper = a1_serial::g2_stroke_mm(feedback.motors.back().position);
  observed.time = now;
}

bool write_controls(A1SerialPort& serial, OptControl& controller, const Target& command,
                    Snapshot& snapshot, const DynamicsModel& model, double dt,
                    int& consecutive_tx_timeouts) {
  const Vec6 torque = controller.step(snapshot.measured.joints, dt);
  const auto& raw_pos = controller.position();
  const auto& vel = controller.velocity();
  const auto& kp = controller.kp();
  const auto& kd = controller.kd();
  if (!raw_pos.allFinite() || !vel.allFinite() || !kp.allFinite() || !kd.allFinite() ||
      !torque.allFinite() || (kp.array() < 0.0).any() || (kd.array() < 0.0).any()) {
    return false;
  }
  const Vec6 pos = raw_pos.cwiseMax(model.lower).cwiseMin(model.upper);
  snapshot.staged = pos;
  snapshot.staged_time = snapshot.measured.time;

  enum class SendOutcome { ok, transient_timeout, fatal };
  const auto send_one = [&](const a1_serial::ControlFrame& frame) -> SendOutcome {
    if (stop_requested) return SendOutcome::ok;
    // Match vendor SerialInterface::writeData: one 17-byte write() per motor frame so each
    // USB-CDC bulk transfer stays strictly <= 64-byte Full-Speed MaxPacketSize.
    const auto result = serial.write_all(frame.data(), frame.size(), Clock::now() + kTxTimeout);
    if (result == A1SerialPort::Result::ok) {
      consecutive_tx_timeouts = 0;
      ++snapshot.tx_frames;
      return SendOutcome::ok;
    }
    ++snapshot.tx_errors;
    if (result == A1SerialPort::Result::timeout) {
      if (++consecutive_tx_timeouts < kMaxConsecutiveTxTimeouts) {
        return SendOutcome::transient_timeout;
      }
    }
    return SendOutcome::fatal;
  };
  for (int i = 0; i < DOF; ++i) {
    const auto frame = a1_serial::encode_arm_mit(static_cast<std::uint8_t>(i + 1), {
        static_cast<float>(pos[i]), static_cast<float>(vel[i]), static_cast<float>(torque[i]),
        static_cast<float>(kp[i]), static_cast<float>(kd[i])
    });
    const auto outcome = send_one(frame);
    if (outcome == SendOutcome::fatal) return false;
    if (outcome == SendOutcome::transient_timeout) return true;
  }
  const double now = seconds(Clock::now());
  const bool send_gripper =
      command.gripper &&
      (snapshot.gripper_time == 0.0 || now - snapshot.gripper_time >= 0.02 ||
       std::abs(static_cast<float>(*command.gripper) - snapshot.forwarded_gripper) > 1e-4f);
  if (send_gripper) {
    const auto frame = a1_serial::encode_gripper_g2_position(static_cast<float>(*command.gripper));
    const auto outcome = send_one(frame);
    if (outcome == SendOutcome::fatal) return false;
    if (outcome == SendOutcome::transient_timeout) return true;
    snapshot.forwarded_gripper = static_cast<float>(*command.gripper);
    snapshot.gripper_time = now;
  }
  snapshot.forwarded = pos.cast<float>().cast<double>();
  snapshot.forwarded_time = now;
  return true;
}

void copy_state(Snapshot& snapshot, const Relay& relay, const OptControl& control) {
  snapshot.requested = relay.target();
  snapshot.relay = relay.state();
  snapshot.reason = relay.reason();
  snapshot.enabled = relay.enabled();
  std::copy(control.profile().begin(), control.profile().end(), snapshot.profile.begin());
  snapshot.profile[control.profile().size()] = '\0';
}

int run(const Options& options, const DynamicsModel& model) {
  A1SerialPort serial(options.device, options.readonly);
  Relay relay(options.readonly);
  OptControl controller(model, options.profile);
  Snapshot snapshot;
  snapshot.readonly = options.readonly;
  SnapshotSlot slot;
  Mailbox mailbox;
  copy_state(snapshot, relay, controller);
  slot.publish(snapshot);
  Listeners listeners(options, model, slot, mailbox);
  a1_serial::FeedbackMerger merger;
  Clock::time_point last_packet{};
  double last_control = 0.0;
  double applied_target = 0.0;
  double rate_since = seconds(Clock::now());
  std::uint64_t rate_merges = 0;
  int consecutive_tx_timeouts = 0;
  std::shared_ptr<Mailbox::Work> completion;
  const char* error = nullptr;

  while (!stop_requested && !listeners.control_failed()) {
    std::optional<a1_serial::Feedback> feedback;
    const auto deadline = Clock::now() + kPeriod;
    while (!stop_requested && Clock::now() < deadline && !feedback) {
      a1_serial::FeedbackPacket packet{};
      const auto result = serial.read_packet(packet, deadline);
      if (result == A1SerialPort::Result::timeout) break;
      if (result == A1SerialPort::Result::io_error) {
        relay.fault("serial read failed");
        ++snapshot.rx_errors;
        copy_state(snapshot, relay, controller);
        slot.publish(snapshot);
        std::cerr << "A1 serial read failed, errno " << serial.error_number() << '\n';
        return 1;
      }
      ++snapshot.packets;
      const auto received = Clock::now();
      if (received - last_packet > kHalfAge) merger.reset();
      last_packet = received;
      feedback = merger.push(packet);
    }
    snapshot.bad_crc = serial.bad_crc();
    snapshot.bad_packet = serial.bad_packet();
    const double now = seconds(Clock::now());
    if (feedback) {
      update_observation(snapshot.measured, *feedback, now);
      ++snapshot.merges;
      ++rate_merges;
    }
    if (now - rate_since >= 1.0) {
      snapshot.hz = static_cast<double>(rate_merges) / (now - rate_since);
      rate_merges = 0;
      rate_since = now;
    }

    if (stop_requested || listeners.control_failed()) break;
    const bool was_active = relay.active();
    relay.evaluate(snapshot.measured, now);
    if (!completion) {
      completion = mailbox.take();
      error = nullptr;
      if (completion) {
        Request& request = completion->request;
        switch (request.op) {
          case Operation::command:
            request.target.time = now;
            error = relay.command(request.pid, request.target, now, model);
            break;
          case Operation::arm:
            error = relay.arm(request.pid, request.enable, now);
            break;
          case Operation::invalid_command:
            error = "expected six numeric joints and a numeric or nil gripper_mm";
            if (relay.owns(request.pid, now)) relay.fault(error);
            break;
          case Operation::set_profile:
            if (relay.owned_by_other(request.pid, now)) {
              error = "command lease belongs to another process";
            } else {
              controller.set_profile(request.profile);
            }
            break;
          case Operation::function:
            if (!relay.active() || !relay.owns(request.pid, now)) {
              error = "function requires active relay and command lease";
            } else if (!stop_requested) {
              const auto frame = a1_serial::encode_function_frame(request.code);
              if (!frame || serial.write_all(*frame, Clock::now() + kTxTimeout) != A1SerialPort::Result::ok) {
                ++snapshot.tx_errors;
                relay.fault("function frame write failed");
                error = relay.reason();
              } else {
                ++snapshot.tx_frames;
                relay.disarm();
              }
            }
            break;
        }
      }
    }

    relay.evaluate(snapshot.measured, now);
    if (completion && completion->request.op == Operation::arm &&
        completion->request.enable && !error && relay.state() == State::fault) {
      error = relay.reason();
    }
    if (!relay.active()) {
      if (feedback && relay.target().time > 0.0) {
        const bool staged_hold =
            (relay.target().joints - snapshot.measured.joints).cwiseAbs().maxCoeff() <= 0.10;
        snapshot.staged = staged_hold ? relay.target().joints : snapshot.measured.joints;
        snapshot.staged_time = now;
      }
      if (was_active) {
        controller.reset(snapshot.measured.joints);
        last_control = 0.0;
        consecutive_tx_timeouts = 0;
      }
    } else {
      if (!was_active) {
        controller.reset(relay.target().joints);
        applied_target = relay.target().time;
        consecutive_tx_timeouts = 0;
      }
      if (applied_target != relay.target().time) {
        controller.request_target(relay.target());
        applied_target = relay.target().time;
      }
      if (feedback && !stop_requested) {
        const double dt = last_control > 0.0 ? std::clamp(now - last_control, 0.0005, 0.02)
                                            : std::chrono::duration<double>(kPeriod).count();
        last_control = now;
        if (!write_controls(serial, controller, relay.target(), snapshot, model, dt,
                            consecutive_tx_timeouts)) {
          relay.fault("staged output validation or serial write failed");
          if (completion) error = relay.reason();
        }
      }
    }
    copy_state(snapshot, relay, controller);
    const bool published = slot.publish(snapshot);
    if (published && completion && mailbox.finish(completion, error)) completion.reset();
  }
  relay.disarm();
  copy_state(snapshot, relay, controller);
  slot.publish(snapshot);
  return listeners.control_failed() ? 1 : 0;
}

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void test_stream(const DynamicsModel& model, const std::string& profile) {
  const auto limit = model.profile(profile);
  Vec6 p = Vec6::Zero(), v = Vec6::Zero(), a = Vec6::Zero(), target;
  target << 1.5, 1.5, -1.5, 1.5, 1.0, 1.5;
  double overshoot = 0.0;
  for (int tick = 0; tick < 1500; ++tick) {
    a1_smooth::stepStreamBraking(target, p, v, a, limit, model.lower, model.upper,
                                std::chrono::duration<double>(kPeriod).count(), profile == "teleop");
    for (int i = 0; i < DOF; ++i) {
      overshoot = std::max(overshoot, target[i] >= 0.0 ? p[i] - target[i] : target[i] - p[i]);
    }
  }
  const double error = (p - target).cwiseAbs().maxCoeff();
  require(overshoot <= 0.02 && error <= 0.005, "stream step stability");
  std::cout << "STREAM_STEP[" << profile << "] overshoot_rad=" << overshoot
            << " final_error_rad=" << error << '\n';
}

void test_relay(const DynamicsModel& model) {
  Relay relay(false);
  constexpr pid_t owner = 1, other = 2;
  constexpr double start = 20.0;
  Observation feedback;
  feedback.joints = (model.lower + model.upper) * 0.5;
  feedback.time = start;
  feedback.errors.fill(cfg::kIdleTimeout);
  feedback.errors.back() |= cfg::kGripperIgnore;
  Target aligned{feedback.joints, cfg::kGripperMin, start};
  require(relay.state() == State::locked, "relay starts locked");
  require(relay.arm(owner, true, start), "arming without command lease");
  require(!relay.command(owner, aligned, start, model), "aligned command");
  require(relay.command(other, aligned, start, model), "foreign command lease");
  require(!relay.arm(owner, true, start), "arm with lease");
  require(relay.state() == State::arming, "relay waits for feedback");
  relay.evaluate(Observation{}, start);
  require(relay.state() == State::arming, "missing feedback must remain gated");
  relay.evaluate(feedback, start);
  require(relay.active(), "aligned feedback with exempt status");
  relay.evaluate(feedback, start + cfg::kInputAge + 0.001);
  require(relay.state() == State::fault, "freshness watchdog");
  relay.disarm();
  require(relay.state() == State::locked, "disarm clears fault to locked");

  Target unaligned = aligned;
  unaligned.joints[0] += cfg::kAlignment + 0.001;
  require(!relay.command(owner, unaligned, start, model), "unaligned command accepted for staging");
  require(!relay.arm(owner, true, start), "retry arm");
  relay.evaluate(feedback, start);
  require(relay.state() == State::fault, "alignment latch");
  require(!relay.command(owner, aligned, start, model), "valid target after alignment fault");
  require(!relay.arm(owner, true, start), "rearm after alignment fault");
  relay.evaluate(feedback, start);
  require(relay.active(), "recover with fresh aligned target");
  feedback.errors.back() |= 4;
  relay.evaluate(feedback, start);
  require(relay.state() == State::fault, "unexpected gripper status latch");

  Relay readonly(true);
  require(!readonly.command(owner, aligned, start, model) && readonly.arm(owner, true, start) &&
          readonly.state() == State::locked, "read-only arm rejected");
  aligned.joints[0] = model.upper[0] + 0.001;
  require(relay.command(owner, aligned, start, model), "out-of-limit target rejected");
  std::cout << "Fail-closed relay self-test passed\n";
}

void test_telemetry(const DynamicsModel& model) {
  Snapshot snapshot;
  snapshot.measured.joints = (model.lower + model.upper) * 0.5;
  snapshot.measured.time = 1.0;
  snapshot.measured.gripper = cfg::kGripperMin;
  snapshot.forwarded = snapshot.measured.joints;
  snapshot.forwarded_time = 1.0;
  snapshot.gripper_time = 1.0;
  snapshot.forwarded_gripper = cfg::kGripperMin;
  const auto response = a1_ipc::decode(a1_ipc::encode(telemetry(snapshot, model, 1.0)));
  require(response.get_if<Value::Map>() && response.get_if<Value::Map>()->size() == 9,
          "telemetry snapshot structure");
  const auto* signals = response.find("signals");
  require(signals && signals->find("forwarded_joints") && signals->find("forwarded_gripper") &&
          signals->find("measured_joints") && signals->find("measured_gripper"),
          "telemetry capture signals");
  const auto* transforms = get<Value::Array>(response.find("transforms"));
  require(transforms && transforms->size() >= DOF, "telemetry transform chain");
  const auto* eef = response.find("eef_pose");
  require(eef && get<std::string>(eef->find("frame_id")) &&
          *get<std::string>(eef->find("frame_id")) == cfg::kBaseLink, "telemetry EEF pose");
  std::cout << "Telemetry schema self-test passed\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    const DynamicsModel model = load_model(options);
    if (options.self_test) {
      const int result = a1_protocol_selftest();
      if (result != 0) return result;
      test_stream(model, "teleop");
      test_stream(model, "normal");
      test_relay(model);
      test_telemetry(model);
      return 0;
    }
    struct sigaction action {};
    action.sa_handler = stop_signal;
    if (::sigemptyset(&action.sa_mask) != 0 || ::sigaction(SIGINT, &action, nullptr) != 0 ||
        ::sigaction(SIGTERM, &action, nullptr) != 0) {
      throw std::runtime_error("cannot install signal handlers");
    }
    if (::prctl(PR_SET_NAME, "a1-runtime", 0, 0, 0) != 0) {
      throw std::runtime_error("cannot set A1 runtime process name");
    }
    return run(options, model);
  } catch (const std::exception& error) {
    std::cerr << "A1 runtime: " << error.what() << '\n';
    return 1;
  }
}
