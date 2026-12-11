#pragma once
// 500 Hz lockstep ROS1 controller node for Galaxea A1 (staged output -> safe_arm_command_relay.py).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <geometry_msgs/PoseArray.h>
#include <geometry_msgs/PoseStamped.h>
#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <signal_arm/arm_control.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/String.h>
#include <trajectory_msgs/JointTrajectory.h>

#include "a1_model.hpp"
#include "a1_planner.hpp"
#include "a1_trajectories.hpp"

namespace a1_smooth {

class SmoothControllerNode {
 public:
  SmoothControllerNode(ros::NodeHandle& nh, const DynamicsModel& m, const std::string& profile,
                       const std::string& js_topic, const std::string& jt_topic,
                       const std::string& ee_t_topic, const std::string& ee_wp_topic,
                       const std::string& staged_topic, const std::string& ee_p_topic,
                       const std::string& relay_topic, double min_z)
      : model_(m), planner_(m, 0.02, min_z), profile_name_(profile), lim_(m.profile(profile)) {
    const auto& cp = model_.ctrl;
    kp_base_ = cp.kp_base;
    kd_base_ = cp.kd_base;
    kp_cur_ = kp_base_;
    kd_cur_ = kd_base_;

    f_coulomb_ = cp.f_coulomb;
    b_viscous_ = cp.b_viscous;
    i_rotor_ = cp.i_rotor;

    dob_ki_ = cp.dob_ki;
    dob_max_ = cp.dob_max;
    max_tff_ = cp.max_tff_effort_fraction * model_.effort_limits;
    m_diag_nom_ = (model_.massMatrixDiag(cp.q_nominal) + i_rotor_).cwiseMax(1e-3);

    for (int i = 0; i < DOF; ++i) name_to_idx_[model_.joints[i].name] = i;

    cmd_pub_ = nh.advertise<signal_arm::arm_control>(staged_topic, 1);
    ee_pub_ = nh.advertise<geometry_msgs::PoseStamped>(ee_p_topic, 1);
    status_pub_ = nh.advertise<std_msgs::String>("/a1_smooth_controller_status", 1, true);

    auto hints = ros::TransportHints().tcpNoDelay();
    js_sub_ = nh.subscribe(js_topic, 1, &SmoothControllerNode::jointCb, this, hints);
    jt_sub_ = nh.subscribe(jt_topic, 5, &SmoothControllerNode::targetCb, this, hints);
    ee_sub_ = nh.subscribe(ee_t_topic, 5, &SmoothControllerNode::eeTargetCb, this, hints);
    wp_sub_ = nh.subscribe(ee_wp_topic, 5, &SmoothControllerNode::eeWaypointsCb, this, hints);
    relay_sub_ = nh.subscribe(relay_topic, 1, &SmoothControllerNode::relayCb, this, hints);
    prof_sub_ = nh.subscribe("/a1_smooth_profile", 1, &SmoothControllerNode::profileCb, this, hints);
    chunk_sub_ = nh.subscribe("/a1_joint_trajectory", 5, &SmoothControllerNode::jointChunkCb, this, hints);
    chunk_array_sub_ =
        nh.subscribe("/a1_joint_chunk", 5, &SmoothControllerNode::jointChunkArrayCb, this, hints);

    ROS_INFO("A1 500Hz C++ lockstep smooth controller ready (profile=%s)", profile_name_.c_str());
  }

 private:
  static double monoNow() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
  }

  void resetStateLocked(const Vec6& q) {
    Vec6 qc = q.cwiseMax(model_.lower).cwiseMin(model_.upper);
    p_ = qc;
    v_.setZero();
    a_.setZero();
    traj_.reset();
    traj_t_ = 0.0;
    stream_target_ = qc;
    stream_vel_.setZero();
    last_raw_target_ = qc;
    has_last_raw_ = true;
    initialized_ = true;
  }

 public:
  static void stepStreamBraking(const Vec6& target, Vec6& p, Vec6& v, Vec6& a,
                                const MotionLimits& lim, const Vec6& lower, const Vec6& upper,
                                double dt, bool is_teleop) {
    const double kp_s = is_teleop ? 22.0 : 14.0;
    const double kv_s = is_teleop ? 40.0 : 24.0;
    const double tau_a = is_teleop ? 0.008 : 0.016;
    const double brake_frac = is_teleop ? 0.65 : 0.55;
    const double alpha_a = dt / (dt + tau_a);
    Vec6 a_next;
    for (int i = 0; i < DOF; ++i) {
      double e = target[i] - p[i];
      double a_brake = brake_frac * lim.max_acc[i];
      double e_lin = a_brake / (kp_s * kp_s);
      double ae = std::abs(e);
      double v_des = (ae <= e_lin)
                         ? (kp_s * e)
                         : std::copysign(std::sqrt(2.0 * a_brake * (ae - 0.5 * e_lin)), e);
      v_des = std::clamp(v_des, -lim.max_vel[i], lim.max_vel[i]);
      double a_des = std::clamp(kv_s * (v_des - v[i]), -lim.max_acc[i], lim.max_acc[i]);
      a_next[i] = std::clamp(a[i] + alpha_a * (a_des - a[i]), -lim.max_acc[i], lim.max_acc[i]);
    }
    Vec6 v_next = (v + 0.5 * (a + a_next) * dt).cwiseMax(-lim.max_vel).cwiseMin(lim.max_vel);
    Vec6 p_next = p + 0.5 * (v + v_next) * dt;
    for (int i = 0; i < DOF; ++i) {
      if (p_next[i] < lower[i]) {
        p_next[i] = lower[i];
        if (v_next[i] < 0.0) v_next[i] = 0.0;
        a_next[i] = 0.0;
      } else if (p_next[i] > upper[i]) {
        p_next[i] = upper[i];
        if (v_next[i] > 0.0) v_next[i] = 0.0;
        a_next[i] = 0.0;
      }
    }
    p = p_next;
    v = v_next;
    a = a_next;
  }

 private:
  void profileCb(const std_msgs::String::ConstPtr& msg) {
    std::lock_guard<std::mutex> lk(mtx_);
    if (msg->data == "gentle" || msg->data == "normal" || msg->data == "fast" ||
        msg->data == "turbo" || msg->data == "teleop") {
      profile_name_ = msg->data;
      lim_ = model_.profile(profile_name_);
      ROS_INFO("Switched smooth speed profile to: %s", profile_name_.c_str());
    }
  }

  void relayCb(const std_msgs::String::ConstPtr& msg) {
    bool active = (msg->data.find("\"state\": \"ACTIVE\"") != std::string::npos ||
                   msg->data.find("\"state\":\"ACTIVE\"") != std::string::npos);
    std::lock_guard<std::mutex> lk(mtx_);
    bool was = relay_active_;
    relay_active_ = active;
    if (was && !active && has_meas_) {
      tau_dob_.setZero();
      resetStateLocked(q_meas_);
      last_mode_ = "reanchored_on_lock";
    }
  }

  void targetCb(const sensor_msgs::JointState::ConstPtr& msg) {
    Vec6 q_goal;
    if (msg->name.size() >= DOF && msg->position.size() >= DOF) {
      std::array<bool, DOF> seen{};
      for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
        auto it = name_to_idx_.find(msg->name[i]);
        if (it != name_to_idx_.end()) {
          q_goal[it->second] = msg->position[i];
          seen[it->second] = true;
        }
      }
      for (int i = 0; i < DOF; ++i)
        if (!seen[i]) return;
    } else if (msg->position.size() >= DOF) {
      for (int i = 0; i < DOF; ++i) q_goal[i] = msg->position[i];
    } else {
      return;
    }
    if (!q_goal.allFinite()) return;
    q_goal = q_goal.cwiseMax(model_.lower).cwiseMin(model_.upper);

    double now = monoNow();
    std::lock_guard<std::mutex> lk(mtx_);
    if (!has_meas_) return;
    has_target_ever_ = true;

    if (!relay_active_) {
      if ((q_goal - q_meas_).cwiseAbs().maxCoeff() <= 0.10) {
        resetStateLocked(q_goal);
        last_mode_ = "staged_hold";
      } else {
        resetStateLocked(q_meas_);
        last_mode_ = "locked_hold_current";
      }
      return;
    }

    if (!initialized_) {
      resetStateLocked(q_goal);
      return;
    }

    double dt = has_last_target_t_ ? (now - last_target_t_) : 1.0;
    double step_prev = has_last_raw_ ? (q_goal - last_raw_target_).cwiseAbs().maxCoeff()
                                     : (q_goal - p_).cwiseAbs().maxCoeff();
    double step_cur = (q_goal - p_).cwiseAbs().maxCoeff();

    if (has_last_raw_ && step_prev < 1e-4) {
      if (traj_) {
        last_target_t_ = now;
        has_last_target_t_ = true;
        last_mode_ = "hold_traj";
        return;
      }
      // Pull stream_target_ cleanly to q_goal once truly stationary (>25 ms) so
      // 20 Hz duplicate keepalives never freeze stream_target_ behind q_goal.
      if (!has_last_target_t_ || (now - last_target_t_) > 0.025) {
        stream_target_ = q_goal;
        stream_vel_.setZero();
        last_mode_ = "hold_stream";
      }
      return;
    }

    last_raw_target_ = q_goal;
    has_last_raw_ = true;
    last_target_t_ = now;
    has_last_target_t_ = true;

    if (dt > 0.004 && dt < 0.15) dt_stream_ema_ = 0.8 * dt_stream_ema_ + 0.2 * dt;
    if (profile_name_ != "teleop" && (step_prev > 0.22 || (dt > 0.35 && step_cur > 0.12))) {
      if (v_.cwiseAbs().maxCoeff() < 0.03 && a_.cwiseAbs().maxCoeff() < 0.15) {
        traj_ = std::make_unique<SCurveJointTraj>(p_, q_goal, lim_, 0.16);
        last_mode_ = "scurve_step";
      } else {
        traj_ = std::make_unique<QuinticJointTraj>(p_, v_, a_, q_goal, lim_, model_.lower,
                                                   model_.upper, 0.16);
        last_mode_ = "quintic_step";
      }
      traj_t_ = 0.0;
      stream_target_ = q_goal;
      stream_vel_.setZero();
      return;
    }

    traj_.reset();
    double tau_pre = (profile_name_ == "teleop") ? 0.006 : 0.025;
    if (dt > 0.001 && dt < 0.2) {
      double beta = std::clamp(dt / (dt + tau_pre), 0.25, 0.92);
      stream_target_ = (1.0 - beta) * stream_target_ + beta * q_goal;
    } else {
      stream_target_ = q_goal;
    }
    stream_vel_.setZero();
    last_mode_ = (profile_name_ == "teleop") ? "teleop_stream" : "stream";
  }

  void planAndActivateCartesian(const std::vector<std::pair<Vec3, Eigen::Quaterniond>>& targets,
                                const std::vector<bool>& hq, double blend_r,
                                const std::string& mode_label) {
    Vec6 p_cur, v_cur, a_cur;
    MotionLimits lim_copy;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!has_meas_ || !initialized_ || !relay_active_) {
        last_ee_event_ = "ignored_while_locked";
        return;
      }
      p_cur = p_;
      v_cur = v_;
      a_cur = a_;
      lim_copy = lim_;
    }

    // If interrupting mid-flight, prepend a smooth C2 braking segment to zero velocity.
    std::unique_ptr<Trajectory> brake_traj;
    Vec6 q_plan_start = p_cur;
    if (v_cur.cwiseAbs().maxCoeff() > 0.05 || a_cur.cwiseAbs().maxCoeff() > 0.2) {
      double t_brake = std::max(0.15, (v_cur.cwiseAbs().cwiseQuotient(lim_copy.max_acc)).maxCoeff() * 1.4);
      q_plan_start = (p_cur + 0.45 * v_cur * t_brake)
                         .cwiseMax(planner_.lo)
                         .cwiseMin(planner_.hi);
      brake_traj = std::make_unique<QuinticJointTraj>(p_cur, v_cur, a_cur, q_plan_start, lim_copy,
                                                      model_.lower, model_.upper, t_brake);
    }

    std::string summary, err;
    auto path_traj = planner_.planWaypoints(q_plan_start, targets, hq, lim_copy, blend_r, summary, err);
    std::unique_ptr<Trajectory> planned_body;
    if (path_traj) {
      planned_body = std::move(path_traj);
    } else if (targets.size() == 1) {
      Vec6 q_goal_ms;
      double pe_ms = 0.0;
      if (planner_.solveIKMultiSeed(targets[0].first, targets[0].second.toRotationMatrix(),
                                    q_plan_start, hq[0], q_goal_ms, pe_ms)) {
        auto jtr = std::make_unique<SCurveJointTraj>(q_plan_start, q_goal_ms, lim_copy, 0.25);
        bool transit_ok = true;
        for (int k = 1; k <= 30; ++k) {
          Vec6 pk, vk, ak;
          jtr->eval(jtr->duration() * k / 30.0, pk, vk, ak);
          double scd = 0.0;
          if (planner_.minLinkZ(pk) < planner_.min_link_z || !planner_.isSelfCollisionFree(pk, scd)) {
            transit_ok = false;
            break;
          }
        }
        if (transit_ok) {
          std::ostringstream oss;
          oss << std::fixed << std::setprecision(2)
              << "ok_multiseed_transit dur=" << jtr->duration() << "s ik_err=" << (pe_ms * 1000.0) << "mm";
          summary = oss.str();
          planned_body = std::move(jtr);
        }
      }
    }
    if (!planned_body) {
      std::lock_guard<std::mutex> lk(mtx_);
      last_ee_event_ = "rejected: " + err;
      ROS_ERROR("Smooth SE(3) plan rejected: %s", err.c_str());
      return;
    }

    std::unique_ptr<Trajectory> final_traj;
    if (brake_traj) {
      final_traj = std::make_unique<ChainedTraj>(std::move(brake_traj), std::move(planned_body));
    } else {
      final_traj = std::move(planned_body);
    }

    {
      std::lock_guard<std::mutex> lk(mtx_);
      has_target_ever_ = true;
      stream_target_ = final_traj->endPosition();
      stream_vel_.setZero();
      last_raw_target_ = stream_target_;
      has_last_raw_ = true;
      traj_ = std::move(final_traj);
      traj_t_ = 0.0;
      last_mode_ = mode_label;
      last_ee_event_ = summary;
    }
    ROS_INFO("Smooth SE(3) (%s): %s", mode_label.c_str(), summary.c_str());
  }

  void jointChunkCb(const trajectory_msgs::JointTrajectory::ConstPtr& msg) {
    if (msg->points.empty()) return;
    std::array<int, DOF> col_map;
    col_map.fill(-1);
    if (msg->joint_names.size() >= DOF) {
      for (size_t i = 0; i < msg->joint_names.size(); ++i) {
        auto it = name_to_idx_.find(msg->joint_names[i]);
        if (it != name_to_idx_.end()) col_map[it->second] = static_cast<int>(i);
      }
      for (int j = 0; j < DOF; ++j)
        if (col_map[j] < 0) return;
    } else {
      for (int j = 0; j < DOF; ++j) col_map[j] = j;
    }

    std::vector<double> cts;
    std::vector<Vec6> cqs;
    cts.reserve(msg->points.size());
    cqs.reserve(msg->points.size());
    for (size_t k = 0; k < msg->points.size(); ++k) {
      const auto& pt = msg->points[k];
      if (pt.positions.size() < DOF) return;
      Vec6 qk;
      for (int j = 0; j < DOF; ++j) qk[j] = pt.positions[col_map[j]];
      if (!qk.allFinite()) return;
      qk = qk.cwiseMax(model_.lower).cwiseMin(model_.upper);
      double tk = pt.time_from_start.toSec();
      if (tk <= 0.0) tk = (k + 1) * 0.033;
      cts.push_back(tk);
      cqs.push_back(qk);
    }

    activateJointChunk(cts, cqs);
  }

  void jointChunkArrayCb(const std_msgs::Float64MultiArray::ConstPtr& msg) {
    const auto& d = msg->data;
    constexpr size_t STRIDE = DOF + 1;
    if (d.size() < STRIDE || (d.size() % STRIDE) != 0) return;
    const size_t n = d.size() / STRIDE;
    std::vector<double> cts;
    std::vector<Vec6> cqs;
    cts.reserve(n);
    cqs.reserve(n);
    for (size_t k = 0; k < n; ++k) {
      double tk = d[k * STRIDE];
      if (!std::isfinite(tk) || tk <= 0.0) tk = (k + 1) * 0.033;
      Vec6 qk;
      for (int j = 0; j < DOF; ++j) qk[j] = d[k * STRIDE + 1 + j];
      if (!qk.allFinite()) return;
      qk = qk.cwiseMax(model_.lower).cwiseMin(model_.upper);
      cts.push_back(tk);
      cqs.push_back(qk);
    }
    activateJointChunk(cts, cqs);
  }

  void activateJointChunk(const std::vector<double>& cts, const std::vector<Vec6>& cqs) {
    if (cqs.empty()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    if (!has_meas_ || !initialized_ || !relay_active_) {
      last_ee_event_ = "chunk_ignored_while_locked";
      return;
    }
    traj_ = std::make_unique<TimedJointChunkTraj>(p_, v_, a_, cts, cqs, lim_);
    traj_t_ = 0.0;
    has_target_ever_ = true;
    stream_target_ = traj_->endPosition();
    stream_vel_.setZero();
    last_raw_target_ = stream_target_;
    has_last_raw_ = true;
    last_mode_ = "vla_chunk";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "ok_chunk pts=" << cqs.size()
        << " dur=" << traj_->duration() << "s";
    last_ee_event_ = oss.str();
  }

  void eeTargetCb(const geometry_msgs::PoseStamped::ConstPtr& msg) {
    Vec3 xyz(msg->pose.position.x, msg->pose.position.y, msg->pose.position.z);
    Eigen::Quaterniond q(msg->pose.orientation.w, msg->pose.orientation.x,
                         msg->pose.orientation.y, msg->pose.orientation.z);
    if (!xyz.allFinite() || !q.coeffs().allFinite()) return;
    bool hq = (q.norm() >= 1e-3);
    if (hq) q.normalize();
    planAndActivateCartesian({{xyz, q}}, {hq}, 0.0, "cartesian_se3");
  }

  void eeWaypointsCb(const geometry_msgs::PoseArray::ConstPtr& msg) {
    if (msg->poses.empty()) return;
    std::vector<std::pair<Vec3, Eigen::Quaterniond>> targets;
    std::vector<bool> hq;
    targets.reserve(msg->poses.size());
    hq.reserve(msg->poses.size());
    for (const auto& pose : msg->poses) {
      Vec3 xyz(pose.position.x, pose.position.y, pose.position.z);
      Eigen::Quaterniond q(pose.orientation.w, pose.orientation.x,
                           pose.orientation.y, pose.orientation.z);
      if (!xyz.allFinite() || !q.coeffs().allFinite()) return;
      bool has_q = (q.norm() >= 1e-3);
      if (has_q) q.normalize();
      targets.emplace_back(xyz, q);
      hq.push_back(has_q);
    }
    planAndActivateCartesian(targets, hq, 0.035, "cartesian_blend");
  }

  void jointCb(const sensor_msgs::JointState::ConstPtr& msg) {
    Vec6 q_m;
    if (msg->name.size() < DOF || msg->position.size() < DOF) return;
    std::array<bool, DOF> seen{};
    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
      auto it = name_to_idx_.find(msg->name[i]);
      if (it != name_to_idx_.end()) {
        q_m[it->second] = msg->position[i];
        seen[it->second] = true;
      }
    }
    for (int i = 0; i < DOF; ++i)
      if (!seen[i]) return;
    if (!q_m.allFinite()) return;

    double now = monoNow();
    double dt = has_tick_ ? std::clamp(now - last_tick_, 0.0005, 0.02) : 0.002;
    last_tick_ = now;
    has_tick_ = true;

    Vec6 p_cmd, v_cmd, a_cmd, tau_dob_copy, err;
    bool pub_cmd = false, pub_ee = false, pub_stat = false;
    bool relay_act = false;
    std::string mode_s, ee_ev, prof_s;

    {
      std::lock_guard<std::mutex> lk(mtx_);
      q_meas_ = q_m;
      has_meas_ = true;
      if (!initialized_) resetStateLocked(q_m);

      relay_act = relay_active_;
      if (!relay_active_) {
        tau_dob_.setZero();
        if (!has_target_ever_) resetStateLocked(q_m);
        p_cmd = p_;
        v_cmd.setZero();
        a_cmd.setZero();
      } else {
        if (traj_) {
          traj_t_ += dt;
          traj_->eval(traj_t_, p_, v_, a_);
          p_ = p_.cwiseMax(model_.lower).cwiseMin(model_.upper);
          if (traj_t_ >= traj_->duration()) traj_.reset();
        } else {
          stepStreamBraking(stream_target_, p_, v_, a_, lim_, model_.lower, model_.upper, dt,
                            profile_name_ == "teleop");
        }
        p_cmd = p_;
        v_cmd = v_;
        a_cmd = a_;

        err = p_cmd - q_m;
        if (err.cwiseAbs().maxCoeff() < 0.15) {
          for (int i = 0; i < DOF; ++i) {
            double e_db = 0.0;
            if (std::abs(err[i]) > 0.0003) {
              e_db = err[i] - std::copysign(0.0003, err[i]);
            }
            tau_dob_[i] += (dob_ki_[i] * e_db - 0.04 * tau_dob_[i]) * dt;
            tau_dob_[i] = std::clamp(tau_dob_[i], -dob_max_[i], dob_max_[i]);
          }
        } else {
          tau_dob_ *= std::exp(-dt / 0.15);
        }
      }

      tau_dob_copy = tau_dob_;
      err = p_cmd - q_m;
      pub_cmd = has_target_ever_;
      if (now - last_ee_pub_ >= 0.01) {
        pub_ee = true;
        last_ee_pub_ = now;
      }
      mode_s = last_mode_;
      if (now - last_stat_pub_ >= 0.2) {
        pub_stat = true;
        last_stat_pub_ = now;
        ee_ev = last_ee_event_;
        prof_s = profile_name_;
      }
    }

    if (pub_cmd) {
      Vec6 tau_rnea = model_.rnea(p_cmd, v_cmd, a_cmd, true);
      Vec6 tau_fric;
      for (int i = 0; i < DOF; ++i) {
        tau_fric[i] = f_coulomb_[i] * std::tanh(v_cmd[i] / std::max(model_.ctrl.coulomb_vel_scale, 0.01)) + b_viscous_[i] * v_cmd[i] +
                      i_rotor_[i] * a_cmd[i];
      }
      // Gentle 500Hz task-space assist ONLY during pure Cartesian flight (off during contact/VLA chunks)
      Vec6 tau_cart = Vec6::Zero();
      const bool cart_assist_mode = (mode_s == "cartesian_se3" || mode_s == "cartesian_blend");
      if (relay_act && cart_assist_mode && err.cwiseAbs().maxCoeff() < 0.15) {
        Mat4 T_des = model_.fk(p_cmd);
        Mat4 T_meas;
        Mat6 J_meas;
        model_.fkAndJacobian(q_m, T_meas, J_meas);
        Vec3 e_pos = T_des.block<3, 1>(0, 3) - T_meas.block<3, 1>(0, 3);
        Vec3 e_rot = rotLog(T_des.block<3, 3>(0, 0) * T_meas.block<3, 3>(0, 0).transpose());
        Vec6 f_cart;
        f_cart << (90.0 * e_pos), (2.5 * e_rot);
        Vec6 cart_cap;
        cart_cap << 1.0, 1.2, 1.2, 0.5, 0.5, 0.3;
        tau_cart = (J_meas.transpose() * f_cart).cwiseMax(-cart_cap).cwiseMin(cart_cap);
      }
      Vec6 t_ff =
          (tau_rnea + tau_fric + tau_dob_copy + tau_cart).cwiseMax(-max_tff_).cwiseMin(max_tff_);

      if ((tick_count_++ % 5) == 0) {
        Vec6 m_diag = (model_.massMatrixDiag(p_cmd) + i_rotor_).cwiseMax(1e-3);
        for (int i = 0; i < DOF; ++i) {
          double ratio = std::clamp(m_diag[i] / m_diag_nom_[i], 0.80, 1.15);
          double s = std::sqrt(ratio);
          kp_cur_[i] = 0.85 * kp_cur_[i] + 0.15 * (kp_base_[i] * ratio);
          kd_cur_[i] = 0.85 * kd_cur_[i] + 0.15 * (kd_base_[i] * s);
        }
      }

      if (p_cmd.allFinite() && v_cmd.allFinite() && kp_cur_.allFinite() && kd_cur_.allFinite() &&
          t_ff.allFinite()) {
        signal_arm::arm_control cmd;
        cmd.header.stamp = ros::Time::now();
        cmd.p_des.resize(DOF);
        cmd.v_des.resize(DOF);
        cmd.kp.resize(DOF);
        cmd.kd.resize(DOF);
        cmd.t_ff.resize(DOF);
        for (int i = 0; i < DOF; ++i) {
          cmd.p_des[i] = static_cast<float>(p_cmd[i]);
          cmd.v_des[i] = static_cast<float>(v_cmd[i]);
          cmd.kp[i] = static_cast<float>(kp_cur_[i]);
          cmd.kd[i] = static_cast<float>(kd_cur_[i]);
          cmd.t_ff[i] = static_cast<float>(t_ff[i]);
        }
        cmd.mode = 0;
        cmd_pub_.publish(cmd);
      }
    }

    if (pub_ee) {
      Mat4 T = model_.fk(q_m);
      Eigen::Quaterniond qrot(T.block<3, 3>(0, 0));
      qrot.normalize();
      if (qrot.w() < 0.0) qrot.coeffs() = -qrot.coeffs();
      geometry_msgs::PoseStamped ee;
      ee.header.stamp = ros::Time::now();
      ee.header.frame_id = "base_link";
      ee.pose.position.x = T(0, 3);
      ee.pose.position.y = T(1, 3);
      ee.pose.position.z = T(2, 3);
      ee.pose.orientation.x = qrot.x();
      ee.pose.orientation.y = qrot.y();
      ee.pose.orientation.z = qrot.z();
      ee.pose.orientation.w = qrot.w();
      ee_pub_.publish(ee);
    }

    if (pub_stat) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(4)
          << "{\"backend\":\"smooth_cpp_500hz\",\"profile\":\"" << prof_s
          << "\",\"mode\":\"" << mode_s << "\",\"relay_active\":"
          << (relay_act ? "true" : "false") << ",\"track_err_rad\":[";
      for (int i = 0; i < DOF; ++i) oss << (i ? "," : "") << err[i];
      oss << "],\"dob_nm\":[";
      for (int i = 0; i < DOF; ++i) oss << (i ? "," : "") << tau_dob_copy[i];
      oss << "],\"last_ee_event\":\"" << ee_ev << "\"}";
      std_msgs::String s;
      s.data = oss.str();
      status_pub_.publish(s);
    }
  }

  DynamicsModel model_;
  CartesianPlanner planner_;
  std::string profile_name_;
  MotionLimits lim_;

  Vec6 kp_base_, kd_base_, kp_cur_, kd_cur_;
  Vec6 f_coulomb_, b_viscous_, i_rotor_;
  Vec6 dob_ki_, dob_max_, max_tff_, m_diag_nom_;
  std::unordered_map<std::string, int> name_to_idx_;

  std::mutex mtx_;
  bool initialized_ = false, has_meas_ = false, relay_active_ = false, has_target_ever_ = false;
  bool has_last_raw_ = false, has_last_target_t_ = false, has_tick_ = false;
  double last_tick_ = 0.0, last_target_t_ = 0.0, last_ee_pub_ = 0.0, last_stat_pub_ = 0.0;
  uint64_t tick_count_ = 0;
  Vec6 q_meas_ = Vec6::Zero();
  Vec6 p_ = Vec6::Zero(), v_ = Vec6::Zero(), a_ = Vec6::Zero();
  Vec6 stream_target_ = Vec6::Zero(), stream_vel_ = Vec6::Zero(), last_raw_target_ = Vec6::Zero();
  Vec6 tau_dob_ = Vec6::Zero();
  std::unique_ptr<Trajectory> traj_;
  double traj_t_ = 0.0;
  std::string last_mode_ = "idle", last_ee_event_;

  ros::Publisher cmd_pub_, ee_pub_, status_pub_;
  ros::Subscriber js_sub_, jt_sub_, ee_sub_, wp_sub_, relay_sub_, prof_sub_, chunk_sub_, chunk_array_sub_;
  double dt_stream_ema_ = 0.033;
};

}  // namespace a1_smooth
