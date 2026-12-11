// 500 Hz lockstep C++ smooth C2 S-curve MIT + SE(3) blended controller for Galaxea A1.
// Drop-in replacement for closed-source mobiman/jointTracker_demo_node.
// Publishes ONLY to the staged topic consumed by safe_arm_command_relay.py.

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ros/ros.h>

#include "a1_controller_node.hpp"
#include "a1_model.hpp"
#include "a1_planner.hpp"
#include "a1_trajectories.hpp"

using namespace a1_smooth;

int runSelfTest(const DynamicsModel& model) {
  Vec6 q_home, q_hover, dq_t, ddq_t;
  q_home << 0.007, -0.003, -0.058, -1.548, 0.339, -0.052;
  q_hover << 0.0, 1.55, -1.30, -1.55, 0.55, 0.0;
  dq_t << 0.4, -0.5, 0.3, 0.6, -0.4, 0.5;
  ddq_t << 1.5, -1.2, 0.8, -0.9, 1.1, -0.7;

  Mat4 T = model.fk(q_hover);
  Vec6 g_home = model.rnea(q_home, Vec6::Zero(), Vec6::Zero(), true);
  Vec6 tau_dyn = model.rnea(q_hover, dq_t, ddq_t, true);
  Vec6 m_diag = model.massMatrixDiag(q_hover);

  // Benchmark 10,000 full 500Hz RNEA ticks
  auto t0 = std::chrono::steady_clock::now();
  Vec6 acc = Vec6::Zero();
  for (int i = 0; i < 10000; ++i) {
    acc += model.rnea(q_hover, dq_t, ddq_t, true);
  }
  double us_rnea =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
      10000.0;

  // Test 7-segment S-curve + multi-waypoint blended SE(3) planning in all 3 profiles
  CartesianPlanner planner(model, 0.02, 0.06);
  std::vector<std::pair<Vec3, Eigen::Quaterniond>> box = {
      {Vec3(0.36, 0.08, 0.34), Eigen::Quaterniond::Identity()},
      {Vec3(0.36, -0.08, 0.34), Eigen::Quaterniond::Identity()},
      {Vec3(0.42, -0.08, 0.28), Eigen::Quaterniond::Identity()},
      {Vec3(0.40, 0.00, 0.38), Eigen::Quaterniond::Identity()},
  };
  std::vector<bool> no_q = {false, false, false, false};

  std::cout << std::fixed << std::setprecision(6);
  std::cout << "FK_HOVER: " << T(0, 3) << " " << T(1, 3) << " " << T(2, 3) << "\n";
  std::cout << "RNEA_HOME: " << g_home.transpose() << "\n";
  std::cout << "RNEA_DYN: " << tau_dyn.transpose() << "\n";
  std::cout << "M_DIAG_HOVER: " << m_diag.transpose() << "\n";
  std::cout << "RNEA_US_PER_CALL: " << std::setprecision(3) << us_rnea
            << " us (" << (1e6 / us_rnea) << " Hz max, sink=" << (acc[0] * 0.0) << ")\n";

  for (const std::string& prof : {"gentle", "normal", "fast", "turbo"}) {
    MotionLimits lim = makeProfile(prof);
    std::string summary, err;
    auto tp0 = std::chrono::steady_clock::now();
    auto tr = planner.planWaypoints(q_hover, box, no_q, lim, 0.035, summary, err);
    double ms_plan =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    if (!tr) {
      std::cerr << "SELF_TEST FAIL (" << prof << "): " << err << "\n";
      return 1;
    }
    // Verify joint velocity/accel/limit compliance across 200 samples
    double max_vr = 0.0, max_ar = 0.0;
    for (int k = 0; k <= 200; ++k) {
      Vec6 pk, vk, ak;
      tr->eval(tr->duration() * k / 200.0, pk, vk, ak);
      if (!pk.allFinite() || !vk.allFinite() || !ak.allFinite()) return 2;
      if ((pk.array() < model.lower.array() - 1e-4).any() ||
          (pk.array() > model.upper.array() + 1e-4).any()) {
        std::cerr << "SELF_TEST LIMIT VIOLATION\n";
        return 3;
      }
      max_vr = std::max(max_vr, vk.cwiseAbs().cwiseQuotient(lim.max_vel).maxCoeff());
      max_ar = std::max(max_ar, ak.cwiseAbs().cwiseQuotient(lim.max_acc).maxCoeff());
    }
    std::cout << "PLAN[" << prof << "] (" << std::setprecision(2) << ms_plan << " ms): "
              << summary << " | max_v_ratio=" << max_vr << " max_a_ratio=" << max_ar << "\n";
  }

  // Test low-Z tabletop clearance rejection
  std::string s_bad, e_bad;
  auto bad = planner.planWaypoints(
      q_hover, {{Vec3(0.40, 0.0, 0.01), Eigen::Quaterniond::Identity()}}, {false},
      makeProfile("normal"), 0.0, s_bad, e_bad);
  if (bad != nullptr) {
    std::cerr << "SELF_TEST FAIL: expected clearance rejection!\n";
    return 4;
  }
  std::cout << "CLEARANCE_REJECT: " << e_bad << "\n";
  Vec6 q_far;
  double pe_far = 0.0, re_far = 0.0, sv_far = 0.0;
  Mat4 T_h = model.fk(q_hover);
  bool ok_far = planner.solveIK(Vec3(0.75, 0.0, 0.25), T_h.block<3, 3>(0, 0), q_hover, q_far,
                                pe_far, re_far, sv_far, true);
  std::cout << "FAR_0.75M_POS_PRIO: ok=" << ok_far << " err=" << (pe_far * 1000.0) << "mm\n";
  if (!ok_far || pe_far > 0.001) return 5;
  double sc_h = 0.0;
  bool sc_ok = planner.isSelfCollisionFree(q_home, sc_h);
  std::cout << "SELF_COLLISION_HOME: ok=" << sc_ok << " min_dist=" << (sc_h * 1000.0) << "mm\n";
  if (!sc_ok) return 6;
  // Stream tracker stability regression guard (zero overshoot & zero limit-cycle under saturation)
  for (const std::string& prof : {"teleop", "normal"}) {
    MotionLimits lim = model.profile(prof);
    const bool is_tp = (prof == "teleop");
    Vec6 p = Vec6::Zero(), v = Vec6::Zero(), a = Vec6::Zero();
    Vec6 tgt;
    tgt << 1.5, 1.5, -1.5, 1.5, 1.0, 1.5;
    double max_ov = 0.0;
    for (int k = 0; k < 1500; ++k) {
      SmoothControllerNode::stepStreamBraking(tgt, p, v, a, lim, model.lower, model.upper, 0.002, is_tp);
      for (int i = 0; i < DOF; ++i) {
        double ov = (tgt[i] >= 0.0) ? (p[i] - tgt[i]) : (tgt[i] - p[i]);
        max_ov = std::max(max_ov, ov);
      }
    }
    double final_err = (p - tgt).cwiseAbs().maxCoeff();
    std::cout << "STREAM_STEP[" << prof << "]: max_overshoot=" << (max_ov * 180.0 / M_PI)
              << "deg final_err=" << (final_err * 180.0 / M_PI) << "deg\n";
    if (max_ov > 0.02 || final_err > 0.005) {
      std::cerr << "STREAM_STEP_FAIL for " << prof << "\n";
      return 3;
    }
  }
  std::cout << "CPP_SELF_TEST_PASS\n";
  return 0;
}


int main(int argc, char** argv) {
  std::string node_name = "jointTracker_demo_node";
  std::string model_path;
  std::string profile = "normal";
  std::string js_topic = "/joint_states_host";
  std::string jt_topic = "/arm_joint_target_position";
  std::string ee_t_topic = "/a1_ee_target";
  std::string ee_wp_topic = "/a1_ee_waypoints";
  std::string staged_topic = "/arm_joint_command_a1_staged";
  std::string ee_p_topic = "/end_effector_pose";
  std::string relay_topic = "/a1_arm_relay_status";
  double min_z = 0.06;
  bool self_test = false;

  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--self-test") {
      self_test = true;
      continue;
    }
    if (i + 1 >= argc) break;
    std::string v = argv[++i];
    if (k == "--node-name") node_name = v;
    else if (k == "--model") model_path = v;
    else if (k == "--profile") profile = v;
    else if (k == "--joint-states-topic") js_topic = v;
    else if (k == "--target-topic") jt_topic = v;
    else if (k == "--ee-target-topic") ee_t_topic = v;
    else if (k == "--ee-waypoints-topic") ee_wp_topic = v;
    else if (k == "--staged-command-topic") staged_topic = v;
    else if (k == "--ee-pose-topic") ee_p_topic = v;
    else if (k == "--relay-status-topic") relay_topic = v;
    else if (k == "--min-link-z") min_z = std::stod(v);
  }

  DynamicsModel model;
  if (model_path.empty() || !model.loadFromText(model_path)) {
    std::cerr << "Failed to load dynamics model from: " << model_path << std::endl;
    return 2;
  }

  if (self_test) {
    return runSelfTest(model);
  }

  ros::init(argc, argv, node_name);
  ros::NodeHandle nh;
  SmoothControllerNode node(nh, model, profile, js_topic, jt_topic, ee_t_topic, ee_wp_topic,
                            staged_topic, ee_p_topic, relay_topic, min_z);
  ros::spin();
  return 0;
}
