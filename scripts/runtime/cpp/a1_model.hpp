#pragma once
// Rigid-body URDF kinematics, RNEA inverse dynamics, and calibrated control parameters for A1.

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace a1_smooth {

constexpr int DOF = 6;
using Vec6 = Eigen::Matrix<double, DOF, 1>;
using Mat6 = Eigen::Matrix<double, DOF, DOF>;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;

struct JointDef {
  std::string name;
  Vec3 origin_xyz = Vec3::Zero();
  Mat3 origin_rot = Mat3::Identity();
  Vec3 axis = Vec3(0.0, 0.0, 1.0);
  double lower = -3.1416;
  double upper = 3.1416;
  double effort_limit = 10.0;
  double mass = 0.0;
  Vec3 com = Vec3::Zero();
  Mat3 inertia_com = Mat3::Zero();
};

struct MotionLimits {
  Vec6 max_vel;
  Vec6 max_acc;
  Vec6 max_jerk;
  double max_lin_vel = 0.45;
  double max_lin_acc = 1.60;
  double max_lin_jerk = 10.0;
  double max_ang_vel = 1.40;
  double stream_omega = 28.0;
};

MotionLimits makeProfile(const std::string& name) {
  MotionLimits lim;
  if (name == "gentle") {
    lim.max_vel << 1.3, 1.1, 1.1, 1.8, 1.8, 2.2;
    lim.max_acc << 3.0, 2.4, 2.4, 4.5, 4.5, 5.5;
    lim.max_jerk << 20.0, 16.0, 16.0, 30.0, 30.0, 35.0;
    lim.max_lin_vel = 0.28;
    lim.max_lin_acc = 1.00;
    lim.max_lin_jerk = 10.0;
    lim.max_ang_vel = 0.90;
    lim.stream_omega = 24.0;
  } else if (name == "fast") {
    lim.max_vel << 3.4, 2.8, 2.8, 4.5, 4.5, 5.5;
    lim.max_acc << 11.0, 8.5, 8.5, 16.0, 16.0, 20.0;
    lim.max_jerk << 85.0, 65.0, 65.0, 120.0, 120.0, 140.0;
    lim.max_lin_vel = 0.85;
    lim.max_lin_acc = 4.00;
    lim.max_lin_jerk = 45.0;
    lim.max_ang_vel = 2.40;
    lim.stream_omega = 36.0;
  } else if (name == "turbo") {
    lim.max_vel << 4.2, 3.4, 3.4, 5.5, 5.5, 6.5;
    lim.max_acc << 14.5, 11.0, 11.0, 20.0, 20.0, 25.0;
    lim.max_jerk << 120.0, 90.0, 90.0, 160.0, 160.0, 180.0;
    lim.max_lin_vel = 1.10;
    lim.max_lin_acc = 5.50;
    lim.max_lin_jerk = 70.0;
    lim.max_ang_vel = 3.00;
    lim.stream_omega = 40.0;
  } else {  // normal
    lim.max_vel << 2.4, 2.0, 2.0, 3.2, 3.2, 4.0;
    lim.max_acc << 7.0, 5.5, 5.5, 10.0, 10.0, 12.0;
    lim.max_jerk << 50.0, 40.0, 40.0, 75.0, 75.0, 90.0;
    lim.max_lin_vel = 0.55;
    lim.max_lin_acc = 2.40;
    lim.max_lin_jerk = 26.0;
    lim.max_ang_vel = 1.60;
    lim.stream_omega = 30.0;
  }
  return lim;
}


struct ControlParams {
  Vec6 kp_base;
  Vec6 kd_base;
  Vec6 f_coulomb;
  Vec6 b_viscous;
  Vec6 i_rotor;
  Vec6 dob_ki;
  Vec6 dob_max;
  Vec6 q_nominal;
  double coulomb_vel_scale = 0.025;
  double dob_leak_rate = 0.04;
  double dob_deadband_rad = 0.0003;
  double dob_max_track_err_rad = 0.15;
  double max_tff_effort_fraction = 0.70;

  ControlParams() {
    kp_base << 155.0, 195.0, 155.0, 42.0, 46.0, 36.0;
    kd_base << 13.5, 24.5, 13.0, 2.3, 2.5, 1.4;
    f_coulomb << 0.52, 0.46, 0.94, 0.38, 0.17, 0.08;
    b_viscous << 0.00, 0.13, 0.03, 0.08, 0.10, 0.02;
    i_rotor << 0.06, 0.16, 0.055, 0.004, 0.004, 0.002;
    dob_ki << 26.0, 38.0, 55.0, 18.0, 26.0, 12.0;
    dob_max << 1.8, 3.5, 3.2, 0.8, 1.1, 0.6;
    q_nominal << 0.0, 1.50, -1.25, -1.20, 0.50, 0.0;
  }
};

inline Mat3 rotAxisAngle(const Vec3& axis, double angle) {
  return Eigen::AngleAxisd(angle, axis).toRotationMatrix();
}

inline Vec3 rotLog(const Mat3& R) {
  double c = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
  double theta = std::acos(c);
  Vec3 v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  if (theta < 1e-7) return 0.5 * v;
  if (M_PI - theta < 1e-4) {
    Vec3 ax(std::sqrt(std::max(0.0, 0.5 * (R(0, 0) + 1.0))),
            std::sqrt(std::max(0.0, 0.5 * (R(1, 1) + 1.0))),
            std::sqrt(std::max(0.0, 0.5 * (R(2, 2) + 1.0))));
    int idx = 0;
    ax.maxCoeff(&idx);
    for (int j = 0; j < 3; ++j) {
      if (j != idx && R(idx, j) < 0.0) ax[j] = -ax[j];
    }
    double n = ax.norm();
    if (n > 1e-12) return theta * (ax / n);
  }
  return (theta / (2.0 * std::sin(theta))) * v;
}

inline Eigen::Quaterniond slerpShortest(const Eigen::Quaterniond& a,
                                        const Eigen::Quaterniond& b, double s) {
  Eigen::Quaterniond bn = b;
  if (a.dot(bn) < 0.0) bn.coeffs() = -bn.coeffs();
  return a.slerp(s, bn).normalized();
}

class DynamicsModel {
 public:
  std::array<JointDef, DOF> joints;
  Vec6 lower = Vec6::Zero();
  Vec6 upper = Vec6::Zero();
  Vec6 effort_limits = Vec6::Constant(10.0);
  Vec3 gravity{0.0, 0.0, -9.81};
  ControlParams ctrl;
  std::unordered_map<std::string, MotionLimits> profiles;

  MotionLimits profile(const std::string& name) const {
    auto it = profiles.find(name);
    if (it != profiles.end()) return it->second;
    return makeProfile(name);
  }

  bool loadFromText(const std::string& path) {
    std::ifstream ifs(path);
    return ifs.is_open() && loadFromStream(ifs);
  }

  bool loadFromStream(std::istream& ifs) {
    int count = 0;
    ifs >> count;
    if (count != DOF) return false;
    for (int i = 0; i < DOF; ++i) {
      auto& j = joints[i];
      ifs >> j.name;
      ifs >> j.origin_xyz[0] >> j.origin_xyz[1] >> j.origin_xyz[2];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) ifs >> j.origin_rot(r, c);
      ifs >> j.axis[0] >> j.axis[1] >> j.axis[2];
      j.axis.normalize();
      ifs >> j.lower >> j.upper >> j.effort_limit >> j.mass;
      ifs >> j.com[0] >> j.com[1] >> j.com[2];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) ifs >> j.inertia_com(r, c);
      lower[i] = j.lower;
      upper[i] = j.upper;
      effort_limits[i] = j.effort_limit;
    }
    if (!ifs.good() && !ifs.eof()) return false;

    // Optional single-source-of-truth CTRL / PROFILE lines exported by Python control_params.py
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string tag;
      iss >> tag;
      if (tag == "CTRL") {
        std::string key;
        iss >> key;
        auto read_vec6 = [&](Vec6& dst) {
          for (int k = 0; k < DOF; ++k) iss >> dst[k];
        };
        if (key == "kp_base") read_vec6(ctrl.kp_base);
        else if (key == "kd_base") read_vec6(ctrl.kd_base);
        else if (key == "coulomb_ff_nm") read_vec6(ctrl.f_coulomb);
        else if (key == "viscous_ff_nms") read_vec6(ctrl.b_viscous);
        else if (key == "rotor_inertia") read_vec6(ctrl.i_rotor);
        else if (key == "dob_ki") read_vec6(ctrl.dob_ki);
        else if (key == "dob_max_nm") read_vec6(ctrl.dob_max);
        else if (key == "nominal_posture_rad") read_vec6(ctrl.q_nominal);
        else if (key == "scalars") {
          iss >> ctrl.coulomb_vel_scale >> ctrl.dob_leak_rate >> ctrl.dob_deadband_rad >>
              ctrl.dob_max_track_err_rad >> ctrl.max_tff_effort_fraction;
        }
      } else if (tag == "PROFILE") {
        std::string pname;
        MotionLimits lim;
        iss >> pname;
        for (int k = 0; k < DOF; ++k) iss >> lim.max_vel[k];
        for (int k = 0; k < DOF; ++k) iss >> lim.max_acc[k];
        for (int k = 0; k < DOF; ++k) iss >> lim.max_jerk[k];
        iss >> lim.max_lin_vel >> lim.max_lin_acc >> lim.max_lin_jerk >> lim.max_ang_vel >>
            lim.stream_omega;
        if (!pname.empty() && !iss.fail()) {
          profiles[pname] = lim;
        }
      }
    }
    return true;
  }

  void linkTransforms(const Vec6& q, std::array<Mat4, DOF>& T) const {
    Mat4 cur = Mat4::Identity();
    for (int i = 0; i < DOF; ++i) {
      Mat4 step = Mat4::Identity();
      step.block<3, 3>(0, 0) = joints[i].origin_rot * rotAxisAngle(joints[i].axis, q[i]);
      step.block<3, 1>(0, 3) = joints[i].origin_xyz;
      cur = cur * step;
      T[i] = cur;
    }
  }

  Mat4 fk(const Vec6& q) const {
    std::array<Mat4, DOF> T;
    linkTransforms(q, T);
    return T[DOF - 1];
  }

  void fkAndJacobian(const Vec6& q, Mat4& T_ee, Mat6& J) const {
    std::array<Mat4, DOF> T;
    linkTransforms(q, T);
    T_ee = T[DOF - 1];
    Vec3 p_ee = T_ee.block<3, 1>(0, 3);
    for (int i = 0; i < DOF; ++i) {
      Vec3 z_i = T[i].block<3, 3>(0, 0) * joints[i].axis;
      Vec3 p_i = T[i].block<3, 1>(0, 3);
      J.block<3, 1>(0, i) = z_i.cross(p_ee - p_i);
      J.block<3, 1>(3, i) = z_i;
    }
  }

  Vec6 rnea(const Vec6& q, const Vec6& dq, const Vec6& ddq, bool with_gravity = true) const {
    std::array<Mat3, DOF> R;
    std::array<Vec3, DOF> p_off, f_iner, n_iner;
    Vec3 w_prev = Vec3::Zero();
    Vec3 dw_prev = Vec3::Zero();
    Vec3 a_prev = with_gravity ? Vec3(-gravity) : Vec3(0.0, 0.0, 0.0);

    for (int i = 0; i < DOF; ++i) {
      const auto& j = joints[i];
      R[i] = j.origin_rot * rotAxisAngle(j.axis, q[i]);
      p_off[i] = j.origin_xyz;
      Mat3 Rt = R[i].transpose();

      Vec3 w_p = Rt * w_prev;
      Vec3 dw_p = Rt * dw_prev;
      Vec3 wi = w_p + dq[i] * j.axis;
      Vec3 dwi = dw_p + w_p.cross(dq[i] * j.axis) + ddq[i] * j.axis;
      Vec3 ai = Rt * (a_prev + dw_prev.cross(p_off[i]) + w_prev.cross(w_prev.cross(p_off[i])));

      Vec3 a_ci = ai + dwi.cross(j.com) + wi.cross(wi.cross(j.com));
      f_iner[i] = j.mass * a_ci;
      n_iner[i] = j.inertia_com * dwi + wi.cross(j.inertia_com * wi);

      w_prev = wi;
      dw_prev = dwi;
      a_prev = ai;
    }

    Vec6 tau = Vec6::Zero();
    Vec3 f_next = Vec3::Zero();
    Vec3 n_next = Vec3::Zero();
    for (int i = DOF - 1; i >= 0; --i) {
      const auto& j = joints[i];
      Vec3 f_i, n_i;
      if (i == DOF - 1) {
        f_i = f_iner[i];
        n_i = n_iner[i] + j.com.cross(f_iner[i]);
      } else {
        Vec3 f_rot = R[i + 1] * f_next;
        f_i = f_iner[i] + f_rot;
        n_i = n_iner[i] + j.com.cross(f_iner[i]) + R[i + 1] * n_next + p_off[i + 1].cross(f_rot);
      }
      tau[i] = n_i.dot(j.axis);
      f_next = f_i;
      n_next = n_i;
    }
    return tau;
  }

  Vec6 massMatrixDiag(const Vec6& q) const {
    Vec6 diag;
    Vec6 zeros = Vec6::Zero();
    for (int i = 0; i < DOF; ++i) {
      Vec6 ei = Vec6::Zero();
      ei[i] = 1.0;
      diag[i] = rnea(q, zeros, ei, false)[i];
    }
    return diag;
  }
};

}  // namespace a1_smooth
