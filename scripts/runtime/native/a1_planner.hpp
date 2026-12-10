#pragma once
// SE(3) Cartesian planner: G2 quintic corner blending, far-reach IK, capsule self-collision, TOPP.

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "a1_model.hpp"
#include "a1_trajectories.hpp"

namespace a1_smooth {

class CartesianPlanner {
 public:
  const DynamicsModel& model;
  Vec6 lo, hi;
  double min_link_z = 0.06;
  double tip_offset_z = 0.06;

  explicit CartesianPlanner(const DynamicsModel& m, double margin = 0.02, double min_z = 0.06)
      : model(m),
        lo(m.lower.array() + margin),
        hi(m.upper.array() - margin),
        min_link_z(min_z) {}

  bool solveIK(const Vec3& p_goal, const Mat3& r_goal, const Vec6& seed, Vec6& q_out,
               double& pos_err, double& rot_err, double& min_sv,
               bool position_priority = false) const {
    Vec6 q = seed.cwiseMax(lo).cwiseMin(hi);
    Mat6 I6 = Mat6::Identity();
    Vec6 w_diag;
    if (position_priority) {
      w_diag << 10.0, 10.0, 10.0, 0.06, 0.06, 0.06;
    } else {
      w_diag << 4.0, 4.0, 4.0, 1.0, 1.0, 1.0;
    }
    const double p_tol = 1.5e-4;
    const double r_tol = position_priority ? 1.30 : 1e-3;
    double mu = 1e-3;

    for (int it = 0; it < 100; ++it) {
      Mat4 T;
      Mat6 J;
      model.fkAndJacobian(q, T, J);
      Vec3 ep = p_goal - T.block<3, 1>(0, 3);
      Vec3 er = rotLog(r_goal * T.block<3, 3>(0, 0).transpose());
      pos_err = ep.norm();
      rot_err = er.norm();
      min_sv = Eigen::JacobiSVD<Mat6>(J).singularValues()[DOF - 1];

      if (pos_err <= p_tol && rot_err <= r_tol) {
        q_out = q;
        return true;
      }

      Vec6 err;
      err << ep, er;
      Mat6 Jw = w_diag.asDiagonal() * J;
      Vec6 ew = w_diag.cwiseProduct(err);
      double cur_cost = ew.squaredNorm();
      Mat6 H = Jw.transpose() * Jw;
      // Tiny seed regularization only when far from convergence; zero near solution for exact accuracy
      double reg_seed = (pos_err > 0.01) ? 1e-5 : 0.0;
      Vec6 g = Jw.transpose() * ew - reg_seed * (q - seed);

      bool improved = false;
      for (int trial = 0; trial < 8; ++trial) {
        Vec6 dq = (H + (mu + reg_seed) * I6).ldlt().solve(g);
        double max_step = dq.cwiseAbs().maxCoeff();
        if (max_step > 0.30) dq *= (0.30 / max_step);
        Vec6 q_try = (q + dq).cwiseMax(lo).cwiseMin(hi);
        Mat4 T_try = model.fk(q_try);
        Vec6 e_try;
        e_try << (p_goal - T_try.block<3, 1>(0, 3)),
            rotLog(r_goal * T_try.block<3, 3>(0, 0).transpose());
        if (w_diag.cwiseProduct(e_try).squaredNorm() < cur_cost) {
          q = q_try;
          mu = std::max(1e-7, mu * 0.35);
          improved = true;
          break;
        }
        mu = std::min(1e2, mu * 4.5);
      }
      if (!improved) break;
    }

    Mat4 T;
    Mat6 J;
    model.fkAndJacobian(q, T, J);
    pos_err = (p_goal - T.block<3, 1>(0, 3)).norm();
    rot_err = rotLog(r_goal * T.block<3, 3>(0, 0).transpose()).norm();
    min_sv = Eigen::JacobiSVD<Mat6>(J).singularValues()[DOF - 1];
    q_out = q;
    return (pos_err <= 8e-4 && (position_priority || rot_err <= 5e-3));
  }

  static double segSegDist(const Vec3& a0, const Vec3& a1, const Vec3& b0, const Vec3& b1) {
    Vec3 u = a1 - a0, v = b1 - b0, w = a0 - b0;
    double a = u.dot(u), b = u.dot(v), c = v.dot(v), d = u.dot(w), e = v.dot(w);
    double D = a * c - b * b;
    double sc = 0.0, tc = 0.0;
    if (D < 1e-12) {
      tc = std::clamp(e / std::max(c, 1e-12), 0.0, 1.0);
    } else {
      sc = std::clamp((b * e - c * d) / D, 0.0, 1.0);
      tc = (a * e - b * d) / D;
      if (tc < 0.0) {
        tc = 0.0;
        sc = std::clamp(-d / std::max(a, 1e-12), 0.0, 1.0);
      } else if (tc > 1.0) {
        tc = 1.0;
        sc = std::clamp((-d + b) / std::max(a, 1e-12), 0.0, 1.0);
      }
    }
    return (w + sc * u - tc * v).norm();
  }

  bool isSelfCollisionFree(const Vec6& q, double& min_dist_out) const {
    std::array<Mat4, DOF> T;
    model.linkTransforms(q, T);
    Vec3 b0(0.0, 0.0, 0.0), b1(0.0, 0.0, 0.13);
    Vec3 u0 = T[1].block<3, 1>(0, 3), u1 = T[2].block<3, 1>(0, 3);
    Vec3 w0 = T[4].block<3, 1>(0, 3);
    Vec3 w1 = T[5].block<3, 1>(0, 3) + T[5].block<3, 3>(0, 0) * Vec3(0.0, 0.0, 0.09);
    double d_bw = segSegDist(b0, b1, w0, w1);
    double d_uw = segSegDist(u0, u1, w0, w1);
    min_dist_out = std::min(d_bw, d_uw);
    return (d_bw >= 0.080 && d_uw >= 0.075);
  }

  bool solveIKMultiSeed(const Vec3& p_goal, const Mat3& r_goal, const Vec6& q_cur,
                        bool has_strict_quat, Vec6& q_best, double& best_pe) const {
    double yaw = std::atan2(p_goal[1], p_goal[0]);
    std::vector<Vec6> seeds;
    seeds.push_back(q_cur);
    auto add_s = [&](double j1, double j2, double j3, double j4, double j5, double j6) {
      Vec6 s;
      s << j1, j2, j3, j4, j5, j6;
      seeds.push_back(s);
    };
    add_s(yaw, 1.55, -1.30, -1.55, 0.55, 0.0);
    add_s(yaw, 1.90, -0.95, 0.0, 0.70, 0.0);
    add_s(yaw, 2.25, -0.60, 0.0, 0.90, 0.0);
    add_s(yaw, 1.85, -1.00, 1.55, 0.60, -1.55);
    add_s(yaw, 1.85, -1.00, -1.55, 0.60, 1.55);
    add_s(yaw, 1.75, -0.35, 0.0, 0.20, 0.0);

    bool found = false;
    double best_score = 1e9;
    best_pe = 1e9;
    for (const auto& s : seeds) {
      Vec6 q_sol;
      double pe = 0.0, re = 0.0, sv = 0.0;
      bool ok = solveIK(p_goal, r_goal, s, q_sol, pe, re, sv, false);
      if (!ok && !has_strict_quat) {
        ok = solveIK(p_goal, r_goal, s, q_sol, pe, re, sv, true);
      }
      if (!ok) continue;
      double sc_dist = 0.0;
      if (minLinkZ(q_sol) < min_link_z || !isSelfCollisionFree(q_sol, sc_dist)) continue;
      double score = (q_sol - q_cur).norm() + 10.0 * pe;
      if (!found || score < best_score) {
        found = true;
        best_score = score;
        best_pe = pe;
        q_best = q_sol;
      }
    }
    return found;
  }

  double minLinkZ(const Vec6& q) const {
    std::array<Mat4, DOF> T;
    model.linkTransforms(q, T);
    double mz = 1e9;
    for (int i = 1; i < DOF; ++i) mz = std::min(mz, T[i](2, 3));
    Vec3 tip = T[DOF - 1].block<3, 1>(0, 3) +
               T[DOF - 1].block<3, 3>(0, 0) * Vec3(0.0, 0.0, tip_offset_z);
    mz = std::min(mz, tip[2]);
    return mz;
  }

  std::unique_ptr<SampledPathTraj> planWaypoints(
      const Vec6& q_start, const std::vector<std::pair<Vec3, Eigen::Quaterniond>>& targets,
      const std::vector<bool>& has_quat, const MotionLimits& lim, double blend_r,
      std::string& summary_out, std::string& err_out) const {
    if (targets.empty()) {
      err_out = "empty targets";
      return nullptr;
    }
    Mat4 T0 = model.fk(q_start);
    Vec3 p0 = T0.block<3, 1>(0, 3);
    Eigen::Quaterniond q0_rot(T0.block<3, 3>(0, 0));
    q0_rot.normalize();

    std::vector<Vec3> pts = {p0};
    std::vector<Eigen::Quaterniond> quats = {q0_rot};
    for (size_t i = 0; i < targets.size(); ++i) {
      pts.push_back(targets[i].first);
      Eigen::Quaterniond qi = has_quat[i] ? targets[i].second.normalized() : quats.back();
      if (quats.back().dot(qi) < 0.0) qi.coeffs() = -qi.coeffs();
      quats.push_back(qi);
    }

    int n_pts = static_cast<int>(pts.size());
    std::vector<double> seg_lens(n_pts - 1, 0.0);
    double tot_pos = 0.0, tot_rot = 0.0;
    for (int i = 0; i < n_pts - 1; ++i) {
      seg_lens[i] = (pts[i + 1] - pts[i]).norm();
      tot_pos += seg_lens[i];
      tot_rot += rotLog(quats[i + 1].toRotationMatrix() * quats[i].toRotationMatrix().transpose()).norm();
    }

    std::vector<double> trims(n_pts, 0.0);
    if (blend_r > 0.0 && n_pts >= 3) {
      for (int i = 1; i < n_pts - 1; ++i) {
        trims[i] = std::min({blend_r, 0.42 * seg_lens[i - 1], 0.42 * seg_lens[i]});
      }
    }

    constexpr double step_m = 0.005;
    constexpr double step_rad = 0.025;
    std::vector<std::pair<Vec3, Eigen::Quaterniond>> samples = {{pts[0], quats[0]}};
    for (int i = 0; i < n_pts - 1; ++i) {
      double L = seg_lens[i];
      double us = (L > 1e-6) ? (trims[i] / L) : 0.0;
      double ue = (L > 1e-6) ? (1.0 - trims[i + 1] / L) : 1.0;
      double lin_len = std::max(0.0, (ue - us) * L);
      double seg_rot =
          rotLog(quats[i + 1].toRotationMatrix() * quats[i].toRotationMatrix().transpose()).norm();
      int n_lin = std::max({n_pts > 2 ? 2 : 12, static_cast<int>(std::ceil(lin_len / step_m)),
                            static_cast<int>(std::ceil(seg_rot * std::max(ue - us, 0.1) / step_rad))});
      for (int k = 1; k <= n_lin; ++k) {
        double u = us + (ue - us) * (static_cast<double>(k) / n_lin);
        samples.emplace_back((1.0 - u) * pts[i] + u * pts[i + 1], slerpShortest(quats[i], quats[i + 1], u));
      }
      if (i + 1 < n_pts - 1 && trims[i + 1] > 1e-5) {
        Vec3 u_in = (pts[i + 1] - pts[i]) / std::max(seg_lens[i], 1e-6);
        Vec3 u_out = (pts[i + 2] - pts[i + 1]) / std::max(seg_lens[i + 1], 1e-6);
        Vec3 A = pts[i + 1] - trims[i + 1] * u_in;
        Vec3 B = pts[i + 1] + trims[i + 1] * u_out;
        // G2 quintic Hermite corner blend: exact tangent match & ZERO curvature at entry and exit!
        Vec3 tA = (1.75 * trims[i + 1]) * u_in;
        Vec3 tB = (1.75 * trims[i + 1]) * u_out;
        Eigen::Quaterniond q_pc = slerpShortest(quats[i], quats[i + 1], ue);
        double uns = trims[i + 1] / std::max(seg_lens[i + 1], 1e-6);
        Eigen::Quaterniond q_nc = slerpShortest(quats[i + 1], quats[i + 2], uns);
        int nb = std::max(8, static_cast<int>(std::ceil(2.2 * trims[i + 1] / step_m)));
        for (int k = 1; k <= nb; ++k) {
          double b = static_cast<double>(k) / nb;
          double b2 = b * b, b3 = b2 * b, b4 = b3 * b, b5 = b4 * b;
          double h0 = 1.0 - 10.0 * b3 + 15.0 * b4 - 6.0 * b5;
          double h1 = b - 6.0 * b3 + 8.0 * b4 - 3.0 * b5;
          double h2 = 10.0 * b3 - 15.0 * b4 + 6.0 * b5;
          double h3 = -4.0 * b3 + 7.0 * b4 - 3.0 * b5;
          Vec3 pb = h0 * A + h1 * tA + h2 * B + h3 * tB;
          samples.emplace_back(pb, slerpShortest(q_pc, q_nc, b));
        }
      }
    }

    std::vector<Vec6> wps;
    wps.reserve(samples.size());
    wps.push_back(q_start);
    Vec6 q_prev = q_start;
    double worst_pe = 0.0, min_z = 1e9;
    for (size_t k = 1; k < samples.size(); ++k) {
      Vec6 q_sol;
      double pe = 0.0, re = 0.0, sv = 0.0;
      bool any_strict_quat = std::any_of(has_quat.begin(), has_quat.end(), [](bool b) { return b; });
      bool ik_ok = solveIK(samples[k].first, samples[k].second.toRotationMatrix(), q_prev, q_sol, pe, re, sv, false);
      if (!ik_ok && !any_strict_quat) {
        ik_ok = solveIK(samples[k].first, samples[k].second.toRotationMatrix(), q_prev, q_sol, pe, re, sv, true);
      }
      if (!ik_ok) {
        std::ostringstream oss;
        oss << "IK failed at step " << k << "/" << (samples.size() - 1) << " err=" << (pe * 1000.0) << "mm";
        err_out = oss.str();
        return nullptr;
      }
      double dj = (q_sol - q_prev).cwiseAbs().maxCoeff();
      if (dj > 0.25) {
        std::ostringstream oss;
        oss << "branch jump " << dj << " rad at step " << k;
        err_out = oss.str();
        return nullptr;
      }
      double z = minLinkZ(q_sol);
      min_z = std::min(min_z, z);
      if (z < min_link_z) {
        std::ostringstream oss;
        oss << "clearance violation min_z=" << z << "m < " << min_link_z << "m";
        err_out = oss.str();
        return nullptr;
      }
      double sc_dist = 0.0;
      if (!isSelfCollisionFree(q_sol, sc_dist)) {
        std::ostringstream oss;
        oss << "self-collision risk dist=" << (sc_dist * 1000.0) << "mm at step " << k;
        err_out = oss.str();
        return nullptr;
      }
      worst_pe = std::max(worst_pe, pe);
      wps.push_back(q_sol);
      q_prev = q_sol;
    }

    auto traj = std::make_unique<SampledPathTraj>(wps, lim, tot_pos, tot_rot, 0.20);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << "ok wps=" << targets.size()
        << " dist=" << (tot_pos * 1000.0) << "mm"
        << std::setprecision(2) << " dur=" << traj->duration() << "s"
        << " ik_err=" << (worst_pe * 1000.0) << "mm"
        << std::setprecision(3) << " min_z=" << min_z << "m";
    summary_out = oss.str();
    return traj;
  }
};

}  // namespace a1_smooth
