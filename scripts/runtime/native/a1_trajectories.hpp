#pragma once
// Time-optimal C2 trajectories: 7-segment S-curve, quintic retarget, C2 VLA chunk blend, and TOPP.

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "a1_model.hpp"

namespace a1_smooth {

inline void stepStreamBraking(const Vec6& target, Vec6& p, Vec6& v, Vec6& a,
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

class SCurve1D {
 public:
  struct Seg {
    double dt, j, p0, v0, a0;
  };
  double distance = 0.0;
  double duration = 0.0;
  std::array<Seg, 7> segs{};

  void build(double dist, double v_max, double a_max, double j_max) {
    distance = std::abs(dist);
    if (distance < 1e-12) {
      duration = 0.0;
      return;
    }
    double vm = std::max(v_max, 1e-6);
    double am = std::max(a_max, 1e-6);
    double jm = std::max(j_max, 1e-6);

    double tj = 0.0, ta = 0.0, tv = 0.0;
    if (vm * jm >= am * am) {
      tj = am / jm;
      ta = vm / am - tj;
    } else {
      tj = std::sqrt(vm / jm);
      ta = 0.0;
    }

    double d_acc_dec = vm * (2.0 * tj + ta);
    if (d_acc_dec <= distance) {
      tv = (distance - d_acc_dec) / vm;
    } else {
      tv = 0.0;
      double d_a_crit = 2.0 * am * am * am / (jm * jm);
      if (distance >= d_a_crit) {
        tj = am / jm;
        double disc = std::max(0.0, 9.0 * tj * tj - 4.0 * (2.0 * tj * tj - distance / am));
        ta = 0.5 * (-3.0 * tj + std::sqrt(disc));
      } else {
        ta = 0.0;
        tj = std::cbrt(distance / (2.0 * jm));
      }
    }

    duration = 4.0 * tj + 2.0 * ta + tv;
    std::array<std::pair<double, double>, 7> dj = {
        {{tj, +jm}, {ta, 0.0}, {tj, -jm}, {tv, 0.0}, {tj, -jm}, {ta, 0.0}, {tj, +jm}}};
    double p = 0.0, v = 0.0, a = 0.0;
    for (int i = 0; i < 7; ++i) {
      double dt = dj[i].first;
      double jk = dj[i].second;
      segs[i] = {dt, jk, p, v, a};
      p += v * dt + 0.5 * a * dt * dt + (1.0 / 6.0) * jk * dt * dt * dt;
      v += a * dt + 0.5 * jk * dt * dt;
      a += jk * dt;
    }
  }

  void eval(double t, double& p, double& v, double& a) const {
    if (duration <= 0.0 || t <= 0.0) {
      p = v = a = 0.0;
      return;
    }
    if (t >= duration) {
      p = distance;
      v = a = 0.0;
      return;
    }
    double rem = t;
    for (int i = 0; i < 7; ++i) {
      const auto& s = segs[i];
      if (rem <= s.dt) {
        p = s.p0 + s.v0 * rem + 0.5 * s.a0 * rem * rem + (1.0 / 6.0) * s.j * rem * rem * rem;
        v = s.v0 + s.a0 * rem + 0.5 * s.j * rem * rem;
        a = s.a0 + s.j * rem;
        return;
      }
      rem -= s.dt;
    }
    p = distance;
    v = a = 0.0;
  }
};

struct Trajectory {
  virtual ~Trajectory() = default;
  virtual double duration() const = 0;
  virtual Vec6 endPosition() const = 0;
  virtual void eval(double t, Vec6& p, Vec6& v, Vec6& a) const = 0;
};

class ChainedTraj final : public Trajectory {
 public:
  std::unique_ptr<Trajectory> first;
  std::unique_ptr<Trajectory> second;

  ChainedTraj(std::unique_ptr<Trajectory> a, std::unique_ptr<Trajectory> b)
      : first(std::move(a)), second(std::move(b)) {}

  double duration() const override { return first->duration() + second->duration(); }
  Vec6 endPosition() const override { return second->endPosition(); }
  void eval(double t, Vec6& p, Vec6& v, Vec6& a) const override {
    double t1 = first->duration();
    if (t < t1) {
      first->eval(t, p, v, a);
    } else {
      second->eval(t - t1, p, v, a);
    }
  }
};

class SCurveJointTraj final : public Trajectory {
 public:
  Vec6 q0, q1, delta;
  SCurve1D prof;
  double scale = 1.0;
  double dur = 0.001;

  SCurveJointTraj(const Vec6& a0, const Vec6& a1, const MotionLimits& lim, double min_dur = 0.16)
      : q0(a0), q1(a1), delta(a1 - a0) {
    Vec6 dist = delta.cwiseAbs();
    double sv = 1e9, sa = 1e9, sj = 1e9;
    bool any = false;
    for (int i = 0; i < DOF; ++i) {
      if (dist[i] > 1e-6) {
        any = true;
        sv = std::min(sv, lim.max_vel[i] / dist[i]);
        sa = std::min(sa, lim.max_acc[i] / dist[i]);
        sj = std::min(sj, lim.max_jerk[i] / dist[i]);
      }
    }
    if (!any) {
      dur = 1e-3;
      return;
    }
    prof.build(1.0, sv, sa, sj);
    scale = std::max(1.0, min_dur / std::max(prof.duration, 1e-6));
    dur = std::max(prof.duration * scale, 1e-3);
  }

  double duration() const override { return dur; }
  Vec6 endPosition() const override { return q1; }
  void eval(double t, Vec6& p, Vec6& v, Vec6& a) const override {
    if (t <= 0.0) {
      p = q0;
      v.setZero();
      a.setZero();
      return;
    }
    if (t >= dur) {
      p = q1;
      v.setZero();
      a.setZero();
      return;
    }
    double s, ds, d2s;
    prof.eval(t / scale, s, ds, d2s);
    ds /= scale;
    d2s /= (scale * scale);
    p = q0 + s * delta;
    v = ds * delta;
    a = d2s * delta;
  }
};

class QuinticJointTraj final : public Trajectory {
 public:
  Vec6 c0, c1, c2, c3, c4, c5, q1;
  double dur = 0.2;

  QuinticJointTraj(const Vec6& q0, const Vec6& v0, const Vec6& a0, const Vec6& goal,
                   const MotionLimits& lim, const Vec6& lo, const Vec6& hi, double min_dur = 0.16)
      : q1(goal) {
    Vec6 dist = (goal - q0).cwiseAbs();
    double tv = (1.875 * dist.cwiseQuotient(lim.max_vel)).maxCoeff();
    double ta = (5.7735027 * dist.cwiseQuotient(lim.max_acc)).cwiseSqrt().maxCoeff();
    double tj = (60.0 * dist.cwiseQuotient(lim.max_jerk)).array().pow(1.0 / 3.0).maxCoeff();
    double ts = (1.8 * v0.cwiseAbs().cwiseQuotient(lim.max_acc)).maxCoeff();
    dur = std::max({min_dur, tv, ta, tj, ts});

    for (int iter = 0; iter < 10; ++iter) {
      fit(q0, v0, a0, goal, dur);
      double v_rat = 0.0, a_rat = 0.0, j_rat = 0.0;
      bool lim_viol = false;
      for (int k = 0; k <= 40; ++k) {
        double u = dur * k / 40.0;
        Vec6 pk, vk, ak;
        eval(u, pk, vk, ak);
        Vec6 jk = 6.0 * c3 + 24.0 * c4 * u + 60.0 * c5 * u * u;
        v_rat = std::max(v_rat, vk.cwiseAbs().cwiseQuotient(lim.max_vel).maxCoeff());
        a_rat = std::max(a_rat, ak.cwiseAbs().cwiseQuotient(lim.max_acc).maxCoeff());
        j_rat = std::max(j_rat, jk.cwiseAbs().cwiseQuotient(lim.max_jerk).maxCoeff());
        if ((pk.array() < lo.array() - 1e-4).any() || (pk.array() > hi.array() + 1e-4).any()) {
          lim_viol = true;
        }
      }
      double sc = std::max({v_rat, std::sqrt(a_rat), std::cbrt(j_rat)});
      if (sc <= 1.03 && !lim_viol) break;
      dur *= std::max(sc * 1.05, lim_viol ? 1.25 : 1.05);
    }
    fit(q0, v0, a0, goal, dur);
  }

  void fit(const Vec6& q0, const Vec6& v0, const Vec6& a0, const Vec6& goal, double T) {
    double T2 = T * T, T3 = T2 * T, T4 = T3 * T, T5 = T4 * T;
    Vec6 dq = goal - q0 - v0 * T - 0.5 * a0 * T2;
    Vec6 dv = -v0 - a0 * T;
    Vec6 da = -a0;
    c0 = q0;
    c1 = v0;
    c2 = 0.5 * a0;
    c3 = 10.0 * dq / T3 - 4.0 * dv / T2 + da / (2.0 * T);
    c4 = -15.0 * dq / T4 + 7.0 * dv / T3 - da / T2;
    c5 = 6.0 * dq / T5 - 3.0 * dv / T4 + da / (2.0 * T3);
  }

  double duration() const override { return dur; }
  Vec6 endPosition() const override { return q1; }
  void eval(double t, Vec6& p, Vec6& v, Vec6& a) const override {
    if (t >= dur) {
      p = q1;
      v.setZero();
      a.setZero();
      return;
    }
    double u = std::clamp(t, 0.0, dur);
    double u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
    p = c0 + c1 * u + c2 * u2 + c3 * u3 + c4 * u4 + c5 * u5;
    v = c1 + 2.0 * c2 * u + 3.0 * c3 * u2 + 4.0 * c4 * u3 + 5.0 * c5 * u4;
    a = 2.0 * c2 + 6.0 * c3 * u + 12.0 * c4 * u2 + 20.0 * c5 * u3;
  }
};

class TimedJointChunkTraj final : public Trajectory {
 public:
  std::vector<double> ts;
  std::vector<Vec6> qs;
  std::vector<Vec6> vs;
  Vec6 lim_acc = Vec6::Constant(5.0);
  double dur = 0.001;
  double blend_T = 0.0;
  Vec6 rc0 = Vec6::Zero(), rc1 = Vec6::Zero(), rc2 = Vec6::Zero();
  Vec6 rc3 = Vec6::Zero(), rc4 = Vec6::Zero(), rc5 = Vec6::Zero();

  TimedJointChunkTraj(const Vec6& p0, const Vec6& v0, const Vec6& a0,
                      const std::vector<double>& chunk_t, const std::vector<Vec6>& chunk_q,
                      const MotionLimits& lim)
      : lim_acc(lim.max_acc) {
    ts.reserve(chunk_t.size() + 1);
    qs.reserve(chunk_q.size() + 1);

    // Anchor chunk spline at t=0 smoothly from chunk's own initial slope (no jump-slam into p0)
    Vec6 q_c0 = chunk_q[0];
    if (chunk_q.size() >= 2 && chunk_t[0] > 1e-4) {
      double dt01 = std::max(chunk_t[1] - chunk_t[0], 0.01);
      Vec6 v_init = (chunk_q[1] - chunk_q[0]) / dt01;
      for (int j = 0; j < DOF; ++j) {
        v_init[j] = std::clamp(v_init[j], -lim.max_vel[j], lim.max_vel[j]);
      }
      q_c0 = chunk_q[0] - v_init * std::min(chunk_t[0], 0.08);
    }
    ts.push_back(0.0);
    qs.push_back(q_c0);

    double t_prev = 0.0;
    for (size_t i = 0; i < chunk_t.size(); ++i) {
      double ti = std::max(chunk_t[i], t_prev + 0.005);
      double dt_min_v = ((chunk_q[i] - qs.back()).cwiseAbs().cwiseQuotient(lim.max_vel)).maxCoeff();
      ti = std::max(ti, t_prev + dt_min_v);
      ts.push_back(ti);
      qs.push_back(chunk_q[i]);
      t_prev = ti;
    }
    int n = static_cast<int>(ts.size());
    dur = std::max(ts.back(), 1e-3);
    vs.assign(n, Vec6::Zero());
    if (n >= 2) {
      Vec6 sl0 = (qs[1] - qs[0]) / std::max(ts[1] - ts[0], 1e-4);
      for (int j = 0; j < DOF; ++j) {
        vs[0][j] = std::clamp(sl0[j], -lim.max_vel[j], lim.max_vel[j]);
      }
    }
    vs[n - 1].setZero();
    for (int i = 1; i < n - 1; ++i) {
      double dt0 = ts[i] - ts[i - 1];
      double dt1 = ts[i + 1] - ts[i];
      Vec6 sl = (qs[i] - qs[i - 1]) / dt0;
      Vec6 sr = (qs[i + 1] - qs[i]) / dt1;
      for (int j = 0; j < DOF; ++j) {
        if (sl[j] * sr[j] > 0.0 && std::abs(sl[j] + sr[j]) > 1e-12) {
          vs[i][j] = std::clamp(2.0 * sl[j] * sr[j] / (sl[j] + sr[j]),
                                -lim.max_vel[j], lim.max_vel[j]);
        }
      }
    }

    // C2-continuous quintic residual blend from current (p0, v0, a0) onto chunk spline over blend_T
    Vec6 pc0, vc0, ac0;
    evalNominal(0.0, pc0, vc0, ac0);
    Vec6 dp0 = p0 - pc0;
    Vec6 dv0 = v0 - vc0;
    Vec6 da0 = a0 - ac0;
    double tb_p = std::sqrt((6.0 * dp0.cwiseAbs().cwiseQuotient(lim.max_acc)).maxCoeff());
    double tb_v = (2.8 * dv0.cwiseAbs().cwiseQuotient(lim.max_acc)).maxCoeff();
    blend_T = std::clamp(std::max({0.18, tb_p, tb_v}), 0.18, std::min(0.45, dur));
    if (blend_T > 1e-3) {
      rc0 = dp0;
      rc1 = dv0 * blend_T;
      rc2 = 0.5 * da0 * blend_T * blend_T;
      rc3 = -10.0 * rc0 - 6.0 * rc1 - 3.0 * rc2;
      rc4 = 15.0 * rc0 + 8.0 * rc1 + 3.0 * rc2;
      rc5 = -6.0 * rc0 - 3.0 * rc1 - rc2;
    }
  }

  double duration() const override { return dur; }
  Vec6 endPosition() const override { return qs.back(); }

  void evalNominal(double t, Vec6& p, Vec6& v, Vec6& a) const {
    if (t <= 0.0) {
      p = qs.front();
      v = vs.front();
      a.setZero();
      return;
    }
    if (t >= dur) {
      p = qs.back();
      v.setZero();
      a.setZero();
      return;
    }
    auto it = std::upper_bound(ts.begin(), ts.end(), t);
    int idx = std::max(0, static_cast<int>(it - ts.begin()) - 1);
    idx = std::min(idx, static_cast<int>(ts.size()) - 2);
    double h = std::max(ts[idx + 1] - ts[idx], 1e-6);
    double u = std::clamp((t - ts[idx]) / h, 0.0, 1.0);
    double u2 = u * u, u3 = u2 * u;

    const Vec6& q0 = qs[idx];
    const Vec6& q1 = qs[idx + 1];
    Vec6 m0 = vs[idx] * h;
    Vec6 m1 = vs[idx + 1] * h;

    double h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u, h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
    double dh00 = (6 * u2 - 6 * u) / h, dh10 = (3 * u2 - 4 * u + 1) / h,
           dh01 = (-6 * u2 + 6 * u) / h, dh11 = (3 * u2 - 2 * u) / h;
    double d2h00 = (12 * u - 6) / (h * h), d2h10 = (6 * u - 4) / (h * h),
           d2h01 = (-12 * u + 6) / (h * h), d2h11 = (6 * u - 2) / (h * h);

    p = h00 * q0 + h10 * m0 + h01 * q1 + h11 * m1;
    v = dh00 * q0 + dh10 * m0 + dh01 * q1 + dh11 * m1;
    a = d2h00 * q0 + d2h10 * m0 + d2h01 * q1 + d2h11 * m1;
  }

  void eval(double t, Vec6& p, Vec6& v, Vec6& a) const override {
    evalNominal(t, p, v, a);
    if (t >= 0.0 && t < blend_T && blend_T > 1e-3) {
      double u = t / blend_T;
      double u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
      Vec6 r = rc0 + rc1 * u + rc2 * u2 + rc3 * u3 + rc4 * u4 + rc5 * u5;
      Vec6 dr = (rc1 + 2.0 * rc2 * u + 3.0 * rc3 * u2 + 4.0 * rc4 * u3 + 5.0 * rc5 * u4) / blend_T;
      Vec6 ddr = (2.0 * rc2 + 6.0 * rc3 * u + 12.0 * rc4 * u2 + 20.0 * rc5 * u3) /
                 (blend_T * blend_T);
      p += r;
      v += dr;
      a += ddr;
    }
    a = a.cwiseMax(-1.6 * lim_acc).cwiseMin(1.6 * lim_acc);
  }
};

class SampledPathTraj final : public Trajectory {
 public:
  std::vector<Vec6> q;
  std::vector<Vec6> m;
  double ds = 1.0;

  // Time-Optimal Path Parameterization (TOPP) lookup tables in time t in [0, total_dur]
  std::vector<double> t_grid;
  std::vector<double> s_grid;
  std::vector<double> ds_grid;
  std::vector<double> d2s_grid;
  double total_dur = 0.001;

  SampledPathTraj(const std::vector<Vec6>& wps, const MotionLimits& lim, double pos_dist,
                  double rot_dist, double min_dur = 0.20)
      : q(wps) {
    int n = static_cast<int>(q.size());
    ds = 1.0 / (n - 1);
    m.assign(n, Vec6::Zero());
    m[0] = (q[1] - q[0]) / ds;
    m[n - 1] = (q[n - 1] - q[n - 2]) / ds;
    for (int i = 1; i < n - 1; ++i) {
      Vec6 sl = (q[i] - q[i - 1]) / ds;
      Vec6 sr = (q[i + 1] - q[i]) / ds;
      for (int j = 0; j < DOF; ++j) {
        if (sl[j] * sr[j] > 0.0 && std::abs(sl[j] + sr[j]) > 1e-12) {
          m[i][j] = 2.0 * sl[j] * sr[j] / (sl[j] + sr[j]);
        }
      }
    }

    // Build TOPP grid along s in [0, 1]
    const int M = std::clamp(n * 3, 120, 400);
    const double dsu = 1.0 / M;
    std::vector<double> sd_max(M + 1, 1e9);
    std::vector<double> sdd_max(M + 1, 1e9);

    double sv_lin = lim.max_lin_vel / std::max(pos_dist, 1e-6);
    double sv_rot = lim.max_ang_vel / std::max(rot_dist, 1e-6);
    double sa_lin = lim.max_lin_acc / std::max(pos_dist, 1e-6);

    for (int k = 0; k <= M; ++k) {
      double s = static_cast<double>(k) / M;
      Vec6 qv, dq, d2q;
      evalPath(s, qv, dq, d2q);
      Vec6 adq = dq.cwiseAbs().cwiseMax(1e-6);
      Vec6 ad2q = d2q.cwiseAbs().cwiseMax(1e-6);

      double sv_j = lim.max_vel.cwiseQuotient(adq).minCoeff();
      double sv_c = (0.82 * lim.max_acc.cwiseQuotient(ad2q)).cwiseSqrt().minCoeff();
      sd_max[k] = std::min({sv_j, sv_c, sv_lin, sv_rot});

      double sa_j = (0.92 * lim.max_acc.cwiseQuotient(adq)).minCoeff();
      sdd_max[k] = std::min(sa_j, sa_lin);
    }

    // Forward-Backward TOPP integration in sd^2: d(sd^2)/ds = 2 * sdd
    std::vector<double> sd(M + 1, 0.0);
    sd[0] = 0.0;
    for (int k = 0; k < M; ++k) {
      double a_loc = std::min(sdd_max[k], sdd_max[k + 1]);
      double v_next = std::sqrt(std::max(0.0, sd[k] * sd[k] + 2.0 * a_loc * dsu));
      sd[k + 1] = std::min(sd_max[k + 1], v_next);
    }
    sd[M] = 0.0;
    for (int k = M; k > 0; --k) {
      double a_loc = std::min(sdd_max[k], sdd_max[k - 1]);
      double v_prev = std::sqrt(std::max(0.0, sd[k] * sd[k] + 2.0 * a_loc * dsu));
      sd[k - 1] = std::min(sd[k - 1], v_prev);
    }

    // Convert sd(s) -> raw time grid t_raw(s)
    std::vector<double> t_raw(M + 1, 0.0);
    for (int k = 0; k < M; ++k) {
      double v_avg = 0.5 * (sd[k] + sd[k + 1]);
      double dt_seg = (v_avg > 1e-6) ? (dsu / v_avg) : std::sqrt(2.0 * dsu / std::max(sdd_max[k], 1e-4));
      t_raw[k + 1] = t_raw[k] + dt_seg;
    }
    double T_raw = std::max(t_raw[M], min_dur);
    if (t_raw[M] < min_dur && t_raw[M] > 1e-6) {
      double sc = min_dur / t_raw[M];
      for (double& tv : t_raw) tv *= sc;
      for (double& sv : sd) sv /= sc;
    }

    // Uniform time resample + 2-pass triangular smoothing for C2 jerk-limited profile
    const int K_t = std::clamp(static_cast<int>(std::ceil(T_raw / 0.005)), 60, 1200);
    double dt_u = T_raw / K_t;
    std::vector<double> v_u(K_t + 1, 0.0);
    int j_idx = 0;
    for (int i = 1; i < K_t; ++i) {
      double ti = i * dt_u;
      while (j_idx + 1 < M && t_raw[j_idx + 1] < ti) ++j_idx;
      double span = std::max(t_raw[j_idx + 1] - t_raw[j_idx], 1e-9);
      double alpha = std::clamp((ti - t_raw[j_idx]) / span, 0.0, 1.0);
      v_u[i] = (1.0 - alpha) * sd[j_idx] + alpha * sd[j_idx + 1];
    }

    double t_jerk_ramp = std::clamp(0.75 * lim.max_lin_acc / std::max(lim.max_lin_jerk, 1.0), 0.035, 0.085);
    int W = std::clamp(static_cast<int>(std::round(t_jerk_ramp / dt_u)), 3, 25);
    std::vector<double> cur(K_t + 1 + 2 * W, 0.0);
    for (int i = 0; i <= K_t; ++i) cur[i + W] = v_u[i];
    for (int pass = 0; pass < 2; ++pass) {
      int L = static_cast<int>(cur.size());
      std::vector<double> nxt(L, 0.0);
      int half = W / 2;
      for (int i = 0; i < L; ++i) {
        double sum = 0.0;
        int cnt = 2 * half + 1;
        for (int d = -half; d <= half; ++d) {
          int idx = i + d;
          if (idx >= 0 && idx < L) sum += cur[idx];
        }
        nxt[i] = sum / cnt;
      }
      nxt.front() = 0.0;
      nxt.back() = 0.0;
      cur.swap(nxt);
    }

    int N_tot = static_cast<int>(cur.size());
    t_grid.resize(N_tot);
    s_grid.resize(N_tot, 0.0);
    ds_grid = cur;
    for (int i = 0; i < N_tot; ++i) t_grid[i] = i * dt_u;
    for (int i = 1; i < N_tot; ++i) {
      s_grid[i] = s_grid[i - 1] + 0.5 * (ds_grid[i - 1] + ds_grid[i]) * dt_u;
    }
    double area = std::max(s_grid.back(), 1e-9);
    for (int i = 0; i < N_tot; ++i) {
      s_grid[i] /= area;
      ds_grid[i] /= area;
    }
    s_grid.front() = 0.0;
    s_grid.back() = 1.0;
    ds_grid.front() = 0.0;
    ds_grid.back() = 0.0;

    d2s_grid.assign(N_tot, 0.0);
    for (int i = 1; i < N_tot - 1; ++i) {
      d2s_grid[i] = (ds_grid[i + 1] - ds_grid[i - 1]) / (2.0 * dt_u);
    }
    total_dur = t_grid.back();

    // Verify exact velocity/accel compliance and scale uniformly if needed
    double peak_vr = 0.0, peak_ar = 0.0;
    for (int i = 0; i < N_tot; ++i) {
      Vec6 qv, dq, d2q;
      evalPath(s_grid[i], qv, dq, d2q);
      Vec6 v = dq * ds_grid[i];
      Vec6 a = d2q * (ds_grid[i] * ds_grid[i]) + dq * d2s_grid[i];
      peak_vr = std::max(peak_vr, v.cwiseAbs().cwiseQuotient(lim.max_vel).maxCoeff());
      peak_ar = std::max(peak_ar, a.cwiseAbs().cwiseQuotient(lim.max_acc).maxCoeff());
    }
    double sc = std::max({1.0, peak_vr, std::sqrt(peak_ar)});
    if (sc > 1.001) {
      for (int i = 0; i < N_tot; ++i) {
        t_grid[i] *= sc;
        ds_grid[i] /= sc;
        d2s_grid[i] /= (sc * sc);
      }
      total_dur = t_grid.back();
    }
  }

  void evalPath(double s, Vec6& q_val, Vec6& dq_ds, Vec6& d2q_ds2) const {
    int n = static_cast<int>(q.size());
    double sc = std::clamp(s, 0.0, 1.0);
    if (sc >= 1.0) {
      q_val = q.back();
      dq_ds = m.back();
      d2q_ds2.setZero();
      return;
    }
    int idx = std::min(static_cast<int>(sc / ds), n - 2);
    double h = ds;
    double tau = (sc - idx * h) / h;
    double t2 = tau * tau, t3 = t2 * tau;

    const Vec6& q0 = q[idx];
    const Vec6& q1 = q[idx + 1];
    Vec6 m0 = m[idx] * h;
    Vec6 m1 = m[idx + 1] * h;

    double h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + tau, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
    double dh00 = (6 * t2 - 6 * tau) / h, dh10 = (3 * t2 - 4 * tau + 1) / h,
           dh01 = (-6 * t2 + 6 * tau) / h, dh11 = (3 * t2 - 2 * tau) / h;
    double d2h00 = (12 * tau - 6) / (h * h), d2h10 = (6 * tau - 4) / (h * h),
           d2h01 = (-12 * tau + 6) / (h * h), d2h11 = (6 * tau - 2) / (h * h);

    q_val = h00 * q0 + h10 * m0 + h01 * q1 + h11 * m1;
    dq_ds = dh00 * q0 + dh10 * m0 + dh01 * q1 + dh11 * m1;
    d2q_ds2 = d2h00 * q0 + d2h10 * m0 + d2h01 * q1 + d2h11 * m1;
  }

  double duration() const override { return std::max(total_dur, 1e-3); }
  Vec6 endPosition() const override { return q.back(); }
  void eval(double t, Vec6& p, Vec6& v, Vec6& a) const override {
    if (t <= 0.0) {
      p = q.front();
      v.setZero();
      a.setZero();
      return;
    }
    if (t >= total_dur) {
      p = q.back();
      v.setZero();
      a.setZero();
      return;
    }
    int N = static_cast<int>(t_grid.size());
    double dt_u = t_grid[1] - t_grid[0];
    int idx = std::min(static_cast<int>(t / dt_u), N - 2);
    double alpha = std::clamp((t - t_grid[idx]) / dt_u, 0.0, 1.0);
    double s = (1.0 - alpha) * s_grid[idx] + alpha * s_grid[idx + 1];
    double ds_dt = (1.0 - alpha) * ds_grid[idx] + alpha * ds_grid[idx + 1];
    double d2s_dt2 = (1.0 - alpha) * d2s_grid[idx] + alpha * d2s_grid[idx + 1];

    Vec6 dq_ds, d2q_ds2;
    evalPath(s, p, dq_ds, d2q_ds2);
    v = dq_ds * ds_dt;
    a = d2q_ds2 * (ds_dt * ds_dt) + dq_ds * d2s_dt2;
  }
};

}  // namespace a1_smooth
