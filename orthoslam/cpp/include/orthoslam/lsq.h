// Small dense robust least squares (Levenberg-Marquardt with IRLS weights and
// central-difference Jacobians) for the front-end's few-parameter problems:
// single-frame DOP poses and motion-only tracking. Mirrors the
// scipy.optimize.least_squares calls of the Python front-end (losses
// "linear", "soft_l1", "cauchy" with f_scale).
#pragma once

#include <cmath>
#include <functional>

#include "orthoslam/common.h"

namespace orthoslam {

enum class Loss { Linear, SoftL1, Cauchy };

struct LsqOptions {
  Loss loss = Loss::Linear;
  double f_scale = 1.0;
  int max_iterations = 50;
  double ftol = 1e-8;   // relative cost decrease
  double xtol = 1e-8;   // relative step
};

// rho(z) and rho'(z) of scipy's losses, z = (r / f_scale)^2.
inline void robustLoss(Loss loss, double z, double& rho, double& drho) {
  switch (loss) {
    case Loss::Linear: rho = z; drho = 1; break;
    case Loss::SoftL1: rho = 2 * (std::sqrt(1 + z) - 1); drho = 1 / std::sqrt(1 + z); break;
    case Loss::Cauchy: rho = std::log1p(z); drho = 1 / (1 + z); break;
  }
}

template <int N>
struct LsqResult {
  Eigen::Matrix<double, N, 1> x;
  double cost = 0;
  int iterations = 0;
  Eigen::Matrix<double, Eigen::Dynamic, N> jacobian;   // at the solution, unweighted
};

// Minimizes sum f^2 rho((r_i(x) / f)^2) for r = fn(x).
template <int N>
LsqResult<N> leastSquares(const std::function<VecX(const Eigen::Matrix<double, N, 1>&)>& fn,
                          const Eigen::Matrix<double, N, 1>& x0, const LsqOptions& opt) {
  using VecN = Eigen::Matrix<double, N, 1>;
  using MatN = Eigen::Matrix<double, N, N>;
  const double f2 = opt.f_scale * opt.f_scale;
  auto cost = [&](const VecX& r) {
    double c = 0, rho = 0, drho = 0;
    for (Eigen::Index i = 0; i < r.size(); ++i) {
      robustLoss(opt.loss, r[i] * r[i] / f2, rho, drho);
      c += f2 * rho;
    }
    return 0.5 * c;
  };
  auto jac = [&](const VecN& x, const VecX& r0) {
    Eigen::Matrix<double, Eigen::Dynamic, N> J(r0.size(), N);
    for (int k = 0; k < N; ++k) {
      const double h = 1e-6 * std::max(1.0, std::abs(x[k]));
      VecN xp = x, xm = x;
      xp[k] += h;
      xm[k] -= h;
      J.col(k) = (fn(xp) - fn(xm)) / (2 * h);
    }
    return J;
  };

  LsqResult<N> out;
  VecN x = x0;
  VecX r = fn(x);
  double c = cost(r);
  double lambda = 1e-3;
  int it = 0;
  for (; it < opt.max_iterations; ++it) {
    const auto J = jac(x, r);
    VecX w(r.size());
    double rho = 0, drho = 0;
    for (Eigen::Index i = 0; i < r.size(); ++i) {
      robustLoss(opt.loss, r[i] * r[i] / f2, rho, drho);
      w[i] = drho;
    }
    const MatN H = J.transpose() * w.asDiagonal() * J;
    const VecN g = J.transpose() * (w.array() * r.array()).matrix();
    bool accepted = false;
    for (int attempt = 0; attempt < 10 && !accepted; ++attempt) {
      MatN Hd = H;
      Hd.diagonal() += lambda * H.diagonal().cwiseMax(1e-12);
      const VecN dx = -Hd.ldlt().solve(g);
      if (!dx.allFinite()) {
        lambda *= 10;
        continue;
      }
      const VecN xn = x + dx;
      const VecX rn = fn(xn);
      const double cn = cost(rn);
      if (std::isfinite(cn) && cn < c) {
        const bool small_step = dx.norm() < opt.xtol * (opt.xtol + x.norm());
        const bool small_cost = c - cn < opt.ftol * c;
        x = xn;
        r = rn;
        c = cn;
        lambda = std::max(lambda / 10, 1e-12);
        accepted = true;
        if (small_step || small_cost) it = opt.max_iterations;
      } else {
        lambda *= 10;
      }
    }
    if (!accepted) break;
  }
  out.x = x;
  out.cost = c;
  out.iterations = it;
  out.jacobian = jac(x, r);
  return out;
}

}  // namespace orthoslam
