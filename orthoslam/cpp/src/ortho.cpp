#include "orthoslam/ortho.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "orthoslam/lsq.h"

namespace orthoslam {

namespace {

Mat3 leftRotate(const Mat3& R0, const Vec3& w) { return Sophus::SO3d::exp(w).matrix() * R0; }

// k distinct indices out of n (partial Fisher-Yates).
std::vector<int> sampleDistinct(int n, int k, std::mt19937_64& rng) {
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  for (int i = 0; i < k; ++i) {
    std::uniform_int_distribution<int> d(i, n - 1);
    std::swap(idx[i], idx[d(rng)]);
  }
  idx.resize(k);
  return idx;
}

template <typename Rows>
Points2 gather(const Points2& P, const Rows& rows) {
  Points2 out(rows.size(), 2);
  for (size_t i = 0; i < rows.size(); ++i) out.row(i) = P.row(rows[i]);
  return out;
}

// |epipolar residual| < thr, optionally with horizontal cheirality.
std::vector<bool> orthoInliers(const Mat3& K, const Mat3& R, const Vec2& Cxy, const Points2& x, const Points2& XY,
                               double thr, bool cheirality) {
  const Mat3 F = orthoF(K, R, Vec3(Cxy.x(), Cxy.y(), 0));
  const Mat3 Kinv = K.inverse();
  std::vector<bool> inl(x.rows());
  for (Eigen::Index i = 0; i < x.rows(); ++i) {
    bool ok = std::abs(epiResidual(F, x.row(i), XY.row(i))) < thr;
    if (ok && cheirality) {
      const Vec3 d = rayWorld(Kinv, R, x.row(i));
      ok = d.head<2>().dot(XY.row(i).transpose() - Cxy) > 0;
    }
    inl[i] = ok;
  }
  return inl;
}

}  // namespace

int OrthoPose::numInliers() const { return static_cast<int>(std::count(inliers.begin(), inliers.end(), true)); }

Points2 selectRows(const Points2& P, const std::vector<bool>& mask) {
  std::vector<int> rows;
  for (size_t i = 0; i < mask.size(); ++i)
    if (mask[i]) rows.push_back(static_cast<int>(i));
  return gather(P, rows);
}

Mat3 orthoF(const Mat3& K, const Mat3& R, const Vec3& C) {
  Mat3 M;
  M << 0, -1, C.y(), 1, 0, -C.x(), 0, 0, 0;
  return K.inverse().transpose() * R.transpose() * M;
}

double epiResidual(const Mat3& F, const Vec2& x, const Vec2& XY) {
  const Vec3 l = F * XY.homogeneous();
  return x.homogeneous().dot(l) / l.head<2>().norm();
}

double triangulateHeight(const Mat3& Kinv, const Mat3& R, const Vec3& C, const Vec2& x, const Vec2& XY, double* miss) {
  const Vec3 d = rayWorld(Kinv, R, x);
  const Vec2 g = XY - C.head<2>();
  const Vec2 dh = d.head<2>();
  const double t = g.dot(dh) / dh.squaredNorm();
  if (miss) *miss = std::abs(dh.x() * g.y() - dh.y() * g.x()) / dh.norm();
  return t * d.z();
}

std::optional<std::pair<Mat3, Vec2>> linearOrthoF(const Mat3& K, const Points2& x, const Points2& XY) {
  const Eigen::Index n = x.rows();
  const Mat3 Kinv = K.inverse();
  const Vec2 mu = XY.colwise().mean();
  double mean_dist = 0;
  for (Eigen::Index i = 0; i < n; ++i) mean_dist += (XY.row(i).transpose() - mu).norm();
  mean_dist /= n;
  if (!(mean_dist > 1e-12)) return std::nullopt;
  const double s = std::sqrt(2.0) / mean_dist;
  Mat3 T;
  T << s, 0, -s * mu.x(), 0, s, -s * mu.y(), 0, 0, 1;
  Eigen::Matrix<double, Eigen::Dynamic, 9> A(n, 9);
  std::vector<Vec3> m(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    m[i] = Kinv * x.row(i).transpose().homogeneous();
    const Vec3 p = T * XY.row(i).transpose().homogeneous();
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) A(i, 3 * a + b) = m[i][a] * p[b];
  }
  Eigen::JacobiSVD<MatX> svd(A, Eigen::ComputeFullV);
  const Eigen::Matrix<double, 9, 1> v = svd.matrixV().col(8);
  Mat3 Fn;
  Fn << v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8];
  const Mat3 Fh = Fn * T;
  Eigen::JacobiSVD<Mat3> svd_f(Fh, Eigen::ComputeFullV);
  const Vec3 nul = svd_f.matrixV().col(2);
  if (std::abs(nul.z()) < 1e-15) return std::nullopt;
  const Vec2 Cxy = nul.head<2>() / nul.z();
  Eigen::Matrix<double, 3, 2> B;
  B << 0, -1, 1, 0, 0, 0;
  double best_score = -1;
  Mat3 best_R;
  for (double sgn : {1.0, -1.0}) {
    const Mat3 M = sgn * Fh.leftCols<2>() * B.transpose();
    Eigen::JacobiSVD<Mat3> svd_m(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Mat3 U = svd_m.matrixU(), V = svd_m.matrixV();
    const Mat3 Rt = U * Vec3(1, 1, (U * V.transpose()).determinant()).asDiagonal() * V.transpose();
    const Mat3 R = Rt.transpose();
    int front = 0;
    for (Eigen::Index i = 0; i < n; ++i)
      front += (R * m[i]).head<2>().dot(XY.row(i).transpose() - Cxy) > 0;
    const double score = double(front) / n;
    if (score > best_score) {
      best_score = score;
      best_R = R;
    }
  }
  if (!best_R.allFinite() || !Cxy.allFinite()) return std::nullopt;
  return std::make_pair(best_R, Cxy);
}

std::optional<std::pair<Mat3, Vec2>> linearOrthoGravity(const Mat3& K, const Points2& x, const Points2& XY,
                                                        const Mat3& R_tilt) {
  const Eigen::Index n = x.rows();
  if (n < 3) return std::nullopt;
  const Vec2 center = XY.colwise().mean();
  double ss = 0;
  for (Eigen::Index i = 0; i < n; ++i) ss += (XY.row(i).transpose() - center).squaredNorm();
  const double scale = std::sqrt(ss / n);
  if (!std::isfinite(scale) || scale < 1e-9) return std::nullopt;
  const Mat3 Kinv = K.inverse();
  Eigen::Matrix<double, Eigen::Dynamic, 4> A(n, 4);
  std::vector<Vec3> bearings(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    bearings[i] = R_tilt * (Kinv * x.row(i).transpose().homogeneous());
    const double norm = bearings[i].head<2>().norm();
    if (norm < 1e-10) return std::nullopt;
    const double a = bearings[i].x() / norm, b = bearings[i].y() / norm;
    const Vec2 q = (XY.row(i).transpose() - center) / scale;
    A.row(i) << a * q.y() - b * q.x(), -a * q.x() - b * q.y(), b, -a;
  }
  // Null vector of A (the 4th right singular vector; A has 3 rows for a minimal sample).
  Eigen::Matrix<double, 4, 1> v;
  Eigen::Vector4d sing;
  if (n >= 4) {
    Eigen::JacobiSVD<MatX> svd(A, Eigen::ComputeFullV);
    sing.setZero();
    sing.head(std::min<Eigen::Index>(4, svd.singularValues().size())) = svd.singularValues().head(std::min<Eigen::Index>(4, svd.singularValues().size()));
    v = svd.matrixV().col(3);
  } else {
    Eigen::Matrix4d AtA = A.transpose() * A;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> es(AtA);
    v = es.eigenvectors().col(0);
    sing = es.eigenvalues().cwiseMax(0).cwiseSqrt().reverse();
  }
  if (sing[2] < 1e-10 * sing[0]) return std::nullopt;
  const double norm = v.head<2>().norm();
  if (norm < 1e-10) return std::nullopt;
  v /= norm;
  double best_front = -1;
  Mat3 best_R;
  Vec2 best_C;
  for (double sign : {1.0, -1.0}) {
    const double c = sign * v[0], s = sign * v[1], tx = sign * v[2], ty = sign * v[3];
    Mat3 Rz;
    Rz << c, -s, 0, s, c, 0, 0, 0, 1;
    const Vec2 Cxy = center + scale * (Rz.topLeftCorner<2, 2>() * Vec2(tx, ty));
    int front = 0;
    for (Eigen::Index i = 0; i < n; ++i)
      front += (Rz.topLeftCorner<2, 2>() * bearings[i].head<2>()).dot(XY.row(i).transpose() - Cxy) > 0;
    const double f = double(front) / n;
    if (f > best_front) {
      best_front = f;
      best_R = Rz * R_tilt;
      best_C = Cxy;
    }
  }
  if (best_front < 0.9) return std::nullopt;
  return std::make_pair(best_R, best_C);
}

void refineOrtho(const Mat3& K, const Points2& x, const Points2& XY, Mat3& R, Vec2& Cxy, bool fix_tilt) {
  const Mat3 R0 = R;
  LsqOptions opt;
  opt.loss = Loss::SoftL1;
  auto residuals = [&](const Mat3& Ri, const Vec2& Ci) {
    const Mat3 F = orthoF(K, Ri, Vec3(Ci.x(), Ci.y(), 0));
    VecX r(x.rows());
    for (Eigen::Index i = 0; i < x.rows(); ++i) r[i] = epiResidual(F, x.row(i), XY.row(i));
    return r;
  };
  if (fix_tilt) {
    const auto sol = leastSquares<3>(
        [&](const Vec3& th) { return residuals(leftRotate(R0, Vec3(0, 0, th[0])), th.tail<2>()); },
        Vec3(0, Cxy.x(), Cxy.y()), opt);
    R = leftRotate(R0, Vec3(0, 0, sol.x[0]));
    Cxy = sol.x.tail<2>();
  } else {
    using Vec5 = Eigen::Matrix<double, 5, 1>;
    Vec5 th0;
    th0 << 0, 0, 0, Cxy.x(), Cxy.y();
    const auto sol = leastSquares<5>([&](const Vec5& th) { return residuals(leftRotate(R0, th.head<3>()), th.tail<2>()); },
                                     th0, opt);
    R = leftRotate(R0, sol.x.head<3>());
    Cxy = sol.x.tail<2>();
  }
}

void refineOrthoPrior(const Mat3& K, const Points2& x, const Points2& XY, Mat3& R, Vec2& Cxy, const Mat3& R_prior,
                      double sig_prior_deg, double sig_px) {
  using Vec5 = Eigen::Matrix<double, 5, 1>;
  const Mat3 R0 = R;
  const double s_pr = sig_prior_deg * M_PI / 180;
  const Vec3 g_pr = R_prior.transpose() * Vec3::UnitZ();
  Vec5 th0;
  th0 << 0, 0, 0, Cxy.x(), Cxy.y();
  const auto sol = leastSquares<5>(
      [&](const Vec5& th) {
        const Mat3 Ri = leftRotate(R0, th.head<3>());
        const Mat3 F = orthoF(K, Ri, Vec3(th[3], th[4], 0));
        VecX r(x.rows() + 2);
        for (Eigen::Index i = 0; i < x.rows(); ++i) r[i] = epiResidual(F, x.row(i), XY.row(i)) / sig_px;
        const Vec3 d = Ri * g_pr.cross(Ri.transpose() * Vec3::UnitZ());
        r.tail<2>() = d.head<2>() / s_pr;
        return r;
      },
      th0, LsqOptions());
  R = leftRotate(R0, sol.x.head<3>());
  Cxy = sol.x.tail<2>();
}

std::optional<std::vector<bool>> refineOrthoWeighted(const Mat3& K, const Points2& x, const Points2& XY, const VecX& w,
                                                     Mat3& R, Vec2& Cxy, double thr_px, int rounds) {
  using Vec5 = Eigen::Matrix<double, 5, 1>;
  if (w.size() != x.rows() || XY.rows() != x.rows())
    throw std::invalid_argument("refineOrthoWeighted: x, XY and w need one row per match");
  if (!(w.array() > 0).all() || !w.allFinite())
    throw std::invalid_argument("refineOrthoWeighted: weights must be positive and finite");
  for (int round = 0; round < rounds; ++round) {
    const auto inl = orthoInliers(K, R, Cxy, x, XY, thr_px, false);
    std::vector<Eigen::Index> idx;
    for (Eigen::Index i = 0; i < x.rows(); ++i)
      if (inl[i]) idx.push_back(i);
    if (idx.size() < 5) return std::nullopt;
    double mean = 0;
    for (const auto i : idx) mean += w[i];
    mean /= static_cast<double>(idx.size());
    VecX sw(idx.size());
    for (size_t k = 0; k < idx.size(); ++k) sw[k] = std::sqrt(w[idx[k]] / mean);
    const Mat3 R0 = R;
    Vec5 th0;
    th0 << 0, 0, 0, Cxy.x(), Cxy.y();
    const auto sol = leastSquares<5>(
        [&](const Vec5& th) {
          const Mat3 F = orthoF(K, leftRotate(R0, th.head<3>()), Vec3(th[3], th[4], 0));
          VecX r(idx.size());
          for (size_t k = 0; k < idx.size(); ++k) r[k] = epiResidual(F, x.row(idx[k]), XY.row(idx[k])) * sw[k];
          return r;
        },
        th0, LsqOptions());
    R = leftRotate(R0, sol.x.head<3>());
    Cxy = sol.x.tail<2>();
  }
  return orthoInliers(K, R, Cxy, x, XY, thr_px, false);
}

std::optional<OrthoPose> ransacOrtho(const Mat3& K, const Points2& x, const Points2& XY, double thr_px, int iters,
                                     std::mt19937_64& rng) {
  const int n = static_cast<int>(x.rows());
  if (n < 8) return std::nullopt;
  int best = 0;
  std::optional<OrthoPose> out;
  for (int it = 0; it < iters; ++it) {
    const auto idx = sampleDistinct(n, 8, rng);
    const auto sol = linearOrthoF(K, gather(x, idx), gather(XY, idx));
    if (!sol) continue;
    auto inl = orthoInliers(K, sol->first, sol->second, x, XY, thr_px, false);
    const int k = static_cast<int>(std::count(inl.begin(), inl.end(), true));
    if (k > best) {
      best = k;
      out = OrthoPose{sol->first, sol->second, std::move(inl)};
    }
  }
  if (!out) return std::nullopt;
  for (int round = 0; round < 4; ++round) {                  // 3 x (refine, re-select) + final refine
    if (out->numInliers() < 5) return std::nullopt;
    refineOrtho(K, selectRows(x, out->inliers), selectRows(XY, out->inliers), out->R, out->Cxy, false);
    if (round < 3) out->inliers = orthoInliers(K, out->R, out->Cxy, x, XY, thr_px, false);
  }
  return out;
}

std::optional<OrthoPose> ransacOrthoGravity(const Mat3& K, const Points2& x, const Points2& XY, const Mat3& R_tilt,
                                            double thr_px, int iters, std::mt19937_64& rng) {
  const int n = static_cast<int>(x.rows());
  if (n < 3) return std::nullopt;
  int best = 0;
  std::optional<OrthoPose> out;
  for (int it = 0; it < iters; ++it) {
    const auto idx = sampleDistinct(n, 3, rng);
    const auto sol = linearOrthoGravity(K, gather(x, idx), gather(XY, idx), R_tilt);
    if (!sol) continue;
    auto inl = orthoInliers(K, sol->first, sol->second, x, XY, thr_px, true);
    const int k = static_cast<int>(std::count(inl.begin(), inl.end(), true));
    if (k >= 3 && k > best) {
      best = k;
      out = OrthoPose{sol->first, sol->second, std::move(inl)};
    }
  }
  if (!out) return std::nullopt;
  for (int round = 0; round < 3; ++round) {
    refineOrtho(K, selectRows(x, out->inliers), selectRows(XY, out->inliers), out->R, out->Cxy, true);
    out->inliers = orthoInliers(K, out->R, out->Cxy, x, XY, thr_px, true);
    if (out->numInliers() < 3) return std::nullopt;
  }
  return out;
}

}  // namespace orthoslam
