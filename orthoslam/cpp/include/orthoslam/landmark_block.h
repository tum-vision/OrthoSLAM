// Per-landmark linearization with QR elimination of the 3 landmark parameters.
//
// The dense storage [J_p | pad | J_l | r | 3 damping rows], the landmark
// column scaling, the Householder QR, the Givens landmark damping, the back
// substitution and the model-cost bookkeeping follow Basalt's
// LandmarkBlockAbsDynamic (include/basalt/linearization/landmark_block_abs_dynamic.hpp;
// BSD-3, Usenko and Demmel). Two landmark types derive from it: free
// (host-relative) and map-referenced (absolute DOP cell). Unlike Basalt's
// stereo VO, landmark damping is used: near nadir a cell height is close to
// unobservable from few views.
#pragma once

#include <unordered_map>
#include <vector>

#include "orthoslam/geometry.h"
#include "orthoslam/window_state.h"

namespace orthoslam {

struct BlockOptions {
  double huber_parameter = 0;  // px; <= 0: squared norm
  double obs_std_dev = 1;      // px
};

// Relative pose of a (host, target) frame pair, linearized once per iteration.
struct RelPoseLin {
  Mat4 T_t_h = Mat4::Identity();
  Mat6 d_rel_d_h = Mat6::Zero();
  Mat6 d_rel_d_t = Mat6::Zero();
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

struct PairHash {
  size_t operator()(const std::pair<FrameId, FrameId>& p) const {
    return std::hash<FrameId>()(p.first) * 31 + std::hash<FrameId>()(p.second);
  }
};
using RelPoseMap = std::unordered_map<std::pair<FrameId, FrameId>, RelPoseLin, PairHash,
                                      std::equal_to<>, Eigen::aligned_allocator<std::pair<const std::pair<FrameId, FrameId>, RelPoseLin>>>;

class LandmarkBlock {
 public:
  virtual ~LandmarkBlock() = default;

  // Writes [J_p | pad | J_l | r] at the current state; returns the robust cost.
  virtual double linearize() = 0;

  // Scales the landmark columns to unit norm, so that landmark damping is relative.
  void scaleJlCols() {
    auto Jl = storage_.block(0, lm_idx_, num_rows_ - 3, 3);
    Jl_col_scale_ = (1e-6 + Jl.colwise().norm().array()).inverse();
    Jl *= Jl_col_scale_.asDiagonal();
  }

  // After the QR, rows 0..2 hold [Q1^T J_p | R | Q1^T r] and the remaining rows
  // the reduced (landmark-free) system [Q2^T J_p | 0 | Q2^T r].
  void performQR() {
    VecX work(num_cols_), essential;
    for (size_t k = 0; k < 3; ++k) {
      const size_t rows = num_rows_ - k - 3;
      double tau, beta;
      storage_.col(lm_idx_ + k).segment(k, rows).makeHouseholder(essential, tau, beta);
      storage_.block(k, 0, rows, num_cols_).applyHouseholderOnTheLeft(essential, tau, work.data());
    }
  }

  // Adds sqrt(lambda) rows on the (scaled) landmark parameters and keeps R
  // upper triangular with Givens rotations, which are undone on the next call.
  void setLandmarkDamping(double lambda) {
    if (!damping_rotations_.empty()) {
      for (int n = 2; n >= 0; n--)
        for (int m = n; m >= 0; m--) {
          storage_.applyOnTheLeft(num_rows_ - 3 + n - m, n, damping_rotations_.back().adjoint());
          damping_rotations_.pop_back();
        }
    }
    auto D = storage_.block<3, 3>(num_rows_ - 3, lm_idx_).diagonal();
    if (lambda == 0) {
      D.setZero();
      return;
    }
    D.setConstant(std::sqrt(lambda));
    for (int n = 0; n < 3; n++)
      for (int m = 0; m <= n; m++) {
        damping_rotations_.emplace_back();
        damping_rotations_.back().makeGivens(storage_(n, lm_idx_ + n), storage_(num_rows_ - 3 + n - m, lm_idx_ + n));
        storage_.applyOnTheLeft(num_rows_ - 3 + n - m, n, damping_rotations_.back());
      }
  }

  // Landmark update for the pose increment; subtracts this block's model cost
  // decrease (undamped) from l_diff.
  void backSubstitute(const VecX& pose_inc, double& l_diff) {
    const auto R = storage_.block<3, 3>(0, lm_idx_).triangularView<Eigen::Upper>();
    if (std::abs(R.determinant()) == 0) return;
    Vec3 inc = -R.solve(storage_.col(res_idx_).head<3>() + storage_.topLeftCorner(3, padding_idx_) * pose_inc);

    setLandmarkDamping(0);
    VecX QJinc = storage_.topLeftCorner(num_rows_ - 3, padding_idx_) * pose_inc;
    QJinc.head<3>() += storage_.block<3, 3>(0, lm_idx_).triangularView<Eigen::Upper>() * inc;
    l_diff -= QJinc.dot(0.5 * QJinc + storage_.col(res_idx_).head(num_rows_ - 3));

    inc.array() *= Jl_col_scale_.array();
    applyIncrement(inc);
  }

  void addDenseHb(MatX& H, VecX& b) const {
    const auto J = storage_.block(3, 0, num_rows_ - 3, padding_idx_);
    H.noalias() += J.transpose() * J;
    b.noalias() += J.transpose() * storage_.col(res_idx_).tail(num_rows_ - 3);
  }

  void getDenseQ2JpQ2r(MatX& Q2Jp, VecX& Q2r, size_t start) const {
    Q2Jp.block(start, 0, num_rows_ - 3, padding_idx_) = storage_.block(3, 0, num_rows_ - 3, padding_idx_);
    Q2r.segment(start, num_rows_ - 3) = storage_.col(res_idx_).tail(num_rows_ - 3);
  }

  size_t numQ2rows() const { return num_rows_ - 3; }

 protected:
  LandmarkBlock(const WindowState& state, const AbsOrderMap& aom, const BlockOptions& options)
      : state_(state), aom_(aom), options_(options) {}

  // residual_rows plus 3 landmark-damping rows.
  void allocate(size_t residual_rows) {
    BASALT_ASSERT(residual_rows >= 3);
    padding_idx_ = aom_.total_size;
    const size_t pad = padding_idx_ % 4 ? 4 - padding_idx_ % 4 : 0;
    lm_idx_ = padding_idx_ + pad;
    res_idx_ = lm_idx_ + 3;
    num_cols_ = res_idx_ + 1;
    num_rows_ = residual_rows + 3;
    storage_.resize(num_rows_, num_cols_);
  }

  void resetStorage() {
    storage_.setZero();
    damping_rotations_.clear();
    Jl_col_scale_.setOnes();
  }

  // Huber cost (Basalt/Ceres convention 0.5 rho) and the residual row scale.
  std::pair<double, double> robust(const Vec2& res) const {
    const double r2 = res.squaredNorm(), k = options_.huber_parameter;
    const double w = (k > 0 && r2 > k * k) ? k / std::sqrt(r2) : 1.0;
    const double s2 = options_.obs_std_dev * options_.obs_std_dev;
    return {0.5 * (2 - w) * w * r2 / s2, std::sqrt(w) / options_.obs_std_dev};
  }

  int poseIdx(FrameId t) const {
    auto it = aom_.abs_order_map.find(t);
    return it == aom_.abs_order_map.end() ? -1 : it->second.first;
  }

  virtual void applyIncrement(const Vec3& inc) = 0;

  const WindowState& state_;
  const AbsOrderMap& aom_;
  const BlockOptions& options_;
  RowMatX storage_;
  size_t padding_idx_ = 0, lm_idx_ = 0, res_idx_ = 0, num_cols_ = 0, num_rows_ = 0;
  Vec3 Jl_col_scale_ = Vec3::Ones();
  std::vector<Eigen::JacobiRotation<double>> damping_rotations_;
};

class FreeLandmarkBlock : public LandmarkBlock {
 public:
  FreeLandmarkBlock(FreeLandmark& lm, const RelPoseMap& rel, const WindowState& state, const AbsOrderMap& aom,
                    const BlockOptions& options)
      : LandmarkBlock(state, aom, options), lm_(lm), rel_(rel) {
    allocate(2 * lm.obs.size());
  }

  double linearize() override {
    resetStorage();
    double cost = 0;
    const int h_idx = poseIdx(lm_.host);
    size_t i = 0;
    std::visit(
        [&](const auto& cam) {
          for (const auto& [t, obs] : lm_.obs) {
            const int t_idx = poseIdx(t);
            const auto it = rel_.find({lm_.host, t});
            if (t_idx >= 0 && h_idx >= 0 && it != rel_.end()) {
              Vec2 res;
              Mat26 Jxi;
              Mat23 Jl;
              if (freeResidual(obs, lm_.direction, lm_.inv_dist, it->second.T_t_h, cam, res, &Jxi, &Jl)) {
                const auto [c, sw] = robust(res);
                cost += c;
                storage_.block<2, 3>(2 * i, lm_idx_) = sw * Jl;
                storage_.block<2, 1>(2 * i, res_idx_) = sw * res;
                Jxi *= sw;
                storage_.block<2, 6>(2 * i, h_idx) += Jxi * it->second.d_rel_d_h;
                storage_.block<2, 6>(2 * i, t_idx) += Jxi * it->second.d_rel_d_t;
              }
            }
            ++i;
          }
        },
        state_.calib.intrinsics[0].variant);
    return cost;
  }

 private:
  void applyIncrement(const Vec3& inc) override {
    lm_.direction += inc.head<2>();
    lm_.inv_dist = std::max(0.0, lm_.inv_dist + inc[2]);
  }

  FreeLandmark& lm_;
  const RelPoseMap& rel_;
};

class MapLandmarkBlock : public LandmarkBlock {
 public:
  MapLandmarkBlock(MapLandmark& lm, const WindowState& state, const AbsOrderMap& aom, const BlockOptions& options)
      : LandmarkBlock(state, aom, options), lm_(lm) {
    allocate(2 * lm.obs.size() + 2 + (lm.z_prior ? 1 : 0));
  }

  double linearize() override {
    resetStorage();
    double cost = 0;
    const Vec3 P = lm_.point();
    const SE3& T_i_c = state_.calib.T_i_c[0];
    size_t i = 0;
    std::visit(
        [&](const auto& cam) {
          for (const auto& [t, obs] : lm_.obs) {
            const int t_idx = poseIdx(t);
            if (t_idx >= 0) {
              const PoseState& s = state_.frame_poses.at(t);
              Vec2 res;
              Mat26 Jxi;
              Mat23 JP;
              if (mapResidual(obs, P, s.getPose(), s.getPoseLin(), T_i_c, cam, res, &Jxi, &JP)) {
                const auto [c, sw] = robust(res);
                cost += c;
                storage_.block<2, 3>(2 * i, lm_idx_) = sw * JP;
                storage_.block<2, 1>(2 * i, res_idx_) = sw * res;
                storage_.block<2, 6>(2 * i, t_idx) = sw * Jxi;
              }
            }
            ++i;
          }
        },
        state_.calib.intrinsics[0].variant);

    // DOP XY prior and the optional height prior: quadratic.
    size_t row = 2 * lm_.obs.size();
    for (int k = 0; k < 2; ++k, ++row) {
      storage_(row, lm_idx_ + k) = 1.0 / lm_.sigma_xy;
      storage_(row, res_idx_) = lm_.state[k] / lm_.sigma_xy;
      cost += 0.5 * storage_(row, res_idx_) * storage_(row, res_idx_);
    }
    if (lm_.z_prior) {
      const auto [z0, sz] = *lm_.z_prior;
      storage_(row, lm_idx_ + 2) = 1.0 / sz;
      storage_(row, res_idx_) = (lm_.state[2] - z0) / sz;
      cost += 0.5 * storage_(row, res_idx_) * storage_(row, res_idx_);
    }
    return cost;
  }

 private:
  void applyIncrement(const Vec3& inc) override { lm_.state += inc; }

  MapLandmark& lm_;
};

}  // namespace orthoslam
