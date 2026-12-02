#include "orthoslam/linearization.h"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

namespace orthoslam {

WindowLinearization::WindowLinearization(WindowState& state, const AbsOrderMap& aom, const BlockOptions& options,
                                         const MargLinData* marg, const std::vector<LandmarkId>& free_ids,
                                         const std::vector<LandmarkId>& map_ids,
                                         const std::vector<FrameId>& prior_frames,
                                         const std::vector<FrameId>& imu_edges)
    : state_(state), aom_(aom), options_(options), marg_(marg) {
  for (FrameId t : imu_edges) {
    ImuFactorLin f;
    f.start = t;
    f.end = state_.imu_edges.at(t).end;
    f.idx0 = aom_.abs_order_map.at(f.start).first;
    f.idx1 = aom_.abs_order_map.at(f.end).first;
    imu_.push_back(f);
  }
  num_unary_rows_ += STATE_SIZE * imu_.size();
  for (FrameId t : prior_frames) {
    const int idx = aom_.abs_order_map.at(t).first;
    if (state_.tilt_priors.count(t)) unary_.push_back({PoseFactorLin::Tilt, t, idx, 2});
    if (state_.pose_priors.count(t)) unary_.push_back({PoseFactorLin::Pose, t, idx, 6});
  }
  for (const PoseFactorLin& f : unary_) num_unary_rows_ += f.rows;
  for (LandmarkId id : free_ids) {
    FreeLandmark& lm = state_.free_lms.at(id);
    for (const auto& [t, _] : lm.obs) rel_.try_emplace({lm.host, t});
    blocks_.emplace_back(new FreeLandmarkBlock(lm, rel_, state_, aom_, options_));
  }
  for (LandmarkId id : map_ids)
    blocks_.emplace_back(new MapLandmarkBlock(state_.map_lms.at(id), state_, aom_, options_));

  for (const auto& b : blocks_) {
    q2_start_.push_back(num_q2_rows_);
    num_q2_rows_ += b->numQ2rows();
  }
}

double WindowLinearization::linearize() {
  const SE3& T_i_c = state_.calib.T_i_c[0];
  for (auto& [key, rpl] : rel_) {
    const auto& [h, t] = key;
    if (h == t) {
      rpl = RelPoseLin();
      continue;
    }
    const PoseState& sh = state_.frame_poses.at(h);
    const PoseState& st = state_.frame_poses.at(t);
    // Jacobians at the linearization points; the value at the current state.
    SE3 T_t_h = computeRelPose(sh.getPoseLin(), T_i_c, st.getPoseLin(), T_i_c, &rpl.d_rel_d_h, &rpl.d_rel_d_t);
    if (sh.isLinearized() || st.isLinearized()) T_t_h = computeRelPose(sh.getPose(), T_i_c, st.getPose(), T_i_c);
    rpl.T_t_h = T_t_h.matrix();
  }

  const tbb::blocked_range<size_t> range(0, blocks_.size());
  double cost = tbb::parallel_deterministic_reduce(
      range, 0.0,
      [&](const tbb::blocked_range<size_t>& r, double c) {
        for (size_t i = r.begin(); i != r.end(); ++i) {
          c += blocks_[i]->linearize();
          blocks_[i]->scaleJlCols();
        }
        return c;
      },
      std::plus<double>());
  for (PoseFactorLin& f : unary_) {
    const PoseState& s = state_.frame_poses.at(f.frame);
    if (f.kind == PoseFactorLin::Tilt) {
      const TiltPrior& prior = state_.tilt_priors.at(f.frame);
      Mat26 J;
      f.r.head<2>() = tiltResidual(prior.up_body, s.getPose(), s.getPoseLin(), &J) / prior.sigma;
      f.J.topRows<2>() = J / prior.sigma;
    } else {
      const PosePrior& prior = state_.pose_priors.at(f.frame);
      Vec6 w;
      w << Vec3::Constant(1 / prior.sigma_rot), prior.sigma_pos.cwiseInverse();
      f.r = w.asDiagonal() * posePriorResidual(prior.T_ref, s.getPose(), s.getPoseLin(), &f.J);
      f.J = w.asDiagonal() * f.J;
    }
    cost += 0.5 * f.r.head(f.rows).squaredNorm();
  }
  for (ImuFactorLin& f : imu_) cost += linearizeImu(f);
  if (marg_) cost += state_.margPriorError(*marg_);
  return cost;
}

// Basalt's ImuBlock::linearizeImu: Jacobians at the first estimates, residual at the current states.
double WindowLinearization::linearizeImu(ImuFactorLin& f) const {
  using IMU = basalt::IntegratedImuMeasurement<double>;
  const IMU& meas = state_.imu_edges.at(f.start).meas;
  const PoseState& s0 = state_.frame_poses.at(f.start);
  const PoseState& s1 = state_.frame_poses.at(f.end);
  IMU::MatNN d_start, d_end;
  IMU::MatN3 d_bg, d_ba;
  IMU::VecN res = meas.residual(s0.getStateLin(), state_.gravity, s1.getStateLin(), s0.getStateLin().bias_gyro,
                                s0.getStateLin().bias_accel, &d_start, &d_end, &d_bg, &d_ba);
  if (s0.isLinearized() || s1.isLinearized())
    res = meas.residual(s0.getState(), state_.gravity, s1.getState(), s0.getState().bias_gyro,
                        s0.getState().bias_accel);
  const IMU::MatNN& W = meas.get_sqrt_cov_inv();
  f.J.setZero();
  f.r.setZero();
  f.J.block<9, 9>(0, 0) = W * d_start;
  f.J.block<9, 9>(0, STATE_SIZE) = W * d_end;
  f.J.block<9, 3>(0, 9) = W * d_bg;
  f.J.block<9, 3>(0, 12) = W * d_ba;
  f.r.head<9>() = W * res;
  const double dt = meas.get_dt_ns() * 1e-9;
  const Vec3 wg = state_.gyro_bias_weight_sqrt / std::sqrt(dt), wa = state_.accel_bias_weight_sqrt / std::sqrt(dt);
  f.J.block<3, 3>(9, 9) = wg.asDiagonal();
  f.J.block<3, 3>(9, STATE_SIZE + 9) = (-wg).asDiagonal();
  f.r.segment<3>(9) = wg.asDiagonal() * (s0.getState().bias_gyro - s1.getState().bias_gyro);
  f.J.block<3, 3>(12, 12) = wa.asDiagonal();
  f.J.block<3, 3>(12, STATE_SIZE + 12) = (-wa).asDiagonal();
  f.r.segment<3>(12) = wa.asDiagonal() * (s0.getState().bias_accel - s1.getState().bias_accel);
  return 0.5 * f.r.squaredNorm();
}

void WindowLinearization::performQR() {
  tbb::parallel_for(tbb::blocked_range<size_t>(0, blocks_.size()), [&](const tbb::blocked_range<size_t>& r) {
    for (size_t i = r.begin(); i != r.end(); ++i) blocks_[i]->performQR();
  });
}

void WindowLinearization::setLandmarkDamping(double lambda) {
  tbb::parallel_for(tbb::blocked_range<size_t>(0, blocks_.size()), [&](const tbb::blocked_range<size_t>& r) {
    for (size_t i = r.begin(); i != r.end(); ++i) blocks_[i]->setLandmarkDamping(lambda);
  });
}

void WindowLinearization::getDenseHb(MatX& H, VecX& b) const {
  struct Reductor {
    Reductor(size_t n, const std::vector<std::unique_ptr<LandmarkBlock>>& blocks) : n(n), blocks(blocks) {
      H.setZero(n, n);
      b.setZero(n);
    }
    Reductor(Reductor& o, tbb::split) : Reductor(o.n, o.blocks) {}
    void operator()(const tbb::blocked_range<size_t>& r) {
      for (size_t i = r.begin(); i != r.end(); ++i) blocks[i]->addDenseHb(H, b);
    }
    void join(const Reductor& o) {
      H += o.H;
      b += o.b;
    }
    size_t n;
    const std::vector<std::unique_ptr<LandmarkBlock>>& blocks;
    MatX H;
    VecX b;
  };
  Reductor red(aom_.total_size, blocks_);
  tbb::parallel_deterministic_reduce(tbb::blocked_range<size_t>(0, blocks_.size()), red);
  for (const PoseFactorLin& f : unary_) {
    const auto J = f.J.topRows(f.rows);
    red.H.block<POSE_SIZE, POSE_SIZE>(f.idx, f.idx) += J.transpose() * J;
    red.b.segment<POSE_SIZE>(f.idx) += J.transpose() * f.r.head(f.rows);
  }
  for (const ImuFactorLin& f : imu_) {
    const Eigen::Matrix<double, 2 * STATE_SIZE, 2 * STATE_SIZE> JtJ = f.J.transpose() * f.J;
    const Eigen::Matrix<double, 2 * STATE_SIZE, 1> Jtr = f.J.transpose() * f.r;
    const int idx[2] = {f.idx0, f.idx1};
    for (int a = 0; a < 2; ++a) {
      red.b.segment<STATE_SIZE>(idx[a]) += Jtr.segment<STATE_SIZE>(a * STATE_SIZE);
      for (int c = 0; c < 2; ++c)
        red.H.block<STATE_SIZE, STATE_SIZE>(idx[a], idx[c]) +=
            JtJ.block<STATE_SIZE, STATE_SIZE>(a * STATE_SIZE, c * STATE_SIZE);
    }
  }
  if (marg_) state_.addMargPrior(*marg_, red.H, red.b);
  H = std::move(red.H);
  b = std::move(red.b);
}

void WindowLinearization::getDenseQ2JpQ2r(MatX& Q2Jp, VecX& Q2r) const {
  const size_t marg_rows = marg_ ? marg_->H.rows() : 0;
  Q2Jp.setZero(num_q2_rows_ + num_unary_rows_ + marg_rows, aom_.total_size);
  Q2r.setZero(num_q2_rows_ + num_unary_rows_ + marg_rows);
  tbb::parallel_for(tbb::blocked_range<size_t>(0, blocks_.size()), [&](const tbb::blocked_range<size_t>& r) {
    for (size_t i = r.begin(); i != r.end(); ++i) blocks_[i]->getDenseQ2JpQ2r(Q2Jp, Q2r, q2_start_[i]);
  });
  size_t row = num_q2_rows_;
  for (const PoseFactorLin& f : unary_) {
    Q2Jp.block(row, f.idx, f.rows, POSE_SIZE) = f.J.topRows(f.rows);
    Q2r.segment(row, f.rows) = f.r.head(f.rows);
    row += f.rows;
  }
  for (const ImuFactorLin& f : imu_) {
    Q2Jp.block<STATE_SIZE, STATE_SIZE>(row, f.idx0) += f.J.leftCols<STATE_SIZE>();
    Q2Jp.block<STATE_SIZE, STATE_SIZE>(row, f.idx1) += f.J.rightCols<STATE_SIZE>();
    Q2r.segment<STATE_SIZE>(row) = f.r;
    row += STATE_SIZE;
  }
  if (marg_) {
    Q2Jp.block(row, 0, marg_rows, marg_->H.cols()) = marg_->H;
    Q2r.tail(marg_rows) = marg_->H * state_.margDelta(marg_->order) + marg_->b;
  }
}

double WindowLinearization::backSubstitute(const VecX& pose_inc) {
  double l_diff = tbb::parallel_deterministic_reduce(
      tbb::blocked_range<size_t>(0, blocks_.size()), 0.0,
      [&](const tbb::blocked_range<size_t>& r, double l) {
        for (size_t i = r.begin(); i != r.end(); ++i) blocks_[i]->backSubstitute(pose_inc, l);
        return l;
      },
      std::plus<double>());
  for (const PoseFactorLin& f : unary_) {
    const VecX Jinc = f.J.topRows(f.rows) * pose_inc.segment<POSE_SIZE>(f.idx);
    l_diff -= Jinc.dot(f.r.head(f.rows) + 0.5 * Jinc);
  }
  for (const ImuFactorLin& f : imu_) {
    Eigen::Matrix<double, 2 * STATE_SIZE, 1> inc;
    inc << pose_inc.segment<STATE_SIZE>(f.idx0), pose_inc.segment<STATE_SIZE>(f.idx1);
    const Vec15 Jinc = f.J * inc;
    l_diff -= Jinc.dot(f.r + 0.5 * Jinc);
  }
  if (marg_) l_diff += state_.margPriorModelCostChange(*marg_, pose_inc);
  return l_diff;
}

}  // namespace orthoslam
