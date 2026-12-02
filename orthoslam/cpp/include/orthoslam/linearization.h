// Linearization of one window problem: landmark blocks of both types plus the
// marginalization prior. Follows Basalt's LinearizationAbsQR
// (src/linearization/linearization_abs_qr.cpp; BSD-3, Usenko and Demmel):
// relative poses are linearized at first estimates, landmarks are eliminated
// per block by QR, and the reduced pose system is assembled densely.
#pragma once

#include <memory>
#include <vector>

#include "orthoslam/landmark_block.h"

namespace orthoslam {

class WindowLinearization {
 public:
  // free_ids / map_ids select the landmarks of this problem (all of them for
  // an optimization; those to eliminate for a marginalization), prior_frames
  // the frames whose unary priors (tilt, pose) it includes.
  // imu_edges: start frames of the IMU edges of this problem (both ends in aom).
  WindowLinearization(WindowState& state, const AbsOrderMap& aom, const BlockOptions& options,
                      const MargLinData* marg, const std::vector<LandmarkId>& free_ids,
                      const std::vector<LandmarkId>& map_ids, const std::vector<FrameId>& prior_frames = {},
                      const std::vector<FrameId>& imu_edges = {});

  // Robust cost of all landmarks plus the marginalization prior.
  double linearize();
  void performQR();
  // Relative damping of the (column-scaled) landmark parameters.
  void setLandmarkDamping(double lambda);

  // Reduced normal equations H, b over the poses of aom.
  void getDenseHb(MatX& H, VecX& b) const;
  // Reduced square-root system [Q2^T J_p | Q2^T r] including the prior rows.
  void getDenseQ2JpQ2r(MatX& Q2Jp, VecX& Q2r) const;

  // Updates the landmarks for the pose increment; returns the model cost decrease.
  double backSubstitute(const VecX& pose_inc);

  size_t numLandmarks() const { return blocks_.size(); }

 private:
  // A whitened unary pose factor (tilt: 2 rows, pose: 6 rows), linearized.
  struct PoseFactorLin {
    enum Kind { Tilt, Pose } kind;
    FrameId frame;
    int idx;
    int rows;
    Vec6 r = Vec6::Zero();
    Mat6 J = Mat6::Zero();
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

  // A whitened IMU edge (Basalt ImuBlock): 9 preintegration rows + 3 + 3 bias random-walk rows over the
  // 15-dim blocks of its start and end frame.
  struct ImuFactorLin {
    FrameId start, end;
    int idx0, idx1;
    Eigen::Matrix<double, STATE_SIZE, 2 * STATE_SIZE> J;
    Vec15 r;
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  };

  double linearizeImu(ImuFactorLin& f) const;

  WindowState& state_;
  const AbsOrderMap& aom_;
  BlockOptions options_;
  const MargLinData* marg_;
  RelPoseMap rel_;
  std::vector<std::unique_ptr<LandmarkBlock>> blocks_;
  std::vector<PoseFactorLin, Eigen::aligned_allocator<PoseFactorLin>> unary_;
  size_t num_unary_rows_ = 0;
  std::vector<ImuFactorLin, Eigen::aligned_allocator<ImuFactorLin>> imu_;
  std::vector<size_t> q2_start_;
  size_t num_q2_rows_ = 0;
};

}  // namespace orthoslam
