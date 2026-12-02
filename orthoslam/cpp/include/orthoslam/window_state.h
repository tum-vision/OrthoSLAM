// Estimator state shared by the linearization and the backend, and the
// marginalization-prior helpers of basalt::BundleAdjustmentBase
// (src/vi_estimator/ba_base.cpp; BSD-3, Usenko and Demmel), square-root form only.
#pragma once

#include <unordered_map>

#include <basalt/imu/preintegration.h>
#include <basalt/utils/eigen_utils.hpp>

#include "orthoslam/landmarks.h"

namespace orthoslam {

// Attitude measurement as a 2-DoF tilt prior (Python Config.imu).
struct TiltPrior {
  Vec3 up_body = Vec3::UnitZ();  // world up expressed in the body frame
  double sigma = 0;              // rad
};

// Full-pose prior; an infinite position sigma leaves that axis unmeasured.
struct PosePrior {
  SE3 T_ref;
  double sigma_rot = 0;            // rad
  Vec3 sigma_pos = Vec3::Ones();   // m
};

// Preintegrated IMU measurement between two consecutive frames of the window (Basalt's ImuBlock factor):
// the 9-dim pose/velocity residual whitened by its covariance plus the bias random walks.
struct ImuEdge {
  FrameId end = -1;
  basalt::IntegratedImuMeasurement<double> meas;
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
};

struct WindowState {
  Calibration calib;  // camera 0 only; T_i_c[0] = identity: the body frame is the camera
  Eigen::aligned_map<FrameId, PoseState> frame_poses;
  // Inertial: 15-dim frame blocks and IMU edges keyed by their start frame.
  bool inertial = false;
  Vec3 gravity = Vec3(0, 0, -9.81);
  Vec3 gyro_bias_weight_sqrt = Vec3::Zero();    // 1 / random-walk density
  Vec3 accel_bias_weight_sqrt = Vec3::Zero();
  std::map<FrameId, ImuEdge, std::less<FrameId>, Eigen::aligned_allocator<std::pair<const FrameId, ImuEdge>>>
      imu_edges;
  int frameSize() const { return inertial ? STATE_SIZE : POSE_SIZE; }
  std::unordered_map<LandmarkId, FreeLandmark> free_lms;
  // All DOP cells ever created. Only their observations are window-local, so
  // a revisited cell keeps its estimate (re-observed-cell association).
  std::unordered_map<LandmarkId, MapLandmark> map_lms;
  std::map<FrameId, TiltPrior> tilt_priors;
  std::map<FrameId, PosePrior, std::less<FrameId>, Eigen::aligned_allocator<std::pair<const FrameId, PosePrior>>>
      pose_priors;

  void backup() {
    for (auto& [_, p] : frame_poses) p.backup();
    for (auto& [_, lm] : free_lms) lm.backup();
    for (auto& [_, lm] : map_lms)
      if (!lm.obs.empty()) lm.backup();
  }
  void restore() {
    for (auto& [_, p] : frame_poses) p.restore();
    for (auto& [_, lm] : free_lms) lm.restore();
    for (auto& [_, lm] : map_lms)
      if (!lm.obs.empty()) lm.restore();
  }

  // Increment of the marginalized states relative to their linearization point.
  VecX margDelta(const AbsOrderMap& order) const {
    VecX delta = VecX::Zero(order.total_size);
    for (const auto& [t, idx] : order.abs_order_map) {
      const PoseState& p = frame_poses.at(t);
      BASALT_ASSERT(p.isLinearized() && idx.second == frameSize());
      delta.segment(idx.first, idx.second) = p.getDelta().head(idx.second);
    }
    return delta;
  }

  double margPriorError(const MargLinData& m) const {
    const VecX delta = margDelta(m.order);
    return delta.dot(m.H.transpose() * (0.5 * m.H * delta + m.b));
  }

  // Adds the prior to the top-left of the normal equations.
  void addMargPrior(const MargLinData& m, MatX& H, VecX& b) const {
    const size_t n = m.order.total_size;
    const VecX delta = margDelta(m.order);
    H.topLeftCorner(n, n) += m.H.transpose() * m.H;
    b.head(n) += m.H.transpose() * (m.b + m.H * delta);
  }

  double margPriorModelCostChange(const MargLinData& m, const VecX& inc) const {
    const VecX Jinc = m.H * inc.head(m.order.total_size);
    return -Jinc.dot(m.H * margDelta(m.order) + m.b + 0.5 * Jinc);
  }
};

}  // namespace orthoslam
