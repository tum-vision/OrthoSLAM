// Shared types of the C++ OrthoSLAM backend.
//
// Pose states, the order map and the marginalization prior are Basalt's
// (basalt/utils/imu_types.h): a body pose T_w_i with increment [v, w] applied
// as p' = p + v, R' = exp(w) R, and first-estimate linearization points.
#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <optional>

#include <Eigen/Dense>
#include <sophus/se3.hpp>

#include <basalt/calibration/calibration.hpp>
#include <basalt/utils/imu_types.h>

namespace orthoslam {

using FrameId = int64_t;
using LandmarkId = int64_t;

constexpr int POSE_SIZE = 6;

using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Vec4 = Eigen::Vector4d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using VecX = Eigen::VectorXd;
using Mat3 = Eigen::Matrix3d;
using Mat4 = Eigen::Matrix4d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat23 = Eigen::Matrix<double, 2, 3>;
using Mat26 = Eigen::Matrix<double, 2, 6>;
using MatX = Eigen::MatrixXd;
using RowMatX = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using SE3 = Sophus::SE3d;

constexpr int STATE_SIZE = 15;     // pose, velocity, gyro bias, accelerometer bias (basalt::POSE_VEL_BIAS_SIZE)

using Vec9 = Eigen::Matrix<double, 9, 1>;
using Vec15 = Eigen::Matrix<double, 15, 1>;

// Frame state with first-estimate linearization (basalt::PoseVelBiasStateWithLin). Without inertial
// measurements only the pose is estimated (6-dim frame block), else pose, velocity and both IMU biases
// (15-dim block, increment [p, R, v, b_g, b_a], p' = p + dp, R' = exp(dR) R).
class PoseState : public basalt::PoseVelBiasStateWithLin<double> {
 public:
  using Base = basalt::PoseVelBiasStateWithLin<double>;
  PoseState() = default;
  PoseState(int64_t t, const SE3& T_w_i, bool linearized = false)
      : Base(t, T_w_i, Vec3::Zero(), Vec3::Zero(), Vec3::Zero(), linearized) {}
  PoseState(int64_t t, const SE3& T_w_i, const Vec3& vel, const Vec3& bg, const Vec3& ba, bool linearized = false)
      : Base(t, T_w_i, vel, bg, ba, linearized) {}

  const SE3& getPose() const { return getState().T_w_i; }
  const SE3& getPoseLin() const { return getStateLin().T_w_i; }
  using Base::applyInc;
  void applyInc(const Vec6& inc) {             // pose-only frames
    Vec15 full = Vec15::Zero();
    full.head<6>() = inc;
    Base::applyInc(full);
  }
};
using AbsOrderMap = basalt::AbsOrderMap;
using MargLinData = basalt::MargLinData<double>;
using Calibration = basalt::Calibration<double>;

}  // namespace orthoslam
