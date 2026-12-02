// Sliding-window backend (mono). The optimization and keyframe
// marginalization follow Basalt's SqrtKeypointVoEstimator
// (src/vi_estimator/sqrt_keypoint_vo.cpp; BSD-3, Usenko and Demmel):
// Levenberg-Marquardt on the QR-reduced pose system, non-keyframes dropped,
// keyframes marginalized into a square-root prior with first-estimate
// Jacobians. Differences: map-referenced landmarks have no host; when a
// frame leaves the window their observations in it are dropped and the cell
// keeps its estimate for later re-observation. The gauge is the altitude of
// the first frame (XY, yaw and scale are observed by the DOP cells).
#pragma once

#include <set>
#include <vector>

#include "orthoslam/linearization.h"

namespace orthoslam {

struct BackendConfig {
  size_t max_kfs = 8;                 // keyframes in the window
  double obs_std_dev = 1.0;           // px
  double huber_thresh = 2.0;          // px
  int max_iterations = 7;             // Basalt vio_max_iterations
  double lambda_initial = 1e-4;       // Basalt vio_lm_lambda_*
  double lambda_min = 1e-6;
  double lambda_max = 1e2;
  double kf_marg_feature_ratio = 0.1;  // Basalt vio_kf_marg_feature_ratio
  double height_anchor_sigma = 1e-3;  // m, first-frame altitude datum
  double outlier_threshold = 4.0;     // px, filterOutliers
  bool marginalize_tilt_priors = true;  // Retain tilt priors during marginalization.
  bool verbose = false;               // print every LM attempt

  // Inertial (visual-inertial window, Basalt's sqrt VIO factors). Noise densities of the IMU in the body frame.
  bool inertial = false;
  Vec3 gravity = Vec3(0, 0, -9.81);
  double gyro_noise = 1.7e-4;         // rad / s / sqrt(Hz)
  double accel_noise = 2e-3;          // m / s^2 / sqrt(Hz)
  double gyro_bias_walk = 1.9e-5;     // rad / s^2 / sqrt(Hz)
  double accel_bias_walk = 3e-3;      // m / s^3 / sqrt(Hz)
  double init_vel_sigma = 10.0;       // m / s, first-frame prior (cold start)
  double init_bg_sigma = 0.01;        // rad / s
  double init_ba_sigma = 0.2;         // m / s^2
};

struct OptimizeStats {
  int iterations = 0;
  int rejected = 0;
  double initial_cost = 0;
  double final_cost = 0;
  bool converged = false;
};

class Backend {
 public:
  Backend(const Calibration& calib, const BackendConfig& config);

  // The first frame is a keyframe whose altitude defines the vertical datum.
  // vel_sigma > 0 replaces BackendConfig.init_vel_sigma (e.g. a velocity from the prior-free bootstrap).
  void initialize(FrameId t, const SE3& T_w_i, const Vec3& vel = Vec3::Zero(), const Vec3& bg = Vec3::Zero(),
                  const Vec3& ba = Vec3::Zero(), double vel_sigma = -1);
  // Frames arrive in increasing id order; the newest frame is always optimized.
  void addFrame(FrameId t, const SE3& T_w_i, bool keyframe, const Vec3& vel = Vec3::Zero(),
                const Vec3& bg = Vec3::Zero(), const Vec3& ba = Vec3::Zero());
  // Inertial: preintegrated IMU measurement from frame start to frame end (the previous frame).
  void addImuMeasurement(FrameId start, FrameId end, const basalt::IntegratedImuMeasurement<double>& meas);
  bool inertial() const { return state_.inertial; }
  const BackendConfig& config() const { return config_; }
  const basalt::PoseVelBiasState<double>& frameState(FrameId t) const { return state_.frame_poses.at(t).getState(); }

  // Creates a DOP cell at centre xy with state (dX, dY, Z), or keeps the
  // estimate of an existing one.
  // z_prior (height, sigma): e.g. a DSM height; with a small sigma_xy as well the cell is a fixed 3D point.
  void addMapLandmark(LandmarkId id, const Vec2& xy, const Vec3& state, double sigma_xy,
                      std::optional<std::pair<double, double>> z_prior = std::nullopt);
  void addMapObservation(LandmarkId id, FrameId t, const Vec2& px);
  // Free landmark hosted in keyframe `host` at the (triangulated) world point.
  void addFreeLandmark(LandmarkId id, FrameId host, const Vec3& p_w);
  void addFreeObservation(LandmarkId id, FrameId t, const Vec2& px);
  // Measured attitude of frame t: world up in the body frame, with its sigma.
  void addTiltPrior(FrameId t, const Vec3& up_body, double sigma_deg);
  // Full-pose prior on frame t (sigma_pos entries may be infinite).
  void addPosePrior(FrameId t, const SE3& T_ref, double sigma_rot_deg, const Vec3& sigma_pos);
  // Removes all observations made in frame t, keeping the landmarks.
  void clearObservations(FrameId t);
  bool hasFrame(FrameId t) const { return state_.frame_poses.count(t) > 0; }
  // Re-expresses the window in another world frame, x_new = G x_old with G a rotation about the vertical and a
  // translation (the visual-inertial gauge): states and their linearization points, velocities, pose priors and the
  // square-root marginalization prior (world-frame increments rotate with G). Free landmarks are host-relative.
  // Map landmarks must not exist yet (prior-free start: the window is aligned before the first DOP cell).
  void applyGauge(const SE3& G);

  OptimizeStats optimize();
  // Drops non-keyframes and marginalizes keyframes beyond max_kfs.
  void marginalize();
  // Removes observations whose reprojection error exceeds the threshold.
  void filterOutliers();

  double computeError() const;

  const WindowState& state() const { return state_; }
  const std::set<FrameId>& keyframes() const { return kf_ids_; }
  const MargLinData& margData() const { return marg_data_; }
  SE3 pose(FrameId t) const { return state_.frame_poses.at(t).getPose(); }
  Vec3 freePointWorld(LandmarkId id) const;

 private:
  void marginalizeKeyframes();
  // IMU edges whose frames are all in `frames` (or touch one of `touching`).
  std::vector<FrameId> imuEdges(const std::set<FrameId>* touching = nullptr) const;
  double imuError() const;
  void applyIncrement(const AbsOrderMap& aom, const VecX& inc);
  AbsOrderMap windowOrder() const;
  int connectedPoints(FrameId kf) const;
  FrameId selectKeyframeToMarg() const;
  void removeFrameData(FrameId t);
  std::vector<FrameId> priorFrames(const std::set<FrameId>* only = nullptr) const;

  BackendConfig config_;
  BlockOptions block_options_;
  WindowState state_;
  MargLinData marg_data_;
  std::set<FrameId> kf_ids_;
  std::map<FrameId, int> num_points_kf_;
  FrameId last_state_ = -1;
};

}  // namespace orthoslam
