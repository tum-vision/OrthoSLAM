#include "orthoslam/backend.h"

#include <cstdio>

#include <basalt/vi_estimator/marg_helper.h>

namespace orthoslam {

Backend::Backend(const Calibration& calib, const BackendConfig& config) : config_(config) {
  state_.calib = calib;
  block_options_.huber_parameter = config.huber_thresh;
  block_options_.obs_std_dev = config.obs_std_dev;
  state_.inertial = config.inertial;
  state_.gravity = config.gravity;
  state_.gyro_bias_weight_sqrt.setConstant(1.0 / config.gyro_bias_walk);
  state_.accel_bias_weight_sqrt.setConstant(1.0 / config.accel_bias_walk);
}

void Backend::initialize(FrameId t, const SE3& T_w_i, const Vec3& vel, const Vec3& bg, const Vec3& ba, double vel_sigma) {
  state_.frame_poses[t] = PoseState(t, T_w_i, vel, bg, ba, true);
  kf_ids_.insert(t);
  last_state_ = t;

  // Basalt starts with a strong prior on the first pose (vio_init_pose_weight).
  // Here only its altitude is a gauge freedom; with an IMU weak priors on the
  // velocity (cold start) and the biases (vio_init_ba/bg_weight) complete it.
  const int n = state_.frameSize();
  marg_data_.order.abs_order_map[t] = {0, n};
  marg_data_.order.total_size = n;
  marg_data_.order.items = 1;
  marg_data_.H.setZero(n, n);
  marg_data_.H(2, 2) = 1.0 / config_.height_anchor_sigma;
  if (state_.inertial) {
    for (int i = 6; i < 9; ++i) marg_data_.H(i, i) = 1.0 / (vel_sigma > 0 ? vel_sigma : config_.init_vel_sigma);
    for (int i = 9; i < 12; ++i) marg_data_.H(i, i) = 1.0 / config_.init_bg_sigma;
    for (int i = 12; i < 15; ++i) marg_data_.H(i, i) = 1.0 / config_.init_ba_sigma;
  }
  marg_data_.b.setZero(n);
}

void Backend::applyGauge(const SE3& G) {
  BASALT_ASSERT(state_.map_lms.empty());
  const Mat3 Rg = G.so3().matrix();
  const int n = state_.frameSize();
  // increments [p, R, v, (b_g, b_a)]: p, R (left, world frame) and v rotate with G, the biases are body-frame
  MatX P = MatX::Identity(n, n);
  for (int b = 0; b < std::min(n, 9); b += 3) P.block<3, 3>(b, b) = Rg;
  auto moved = [&](const PoseState& s) {
    const auto& lin = s.getStateLin();
    PoseState out(lin.t_ns, G * lin.T_w_i, Rg * lin.vel_w_i, lin.bias_gyro, lin.bias_accel, s.isLinearized());
    if (s.isLinearized()) {
      Vec15 d = Vec15::Zero();
      d.head(n) = P * s.getDelta().head(n);
      out.applyInc(d);
    }
    return out;
  };
  for (auto& [t, s] : state_.frame_poses) s = moved(s);
  for (auto& [t, pp] : state_.pose_priors) pp.T_ref = G * pp.T_ref;
  // sqrt prior r = H delta + b with delta = P^T delta_new: H_new = H blockdiag(P^T)
  for (const auto& [t, idx] : marg_data_.order.abs_order_map)
    marg_data_.H.middleCols(idx.first, idx.second) = (marg_data_.H.middleCols(idx.first, idx.second) * P.transpose()).eval();
}

void Backend::addFrame(FrameId t, const SE3& T_w_i, bool keyframe, const Vec3& vel, const Vec3& bg, const Vec3& ba) {
  BASALT_ASSERT(t > last_state_);
  state_.frame_poses[t] = PoseState(t, T_w_i, vel, bg, ba);
  if (keyframe) kf_ids_.insert(t);
  last_state_ = t;
}

void Backend::addImuMeasurement(FrameId start, FrameId end, const basalt::IntegratedImuMeasurement<double>& meas) {
  BASALT_ASSERT(state_.inertial && state_.frame_poses.count(start) && state_.frame_poses.count(end));
  ImuEdge& e = state_.imu_edges[start];
  e.end = end;
  e.meas = meas;
}

std::vector<FrameId> Backend::imuEdges(const std::set<FrameId>* touching) const {
  std::vector<FrameId> out;
  for (const auto& [t, e] : state_.imu_edges) {
    if (!state_.frame_poses.count(t) || !state_.frame_poses.count(e.end)) continue;
    if (!touching || touching->count(t) || touching->count(e.end)) out.push_back(t);
  }
  return out;
}

double Backend::imuError() const {
  double error = 0;
  for (FrameId t : imuEdges()) {
    const ImuEdge& e = state_.imu_edges.at(t);
    const auto& s0 = state_.frame_poses.at(t).getState();
    const auto& s1 = state_.frame_poses.at(e.end).getState();
    error += 0.5 * (e.meas.get_sqrt_cov_inv() *
                    e.meas.residual(s0, state_.gravity, s1, s0.bias_gyro, s0.bias_accel)).squaredNorm();
    const double dt = e.meas.get_dt_ns() * 1e-9;
    error += 0.5 * (state_.gyro_bias_weight_sqrt.cwiseProduct(s0.bias_gyro - s1.bias_gyro)).squaredNorm() / dt;
    error += 0.5 * (state_.accel_bias_weight_sqrt.cwiseProduct(s0.bias_accel - s1.bias_accel)).squaredNorm() / dt;
  }
  return error;
}

void Backend::applyIncrement(const AbsOrderMap& aom, const VecX& inc) {
  for (auto& [t, p] : state_.frame_poses) {
    const auto& idx = aom.abs_order_map.at(t);
    if (state_.inertial) p.applyInc(Vec15(inc.segment<STATE_SIZE>(idx.first)));
    else p.applyInc(Vec6(inc.segment<POSE_SIZE>(idx.first)));
  }
}

void Backend::addMapLandmark(LandmarkId id, const Vec2& xy, const Vec3& state, double sigma_xy,
                             std::optional<std::pair<double, double>> z_prior) {
  auto [it, inserted] = state_.map_lms.try_emplace(id);
  if (!inserted) return;
  it->second.id = id;
  it->second.xy = xy;
  it->second.state = state;
  it->second.sigma_xy = sigma_xy;
  it->second.z_prior = z_prior;
}

void Backend::addMapObservation(LandmarkId id, FrameId t, const Vec2& px) { state_.map_lms.at(id).obs[t] = px; }

void Backend::addFreeLandmark(LandmarkId id, FrameId host, const Vec3& p_w) {
  BASALT_ASSERT(kf_ids_.count(host));
  const SE3 T_c_w = (state_.frame_poses.at(host).getPose() * state_.calib.T_i_c[0]).inverse();
  const Vec3 p_c = T_c_w * p_w;
  FreeLandmark& lm = state_.free_lms[id];
  lm.id = id;
  lm.host = host;
  lm.direction = basalt::StereographicParam<double>::project(Vec4(p_c[0], p_c[1], p_c[2], 0));
  lm.inv_dist = 1.0 / p_c.norm();
}

void Backend::addFreeObservation(LandmarkId id, FrameId t, const Vec2& px) { state_.free_lms.at(id).obs[t] = px; }

void Backend::addTiltPrior(FrameId t, const Vec3& up_body, double sigma_deg) {
  state_.tilt_priors[t] = {up_body.normalized(), sigma_deg * M_PI / 180};
}

void Backend::addPosePrior(FrameId t, const SE3& T_ref, double sigma_rot_deg, const Vec3& sigma_pos) {
  state_.pose_priors[t] = {T_ref, sigma_rot_deg * M_PI / 180, sigma_pos};
}

void Backend::clearObservations(FrameId t) {
  for (auto& [_, lm] : state_.free_lms) lm.obs.erase(t);
  for (auto& [_, lm] : state_.map_lms) lm.obs.erase(t);
}

// Frames in the window that carry a tilt or pose prior.
std::vector<FrameId> Backend::priorFrames(const std::set<FrameId>* only) const {
  std::set<FrameId> frames;
  for (const auto& [t, _] : state_.tilt_priors) frames.insert(t);
  for (const auto& [t, _] : state_.pose_priors) frames.insert(t);
  std::vector<FrameId> out;
  for (FrameId t : frames)
    if (state_.frame_poses.count(t) && (!only || only->count(t))) out.push_back(t);
  return out;
}

Vec3 Backend::freePointWorld(LandmarkId id) const {
  const FreeLandmark& lm = state_.free_lms.at(id);
  const Vec4 p_h = freePointHost(lm.direction, lm.inv_dist);
  const SE3 T_w_c = state_.frame_poses.at(lm.host).getPose() * state_.calib.T_i_c[0];
  return T_w_c * (p_h.head<3>() / p_h[3]);
}

// Marginalization prior first (top-left), then the remaining frames.
AbsOrderMap Backend::windowOrder() const {
  AbsOrderMap aom = marg_data_.order;
  for (const auto& [t, _] : state_.frame_poses) {
    if (aom.abs_order_map.count(t)) continue;
    aom.abs_order_map[t] = {int(aom.total_size), state_.frameSize()};
    aom.total_size += state_.frameSize();
    aom.items++;
  }
  return aom;
}

double Backend::computeError() const {
  double error = 0;
  const SE3& T_i_c = state_.calib.T_i_c[0];
  const double k = config_.huber_thresh, s2 = config_.obs_std_dev * config_.obs_std_dev;
  auto robust = [&](const Vec2& res) {
    const double r2 = res.squaredNorm(), w = (k > 0 && r2 > k * k) ? k / std::sqrt(r2) : 1.0;
    return 0.5 * (2 - w) * w * r2 / s2;
  };
  std::visit(
      [&](const auto& cam) {
        for (const auto& [_, lm] : state_.free_lms) {
          if (lm.obs.size() < 2) continue;  // not part of the problem yet
          const SE3& T_w_h = state_.frame_poses.at(lm.host).getPose();
          for (const auto& [t, obs] : lm.obs) {
            const Mat4 T_t_h =
                t == lm.host ? Mat4::Identity()
                             : computeRelPose(T_w_h, T_i_c, state_.frame_poses.at(t).getPose(), T_i_c).matrix();
            Vec2 res;
            if (freeResidual(obs, lm.direction, lm.inv_dist, T_t_h, cam, res)) error += robust(res);
          }
        }
        for (const auto& [_, lm] : state_.map_lms) {
          if (lm.obs.empty()) continue;
          const Vec3 P = lm.point();
          for (const auto& [t, obs] : lm.obs) {
            const SE3& T_w_i = state_.frame_poses.at(t).getPose();
            Vec2 res;
            if (mapResidual(obs, P, T_w_i, T_w_i, T_i_c, cam, res)) error += robust(res);
          }
          error += 0.5 * (lm.state.template head<2>() / lm.sigma_xy).squaredNorm();
          if (lm.z_prior) error += 0.5 * std::pow((lm.state[2] - lm.z_prior->first) / lm.z_prior->second, 2);
        }
      },
      state_.calib.intrinsics[0].variant);
  for (FrameId t : priorFrames()) {
    const SE3& T_w_i = state_.frame_poses.at(t).getPose();
    if (auto it = state_.tilt_priors.find(t); it != state_.tilt_priors.end())
      error += 0.5 * (tiltResidual(it->second.up_body, T_w_i, T_w_i) / it->second.sigma).squaredNorm();
    if (auto it = state_.pose_priors.find(t); it != state_.pose_priors.end()) {
      Vec6 w;
      w << Vec3::Constant(1 / it->second.sigma_rot), it->second.sigma_pos.cwiseInverse();
      error += 0.5 * (w.asDiagonal() * posePriorResidual(it->second.T_ref, T_w_i, T_w_i)).squaredNorm();
    }
  }
  return error + imuError() + state_.margPriorError(marg_data_);
}

OptimizeStats Backend::optimize() {
  OptimizeStats stats;
  const AbsOrderMap aom = windowOrder();

  std::vector<LandmarkId> free_ids, map_ids;
  for (const auto& [id, lm] : state_.free_lms)
    if (lm.obs.size() >= 2) free_ids.push_back(id);
  for (const auto& [id, lm] : state_.map_lms)
    if (!lm.obs.empty()) map_ids.push_back(id);
  std::sort(free_ids.begin(), free_ids.end());
  std::sort(map_ids.begin(), map_ids.end());

  WindowLinearization lqr(state_, aom, block_options_, &marg_data_, free_ids, map_ids, priorFrames(), imuEdges());

  double lambda = config_.lambda_initial, lambda_vee = 2;
  bool terminated = false;
  for (int it = 0; it <= config_.max_iterations && !terminated;) {
    const double error_total = lqr.linearize();
    if (it == 0) stats.initial_cost = error_total;
    lqr.performQR();

    // Inner loop: retry with more damping on the same linearization.
    while (it <= config_.max_iterations && !terminated) {
      lqr.setLandmarkDamping(lambda);
      MatX H;
      VecX b;
      lqr.getDenseHb(H, b);
      H.diagonal() += (H.diagonal() * lambda).cwiseMax(config_.lambda_min);
      const VecX inc = -H.ldlt().solve(b);

      state_.backup();
      const double l_diff = lqr.backSubstitute(inc);
      applyIncrement(aom, inc);

      const double after = computeError();
      const double f_diff = error_total - after;
      const double rho = f_diff / l_diff;
      if (config_.verbose)
        std::printf("    lm it %d lambda %.2e cost %.3f l_diff %.4g f_diff %.4g |inc| %.3g\n", it, lambda, error_total,
                    l_diff, f_diff, inc.lpNorm<Eigen::Infinity>());
      ++it;
      if (inc.allFinite() && l_diff > 0 && rho > 0) {
        lambda = std::max(config_.lambda_min, lambda * std::max(1.0 / 3, 1 - std::pow(2 * rho - 1, 3)));
        lambda_vee = 2;
        stats.final_cost = after;
        stats.iterations = it;
        if ((f_diff > 0 && f_diff < 1e-6) || inc.lpNorm<Eigen::Infinity>() < 1e-4) {
          stats.converged = true;
          terminated = true;
        }
        break;
      }
      lambda *= lambda_vee;
      lambda_vee *= 2;
      state_.restore();
      ++stats.rejected;
      if (lambda > config_.lambda_max) terminated = true;
    }
  }
  if (stats.iterations == 0) stats.final_cost = stats.initial_cost;
  return stats;
}

int Backend::connectedPoints(FrameId kf) const {
  int n = 0;
  for (const auto& [_, lm] : state_.free_lms)
    if (lm.host == kf && lm.obs.count(last_state_)) ++n;
  for (const auto& [_, lm] : state_.map_lms)
    if (lm.obs.count(kf) && lm.obs.count(last_state_)) ++n;
  return n;
}

// Basalt's default criterion: a keyframe that lost most of its points, else
// the one that is most redundant in space.
FrameId Backend::selectKeyframeToMarg() const {
  const auto end_minus_2 = std::prev(kf_ids_.end(), 2);
  for (auto it = kf_ids_.begin(); it != end_minus_2; ++it) {
    const auto n_kf = num_points_kf_.find(*it);
    if (n_kf == num_points_kf_.end() || n_kf->second == 0 ||
        connectedPoints(*it) / double(n_kf->second) < config_.kf_marg_feature_ratio)
      return *it;
  }
  const Vec3 last = pose(*kf_ids_.rbegin()).translation();
  double min_score = std::numeric_limits<double>::max();
  FrameId best = *kf_ids_.begin();
  for (auto it1 = kf_ids_.begin(); it1 != end_minus_2; ++it1) {
    const Vec3 p1 = pose(*it1).translation();
    double denom = 0;
    for (auto it2 = kf_ids_.begin(); it2 != end_minus_2; ++it2) denom += 1 / ((p1 - pose(*it2).translation()).norm() + 1e-5);
    const double score = std::sqrt((p1 - last).norm()) * denom;
    if (score < min_score) {
      min_score = score;
      best = *it1;
    }
  }
  return best;
}

// Removes everything attached to a frame leaving the window. A free landmark
// dies with its host, or when it loses its last observation besides the host
// (Basalt: fewer than 2 observations).
void Backend::removeFrameData(FrameId t) {
  for (auto it = state_.free_lms.begin(); it != state_.free_lms.end();) {
    const bool removed = it->second.obs.erase(t) > 0;
    if (it->second.host == t || (removed && it->second.obs.size() < 2)) it = state_.free_lms.erase(it);
    else ++it;
  }
  for (auto& [_, lm] : state_.map_lms) lm.obs.erase(t);
  state_.tilt_priors.erase(t);
  state_.pose_priors.erase(t);
  for (auto it = state_.imu_edges.begin(); it != state_.imu_edges.end();)
    it = (it->first == t || it->second.end == t) ? state_.imu_edges.erase(it) : std::next(it);
}

void Backend::marginalize() {
  marginalizeKeyframes();
  // Cells without observations left in the window: their estimate lives on in the caller's map and they are
  // re-added when observed again. Keeping them would make every solve scale with the length of the flight.
  for (auto it = state_.map_lms.begin(); it != state_.map_lms.end();)
    it = it->second.obs.empty() ? state_.map_lms.erase(it) : std::next(it);
}

void Backend::marginalizeKeyframes() {
  if (kf_ids_.count(last_state_) && !num_points_kf_.count(last_state_)) {
    int n = 0;
    for (const auto& [_, lm] : state_.free_lms) n += lm.host == last_state_;
    for (const auto& [_, lm] : state_.map_lms) n += lm.obs.count(last_state_) > 0;
    num_points_kf_[last_state_] = n;
  }

  // Non-keyframes other than the newest frame are dropped.
  for (auto it = state_.frame_poses.begin(); it != state_.frame_poses.end();) {
    const FrameId t = it->first;
    if (kf_ids_.count(t) || t == last_state_ || marg_data_.order.abs_order_map.count(t)) {
      ++it;
      continue;
    }
    removeFrameData(t);
    it = state_.frame_poses.erase(it);
  }

  std::set<FrameId> kfs_to_marg;
  while (kf_ids_.size() > config_.max_kfs) {
    const FrameId id = selectKeyframeToMarg();
    kfs_to_marg.insert(id);
    kf_ids_.erase(id);
  }
  if (kfs_to_marg.empty()) return;

  // States of the marginalization problem: the prior's frames and every frame
  // observing a free landmark hosted in a keyframe to marginalize.
  std::vector<LandmarkId> free_ids;
  for (const auto& [id, lm] : state_.free_lms)
    if (kfs_to_marg.count(lm.host) && lm.obs.size() >= 2) free_ids.push_back(id);
  std::sort(free_ids.begin(), free_ids.end());

  AbsOrderMap aom = marg_data_.order;
  std::set<FrameId> involved;
  for (LandmarkId id : free_ids)
    for (const auto& [t, _] : state_.free_lms.at(id).obs) involved.insert(t);
  // IMU edges at a keyframe to marginalize go into the prior with both of their frames.
  const std::vector<FrameId> imu_edges = imuEdges(&kfs_to_marg);
  for (FrameId t : imu_edges) {
    involved.insert(t);
    involved.insert(state_.imu_edges.at(t).end);
  }
  for (FrameId t : kfs_to_marg)
    if (!imu_edges.empty()) involved.insert(t);
  const int n = state_.frameSize();
  for (FrameId t : involved) {
    if (aom.abs_order_map.count(t)) continue;
    aom.abs_order_map[t] = {int(aom.total_size), n};
    aom.total_size += n;
    aom.items++;
  }

  // A keyframe not connected to the prior is simply dropped.
  for (auto it = kfs_to_marg.begin(); it != kfs_to_marg.end();) {
    if (aom.abs_order_map.count(*it)) {
      ++it;
      continue;
    }
    removeFrameData(*it);
    state_.frame_poses.erase(*it);
    num_points_kf_.erase(*it);
    it = kfs_to_marg.erase(it);
  }
  if (kfs_to_marg.empty()) return;
  if (!config_.marginalize_tilt_priors)
    for (FrameId t : kfs_to_marg) state_.tilt_priors.erase(t);

  MatX Q2Jp;
  VecX Q2r;
  {
    WindowLinearization lqr(state_, aom, block_options_, &marg_data_, free_ids, {}, priorFrames(&kfs_to_marg),
                            imu_edges);
    lqr.linearize();
    lqr.performQR();
    lqr.getDenseQ2JpQ2r(Q2Jp, Q2r);
  }

  std::set<int> idx_to_keep, idx_to_marg;
  for (const auto& [t, idx] : aom.abs_order_map)
    for (int i = 0; i < idx.second; ++i) (kfs_to_marg.count(t) ? idx_to_marg : idx_to_keep).insert(idx.first + i);

  MatX H_new;
  VecX b_new;
  basalt::MargHelper<double>::marginalizeHelperSqrtToSqrt(Q2Jp, Q2r, idx_to_keep, idx_to_marg, H_new, b_new);

  // First-estimate Jacobians from now on for every state in the prior.
  for (const auto& [t, _] : aom.abs_order_map)
    if (!kfs_to_marg.count(t) && !state_.frame_poses.at(t).isLinearized()) state_.frame_poses.at(t).setLinTrue();

  for (FrameId t : kfs_to_marg) {
    removeFrameData(t);
    state_.frame_poses.erase(t);
    num_points_kf_.erase(t);
  }

  // The kept columns are in increasing old-index order; keep that order.
  std::vector<std::pair<int, FrameId>> kept;
  for (const auto& [t, idx] : aom.abs_order_map)
    if (!kfs_to_marg.count(t)) kept.emplace_back(idx.first, t);
  std::sort(kept.begin(), kept.end());
  AbsOrderMap order;
  for (const auto& [_, t] : kept) {
    order.abs_order_map[t] = {int(order.total_size), n};
    order.total_size += n;
    order.items++;
  }

  marg_data_.H = H_new;
  marg_data_.b = b_new;
  marg_data_.order = order;
  marg_data_.b -= marg_data_.H * state_.margDelta(order);
}

void Backend::filterOutliers() {
  const SE3& T_i_c = state_.calib.T_i_c[0];
  const double thr = config_.outlier_threshold;
  if (thr <= 0) return;
  std::visit(
      [&](const auto& cam) {
        for (auto it = state_.free_lms.begin(); it != state_.free_lms.end();) {
          FreeLandmark& lm = it->second;
          const SE3& T_w_h = state_.frame_poses.at(lm.host).getPose();
          bool host_outlier = false, removed = false;
          for (auto o = lm.obs.begin(); o != lm.obs.end();) {
            const Mat4 T_t_h =
                o->first == lm.host
                    ? Mat4::Identity()
                    : computeRelPose(T_w_h, T_i_c, state_.frame_poses.at(o->first).getPose(), T_i_c).matrix();
            Vec2 res;
            if (!freeResidual(o->second, lm.direction, lm.inv_dist, T_t_h, cam, res) || res.norm() > thr) {
              host_outlier |= o->first == lm.host;
              removed = true;
              o = lm.obs.erase(o);
            } else {
              ++o;
            }
          }
          if (host_outlier || (removed && lm.obs.size() < 2)) it = state_.free_lms.erase(it);
          else ++it;
        }
        for (auto& [_, lm] : state_.map_lms) {
          const Vec3 P = lm.point();
          for (auto o = lm.obs.begin(); o != lm.obs.end();) {
            const SE3& T_w_i = state_.frame_poses.at(o->first).getPose();
            Vec2 res;
            if (!mapResidual(o->second, P, T_w_i, T_w_i, T_i_c, cam, res) || res.norm() > thr) o = lm.obs.erase(o);
            else ++o;
          }
        }
      },
      state_.calib.intrinsics[0].variant);
}

}  // namespace orthoslam
