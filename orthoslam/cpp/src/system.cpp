#include "orthoslam/system.h"

#include <algorithm>
#include <chrono>
#include <numeric>

#include "orthoslam/lsq.h"

namespace orthoslam {

namespace {

constexpr double kDeg = M_PI / 180;

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

double median(std::vector<double> v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  const size_t k = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + k, v.end());
  if (v.size() % 2) return v[k];
  const double hi = v[k];
  return 0.5 * (hi + *std::max_element(v.begin(), v.begin() + k));
}

int64_t bucketKey(const Vec2& XY) {
  const int64_t ix = static_cast<int64_t>(std::floor(XY.x())), iy = static_cast<int64_t>(std::floor(XY.y()));
  return (ix << 32) ^ (iy & 0xffffffffLL);
}

Calibration pinholeCalibration(const Mat3& K) {
  Calibration calib;
  basalt::GenericCamera<double> cam;
  cam.variant = basalt::PinholeCamera<double>(Vec4(K(0, 0), K(1, 1), K(0, 2), K(1, 2)));
  calib.intrinsics.push_back(cam);
  calib.T_i_c.push_back(SE3());
  return calib;
}

SE3 toSE3(const Mat3& R, const Vec3& C) { return SE3(Sophus::SO3d(Eigen::Quaterniond(R).normalized()), C); }

// Homography of the plane Z = z from the image of camera (R, C) at resolution Ks: plane XY -> pixel.
Mat3 planeHomography(const Mat3& Ks, const Mat3& R, const Vec3& C, double z) {
  Mat3 M;
  M.col(0) = R.transpose().col(0);
  M.col(1) = R.transpose().col(1);
  M.col(2) = R.transpose() * (Vec3(0, 0, z) - C);
  return Ks * M;
}

double tiltDeg(const Mat3& Ra, const Mat3& Rb) {
  const double c = (Ra.transpose() * Vec3::UnitZ()).dot(Rb.transpose() * Vec3::UnitZ());
  return std::acos(std::clamp(c, -1.0, 1.0)) / kDeg;
}

}  // namespace

System::System(const Mat3& K, int width, int height, const SystemConfig& config)
    : config_(config), K_(K), width_(width), height_(height), rng_(config.seed) {
  Kinv_ = K_.inverse();
  const double s = config_.scale;
  Ks_ = K_;
  Ks_.topLeftCorner<2, 2>() *= s;
  Ks_(0, 2) = (K_(0, 2) + 0.5) * s - 0.5;
  Ks_(1, 2) = (K_(1, 2) + 0.5) * s - 0.5;
  if (!config_.distortion.isZero()) {
    Eigen::Matrix<double, 12, 1> p = Eigen::Matrix<double, 12, 1>::Zero();
    p << K_(0, 0), K_(1, 1), K_(0, 2), K_(1, 2), config_.distortion, 0, 0, 0, 0;
    cam_.emplace(p, 0.0);                                      // rpmax 0: no validity radius
  }
  calib_ = pinholeCalibration(K_);
  BackendConfig bc = config_.backend;
  bc.obs_std_dev = config_.sig_px;
  bc.huber_thresh = config_.huber_px;
  bc.outlier_threshold = 2 * config_.reject_px;
  bc.inertial = config_.inertial;
  backend_ = std::make_unique<Backend>(calib_, bc);
}

System::~System() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      stop_ = true;
    }
    frames_cv_.notify_all();
    results_cv_.notify_all();
    worker_.join();
  }
}

// ---------------------------------------------------------------- camera

Vec2 System::distort(const Vec2& px) const {
  if (!cam_) return px;
  Vec2 out;
  cam_->project(Kinv_ * Vec3(px.x(), px.y(), 1.0), out);
  return out;
}

Vec2 System::undistort(const Vec2& px) const {
  if (!cam_) return px;
  Vec4 ray;
  cam_->unproject(px, ray);
  return (K_ * (ray.head<3>() / ray.z())).head<2>();
}

Mat2f System::warpJacobian(const Mat3& H, const Vec2& q) const {
  auto g = [&](const Vec2& p) {                                // raw tracking px -> raw tracking px
    const Vec3 h = H * toFull(p).homogeneous();
    return toTracking(h.head<2>() / h.z());
  };
  const double e = 0.5;
  Mat2f A;
  A.col(0) = ((g(q + Vec2(e, 0)) - g(q - Vec2(e, 0))) / (2 * e)).cast<float>();
  A.col(1) = ((g(q + Vec2(0, e)) - g(q - Vec2(0, e))) / (2 * e)).cast<float>();
  return A;
}

void System::undistortMatch(MatchResult& m) const {
  if (!cam_) return;
  for (Eigen::Index i = 0; i < m.x.rows(); ++i) m.x.row(i) = undistort(m.x.row(i).transpose()).transpose();
}

// ---------------------------------------------------------------- landmarks

LandmarkId System::addLandmark(const Vec2& XY, double Z, int kf, const Vec2& px, bool anchored) {
  Landmark lm;
  lm.id = static_cast<LandmarkId>(lms_.size());
  lm.anchored = anchored;
  lm.metric = anchored;
  lm.XY = XY;
  lm.Z = Z;
  lm.src_kf = lm.last_kf = kf;
  lm.src_px = lm.last_px = px;
  lm.n_obs = kf >= 0 ? 1 : 0;
  if (anchored) grid_[bucketKey(XY)].push_back(lm.id);
  lms_.push_back(std::move(lm));
  return lms_.back().id;
}

LandmarkId System::queryAnchored(const Vec2& XY, double r) const {
  const int reach = static_cast<int>(std::ceil(r));
  const int64_t ix = static_cast<int64_t>(std::floor(XY.x())), iy = static_cast<int64_t>(std::floor(XY.y()));
  LandmarkId best = -1;
  double best_d = r;
  for (int64_t dx = -reach; dx <= reach; ++dx)
    for (int64_t dy = -reach; dy <= reach; ++dy) {
      auto it = grid_.find(((ix + dx) << 32) ^ ((iy + dy) & 0xffffffffLL));
      if (it == grid_.end()) continue;
      for (LandmarkId id : it->second) {
        const Landmark& lm = lms_[id];
        if (!lm.alive) continue;
        const double d = (lm.XY - XY).norm();
        if (d < best_d) {
          best_d = d;
          best = id;
        }
      }
    }
  return best;
}

// ---------------------------------------------------------------- helpers (Python names)

double System::imuSig() const {
  if (config_.inertial) return config_.inertial_attitude_sigma_deg;
  if (!config_.imu_adaptive || !regime_D_) return config_.imu_sig_deg;
  return std::clamp(config_.imu_sig_deg * std::pow(config_.imu_D0 / std::max(*regime_D_, 1e-3), 2), config_.imu_sig_min,
                    config_.imu_sig_deg);
}

std::optional<double> System::localGround(const Keyframe& kf) const {
  std::vector<double> anchored, seen, all;
  for (LandmarkId id : kf.obs_ids) {
    const Landmark& lm = lms_[id];
    if (lm.anchored) anchored.push_back(lm.Z);
    if (lm.n_obs >= 2) seen.push_back(lm.Z);
    all.push_back(lm.Z);
  }
  for (auto* v : {&anchored, &seen, &all})
    if (v->size() >= 10) return median(*v);
  return std::nullopt;
}

std::optional<double> System::recentGround(int max_kfs) const {
  for (int i = static_cast<int>(kfs_.size()) - 1; i >= std::max(0, static_cast<int>(kfs_.size()) - max_kfs); --i)
    if (auto g = localGround(kfs_[i])) return g;
  return std::nullopt;
}

std::optional<double> System::agl(const Vec3& C) const {
  if (lms_.empty()) return std::nullopt;
  if (auto g = recentGround(kRecentGroundKfs)) return C.z() - *g;
  std::vector<double> z;
  for (const Landmark& lm : lms_)
    if (lm.alive) z.push_back(lm.Z);
  if (z.empty()) return std::nullopt;
  return C.z() - median(z);
}

std::optional<double> System::lastAgl() const {
  for (int i = static_cast<int>(kfs_.size()) - 1; i >= std::max(0, static_cast<int>(kfs_.size()) - 6); --i)
    if (auto g = localGround(kfs_[i]); g && kfs_[i].C.z() - *g > 1.0) return kfs_[i].C.z() - *g;
  return std::nullopt;
}

std::pair<std::optional<double>, double> System::aglRef(int64_t frame) const {
  if (!agl_hist_.empty()) {
    const int64_t fl = agl_hist_.back().first;
    std::vector<double> a;
    for (size_t i = agl_hist_.size() > 5 ? agl_hist_.size() - 5 : 0; i < agl_hist_.size(); ++i)
      a.push_back(agl_hist_[i].second);
    return {median(a), std::min(config_.fix_agl_rel + 0.001 * std::max<int64_t>(frame - fl, 0), 1.0)};
  }
  return {lastAgl(), config_.fix_agl_rel};
}

std::optional<OrthoPose> System::ransac(const Points2& x, const Points2& XY, const std::optional<Mat3>& attitude,
                                        int iters) {
  std::optional<OrthoPose> res;
  if (x.rows() >= 8) res = ransacOrtho(K_, x, XY, 4.0, iters, rng_);
  const bool use_att = attitude && config_.grav_single;
  if (res && use_att)
    refineOrthoPrior(K_, selectRows(x, res->inliers), selectRows(XY, res->inliers), res->R, res->Cxy, *attitude,
                     imuSig(), 1.0);
  if (!(config_.robust_recovery && use_att)) return res;
  // A soft tilt prior can lose to many correlated image residuals: retry with
  // the measured vertical when the solution contradicts the attitude.
  std::optional<double> tilt;
  if (res && res->R.allFinite() && res->Cxy.allFinite()) tilt = tiltDeg(res->R, *attitude);
  if (!tilt || *tilt > config_.fix_tilt_deg) {
    res = ransacOrthoGravity(K_, x, XY, *attitude, 4.0, iters, rng_);
    log_.push_back({{"gravity_fallback", 1}, {"accepted", res.has_value()}});
  }
  return res;
}

std::vector<double> System::initHeights(const Mat3& R, const Vec3& C, const Points2& x, const Points2& XY) const {
  const Eigen::Index n = x.rows();
  std::vector<double> dz(n), sig_z(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    dz[i] = triangulateHeight(Kinv_, R, C, x.row(i), XY.row(i));
    const Vec3 d = rayWorld(Kinv_, R, x.row(i));
    sig_z[i] = config_.sig_dop * std::abs(d.z()) / std::max(d.head<2>().norm(), 1e-9);
  }
  if (n < 5) return dz;
  std::vector<bool> good(n);
  std::vector<double> neg, finite;
  for (Eigen::Index i = 0; i < n; ++i) {
    good[i] = std::isfinite(dz[i]) && dz[i] < 0;
    if (good[i]) neg.push_back(dz[i]);
    if (std::isfinite(dz[i])) finite.push_back(dz[i]);
  }
  const double agl_est = neg.size() >= 5 ? -median(neg) : -median(finite);
  std::vector<double> kept;
  for (Eigen::Index i = 0; i < n; ++i) {
    good[i] = good[i] && sig_z[i] < std::max(3.0, 0.1 * agl_est);
    if (good[i]) kept.push_back(dz[i]);
  }
  if (kept.size() < 5) return dz;
  const double med = median(kept);
  std::vector<double> dev;
  for (double v : kept) dev.push_back(std::abs(v - med));
  const double mad = 1.4826 * median(dev) + 1e-6;
  for (Eigen::Index i = 0; i < n; ++i)
    if (!(good[i] && std::abs(dz[i] - med) < std::max(6 * mad, 30.0))) dz[i] = med;
  return dz;
}

double System::recoveryAltitude(const Mat3& R, const Vec2& Cxy, const Points2& x, const Points2& XY,
                                double predicted_z, double agl_val) const {
  // Transfer the map's height datum through paired, refined points; else keep the prediction.
  std::map<LandmarkId, std::pair<double, Eigen::Index>> nearest;   // cell -> (distance, row)
  for (Eigen::Index i = 0; i < x.rows(); ++i) {
    const LandmarkId id = queryAnchored(XY.row(i), config_.assoc_m);
    if (id < 0 || lms_[id].n_obs < 2 || !lms_[id].refined) continue;
    const double d = (XY.row(i).transpose() - lms_[id].XY).norm();
    auto it = nearest.find(id);
    if (it == nearest.end() || d < it->second.first) nearest[id] = {d, i};
  }
  if (nearest.size() < 10) return predicted_z;
  std::vector<double> heights;
  std::vector<std::pair<LandmarkId, Eigen::Index>> good;
  for (const auto& [id, di] : nearest) {
    const Vec3 P = lms_[id].point();
    const Vec3 d = rayWorld(Kinv_, R, x.row(di.second));
    const double dh2 = d.head<2>().squaredNorm();
    const double t = (P.head<2>() - Cxy).dot(d.head<2>()) / std::max(dh2, 1e-12);
    const double sigma_z = config_.sig_dop * std::abs(d.z()) / std::sqrt(std::max(dh2, 1e-12));
    const double h = P.z() - t * d.z();
    if (t > 0 && std::isfinite(h) && sigma_z < std::max(3.0, 0.1 * agl_val)) {
      heights.push_back(h);
      good.emplace_back(id, di.second);
    }
  }
  if (heights.size() < 10) return predicted_z;
  const double z = median(heights);
  int supported = 0;
  for (const auto& [id, row] : good) {
    double depth;
    const Vec2 uv = projectPoint(K_, R, Vec3(Cxy.x(), Cxy.y(), z), lms_[id].point(), &depth);
    supported += depth > 0 && (uv - x.row(row).transpose()).norm() < config_.assoc_px;
  }
  if (supported < 10 || supported < 0.5 * good.size()) return predicted_z;
  return z;
}

// ---------------------------------------------------------------- initialization

bool System::initialize(const FrameInput& input, const MatchResult& raw_match,
                        const std::optional<std::pair<Mat3, Vec2>>& pose, double initial_z) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (!raw_match.ok || !std::isfinite(initial_z) || !kfs_.empty()) return false;
  MatchResult match = raw_match;
  undistortMatch(match);
  std::optional<OrthoPose> res;
  if (pose) {                                                    // known pose: its consistent matches
    res = OrthoPose{pose->first, pose->second, std::vector<bool>(match.x.rows())};
    const Mat3 F = orthoF(K_, res->R, Vec3(res->Cxy.x(), res->Cxy.y(), 0.0));
    for (Eigen::Index i = 0; i < match.x.rows(); ++i)
      res->inliers[i] = std::abs(epiResidual(F, match.x.row(i), match.XY.row(i))) < 4.0;
    if (res->numInliers() < 20) return false;
  } else {
    res = ransac(match.x, match.XY, input.attitude, 1000);
  }
  if (!res) return false;
  const Mat3 R = res->R;
  const Vec3 C(res->Cxy.x(), res->Cxy.y(), initial_z);          // zero for immediate start; local datum for late anchor
  const Points2 xi = selectRows(match.x, res->inliers), XYi = selectRows(match.XY, res->inliers);
  const auto dz = initHeights(R, C, xi, XYi);
  const bool dsm = match.Z.size() == match.x.rows() && match.Z.size() > 0;
  std::vector<double> Zi;                                        // DSM heights of the inliers
  for (Eigen::Index i = 0; dsm && i < match.x.rows(); ++i)
    if (res->inliers[i]) Zi.push_back(match.Z[i]);
  std::vector<int> ii(xi.rows());
  std::iota(ii.begin(), ii.end(), 0);
  std::shuffle(ii.begin(), ii.end(), rng_);
  ii.resize(std::min<size_t>(ii.size(), config_.max_new_cells));

  const ImagePtr image = makeTrackingImage(input.gray, pyramidLevels());
  Keyframe kf;
  kf.idx = 0;
  kf.frame = input.frame;
  kf.R = R;
  kf.C = C;
  kf.image = image;
  kf.attitude = input.attitude;
  kf.altitude = input.altitude;
  kf.t_ns = static_cast<int64_t>(std::llround(input.timestamp * 1e9));
  kfs_.push_back(kf);
  last_t_ns_ = kf.t_ns;
  imu_buffer_.clear();
  for (int i : ii) {
    const LandmarkId id = addLandmark(XYi.row(i), dsm ? Zi[i] : C.z() + dz[i], 0, xi.row(i), true);
    lms_[id].dsm = dsm;
    kfs_[0].obs_ids.push_back(id);
    kfs_[0].obs_px.push_back(xi.row(i));
  }
  setFramePose(input.frame, R, C, 0);
  traj_[input.frame].R_causal = R;
  traj_[input.frame].C_causal = C;
  good_ = std::make_pair(input.frame, false);
  good_t_ns_ = prev_t_ns_ = kf.t_ns;
  last_gyro_ = input.gyro_attitude;
  last_frame_ = input.frame;
  if (config_.free_tracks) {
    std::vector<Vec2f> existing;
    for (const Vec2& px : kfs_[0].obs_px) existing.push_back(toTracking(px).cast<float>());
    spawnFree(image, R, C, existing, 0);
  }
  last_image_ = image;
  last_tracked_.clear();
  for (size_t i = 0; i < kfs_[0].obs_ids.size(); ++i) last_tracked_[kfs_[0].obs_ids[i]] = toTracking(kfs_[0].obs_px[i]);
  log_.push_back({{"frame", double(input.frame)}, {"init", 1}, {"inliers", double(res->numInliers())},
                  {"cells", double(ii.size())}});
  return true;
}

// ---------------------------------------------------------------- per frame

std::pair<Mat3, Vec3> System::predict(const FrameInput& input) const {
  const auto [R1, C1] = trackingPose(traj_.rbegin()->first);
  if (traj_.size() < 2) return {R1, C1};
  const int64_t t_ns = std::llround(input.timestamp * 1e9);
  const double dt = (t_ns - last_t_ns_) * 1e-9;                  // s since the last processed frame
  Vec3 C_pred = C1 + vel_ * dt;
  if (dt > config_.imu_bridge_s)                                 // camera gap: the IMU carries the position
    if (const auto C_imu = imuPosition(t_ns)) C_pred = *C_imu;
  if (input.gyro_attitude && last_gyro_) {
    const Mat3 dRb = last_gyro_->transpose() * *input.gyro_attitude;
    return {R1 * dRb, C_pred};                                   // noise added by the caller (rng)
  }
  return {Sophus::SO3d::exp(omega_ * dt).matrix() * R1, C_pred};
}

std::vector<System::Track> System::track(const FrameInput& input, const ImagePtr& image, const Mat3& R_pred,
                                         const Vec3& C_pred, int max_lms) {
  (void)input;
  const int n_kf = static_cast<int>(kfs_.size());
  const int w = image->gray.cols, h = image->gray.rows;
  // active landmarks: seen in the last active_kfs keyframes, plus pending free tracks
  std::vector<LandmarkId> active;
  {
    std::set<LandmarkId> seen;
    for (int k = std::max(0, n_kf - config_.active_kfs); k < n_kf; ++k)
      for (LandmarkId id : kfs_[k].obs_ids)
        if (lms_[id].alive && lms_[id].last_kf >= n_kf - config_.active_kfs) seen.insert(id);
    seen.insert(pending_free_.begin(), pending_free_.end());
    active.assign(seen.begin(), seen.end());
  }
  if (max_lms > 0)
    active.erase(std::remove_if(active.begin(), active.end(),
                                [&](LandmarkId id) { return !(lms_[id].anchored || lms_[id].triangulated); }),
                 active.end());
  if (max_lms > 0 && static_cast<int>(active.size()) > max_lms) {
    const size_t stride = (active.size() + max_lms - 1) / max_lms;
    std::vector<LandmarkId> sub;
    for (size_t i = 0; i < active.size(); i += stride) sub.push_back(active[i]);
    active = std::move(sub);
  }
  struct Job {
    LandmarkId id;
    Vec2f guess;
    bool refine;            // f2f+kf_refine second stage pending
  };
  using GroupKey = std::pair<const TrackingImage*, bool>;          // reference image, free track
  std::map<GroupKey, std::pair<ImagePtr, std::vector<FlowTrack>>> groups;
  std::map<GroupKey, std::vector<Job>> jobs;
  FlowConfig flow_free = config_.flow;
  if (config_.free_fb_dist2 >= 0) flow_free.max_recovered_dist2 = static_cast<float>(config_.free_fb_dist2);
  const double zncc_free = config_.zncc_min_free >= 0 ? config_.zncc_min_free : config_.zncc_min;
  int n_vis = 0, n_tex = 0;

  // Anchored reference of a landmark: (image, tracking px, R, C), or none.
  auto anchoredRef = [&](const Landmark& lm, ImagePtr& img, Vec2& q, Mat3& R, Vec3& C) {
    if (lm.src_kf < 0) {
      if (!lm.pending_image) return false;
      img = lm.pending_image;
      q = toTracking(lm.pending_px);
      R = lm.pending_R;
      C = lm.pending_C;
      return true;
    }
    const bool use_src = lm.src_kf >= n_kf - config_.anchor_track_kfs;
    const Keyframe& kf = kfs_[use_src ? lm.src_kf : lm.last_kf];
    if (!kf.image) return false;
    img = kf.image;
    q = toTracking(use_src ? lm.src_px : lm.last_px);
    R = kf.R;
    C = kf.C;
    return true;
  };
  // Local affine start of the patch from the ground-plane homography (reference view -> predicted view) at q.
  auto prewarp = [&](const Vec2& q, const Mat3& R, const Vec3& C, double z) {
    Mat2f A = cam_ ? warpJacobian(planeHomography(K_, R_pred, C_pred, z) * planeHomography(K_, R, C, z).inverse(), q)
                   : homographyJacobian(planeHomography(Ks_, R_pred, C_pred, z) * planeHomography(Ks_, R, C, z).inverse(), q);
    if (!A.allFinite()) A.setIdentity();
    return A;
  };
  auto addJob = [&](const ImagePtr& img, const Vec2& q, const Mat3& R, const Vec3& C, const Vec3& P, const Vec2f& guess,
                    LandmarkId id, bool refine) {
    FlowTrack t;
    t.src = q.cast<float>();
    t.guess = guess;
    if (config_.prewarp) t.A = prewarp(q, R, C, P.z());
    const GroupKey key{img.get(), !lms_[id].anchored};
    auto& g = groups[key];
    g.first = img;
    g.second.push_back(t);
    jobs[key].push_back({id, guess, refine});
  };

  // recovery: untriangulated free points from their previous-frame position and the rotation-only prediction
  const bool rec = config_.recovery_flow && recovering_ && max_lms == 0 && last_image_;
  const auto [last_R, last_C] = processedPose(last_frame_);
  const Mat3 H_rot = K_ * R_pred.transpose() * last_R * Kinv_;
  std::vector<FlowTrack> rec_tracks;
  std::vector<LandmarkId> rec_ids;
  for (LandmarkId id : active) {
    const Landmark& lm = lms_[id];
    if (rec && !lm.anchored && !lm.triangulated) {
      std::optional<Vec2> q;
      if (auto f = last_tracked_.find(id); f != last_tracked_.end()) q = f->second;
      else if (lm.pending_image == last_image_) q = toTracking(lm.pending_px);
      else if (lm.src_kf >= 0 && kfs_[lm.src_kf].frame == last_frame_) q = toTracking(lm.src_px);
      if (q) {
        const Vec3 g = H_rot * toFull(*q).homogeneous();
        FlowTrack ft;
        ft.src = q->cast<float>();
        ft.guess = toTracking(g.head<2>() / g.z()).cast<float>();
        ft.A = homographyJacobian(Ks_ * R_pred.transpose() * last_R * Ks_.inverse(), *q);
        if (!ft.A.allFinite()) ft.A.setIdentity();
        rec_tracks.push_back(ft);
        rec_ids.push_back(id);
        continue;
      }
    }
    const Vec3 P = lm.point();
    double depth;
    const Vec2 uv = cam_ ? toTracking(projectPoint(K_, R_pred, C_pred, P, &depth))      // raw tracking px
                         : projectPoint(Ks_, R_pred, C_pred, P, &depth);
    if (!(depth > 0 && uv.x() > 5 && uv.y() > 5 && uv.x() < w - 6 && uv.y() < h - 6)) continue;
    ++n_vis;
    const TrackReference mode = lm.anchored ? config_.map_reference : config_.free_reference;
    ImagePtr img;
    Vec2 q;
    Mat3 R;
    Vec3 C;
    bool refine = false;
    auto f2f = last_tracked_.find(id);
    if (mode != TrackReference::Anchored && f2f != last_tracked_.end() && last_image_) {
      img = last_image_;
      q = f2f->second;
      R = last_R;
      C = last_C;
      refine = mode == TrackReference::FrameToFrameKfRefine;
    } else if (!anchoredRef(lm, img, q, R, C)) {
      continue;
    }
    if (!img->textured(q.cast<float>(), config_.tex_rel)) continue;
    ++n_tex;
    addJob(img, q, R, C, P, uv.cast<float>(), id, refine);
  }

  const float gate = static_cast<float>(config_.gate_px * config_.scale);
  int n_flow = 0, n_gate = 0, n_zncc = 0;
  std::vector<Track> out;
  std::map<GroupKey, std::pair<ImagePtr, std::vector<FlowTrack>>> refine_groups;
  std::map<GroupKey, std::vector<Job>> refine_jobs;
  auto accept = [&](const FlowTrack& t, const Vec2f& guess, bool free) {
    return t.ok && (t.dst - guess).norm() < gate && t.dst.x() > 2 && t.dst.y() > 2 && t.dst.x() < w - 3 &&
           t.dst.y() < h - 3 && t.zncc > (free ? zncc_free : config_.zncc_min);
  };
  std::vector<FlowBatch> batches;
  for (auto& [key, group] : groups)
    batches.push_back({group.first.get(), &group.second, key.second ? flow_free : config_.flow});
  trackPatchBatches(*image, batches);
  for (auto& [key, group] : groups) {
    auto& tracks = group.second;
    const auto& js = jobs[key];
    for (size_t i = 0; i < tracks.size(); ++i) {
      const FlowTrack& t = tracks[i];
      n_flow += t.ok;
      if (t.ok && (t.dst - js[i].guess).norm() < gate) ++n_gate;
      if (!accept(t, js[i].guess, key.second)) continue;
      ++n_zncc;
      if (js[i].refine) {                     // second stage against the anchored reference
        const Landmark& lm = lms_[js[i].id];
        ImagePtr img;
        Vec2 q;
        Mat3 R;
        Vec3 C;
        if (anchoredRef(lm, img, q, R, C)) {
          FlowTrack r;
          r.src = q.cast<float>();
          r.guess = t.dst;
          if (config_.prewarp) r.A = prewarp(q, R, C, lm.Z);
          const GroupKey rkey{img.get(), key.second};
          auto& g = refine_groups[rkey];
          g.first = img;
          g.second.push_back(r);
          refine_jobs[rkey].push_back({js[i].id, t.dst, false});
          continue;
        }
      }
      out.push_back({js[i].id, toFull(t.dst.cast<double>())});
    }
  }
  batches.clear();
  for (auto& [key, group] : refine_groups)
    batches.push_back({group.first.get(), &group.second, key.second ? flow_free : config_.flow});
  trackPatchBatches(*image, batches);
  for (auto& [key, group] : refine_groups) {
    auto& tracks = group.second;
    const auto& js = refine_jobs[key];
    for (size_t i = 0; i < tracks.size(); ++i)
      if (accept(tracks[i], js[i].guess, key.second)) out.push_back({js[i].id, toFull(tracks[i].dst.cast<double>())});
  }
  int n_rec = 0;
  if (!rec_tracks.empty()) {
    FlowConfig flow_rec = config_.flow;
    flow_rec.levels = config_.recovery_flow_levels;
    flow_rec.max_recovered_dist2 = static_cast<float>(config_.recovery_fb_px * config_.recovery_fb_px);
    trackPatches(*last_image_, *image, rec_tracks, flow_rec);
    for (size_t i = 0; i < rec_tracks.size(); ++i) {
      const FlowTrack& t = rec_tracks[i];
      if (t.ok && t.dst.x() > 2 && t.dst.y() > 2 && t.dst.x() < w - 3 && t.dst.y() < h - 3 && t.zncc > zncc_free) {
        out.push_back({rec_ids[i], toFull(t.dst.cast<double>())});
        ++n_rec;
      }
    }
  }
  if (max_lms > 0) return out;
  log_.push_back({{"frame", double(input.frame)}, {"trk_rec", double(rec_tracks.size())}, {"trk_rec_ok", double(n_rec)}});
  log_.push_back({{"frame", double(input.frame)}, {"trk_active", double(active.size())}, {"trk_vis", double(n_vis)},
                  {"trk_tex", double(n_tex)}, {"trk_flow", double(n_flow)}, {"trk_gate", double(n_gate)},
                  {"trk_zncc", double(n_zncc)}});
  return out;
}

void System::localRelocalize(const FrameInput& input, const ImagePtr& image, int64_t t_ns, const Mat3& R_pred,
                             Vec3& C_pred, std::vector<Track>& tracks) {
  // the velocity may be wrong: IMU-propagated / zero / two-pose alternatives
  auto last = traj_.rbegin();
  const Vec3 C1 = trackingPose(last->first).second;
  const Vec3 C0 = trackingPose(std::next(last)->first).second;
  const auto C_imu = imuPosition(t_ns);
  std::vector<Vec3> hyps{C_pred};
  if (C_imu) hyps.push_back(*C_imu);
  hyps.push_back(C1);
  hyps.push_back(C1 + (C1 - C0) * double(t_ns - last_t_ns_) / double(std::max<int64_t>(last_t_ns_ - prev_t_ns_, 1)));
  // grid around the prediction, spaced so that one hypothesis lands within the tracking gate of the true position
  double r = 0, step = 0;
  if (config_.local_reloc_min > 0) {
    const Vec3 c = C_imu ? *C_imu : C_pred;
    // IMU drift since the last visually tracked frame (lost keyframes are IMU-only)
    const double dt = (t_ns - good_t_ns_) * 1e-9;
    r = config_.local_reloc_radius_m + (C_imu ? 0.5 * config_.imu_pred_accel_sigma * dt * dt : 0.0);
    r = std::min(r, config_.local_reloc_max_m);
    const double depth = agl(c).value_or(lastAgl().value_or(50.0));
    step = config_.local_reloc_spacing * config_.gate_px * depth / K_(0, 0);
    int half = static_cast<int>(std::ceil(r / step));
    const int max_half = std::max((config_.local_reloc_grid - 1) / 2, 0);
    if (half > max_half) {
      half = max_half;
      step = r / std::max(half, 1);
    }
    for (int i = -half; i <= half; ++i)
      for (int j = -half; j <= half; ++j)
        if (i || j) hyps.push_back(c + Vec3(i * step, j * step, 0));
  }
  // score every hypothesis on the same subset of the active landmarks; the prediction wins ties and near-ties
  const int n_score = config_.local_reloc_score_lms;
  int best = 0, best_score = -1, score0 = 0;
  for (size_t k = 0; k < hyps.size(); ++k) {
    const int sc = static_cast<int>(track(input, image, R_pred, hyps[k], n_score).size());
    if (k == 0) score0 = sc;
    if (sc > best_score) {
      best_score = sc;
      best = static_cast<int>(k);
    }
  }
  std::map<std::string, double> entry{{"frame", double(input.frame)}, {"lreloc_hyps", double(hyps.size())},
                                      {"lreloc_r", r}, {"lreloc_step", step}, {"lreloc_score0", double(score0)},
                                      {"lreloc_score", double(best_score)}, {"lreloc_tracks0", double(tracks.size())}};
  if (best > 0 && best_score >= std::max(score0 + std::max(3, score0 / 10), config_.local_reloc_min_score)) {
    auto t2 = track(input, image, R_pred, hyps[best]);
    entry["lreloc_tracks"] = double(t2.size());
    entry["lreloc_dxy"] = (hyps[best] - C_pred).head<2>().norm();
    if (t2.size() > tracks.size()) {
      tracks = std::move(t2);
      C_pred = hyps[best];
      steps_.clear();                                          // the motion model was off
      entry["lreloc_ok"] = 1;
    }
  }
  log_.push_back(std::move(entry));
}

bool System::motionOnly(const Mat3& R0, const Vec3& C0, const std::vector<Track>& tracks,
                        const std::optional<Mat3>& attitude, Mat3& R, Vec3& C, std::vector<bool>& inliers) const {
  R = R0;
  C = C0;
  inliers.assign(tracks.size(), true);
  std::vector<size_t> rows;
  for (size_t i = 0; i < tracks.size(); ++i)
    if (lms_[tracks[i].id].metric && lms_[tracks[i].id].alive) rows.push_back(i);
  if (rows.size() < 12) return false;
  std::vector<Vec3> P(rows.size());
  for (size_t k = 0; k < rows.size(); ++k) P[k] = lms_[tracks[rows[k]].id].point();
  const double sig_tilt = imuSig() * kDeg;
  const Vec3 up_meas = attitude ? Vec3(attitude->transpose() * Vec3::UnitZ()) : Vec3::Zero();
  auto residuals = [&](const Vec6& th) {
    const Mat3 Ri = Sophus::SO3d::exp(th.head<3>()).matrix() * R0;
    const Vec3 Ci = C0 + th.tail<3>();
    VecX r(2 * rows.size() + (attitude ? 2 : 0));
    for (size_t k = 0; k < rows.size(); ++k)
      r.segment<2>(2 * k) = (projectPoint(K_, Ri, Ci, P[k]) - tracks[rows[k]].px) / config_.sig_px;
    if (attitude) {
      const Vec3 d = Ri * up_meas.cross(Ri.transpose() * Vec3::UnitZ());
      r.tail<2>() = d.head<2>() / sig_tilt;
    }
    return r;
  };
  LsqOptions opt;
  opt.loss = Loss::Cauchy;
  opt.f_scale = config_.huber_px;
  opt.max_iterations = 20;
  const auto sol = leastSquares<6>(residuals, Vec6::Zero(), opt);
  R = Sophus::SO3d::exp(sol.x.head<3>()).matrix() * R0;
  C = C0 + sol.x.tail<3>();
  int n_inl = 0;
  for (size_t k = 0; k < rows.size(); ++k) {
    const bool ok = (projectPoint(K_, R, C, P[k]) - tracks[rows[k]].px).norm() < 4 * config_.huber_px;
    inliers[rows[k]] = ok;
    n_inl += ok;
  }
  return n_inl >= 12;
}

void System::updateMotion(int64_t frame, int64_t t_ns, const Mat3& R, const Vec3& C) {
  // previous trajectory frame
  auto it = traj_.find(frame);
  const bool has_prev = it != traj_.begin() && it != traj_.end();
  if (has_prev && good_) {
    const int64_t prev = std::prev(it)->first;
    const auto [fg, tracked] = *good_;
    const auto [Rg, Cg] = processedPose(fg);
    if (fg == prev && tracked) {
      const double dt = std::max((t_ns - good_t_ns_) * 1e-9, 1e-3);
      const Vec3 v = (C - Cg) / dt;
      const Vec3 w = Sophus::SO3d(Eigen::Quaterniond(R * Rg.transpose()).normalized()).log() / dt;
      if ((C - Cg).norm() / std::max<double>(frame - prev, 1) <= config_.max_step_m) {   // per-frame step
        steps_.emplace_back(v, w);
        while (steps_.size() > 7) steps_.pop_front();
        for (int a = 0; a < 3; ++a) {
          std::vector<double> va, wa;
          for (const auto& [sv, sw] : steps_) {
            va.push_back(sv[a]);
            wa.push_back(sw[a]);
          }
          vel_[a] = median(va);
          omega_[a] = median(wa);
        }
      }
    }
  }
  good_ = std::make_pair(frame, true);
  good_t_ns_ = t_ns;
}

double System::vinsParallax(const Mat3& R, const std::vector<Track>& tracks) const {
  const Keyframe& kf = kfs_.back();
  if (tracks.empty() || kf.obs_ids.empty()) return 0;
  std::unordered_map<LandmarkId, size_t> pos;
  for (size_t i = 0; i < kf.obs_ids.size(); ++i) pos[kf.obs_ids[i]] = i;
  const Mat3 Hr = K_ * R.transpose() * kf.R * Kinv_;
  double sum = 0;
  int n = 0;
  for (const Track& t : tracks) {
    auto it = pos.find(t.id);
    if (it == pos.end()) continue;
    const Vec3 b = Hr * kf.obs_px[it->second].homogeneous();
    sum += (t.px - b.head<2>() / b.z()).norm();
    ++n;
  }
  if (n < 10) return std::numeric_limits<double>::infinity();
  return sum / n;
}

FrameOutput System::process(const FrameInput& input) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return processLocked(input);
}

FrameOutput System::processLocked(const FrameInput& input) {
  const auto t_start = Clock::now();
  FrameOutput out;
  out.frame = input.frame;
  ++processed_;
  auto t = Clock::now();
  pollBackgroundBA(false);
  out.timing_ms["ba_commit"] = msSince(t);
  t = Clock::now();
  pollMatches(false);
  // Start from the just-integrated map observations before this frame can
  // create another keyframe whose map response has not arrived yet.
  if (match_submitter_) launchBackgroundBA();
  out.timing_ms["dop_integrate+ba"] = msSince(t);

  t = Clock::now();
  const ImagePtr image = makeTrackingImage(input.gray, pyramidLevels());
  out.timing_ms["pyramid"] = msSince(t);

  t = Clock::now();
  const int64_t t_ns = static_cast<int64_t>(std::llround(input.timestamp * 1e9));
  for (const auto& d : input.imu)
    if (imu_buffer_.empty() || d.t_ns > imu_buffer_.back().t_ns) imu_buffer_.push_back(d);
  auto [R_pred, C_pred] = predict(input);
  if (input.gyro_attitude && last_gyro_ && traj_.size() >= 2 && config_.gyro_noise_deg > 0) {
    std::normal_distribution<double> nd(0, config_.gyro_noise_deg * kDeg);
    R_pred = R_pred * Sophus::SO3d::exp(Vec3(nd(rng_), nd(rng_), nd(rng_))).matrix();
  }
  std::optional<Mat3> attitude = input.attitude;
  if (config_.inertial) {
    // rotation from the gyro since the last frame (bias-corrected); its tilt is the window's own estimate
    const Vec3 bg = currentBiases().first;
    Sophus::SO3d dR;
    int64_t prev = last_t_ns_;
    for (const auto& d : imu_buffer_) {
      if (d.t_ns <= last_t_ns_) continue;
      if (d.t_ns > t_ns) break;
      dR = dR * Sophus::SO3d::exp((d.gyro - bg) * ((d.t_ns - prev) * 1e-9));
      prev = d.t_ns;
    }
    R_pred = trackingPose(traj_.rbegin()->first).first * dR.matrix();
    if (!attitude) attitude = R_pred;
  }
  auto tracks = track(input, image, R_pred, C_pred);
  out.timing_ms["tracking"] = msSince(t);
  if (static_cast<int>(tracks.size()) < std::max(config_.reloc_min, config_.local_reloc_min) && traj_.size() >= 2) {
    t = Clock::now();
    localRelocalize(input, image, t_ns, R_pred, C_pred, tracks);
    out.timing_ms["local_reloc"] = msSince(t);
  }

  t = Clock::now();
  Mat3 R = R_pred;
  Vec3 C = C_pred;
  std::vector<bool> keep;
  const bool pose_supported = motionOnly(R_pred, C_pred, tracks, attitude, R, C, keep);
  {
    std::vector<Track> kept;
    for (size_t i = 0; i < tracks.size(); ++i)
      if (keep[i]) kept.push_back(tracks[i]);
    tracks = std::move(kept);
  }
  // pending free tracks that were lost end here
  {
    std::set<LandmarkId> tracked;
    for (const Track& tr : tracks) tracked.insert(tr.id);
    for (auto it = pending_free_.begin(); it != pending_free_.end();) {
      if (!tracked.count(*it)) {
        lms_[*it].alive = false;
        lms_[*it].pending_image.reset();
        it = pending_free_.erase(it);
      } else {
        ++it;
      }
    }
  }
  if (!pose_supported && static_cast<int>(tracks.size()) >= config_.reloc_min)
    if (const auto C_imu = imuPosition(t_ns)) C = *C_imu;      // too few metric tracks: the IMU carries the position
  out.timing_ms["motion_only"] = msSince(t);

  setFramePose(input.frame, R, C, static_cast<int>(kfs_.size()) - 1);
  ++frames_since_kf_;
  out.pose_supported = pose_supported;

  auto finish = [&](const Mat3& Rf, const Vec3& Cf) {
    out.R = Rf;
    out.C = Cf;
    out.n_tracked = static_cast<int>(tracks.size());
    for (const Track& tr : tracks) {
      const bool a = lms_[tr.id].anchored;
      out.n_map_tracked += a;
      out.n_free_tracked += !a;
      out.tracks.push_back({tr.id, distort(tr.px), a});
    }
    out.num_keyframes = static_cast<int>(kfs_.size());
    out.num_landmarks = static_cast<int64_t>(lms_.size());
    last_image_ = image;
    last_tracked_.clear();
    for (const Track& tr : tracks) last_tracked_[tr.id] = toTracking(tr.px);
    recovering_ = out.n_tracked < std::max(config_.reloc_min, config_.local_reloc_min);
    traj_[input.frame].R_causal = Rf;
    traj_[input.frame].C_causal = Cf;
    last_gyro_ = input.gyro_attitude;
    last_frame_ = input.frame;
    prev_t_ns_ = last_t_ns_;
    last_t_ns_ = t_ns;
    t = Clock::now();
    launchBackgroundBA();
    out.timing_ms["ba_snapshot"] = msSince(t);
    out.timing_ms["total"] = msSince(t_start);
    std::map<std::string, double> entry{{"frame", double(input.frame)},
                                        {"n_tracked", double(out.n_tracked)},
                                        {"n_map", double(out.n_map_tracked)},
                                        {"n_free", double(out.n_free_tracked)},
                                        {"kf", double(out.keyframe)},
                                        {"reloc", double(out.relocalized)},
                                        {"reloc_ok", double(out.reloc_ok)},
                                        {"n_cells", double(lms_.size())}};
    for (const auto& [k, v] : out.timing_ms) entry["t_" + k] = v;
    log_.push_back(std::move(entry));
    return out;
  };

  if (static_cast<int>(tracks.size()) < config_.reloc_min) {
    out.relocalized = true;
    t = Clock::now();
    out.reloc_ok = relocalize(input, image, R_pred, C_pred, attitude, out);
    out.timing_ms["relocalization"] = msSince(t);
    const bool vio = config_.inertial && config_.lost_vio && backend_kfs_ > 0;
    if (out.reloc_ok || !vio) frames_since_kf_ = 0;
    if (out.reloc_ok) {
      std::tie(R, C) = framePose(input.frame);
      good_ = std::make_pair(input.frame, false);
      good_t_ns_ = t_ns;
      tracks.clear();
    } else if (good_) {
      const Vec3 Cg = processedPose(good_->first).second;
      if (!vio || !pose_supported) {                             // lost: the IMU carries the position
        const auto C_imu = imuPosition(t_ns);
        C = C_imu ? *C_imu : Vec3(Cg + vel_ * ((t_ns - good_t_ns_) * 1e-9));
        R = R_pred;
      }
      setFramePose(input.frame, R, C, static_cast<int>(kfs_.size()) - 1);
      if (vio) {
        // visual-inertial fallback: the window runs on the IMU and the remaining tracks, new free points come in
        if (frames_since_kf_ >= config_.kf_min_frames) {
          t = Clock::now();
          makeKeyframe(input, image, R, C, tracks, pose_supported, attitude);
          frames_since_kf_ = 0;
          windowBA();
          out.timing_ms["window_ba"] = msSince(t);
          std::tie(R, C) = framePose(input.frame);
          out.keyframe = true;
        } else if (config_.free_tracks) {
          std::vector<Vec2f> existing;
          for (const Track& tr : tracks) existing.push_back(toTracking(tr.px).cast<float>());
          spawnFree(image, R, C, existing, -1);
        }
      }
    }
    return finish(R, C);
  }

  // keyframe decision
  int n_map = 0;
  for (const Track& tr : tracks) n_map += lms_[tr.id].anchored;
  bool is_kf;
  if (config_.kf_policy == KeyframePolicy::MapTracks) {
    bool far = false;
    if (config_.kf_baseline_ratio > 0)
      if (const auto a = agl(C); a && *a > 1.0) far = (C - kfs_.back().C).norm() > config_.kf_baseline_ratio * *a;
    // A pending map response has not supplied its new tracks yet. Do not
    // repeatedly create keyframes solely for that temporary map-track deficit.
    // Baseline and maximum-interval triggers remain active while it is pending.
    const bool awaiting_map = match_submitter_ && !outstanding_.empty();
    is_kf = (frames_since_kf_ >= config_.kf_min_frames &&
             ((n_map < config_.kf_min_map_tracks && !awaiting_map) || far)) ||
            frames_since_kf_ >= config_.kf_max_frames;
  } else {
    const double par = vinsParallax(R, tracks);
    is_kf = par > config_.vins_px_460 * K_(0, 0) / 460.0 || static_cast<int>(tracks.size()) < config_.kf_min_tracked ||
            frames_since_kf_ >= config_.kf_max_frames;
  }
  if (is_kf) {
    t = Clock::now();
    const int kf_idx = makeKeyframe(input, image, R, C, tracks, pose_supported, attitude);
    frames_since_kf_ = 0;
    out.timing_ms["kf_create"] = msSince(t);
    t = Clock::now();
    requestKeyframeMatch(kf_idx);
    out.timing_ms["dop_request"] = msSince(t);
    t = Clock::now();
    windowBA();
    out.timing_ms["window_ba"] = msSince(t);
    std::tie(R, C) = framePose(input.frame);
    out.keyframe = true;
  } else if (config_.free_tracks && config_.detect_every_frame) {
    std::vector<Vec2f> existing;
    for (const Track& tr : tracks) existing.push_back(toTracking(tr.px).cast<float>());
    spawnFree(image, R, C, existing, -1);
  }
  updateMotion(input.frame, t_ns, R, C);
  return finish(R, C);
}

// ---------------------------------------------------------------- keyframes and free tracks

int System::makeKeyframe(const FrameInput& input, const ImagePtr& image, const Mat3& R, const Vec3& C,
                         const std::vector<Track>& tracks, bool pose_supported, const std::optional<Mat3>& attitude) {
  Keyframe kf;
  kf.idx = static_cast<int>(kfs_.size());
  kf.frame = input.frame;
  kf.R = R;
  kf.C = C;
  kf.image = image;
  kf.attitude = attitude;
  kf.altitude = input.altitude;
  kf.t_ns = static_cast<int64_t>(std::llround(input.timestamp * 1e9));
  kf.pose_supported = pose_supported;
  for (const Track& tr : tracks) {
    Landmark& lm = lms_[tr.id];
    if (!lm.alive) continue;
    kf.obs_ids.push_back(tr.id);
    kf.obs_px.push_back(tr.px);
    lm.last_kf = kf.idx;
    lm.last_px = tr.px;
    ++lm.n_obs;
    if (lm.src_kf < 0) {                        // first keyframe of a free track detected in between
      lm.src_kf = kf.idx;
      lm.src_px = tr.px;
      lm.pending_image.reset();
      pending_free_.erase(tr.id);
    }
  }
  kfs_.push_back(std::move(kf));
  const int idx = kfs_.back().idx;
  setFramePose(input.frame, R, C, idx);                          // a keyframe is its own reference
  if (config_.free_tracks) {
    std::vector<Vec2f> existing;
    for (const Vec2& px : kfs_.back().obs_px) existing.push_back(toTracking(px).cast<float>());
    spawnFree(image, R, C, existing, idx);
  }
  triangulateFree(idx);
  releaseImages();
  return idx;
}

void System::spawnFree(const ImagePtr& image, const Mat3& R, const Vec3& C, const std::vector<Vec2f>& existing,
                       int kf_idx) {
  auto corners = detectGridFast(image->gray, existing, config_.detect);
  if (corners.empty()) return;
  std::shuffle(corners.begin(), corners.end(), rng_);
  if (static_cast<int>(corners.size()) > config_.free_max_new) corners.resize(config_.free_max_new);
  // ground height: this keyframe's landmarks, else the last keyframes', else the anchored map
  std::optional<double> g;
  if (kf_idx >= 0) g = localGround(kfs_[kf_idx]);
  if (!g) g = recentGround(kRecentGroundKfs);
  double z_ground;
  if (g) {
    z_ground = *g;
  } else {
    std::vector<double> z;
    for (const Landmark& lm : lms_)
      if (lm.anchored) z.push_back(lm.Z);
    z_ground = !z.empty() ? median(z) : C.z() - agl(C).value_or(50.0);
  }
  for (const Vec2f& q : corners) {
    const Vec2 px = toFull(q.cast<double>());
    const Vec3 d = rayWorld(Kinv_, R, px);
    const double tt = (z_ground - C.z()) / std::min(d.z(), -1e-3);
    const Vec3 P = C + tt * d;
    const LandmarkId id = addLandmark(P.head<2>(), P.z(), kf_idx, px, false);
    if (kf_idx >= 0) {
      kfs_[kf_idx].obs_ids.push_back(id);
      kfs_[kf_idx].obs_px.push_back(px);
    } else {
      Landmark& lm = lms_[id];
      lm.pending_image = image;
      lm.pending_px = px;
      lm.pending_R = R;
      lm.pending_C = C;
      pending_free_.insert(id);
    }
  }
}

void System::triangulateFree(int kf_idx) {
  const Keyframe& kf = kfs_[kf_idx];
  for (size_t i = 0; i < kf.obs_ids.size(); ++i) {
    Landmark& lm = lms_[kf.obs_ids[i]];
    if (lm.anchored || lm.triangulated || !lm.alive || lm.src_kf < 0 || lm.src_kf == kf_idx) continue;
    const Keyframe& src = kfs_[lm.src_kf];
    const double baseline = (kf.C - src.C).norm();
    const double depth = (lm.point() - src.C).norm();
    if (!(baseline / std::max(depth, 1e-6) > config_.free_triangulation_ratio)) continue;
    // midpoint of the two rays
    const Vec3 d1 = rayWorld(Kinv_, src.R, lm.src_px).normalized();
    const Vec3 d2 = rayWorld(Kinv_, kf.R, kf.obs_px[i]).normalized();
    const Vec3 w0 = src.C - kf.C;
    const double a = d1.dot(d1), b = d1.dot(d2), c = d2.dot(d2), d = d1.dot(w0), e = d2.dot(w0);
    const double den = a * c - b * b;
    if (std::abs(den) < 1e-9) continue;
    const double s1 = (b * e - c * d) / den, s2 = (a * e - b * d) / den;
    if (s1 <= 0 || s2 <= 0) continue;
    const Vec3 P = 0.5 * (src.C + s1 * d1 + kf.C + s2 * d2);
    double z1, z2;
    const double e1 = (projectPoint(K_, src.R, src.C, P, &z1) - lm.src_px).norm();
    const double e2 = (projectPoint(K_, kf.R, kf.C, P, &z2) - kf.obs_px[i]).norm();
    if (z1 <= 0 || z2 <= 0 || e1 > 4 * config_.huber_px || e2 > 4 * config_.huber_px) continue;
    lm.dxy = P.head<2>() - lm.XY;
    lm.Z = P.z();
    lm.triangulated = true;
    lm.metric = true;
  }
}

void System::releaseImages() {
  const int keep = std::max(config_.anchor_track_kfs, config_.active_kfs) + 1;
  for (int k = 0; k < static_cast<int>(kfs_.size()) - keep; ++k) kfs_[k].image.reset();
}

// ---------------------------------------------------------------- inertial

basalt::IntegratedImuMeasurement<double> System::preintegrate(int64_t t0_ns, int64_t t1_ns, const Vec3& bg,
                                                               const Vec3& ba) const {
  const BackendConfig& bc = backend_->config();
  basalt::IntegratedImuMeasurement<double> meas(t0_ns, bg, ba);
  int64_t prev = t0_ns;
  basalt::ImuData<double> last;
  bool any = false;
  auto add = [&](basalt::ImuData<double> d) {
    const double dt = std::max((d.t_ns - prev) * 1e-9, 1e-4);      // discrete covariance of this sample
    meas.integrate(d, Vec3::Constant(bc.accel_noise * bc.accel_noise / dt),
                   Vec3::Constant(bc.gyro_noise * bc.gyro_noise / dt));
    prev = d.t_ns;
  };
  for (const auto& d : imu_buffer_) {
    if (d.t_ns <= t0_ns) continue;
    if (d.t_ns > t1_ns) break;
    add(d);
    last = d;
    any = true;
  }
  if (!any || last.t_ns < t1_ns) {                                 // hold the last sample to the frame time
    basalt::ImuData<double> d = any ? last : basalt::ImuData<double>();
    if (!any) {
      for (const auto& b : imu_buffer_)
        if (b.t_ns > t1_ns) { d = b; break; }
    }
    d.t_ns = t1_ns;
    add(d);
  }
  return meas;
}

std::pair<Vec3, Vec3> System::currentBiases() const {
  if (backend_kfs_ > 0 && backend_->hasFrame(backend_kfs_ - 1)) {
    const auto& s = backend_->frameState(backend_kfs_ - 1);
    return {s.bias_gyro, s.bias_accel};
  }
  return {config_.init_gyro_bias, Vec3::Zero()};
}

std::optional<Vec3> System::imuPosition(int64_t t_ns) const {
  if (!config_.inertial || backend_kfs_ == 0 || !backend_->hasFrame(backend_kfs_ - 1)) return std::nullopt;
  const Keyframe& kf = kfs_[backend_kfs_ - 1];                  // the buffer holds the IMU samples after it
  if (t_ns <= kf.t_ns) return std::nullopt;
  const auto& s0 = backend_->frameState(backend_kfs_ - 1);
  const auto meas = preintegrate(kf.t_ns, t_ns, s0.bias_gyro, s0.bias_accel);
  basalt::PoseVelState<double> pred;
  meas.predictState(s0, backend_->config().gravity, pred);
  return pred.T_w_i.translation();
}

// ---------------------------------------------------------------- DOP matches

MatchResult System::matchNow(const MatchRequest& request) {
  if (!async_) {
    // Recovery changes the live map. Commit the older optimization first so
    // that it cannot subsequently overwrite that recovery.
    if (match_submitter_) pollBackgroundBA(true);
    if (!matcher_) return MatchResult{request.id, false, {}, {}};
    return matcher_(request);
  }
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    requests_.push_front(request);
  }
  requests_cv_.notify_all();
  std::unique_lock<std::mutex> lock(queue_mutex_);
  MatchResult out{request.id, false, {}, {}};
  results_cv_.wait_for(lock, std::chrono::seconds(60), [&] {
    return stop_ || std::any_of(results_.begin(), results_.end(), [&](const auto& r) { return r.id == request.id; });
  });
  for (auto it = results_.begin(); it != results_.end(); ++it)
    if (it->id == request.id) {
      out = std::move(*it);
      results_.erase(it);
      break;
    }
  return out;
}

void System::requestKeyframeMatch(int kf_idx) {
  const Keyframe& kf = kfs_[kf_idx];
  MatchRequest req;
  req.id = next_request_id_++;
  req.kind = MatchKind::Keyframe;
  req.frame = kf.frame;
  req.R = kf.R;
  req.C = kf.C;
  req.agl = agl(kf.C).value_or(50.0);
  req.pad_m = config_.dop_pad_m;
  if (match_submitter_) {
    if (outstanding_.size() >= 2) {
      log_.push_back({{"frame", double(req.frame)}, {"dop_busy_skip", 1}});
      return;
    }
    outstanding_[req.id] = req;
    match_submitter_(req);
    log_.push_back({{"frame", double(req.frame)}, {"dop_submit", double(req.id)},
                    {"dop_outstanding", double(outstanding_.size())}});
    return;
  }
  if (async_) {
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      requests_.push_back(req);
    }
    outstanding_[req.id] = req;
    requests_cv_.notify_all();
    return;
  }
  if (!matcher_) return;
  PendingMatch p;
  p.request = req;
  p.result = matcher_(req);
  undistortMatch(p.result);
  if (config_.dop_latency_frames == 0) {
    if (p.result.ok) integrateDop(kf_idx, p.result.x, p.result.XY, p.result.Z, false);
    else log_.push_back({{"frame", double(req.frame)}, {"dop_error", 1}});
    return;
  }
  p.ready_count = processed_ + std::max(config_.dop_latency_frames, 1);
  pending_.push_back(std::move(p));
}

void System::pollMatches(bool wait_all) {
  if (async_ || match_submitter_) {
    // Map fixes and BA both change geometry. Integrate completed matches only
    // after the preceding snapshot has committed. Tracking can continue while
    // these completed results wait, and the next snapshot includes them.
    if (match_submitter_ && background_job_.valid()) return;
    std::vector<MatchResult> arrived;
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      for (auto it = results_.begin(); it != results_.end();) {
        if (outstanding_.count(it->id)) {
          arrived.push_back(std::move(*it));
          it = results_.erase(it);
        } else {
          ++it;
        }
      }
    }
    std::sort(arrived.begin(), arrived.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    for (MatchResult& r : arrived) {
      undistortMatch(r);
      const MatchRequest req = outstanding_.at(r.id);
      outstanding_.erase(r.id);
      if (!r.ok) {
        log_.push_back({{"frame", double(req.frame)}, {"dop_error", 1}});
        continue;
      }
      for (const Keyframe& kf : kfs_)
        if (kf.frame == req.frame) {
          integrateDop(kf.idx, r.x, r.XY, r.Z);
          log_.push_back({{"frame", double(last_frame_)}, {"dop_integrated", double(req.id)},
                          {"dop_source_frame", double(req.frame)}});
          break;
        }
    }
    return;
  }
  std::vector<PendingMatch> still;
  for (PendingMatch& p : pending_) {
    if (!wait_all && p.ready_count > processed_) {
      still.push_back(std::move(p));
      continue;
    }
    if (!p.result.ok) {
      log_.push_back({{"frame", double(p.request.frame)}, {"dop_error", 1}});
      continue;
    }
    for (const Keyframe& kf : kfs_)
      if (kf.frame == p.request.frame) {
        integrateDop(kf.idx, p.result.x, p.result.XY, p.result.Z);
        break;
      }
  }
  pending_ = std::move(still);
}

void System::integrateDop(int kf_idx, const Points2& x_all, const Points2& XY_all, const VecX& Z_all, bool optimize) {
  Keyframe& kf = kfs_[kf_idx];
  Mat3 R = kf.R;
  Vec3 C = kf.C;
  const Eigen::Index n = x_all.rows();
  if (n == 0) return;
  const Mat3 F = orthoF(K_, R, C);
  std::vector<double> r(n);
  for (Eigen::Index i = 0; i < n; ++i) r[i] = std::abs(epiResidual(F, x_all.row(i), XY_all.row(i)));
  const double gate = std::max(3 * 1.4826 * median(r), 4.0);
  const double anchor_px = 8.0;
  std::vector<bool> good(n), anchor_ok(n);
  int n_anchor = 0;
  for (Eigen::Index i = 0; i < n; ++i) {
    good[i] = r[i] < gate;
    anchor_ok[i] = good[i] && r[i] < anchor_px;
    n_anchor += anchor_ok[i];
  }
  if (n_anchor < 20) std::fill(anchor_ok.begin(), anchor_ok.end(), false);
  const Points2 xg = selectRows(x_all, good), XYg = selectRows(XY_all, good);
  std::vector<int> good_rows;
  for (Eigen::Index i = 0; i < n; ++i)
    if (good[i]) good_rows.push_back(static_cast<int>(i));

  bool pose_only_reject = false, pose_validated = false;
  auto res = ransac(xg, XYg, kf.attitude, 500);
  std::map<std::string, double> entry{{"frame", double(kf.frame)}, {"dop_matches", double(n)}};
  if (res && config_.dop_fix && res->numInliers() >= config_.fix_min_inliers) {
    const Mat3 R5 = res->R;
    const Vec2 C5 = res->Cxy;
    std::vector<double> dz5;
    for (size_t k = 0; k < good_rows.size(); ++k)
      if (res->inliers[k])
        dz5.push_back(triangulateHeight(Kinv_, R5, Vec3(C5.x(), C5.y(), 0), xg.row(k), XYg.row(k)));
    const double med5 = median(dz5);
    std::vector<double> dev;
    for (double v : dz5) dev.push_back(std::abs(v - med5));
    const double agl5 = -med5, relief5 = 1.4826 * median(dev) + 1e-3;
    const double D = config_.fix_sig_match * agl5 / relief5;
    const double sig_xy = std::max(config_.fix_c * D, 0.1);
    const double sig_rot = std::max(config_.fix_c * D / std::max(agl5, 1.0) / kDeg, 0.05);
    const Vec3 Cfix(C5.x(), C5.y(), C.z());                     // altitude stays with the SLAM (gauge)
    int verdict = 0;                                            // 0 ok, 1 implausible, 2 unconfirmed, 3 reseat
    bool weak_reseat = false;
    const auto [agl_ref, tol] = aglRef(kf.frame);
    const double dtilt = tiltDeg(R5, R);
    bool agl_ok = !agl_ref || std::abs(agl5 - *agl_ref) <= tol * *agl_ref;
    if (!agl_ok && config_.agl_gate_map)
      if (const auto g = localGround(kf); g && kf.C.z() - *g > 1.0)
        agl_ok = std::abs(agl5 - (kf.C.z() - *g)) <= config_.fix_agl_rel * (kf.C.z() - *g);
    if (!agl_ok || dtilt > config_.fix_tilt_deg) {
      verdict = 1;
    } else {
      const Vec2 off = C5 - C.head<2>();
      const auto pf = pending_fix_;
      pending_fix_ = std::make_pair(kf_idx, off);
      if (sig_xy < off.norm()) {                                // confident and disagreeing: needs confirmation
        const bool ok = pf && kf_idx - pf->first <= 3 &&
                        (off - pf->second).norm() < std::max({2.0, 3 * sig_xy, config_.reseat_confirm_rel * off.norm()});
        weak_reseat = off.norm() > config_.reseat_big_m && res->numInliers() < config_.reseat_min_inliers;
        verdict = ok && !weak_reseat ? 3 : 2;
      }
    }
    entry.insert({{"regime_D", D}, {"agl", agl5}, {"relief", relief5}, {"imu_sig", imuSig()}, {"fix", double(verdict)},
                  {"dtilt", dtilt}, {"off", (C5 - C.head<2>()).norm()}, {"sig_xy", sig_xy}});
    if (weak_reseat) entry["weak_reseat"] = 1;
    if (verdict == 1 || verdict == 2) {
      res.reset();
      pose_only_reject = true;
    } else {
      pose_validated = true;
      kf.fix = Fix{R5, Cfix, sig_rot, sig_xy};
      regime_D_ = D;
      agl_hist_.emplace_back(kf.frame, agl5);
      while (agl_hist_.size() > 20) agl_hist_.pop_front();
      if (verdict == 3) {
        R = R5;
        C = Cfix;
      }
    }
  }
  if (!(res || pose_only_reject)) {
    log_.push_back(entry);
    if (optimize) windowBA();
    return;
  }
  std::vector<int> gi;
  if (!res) {
    for (Eigen::Index i = 0; i < n; ++i)
      if (anchor_ok[i]) gi.push_back(static_cast<int>(i));
  } else {
    // A RANSAC hypothesis below the fix threshold is not a validated pose: its consensus must also agree with
    // the tracked pose (Python checked_anchor_admission).
    const bool checked = config_.checked_anchor_admission && !pose_validated;
    for (size_t k = 0; k < good_rows.size(); ++k)
      if (res->inliers[k] && (!checked || anchor_ok[good_rows[k]])) gi.push_back(good_rows[k]);
  }
  entry["anchors"] = double(gi.size());
  entry["ransac_inliers"] = res ? double(res->numInliers()) : 0.0;
  log_.push_back(entry);
  std::set<LandmarkId> already(kf.obs_ids.begin(), kf.obs_ids.end());
  std::vector<int> fresh;
  for (int i : gi) {
    const Vec2 XY = XY_all.row(i), x = x_all.row(i);
    const LandmarkId j = queryAnchored(XY, config_.assoc_m);
    if (j < 0) {
      fresh.push_back(i);
      continue;
    }
    double depth;
    const Vec2 uv = projectPoint(K_, R, C, lms_[j].point(), &depth);
    if ((uv - x).norm() < config_.assoc_px && !already.count(j)) {     // same vertical line: re-observation
      kf.obs_ids.push_back(j);
      kf.obs_px.push_back(x);
      already.insert(j);
      // A delayed match may belong to an older keyframe than the landmark's
      // latest tracked observation. Preserve the newer tracking reference.
      if (kf_idx >= lms_[j].last_kf) {
        lms_[j].last_kf = kf_idx;
        lms_[j].last_px = x;
      }
      ++lms_[j].n_obs;
    }
  }
  std::shuffle(fresh.begin(), fresh.end(), rng_);
  if (static_cast<int>(fresh.size()) > config_.max_new_cells) fresh.resize(config_.max_new_cells);
  if (!fresh.empty()) {
    Points2 xn(fresh.size(), 2), XYn(fresh.size(), 2);
    for (size_t k = 0; k < fresh.size(); ++k) {
      xn.row(k) = x_all.row(fresh[k]);
      XYn.row(k) = XY_all.row(fresh[k]);
    }
    const auto dz = initHeights(R, C, xn, XYn);
    const bool dsm = Z_all.size() == x_all.rows() && Z_all.size() > 0;
    for (size_t k = 0; k < fresh.size(); ++k) {
      const LandmarkId id = addLandmark(XYn.row(k), dsm ? Z_all[fresh[k]] : C.z() + dz[k], kf_idx, xn.row(k), true);
      lms_[id].dsm = dsm;
      kf.obs_ids.push_back(id);
      kf.obs_px.push_back(xn.row(k));
    }
  }
  if (optimize) windowBA();
}

bool System::relocalize(const FrameInput& input, const ImagePtr& image, Mat3 R_pred, Vec3 C_pred,
                        const std::optional<Mat3>& attitude, FrameOutput& out) {
  (void)out;
  double pad = config_.reloc_pad_m;
  auto [agl_ref, tol] = aglRef(input.frame);
  if (good_) {
    const Vec3 Cg = processedPose(good_->first).second;
    const int64_t t_ns = std::llround(input.timestamp * 1e9);
    const double dt = (t_ns - good_t_ns_) * 1e-9;               // s since the last tracked frame
    if (const auto C_imu = imuPosition(t_ns)) {
      C_pred = *C_imu;
      pad = std::min(config_.reloc_pad_m + 0.5 * config_.imu_pred_accel_sigma * dt * dt, 150.0);
    } else {
      C_pred = Cg + vel_ * dt;
      pad = std::min(config_.reloc_pad_m + 0.3 * vel_.norm() * dt, 150.0);
    }
  }
  const double agl_val = agl_ref ? *agl_ref : agl(C_pred).value_or(50.0);
  if ((R_pred * Vec3::UnitZ()).z() > -0.5) {                   // prediction looks away from the ground
    R_pred = kfs_.back().R;
    C_pred = kfs_.back().C;
  }
  MatchRequest req;
  req.id = next_request_id_++;
  req.kind = MatchKind::Relocalization;
  req.frame = input.frame;
  req.R = R_pred;
  req.C = C_pred;
  req.agl = agl_val;
  req.pad_m = pad;
  MatchResult m = matchNow(req);
  undistortMatch(m);
  std::map<std::string, double> why{{"frame", double(input.frame)}, {"reloc_matches", double(m.x.rows())},
                                    {"reloc_pad", pad}};
  if (!m.ok || m.x.rows() == 0) {
    why["reloc_fail"] = 0;
    log_.push_back(why);
    return false;
  }
  auto res = ransac(m.x, m.XY, attitude, 1000);
  if (!res) {
    why["reloc_fail"] = 1;
    log_.push_back(why);
    return false;
  }
  const Points2 xi = selectRows(m.x, res->inliers), XYi = selectRows(m.XY, res->inliers);
  std::vector<double> dz(xi.rows()), near_z;
  for (Eigen::Index i = 0; i < xi.rows(); ++i) {
    dz[i] = triangulateHeight(Kinv_, res->R, Vec3(res->Cxy.x(), res->Cxy.y(), 0), xi.row(i), XYi.row(i));
    const LandmarkId j = queryAnchored(XYi.row(i), 3.0);
    if (j >= 0) near_z.push_back(lms_[j].Z);
  }
  const double agl_k = -median(dz);
  const double ground = near_z.size() >= 10 ? median(near_z) : C_pred.z() - agl_val;
  Vec3 C(res->Cxy.x(), res->Cxy.y(), ground + agl_k);
  if (config_.robust_recovery) C.z() = recoveryAltitude(res->R, res->Cxy, xi, XYi, C_pred.z(), agl_val);
  bool agl_ok = !agl_ref || std::abs(agl_k - *agl_ref) <= tol * *agl_ref;
  if (!agl_ok && config_.agl_gate_map)
    if (const auto a = lastAgl()) agl_ok = std::abs(agl_k - *a) <= config_.fix_agl_rel * *a;
  const bool bad = !C.allFinite() || !std::isfinite(agl_k) || agl_k <= 0 || res->numInliers() < 60 ||
                   (res->Cxy - C_pred.head<2>()).norm() > pad || !agl_ok;
  why.insert({{"reloc_inliers", double(res->numInliers())}, {"reloc_dxy", (res->Cxy - C_pred.head<2>()).norm()},
              {"reloc_agl", agl_k}, {"reloc_dz", C.z() - C_pred.z()}});
  if (bad) {
    why["reloc_fail"] = 2;
    log_.push_back(why);
    return false;
  }
  log_.push_back(why);
  agl_hist_.emplace_back(input.frame, agl_k);
  while (agl_hist_.size() > 20) agl_hist_.pop_front();
  const int kf_idx = makeKeyframe(input, image, res->R, C, {}, true, attitude);
  VecX Zi;                                                       // DSM heights of the inliers
  if (m.Z.size() == m.x.rows() && m.Z.size() > 0) {
    Zi.resize(xi.rows());
    for (Eigen::Index i = 0, k = 0; i < m.x.rows(); ++i)
      if (res->inliers[i]) Zi[k++] = m.Z[i];
  }
  integrateDop(kf_idx, xi, XYi, Zi);
  return true;
}

// ---------------------------------------------------------------- window BA

void System::windowBA() {
  if (background_ba_) {
    // In background-matching mode, the map-triggered solve follows inference.
    // Tracking continues meanwhile. Optimizing an unmatched startup keyframe
    // can otherwise change its geometry before its map control is available.
    if (match_submitter_ && !outstanding_.empty()) return;
    background_dirty_ = true;
    return;
  }
  ba_updated_landmarks_.clear();
  for (int ki = backend_kfs_; ki < static_cast<int>(kfs_.size()); ++ki) {
    if (ki == 0) {
      backend_->initialize(0, toSE3(kfs_[0].R, kfs_[0].C), Vec3::Zero(), config_.init_gyro_bias, Vec3::Zero());
    } else if (config_.inertial && backend_->hasFrame(ki - 1) && kfs_[ki].t_ns > kfs_[ki - 1].t_ns) {
      // IMU edge from the previous keyframe; the new keyframe's velocity propagated from its state
      const auto& s0 = backend_->frameState(ki - 1);
      const auto meas = preintegrate(kfs_[ki - 1].t_ns, kfs_[ki].t_ns, s0.bias_gyro, s0.bias_accel);
      basalt::PoseVelState<double> pred;
      meas.predictState(s0, backend_->config().gravity, pred);
      backend_->addFrame(ki, toSE3(kfs_[ki].R, kfs_[ki].C), true, pred.vel_w_i, s0.bias_gyro, s0.bias_accel);
      backend_->addImuMeasurement(ki - 1, ki, meas);
      while (!imu_buffer_.empty() && imu_buffer_.front().t_ns <= kfs_[ki].t_ns) imu_buffer_.pop_front();
    } else {
      backend_->addFrame(ki, toSE3(kfs_[ki].R, kfs_[ki].C), true);
    }
  }
  backend_kfs_ = static_cast<int>(kfs_.size());
  const std::vector<FrameId> window(backend_->keyframes().begin(), backend_->keyframes().end());

  std::map<FrameId, int> sent;
  for (FrameId ki : window) {
    Keyframe& kf = kfs_[ki];
    backend_->clearObservations(ki);
    int n_sent = 0;
    for (size_t i = 0; i < kf.obs_ids.size(); ++i) {
      Landmark& lm = lms_[kf.obs_ids[i]];
      if (!lm.alive) continue;
      if (lm.anchored) {
        if (!backend_->state().map_lms.count(lm.id))
          backend_->addMapLandmark(lm.id, lm.XY, Vec3(lm.dxy.x(), lm.dxy.y(), lm.Z),
                                   lm.dsm ? config_.dsm_sigma :
                                   (config_.ba_map_sigma > 0 ? config_.ba_map_sigma : config_.sig_dop),
                                   lm.dsm ? std::make_optional(std::make_pair(lm.Z, config_.dsm_sigma)) : std::nullopt);
        backend_->addMapObservation(lm.id, ki, kf.obs_px[i]);
        ++n_sent;
      } else if (lm.triangulated) {
        if (!backend_->state().free_lms.count(lm.id)) {
          const FrameId host = backend_->hasFrame(lm.src_kf) ? lm.src_kf : ki;
          backend_->addFreeLandmark(lm.id, host, lm.point());
        }
        backend_->addFreeObservation(lm.id, ki, kf.obs_px[i]);
        ++n_sent;
      }
    }
    sent[ki] = n_sent;
    if (kf.attitude && !config_.inertial) backend_->addTiltPrior(ki, kf.attitude->transpose() * Vec3::UnitZ(), imuSig());
    const bool fix = config_.dop_fix && config_.ba_pose_priors && kf.fix;
    const auto pos = std::find(window.begin(), window.end(), ki) - window.begin();
    const bool baro = config_.baro_sig > 0 && kf.altitude.has_value();
    const bool hold = !baro && config_.altitude_hold_m > 0 && window.front() != 0 &&
                      pos < std::min<long>(config_.altitude_hold_kfs, static_cast<long>(window.size()) - 1);
    if (fix || hold || baro) {                                 // one pose prior per frame: merge fix, hold, baro
      const double inf = std::numeric_limits<double>::infinity();
      Mat3 R_ref = fix ? kf.fix->R : kf.R;
      Vec3 C_ref = fix ? kf.fix->C : kf.C;
      Vec3 sig_pos = fix ? Vec3::Constant(kf.fix->sig_xy) : Vec3::Constant(inf);
      if (baro) {                                              // the fix altitude is the SLAM's own: replace it
        C_ref.z() = *kf.altitude;
        sig_pos.z() = config_.baro_sig;
      } else if (hold) {
        C_ref.z() = kf.C.z();
        sig_pos.z() = std::min(sig_pos.z(), config_.altitude_hold_m);
      }
      backend_->addPosePrior(ki, toSE3(R_ref, C_ref), fix ? kf.fix->sig_rot_deg : inf, sig_pos);
    }
  }
  const auto stats = backend_->optimize();
  backend_->filterOutliers();

  std::map<LandmarkId, int> cnt;
  for (FrameId ki : window) {
    Keyframe& kf = kfs_[ki];
    const SE3 T = backend_->pose(ki);
    kf.R = T.so3().matrix();
    kf.C = T.translation();
    kf.pose_supported = true;
    std::set<LandmarkId> retained;
    for (const auto& [id, lm] : backend_->state().map_lms)
      if (lm.obs.count(ki)) retained.insert(id);
    for (const auto& [id, lm] : backend_->state().free_lms)
      if (lm.obs.count(ki)) retained.insert(id);
    for (LandmarkId id : retained) ++cnt[id];
    if (static_cast<int>(retained.size()) < sent[ki]) {           // observations rejected by the back-end
      std::vector<LandmarkId> ids;
      std::vector<Vec2> pxs;
      for (size_t i = 0; i < kf.obs_ids.size(); ++i) {
        const Landmark& lm = lms_[kf.obs_ids[i]];
        const bool was_sent = lm.alive && (lm.anchored || lm.triangulated);
        if (!was_sent || retained.count(lm.id)) {
          ids.push_back(kf.obs_ids[i]);
          pxs.push_back(kf.obs_px[i]);
        }
      }
      kf.obs_ids = std::move(ids);
      kf.obs_px = std::move(pxs);
    }
  }
  for (const auto& [id, c] : cnt) {
    Landmark& lm = lms_[id];
    if (lm.anchored) {
      const Vec3 s = backend_->state().map_lms.at(id).state;
      lm.dxy = s.head<2>();
      lm.Z = s.z();
    }
    lm.n_obs = std::max(lm.n_obs, c);
    lm.refined = true;
    ba_updated_landmarks_.insert(id);
  }
  copyFreeLandmarksFromBackend();
  std::map<std::string, double> entry{{"ba", 1}, {"ba_iterations", double(stats.iterations)},
                                      {"ba_cost0", stats.initial_cost}, {"ba_cost", stats.final_cost},
                                      {"ba_window", double(window.size())}};
  if (config_.inertial) {
    const auto& st = backend_->frameState(window.back());
    for (int i = 0; i < 3; ++i) {
      entry["bias_g" + std::to_string(i)] = st.bias_gyro[i];
      entry["bias_a" + std::to_string(i)] = st.bias_accel[i];
      entry["vel" + std::to_string(i)] = st.vel_w_i[i];
    }
    entry["frame"] = double(kfs_[window.back()].frame);
  }
  backend_->marginalize();
  log_.push_back(std::move(entry));
}

void System::copyFreeLandmarksFromBackend() {
  for (const auto& [id, lm] : backend_->state().free_lms) {
    const Vec3 P = backend_->freePointWorld(id);
    if (lm.inv_dist == 0. && lm.direction.allFinite()) {
      // Inverse-distance optimization permits a bearing at infinity (rho=0).
      // It has no finite Euclidean position for front-end projection or PnP.
      // Retire this track while retaining its last finite position as history.
      // The backend can keep its bearing constraint until marginalization.
      lms_[id].alive = false;
      lms_[id].metric = false;
      lms_[id].triangulated = false;
      ba_updated_landmarks_.insert(id);
      continue;
    }
    if (!P.allFinite()) throw std::runtime_error("Nonfinite optimized free landmark");
    lms_[id].dxy = P.head<2>() - lms_[id].XY;
    lms_[id].Z = P.z();
    ba_updated_landmarks_.insert(id);
  }
}

// ---------------------------------------------------------------- background optimization

void System::setMatchSubmitter(std::function<void(const MatchRequest&)> submitter) {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (kfs_.empty() || async_ || match_submitter_ || !submitter)
    throw std::runtime_error("Background matching requires an initialized synchronous frame consumer");
  match_submitter_ = std::move(submitter);
}

void System::finishBackgroundMatching() {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (!match_submitter_) throw std::runtime_error("Background matching was not started");
  pollBackgroundBA(true);
  pollMatches(true);
  if (!outstanding_.empty()) throw std::runtime_error("Background matcher did not return every submitted request");
}

void System::startBackgroundBA() {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (kfs_.empty() || background_ba_) throw std::runtime_error("Background BA requires one initialized system");
  if (config_.dop_latency_frames != 0)
    throw std::runtime_error("Background BA requires immediate integration of blocking matches");
  background_ba_ = true;
}

int64_t System::backgroundRevision() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return background_revision_;
}

void System::launchBackgroundBA() {
  if (!background_ba_ || !background_dirty_ || background_job_.valid()) return;
  auto snapshot = std::make_unique<System>(K_, width_, height_, config_);
  snapshot->backend_ = std::make_unique<Backend>(*backend_);
  snapshot->backend_kfs_ = backend_kfs_;
  snapshot->kfs_ = kfs_;
  snapshot->lms_ = lms_;
  snapshot->imu_buffer_ = imu_buffer_;
  snapshot->regime_D_ = regime_D_;
  background_observations_.clear();
  for (const auto& kf : kfs_) background_observations_.push_back(kf.obs_ids);
  background_dirty_ = false;
  background_started_ = Clock::now();
  log_.push_back({{"background_submit", 1}, {"frame", double(last_frame_)},
                  {"snapshot_kfs", double(kfs_.size())}, {"snapshot_lms", double(lms_.size())}});
  background_job_ = std::async(std::launch::async, [s = std::move(snapshot)]() mutable {
    // No live estimator state is accessed by this worker. Backend and all
    // mutable geometry are value copies, including the marginalization prior.
    const auto start = Clock::now();
    s->windowBA();
    s->log_.push_back({{"background_solve_ms", msSince(start)}});
    return std::move(s);
  });
}

void System::pollBackgroundBA(bool wait) {
  if (!background_job_.valid()) return;
  if (!wait && background_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  auto s = background_job_.get();  // Propagate worker errors to the caller.
  const size_t n = s->kfs_.size();
  if (!n || n > kfs_.size() || s->lms_.size() > lms_.size())
    throw std::runtime_error("Background BA snapshot no longer matches live state");
  for (const auto& kf : s->kfs_)
    if (!kf.R.allFinite() || !kf.C.allFinite()) throw std::runtime_error("Nonfinite background pose");
  for (LandmarkId id : s->ba_updated_landmarks_)
    if (!s->lms_.at(id).point().allFinite()) throw std::runtime_error("Nonfinite background landmark");

  // Keep each newer pose relative to the last keyframe in the snapshot.
  // Older non-keyframes already follow their own reference keyframe through
  // TrajEntry. Their original, causal outputs are never overwritten.
  // Keep every correction on SO(3). Repeated matrix products and transposes
  // can amplify a tiny orthogonality error when the live reference is reused
  // by successive delayed commits.
  const auto rotation = [](const Mat3& r) {
    return Eigen::Quaterniond(r).normalized().toRotationMatrix();
  };
  const Mat3 dR = rotation(s->kfs_.back().R * kfs_[n - 1].R.transpose());
  const Vec3 dt = s->kfs_.back().C - dR * kfs_[n - 1].C;
  std::vector<Mat3> rotations(kfs_.size(), dR);
  std::vector<Vec3> translations(kfs_.size(), dt);
  for (size_t k = 0; k < n; ++k) {
    rotations[k] = rotation(s->kfs_[k].R * kfs_[k].R.transpose());
    translations[k] = s->kfs_[k].C - rotations[k] * kfs_[k].C;
    kfs_[k].R = rotation(s->kfs_[k].R);
    kfs_[k].C = s->kfs_[k].C;
    kfs_[k].pose_supported = s->kfs_[k].pose_supported;
    const std::set<LandmarkId> before(background_observations_[k].begin(), background_observations_[k].end());
    const std::set<LandmarkId> kept(s->kfs_[k].obs_ids.begin(), s->kfs_[k].obs_ids.end());
    std::vector<LandmarkId> ids;
    std::vector<Vec2> pixels;
    for (size_t j = 0; j < kfs_[k].obs_ids.size(); ++j) {
      const auto id = kfs_[k].obs_ids[j];
      // Remove only outliers tested by this snapshot. Preserve observations
      // added by matching while the worker was optimizing.
      if (!before.count(id) || kept.count(id)) {
        ids.push_back(id);
        pixels.push_back(kfs_[k].obs_px[j]);
      }
    }
    kfs_[k].obs_ids = std::move(ids);
    kfs_[k].obs_px = std::move(pixels);
  }
  for (size_t k = n; k < kfs_.size(); ++k) {
    kfs_[k].R = rotation(dR * kfs_[k].R);
    kfs_[k].C = dR * kfs_[k].C + dt;
  }
  for (auto& lm : lms_) {
    if (s->ba_updated_landmarks_.count(lm.id)) {
      const auto& optimized = s->lms_[lm.id];
      lm.dxy = optimized.dxy;
      lm.Z = optimized.Z;
      lm.alive = lm.alive && optimized.alive;
      lm.metric = optimized.metric;
      lm.triangulated = optimized.triangulated;
      lm.refined = true;
      lm.n_obs = std::max(lm.n_obs, optimized.n_obs);
    } else if (!lm.anchored) {
      const Mat3& r = lm.src_kf >= 0 ? rotations.at(lm.src_kf) : dR;
      const Vec3& t = lm.src_kf >= 0 ? translations.at(lm.src_kf) : dt;
      const Vec3 p = r * lm.point() + t;
      lm.dxy = p.head<2>() - lm.XY;
      lm.Z = p.z();
    }
    if (lm.pending_image) {
      lm.pending_R = rotation(dR * lm.pending_R);
      lm.pending_C = dR * lm.pending_C + dt;
    }
  }
  vel_ = dR * vel_;
  omega_ = dR * omega_;
  for (auto& step : steps_) {
    step.first = dR * step.first;
    step.second = dR * step.second;
  }
  backend_ = std::move(s->backend_);
  backend_kfs_ = s->backend_kfs_;
  // Keep all samples needed by keyframes created after the snapshot.
  while (!imu_buffer_.empty() && imu_buffer_.front().t_ns <= kfs_[backend_kfs_ - 1].t_ns)
    imu_buffer_.pop_front();
  ++background_revision_;
  for (auto entry : s->log_) {
    entry["background_revision"] = double(background_revision_);
    log_.push_back(std::move(entry));
  }
  log_.push_back({{"background_commit", 1}, {"background_revision", double(background_revision_)},
                  {"frame", double(last_frame_)}, {"snapshot_frame", double(s->kfs_.back().frame)},
                  {"elapsed_ms", msSince(background_started_)}, {"newer_keyframes", double(kfs_.size() - n)}});
}

void System::finishBackgroundBA() {
  std::lock_guard<std::mutex> lock(state_mutex_);
  while (background_job_.valid() || background_dirty_) {
    pollBackgroundBA(true);
    launchBackgroundBA();
  }
}

// ---------------------------------------------------------------- async mode

void System::startAsync(size_t frame_queue_size) {
  frame_queue_size_ = std::max<size_t>(frame_queue_size, 1);
  async_ = true;
  stop_ = finishing_ = false;
  worker_ = std::thread([this] { workerLoop(); });
}

bool System::pushFrame(FrameInput input) {
  bool dropped = false;
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    if (frames_.size() >= frame_queue_size_) {
      // the IMU samples of a dropped frame belong to the next one
      std::vector<basalt::ImuData<double>> imu = std::move(frames_.front().imu);
      frames_.pop_front();
      FrameInput& next = frames_.empty() ? input : frames_.front();
      imu.insert(imu.end(), next.imu.begin(), next.imu.end());
      next.imu = std::move(imu);
      dropped = true;
      ++dropped_frames_;
    }
    frames_.push_back(std::move(input));
  }
  frames_cv_.notify_all();
  return !dropped;
}

void System::workerLoop() {
  while (true) {
    FrameInput input;
    {
      std::unique_lock<std::mutex> lock(queue_mutex_);
      frames_cv_.wait(lock, [&] { return stop_ || finishing_ || !frames_.empty(); });
      if (stop_ || (finishing_ && frames_.empty())) break;
      input = std::move(frames_.front());
      frames_.pop_front();
    }
    FrameOutput out;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      out = processLocked(input);
    }
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      outputs_.push_back(std::move(out));
    }
    outputs_cv_.notify_all();
  }
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    stop_ = true;
  }
  outputs_cv_.notify_all();
  requests_cv_.notify_all();
}

std::optional<FrameOutput> System::popOutput(double timeout_s) {
  std::unique_lock<std::mutex> lock(queue_mutex_);
  outputs_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s), [&] { return stop_ || !outputs_.empty(); });
  if (outputs_.empty()) return std::nullopt;
  FrameOutput out = std::move(outputs_.front());
  outputs_.pop_front();
  return out;
}

std::optional<MatchRequest> System::nextRequest(double timeout_s) {
  std::unique_lock<std::mutex> lock(queue_mutex_);
  requests_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s), [&] { return stop_ || !requests_.empty(); });
  if (requests_.empty()) return std::nullopt;
  MatchRequest out = requests_.front();
  requests_.pop_front();
  return out;
}

void System::addResult(MatchResult result) {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    results_.push_back(std::move(result));
  }
  results_cv_.notify_all();
}

void System::finishAsync() {
  {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    finishing_ = true;
  }
  frames_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  async_ = false;
}

// ---------------------------------------------------------------- accessors

std::vector<std::tuple<int64_t, Mat3, Vec3>> System::keyframePoses() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  std::vector<std::tuple<int64_t, Mat3, Vec3>> out;
  for (const Keyframe& kf : kfs_) out.emplace_back(kf.frame, kf.R, kf.C);
  return out;
}

std::vector<FramePose> System::framePoses() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  std::vector<FramePose> out;
  out.reserve(traj_.size());
  for (const auto& [f, e] : traj_) {
    const auto [R, C] = framePose(f);
    out.push_back({f, kfs_[e.kf].frame, e.R_causal, e.C_causal, R, C});
  }
  return out;
}

std::pair<Mat3, Vec3> System::framePose(int64_t frame) const {
  const TrajEntry& e = traj_.at(frame);
  const Keyframe& kf = kfs_[e.kf];
  return {kf.R * e.R_rel, kf.C + kf.R * e.C_rel};
}

// Off (follow_keyframe_updates), the front end keeps the two views it had with absolute poses: the prediction
// starts from keyframes at their window estimate and from other frames as processed (trackingPose), the previous
// frame's rotation for the flow and the motion model's last tracked pose stay as processed (processedPose).
std::pair<Mat3, Vec3> System::trackingPose(int64_t frame) const {
  const TrajEntry& e = traj_.at(frame);
  if (background_ba_ || config_.follow_keyframe_updates || kfs_[e.kf].frame == frame) return framePose(frame);
  return {e.R_causal, e.C_causal};                               // set in finish() before any later frame reads it
}

std::pair<Mat3, Vec3> System::processedPose(int64_t frame) const {
  if (background_ba_ || config_.follow_keyframe_updates) return framePose(frame);
  const TrajEntry& e = traj_.at(frame);
  return {e.R_causal, e.C_causal};
}

void System::setFramePose(int64_t frame, const Mat3& R, const Vec3& C, int kf) {
  TrajEntry& e = traj_[frame];                                   // keeps the causal pose
  const Keyframe& k = kfs_[kf];
  e.kf = kf;
  if (k.frame == frame) {                                        // exact: R^T R would carry R's non-orthogonality
    e.R_rel.setIdentity();                                       // twice, doubling it at every keyframe
    e.C_rel.setZero();
    return;
  }
  e.R_rel = Eigen::Quaterniond(k.R.transpose() * R).normalized().toRotationMatrix();
  e.C_rel = k.R.transpose() * (C - k.C);
}

std::vector<int> System::windowKeyframes() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return std::vector<int>(backend_->keyframes().begin(), backend_->keyframes().end());
}

std::vector<Landmark> System::landmarks(const std::vector<LandmarkId>& ids) const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  std::vector<Landmark> out;
  out.reserve(ids.size());
  for (LandmarkId id : ids) {
    Landmark lm = lms_.at(id);
    lm.pending_image.reset();
    out.push_back(std::move(lm));
  }
  return out;
}

std::vector<LandmarkId> System::activeLandmarks() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  std::set<LandmarkId> ids;
  for (int k : std::vector<int>(backend_->keyframes().begin(), backend_->keyframes().end()))
    for (LandmarkId id : kfs_[k].obs_ids)
      if (lms_[id].alive) ids.insert(id);
  return std::vector<LandmarkId>(ids.begin(), ids.end());
}

cv::Mat System::keyframeImage(int idx) const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  if (idx < 0 || idx >= static_cast<int>(kfs_.size()) || !kfs_[idx].image) return cv::Mat();
  return kfs_[idx].image->gray.clone();
}

std::vector<TrackObs> System::keyframeTracks(int idx) const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  std::vector<TrackObs> out;
  if (idx < 0 || idx >= static_cast<int>(kfs_.size())) return out;
  const Keyframe& kf = kfs_[idx];
  for (size_t i = 0; i < kf.obs_ids.size(); ++i)
    out.push_back({kf.obs_ids[i], distort(kf.obs_px[i]), lms_[kf.obs_ids[i]].anchored});
  return out;
}

int System::numKeyframes() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return static_cast<int>(kfs_.size());
}

int64_t System::numLandmarks() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return static_cast<int64_t>(lms_.size());
}

std::vector<std::map<std::string, double>> System::log() const {
  std::lock_guard<std::mutex> lock(state_mutex_);
  return log_;
}

}  // namespace orthoslam
