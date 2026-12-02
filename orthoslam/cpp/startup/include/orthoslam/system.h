// Starts with local VIO, then aligns the sliding window to the map.
#pragma once

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include <basalt/camera/pinhole_radtan8_camera.hpp>

#include "orthoslam/backend.h"
#include "orthoslam/ortho.h"
#include "orthoslam/tracker.h"

namespace orthoslam {

enum class TrackReference { Anchored, FrameToFrame, FrameToFrameKfRefine };
enum class KeyframePolicy { MapTracks, Vins };

struct SystemConfig {
  // camera: rad-tan distortion (k1, k2, p1, p2) of the full-resolution image with the K passed to System. The
  // tracker works on the raw (distorted) images; every stored pixel (tracks, keyframe observations, DOP matches
  // after ingestion) is an ideal pinhole pixel of K, so motion-only, the window BA and the DOP solvers see
  // undistorted measurements. Zero: plain pinhole.
  Vec4 distortion = Vec4::Zero();

  // Feature tracking
  double scale = 0.5;                       // tracking resolution
  FlowConfig flow;
  int active_kfs = 6;                       // landmarks seen in the last N keyframes are tracked
  int anchor_track_kfs = 12;                // track from the first observation if this recent
  double tex_rel = 0.5;
  double zncc_min = 0.95;
  double gate_px = 40;                      // full-resolution px from the predicted position
  bool prewarp = true;                      // affine start from the ground-plane homography
  TrackReference map_reference = TrackReference::Anchored;
  TrackReference free_reference = TrackReference::Anchored;

  // keyframes
  KeyframePolicy kf_policy = KeyframePolicy::MapTracks;
  int kf_min_map_tracks = 200;              // keyframe when fewer map-referenced tracks remain
  int kf_max_frames = 20;                   // ... or after this many processed frames
  double kf_baseline_ratio = 0.0;           // ... or once the distance from the last keyframe exceeds this
                                            // fraction of the height above ground (0 = off)
  int kf_min_frames = 3;                    // ... but not sooner (DOP results arrive with latency)
  double vins_px_460 = 10;                  // Vins policy
  int kf_min_tracked = 120;                 // Vins policy

  // free tracks
  bool free_tracks = true;
  bool detect_every_frame = false;          // else only at keyframes
  int free_max_new = 150;                   // per detection
  DetectConfig detect;
  double free_triangulation_ratio = 0.03;   // keyframe baseline / depth to triangulate

  // DOP matches
  int max_new_cells = 300;
  double assoc_m = 0.75;
  double assoc_px = 6.0;
  double sig_dop = 1.0;
  bool dop_fix = true;                      // single-frame DOP pose as a pose prior
  double fix_c = 0.1;
  double fix_sig_match = 1.0;
  int fix_min_inliers = 150;
  double fix_agl_rel = 0.3;
  double fix_tilt_deg = 3.0;
  int reseat_min_inliers = 0;               // a reseat larger than reseat_big_m needs this many RANSAC inliers; 0 = off
  double reseat_big_m = 10.0;
  double reseat_confirm_rel = 0.5;          // reseat confirmation tolerance max(2 m, 3 sig_xy, rel * |offset|) between
                                            // consecutive fixes; 0 = no offset-relative slack
  bool checked_anchor_admission = true;     // without a validated fix, anchors must agree with the tracked pose
                                            // (< 8 px ortho-epipolar residual)
  bool agl_gate_map = true;                 // AGL gate also passes when the AGL agrees with the map under the
                                            // keyframe
  bool grav_single = true;
  bool robust_recovery = true;
  double dop_pad_m = 10.0;
  // Weighted keyframe / relocalization DOP pose (optional, off by default; used only when the match carries weights,
  // MatchResult::w). RANSAC and everything after it (fix checks, anchors) use the dop_weight_keep share of the matches
  // with the largest weight, as without weights; the single-frame pose is then refined over all gated matches with
  // refineOrthoWeighted (dop_weight_rounds x re-selection at dop_weight_thr_px). That refinement has no tilt prior:
  // meant for runs without an attitude input.
  bool dop_refine_weighted = false;
  double dop_weight_keep = 0.25;
  double dop_weight_thr_px = 4.0;
  int dop_weight_rounds = 3;
  // DSM reference (matches carry DSM heights, MatchResult::Z): a new cell is created at its DSM point and held fixed
  // in the window by priors with this sigma on its XY correction and its height (m).
  double dsm_sigma = 1e-3;

  // motion
  double sig_px = 1.0;
  double huber_px = 2.0;
  double max_step_m = 3.0;
  int reloc_min = 30;
  double reloc_pad_m = 40.0;
  double gyro_noise_deg = 0.05;             // simulated gyro increment noise

  // attitude (tilt) prior
  double imu_sig_deg = 0.3;
  bool imu_adaptive = true;
  double imu_D0 = 8.0;                      // [imu_D0]
  double imu_sig_min = 0.02;

  // back-end
  BackendConfig backend;
  double reject_px = 2.0;
  bool ba_pose_priors = true;
  // Hold the heights of the oldest keyframes at their current estimates.
  double altitude_hold_m = 0.0;             // Prior standard deviation in meters. Zero disables it.
  int altitude_hold_kfs = 2;
  // Barometer: every window keyframe with a measured altitude gets an altitude prior with this sigma (m, 0 = off);
  // replaces the altitude hold
  double baro_sig = 0.0;

  // inertial: visual-inertial window from the recorded IMU (BackendConfig::inertial and its noise settings);
  // the gyro predicts each frame's rotation, the window's own estimate replaces an external attitude in
  // motion-only tracking and the single-frame DOP solvers (with this sigma), and there are no tilt priors
  bool inertial = false;
  double inertial_attitude_sigma_deg = 0.1;
  // inertial: the IMU carries the position where the camera cannot. Frames more than imu_bridge_s after the
  // previous one (camera gaps), frames whose tracking failed and frames while lost predict their position by
  // propagating the newest window keyframe (pose, velocity, biases) with the buffered IMU. Relocalization then
  // searches around that prediction and accepts fixes within reloc_pad_m + imu_pred_accel_sigma * t^2 / 2
  // (t: time since the last tracked frame).
  double imu_bridge_s = 0.5;
  double imu_pred_accel_sigma = 0.2;        // m/s^2
  // inertial: visual-inertial fallback. While lost (fewer than reloc_min tracks) and the DOP relocalization fails,
  // the window keeps running on the IMU and the remaining tracks: a keyframe every kf_min_frames frames at the
  // IMU-propagated pose (no keyframe DOP match: the relocalization matches every lost frame) and new free points in
  // every frame. Off: the lost state only relocalizes and the IMU dead-reckons from the frozen window.
  bool lost_vio = true;
  // Front end: predict from the current estimate of the previous frames (their reference keyframe's latest pose
  // composed with the relative pose). Off: a non-keyframe keeps the pose it was processed with, only keyframes follow
  // the window.
  bool follow_keyframe_updates = false;
  // Local relocalization: with fewer than local_reloc_min tracks the frame is tracked again from position hypotheses
  // on a horizontal grid around the prediction (IMU, else motion model), plus the motion-model alternatives. Each
  // hypothesis is scored by tracking local_reloc_score_lms of the active metric landmarks (cells, triangulated free
  // points: an untriangulated point's predicted shift depends on its unknown depth); the best one is tracked in full.
  // Grid radius: local_reloc_radius_m + imu_pred_accel_sigma * t^2 / 2 (t: since the newest window keyframe), at
  // most local_reloc_max_m; spacing local_reloc_spacing * gate_px on the ground, at most local_reloc_grid
  // hypotheses per axis. 0 = off (only the alternatives, below reloc_min).
  int local_reloc_min = 100;
  int local_reloc_min_score = 10;           // tracks of the scoring subset a winning hypothesis needs
  double local_reloc_radius_m = 1.0;
  double local_reloc_max_m = 10.0;
  double local_reloc_spacing = 0.75;
  int local_reloc_grid = 7;
  int local_reloc_score_lms = 200;
  // Recovery: while the previous frame had fewer than max(reloc_min, local_reloc_min) tracks, free points without a
  // triangulated depth are tracked frame to frame with the patch flow from their gyro-rotated previous position,
  // which does not depend on their (unknown) depth: recovery_flow_levels pyramid levels, forward-backward distance
  // recovery_fb_px (tracking resolution), the free-track ZNCC minimum and no gate around a predicted position.
  bool recovery_flow = true;
  int recovery_flow_levels = 5;
  double recovery_fb_px = 1.0;
  // free tracks: own ZNCC minimum and forward-backward distance (px^2 at tracking resolution); negative = as map tracks
  double zncc_min_free = -1;
  double free_fb_dist2 = -1;
  Vec3 init_gyro_bias = Vec3::Zero();       // e.g. the IMU mean before the sequence

  // synchronous mode: a keyframe's DOP result is integrated this many
  // processed frames after the request
  int dop_latency_frames = 2;
  uint64_t seed = 0;

  // Accept map alignment once enough recent keyframes agree on yaw and XY.
  // Heights remain relative to the first frame.
  double boot_s = 1.0;                      // track this long before solving the initial velocity
  double boot_max_s = 4.0;                  // ... and give up (zero velocity) after this long
  int boot_min_eqs = 40;                    // coplanarity equations (features) the velocity solve needs
  int init_min_inliers = 150;               // RANSAC inliers of a candidate
  double init_min_inlier_ratio = 0.0;       // ... and its share of the matches
  int init_confirm = 1;                     // agreeing earlier candidates; 0 = accept the first candidate
  int init_window = 4;                      // candidates considered for agreement
  double init_agree_m = 5.0;
  double init_agree_deg = 5.0;
  double init_vel_sigma_boot = 1.0;         // m/s, first-keyframe velocity prior after the bootstrap solve

  // Add an external tilt prior at each keyframe in the inertial window.
  bool inertial_tilt_prior = false;

  // A relocalization is accepted when an earlier
  // relocalization candidate within reloc_consensus_frames processed frames re-found the same place (XY within
  // reloc_consensus_tol_m plus the IMU-predicted displacement uncertainty), or when the single frame has overwhelming
  // support (inliers >= reloc_strong_fraction of the matches).
  bool reloc_consensus = false;
  int reloc_consensus_frames = 5;
  double reloc_consensus_tol_m = 3.0;
  double reloc_strong_fraction = 0.4;
  int reloc_min_inliers = 60;

  // Anchors from a rejected DOP fix (matches within 8 px of the tracked pose) need this share of the matches as well
  // as 20 in absolute terms. A zero share disables the relative requirement.
  double reject_anchor_min_share = 0.0;
};

struct FrameInput {
  int64_t frame = 0;                        // source frame index
  double timestamp = 0;                     // s
  cv::Mat gray;                             // tracking resolution, CV_8U
  std::optional<Mat3> attitude;             // measured camera-to-world rotation (tilt prior)
  std::optional<Mat3> gyro_attitude;        // integrated gyro attitude (only increments are used)
  std::optional<double> altitude;           // barometric altitude relative to the first frame (m)
  std::vector<basalt::ImuData<double>> imu;  // IMU samples since the previous frame, body (camera) frame,
                                            // t_ns on the clock of `timestamp`
};

enum class MatchKind { Init, Keyframe, Relocalization };

struct MatchRequest {
  int64_t id = -1;
  MatchKind kind = MatchKind::Keyframe;
  int64_t frame = 0;                        // image to match
  Mat3 R;                                   // estimated pose for the crop
  Vec3 C;
  double agl = 50;                          // height above ground for the crop
  double pad_m = 10;
};

struct MatchResult {
  int64_t id = -1;
  bool ok = false;
  Points2 x;                                // full-resolution raw image pixels (undistorted on ingestion)
  Points2 XY;                               // DOP metric coordinates
  VecX Z;                                   // optional (--dsm): DSM height of each XY in the system's vertical datum
                                            // (first camera altitude = 0); empty: heights are triangulated
  VecX w;                                   // optional (dop_refine_weighted): one positive weight per match (e.g.
                                            // RoMa precision trace^2 / mean); empty: unweighted
};

using Matcher = std::function<MatchResult(const MatchRequest&)>;

struct TrackObs {
  LandmarkId id;
  Vec2 px;                                  // full resolution, raw image
  bool anchored;
};

struct FrameOutput {
  int64_t frame = 0;
  Mat3 R = Mat3::Identity();
  Vec3 C = Vec3::Zero();
  bool keyframe = false;
  bool relocalized = false;                 // relocalization attempted
  bool reloc_ok = false;
  bool pose_supported = false;
  bool map_aligned = true;                  // prior-free start: false until the first accepted DOP alignment
  int n_tracked = 0;
  int n_map_tracked = 0;
  int n_free_tracked = 0;
  int num_keyframes = 0;
  int64_t num_landmarks = 0;
  std::vector<TrackObs> tracks;             // this frame's tracks
  std::map<std::string, double> timing_ms;
};

// Pose of a processed frame: causal = as output when the frame was processed; current = its reference keyframe's
// latest estimate composed with the frame's pose relative to it (final once that keyframe is marginalized).
struct FramePose {
  int64_t frame = 0;
  int64_t kf_frame = 0;                     // reference keyframe: the newest one when processed, itself for a keyframe
  Mat3 R_causal = Mat3::Identity();
  Vec3 C_causal = Vec3::Zero();
  Mat3 R = Mat3::Identity();
  Vec3 C = Vec3::Zero();
};

struct Fix {
  Mat3 R;
  Vec3 C;
  double sig_rot_deg;
  double sig_xy;
};

struct Keyframe {
  int idx = 0;
  int64_t frame = 0;
  int64_t t_ns = 0;
  Mat3 R;
  Vec3 C;
  ImagePtr image;                           // released once no longer a tracking reference
  std::vector<LandmarkId> obs_ids;
  std::vector<Vec2> obs_px;                 // full resolution, ideal pinhole
  std::optional<Fix> fix;
  std::optional<Mat3> attitude;
  std::optional<double> altitude;           // barometer
  bool attitude_measured = false;           // attitude from FrameInput (not the window's own prediction)
  bool pose_supported = true;
};

struct Landmark {
  LandmarkId id = -1;
  bool anchored = false;                    // DOP cell (vertical line) or free point
  bool alive = true;
  bool metric = false;                      // usable for motion-only (anchored, initializer, triangulated free)
  bool triangulated = false;                // free point in the back-end
  bool refined = false;
  bool dsm = false;                         // 3D position from the DSM, fixed in the window
  Vec2 XY = Vec2::Zero();                   // DOP cell centre (free: initial XY)
  Vec2 dxy = Vec2::Zero();
  double Z = 0;
  int src_kf = -1;                          // first observing keyframe
  Vec2 src_px = Vec2::Zero();
  int last_kf = -1;
  Vec2 last_px = Vec2::Zero();
  int n_obs = 0;
  // free tracks detected in a non-keyframe: reference until a keyframe sees them
  ImagePtr pending_image;
  Vec2 pending_px = Vec2::Zero();
  Mat3 pending_R = Mat3::Identity();
  Vec3 pending_C = Vec3::Zero();

  Vec3 point() const { return Vec3(XY.x() + dxy.x(), XY.y() + dxy.y(), Z); }
};

class System {
 public:
  System(const Mat3& K, int width, int height, const SystemConfig& config);
  ~System();

  // First frame: the DOP match of the initial crop gives pose and cells.
  // The vertical datum is the first camera altitude (0).
  // With a supplied pose, keep the initial matches that agree with it.
  bool initialize(const FrameInput& input, const MatchResult& match,
                  const std::optional<std::pair<Mat3, Vec2>>& pose = std::nullopt);
  // Prior-free start (inertial only): the first keyframe at the origin of a local frame, rotation from the measured
  // vertical (input.attitude) with an arbitrary heading, no map cells. See SystemConfig.boot_s / init_*.
  bool initializeVio(const FrameInput& input);
  bool mapAligned() const;
  // Frame processed when the alignment was accepted (-1 before), the keyframe whose match was accepted, and the
  // alignment map <- local (rotation about the vertical, translation).
  int64_t alignFrame() const;
  int64_t alignKeyframeFrame() const;
  std::pair<Mat3, Vec3> alignment() const;

  // Synchronous mode: matches are computed by `matcher` when requested.
  void setMatcher(Matcher matcher) { matcher_ = std::move(matcher); }
  FrameOutput process(const FrameInput& input);

  // Asynchronous (live replay) mode: frames are queued and processed in a
  // worker thread; DOP requests are served from nextRequest/addResult.
  void startAsync(size_t frame_queue_size);
  bool pushFrame(FrameInput input);          // false if a queued frame was dropped
  std::optional<FrameOutput> popOutput(double timeout_s);
  std::optional<MatchRequest> nextRequest(double timeout_s);
  void addResult(MatchResult result);
  void finishAsync();                        // processes the queued frames, then stops
  int64_t droppedFrames() const { return dropped_frames_; }
  bool asyncRunning() const { return worker_.joinable(); }

  // State for evaluation and visualization (thread-safe).
  std::vector<std::tuple<int64_t, Mat3, Vec3>> keyframePoses() const;
  std::vector<FramePose> framePoses() const;   // every processed frame, causal and current pose
  std::vector<int> windowKeyframes() const;
  std::vector<Landmark> landmarks(const std::vector<LandmarkId>& ids) const;
  std::vector<LandmarkId> activeLandmarks() const;
  cv::Mat keyframeImage(int idx) const;
  std::vector<TrackObs> keyframeTracks(int idx) const;
  int numKeyframes() const;
  int64_t numLandmarks() const;
  std::vector<std::map<std::string, double>> log() const;
  double z0() const { return 0.0; }
  const SystemConfig& config() const { return config_; }

 private:
  struct Track {
    LandmarkId id;
    Vec2 px;                                // full resolution, ideal pinhole
  };
  struct PendingMatch {
    MatchRequest request;
    MatchResult result;
    int64_t ready_count = 0;                // processed-frame counter at which to integrate
  };

  FrameOutput processLocked(const FrameInput& input);
  void pollMatches(bool wait_all);
  void requestKeyframeMatch(int kf_idx);
  MatchResult matchNow(const MatchRequest& request);

  std::pair<Mat3, Vec3> predict(const FrameInput& input) const;
  // max_lms > 0: only metric landmarks, every k-th (at most max_lms), not logged (hypothesis scoring).
  std::vector<Track> track(const FrameInput& input, const ImagePtr& image, const Mat3& R_pred, const Vec3& C_pred,
                           int max_lms = 0);
  // Local relocalization / velocity alternatives: the prediction with the most tracks (C_pred, tracks updated).
  void localRelocalize(const FrameInput& input, const ImagePtr& image, int64_t t_ns, const Mat3& R_pred, Vec3& C_pred,
                       std::vector<Track>& tracks);
  // Motion-only pose from metric landmarks; inliers[i] for tracks[i].
  bool motionOnly(const Mat3& R0, const Vec3& C0, const std::vector<Track>& tracks, const std::optional<Mat3>& attitude,
                  Mat3& R, Vec3& C, std::vector<bool>& inliers) const;
  void updateMotion(int64_t frame, int64_t t_ns, const Mat3& R, const Vec3& C);
  int makeKeyframe(const FrameInput& input, const ImagePtr& image, const Mat3& R, const Vec3& C,
                   const std::vector<Track>& tracks, bool pose_supported, const std::optional<Mat3>& attitude);
  // Inertial: preintegrated buffered IMU samples from t0_ns to t1_ns with the given bias linearization point.
  basalt::IntegratedImuMeasurement<double> preintegrate(int64_t t0_ns, int64_t t1_ns, const Vec3& bg,
                                                        const Vec3& ba) const;
  // Latest window bias estimates (initial values before the first keyframe).
  std::pair<Vec3, Vec3> currentBiases() const;
  // Inertial: camera position at t_ns, the newest window keyframe's state propagated with the buffered IMU.
  std::optional<Vec3> imuPosition(int64_t t_ns) const;
  void spawnFree(const ImagePtr& image, const Mat3& R, const Vec3& C, const std::vector<Vec2f>& existing, int kf_idx);
  void triangulateFree(int kf_idx);
  void integrateDop(int kf_idx, const Points2& x, const Points2& XY, const VecX& Z, const VecX& w = VecX());
  void integrateResult(const MatchRequest& req, const MatchResult& r);
  void requestInitMatch(int kf_idx);
  void integrateInit(int kf_idx, const MatchResult& r);
  void applyAlignment(const Mat3& Rz, const Vec3& t);
  void bootstrapStep(const FrameInput& input, int64_t t_ns, const Mat3& R, const std::vector<Track>& tracks);
  std::optional<Vec3> solveBootVelocity(double* rms, int* n_eqs) const;
  Vec3 bootPosition(int64_t t_ns, const Vec3& v0) const;
  bool relocalize(const FrameInput& input, const ImagePtr& image, Mat3 R_pred, Vec3 C_pred,
                  const std::optional<Mat3>& attitude, FrameOutput& out);
  void windowBA();
  void releaseImages();
  int pyramidLevels() const {
    return config_.recovery_flow ? std::max(config_.flow.levels, config_.recovery_flow_levels) : config_.flow.levels;
  }

  // Map and landmark helpers
  std::optional<OrthoPose> ransac(const Points2& x, const Points2& XY, const std::optional<Mat3>& attitude, int iters);
  std::vector<double> initHeights(const Mat3& R, const Vec3& C, const Points2& x, const Points2& XY) const;
  std::optional<double> localGround(const Keyframe& kf) const;
  // Ground height of the newest of the last max_kfs keyframes that has one (lost keyframes have no landmarks).
  std::optional<double> recentGround(int max_kfs) const;
  static constexpr int kRecentGroundKfs = 50;
  std::optional<double> agl(const Vec3& C) const;
  std::optional<double> lastAgl() const;
  std::pair<std::optional<double>, double> aglRef(int64_t frame) const;
  double recoveryAltitude(const Mat3& R, const Vec2& Cxy, const Points2& x, const Points2& XY, double predicted_z,
                          double agl_val) const;
  double imuSig() const;
  LandmarkId addLandmark(const Vec2& XY, double Z, int kf, const Vec2& px, bool anchored);
  LandmarkId queryAnchored(const Vec2& XY, double r) const;
  // Stored pixels are ideal pinhole pixels of K_; the tracker works on the raw image at tracking resolution.
  Vec2 distort(const Vec2& px) const;        // ideal -> raw image (full resolution)
  Vec2 undistort(const Vec2& px) const;      // raw image -> ideal
  Vec2 toTracking(const Vec2& px) const { return (distort(px).array() + 0.5) * config_.scale - 0.5; }
  Vec2 toFull(const Vec2& q) const { return undistort((q.array() + 0.5) / config_.scale - 0.5); }
  // Local affine (tracking resolution, raw image) of the ideal full-resolution homography H at tracking px q.
  Mat2f warpJacobian(const Mat3& H, const Vec2& q) const;
  void undistortMatch(MatchResult& m) const;
  double vinsParallax(const Mat3& R, const std::vector<Track>& tracks) const;

  SystemConfig config_;
  Mat3 K_, Kinv_, Ks_;                       // full and tracking resolution
  std::optional<basalt::PinholeRadtan8Camera<double>> cam_;   // raw image model when distorted
  int width_, height_;
  Calibration calib_;
  std::unique_ptr<Backend> backend_;
  int backend_kfs_ = 0;
  Matcher matcher_;
  std::mt19937_64 rng_;

  // map
  std::vector<Landmark> lms_;
  std::unordered_map<int64_t, std::vector<LandmarkId>> grid_;   // anchored cells by 1 m bucket
  std::vector<Keyframe> kfs_;
  std::set<LandmarkId> pending_free_;       // free tracks without a keyframe observation

  // trajectory / motion model
  // Every processed frame relative to its reference keyframe (R = R_kf R_rel, C = C_kf + R_kf C_rel), so it follows
  // the window's updates of that keyframe; plus its causal pose.
  struct TrajEntry {
    int kf = 0;
    Mat3 R_rel = Mat3::Identity();
    Vec3 C_rel = Vec3::Zero();
    Mat3 R_causal = Mat3::Identity();
    Vec3 C_causal = Vec3::Zero();
  };
  std::map<int64_t, TrajEntry> traj_;
  std::pair<Mat3, Vec3> framePose(int64_t frame) const;          // current estimate
  std::pair<Mat3, Vec3> trackingPose(int64_t frame) const;       // the front end's (follow_keyframe_updates)
  std::pair<Mat3, Vec3> processedPose(int64_t frame) const;
  void setFramePose(int64_t frame, const Mat3& R, const Vec3& C, int kf);
  std::optional<std::pair<int64_t, bool>> good_;   // last tracked frame (frame, by tracking); its pose from traj_
  int64_t good_t_ns_ = 0;                   // time of good_
  std::deque<std::pair<Vec3, Vec3>> steps_;
  Vec3 vel_ = Vec3::Zero(), omega_ = Vec3::Zero();   // constant-velocity model, m/s and rad/s
  std::optional<Mat3> last_gyro_;
  std::deque<basalt::ImuData<double>> imu_buffer_;     // inertial: samples after the last keyframe
  int64_t last_t_ns_ = 0;                   // time of the last processed frame
  int64_t prev_t_ns_ = 0;                   // and of the one before
  int64_t last_frame_ = -1;
  int frames_since_kf_ = 0;
  bool recovering_ = false;                 // the last frame had few tracks: recovery flow
  int64_t processed_ = 0;
  ImagePtr last_image_;
  std::unordered_map<LandmarkId, Vec2> last_tracked_;   // tracking resolution px in the last frame (last_frame_)

  // DOP fixes
  std::optional<std::pair<int, Vec2>> pending_fix_;
  std::deque<std::pair<int64_t, double>> agl_hist_;
  std::optional<double> regime_D_;

  // matches
  int64_t next_request_id_ = 0;
  std::vector<PendingMatch> pending_;
  std::map<int64_t, MatchRequest> outstanding_;           // async: requested, no result yet

  // logging
  std::vector<std::map<std::string, double>> log_;
  // prior-free start
  bool map_aligned_ = true;
  bool boot_ = false;                        // velocity bootstrap running (no window BA yet)
  Vec3 boot_vel_ = Vec3::Zero();             // first-keyframe velocity from the bootstrap
  double boot_vel_sigma_ = -1;               // its prior sigma in the backend (-1: BackendConfig.init_vel_sigma)
  std::vector<std::pair<int, double>> boot_alt_;   // (boot frame index, barometer altitude)
  struct BootFrame {
    int64_t frame;
    int64_t t_ns;
    Mat3 R;
  };
  std::vector<BootFrame> boot_frames_;
  std::unordered_map<LandmarkId, std::vector<std::pair<int, Vec2>>> boot_obs_;   // (boot frame index, ideal px)
  struct InitCandidate {
    int kf_idx;
    int64_t frame;
    Mat3 R;                                  // single-frame DOP pose (map frame)
    Vec2 Cxy;
    int inliers;
  };
  int64_t current_frame_ = -1;               // frame being processed
  std::vector<InitCandidate> init_cands_;
  bool init_outstanding_ = false;
  int64_t align_frame_ = -1, align_kf_frame_ = -1;
  Mat3 align_R_ = Mat3::Identity();
  Vec3 align_t_ = Vec3::Zero();
  // relocalization consensus: recent refused candidates (processed-frame counter, XY, IMU-predicted XY)
  std::deque<std::tuple<int64_t, Vec2, Vec2>> reloc_hist_;

  // async machinery
  mutable std::mutex state_mutex_;          // guards everything above in async mode
  std::mutex queue_mutex_;
  std::condition_variable frames_cv_, outputs_cv_, requests_cv_, results_cv_;
  std::deque<FrameInput> frames_;
  std::deque<FrameOutput> outputs_;
  std::deque<MatchRequest> requests_;
  std::vector<MatchResult> results_;
  size_t frame_queue_size_ = 2;
  bool async_ = false, stop_ = false, finishing_ = false;
  std::atomic<int64_t> dropped_frames_{0};
  std::thread worker_;
  void workerLoop();
};

}  // namespace orthoslam
