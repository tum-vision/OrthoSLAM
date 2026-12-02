// Python bindings for the estimator with delayed map alignment.
// Poses cross the boundary as (R camera-to-world, C centre), pixels at full
// resolution, images as uint8 numpy arrays at tracking resolution.
#include <pybind11/eigen.h>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "orthoslam/system.h"

namespace py = pybind11;
using namespace orthoslam;

namespace {

using U8Array = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

cv::Mat toMat(const U8Array& a) {
  if (a.ndim() != 2) throw std::invalid_argument("expected a 2D uint8 image");
  cv::Mat view(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8U, const_cast<uint8_t*>(a.data()));
  return view.clone();
}

using ImuArray = Eigen::Matrix<double, Eigen::Dynamic, 7, Eigen::RowMajor>;

FrameInput makeInput(int64_t frame, double timestamp, const U8Array& gray, std::optional<Mat3> attitude,
                     std::optional<Mat3> gyro, std::optional<double> altitude,
                     const std::optional<ImuArray>& imu = std::nullopt) {
  FrameInput in;
  in.frame = frame;
  in.timestamp = timestamp;
  in.gray = toMat(gray);
  in.attitude = attitude;
  in.gyro_attitude = gyro;
  in.altitude = altitude;
  if (imu) {                                   // rows: t [s], gyro [rad/s], accel [m/s^2], body (camera) frame
    for (Eigen::Index i = 0; i < imu->rows(); ++i) {
      basalt::ImuData<double> d;
      d.t_ns = static_cast<int64_t>(std::llround((*imu)(i, 0) * 1e9));
      d.gyro = imu->row(i).segment<3>(1).transpose();
      d.accel = imu->row(i).segment<3>(4).transpose();
      in.imu.push_back(d);
    }
  }
  return in;
}

py::tuple tracksToArrays(const std::vector<TrackObs>& tracks) {
  py::array_t<int64_t> ids(tracks.size());
  py::array_t<double> px({static_cast<py::ssize_t>(tracks.size()), py::ssize_t(2)});
  py::array_t<bool> anchored(tracks.size());
  auto I = ids.mutable_unchecked<1>();
  auto P = px.mutable_unchecked<2>();
  auto A = anchored.mutable_unchecked<1>();
  for (size_t i = 0; i < tracks.size(); ++i) {
    I(i) = tracks[i].id;
    P(i, 0) = tracks[i].px.x();
    P(i, 1) = tracks[i].px.y();
    A(i) = tracks[i].anchored;
  }
  return py::make_tuple(ids, px, anchored);
}

}  // namespace

PYBIND11_MODULE(_delayed_system, m) {
  m.doc() = "C++ OrthoSLAM system: front-end, DOP integration and Basalt-style window BA";

  // Single-frame DOP pose solvers.
  m.def("ransac_ortho", [](const Mat3& K, const Points2& x, const Points2& XY, double thr, int iters, uint64_t seed,
                           std::optional<Mat3> R_tilt) -> py::object {
    std::mt19937_64 rng(seed);
    const auto res = R_tilt ? ransacOrthoGravity(K, x, XY, *R_tilt, thr, iters, rng) : ransacOrtho(K, x, XY, thr, iters, rng);
    if (!res) return py::none();
    return py::make_tuple(res->R, res->Cxy, res->inliers);
  }, py::arg("K"), py::arg("x"), py::arg("XY"), py::arg("thr") = 4.0, py::arg("iters") = 1000, py::arg("seed") = 0,
     py::arg("R_tilt") = py::none());
  m.def("refine_ortho_prior", [](const Mat3& K, const Points2& x, const Points2& XY, Mat3 R, Vec2 Cxy, const Mat3& Rp,
                                 double sig_deg, double sig_px) {
    refineOrthoPrior(K, x, XY, R, Cxy, Rp, sig_deg, sig_px);
    return py::make_tuple(R, Cxy);
  });
  m.def("refine_ortho_weighted", [](const Mat3& K, const Points2& x, const Points2& XY, const VecX& w, Mat3 R, Vec2 Cxy,
                                    double thr, int rounds) -> py::object {
    const auto inl = refineOrthoWeighted(K, x, XY, w, R, Cxy, thr, rounds);
    if (!inl) return py::none();
    return py::make_tuple(R, Cxy, *inl);
  }, py::arg("K"), py::arg("x"), py::arg("XY"), py::arg("w"), py::arg("R"), py::arg("Cxy"), py::arg("thr") = 4.0,
     py::arg("rounds") = 3,
     "First pose, optional: rounds x (inliers among all matches at thr px, epipolar least squares weighted by w / mean w "
     "over the inliers). Returns (R, Cxy, inliers) or None when a round has < 5 inliers.");

  py::enum_<TrackReference>(m, "TrackReference", py::module_local())
      .value("anchored", TrackReference::Anchored)
      .value("f2f", TrackReference::FrameToFrame)
      .value("f2f_kf_refine", TrackReference::FrameToFrameKfRefine);
  py::enum_<KeyframePolicy>(m, "KeyframePolicy", py::module_local())
      .value("map_tracks", KeyframePolicy::MapTracks)
      .value("vins", KeyframePolicy::Vins);
  py::enum_<MatchKind>(m, "MatchKind", py::module_local())
      .value("init", MatchKind::Init)
      .value("keyframe", MatchKind::Keyframe)
      .value("relocalization", MatchKind::Relocalization);

  py::class_<FlowConfig>(m, "FlowConfig", py::module_local())
      .def(py::init<>())
      .def_readwrite("levels", &FlowConfig::levels)
      .def_readwrite("max_iterations", &FlowConfig::max_iterations)
      .def_readwrite("max_recovered_dist2", &FlowConfig::max_recovered_dist2)
      .def_readwrite("zncc_radius", &FlowConfig::zncc_radius);
  py::class_<DetectConfig>(m, "DetectConfig", py::module_local())
      .def(py::init<>())
      .def_readwrite("grid_size", &DetectConfig::grid_size)
      .def_readwrite("min_threshold", &DetectConfig::min_threshold)
      .def_readwrite("max_threshold", &DetectConfig::max_threshold)
      .def_readwrite("border", &DetectConfig::border);
  py::class_<BackendConfig>(m, "BackendConfig", py::module_local())
      .def(py::init<>())
      .def_readwrite("max_kfs", &BackendConfig::max_kfs)
      .def_readwrite("max_iterations", &BackendConfig::max_iterations)
      .def_readwrite("kf_marg_feature_ratio", &BackendConfig::kf_marg_feature_ratio)
      .def_readwrite("height_anchor_sigma", &BackendConfig::height_anchor_sigma)
      .def_readwrite("marginalize_tilt_priors", &BackendConfig::marginalize_tilt_priors)
      .def_readwrite("gravity", &BackendConfig::gravity)
      .def_readwrite("gyro_noise", &BackendConfig::gyro_noise)
      .def_readwrite("accel_noise", &BackendConfig::accel_noise)
      .def_readwrite("gyro_bias_walk", &BackendConfig::gyro_bias_walk)
      .def_readwrite("accel_bias_walk", &BackendConfig::accel_bias_walk)
      .def_readwrite("init_vel_sigma", &BackendConfig::init_vel_sigma)
      .def_readwrite("init_bg_sigma", &BackendConfig::init_bg_sigma)
      .def_readwrite("init_ba_sigma", &BackendConfig::init_ba_sigma)
      .def_readwrite("verbose", &BackendConfig::verbose);

#define FIELD(name) .def_readwrite(#name, &SystemConfig::name)
  py::class_<SystemConfig>(m, "SystemConfig", py::module_local())
      .def(py::init<>())
      FIELD(scale) FIELD(flow) FIELD(active_kfs) FIELD(anchor_track_kfs) FIELD(tex_rel) FIELD(zncc_min) FIELD(gate_px)
      FIELD(prewarp) FIELD(map_reference) FIELD(free_reference) FIELD(kf_policy) FIELD(kf_min_map_tracks)
      FIELD(kf_max_frames) FIELD(kf_min_frames) FIELD(kf_baseline_ratio) FIELD(vins_px_460) FIELD(kf_min_tracked) FIELD(free_tracks)
      FIELD(detect_every_frame) FIELD(free_max_new) FIELD(detect) FIELD(free_triangulation_ratio) FIELD(max_new_cells)
      FIELD(assoc_m) FIELD(assoc_px) FIELD(sig_dop) FIELD(dop_fix) FIELD(fix_c) FIELD(fix_sig_match)
      FIELD(fix_min_inliers) FIELD(fix_agl_rel) FIELD(fix_tilt_deg) FIELD(reseat_min_inliers) FIELD(reseat_big_m) FIELD(reseat_confirm_rel) FIELD(agl_gate_map) FIELD(checked_anchor_admission) FIELD(grav_single) FIELD(robust_recovery)
      FIELD(dop_pad_m) FIELD(dop_refine_weighted) FIELD(dop_weight_keep) FIELD(dop_weight_thr_px) FIELD(dop_weight_rounds)
      FIELD(dsm_sigma) FIELD(sig_px) FIELD(huber_px) FIELD(max_step_m) FIELD(reloc_min) FIELD(reloc_pad_m)
      FIELD(gyro_noise_deg) FIELD(imu_sig_deg) FIELD(imu_adaptive) FIELD(imu_D0) FIELD(imu_sig_min) FIELD(backend)
      FIELD(reject_px) FIELD(ba_pose_priors) FIELD(altitude_hold_m) FIELD(altitude_hold_kfs) FIELD(baro_sig) FIELD(inertial) FIELD(inertial_attitude_sigma_deg) FIELD(imu_bridge_s) FIELD(imu_pred_accel_sigma) FIELD(lost_vio) FIELD(follow_keyframe_updates) FIELD(local_reloc_min) FIELD(local_reloc_min_score) FIELD(recovery_flow) FIELD(recovery_flow_levels) FIELD(recovery_fb_px) FIELD(local_reloc_radius_m) FIELD(local_reloc_max_m) FIELD(local_reloc_spacing) FIELD(local_reloc_grid) FIELD(local_reloc_score_lms) FIELD(zncc_min_free) FIELD(free_fb_dist2) FIELD(init_gyro_bias) FIELD(dop_latency_frames) FIELD(seed) FIELD(distortion)
      FIELD(boot_s) FIELD(boot_max_s) FIELD(boot_min_eqs) FIELD(init_min_inliers) FIELD(init_min_inlier_ratio)
      FIELD(init_confirm) FIELD(init_window) FIELD(init_agree_m) FIELD(init_agree_deg) FIELD(init_vel_sigma_boot)
      FIELD(inertial_tilt_prior) FIELD(reloc_consensus) FIELD(reloc_consensus_frames) FIELD(reloc_consensus_tol_m)
      FIELD(reloc_strong_fraction) FIELD(reloc_min_inliers) FIELD(reject_anchor_min_share);
#undef FIELD

  py::class_<MatchRequest>(m, "MatchRequest", py::module_local())
      .def_readonly("id", &MatchRequest::id)
      .def_readonly("kind", &MatchRequest::kind)
      .def_readonly("frame", &MatchRequest::frame)
      .def_readonly("R", &MatchRequest::R)
      .def_readonly("C", &MatchRequest::C)
      .def_readonly("agl", &MatchRequest::agl)
      .def_readonly("pad_m", &MatchRequest::pad_m);

  py::class_<MatchResult>(m, "MatchResult", py::module_local())
      .def(py::init([](int64_t id, bool ok, const Points2& x, const Points2& XY, std::optional<VecX> Z,
                       std::optional<VecX> w) {
             if (x.rows() != XY.rows()) throw std::invalid_argument("x and XY differ in length");
             if (Z && Z->size() != x.rows()) throw std::invalid_argument("Z and x differ in length");
             if (w && w->size() != x.rows()) throw std::invalid_argument("w and x differ in length");
             if (w && !(w->allFinite() && (w->array() > 0).all()))
               throw std::invalid_argument("w: weights must be positive and finite");
             return MatchResult{id, ok, x, XY, Z ? *Z : VecX(), w ? *w : VecX()};
           }),
           py::arg("id"), py::arg("ok"), py::arg("x"), py::arg("XY"), py::arg("Z") = py::none(),
           py::arg("w") = py::none(),
           "w: optional positive weight per match, used by the weighted DOP pose (SystemConfig.dop_refine_weighted)")
      .def_readonly("id", &MatchResult::id)
      .def_readonly("ok", &MatchResult::ok);

  py::class_<FramePose>(m, "FramePose", py::module_local())
      .def_readonly("frame", &FramePose::frame)
      .def_readonly("kf_frame", &FramePose::kf_frame)
      .def_readonly("R_causal", &FramePose::R_causal)
      .def_readonly("C_causal", &FramePose::C_causal)
      .def_readonly("R", &FramePose::R)
      .def_readonly("C", &FramePose::C);

  py::class_<FrameOutput>(m, "FrameOutput", py::module_local())
      .def_readonly("frame", &FrameOutput::frame)
      .def_readonly("R", &FrameOutput::R)
      .def_readonly("C", &FrameOutput::C)
      .def_readonly("keyframe", &FrameOutput::keyframe)
      .def_readonly("relocalized", &FrameOutput::relocalized)
      .def_readonly("reloc_ok", &FrameOutput::reloc_ok)
      .def_readonly("pose_supported", &FrameOutput::pose_supported)
      .def_readonly("map_aligned", &FrameOutput::map_aligned)
      .def_readonly("n_tracked", &FrameOutput::n_tracked)
      .def_readonly("n_map_tracked", &FrameOutput::n_map_tracked)
      .def_readonly("n_free_tracked", &FrameOutput::n_free_tracked)
      .def_readonly("num_keyframes", &FrameOutput::num_keyframes)
      .def_readonly("num_landmarks", &FrameOutput::num_landmarks)
      .def_readonly("timing_ms", &FrameOutput::timing_ms)
      // (ids, full-resolution px, anchored) of this frame's tracks
      .def_property_readonly("tracks", [](const FrameOutput& o) { return tracksToArrays(o.tracks); });

  py::class_<System>(m, "System", py::module_local())
      .def(py::init<const Mat3&, int, int, const SystemConfig&>(), py::arg("K"), py::arg("width"), py::arg("height"),
           py::arg("config"))
      .def(
          "initialize",
          [](System& s, int64_t frame, double ts, const U8Array& gray, std::optional<Mat3> att,
             std::optional<Mat3> gyro, const MatchResult& match, std::optional<double> altitude,
             std::optional<Mat3> pose_R, std::optional<Vec2> pose_Cxy) {
            const FrameInput in = makeInput(frame, ts, gray, att, gyro, altitude);
            std::optional<std::pair<Mat3, Vec2>> pose;
            if (pose_R && pose_Cxy) pose = std::make_pair(*pose_R, *pose_Cxy);
            py::gil_scoped_release release;
            return s.initialize(in, match, pose);
          },
          py::arg("frame"), py::arg("timestamp"), py::arg("gray"), py::arg("attitude"), py::arg("gyro"),
          py::arg("match"), py::arg("altitude") = py::none(), py::arg("pose_R") = py::none(),
          py::arg("pose_Cxy") = py::none())
      .def(
          "initialize_vio",
          [](System& s, int64_t frame, double ts, const U8Array& gray, const Mat3& att, std::optional<double> altitude,
             std::optional<ImuArray> imu) {
            const FrameInput in = makeInput(frame, ts, gray, att, std::nullopt, altitude, imu);
            py::gil_scoped_release release;
            return s.initializeVio(in);
          },
          py::arg("frame"), py::arg("timestamp"), py::arg("gray"), py::arg("attitude"), py::arg("altitude") = py::none(),
          py::arg("imu") = py::none(),
          "Prior-free start: odometry in a local frame (vertical from attitude) until an Init match is accepted")
      .def_property_readonly("map_aligned", &System::mapAligned)
      .def_property_readonly("align_frame", &System::alignFrame)
      .def_property_readonly("align_kf_frame", &System::alignKeyframeFrame)
      .def("alignment", &System::alignment)
      .def("set_matcher",
           [](System& s, py::function f) {
             // called from C++ (GIL released in process); hold the function with the GIL
             auto holder = std::make_shared<py::function>(std::move(f));
             s.setMatcher([holder](const MatchRequest& r) {
               py::gil_scoped_acquire acquire;
               return (*holder)(r).cast<MatchResult>();
             });
           })
      .def(
          "process",
          [](System& s, int64_t frame, double ts, const U8Array& gray, std::optional<Mat3> att,
             std::optional<Mat3> gyro, std::optional<double> altitude, std::optional<ImuArray> imu) {
            FrameInput in = makeInput(frame, ts, gray, att, gyro, altitude, imu);
            py::gil_scoped_release release;
            return s.process(in);
          },
          py::arg("frame"), py::arg("timestamp"), py::arg("gray"), py::arg("attitude") = py::none(),
          py::arg("gyro") = py::none(), py::arg("altitude") = py::none(), py::arg("imu") = py::none())
      .def("start_async", &System::startAsync, py::arg("frame_queue_size") = 2)
      .def(
          "push_frame",
          [](System& s, int64_t frame, double ts, const U8Array& gray, std::optional<Mat3> att,
             std::optional<Mat3> gyro, std::optional<double> altitude, std::optional<ImuArray> imu) {
            FrameInput in = makeInput(frame, ts, gray, att, gyro, altitude, imu);
            py::gil_scoped_release release;
            return s.pushFrame(std::move(in));
          },
          py::arg("frame"), py::arg("timestamp"), py::arg("gray"), py::arg("attitude") = py::none(),
          py::arg("gyro") = py::none(), py::arg("altitude") = py::none(), py::arg("imu") = py::none())
      .def("pop_output", &System::popOutput, py::arg("timeout_s") = 0.1, py::call_guard<py::gil_scoped_release>())
      .def("next_request", &System::nextRequest, py::arg("timeout_s") = 0.1, py::call_guard<py::gil_scoped_release>())
      .def("add_result", &System::addResult, py::call_guard<py::gil_scoped_release>())
      .def("finish_async", &System::finishAsync, py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("dropped_frames", &System::droppedFrames)
      .def_property_readonly("async_running", &System::asyncRunning)
      .def("keyframe_poses", &System::keyframePoses, py::call_guard<py::gil_scoped_release>())
      .def("frame_poses", &System::framePoses, py::call_guard<py::gil_scoped_release>())
      .def("window_keyframes", &System::windowKeyframes, py::call_guard<py::gil_scoped_release>())
      .def("active_landmarks", &System::activeLandmarks, py::call_guard<py::gil_scoped_release>())
      // (points (N,3), anchored (N,), triangulated (N,)) of landmark ids
      .def("landmark_points",
           [](const System& s, const std::vector<LandmarkId>& ids) {
             std::vector<Landmark> lms;
             {
               py::gil_scoped_release release;    // the state lock may be held by the worker thread
               lms = s.landmarks(ids);
             }
             py::array_t<double> P({static_cast<py::ssize_t>(lms.size()), py::ssize_t(3)});
             py::array_t<bool> anchored(lms.size()), tri(lms.size());
             auto p = P.mutable_unchecked<2>();
             auto a = anchored.mutable_unchecked<1>();
             auto t = tri.mutable_unchecked<1>();
             for (size_t i = 0; i < lms.size(); ++i) {
               const Vec3 q = lms[i].point();
               p(i, 0) = q.x();
               p(i, 1) = q.y();
               p(i, 2) = q.z();
               a(i) = lms[i].anchored;
               t(i) = lms[i].triangulated;
             }
             return py::make_tuple(P, anchored, tri);
           })
      .def("landmark_xy",
           [](const System& s, const std::vector<LandmarkId>& ids) {
             std::vector<Landmark> lms;
             {
               py::gil_scoped_release release;
               lms = s.landmarks(ids);
             }
             Points2 xy(lms.size(), 2);
             for (size_t i = 0; i < lms.size(); ++i) xy.row(i) = lms[i].XY;
             return xy;
           })
      .def("keyframe_image",
           [](const System& s, int idx) -> py::object {
             cv::Mat img;
             {
               py::gil_scoped_release release;
               img = s.keyframeImage(idx);
             }
             if (img.empty()) return py::none();
             py::array_t<uint8_t> out({img.rows, img.cols});
             std::memcpy(out.mutable_data(), img.data, img.total());
             return std::move(out);
           })
      .def("keyframe_tracks",
           [](const System& s, int idx) {
             std::vector<TrackObs> tracks;
             {
               py::gil_scoped_release release;
               tracks = s.keyframeTracks(idx);
             }
             return tracksToArrays(tracks);
           })
      .def_property_readonly("num_keyframes",
                             [](const System& s) { py::gil_scoped_release r; return s.numKeyframes(); })
      .def_property_readonly("num_landmarks",
                             [](const System& s) { py::gil_scoped_release r; return s.numLandmarks(); })
      .def("log", &System::log, py::call_guard<py::gil_scoped_release>());
}
