// Synthetic checks of the backend: residual Jacobians, sliding-window
// convergence with marginalization, the gauge of the marginalization prior,
// and re-observed DOP cells.
#include <cstdio>
#include <cstdlib>
#include <random>

#include "orthoslam/backend.h"

using namespace orthoslam;

static int failures = 0;
#define CHECK(cond, ...)                                     \
  do {                                                       \
    if (!(cond)) {                                           \
      ++failures;                                            \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);       \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
    }                                                        \
  } while (0)

namespace {

constexpr double W = 1000, H = 800;

Calibration makeCalib(const SE3& T_i_c = SE3()) {
  Calibration c;
  basalt::GenericCamera<double> cam;
  cam.variant = basalt::PinholeCamera<double>(Vec4(1000, 1000, 500, 400));
  c.intrinsics.push_back(cam);
  c.T_i_c.push_back(T_i_c);
  return c;
}

SE3 incremented(SE3 T, int k, double eps) {
  Vec6 inc = Vec6::Zero();
  inc[k] = eps;
  basalt::PoseState<double>::incPose(inc, T);
  return T;
}

// Nadir camera: x right, y backwards, z down.
SE3 nadirPose(const Vec3& C, double yaw, double roll, double pitch) {
  Mat3 R0;
  R0 << 1, 0, 0, 0, -1, 0, 0, 0, -1;
  const Mat3 R = (Eigen::AngleAxisd(yaw, Vec3::UnitZ()) * Eigen::AngleAxisd(roll, Vec3::UnitX()) *
                  Eigen::AngleAxisd(pitch, Vec3::UnitY()))
                     .toRotationMatrix() *
                 R0;
  return SE3(Sophus::SO3d(Eigen::Quaterniond(R).normalized()), C);
}

void testJacobians() {
  const SE3 T_i_c(Sophus::SO3d::exp(Vec3(0.02, -0.01, 0.03)), Vec3(0.05, -0.02, 0.1));
  const Calibration calib = makeCalib(T_i_c);
  const auto& cam = std::get<basalt::PinholeCamera<double>>(calib.intrinsics[0].variant);
  const SE3 T_h = nadirPose({1, 2, 100}, 0.1, 0.02, -0.03), T_t = nadirPose({6, 1, 101}, 0.15, -0.01, 0.02);
  const Vec3 P(8, -5, 3);
  const double eps = 1e-6;

  // Map landmark residual.
  Vec2 res;
  Mat26 Jxi;
  Mat23 JP;
  CHECK(mapResidual(Vec2::Zero(), P, T_t, T_t, T_i_c, cam, res, &Jxi, &JP), "map projection invalid");
  Mat26 Jxi_num;
  Mat23 JP_num;
  for (int k = 0; k < 6; ++k) {
    Vec2 rp, rm;
    mapResidual(Vec2::Zero(), P, incremented(T_t, k, eps), T_t, T_i_c, cam, rp);
    mapResidual(Vec2::Zero(), P, incremented(T_t, k, -eps), T_t, T_i_c, cam, rm);
    Jxi_num.col(k) = (rp - rm) / (2 * eps);
  }
  for (int k = 0; k < 3; ++k) {
    Vec2 rp, rm;
    mapResidual(Vec2::Zero(), P + eps * Vec3::Unit(k), T_t, T_t, T_i_c, cam, rp);
    mapResidual(Vec2::Zero(), P - eps * Vec3::Unit(k), T_t, T_t, T_i_c, cam, rm);
    JP_num.col(k) = (rp - rm) / (2 * eps);
  }
  CHECK((Jxi - Jxi_num).norm() < 1e-4 * Jxi.norm(), "map d_res_d_xi error %g", (Jxi - Jxi_num).norm());
  CHECK((JP - JP_num).norm() < 1e-4 * JP.norm(), "map d_res_d_P error %g", (JP - JP_num).norm());

  // Free landmark residual through the relative pose, w.r.t. host and target.
  const Vec3 p_h = (T_h * T_i_c).inverse() * P;
  const Vec2 dir = basalt::StereographicParam<double>::project(Vec4(p_h[0], p_h[1], p_h[2], 0));
  const double rho = 1 / p_h.norm();
  auto freeRes = [&](const SE3& Th, const SE3& Tt, const Vec2& d, double r) {
    Vec2 out;
    freeResidual(Vec2::Zero(), d, r, computeRelPose(Th, T_i_c, Tt, T_i_c).matrix(), cam, out);
    return out;
  };
  Mat6 d_rel_d_h, d_rel_d_t;
  const Mat4 T_t_h = computeRelPose(T_h, T_i_c, T_t, T_i_c, &d_rel_d_h, &d_rel_d_t).matrix();
  Mat23 Jl;
  CHECK(freeResidual(Vec2::Zero(), dir, rho, T_t_h, cam, res, &Jxi, &Jl), "free projection invalid");
  Vec2 res_map;
  mapResidual(Vec2::Zero(), P, T_t, T_t, T_i_c, cam, res_map);
  CHECK((res - res_map).norm() < 1e-6, "free landmark does not reproject onto P: %g", (res - res_map).norm());
  Mat26 Jh_num, Jt_num;
  Mat23 Jl_num;
  for (int k = 0; k < 6; ++k) {
    Jh_num.col(k) = (freeRes(incremented(T_h, k, eps), T_t, dir, rho) - freeRes(incremented(T_h, k, -eps), T_t, dir, rho)) / (2 * eps);
    Jt_num.col(k) = (freeRes(T_h, incremented(T_t, k, eps), dir, rho) - freeRes(T_h, incremented(T_t, k, -eps), dir, rho)) / (2 * eps);
  }
  for (int k = 0; k < 2; ++k)
    Jl_num.col(k) = (freeRes(T_h, T_t, dir + eps * Vec2::Unit(k), rho) - freeRes(T_h, T_t, dir - eps * Vec2::Unit(k), rho)) / (2 * eps);
  Jl_num.col(2) = (freeRes(T_h, T_t, dir, rho + eps) - freeRes(T_h, T_t, dir, rho - eps)) / (2 * eps);
  const Mat26 Jh = Jxi * d_rel_d_h, Jt = Jxi * d_rel_d_t;
  CHECK((Jh - Jh_num).norm() < 1e-4 * Jh.norm(), "free host Jacobian error %g", (Jh - Jh_num).norm());
  CHECK((Jt - Jt_num).norm() < 1e-4 * Jt.norm(), "free target Jacobian error %g", (Jt - Jt_num).norm());
  CHECK((Jl - Jl_num).norm() < 1e-4 * Jl.norm(), "free landmark Jacobian error %g", (Jl - Jl_num).norm());

  // Tilt prior.
  const Vec3 up = Sophus::SO3d::exp(Vec3(0.01, -0.02, 0.3)) * Vec3::UnitZ();
  Mat26 Jtilt, Jtilt_num;
  tiltResidual(up, T_t, T_t, &Jtilt);
  for (int k = 0; k < 6; ++k)
    Jtilt_num.col(k) = (tiltResidual(up, incremented(T_t, k, eps), T_t) - tiltResidual(up, incremented(T_t, k, -eps), T_t)) / (2 * eps);
  CHECK((Jtilt - Jtilt_num).norm() < 1e-6, "tilt Jacobian error %g", (Jtilt - Jtilt_num).norm());

  // Full-pose prior, away from its reference.
  const SE3 T_ref = T_t * SE3(Sophus::SO3d::exp(Vec3(0.1, -0.2, 0.15)), Vec3(1, -2, 0.5));
  Mat6 Jpose, Jpose_num;
  posePriorResidual(T_ref, T_t, T_t, &Jpose);
  for (int k = 0; k < 6; ++k)
    Jpose_num.col(k) = (posePriorResidual(T_ref, incremented(T_t, k, eps), T_t) - posePriorResidual(T_ref, incremented(T_t, k, -eps), T_t)) / (2 * eps);
  CHECK((Jpose - Jpose_num).norm() < 1e-6, "pose prior Jacobian error %g", (Jpose - Jpose_num).norm());
}

double terrain(double x, double y) { return 4 * std::sin(x / 35) + 3 * std::cos(y / 45) + 0.02 * x; }

struct Scene {
  std::vector<SE3> poses;  // true T_w_i
  std::vector<Vec2> cell_xy;
  std::vector<Vec3> cell_true;
  std::vector<Vec3> free_true;
};

// A 100 m AGL nadir flight at 4 m/s and 5 Hz, optionally flying back over its start.
Scene makeScene(int n_frames, bool return_leg, std::mt19937& rng) {
  Scene s;
  std::normal_distribution<double> n01;
  for (int k = 0; k < n_frames; ++k) {
    const int j = return_leg && k >= n_frames / 2 ? n_frames - 1 - k : k;
    s.poses.push_back(nadirPose({-40 + 0.8 * j, 2 * std::sin(0.05 * k), 100 + 0.5 * std::sin(0.1 * k)},
                                0.05 * std::sin(0.03 * k), 0.01 * std::sin(0.2 * k), 0.01 * std::cos(0.17 * k)));
  }
  for (double x = -110; x <= 150; x += 5)
    for (double y = -70; y <= 70; y += 5) {
      const Vec2 xy(x, y), err(0.3 * n01(rng), 0.3 * n01(rng));  // DOP misregistration
      s.cell_xy.push_back(xy);
      s.cell_true.push_back({x + err[0], y + err[1], terrain(x + err[0], y + err[1])});
    }
  std::uniform_real_distribution<double> ux(-110, 150), uy(-70, 70), uz(0, 2);
  for (int i = 0; i < 4000; ++i) {
    const double x = ux(rng), y = uy(rng);
    s.free_true.push_back({x, y, terrain(x, y) + uz(rng)});
  }
  return s;
}

bool project(const Calibration& calib, const SE3& T_w_i, const Vec3& P, Vec2& px) {
  const Vec3 p_c = (T_w_i * calib.T_i_c[0]).inverse() * P;
  return p_c[2] > 1 && calib.intrinsics[0].project(p_c, px) && px[0] >= 0 && px[1] >= 0 && px[0] < W && px[1] < H;
}

// Simulated attitude (Python Config.imu): true tilt, a common bias rotation and white noise.
struct Attitude {
  double sigma_deg = 0;  // prior sigma; 0: no prior
  double noise_deg = 0;
  Vec3 bias_rotvec = Vec3::Zero();
};

struct RunResult {
  // height_median: cells observed in at least two keyframes
  double pos_rmse = 0, max_pos_err = 0, height_median = 0, free_median = 0;
  std::vector<double> errors;
};

RunResult runSequence(const Scene& s, const BackendConfig& cfg, const Attitude& att, std::mt19937& rng,
                      Backend** keep = nullptr) {
  const Calibration calib = makeCalib();
  auto* be = new Backend(calib, cfg);
  std::normal_distribution<double> n01;
  const double px_sigma = 0.5;
  RunResult out;

  be->initialize(0, s.poses[0]);
  SE3 prev_est = s.poses[0];
  LandmarkId next_free = 1000000;
  std::map<LandmarkId, size_t> free_truth;  // backend id -> scene index
  std::set<size_t> used_free;
  std::map<size_t, int> cell_kf_obs;
  for (size_t k = 0; k < s.poses.size(); ++k) {
    const bool kf = k % 3 == 0;
    if (k > 0) {
      const SE3 noise(Sophus::SO3d::exp(0.005 * Vec3(n01(rng), n01(rng), n01(rng))), 0.3 * Vec3(n01(rng), n01(rng), n01(rng)));
      be->addFrame(k, prev_est * s.poses[k - 1].inverse() * s.poses[k] * noise, kf);
    }
    if (att.sigma_deg > 0) {
      const Sophus::SO3d noise = Sophus::SO3d::exp(att.noise_deg * M_PI / 180 * Vec3(n01(rng), n01(rng), n01(rng)));
      const Sophus::SO3d R_meas = s.poses[k].so3() * Sophus::SO3d::exp(att.bias_rotvec) * noise;
      be->addTiltPrior(k, R_meas.inverse() * Vec3::UnitZ(), att.sigma_deg);
    }
    for (size_t c = 0; c < s.cell_true.size(); ++c) {
      Vec2 px;
      if (!project(calib, s.poses[k], s.cell_true[c], px)) continue;
      be->addMapLandmark(c, s.cell_xy[c], Vec3(0, 0, s.cell_true[c][2] + 3 * n01(rng)), 1.0);
      be->addMapObservation(c, k, px + px_sigma * Vec2(n01(rng), n01(rng)));
      cell_kf_obs[c] += kf;
    }
    for (const auto& [id, idx] : free_truth) {
      Vec2 px;
      if (be->state().free_lms.count(id) && project(calib, s.poses[k], s.free_true[idx], px))
        be->addFreeObservation(id, k, px + px_sigma * Vec2(n01(rng), n01(rng)));
    }
    if (kf) {
      int added = 0;
      for (size_t i = 0; i < s.free_true.size() && added < 100; ++i) {
        Vec2 px;
        if (used_free.count(i) || !project(calib, s.poses[k], s.free_true[i], px)) continue;
        used_free.insert(i);
        const LandmarkId id = next_free++;
        // A triangulated initial point with 1 m error.
        be->addFreeLandmark(id, k, s.free_true[i] + Vec3(n01(rng), n01(rng), n01(rng)));
        be->addFreeObservation(id, k, px + px_sigma * Vec2(n01(rng), n01(rng)));
        free_truth[id] = i;
        ++added;
      }
    }
    const OptimizeStats st = be->optimize();
    be->filterOutliers();
    prev_est = be->pose(k);
    const double e = (prev_est.translation() - s.poses[k].translation()).norm();
    if (std::getenv("ORTHOSLAM_TEST_VERBOSE")) {
      const Vec3 d = prev_est.translation() - s.poses[k].translation();
      std::printf("frame %3zu kf %d it %d rej %d cost %.1f -> %.1f conv %d err xy %.3f z %+.3f free %zu\n", k, kf,
                  st.iterations, st.rejected, st.initial_cost, st.final_cost, st.converged, d.head<2>().norm(), d[2],
                  be->state().free_lms.size());
    }
    out.errors.push_back(e);
    out.pos_rmse += e * e;
    out.max_pos_err = std::max(out.max_pos_err, e);
    be->marginalize();
  }
  out.pos_rmse = std::sqrt(out.pos_rmse / s.poses.size());

  auto median = [](std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  };
  std::vector<double> herr;
  for (const auto& [id, lm] : be->state().map_lms)
    if (cell_kf_obs[id] >= 2) herr.push_back(std::abs(lm.state[2] - s.cell_true[id][2]));
  out.height_median = median(herr);
  std::vector<double> ferr;
  for (const auto& [id, lm] : be->state().free_lms) ferr.push_back((be->freePointWorld(id) - s.free_true[free_truth.at(id)]).norm());
  out.free_median = median(ferr);
  if (keep) *keep = be;
  else delete be;
  return out;
}

void testSlidingWindow() {
  std::mt19937 rng(1);
  const Scene s = makeScene(90, false, rng);
  BackendConfig cfg;
  {
    std::mt19937 rng_free(4);
    const RunResult r = runSequence(s, cfg, Attitude(), rng_free);
    std::printf("without attitude: pos RMSE %.3f m (flat-terrain ambiguity, information-limited)\n", r.pos_rmse);
  }
  {
    // The paper's simulated attitude: 0.3 deg common bias, 0.3 deg prior.
    std::mt19937 rng_bias(5);
    Attitude biased{0.3, 0.05, Vec3(0.3 * M_PI / 180, 0, 0)};
    const RunResult r = runSequence(s, cfg, biased, rng_bias);
    std::printf("attitude with 0.3 deg bias: pos RMSE %.3f m\n", r.pos_rmse);
  }
  Backend* be = nullptr;
  const Attitude unbiased{0.1, 0.05};
  const RunResult r = runSequence(s, cfg, unbiased, rng, &be);
  std::printf("sliding window: pos RMSE %.3f m, max %.3f m, cell height median %.3f m, free median %.3f m\n", r.pos_rmse,
              r.max_pos_err, r.height_median, r.free_median);
  CHECK(r.pos_rmse < 0.15, "position RMSE %.3f m", r.pos_rmse);
  CHECK(r.max_pos_err < 0.3, "max position error %.3f m", r.max_pos_err);
  CHECK(r.height_median < 0.3, "cell height median %.3f m", r.height_median);
  CHECK(r.free_median < 0.5, "free landmark median error %.3f m", r.free_median);
  CHECK(be->keyframes().size() <= cfg.max_kfs, "window holds %zu keyframes", be->keyframes().size());

  // Gauge of the prior: free-landmark information alone does not observe a
  // global horizontal shift or yaw; the altitude datum must survive.
  const MargLinData& m = be->margData();
  VecX vx = VecX::Zero(m.order.total_size), vy = vx, vz = vx, vyaw = vx;
  for (const auto& [t, idx] : m.order.abs_order_map) {
    const Vec3 p = be->pose(t).translation();
    vx[idx.first] = 1;
    vy[idx.first + 1] = 1;
    vz[idx.first + 2] = 1;
    vyaw.segment<3>(idx.first) = Vec3(-p[1], p[0], 0);
    vyaw[idx.first + 5] = 1;
  }
  const double ix = (m.H * vx).squaredNorm(), iy = (m.H * vy).squaredNorm(), iz = (m.H * vz).squaredNorm(),
               iyaw = (m.H * vyaw).squaredNorm() / vyaw.squaredNorm();
  std::printf("prior information along x %.2e, y %.2e, yaw %.2e, z %.2e (%zu frames)\n", ix, iy, iyaw, iz,
              m.order.abs_order_map.size());
  CHECK(ix < 1e-6 * iz && iy < 1e-6 * iz && iyaw < 1e-6 * iz, "spurious prior information on unobservable directions");
  CHECK(iz > 1.0, "altitude datum lost from the prior (information %.3g)", iz);
  delete be;
}

void testRevisit() {
  std::mt19937 rng(2);
  const Scene s = makeScene(120, true, rng);
  BackendConfig cfg;
  const RunResult r = runSequence(s, cfg, Attitude{0.1, 0.05}, rng);
  const double return_err = r.errors.back();
  std::printf("revisit: pos RMSE %.3f m, final error %.3f m, cell height median %.3f m\n", r.pos_rmse, return_err,
              r.height_median);
  CHECK(r.pos_rmse < 0.15, "position RMSE %.3f m", r.pos_rmse);
  CHECK(r.max_pos_err < 0.3, "max position error %.3f m", r.max_pos_err);
  CHECK(r.height_median < 0.3, "cell height median %.3f m", r.height_median);

  // A cell's estimate survives losing all its observations.
  Backend be(makeCalib(), cfg);
  be.initialize(0, s.poses[0]);
  be.addMapLandmark(7, {1, 2}, {0.1, -0.2, 4.0}, 1);
  be.addMapLandmark(7, {1, 2}, {0, 0, 9}, 1);
  CHECK(be.state().map_lms.at(7).state[2] == 4.0, "re-adding a cell reset its estimate");
}

}  // namespace

int main() {
  testJacobians();
  testSlidingWindow();
  testRevisit();
  std::printf(failures ? "%d check(s) failed\n" : "all checks passed\n", failures);
  return failures ? 1 : 0;
}
