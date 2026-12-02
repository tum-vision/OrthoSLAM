// Orthographic-perspective geometry and single-frame DOP pose solvers.
//
// Pose (R, C): R camera-to-world, C the camera centre, x ~ K R^T (P - C).
// A DOP point (X, Y) is a vertical line; the ortho-epipolar constraint
// measures only the azimuth of each ray, and C_z does not enter it.
#pragma once

#include <optional>
#include <random>
#include <vector>

#include "orthoslam/common.h"

namespace orthoslam {

using Points2 = Eigen::Matrix<double, Eigen::Dynamic, 2, Eigen::RowMajor>;
using Points3 = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

// Pixel and depth of a world point.
inline Vec2 projectPoint(const Mat3& K, const Mat3& R, const Vec3& C, const Vec3& P, double* depth = nullptr) {
  const Vec3 pc = R.transpose() * (P - C);
  if (depth) *depth = pc.z();
  const Vec3 uv = K * pc;
  return uv.head<2>() / uv.z();
}

// World direction of the ray through pixel x (not normalized).
inline Vec3 rayWorld(const Mat3& Kinv, const Mat3& R, const Vec2& x) { return R * (Kinv * x.homogeneous()); }

Mat3 orthoF(const Mat3& K, const Mat3& R, const Vec3& C);
// Signed pixel distance of x to its epipolar line F (X, Y, 1).
double epiResidual(const Mat3& F, const Vec2& x, const Vec2& XY);
// Height relative to the camera of the closest point on the vertical line XY
// to the ray of x (Z - C_z); `miss` is the horizontal miss distance.
double triangulateHeight(const Mat3& Kinv, const Mat3& R, const Vec3& C, const Vec2& x, const Vec2& XY,
                         double* miss = nullptr);

struct OrthoPose {
  Mat3 R;
  Vec2 Cxy;
  std::vector<bool> inliers;
  int numInliers() const;
};

// 8-point DLT for the ortho-epipolar matrix, projected onto the 5-DoF manifold.
std::optional<std::pair<Mat3, Vec2>> linearOrthoF(const Mat3& K, const Points2& x, const Points2& XY);
// Known-vertical 3-point solver (Larsson et al. ICCV 2021, supplement Sec. 7).
std::optional<std::pair<Mat3, Vec2>> linearOrthoGravity(const Mat3& K, const Points2& x, const Points2& XY,
                                                        const Mat3& R_tilt);
// ML refinement of the epipolar distances (soft-L1); yaw only if fix_tilt.
void refineOrtho(const Mat3& K, const Points2& x, const Points2& XY, Mat3& R, Vec2& Cxy, bool fix_tilt);
// Epipolar distances (sigma sig_px) plus a tilt prior on the gravity direction.
void refineOrthoPrior(const Mat3& K, const Points2& x, const Points2& XY, Mat3& R, Vec2& Cxy, const Mat3& R_prior,
                      double sig_prior_deg, double sig_px);
// Weighted re-selection refinement (first pose, optional): `rounds` x (inliers among all matches at thr_px, then
// least squares of the epipolar distances scaled by sqrt(w_i / mean w over the inliers); linear loss, no tilt
// prior), starting from R, Cxy. w: one positive weight per match (e.g. RoMa precision trace^2). Returns the inlier
// mask at the final pose, or nullopt (R, Cxy unchanged from the last good round) when a round has < 5 inliers.
std::optional<std::vector<bool>> refineOrthoWeighted(const Mat3& K, const Points2& x, const Points2& XY, const VecX& w,
                                                     Mat3& R, Vec2& Cxy, double thr_px, int rounds);

std::optional<OrthoPose> ransacOrtho(const Mat3& K, const Points2& x, const Points2& XY, double thr_px, int iters,
                                     std::mt19937_64& rng);
std::optional<OrthoPose> ransacOrthoGravity(const Mat3& K, const Points2& x, const Points2& XY, const Mat3& R_tilt,
                                            double thr_px, int iters, std::mt19937_64& rng);

// Rows of a matrix selected by a mask.
Points2 selectRows(const Points2& P, const std::vector<bool>& mask);

}  // namespace orthoslam
