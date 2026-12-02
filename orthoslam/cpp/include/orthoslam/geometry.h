// Residual models of the two landmark types.
//
// computeRelPose and freeResidual follow basalt/utils/ba_utils.h
// (computeRelPose, linearizePoint; BSD-3, Usenko and Demmel), restricted to
// one camera. mapResidual is the absolute counterpart for DOP cells.
#pragma once

#include <basalt/camera/stereographic_param.hpp>
#include <basalt/utils/sophus_utils.hpp>

#include "orthoslam/common.h"

namespace orthoslam {

// Host-camera to target-camera transform, with Jacobians w.r.t. the host and
// target body-pose increments.
inline SE3 computeRelPose(const SE3& T_w_i_h, const SE3& T_i_c_h, const SE3& T_w_i_t, const SE3& T_i_c_t,
                          Mat6* d_rel_d_h = nullptr, Mat6* d_rel_d_t = nullptr) {
  const SE3 tmp2 = T_i_c_t.inverse();

  SE3 T_t_i_h_i;
  T_t_i_h_i.so3() = T_w_i_t.so3().inverse() * T_w_i_h.so3();
  T_t_i_h_i.translation() = T_w_i_t.so3().inverse() * (T_w_i_h.translation() - T_w_i_t.translation());

  const SE3 tmp = tmp2 * T_t_i_h_i;
  const SE3 res = tmp * T_i_c_h;

  if (d_rel_d_h) {
    Mat6 RR = Mat6::Zero();
    RR.topLeftCorner<3, 3>() = RR.bottomRightCorner<3, 3>() = T_w_i_h.so3().inverse().matrix();
    *d_rel_d_h = tmp.Adj() * RR;
  }
  if (d_rel_d_t) {
    Mat6 RR = Mat6::Zero();
    RR.topLeftCorner<3, 3>() = RR.bottomRightCorner<3, 3>() = T_w_i_t.so3().inverse().matrix();
    *d_rel_d_t = -tmp2.Adj() * RR;
  }
  return res;
}

// Host-camera homogeneous point [bearing, inv_dist] of a free landmark.
inline Vec4 freePointHost(const Vec2& direction, double inv_dist, Eigen::Matrix<double, 4, 2>* d_p_d_dir = nullptr) {
  Vec4 p = basalt::StereographicParam<double>::unproject(direction, d_p_d_dir);
  p[3] = inv_dist;
  return p;
}

// Reprojection residual of a free landmark in a target camera. d_res_d_xi is
// w.r.t. the relative-pose increment; d_res_d_p w.r.t. [direction, inv_dist].
template <class CamT>
bool freeResidual(const Vec2& obs, const Vec2& direction, double inv_dist, const Mat4& T_t_h, const CamT& cam,
                  Vec2& res, Mat26* d_res_d_xi = nullptr, Mat23* d_res_d_p = nullptr) {
  Eigen::Matrix<double, 4, 2> Jup;
  const Vec4 p_h = freePointHost(direction, inv_dist, &Jup);
  const Vec4 p_t = T_t_h * p_h;

  Eigen::Matrix<double, 2, 4> Jp;
  bool valid = cam.project(p_t, res, &Jp);
  valid &= res.array().isFinite().all();
  if (!valid) return false;
  res -= obs;

  if (d_res_d_xi) {
    Eigen::Matrix<double, 4, 6> d_point_d_xi;
    d_point_d_xi.topLeftCorner<3, 3>() = Mat3::Identity() * inv_dist;
    d_point_d_xi.topRightCorner<3, 3>() = -Sophus::SO3d::hat(p_t.head<3>());
    d_point_d_xi.row(3).setZero();
    *d_res_d_xi = Jp * d_point_d_xi;
  }
  if (d_res_d_p) {
    Eigen::Matrix<double, 4, 3> Jpp = Eigen::Matrix<double, 4, 3>::Zero();
    Jpp.block<3, 2>(0, 0) = T_t_h.topLeftCorner<3, 4>() * Jup;
    Jpp.col(2) = T_t_h.col(3);
    *d_res_d_p = Jp * Jpp;
  }
  return true;
}

// Reprojection residual of the world point P in the camera of body pose
// T_w_i. The residual uses the current pose; the Jacobians use the
// linearization pose T_w_i_lin (first-estimate Jacobians). d_res_d_xi is
// w.r.t. the body-pose increment [v, w]; d_res_d_P w.r.t. the world point.
template <class CamT>
bool mapResidual(const Vec2& obs, const Vec3& P, const SE3& T_w_i, const SE3& T_w_i_lin, const SE3& T_i_c,
                 const CamT& cam, Vec2& res, Mat26* d_res_d_xi = nullptr, Mat23* d_res_d_P = nullptr) {
  const Vec3 p_c = (T_w_i * T_i_c).inverse() * P;
  bool valid = cam.project(p_c, res);
  valid &= res.array().isFinite().all();
  if (!valid) return false;
  res -= obs;

  if (d_res_d_xi || d_res_d_P) {
    const SE3 T_c_w_lin = (T_w_i_lin * T_i_c).inverse();
    Vec2 proj_lin;
    Mat23 Jp;
    if (!cam.project(T_c_w_lin * P, proj_lin, &Jp)) return false;
    const Mat3 A = T_c_w_lin.so3().matrix();  // R_c_w
    const Mat23 JA = Jp * A;
    if (d_res_d_xi) {
      d_res_d_xi->leftCols<3>() = -JA;
      d_res_d_xi->rightCols<3>() = JA * Sophus::SO3d::hat(P - T_w_i_lin.translation());
    }
    if (d_res_d_P) *d_res_d_P = JA;
  }
  return true;
}

// Tilt prior: the measured body "up" direction, mapped to the world, must be
// vertical. The residual is its horizontal part (rad for small angles); the
// Jacobian is w.r.t. the body-pose increment, at the linearization pose.
inline Vec2 tiltResidual(const Vec3& up_body, const SE3& T_w_i, const SE3& T_w_i_lin, Mat26* J = nullptr) {
  if (J) {
    J->setZero();
    J->rightCols<3>() = -Sophus::SO3d::hat(T_w_i_lin.so3() * up_body).topRows<2>();
  }
  return (T_w_i.so3() * up_body).head<2>();
}

// Full-pose prior (Python kf.fix, the single-frame DOP pose): rotation
// Log(R R_ref^T) and centre C - C_ref. Jacobian w.r.t. the body-pose
// increment at the linearization pose; d Log(Exp(w) R R_ref^T) / dw is the
// inverse left Jacobian, J_l^-1(phi) = J_r^-1(-phi).
inline Vec6 posePriorResidual(const SE3& T_ref, const SE3& T_w_i, const SE3& T_w_i_lin, Mat6* J = nullptr) {
  if (J) {
    J->setZero();
    J->bottomLeftCorner<3, 3>().setIdentity();
    const Vec3 phi_lin = (T_w_i_lin.so3() * T_ref.so3().inverse()).log();
    J->topRightCorner<3, 3>() = Sophus::rightJacobianInvSO3(Vec3(-phi_lin));
  }
  Vec6 r;
  r.head<3>() = (T_w_i.so3() * T_ref.so3().inverse()).log();
  r.tail<3>() = T_w_i.translation() - T_ref.translation();
  return r;
}

}  // namespace orthoslam
