#pragma once

#include <cmath>
#include <cstdint>

#include <opencv2/core.hpp>
#include <sophus/se2.hpp>

#include <basalt/optical_flow/patch.h>
#include <basalt/optical_flow/patterns.h>

namespace orthoslam::patch_flow {

using Patch = basalt::OpticalFlowPatch<float, basalt::Pattern51<float>>;

// Basalt's inverse-compositional update at one pyramid level.
inline bool trackPointAtLevel(const basalt::Image<const uint16_t>& img_2, const Patch& dp, Eigen::AffineCompact2f& transform,
                       int max_iter) {
  bool patch_valid = true;
  for (int iteration = 0; patch_valid && iteration < max_iter; iteration++) {
    typename Patch::VectorP res;
    typename Patch::Matrix2P transformed_pat = transform.linear().matrix() * Patch::pattern2;
    transformed_pat.colwise() += transform.translation();
    patch_valid &= dp.residual(img_2, transformed_pat, res);
    if (patch_valid) {
      const Eigen::Vector3f inc = -dp.H_se2_inv_J_se2_T * res;
      patch_valid &= inc.array().isFinite().all();
      patch_valid &= inc.template lpNorm<Eigen::Infinity>() < 1e6;
      if (patch_valid) {
        transform *= Sophus::SE2f::exp(inc).matrix();
        patch_valid &= img_2.InBounds(transform.translation(), 2);
      }
    }
  }
  return patch_valid;
}

inline float bilinear(const cv::Mat& img, float x, float y) {
  const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
  const float ax = x - x0, ay = y - y0;
  const uint8_t* r0 = img.ptr<uint8_t>(y0);
  const uint8_t* r1 = img.ptr<uint8_t>(y0 + 1);
  return (1 - ay) * ((1 - ax) * r0[x0] + ax * r0[x0 + 1]) + ay * ((1 - ax) * r1[x0] + ax * r1[x0 + 1]);
}

}  // namespace orthoslam::patch_flow
