// Track features with Basalt's coarse-to-fine patch flow.
// Start from the predicted image position and local affine warp.
// Forward-backward and ZNCC tests reject unreliable tracks.
#pragma once

#include <memory>
#include <vector>

#include <opencv2/core.hpp>

#include <basalt/image/image_pyr.h>

#include "orthoslam/common.h"

namespace orthoslam {

using Vec2f = Eigen::Vector2f;
using Mat2f = Eigen::Matrix2f;

struct TrackingPatchCache;

struct TrackingImage {
  cv::Mat gray;                                // tracking resolution, CV_8U
  basalt::ManagedImagePyr<uint16_t> pyr;
  cv::Mat min_eig;                             // structure-tensor min eigenvalue, lazily computed
  float eig_threshold = 0;
  std::shared_ptr<TrackingPatchCache> patch_cache;

  // Texture gate: min eigenvalue at p above tex_rel * p95 of this image.
  bool textured(const Vec2f& p, double tex_rel);
};
using ImagePtr = std::shared_ptr<TrackingImage>;

ImagePtr makeTrackingImage(const cv::Mat& gray, int levels);

struct FlowConfig {
  int levels = 3;
  int max_iterations = 5;
  float max_recovered_dist2 = 0.04f;           // forward-backward, px^2
  int zncc_radius = 7;                         // 15 x 15 patches
  bool cache_reference_patches = true;         // same samples and Jacobians, reused across frames
};

struct FlowTrack {
  Vec2f src;                                   // in the source image
  Mat2f A = Mat2f::Identity();                 // local source -> target affine
  Vec2f guess;                                 // start in the target image
  // outputs
  Vec2f dst = Vec2f::Zero();
  bool ok = false;
  float zncc = -1;
};

// Tracks all points from src into dst (in parallel); sets dst, ok (flow and
// forward-backward check) and zncc (for points that tracked).
void trackPatches(const TrackingImage& src, const TrackingImage& dst, std::vector<FlowTrack>& tracks,
                  const FlowConfig& config);

struct FlowBatch {
  const TrackingImage* source;
  std::vector<FlowTrack>* tracks;
  FlowConfig config;
};
// Schedule tracks from all reference images together. Results keep their
// original group and index, including the order used by pose estimation.
void trackPatchBatches(const TrackingImage& dst, const std::vector<FlowBatch>& batches);

struct DetectConfig {
  int grid_size = 50;                          // px at tracking resolution
  int min_threshold = 5;
  int max_threshold = 40;
  int border = 8;
};

// FAST corners, at most one per grid cell without an existing point.
std::vector<Vec2f> detectGridFast(const cv::Mat& gray, const std::vector<Vec2f>& existing, const DetectConfig& config);

// Local affine of the homography H at p (maps a small offset at p).
Mat2f homographyJacobian(const Mat3& H, const Vec2& p);

}  // namespace orthoslam
