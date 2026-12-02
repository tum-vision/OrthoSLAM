#include "orthoslam/tracker.h"

#include "orthoslam/patch_flow.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <tbb/parallel_for.h>

namespace orthoslam {

using CachedPatch = patch_flow::Patch;
struct TrackingPatchCache {
  std::mutex mutex;
  std::map<std::pair<uint64_t, int>, std::shared_ptr<const std::vector<CachedPatch>>> entries;
};

namespace {

using PatchT = patch_flow::Patch;
using Pyr = basalt::ManagedImagePyr<uint16_t>;

std::shared_ptr<const std::vector<PatchT>> referencePatches(const TrackingImage& image,
                                                          const Vec2f& point, int levels) {
  uint32_t x, y;
  const float px = point.x(), py = point.y();
  std::memcpy(&x, &px, sizeof(x)); std::memcpy(&y, &py, sizeof(y));
  const auto key = std::make_pair((uint64_t(x) << 32) | y, levels);
  auto& cache = *image.patch_cache;
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.entries.find(key);
    if (it != cache.entries.end()) return it->second;
  }
  auto patches = std::make_shared<std::vector<PatchT>>();
  patches->reserve(levels + 1);
  for (int level = 0; level <= levels; ++level)
    patches->emplace_back(image.pyr.lvl(level), point / float(1 << level));
  std::lock_guard<std::mutex> lock(cache.mutex);
  return cache.entries.emplace(key, std::move(patches)).first->second;
}

// Basalt's trackPoint, starting from the caller's transform (translation =
// guess, linear = initial affine) instead of resetting the linear part.
bool trackPoint(const Pyr& old_pyr, const Pyr& pyr, const Vec2f& old_pt, Eigen::AffineCompact2f& transform, int levels,
                int max_iter, const std::vector<PatchT>* cached = nullptr) {
  bool patch_valid = true;
  for (int level = levels; level >= 0 && patch_valid; level--) {
    const float scale = float(1 << level);
    transform.translation() /= scale;
    PatchT temporary;
    if (!cached) temporary.setFromImage(old_pyr.lvl(level), old_pt / scale);
    const PatchT& p = cached ? cached->at(level) : temporary;
    patch_valid &= p.valid;
    if (patch_valid) patch_valid &= patch_flow::trackPointAtLevel(pyr.lvl(level), p, transform, max_iter);
    transform.translation() *= scale;
  }
  return patch_valid;
}

// Zero-mean NCC of a (2r+1)^2 patch at a in image A and its affine image at b.
float zncc(const cv::Mat& A, const cv::Mat& B, const Vec2f& a, const Vec2f& b, const Mat2f& M, int r) {
  const float ext = r * std::max(1.0f, M.cwiseAbs().rowwise().sum().maxCoeff()) + 2;
  if (a.x() < r + 1 || a.y() < r + 1 || a.x() > A.cols - r - 2 || a.y() > A.rows - r - 2) return -1;
  if (b.x() < ext || b.y() < ext || b.x() > B.cols - ext - 1 || b.y() > B.rows - ext - 1) return -1;
  const int n = (2 * r + 1) * (2 * r + 1);
  thread_local std::vector<float> pa, pb;
  pa.resize(n); pb.resize(n);
  float ma = 0, mb = 0;
  int k = 0;
  for (int dy = -r; dy <= r; ++dy)
    for (int dx = -r; dx <= r; ++dx, ++k) {
      pa[k] = patch_flow::bilinear(A, a.x() + dx, a.y() + dy);
      const Vec2f q = b + M * Vec2f(dx, dy);
      pb[k] = patch_flow::bilinear(B, q.x(), q.y());
      ma += pa[k];
      mb += pb[k];
    }
  ma /= n;
  mb /= n;
  float saa = 0, sbb = 0, sab = 0;
  for (int i = 0; i < n; ++i) {
    const float u = pa[i] - ma, v = pb[i] - mb;
    saa += u * u;
    sbb += v * v;
    sab += u * v;
  }
  const float d = std::sqrt(saa * sbb);
  return d > 1e-6f ? sab / d : -1;
}

}  // namespace

ImagePtr makeTrackingImage(const cv::Mat& gray, int levels) {
  auto out = std::make_shared<TrackingImage>();
  out->patch_cache = std::make_shared<TrackingPatchCache>();
  out->gray = gray.isContinuous() ? gray : gray.clone();
  basalt::ManagedImage<uint16_t> im(gray.cols, gray.rows);
  for (int y = 0; y < gray.rows; ++y) {
    const uint8_t* p = gray.ptr<uint8_t>(y);
    for (int x = 0; x < gray.cols; ++x) im(x, y) = uint16_t(p[x]) << 8;
  }
  out->pyr.setFromImage(im, levels);
  return out;
}

bool TrackingImage::textured(const Vec2f& p, double tex_rel) {
  if (tex_rel <= 0) return true;
  if (min_eig.empty()) {
    cv::cornerMinEigenVal(gray, min_eig, 7);
    std::vector<float> v(min_eig.begin<float>(), min_eig.end<float>());
    const size_t k = static_cast<size_t>(0.95 * (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    eig_threshold = static_cast<float>(tex_rel) * v[k];
  }
  const int x = std::clamp(static_cast<int>(std::lround(p.x())), 0, gray.cols - 1);
  const int y = std::clamp(static_cast<int>(std::lround(p.y())), 0, gray.rows - 1);
  return min_eig.at<float>(y, x) > eig_threshold;
}

void trackPatches(const TrackingImage& src, const TrackingImage& dst, std::vector<FlowTrack>& tracks,
                  const FlowConfig& config) {
  trackPatchBatches(dst, {{&src, &tracks, config}});
}

void trackPatchBatches(const TrackingImage& dst, const std::vector<FlowBatch>& batches) {
  struct Work { const TrackingImage* source; FlowTrack* track; const FlowConfig* config; };
  std::vector<Work> work;
  for (const auto& batch : batches)
    for (auto& track : *batch.tracks) work.push_back({batch.source, &track, &batch.config});
  tbb::parallel_for(tbb::blocked_range<size_t>(0, work.size()), [&](const tbb::blocked_range<size_t>& range) {
    for (size_t i = range.begin(); i != range.end(); ++i) {
      const auto& src = *work[i].source;
      const auto& config = *work[i].config;
      FlowTrack& t = *work[i].track;
      const auto patches = config.cache_reference_patches && src.patch_cache
                               ? referencePatches(src, t.src, config.levels) : nullptr;
      Eigen::AffineCompact2f fwd;
      fwd.linear() = t.A;
      fwd.translation() = t.guess;
      t.ok = trackPoint(src.pyr, dst.pyr, t.src, fwd, config.levels, config.max_iterations, patches.get());
      if (t.ok) {
        Eigen::AffineCompact2f back;
        back.linear() = fwd.linear().inverse();
        back.translation() = t.src;
        t.ok = trackPoint(dst.pyr, src.pyr, fwd.translation(), back, config.levels, config.max_iterations) &&
               (back.translation() - t.src).squaredNorm() < config.max_recovered_dist2;
      }
      t.dst = fwd.translation();
      if (t.ok) t.zncc = zncc(src.gray, dst.gray, t.src, t.dst, fwd.linear(), config.zncc_radius);
    }
  });
}

std::vector<Vec2f> detectGridFast(const cv::Mat& gray, const std::vector<Vec2f>& existing, const DetectConfig& config) {
  const int P = config.grid_size;
  const int nx = gray.cols / P, ny = gray.rows / P;
  const int x_start = (gray.cols % P) / 2, y_start = (gray.rows % P) / 2;
  std::vector<int> occupied(nx * ny, 0);
  for (const Vec2f& p : existing) {
    const int cx = static_cast<int>(std::floor((p.x() - x_start) / P));
    const int cy = static_cast<int>(std::floor((p.y() - y_start) / P));
    if (cx >= 0 && cy >= 0 && cx < nx && cy < ny) occupied[cy * nx + cx] = 1;
  }
  std::vector<Vec2f> out;
  for (int cy = 0; cy < ny; ++cy)
    for (int cx = 0; cx < nx; ++cx) {
      if (occupied[cy * nx + cx]) continue;
      const int x = x_start + cx * P, y = y_start + cy * P;
      const cv::Mat sub = gray(cv::Rect(x, y, P, P));
      for (int threshold = config.max_threshold; threshold >= config.min_threshold; threshold /= 2) {
        std::vector<cv::KeyPoint> points;
        cv::FAST(sub, points, threshold);
        std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) { return a.response > b.response; });
        bool added = false;
        for (const auto& kp : points) {
          const float fx = x + kp.pt.x, fy = y + kp.pt.y;
          if (fx < config.border || fy < config.border || fx >= gray.cols - config.border ||
              fy >= gray.rows - config.border)
            continue;
          out.emplace_back(fx, fy);
          added = true;
          break;
        }
        if (added) break;
      }
    }
  return out;
}

Mat2f homographyJacobian(const Mat3& H, const Vec2& p) {
  const Vec3 q = H * p.homogeneous();
  Eigen::Matrix<double, 2, 3> J;
  J << 1 / q.z(), 0, -q.x() / (q.z() * q.z()), 0, 1 / q.z(), -q.y() / (q.z() * q.z());
  return (J * H.leftCols<2>()).cast<float>();
}

}  // namespace orthoslam
