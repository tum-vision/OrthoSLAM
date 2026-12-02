// The two landmark types of the window.
#pragma once

#include <tuple>
#include <utility>

#include "orthoslam/common.h"

namespace orthoslam {

// Free landmark: Basalt's host-relative parametrization. The point in the host
// camera frame is unproject(direction) / inv_dist (stereographic bearing).
struct FreeLandmark {
  LandmarkId id = -1;
  FrameId host = -1;
  Vec2 direction = Vec2::Zero();
  double inv_dist = 0;
  std::map<FrameId, Vec2> obs;  // includes the host observation

  void backup() { backup_ = {direction, inv_dist}; }
  void restore() { std::tie(direction, inv_dist) = backup_; }

 private:
  std::pair<Vec2, double> backup_;
};

// Map-referenced landmark: a DOP cell, i.e. a vertical line at the cell centre
// xy. The state is a small XY correction (prior sigma_xy, the DOP error) and
// the height Z, so the world point is [xy + dxy, Z].
struct MapLandmark {
  LandmarkId id = -1;
  Vec2 xy = Vec2::Zero();
  Vec3 state = Vec3::Zero();  // dX, dY, Z
  double sigma_xy = 1.0;
  std::optional<std::pair<double, double>> z_prior;  // (height, sigma): DSM heights or a height anchor
  std::map<FrameId, Vec2> obs;  // observations in window frames only

  Vec3 point() const { return {xy[0] + state[0], xy[1] + state[1], state[2]}; }

  void backup() { backup_ = state; }
  void restore() { state = backup_; }

 private:
  Vec3 backup_ = Vec3::Zero();
};

}  // namespace orthoslam
