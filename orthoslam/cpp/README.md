# C++ estimator

The C++ code runs the per-frame tracker and sliding-window optimizer.
[pose_estimator.py](../pose_estimator.py) passes frames, sensor measurements,
and map correspondences through the Python bindings.

- [tracker.cpp](src/tracker.cpp) detects and tracks image features.
- [ortho.cpp](src/ortho.cpp) estimates poses from image-to-orthophoto matches.
- [system.cpp](src/system.cpp) manages keyframes, matches, and landmark lifetimes.
- [backend.cpp](src/backend.cpp) and [linearization.cpp](src/linearization.cpp)
  implement window bundle adjustment.
- [startup/](startup/) implements delayed map alignment of a local visual-inertial window.

Build the Python extensions with [scripts/build_cpp.sh](../../scripts/build_cpp.sh).
