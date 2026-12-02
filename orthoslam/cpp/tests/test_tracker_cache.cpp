#include <chrono>
#include <iostream>
#include <stdexcept>
#include <opencv2/imgproc.hpp>
#include <tbb/global_control.h>
#include "orthoslam/tracker.h"

using namespace orthoslam;

int main() {
  tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 4);
  cv::Mat texture(480, 640, CV_8U);
  cv::RNG rng(1971); rng.fill(texture, cv::RNG::UNIFORM, 20, 235);
  cv::GaussianBlur(texture, texture, cv::Size(3,3), .6);
  std::vector<ImagePtr> sources;
  std::vector<std::vector<FlowTrack>> initial(6);
  for (int k=0; k<6; ++k) {
    sources.push_back(makeTrackingImage(texture, 3));
    for (int j=0; j<180; ++j) {
      FlowTrack t;
      t.src=Vec2f(18+(j%20)*30+.17f*k, 18+(j/20)*45+.13f*k);
      t.guess=t.src+Vec2f(2.25f,-1.5f);
      t.A << 1.001f, -.002f, .002f, 1.001f;
      initial[k].push_back(t);
    }
    for (const Vec2f p : {Vec2f(1,1), Vec2f(639,479)}) {
      FlowTrack t; t.src=p; t.guess=p; initial[k].push_back(t);
    }
  }
  FlowConfig uncached, cached;
  uncached.cache_reference_patches=false;
  double old_ms=0, new_ms=0;
  size_t checked=0;
  for (int repeat=0; repeat<6; ++repeat) {
    cv::Mat target;
    cv::Mat warp=(cv::Mat_<double>(2,3)<<1,0,2.25+.12*repeat,0,1,-1.5);
    cv::warpAffine(texture,target,warp,texture.size());
    auto dst=makeTrackingImage(target,3);
    auto a=initial, b=initial;
    auto start=std::chrono::steady_clock::now();
    for (int k=0;k<6;++k) trackPatches(*sources[k],*dst,a[k],uncached);
    auto middle=std::chrono::steady_clock::now();
    std::vector<FlowBatch> batches;
    for(int k=0;k<6;++k) batches.push_back({sources[k].get(),&b[k],cached});
    trackPatchBatches(*dst,batches);
    auto end=std::chrono::steady_clock::now();
    if(repeat) {
      old_ms+=std::chrono::duration<double,std::milli>(middle-start).count();
      new_ms+=std::chrono::duration<double,std::milli>(end-middle).count();
    }
    for(int k=0;k<6;++k) for(size_t j=0;j<a[k].size();++j) {
      const auto& x=a[k][j]; const auto& y=b[k][j];
      if(x.ok!=y.ok || (x.dst-y.dst).norm()>1e-5f || std::abs(x.zncc-y.zncc)>1e-6f)
        throw std::runtime_error("Cached/batched tracking changed a track or its validity");
      ++checked;
    }
  }
  std::cout << "Compared " << checked << " tracks, including image boundaries and six targets.\n"
            << "Mean tracking batch: uncached/separate=" << old_ms/5
            << " ms, cached/together=" << new_ms/5 << " ms\n";
}
