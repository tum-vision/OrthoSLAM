#include <iostream>
#include <stdexcept>
#include "orthoslam/system.h"

namespace orthoslam {
struct BackgroundBATestAccess {
  static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
  }

  static std::unique_ptr<System> make() {
    Mat3 K = Mat3::Identity(); K(0,0) = K(1,1) = 400; K(0,2) = 320; K(1,2) = 240;
    SystemConfig cfg; cfg.dop_latency_frames = 0;
    auto s = std::make_unique<System>(K, 640, 480, cfg);
    for (int k = 0; k < 2; ++k) {
      Keyframe f; f.idx = k; f.frame = 10*k; f.t_ns = 1000000000LL*k;
      f.R = Mat3::Identity(); f.C = Vec3(k, 0, 0);
      s->kfs_.push_back(f);
      s->setFramePose(f.frame, f.R, f.C, k);
      s->traj_[f.frame].R_causal = f.R; s->traj_[f.frame].C_causal = f.C;
    }
    s->last_frame_ = 10;
    return s;
  }

  static void testDelayedCommit() {
    auto s = make();
    for (int i = 0; i < 2; ++i) {
      Landmark lm; lm.id = i; lm.src_kf = 1; lm.XY = Vec2(i+2, 0); lm.Z = 40;
      lm.anchored = i == 0; s->lms_.push_back(lm);
    }
    s->kfs_[1].obs_ids = {0,1}; s->kfs_[1].obs_px = {Vec2(1,2),Vec2(3,4)};
    s->background_observations_ = {{},{0,1}};
    auto result = make(); result->lms_ = s->lms_;
    const Mat3 R = Eigen::AngleAxisd(.2, Vec3::UnitZ()).toRotationMatrix();
    const Vec3 t(4, 5, 1);
    for (auto& f : result->kfs_) { f.C = R*f.C+t; f.R = R; }
    result->kfs_[1].obs_ids = {0}; result->kfs_[1].obs_px = {Vec2(1,2)};
    result->lms_[0].Z = 42; result->ba_updated_landmarks_.insert(0);
    result->backend_->initialize(0, SE3(Sophus::SO3d(R), t));
    result->backend_->addFrame(1, SE3(Sophus::SO3d(R), result->kfs_[1].C), true);
    result->backend_kfs_ = 2;
    std::promise<std::unique_ptr<System>> promise;
    s->background_job_ = promise.get_future();
    s->background_ba_ = true;
    s->background_started_ = std::chrono::steady_clock::now();
    s->pollBackgroundBA(false);
    check(s->background_revision_ == 0, "Unfinished job must not commit");

    // These arrive after the snapshot, before its result is published.
    Keyframe newer = s->kfs_[1]; newer.idx = 2; newer.frame = 20; newer.C = Vec3(2,0,0);
    s->kfs_.push_back(newer);
    s->setFramePose(20, newer.R, newer.C, 2);
    s->setFramePose(21, newer.R, Vec3(2.1,0,0), 2);
    s->traj_[21].R_causal = Mat3::Identity(); s->traj_[21].C_causal = Vec3(2.1,0,0);
    Landmark lm; lm.id = 2; lm.src_kf = 2; lm.XY = Vec2(2,3); lm.Z = 40;
    s->lms_.push_back(lm);
    s->kfs_[1].obs_ids.push_back(2); s->kfs_[1].obs_px.emplace_back(5,6);
    for (int64_t ts : {500000000LL,1500000000LL,2000000000LL}) {
      basalt::ImuData<double> imu; imu.t_ns = ts; s->imu_buffer_.push_back(imu);
    }
    promise.set_value(std::move(result));
    s->pollBackgroundBA(true);
    check(s->background_revision_ == 1, "Missing committed revision");
    check((s->kfs_[2].C-(R*Vec3(2,0,0)+t)).norm()<1e-10, "New keyframe did not follow correction");
    check((s->framePose(21).second-(R*Vec3(2.1,0,0)+t)).norm()<1e-10, "New non-keyframe did not follow correction");
    check((s->traj_[21].C_causal-Vec3(2.1,0,0)).norm()<1e-10, "Original output was overwritten");
    check(s->kfs_[1].obs_ids == std::vector<LandmarkId>({0,2}), "New observation lost or old outlier retained");
    check((s->lms_[0].XY-Vec2(2,0)).norm()==0 && s->lms_[0].Z==42, "Map XY changed or height missing");
    check((s->lms_[2].point()-(R*Vec3(2,3,40)+t)).norm()<1e-10, "New free point lost its host relation");
    check(s->imu_buffer_.size()==2 && s->imu_buffer_.front().t_ns==1500000000LL, "New IMU samples lost");
  }

  static void testRealWorkerAndFailure() {
    auto s = make();
    for (int i=0; i<50; ++i) {
      Landmark lm; lm.id=i; lm.anchored=true; lm.metric=true; lm.XY=Vec2((i%10-5)*2,(i/10-2)*2);
      lm.Z=35+.2*(i%7); lm.src_kf=0; s->lms_.push_back(lm);
      for (auto& k : s->kfs_) {
        Vec3 p=s->K_*(lm.point()-k.C);
        k.obs_ids.push_back(i); k.obs_px.push_back(p.head<2>()/p.z());
      }
    }
    s->startBackgroundBA();
    s->windowBA(); s->launchBackgroundBA();
    check(s->background_job_.valid(), "Worker not started");
    check(s->backend_kfs_==0 && s->backend_->keyframes().empty(), "Worker changed live backend before commit");
    s->background_dirty_=true;
    s->finishBackgroundBA();
    check(s->background_revision_==2 && !s->background_job_.valid() && !s->background_dirty_, "Final drain lost pending work");
    check(s->backend_kfs_==2 && !s->ba_updated_landmarks_.size(), "Worker results not isolated");
    std::promise<std::unique_ptr<System>> failure;
    s->background_job_=failure.get_future();
    failure.set_exception(std::make_exception_ptr(std::runtime_error("worker failure")));
    bool raised=false;
    try { s->pollBackgroundBA(true); } catch (const std::runtime_error&) { raised=true; }
    check(raised && s->background_revision_==2, "Worker failure must propagate without commit");
  }

  static void testPointAtInfinity() {
    auto s = make();
    Landmark lm; lm.id=0; lm.src_kf=0; lm.XY=Vec2(2,3); lm.Z=40;
    lm.triangulated=true; lm.metric=true; s->lms_.push_back(lm);
    s->backend_->initialize(0,SE3());
    s->backend_->addFreeLandmark(0,0,lm.point());
    auto& state=const_cast<WindowState&>(s->backend_->state());
    state.free_lms.at(0).inv_dist=0.;
    s->copyFreeLandmarksFromBackend();
    check(s->lms_[0].point().allFinite() && (s->lms_[0].point()-lm.point()).norm()==0,
          "Bearing at infinity corrupted saved Euclidean geometry");
    check(!s->lms_[0].alive && !s->lms_[0].metric && !s->lms_[0].triangulated,
          "Bearing at infinity remained a usable finite landmark");
    check(s->ba_updated_landmarks_.count(0)==1, "Retired landmark not marked for background transfer");
    state.free_lms.at(0).inv_dist=std::numeric_limits<double>::quiet_NaN();
    bool raised=false;
    try { s->copyFreeLandmarksFromBackend(); } catch (const std::runtime_error&) { raised=true; }
    check(raised,"Invalid inverse distance was mistaken for a bearing at infinity");
  }

  static void testBoundedMatching() {
    auto s=make();
    std::vector<MatchRequest> submitted;
    s->setMatchSubmitter([&](const MatchRequest& r) { submitted.push_back(r); });
    s->requestKeyframeMatch(0); s->requestKeyframeMatch(1); s->requestKeyframeMatch(1);
    check(submitted.size()==2 && s->outstanding_.size()==2, "Map request queue is not bounded");
    s->background_ba_=true;
    s->windowBA();
    check(!s->background_dirty_, "BA was scheduled before outstanding map control arrived");
    for(const auto& req : submitted) s->addResult(MatchResult{req.id,false,{},{}});
    std::promise<std::unique_ptr<System>> busy;
    s->background_job_=busy.get_future();
    s->pollMatches(false);
    check(s->outstanding_.size()==2 && s->results_.size()==2,
          "Map results must wait for the older optimization snapshot");
    // A promise-based future can be discarded here without launching a worker.
    s->background_job_={};
    s->finishBackgroundMatching();
    check(s->outstanding_.empty() && s->results_.empty(), "Final matcher drain lost results");
    s->requestKeyframeMatch(1);
    check(submitted.size()==3 && s->outstanding_.size()==1, "Completed requests did not free capacity");
    bool raised=false;
    try { s->finishBackgroundMatching(); } catch(const std::runtime_error&) { raised=true; }
    check(raised, "Missing matcher result was silently ignored");
  }

  static void testRepeatedRotationCorrections() {
    auto s=make();
    Keyframe newer=s->kfs_.back(); newer.idx=2; newer.frame=20;
    s->kfs_.push_back(newer);
    s->background_observations_={{},{}};
    for(int repeat=0;repeat<120;++repeat) {
      auto result=make();
      for(int k=0;k<2;++k) result->kfs_[k]=s->kfs_[k];
      // Simulate floating-point drift in the live reference to the snapshot.
      s->kfs_[1].R(0,0)+=1e-12;
      result->backend_->initialize(0,SE3());
      result->backend_->addFrame(1,SE3(),true);
      result->backend_kfs_=2;
      std::promise<std::unique_ptr<System>> ready;
      s->background_job_=ready.get_future();
      ready.set_value(std::move(result));
      s->pollBackgroundBA(true);
      for(const auto& k:s->kfs_)
        check((k.R.transpose()*k.R-Mat3::Identity()).norm()<1e-12 &&
              std::abs(k.R.determinant()-1)<1e-12, "Delayed rotations left SO(3)");
    }
  }
};
}

int main() {
  try {
    orthoslam::BackgroundBATestAccess::testDelayedCommit();
    orthoslam::BackgroundBATestAccess::testRealWorkerAndFailure();
    orthoslam::BackgroundBATestAccess::testPointAtInfinity();
    orthoslam::BackgroundBATestAccess::testBoundedMatching();
    orthoslam::BackgroundBATestAccess::testRepeatedRotationCorrections();
    std::cout << "Background BA correction, isolation, drain, and failure checks passed\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
