// Independent implementation of Kume et al., CVIU 2015, Eqs. (4)-(8).
// Angles are in radians and map coordinates in metres. No robust loss or
// sensor factors are added. Each residual family uses its published mean.
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Indices = py::array_t<int, py::array::c_style | py::array::forcecast>;

struct Angular {
  double x, y, weight;
  template <typename T>
  bool operator()(const T* angle_axis, const T* center, const T* point,
                  T* residual) const {
    const T d[3] = {point[0]-center[0], point[1]-center[1], point[2]-center[2]};
    T p[3];
    ceres::AngleAxisRotatePoint(angle_axis, d, p);
    // atan2(sin, cos) gives the signed angle. Its square equals Eq. (6),
    // including points behind the camera, unlike ordinary pixel residuals.
    residual[0] = T(weight) * atan2(p[0]-T(x)*p[2], T(x)*p[0]+p[2]);
    residual[1] = T(weight) * atan2(p[1]-T(y)*p[2], T(y)*p[1]+p[2]);
    return true;
  }
};

struct Horizontal {
  double x, y, weight;
  template <typename T> bool operator()(const T* point, T* residual) const {
    residual[0] = T(weight)*(point[0]-T(x));
    residual[1] = T(weight)*(point[1]-T(y));
    return true;
  }
};

py::dict optimize(Array rotations, Array centers, Array points,
                  Indices cameras, Indices point_ids, Array rays,
                  Indices map_ids, Array map_xy, double omega,
                  int max_iterations, int threads) {
  if(rotations.ndim()!=2 || rotations.shape(1)!=3 ||
     centers.ndim()!=2 || centers.shape(1)!=3 ||
     rotations.shape(0)!=centers.shape(0) || points.ndim()!=2 || points.shape(1)!=3 ||
     cameras.ndim()!=1 || point_ids.ndim()!=1 || cameras.size()!=point_ids.size() ||
     rays.ndim()!=2 || rays.shape(0)!=cameras.size() || rays.shape(1)!=2 ||
     map_ids.ndim()!=1 || map_xy.ndim()!=2 || map_xy.shape(1)!=2 ||
     map_xy.shape(0)!=map_ids.size() || cameras.size()==0 || map_ids.size()==0 ||
     centers.shape(0)<1 || points.shape(0)<1 || !std::isfinite(omega) || omega<=0 ||
     max_iterations<1 || threads<1)
    throw std::invalid_argument("Invalid Kume BA input shapes or settings");
  std::vector<double> r(rotations.data(), rotations.data()+rotations.size());
  std::vector<double> c(centers.data(), centers.data()+centers.size());
  std::vector<double> p(points.data(), points.data()+points.size());
  for(const auto* data : {&r,&c,&p}) for(double v:*data)
    if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite initial state");
  for(auto& a : {rays,map_xy}) for(ssize_t i=0;i<a.size();++i)
    if(!std::isfinite(a.data()[i])) throw std::invalid_argument("Nonfinite measurement");
  ceres::Problem problem;
  auto ci=cameras.unchecked<1>(), pi=point_ids.unchecked<1>(), mi=map_ids.unchecked<1>();
  auto uv=rays.unchecked<2>(), xy=map_xy.unchecked<2>();
  const double wi=1./std::sqrt(double(cameras.size()));
  const double wm=std::sqrt(omega/double(map_ids.size()));
  std::vector<bool> used_c(c.size()/3), used_p(p.size()/3);
  for(ssize_t i=0;i<cameras.size();++i) {
    if(ci(i)<0 || ci(i)>=centers.shape(0) || pi(i)<0 || pi(i)>=points.shape(0))
      throw std::invalid_argument("Image observation index out of range");
    auto* cost=new ceres::AutoDiffCostFunction<Angular,2,3,3,3>(
      new Angular{uv(i,0),uv(i,1),wi});
    problem.AddResidualBlock(cost,nullptr,r.data()+3*ci(i),c.data()+3*ci(i),p.data()+3*pi(i));
    used_c[ci(i)]=true; used_p[pi(i)]=true;
  }
  for(ssize_t i=0;i<map_ids.size();++i) {
    if(mi(i)<0 || mi(i)>=points.shape(0) || !used_p[mi(i)])
      throw std::invalid_argument("Map point has no perspective observation");
    auto* cost=new ceres::AutoDiffCostFunction<Horizontal,2,3>(
      new Horizontal{xy(i,0),xy(i,1),wm});
    problem.AddResidualBlock(cost,nullptr,p.data()+3*mi(i));
  }
  // XY map control leaves one exact common vertical-translation gauge.
  // Fix only the first observed camera's height, without adding a height term.
  for(size_t i=0;i<used_c.size();++i) if(used_c[i]) {
    problem.SetManifold(c.data()+3*i,new ceres::SubsetManifold(3,{2}));
    break;
  }
  ceres::Solver::Options opt;
  opt.max_num_iterations=max_iterations;
  opt.num_threads=threads;
  opt.linear_solver_type=ceres::SPARSE_SCHUR;
  opt.function_tolerance=1e-8;
  opt.gradient_tolerance=1e-12;
  opt.parameter_tolerance=1e-10;
  opt.logging_type=ceres::SILENT;
  opt.linear_solver_ordering=std::make_shared<ceres::ParameterBlockOrdering>();
  for(size_t i=0;i<used_p.size();++i) if(used_p[i]) opt.linear_solver_ordering->AddElementToGroup(p.data()+3*i,0);
  for(size_t i=0;i<used_c.size();++i) if(used_c[i]) {
    opt.linear_solver_ordering->AddElementToGroup(r.data()+3*i,1);
    opt.linear_solver_ordering->AddElementToGroup(c.data()+3*i,1);
  }
  ceres::Solver::Summary summary;
  {py::gil_scoped_release release; ceres::Solve(opt,&problem,&summary);}
  auto copy=[](const std::vector<double>& a) {
    py::array_t<double> out({ssize_t(a.size()/3),ssize_t(3)});
    std::copy(a.begin(),a.end(),out.mutable_data()); return out;
  };
  py::dict out;
  out["rotvec_wc"]=copy(r);out["C"]=copy(c);out["X"]=copy(p);
  out["usable"]=summary.IsSolutionUsable();
  out["converged"]=(summary.termination_type==ceres::CONVERGENCE);
  out["initial_energy"]=2*summary.initial_cost;out["final_energy"]=2*summary.final_cost;
  out["iterations"]=summary.iterations.size();out["time_s"]=summary.total_time_in_seconds;
  out["report"]=summary.BriefReport();return out;
}

PYBIND11_MODULE(_kume2015,m) {
  m.def("optimize",&optimize,py::arg("rotations"),py::arg("centers"),py::arg("points"),
        py::arg("cameras"),py::arg("point_ids"),py::arg("rays"),py::arg("map_ids"),
        py::arg("map_xy"),py::arg("omega")=1e-5,py::arg("max_iterations")=100,py::arg("threads")=4);
}
