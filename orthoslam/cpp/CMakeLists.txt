# Native OrthoSLAM estimator and Python extension.
cmake_minimum_required(VERSION 3.16)
project(orthoslam_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif ()

set(BASALT ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/basalt CACHE PATH "Basalt source tree")
set(BASALT_HEADERS ${BASALT}/thirdparty/basalt-headers)

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(TBB REQUIRED)

add_library(orthoslam STATIC
  src/backend.cpp
  src/linearization.cpp
  ${BASALT}/src/vi_estimator/marg_helper.cpp)
target_include_directories(orthoslam SYSTEM PUBLIC
  ${BASALT}/include
  ${BASALT_HEADERS}/include
  ${BASALT_HEADERS}/thirdparty/Sophus
  ${BASALT_HEADERS}/thirdparty/cereal/include)
target_include_directories(orthoslam PUBLIC include)
target_link_libraries(orthoslam PUBLIC Eigen3::Eigen TBB::tbb)
target_compile_options(orthoslam PRIVATE -Wall -Wextra)

# Front-end, DOP integration and the full system (needs OpenCV: FAST, min-eigenvalue texture).
find_package(OpenCV REQUIRED COMPONENTS core imgproc features2d)
add_library(orthoslam_system_lib STATIC
  src/ortho.cpp
  src/tracker.cpp
  src/system.cpp)
target_include_directories(orthoslam_system_lib SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(orthoslam_system_lib PUBLIC orthoslam ${OpenCV_LIBS})
target_compile_options(orthoslam_system_lib PRIVATE -Wall -Wextra)

enable_testing()
add_executable(test_backend tests/test_backend.cpp)
target_link_libraries(test_backend PRIVATE orthoslam)
add_test(NAME test_backend COMMAND test_backend)
add_executable(test_background_ba tests/test_background_ba.cpp)
target_link_libraries(test_background_ba PRIVATE orthoslam_system_lib)
add_test(NAME test_background_ba COMMAND test_background_ba)
add_executable(test_tracker_cache tests/test_tracker_cache.cpp)
target_link_libraries(test_tracker_cache PRIVATE orthoslam_system_lib)
add_test(NAME test_tracker_cache COMMAND test_tracker_cache)

# Python extension used by the inference pipeline.
find_package(pybind11 CONFIG REQUIRED)
if (pybind11_FOUND)
  set(ORTHOSLAM_PYTHON_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH
      "Directory for the Python extension modules")
  pybind11_add_module(orthoslam_system python/system_bindings.cpp)
  target_link_libraries(orthoslam_system PRIVATE orthoslam_system_lib)
  set_target_properties(orthoslam_system PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${ORTHOSLAM_PYTHON_OUTPUT_DIR})
  # TBB and OpenCV from the conda environment on nodes without system copies.
  if (DEFINED ENV{CONDA_PREFIX})
    set_target_properties(orthoslam_system PROPERTIES BUILD_RPATH "$ENV{CONDA_PREFIX}/lib")
  endif ()
endif ()

# The delayed initializer reuses the VIO window when it aligns to the map.
if (pybind11_FOUND)
  add_library(orthoslam_delayed_lib STATIC
    startup/src/backend.cpp
    startup/src/system.cpp
    startup/src/tracker.cpp
    src/ortho.cpp
    src/linearization.cpp
    ${BASALT}/src/vi_estimator/marg_helper.cpp)
  target_include_directories(orthoslam_delayed_lib BEFORE PUBLIC startup/include)
  target_include_directories(orthoslam_delayed_lib PUBLIC include)
  target_include_directories(orthoslam_delayed_lib SYSTEM PUBLIC
    ${BASALT}/include
    ${BASALT_HEADERS}/include
    ${BASALT_HEADERS}/thirdparty/Sophus
    ${BASALT_HEADERS}/thirdparty/cereal/include
    ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(orthoslam_delayed_lib PUBLIC Eigen3::Eigen TBB::tbb ${OpenCV_LIBS})
  pybind11_add_module(_delayed_system startup/bindings.cpp)
  target_link_libraries(_delayed_system PRIVATE orthoslam_delayed_lib)
  set_target_properties(_delayed_system PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${ORTHOSLAM_PYTHON_OUTPUT_DIR})
  if (DEFINED ENV{CONDA_PREFIX})
    set_target_properties(_delayed_system PROPERTIES BUILD_RPATH "$ENV{CONDA_PREFIX}/lib")
  endif ()
endif ()
