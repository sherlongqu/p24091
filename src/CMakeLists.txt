add_library(edgevision_core STATIC
  src/core/config.cpp
  src/core/geometry.cpp
  src/core/hungarian.cpp
  src/core/logging.cpp
  src/tracker/appearance.cpp
  src/tracker/deep_sort_tracker.cpp
  src/tracker/kalman_filter.cpp
)

target_include_directories(edgevision_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(edgevision_core PUBLIC yaml-cpp)

# The unit tests on a workstation do not need CUDA, TensorRT or OpenCV, which
# keeps `ctest` usable on a laptop while the device build enables everything.
add_subdirectory(perception)
add_subdirectory(app)
