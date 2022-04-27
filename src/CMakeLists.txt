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

add_library(edgevision_cli STATIC
  src/app/command_line.cpp
)
target_include_directories(edgevision_cli PUBLIC
  $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
)

# The unit tests on a workstation do not need CUDA, TensorRT or OpenCV, which
# keeps `ctest` usable on a laptop while the device build enables everything.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/perception)
  add_subdirectory(perception)
endif()
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/app)
  add_subdirectory(app)
endif()
