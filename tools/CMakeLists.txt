# Command line tools that need the full GPU pipeline.
if(TARGET edgevision_perception AND EDGEVISION_ENABLE_TENSORRT)
  add_executable(detector_bench detector_bench/main.cpp)
  target_link_libraries(detector_bench PRIVATE edgevision_perception edgevision_cli)

  if(EDGEVISION_WITH_ONNX)
    add_executable(engine_builder engine_builder/main.cpp)
    target_link_libraries(engine_builder PRIVATE edgevision_perception edgevision_cli)
  endif()
endif()

# Tracker demo only needs the core library: it replays synthetic detections and
# is how the association thresholds are tuned without a camera.
add_executable(tracker_demo tracker_demo/main.cpp)
target_link_libraries(tracker_demo PRIVATE edgevision_core edgevision_cli)
