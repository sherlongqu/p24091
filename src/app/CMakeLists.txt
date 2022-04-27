add_executable(edgevision
  main.cpp
  metrics.cpp
  overlay_renderer.cpp
)
target_link_libraries(edgevision PRIVATE edgevision_perception edgevision_cli)

if(EDGEVISION_ENABLE_TENSORRT)
  # main.cpp always builds the full pipeline; a stub build would only add noise.
  target_compile_definitions(edgevision PRIVATE EDGEVISION_WITH_TENSORRT=1)
endif()
