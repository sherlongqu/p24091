# The perception library needs OpenCV for frame handling. TensorRT is optional
# so that the camera and preprocessing code can be compiled and exercised on a
# workstation that has no CUDA toolkit.
add_library(edgevision_perception STATIC
  src/perception/camera_source.cpp
  src/perception/capture_thread.cpp
  src/perception/histogram_appearance.cpp
  src/perception/preprocessor.cpp
)

target_include_directories(edgevision_perception PUBLIC
  $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
)

target_link_libraries(edgevision_perception PUBLIC
  edgevision_core
  ${OpenCV_LIBS}
)
target_include_directories(edgevision_perception PUBLIC ${OpenCV_INCLUDE_DIRS})

if(EDGEVISION_ENABLE_TENSORRT)
  find_package(CUDA REQUIRED)
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include/aarch64-linux-gnu /usr/include /usr/local/cuda/include)
  find_library(TENSORRT_LIBRARY nvinfer
    HINTS /usr/lib/aarch64-linux-gnu /usr/lib /usr/local/cuda/lib64)
  find_library(TENSORRT_PLUGIN_LIBRARY nvinfer_plugin
    HINTS /usr/lib/aarch64-linux-gnu /usr/lib /usr/local/cuda/lib64)

  if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "TensorRT was not found. Install JetPack or configure "
                        "with -DEDGEVISION_ENABLE_TENSORRT=OFF.")
  endif()

  target_sources(edgevision_perception PRIVATE
    src/perception/detector.cpp
    src/perception/postprocessor.cpp
    src/perception/trt_engine.cpp
  )
  find_package(CUDAToolkit REQUIRED)
  target_include_directories(edgevision_perception PUBLIC ${TENSORRT_INCLUDE_DIR} ${CUDA_INCLUDE_DIRS})
  target_link_libraries(edgevision_perception PUBLIC ${TENSORRT_LIBRARY} ${TENSORRT_PLUGIN_LIBRARY}
                                                    CUDA::cudart)
  target_compile_definitions(edgevision_perception PUBLIC EDGEVISION_WITH_TENSORRT=1)
endif()
