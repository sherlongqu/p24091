cmake_minimum_required(VERSION 3.16)
project(edgevision VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(EDGEVISION_ENABLE_TENSORRT "Build the TensorRT inference pipeline" ON)
option(EDGEVISION_ENABLE_ONNX "Build the ONNX -> TensorRT engine builder (needs Protobuf)" ON)
option(EDGEVISION_BUILD_TESTS "Build host-side unit tests" ON)
option(EDGEVISION_BUILD_PERCEPTION "Build the OpenCV camera and detector layer" ON)
option(EDGEVISION_BUILD_APP "Build the edgevision executable" ON)

add_compile_options(-Wall -Wextra -Wpedantic -Wno-unused-parameter)

find_package(yaml-cpp REQUIRED)

if(EDGEVISION_BUILD_PERCEPTION OR EDGEVISION_BUILD_APP)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio)
  message(STATUS "OpenCV: ${OpenCV_VERSION}")
endif()
message(STATUS "yaml-cpp: ${yaml-cpp_VERSION}")

add_subdirectory(src)
if(EDGEVISION_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
add_subdirectory(tools)
