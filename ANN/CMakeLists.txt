cmake_minimum_required(VERSION 3.14)
project(ANN LANGUAGES CXX)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Qt6 REQUIRED COMPONENTS Core Concurrent)
# Include OpenCLWrapper submodule as a subdirectory if not already included
# This allows ANN to be built standalone or as part of a larger project
if(NOT TARGET OpenCLWrapper)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/extern/OpenCLWrapper ${CMAKE_CURRENT_BINARY_DIR}/OpenCLWrapper)
endif()
add_library(ANN STATIC
  ANN_Core.hpp ANN_Core.cpp
  ANN_CoreSignals.hpp
  ANN_ActvFunc.hpp ANN_ActvFunc.cpp
  ANN_Utils.hpp ANN_Utils.cpp
  ANN_Worker.hpp ANN_Worker.cpp
  ANN_CoreCPU.hpp ANN_CoreCPU.cpp
  ANN_CoreCPUWorker.hpp ANN_CoreCPUWorker.cpp
  ANN_CoreGPU.hpp ANN_CoreGPU.cpp
  ANN_CoreGPUWorker.hpp ANN_CoreGPUWorker.cpp
  ANN_GPUBufferManager.hpp ANN_GPUBufferManager.cpp
  ANN_GPUKernelBuilder.hpp ANN_GPUKernelBuilder.cpp
  ANN_LayersConfig.hpp ANN_LayersConfig.cpp
  ANN_Types.hpp
  ANN_Parameters.hpp
  ANN_InputProvider.hpp
  ANN_Sample.hpp
  ANN_SampleProvider.hpp
  ANN_CoreConfig.hpp
  opencl/ANN_Defines.hpp.cl
  opencl/ANN_IdxHelper.cpp.cl
  opencl/ANN_ActvFunc.hpp.cl opencl/ANN_ActvFunc.cpp.cl
  opencl/ANN_Propagate.cpp.cl
  opencl/ANN_Backpropagate.cpp.cl
  opencl/ANN_Update.cpp.cl
  opencl/ANN_Loss.cpp.cl
  LICENSE.md
)
# PUBLIC: Consumers of ANN need access to ANN headers
target_include_directories(ANN PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# When building standalone (not from monorepo root), create NN_Common here so its
# compiled sources + include dir are available. When built from root, NN_Common already
# exists (root CMakeLists add_subdirectory(Common)), so this guard is a no-op.
if(NOT TARGET NN_Common AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../Common/CMakeLists.txt)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../Common ${CMAKE_CURRENT_BINARY_DIR}/Common)
endif()
# PUBLIC: Consumers of ANN will also need OpenCLWrapper (it's part of our public API)
# PRIVATE: Qt Concurrent is only used internally
target_link_libraries(ANN
  PUBLIC OpenCLWrapper
  PRIVATE Qt6::Concurrent
)
# NN_Common (Common config/result structs + compiled sources) is part of ANN's public API
# (ANN cores carry Common config types and link against NN_Common sources).
if(TARGET NN_Common)
  target_link_libraries(ANN PUBLIC NN_Common)
endif()
target_compile_definitions(ANN PRIVATE ANN_LIBRARY)
# --- Test executable ---
# Built when ANN is the top-level project (standalone build) or in the unified NN
# root build. Skipped when ANN is pulled in via add_subdirectory by a standalone
# consumer (CNN, NN-CLI, NN-Server), so those builds don't compile ANN's test suite.
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME OR NN_ROOT_BUILD)
add_executable(test_ann
  tests/test_main.cpp
  tests/test_actvfunc.cpp
  tests/test_utils.cpp
  tests/test_core_basic.cpp
  tests/test_core_basic2.cpp
  tests/test_core_features.cpp
  tests/test_core_features2.cpp
  tests/test_core_exact.cpp
  tests/test_core_exact2.cpp
  tests/test_serialization.cpp
  tests/test_gpu_basic.cpp
  tests/test_gpu_basic2.cpp
  tests/test_gpu_features.cpp
  tests/test_gpu_multigpu.cpp
  tests/test_gpu_exact.cpp
)
target_link_libraries(test_ann PRIVATE ANN Qt6::Core Qt6::Concurrent)
endif()
