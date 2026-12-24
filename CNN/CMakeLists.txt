cmake_minimum_required(VERSION 3.14)

project(CNN LANGUAGES CXX)

set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Qt6 REQUIRED COMPONENTS Core Concurrent)

# Include OpenCLWrapper submodule as a subdirectory if not already included
if(NOT TARGET OpenCLWrapper)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/extern/OpenCLWrapper ${CMAKE_CURRENT_BINARY_DIR}/OpenCLWrapper)
endif()

# Include ANN submodule as a subdirectory if not already included
if(NOT TARGET ANN)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ANN ${CMAKE_CURRENT_BINARY_DIR}/ANN)
endif()

add_library(CNN STATIC
  CNN_Core.hpp CNN_Core.cpp
  CNN_CoreSignals.hpp
  CNN_Worker.hpp CNN_Worker.cpp
  CNN_CoreCPU.hpp CNN_CoreCPU.cpp
  CNN_CoreCPUWorker.hpp CNN_CoreCPUWorker.cpp
  CNN_CoreGPU.hpp CNN_CoreGPU.cpp
  CNN_CoreGPUWorkerConfig.hpp CNN_CoreGPUWorkerConfig.cpp
  CNN_CoreGPUWorker.hpp CNN_CoreGPUWorker.cpp
  CNN_GPUBufferManager.hpp CNN_GPUBufferManager.cpp
  CNN_GPUKernelBuilder.hpp CNN_GPUKernelBuilder.cpp
  opencl/CNN_Defines.hpp.cl
  opencl/CNN_Propagate.cpp.cl
  opencl/CNN_Backpropagate.cpp.cl
  opencl/CNN_Update.cpp.cl
  opencl/CNN_Bridge.cpp.cl
  opencl/CNN_Normalization.cpp.cl
  opencl/CNN_GlobalAvgPool.cpp.cl
  opencl/CNN_GlobalDualPool.cpp.cl
  opencl/CNN_Residual.cpp.cl
  CNN_Types.hpp
  CNN_Shape3D.hpp CNN_Shape3D.cpp
  CNN_Tensor3D.hpp CNN_Tensor3D.cpp
  CNN_SlidingStrategy.hpp CNN_SlidingStrategy.cpp
  CNN_PoolType.hpp CNN_PoolType.cpp
  CNN_LayersConfig.hpp CNN_LayersConfig.cpp
  CNN_CoreConfig.hpp
  CNN_Parameters.hpp
  CNN_Conv2DParameters.hpp
  CNN_NormParameters.hpp
  CNN_InputProvider.hpp
  CNN_Sample.hpp
  CNN_SampleProvider.hpp
  CNN_Conv2D.hpp CNN_Conv2D.cpp
  CNN_ReLU.hpp CNN_ReLU.cpp
  CNN_Pool.hpp CNN_Pool.cpp
  CNN_Flatten.hpp CNN_Flatten.cpp
  CNN_GlobalAvgPool.hpp CNN_GlobalAvgPool.cpp
  CNN_GlobalDualPool.hpp CNN_GlobalDualPool.cpp
  CNN_Residual.hpp CNN_Residual.cpp
  CNN_Normalization.hpp CNN_Normalization.cpp
)

# PUBLIC: Consumers of CNN need access to CNN headers
target_include_directories(CNN PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# NN_Common (Common config/result structs) is created by ANN's standalone fallback above
# (ANN is pulled in via add_subdirectory at line 20) or by the monorepo root. Its PUBLIC
# include dir + compiled sources propagate to CNN transitively via ANN's PUBLIC link.

# PUBLIC: Consumers of CNN will also need ANN and OpenCLWrapper
# PRIVATE: Qt Concurrent is only used internally
target_link_libraries(CNN
  PUBLIC ANN
  PUBLIC OpenCLWrapper
  PRIVATE Qt6::Concurrent
)

target_compile_definitions(CNN PRIVATE CNN_LIBRARY)




# Test executable
# Built when CNN is the top-level project (standalone build) or in the unified NN
# root build. Skipped when CNN is pulled in via add_subdirectory by a standalone
# consumer (NN-CLI, NN-Server), so those builds don't compile CNN's test suite.
if(CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME OR NN_ROOT_BUILD)
add_executable(test_cnn
  tests/test_main.cpp
  tests/test_cpu_conv2d.cpp
  tests/test_cpu_layers.cpp
  tests/test_cpu_layers2.cpp
  tests/test_cpu_instancenorm.cpp
  tests/test_cpu_batchnorm.cpp
  tests/test_cpu_globalavgpool.cpp
  tests/test_cpu_globaldualpool.cpp
  tests/test_cpu_residual.cpp
  tests/test_cpu_integration_basic.cpp
  tests/test_cpu_integration_basic2.cpp
  tests/test_cpu_integration_basic3.cpp
  tests/test_cpu_integration_globalpool.cpp
  tests/test_cpu_integration_residual.cpp
  tests/test_cpu_integration_costfunc.cpp
  tests/test_cpu_integration_exact.cpp
  tests/test_cpu_integration_batchnorm.cpp
  tests/test_gpu_basic.cpp
  tests/test_gpu_basic2.cpp
  tests/test_gpu_basic3.cpp
  tests/test_gpu_basic4.cpp
  tests/test_gpu_globalpool.cpp
  tests/test_gpu_multigpu.cpp
  tests/test_gpu_multigpu2.cpp
  tests/test_gpu_exact.cpp
  tests/test_gpu_exact_globalpool.cpp
  tests/test_gpu_exact_bn.cpp
  tests/test_gpu_batchnorm.cpp
  tests/test_gpu_batchnorm2.cpp
  tests/test_gpu_predict_stop.cpp
  tests/test_cpu_predict_stop.cpp
  tests/test_cpu_multithread.cpp
  tests/test_cpu_float.cpp
)
target_link_libraries(test_cnn PRIVATE CNN)

# GCC 13 -Wstringop-overread false positive: fires on std::vector copy inside
# ConvParameters<T>'s implicit copy ctor (GCC loses track of heap-allocated size).
target_compile_options(test_cnn PRIVATE -Wno-stringop-overread)
endif()
