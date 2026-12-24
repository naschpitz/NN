cmake_minimum_required(VERSION 3.14)
project(NN LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Unified root build: component CMakeLists build their test suites here, while
# standalone consumer builds (e.g. NN-CLI pulling CNN) still skip dependency tests.
set(NN_ROOT_BUILD ON)

# Allow building only specific targets: 
#   cmake -DBUILD_ANN=ON -DBUILD_CNN=ON -DBUILD_NN_CLI=OFF -DBUILD_NN_SERVER=OFF ..
option(BUILD_ANN "Build ANN library" ON)
option(BUILD_CNN "Build CNN library" ON)
option(BUILD_NN_CLI "Build NN-CLI executable" ON)
option(BUILD_NN_SERVER "Build NN-Server executable" ON)

message(STATUS "NN Monorepo")
message(STATUS "  BUILD_ANN:      ${BUILD_ANN}")
message(STATUS "  BUILD_CNN:      ${BUILD_CNN}")
message(STATUS "  BUILD_NN_CLI:   ${BUILD_NN_CLI}")
message(STATUS "  BUILD_NN_SERVER:${BUILD_NN_SERVER}")

# Validation: dependencies must be enabled
if(BUILD_CNN AND NOT BUILD_ANN)
  message(FATAL_ERROR "CNN requires ANN. Set -DBUILD_ANN=ON or build from within CNN/ directly.")
endif()

# Common config/result structs + compiled sources shared across the monorepo.
# Created here when building from the root; component CMakeLists create it when built standalone.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/Common/CMakeLists.txt)
  add_subdirectory(Common)
endif()

# Dependencies are PUBLIC-linked, so order matters
if(BUILD_ANN)
  add_subdirectory(ANN)
endif()

if(BUILD_CNN)
  if(NOT BUILD_ANN)
    # CNN will pull in ANN via add_subdirectory
  endif()
  add_subdirectory(CNN)
endif()

if(BUILD_NN_CLI)
  add_subdirectory(NN-CLI)
endif()

if(BUILD_NN_SERVER)
  add_subdirectory(NN-Server)
endif()
