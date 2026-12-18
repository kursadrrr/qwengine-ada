# Modified for qwengine-ada / qwengine-a100 (Ampere sm_80, Ada sm_89, Blackwell sm_120a support). See NOTICE.
cmake_minimum_required(VERSION 3.28)

# Support NVIDIA Ampere (80), Ada Lovelace (89, default for qwengine-ada), and Blackwell (120a).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA architectures to build (80, 89, or 120a)")
endif()
if(NOT (CMAKE_CUDA_ARCHITECTURES STREQUAL "80" OR CMAKE_CUDA_ARCHITECTURES STREQUAL "89" OR CMAKE_CUDA_ARCHITECTURES STREQUAL "120a"))
  message(FATAL_ERROR
    "qwengine supports CMAKE_CUDA_ARCHITECTURES=80 (Ampere), 89 (Ada), or 120a (Blackwell); got "
    "'${CMAKE_CUDA_ARCHITECTURES}'")
endif()

project(qwengine LANGUAGES C CXX CUDA)

if(CMAKE_CUDA_ARCHITECTURES STREQUAL "120a")
  add_compile_definitions(QWENGINE_ENABLE_PDL=1 QWENGINE_TARGET_SM_120A=1)
elseif(CMAKE_CUDA_ARCHITECTURES STREQUAL "89")
  add_compile_definitions(QWENGINE_ENABLE_PDL=0 QWENGINE_TARGET_SM_89=1)
else()
  add_compile_definitions(QWENGINE_ENABLE_PDL=0 QWENGINE_TARGET_SM_80=1)
endif()

# Enable host AVX-512 (incl. VBMI/BF16 on Zen 4 / 7950X3D) when compiling native C++ MoE/PLE kernels.
option(QWENGINE_HOST_NATIVE "Enable -march=native for CPU offload kernels" ON)
if(QWENGINE_HOST_NATIVE)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
endif()

option(QWENGINE_BUILD_TESTS "Build qwengine tests" OFF)
option(QWENGINE_BUILD_BENCH "Build qwengine-bench" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS qwengine_link=1)
  set(CMAKE_JOB_POOL_LINK qwengine_link)
endif()

include(cmake/Dependencies.cmake)

add_subdirectory(src)
add_subdirectory(apps)
if(QWENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
