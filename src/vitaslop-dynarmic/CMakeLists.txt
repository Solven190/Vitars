cmake_minimum_required(VERSION 3.20)
project(vitaslop_dynarmic CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Shim/Dynarmic archives are linked into the Android cdylib.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Dynarmic (Solven190/Vitaks, our fork of Vita3K/dynarmic, pinned
# 430868df) supplied by build.rs via VITARS_DYNARMIC_DIR, defaulting to
# the third_party/dynarmic submodule. Boost headers come from the pinned
# Vitars shim.
if(NOT DEFINED ENV{VITARS_DYNARMIC_DIR})
    message(FATAL_ERROR "Set VITARS_DYNARMIC_DIR to the pinned Dynarmic checkout")
endif()
set(DYNARMIC_TESTS OFF CACHE BOOL "" FORCE)
set(DYNARMIC_FRONTENDS "A32" CACHE STRING "" FORCE)
set(DYNARMIC_USE_BUNDLED_EXTERNALS ON CACHE BOOL "" FORCE)
set(DYNARMIC_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BoostHeaders.cmake)
add_subdirectory($ENV{VITARS_DYNARMIC_DIR} dynarmic-build)
add_library(vitars_dynarmic_shim STATIC shim/dynarmic_shim.cpp)
target_include_directories(vitars_dynarmic_shim PUBLIC shim)
target_link_libraries(vitars_dynarmic_shim PUBLIC dynarmic)
add_executable(shim_test shim/shim_test.cpp)
target_link_libraries(shim_test PRIVATE vitars_dynarmic_shim)
