cmake_minimum_required(VERSION 3.20)
project(Fenice LANGUAGES C CXX)   # C: required by FindMPI's C component

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(FV_USE_OPENMP "Multi-threaded kernels (OpenMP)" ON)
option(FV_USE_MPI    "MPI domain decomposition (needs an MPI SDK, e.g. MS-MPI)" ON)
option(FV_BUILD_TESTS "Build the C++ unit tests" ON)
option(FV_BUILD_LAUNCHER "Build the start program of the Windows package" OFF)
option(FV_GPU       "The kernels of the graphics card (needs the compiler library of the CUDA toolkit; a run needs the driver alone)" OFF)
option(FV_WERROR     "Treat compiler warnings as errors (CI turns it on)" OFF)
option(FV_SANITIZE   "Address and undefined-behaviour checks (GCC / Clang; MSVC: address only)" OFF)

add_library(fenice_core STATIC
  src/CaseFile.cpp
  src/CaseCheck.cpp
  src/Core.cpp
  src/Geometry.cpp
  src/Surface.cpp
  src/CutCell.cpp
  src/CutCell3D.cpp
  src/CutWall.cpp
  src/CellCut.cpp
  src/CellCut3.cpp
  src/CutWall3.cpp
  src/SimulationLes.cpp
  src/Boundaries.cpp
  src/Schemes.cpp
  src/SchemesSimd.cpp
  src/Device.cpp
  src/DeviceCard.cpp
  src/DeviceFlow.cpp
  src/DeviceTables.cpp
  src/WallArrays.cpp
  src/SimulationDevice.cpp
  src/Physics.cpp
  src/DynamicLES.cpp
  src/TimeScheme.cpp
  src/SolutionMapping.cpp
  src/CellMesh.cpp
  src/CellFlux.cpp
  src/CellFluxResidual.cpp
  src/CellBlocks.cpp
  src/CellTiles.cpp
  src/CellSst.cpp
  src/CellAdvance.cpp
  src/CellRemesh.cpp
  src/CellParallel.cpp
  src/CellFetch.cpp
  src/CellShare.cpp
  src/CellParallelRemesh.cpp
  src/IO.cpp
  src/Params.cpp
  src/TestCases.cpp
  src/Switches.cpp
  src/Profile.cpp
  src/ThreadPlacement.cpp
  src/Unstructured.cpp
  src/UnstructuredMesh.cpp
  src/Simulation.cpp
  src/SimulationRestart.cpp
  src/SimulationRun.cpp
  src/Version.cpp
  src/ProjectRoot.cpp
)
# The commit of the sources, for --version and the run record (see cmake/version.cmake)
find_package(Git QUIET)
set(FV_VERSION_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/fv_version.hpp")
add_custom_target(fenice_version
  BYPRODUCTS "${FV_VERSION_HEADER}"
  COMMAND ${CMAKE_COMMAND} "-DGIT=${GIT_EXECUTABLE}" "-DROOT=${CMAKE_CURRENT_SOURCE_DIR}/.." "-DOUT=${FV_VERSION_HEADER}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.cmake"
  VERBATIM)
add_dependencies(fenice_core fenice_version)
target_include_directories(fenice_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(fenice_core PUBLIC include)
target_include_directories(fenice_core PRIVATE src)
# Vector kernels (AVX2 on x86-64, NEON on ARM64, which needs no flag; the file is empty elsewhere): on x86-64 the file is compiled for AVX2, the CPU check that guards it lives in
# Schemes.cpp. GCC / Clang: -mavx2 (FMA not enabled, so no multiply-add can be fused). MSVC: /arch:AVX2, without which MSVC mixes SSE
# and AVX code around the intrinsics (the viscous cell kernels were then slower than the scalar loops); /fp:precise keeps FMA
# contraction off (check with dumpbin /disasm for vfm).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  if(MSVC)
    set_source_files_properties(src/SchemesSimd.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/SchemesSimd.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
  endif()
endif()
# (SYSTEM: the vendored header is not ours to clean, so its warnings are not reported and FV_WERROR does not stop on them)
target_include_directories(fenice_core SYSTEM PRIVATE third_party/tomlplusplus)

# The graphics card: its kernels (src/DeviceKernels.cu and the files it reads) are compiled by apps/compile_kernels.cpp with the toolkit's compiler
# library, loaded by that program, and end up inside the solver, which loads the driver at run time: nothing of the toolkit is linked.
if(FV_GPU)
  set(FV_NVRTC "" CACHE FILEPATH "The compiler library of the CUDA toolkit (nvrtc64_*.dll, libnvrtc.so); empty: looked up in CUDA_PATH")
  if(NOT FV_NVRTC)
    file(TO_CMAKE_PATH "$ENV{CUDA_PATH}" FV_CUDA_PATH)
    file(GLOB FV_NVRTC_FOUND "${FV_CUDA_PATH}/bin/nvrtc64_*_0.dll" "${FV_CUDA_PATH}/lib64/libnvrtc.so")
    if(FV_NVRTC_FOUND)
      list(GET FV_NVRTC_FOUND 0 FV_NVRTC_FOUND)
      set(FV_NVRTC "${FV_NVRTC_FOUND}" CACHE FILEPATH "" FORCE)
    endif()
  endif()
  if(NOT EXISTS "${FV_NVRTC}")
    message(FATAL_ERROR "FV_GPU=ON needs the CUDA toolkit: set CUDA_PATH to its folder, or FV_NVRTC to its compiler library")
  endif()
  message(STATUS "Graphics card: kernels compiled with ${FV_NVRTC}")
  add_executable(compile_kernels apps/compile_kernels.cpp)
  target_link_libraries(compile_kernels PRIVATE ${CMAKE_DL_LIBS})
  set(FV_DEVICE_CODE "${CMAKE_CURRENT_BINARY_DIR}/generated/device_code.hpp")
  add_custom_command(OUTPUT "${FV_DEVICE_CODE}"
    COMMAND compile_kernels "${FV_NVRTC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/DeviceKernels.cu" "${FV_DEVICE_CODE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/include"
    DEPENDS compile_kernels src/DeviceKernels.cu src/DeviceKernels.hpp src/DeviceLoops.inl src/FlowKernels.inl src/WallKernels.inl src/SstKernels.inl src/WallFlow.inl src/WallTables.hpp src/FluxKernels.inl src/LaneOps.inl include/fv/KernelTypes.hpp include/fv/GhostStates.hpp
    COMMENT "Kernels of the graphics card" VERBATIM)
  target_sources(fenice_core PRIVATE "${FV_DEVICE_CODE}")
  target_compile_definitions(fenice_core PRIVATE FV_GPU)
  target_link_libraries(fenice_core PUBLIC ${CMAKE_DL_LIBS})
endif()

# TinyExpr (case-file expressions): C, built with the same strict floating point as the solver
add_library(fenice_tinyexpr STATIC third_party/tinyexpr/tinyexpr.c)
target_include_directories(fenice_tinyexpr PUBLIC third_party/tinyexpr)
if(MSVC)
  target_compile_options(fenice_tinyexpr PRIVATE /fp:precise /W0)
else()
  target_compile_options(fenice_tinyexpr PRIVATE -fno-fast-math -ffp-contract=off -w)
endif()
# Usual maths precedence: -a^2 = -(a^2) and a^b^c = a^(b^c) (TinyExpr's default would make
# exp(-x^2) an exp(+x^2)); a compile switch of the vendored, unmodified source
target_compile_definitions(fenice_tinyexpr PRIVATE TE_POW_FROM_RIGHT)
target_link_libraries(fenice_core PUBLIC fenice_tinyexpr)
# Project root: logo, cases/ folder, default results/ folder
get_filename_component(FV_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
target_compile_definitions(fenice_core PUBLIC FV_PROJECT_ROOT="${FV_ROOT}")
set(FV_TRACE_CELL "" CACHE STRING "Record file-mesh MUSCL stages around this zero-based cell (serial diagnostics)")
if(NOT FV_TRACE_CELL STREQUAL "")
  if(NOT FV_TRACE_CELL MATCHES "^(0|[1-9][0-9]*)$")
    message(FATAL_ERROR "FV_TRACE_CELL must be a nonnegative decimal index")
  endif()
  target_compile_definitions(fenice_core PUBLIC FV_TRACE_CELL=${FV_TRACE_CELL})
endif()

if(MSVC)
  # /fp:precise (no contraction / fast-math) keeps results bit-identical to the regression references
  target_compile_options(fenice_core PUBLIC /W3 /utf-8 /fp:precise /permissive-)
  target_compile_definitions(fenice_core PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
  # Optimisation comes from the build type (Release: -O3), so Debug builds stay debuggable
  target_compile_options(fenice_core PUBLIC -Wall -Wextra -fno-fast-math -ffp-contract=off)
endif()
if(FV_WERROR)
  if(MSVC)
    target_compile_options(fenice_core PUBLIC /WX)
  else()
    target_compile_options(fenice_core PUBLIC -Werror)
  endif()
endif()
if(FV_SANITIZE)
  # Reads past a halo, use after free, signed overflow, out-of-range shifts: what bit-equality with the references cannot see.
  # A finding stops the run (no recovery), so a test run under the checks either passes or fails.
  if(MSVC)
    target_compile_options(fenice_core PUBLIC /fsanitize=address)
  else()
    target_compile_options(fenice_core PUBLIC -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    target_link_options(fenice_core PUBLIC -fsanitize=address,undefined)
  endif()
endif()

if(FV_USE_OPENMP)
  if(APPLE AND NOT DEFINED OpenMP_CXX_FLAGS)
    # Apple clang ships no OpenMP runtime: use Homebrew's libomp when it is installed
    # (explicit -DOpenMP_CXX_FLAGS=... on the command line still take precedence)
    find_program(FV_BREW brew)
    if(FV_BREW)
      execute_process(COMMAND ${FV_BREW} --prefix libomp OUTPUT_VARIABLE FV_LIBOMP
                      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
    if(FV_LIBOMP AND EXISTS "${FV_LIBOMP}/lib/libomp.dylib")
      set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${FV_LIBOMP}/include" CACHE STRING "OpenMP flags")
      set(OpenMP_CXX_LIB_NAMES omp CACHE STRING "OpenMP libraries")
      set(OpenMP_omp_LIBRARY "${FV_LIBOMP}/lib/libomp.dylib" CACHE FILEPATH "Homebrew libomp")
    endif()
  endif()
  find_package(OpenMP COMPONENTS CXX)   # C++ only: no misleading "OpenMP_C not found"
  if(OpenMP_CXX_FOUND)
    target_link_libraries(fenice_core PUBLIC OpenMP::OpenMP_CXX)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      # MinGW: FindOpenMP lists no OpenMP libraries (the -fopenmp driver flag pulls in libgomp
      # itself), so the flag must also reach the link step or every omp_*/GOMP_* is undefined
      target_link_options(fenice_core PUBLIC -fopenmp)
    endif()
  else()
    message(WARNING "OpenMP not found: building single-threaded kernels (macOS: brew install libomp)")
  endif()
endif()

if(FV_USE_MPI)
  find_package(MPI COMPONENTS C)
  if(MPI_C_FOUND)
    target_link_libraries(fenice_core PUBLIC MPI::MPI_C)
    # Only the C API is used: keep mpi.h from pulling in the deprecated C++ bindings, which
    # Open MPI 4 / MPICH would then need libmpi_cxx for (undefined MPI::Comm::Comm() on Ubuntu 24.04)
    target_compile_definitions(fenice_core PUBLIC FV_USE_MPI OMPI_SKIP_MPICXX MPICH_SKIP_MPICXX)
    message(STATUS "MPI enabled: ${MPI_C_INCLUDE_DIRS}")
  else()
    message(WARNING "MPI SDK not found: building without MPI (install the MS-MPI SDK or set MSMPI_INC / MSMPI_LIB64)")
  endif()
endif()

add_executable(fenice apps/main.cpp)
target_link_libraries(fenice PRIVATE fenice_core)
if(MSVC)
  target_sources(fenice PRIVATE apps/utf8.manifest)   # file names and arguments in UTF-8
endif()

# Fenice.exe of the Windows package (cpp/package.ps1): starts the workbench with the package's own Python
if(WIN32 AND FV_BUILD_LAUNCHER)
  add_executable(fenice_launcher WIN32 apps/launcher.cpp apps/launcher.rc)
  set_target_properties(fenice_launcher PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

# Wall-time gate of the cell-based AMR (residual cost per cell, face engine vs uniform)
add_executable(bench_cellflux apps/bench_cellflux.cpp)
target_link_libraries(bench_cellflux PRIVATE fenice_core)

# Cost and bit fingerprint of the Riemann solvers
add_executable(bench_riemann apps/bench_riemann.cpp)
target_link_libraries(bench_riemann PRIVATE fenice_core)

if(FV_BUILD_TESTS)
  enable_testing()
  add_executable(bench_unstructured tests/bench_unstructured.cpp)
  target_link_libraries(bench_unstructured PRIVATE fenice_core)
  add_executable(fenice_tests tests/test_main.cpp tests/test_unstructured.cpp tests/test_core.cpp tests/test_periodic.cpp tests/test_casefile.cpp
    tests/test_amr_mesh.cpp tests/test_amr_physics.cpp tests/test_amr_remesh.cpp tests/test_amr_distributed.cpp
    tests/test_amr_octree.cpp tests/test_amr_octree_flux.cpp tests/test_amr_octree_advance.cpp
    tests/test_amr_octree_physics.cpp tests/test_amr_octree_remesh.cpp
    tests/test_amr_octree_distributed.cpp tests/test_amr_octree_io.cpp tests/test_cutcell.cpp tests/test_surface.cpp tests/test_symmetry.cpp tests/test_sst.cpp tests/test_sst3d.cpp tests/test_device.cpp)
  target_link_libraries(fenice_tests PRIVATE fenice_core)
  if(MSVC)
    target_sources(fenice_tests PRIVATE apps/utf8.manifest)
  endif()
  add_test(NAME fenice_unit_tests COMMAND fenice_tests)
endif()
