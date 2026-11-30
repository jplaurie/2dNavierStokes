cmake_minimum_required(VERSION 3.20)
project(NavierStokes2D VERSION 0.4.0 LANGUAGES C CXX)

find_package(Git QUIET)
set(NS2D_GIT_COMMIT "unknown")
set(NS2D_GIT_DIRTY "unknown")
if(Git_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE NS2D_GIT_COMMIT_CANDIDATE OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE NS2D_GIT_COMMIT_RESULT
    ERROR_QUIET)
  if(NS2D_GIT_COMMIT_RESULT EQUAL 0)
    set(NS2D_GIT_COMMIT "${NS2D_GIT_COMMIT_CANDIDATE}")
  endif()
  execute_process(COMMAND ${GIT_EXECUTABLE} status --porcelain
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE NS2D_GIT_STATUS OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE NS2D_GIT_STATUS_RESULT
    ERROR_QUIET)
  if(NS2D_GIT_STATUS_RESULT EQUAL 0)
    if(NS2D_GIT_STATUS STREQUAL "")
      set(NS2D_GIT_DIRTY "false")
    else()
      set(NS2D_GIT_DIRTY "true")
    endif()
  endif()
endif()

option(NS2D_OPENMP "Enable OpenMP and threaded FFTW" ON)
option(NS2D_MPI "Build the hybrid MPI/OpenMP backend" ON)
option(NS2D_CUDA "Build the CUDA/cuFFT backend" ON)
option(NS2D_HDF5 "Enable optional HDF5 field snapshots and exporter" ON)
option(NS2D_BACKEND_TESTS "Run MPI/CUDA integration tests (requires runtime access)" OFF)
set(NS2D_CUDA_ARCHITECTURES "" CACHE STRING "Optional CUDA architecture override")

find_path(FFTW_INCLUDE_DIR fftw3.h REQUIRED)
find_library(FFTW_LIBRARY NAMES fftw3 REQUIRED)
find_library(FFTW_THREADS_LIBRARY NAMES fftw3_threads)
if(NS2D_HDF5)
  find_package(HDF5 COMPONENTS C QUIET)
endif()

set(NS2D_COMMON_SOURCES
    src/parameters.cpp
    src/fftw_utils.cpp
    src/spectral.cpp
    src/hdf5_io.cpp
    src/diagnostics.cpp
    src/output.cpp
    src/output_transaction.cpp
    src/solver.cpp)

add_library(ns2d_common ${NS2D_COMMON_SOURCES})
target_include_directories(ns2d_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${FFTW_INCLUDE_DIR})
target_link_libraries(ns2d_common PUBLIC ${FFTW_LIBRARY})
target_compile_features(ns2d_common PUBLIC cxx_std_20)
target_compile_definitions(ns2d_common PUBLIC
  NS2D_VERSION="${PROJECT_VERSION}" NS2D_GIT_COMMIT="${NS2D_GIT_COMMIT}"
  NS2D_GIT_DIRTY="${NS2D_GIT_DIRTY}")
if(NS2D_HDF5 AND HDF5_FOUND)
  target_include_directories(ns2d_common PUBLIC ${HDF5_INCLUDE_DIRS})
  target_link_libraries(ns2d_common PUBLIC ${HDF5_LIBRARIES})
  target_compile_definitions(ns2d_common PUBLIC NS2D_HAVE_HDF5=1)
elseif(NS2D_HDF5)
  message(WARNING "HDF5 not found; HDF5 field output and exporter will not be available")
endif()

if(NS2D_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(ns2d_common PUBLIC OpenMP::OpenMP_CXX)
  endif()
endif()

set(NS2D_SERIAL_COMMON ns2d_common)
if(NS2D_OPENMP AND OpenMP_CXX_FOUND)
  add_library(ns2d_common_serial ${NS2D_COMMON_SOURCES})
  target_include_directories(ns2d_common_serial
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${FFTW_INCLUDE_DIR})
  target_link_libraries(ns2d_common_serial PUBLIC ${FFTW_LIBRARY})
  target_compile_features(ns2d_common_serial PUBLIC cxx_std_20)
  target_compile_definitions(ns2d_common_serial PUBLIC
    NS2D_VERSION="${PROJECT_VERSION}" NS2D_GIT_COMMIT="${NS2D_GIT_COMMIT}"
    NS2D_GIT_DIRTY="${NS2D_GIT_DIRTY}")
  if(NS2D_HDF5 AND HDF5_FOUND)
    target_include_directories(ns2d_common_serial PUBLIC ${HDF5_INCLUDE_DIRS})
    target_link_libraries(ns2d_common_serial PUBLIC ${HDF5_LIBRARIES})
    target_compile_definitions(ns2d_common_serial PUBLIC NS2D_HAVE_HDF5=1)
  endif()
  set(NS2D_SERIAL_COMMON ns2d_common_serial)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(ns2d_common PRIVATE -Wall -Wextra -Wpedantic)
  if(TARGET ns2d_common_serial)
    target_compile_options(ns2d_common_serial PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

function(configure_host_target target)
  target_link_libraries(${target} PRIVATE ns2d_common)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  if(FFTW_THREADS_LIBRARY)
    target_link_libraries(${target} PRIVATE ${FFTW_THREADS_LIBRARY})
    target_compile_definitions(${target} PRIVATE NS2D_HAVE_FFTW_THREADS=1)
  endif()
endfunction()

function(configure_serial_target target)
  target_link_libraries(${target} PRIVATE ${NS2D_SERIAL_COMMON})
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

add_executable(navier_stokes_cpu src/main.cpp src/backend_cpu.cpp)
configure_host_target(navier_stokes_cpu)
add_executable(navier_stokes_cpu_serial src/main.cpp src/backend_cpu.cpp)
configure_serial_target(navier_stokes_cpu_serial)

add_executable(ns2d_benchmark_cpu src/benchmark.cpp src/backend_cpu.cpp)
configure_host_target(ns2d_benchmark_cpu)
add_executable(ns2d_benchmark_cpu_serial src/benchmark.cpp src/backend_cpu.cpp)
configure_serial_target(ns2d_benchmark_cpu_serial)

if(NS2D_HDF5 AND HDF5_FOUND)
  add_executable(ns2d_hdf5_export src/hdf5_export.cpp)
  target_link_libraries(ns2d_hdf5_export PRIVATE ns2d_common)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ns2d_hdf5_export PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()
if(NOT FFTW_THREADS_LIBRARY)
  message(WARNING "FFTW threads library not found; CPU FFT plans remain single-threaded")
endif()

if(NS2D_MPI)
  find_package(MPI COMPONENTS CXX)
  find_path(FFTW_MPI_INCLUDE_DIR fftw3-mpi.h)
  find_library(FFTW_MPI_LIBRARY NAMES fftw3_mpi)
  if(MPI_CXX_FOUND AND FFTW_MPI_INCLUDE_DIR AND FFTW_MPI_LIBRARY)
    add_executable(navier_stokes_mpi src/main.cpp src/backend_mpi.cpp)
    target_include_directories(navier_stokes_mpi PRIVATE ${FFTW_MPI_INCLUDE_DIR})
    target_link_libraries(navier_stokes_mpi PRIVATE MPI::MPI_CXX ${FFTW_MPI_LIBRARY})
    configure_host_target(navier_stokes_mpi)
    add_executable(ns2d_benchmark_mpi src/benchmark.cpp src/backend_mpi.cpp)
    target_include_directories(ns2d_benchmark_mpi PRIVATE ${FFTW_MPI_INCLUDE_DIR})
    target_link_libraries(ns2d_benchmark_mpi PRIVATE MPI::MPI_CXX ${FFTW_MPI_LIBRARY})
    configure_host_target(ns2d_benchmark_mpi)
  else()
    message(WARNING "MPI and/or FFTW-MPI not found; navier_stokes_mpi will not be built")
  endif()
endif()

if(NS2D_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_executable(navier_stokes_cuda src/main.cpp src/backend_cuda.cu)
    add_executable(navier_stokes_cuda_mixed src/main.cpp src/backend_cuda.cu)
    add_executable(ns2d_benchmark_cuda src/benchmark.cpp src/backend_cuda.cu)
    add_executable(ns2d_benchmark_cuda_mixed src/benchmark.cpp src/backend_cuda.cu)
    target_link_libraries(navier_stokes_cuda PRIVATE ns2d_common CUDA::cudart CUDA::cufft)
    target_link_libraries(navier_stokes_cuda_mixed PRIVATE ns2d_common CUDA::cudart CUDA::cufft)
    target_link_libraries(ns2d_benchmark_cuda PRIVATE ns2d_common CUDA::cudart CUDA::cufft)
    target_link_libraries(ns2d_benchmark_cuda_mixed PRIVATE ns2d_common CUDA::cudart CUDA::cufft)
    target_compile_definitions(navier_stokes_cuda_mixed PRIVATE NS2D_CUDA_MIXED=1)
    target_compile_definitions(ns2d_benchmark_cuda_mixed PRIVATE NS2D_CUDA_MIXED=1)
    set(NS2D_CUDA_TARGETS navier_stokes_cuda navier_stokes_cuda_mixed
      ns2d_benchmark_cuda ns2d_benchmark_cuda_mixed)
    set_target_properties(${NS2D_CUDA_TARGETS}
      PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    if(NOT NS2D_CUDA_ARCHITECTURES STREQUAL "")
      set_target_properties(${NS2D_CUDA_TARGETS}
        PROPERTIES CUDA_ARCHITECTURES "${NS2D_CUDA_ARCHITECTURES}")
    endif()
  else()
    message(WARNING "CUDA toolkit not found; navier_stokes_cuda will not be built")
  endif()
endif()

include(CTest)
if(BUILD_TESTING)
  add_executable(ns2d_parameters_tests tests/parameters.cpp)
  configure_host_target(ns2d_parameters_tests)
  add_test(NAME parameter_parsing COMMAND ns2d_parameters_tests)

  add_executable(ns2d_numerics_tests tests/numerics.cpp src/backend_cpu.cpp)
  configure_host_target(ns2d_numerics_tests)
  add_test(NAME nonlinear_direct_dft COMMAND ns2d_numerics_tests)
  add_executable(ns2d_runtime_guard_tests tests/runtime_guards.cpp)
  configure_host_target(ns2d_runtime_guard_tests)
  add_test(NAME runtime_guards COMMAND ns2d_runtime_guard_tests)

  if(TARGET ns2d_hdf5_export)
    add_executable(ns2d_hdf5_failure_cpu src/main.cpp src/backend_cpu.cpp)
    configure_host_target(ns2d_hdf5_failure_cpu)
    target_compile_definitions(ns2d_hdf5_failure_cpu PRIVATE NS2D_HDF5_FAILURE_TEST=1)
    add_executable(ns2d_hdf5_guard_tests tests/hdf5_guards.cpp)
    configure_host_target(ns2d_hdf5_guard_tests)
    add_test(NAME hdf5_metadata_guards COMMAND ns2d_hdf5_guard_tests)
  endif()

  set(NS2D_SMOKE_DIR "${CMAKE_CURRENT_BINARY_DIR}/smoke")
  file(MAKE_DIRECTORY "${NS2D_SMOKE_DIR}")
  configure_file(tests/smoke.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/smoke.cmake" @ONLY)
  add_test(NAME cpu_output_smoke COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_BINARY_DIR}/smoke.cmake")
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    foreach(check IN ITEMS numerics output)
      add_test(NAME regression_${check} COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/regression.py ${check}
        --cpu $<TARGET_FILE:navier_stokes_cpu>)
    endforeach()
    foreach(solver IN ITEMS navier_stokes_cpu navier_stokes_cpu_serial)
      add_test(NAME diagnostic_sampling_${solver} COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostic_sampling.py --cpu $<TARGET_FILE:${solver}>)
    endforeach()
    add_test(NAME statistical_averaging COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/statistical_averaging.py)
    add_test(NAME benchmark_tooling COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark_tooling.py)
    if(TARGET ns2d_hdf5_export)
      add_test(NAME hdf5_output COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/hdf5_output.py
        --cpu $<TARGET_FILE:navier_stokes_cpu>
        --failure-cpu $<TARGET_FILE:ns2d_hdf5_failure_cpu>
        --exporter $<TARGET_FILE:ns2d_hdf5_export>)
    endif()
    if(NS2D_BACKEND_TESTS)
      foreach(backend IN ITEMS mpi cuda cuda_mixed)
        if(TARGET navier_stokes_${backend})
          set(numerics_target ns2d_numerics_tests_${backend})
          if(backend STREQUAL "mpi")
            add_executable(${numerics_target} tests/numerics.cpp src/backend_mpi.cpp)
            target_include_directories(${numerics_target} PRIVATE ${FFTW_MPI_INCLUDE_DIR})
            target_link_libraries(${numerics_target} PRIVATE MPI::MPI_CXX ${FFTW_MPI_LIBRARY})
            configure_host_target(${numerics_target})
            add_test(NAME nonlinear_convolution_${backend} COMMAND ${MPIEXEC_EXECUTABLE}
              ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:${numerics_target}> ${MPIEXEC_POSTFLAGS})
          else()
            add_executable(${numerics_target} tests/numerics.cpp src/backend_cuda.cu)
            target_link_libraries(${numerics_target} PRIVATE ns2d_common CUDA::cudart CUDA::cufft)
            set_target_properties(${numerics_target}
              PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
            if(NOT NS2D_CUDA_ARCHITECTURES STREQUAL "")
              set_target_properties(${numerics_target}
                PROPERTIES CUDA_ARCHITECTURES "${NS2D_CUDA_ARCHITECTURES}")
            endif()
            if(backend STREQUAL "cuda_mixed")
              target_compile_definitions(${numerics_target}
                PRIVATE NS2D_CUDA_MIXED=1 NS2D_TEST_MIXED=1)
            endif()
            add_test(NAME nonlinear_convolution_${backend} COMMAND ${numerics_target})
          endif()
          set_tests_properties(nonlinear_convolution_${backend}
            PROPERTIES LABELS "backend" TIMEOUT 120)
          set(launcher)
          if(backend STREQUAL "mpi")
            list(APPEND launcher --mpiexec ${MPIEXEC_EXECUTABLE}
              --mpi-numproc-flag=${MPIEXEC_NUMPROC_FLAG})
          endif()
          if(backend STREQUAL "cuda_mixed")
            list(APPEND launcher --tolerance 2e-7)
          endif()
          add_test(NAME regression_${backend} COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/regression.py backend
            --cpu $<TARGET_FILE:navier_stokes_cpu>
            --candidate $<TARGET_FILE:navier_stokes_${backend}> ${launcher})
          set_tests_properties(regression_${backend} PROPERTIES LABELS "backend" TIMEOUT 300)
          set(sample_launcher)
          if(backend STREQUAL "mpi")
            list(APPEND sample_launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS})
          endif()
          add_test(NAME diagnostic_sampling_${backend} COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostic_sampling.py
            --cpu $<TARGET_FILE:navier_stokes_cpu>
            --candidate ${sample_launcher} $<TARGET_FILE:navier_stokes_${backend}>)
          set_tests_properties(diagnostic_sampling_${backend} PROPERTIES LABELS "backend" TIMEOUT 300)
          if(backend MATCHES "^cuda")
            add_test(NAME diagnostic_sampling_${backend}_graph COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostic_sampling.py --cuda-graph
              --cpu $<TARGET_FILE:navier_stokes_cpu>
              --candidate $<TARGET_FILE:navier_stokes_${backend}>)
            set_tests_properties(diagnostic_sampling_${backend}_graph PROPERTIES LABELS "backend" TIMEOUT 300)
          endif()
        endif()
      endforeach()
    endif()
  else()
    message(WARNING "Python 3 not found; end-to-end regression tests will not be registered")
  endif()
endif()
