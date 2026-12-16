cmake_minimum_required(VERSION 3.30)
project(heir_cyclops_bootstrap_target_level LANGUAGES C CXX ASM)
set(CMAKE_CXX_STANDARD 20)
if(NOT CYCLOPS_SOURCE_DIR OR NOT HEIR_BIN_DIR OR NOT CYCLOPS_PLANNER_DIR)
  message(FATAL_ERROR
    "Set CYCLOPS_SOURCE_DIR, HEIR_BIN_DIR and CYCLOPS_PLANNER_DIR")
endif()
# The CPU and GPU runtimes define the same Cyclops symbols, so each side is a
# separate configure: run_bootstrap_target_level_e2e.sh builds both.
option(BOOTSTRAP_SERVER "Build the GPU server instead of the CPU client" OFF)
get_filename_component(HEIR_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

if(BOOTSTRAP_SERVER)
  set(BUILD_UNITTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_BENCH OFF CACHE BOOL "" FORCE)
  set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  # BootContext is in the extension library.
  set(ENABLE_EXTENSION ON CACHE BOOL "" FORCE)
  set(ENABLE_NN OFF CACHE BOOL "" FORCE)
  find_package(CUDAToolkit REQUIRED)
  add_subdirectory("${CYCLOPS_SOURCE_DIR}" cyclops)
  # CUDA 13 installs cuda/std under a separate CCCL include root.
  foreach(cuda_include IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(IS_DIRECTORY "${cuda_include}/cccl")
      target_include_directories(cyclops SYSTEM PUBLIC "${cuda_include}/cccl")
    endif()
  endforeach()
  # Cyclops uses quadmath.h, which Clang does not search for in GCC's private
  # include directory. Keep those headers after Clang's own.
  foreach(link_dir IN LISTS CMAKE_CXX_IMPLICIT_LINK_DIRECTORIES)
    if(EXISTS "${link_dir}/include/quadmath.h")
      target_compile_options(cyclops PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:-idirafter${link_dir}/include>")
      break()
    endif()
  endforeach()
  set(side server)
  set(runtime cyclops CUDA::cudart)
else()
  set(BUILD_CLIENT_TEST OFF CACHE BOOL "" FORCE)
  set(BUILD_CLIENT_BENCH OFF CACHE BOOL "" FORCE)
  add_subdirectory("${CYCLOPS_SOURCE_DIR}/client" cyclops)
  set(side client)
  set(runtime cyclops_client)
endif()

set(model "${CMAKE_CURRENT_SOURCE_DIR}/two_levels.mlir")
set(family "${HEIR_ROOT}/tests/Parameters/cyclops/param_35.json")
set(out "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${out}")
# The management is given in the model, so the pipeline skips arithmetization.
add_custom_command(
  OUTPUT "${out}/two_levels_emitc.mlir"
  # heir-opt loads Cyclops' planner library from the library path.
  COMMAND "${CMAKE_COMMAND}" -E env
    "LD_LIBRARY_PATH=${CYCLOPS_PLANNER_DIR}"
    "DYLD_LIBRARY_PATH=${CYCLOPS_PLANNER_DIR}"
    "${HEIR_BIN_DIR}/heir-opt" "${model}"
    "--annotate-module=backend=cheddar scheme=ckks"
    "--mlir-to-ckks=enable-arithmetization=false min-slot-count=32768 greedy-level-budget=15 cheddar-parameter-file=${family} cheddar-bootstrap-profile=14lvl"
    "--scheme-to-cheddar=entry-function=two_levels runtime=cyclops"
    --cheddar-to-emitc --cheddar-emitc-entry-interface=runtime=cyclops
    -o "${out}/two_levels_emitc.mlir"
  DEPENDS "${model}" "${family}" "${HEIR_BIN_DIR}/heir-opt")
foreach(pair "header;h" "source;cpp")
  list(GET pair 0 kind)
  list(GET pair 1 suffix)
  add_custom_command(
    OUTPUT "${out}/two_levels_${side}.${suffix}"
    COMMAND "${HEIR_BIN_DIR}/heir-translate" "${out}/two_levels_emitc.mlir"
      --mlir-to-cpp "--file-id=${side}_${kind}"
      -o "${out}/two_levels_${side}.${suffix}"
    DEPENDS "${out}/two_levels_emitc.mlir" "${HEIR_BIN_DIR}/heir-translate")
endforeach()

set(target "two_levels_${side}")
add_executable(${target} ${side}_main.cpp
  "${out}/two_levels_${side}.h" "${out}/two_levels_${side}.cpp")
# The generated unit only calls the library; optimizing it buys nothing.
set_source_files_properties("${out}/two_levels_${side}.cpp"
  PROPERTIES COMPILE_OPTIONS "-O0")
target_include_directories(${target} PRIVATE
  "${out}" "${CMAKE_CURRENT_SOURCE_DIR}/../max_pool" "${HEIR_ROOT}/include")
target_link_libraries(${target} PRIVATE ${runtime})
if(BOOTSTRAP_SERVER)
  target_compile_definitions(${target} PRIVATE
    DEFAULT_STREAM=cudaStreamPerThread)
endif()
