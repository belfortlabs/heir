cmake_minimum_required(VERSION 3.30)
project(heir_cyclops_max_pool LANGUAGES C CXX ASM)
set(CMAKE_CXX_STANDARD 20)
if(NOT CYCLOPS_SOURCE_DIR OR NOT HEIR_BIN_DIR OR NOT CYCLOPS_PLANNER_DIR)
  message(FATAL_ERROR
    "Set CYCLOPS_SOURCE_DIR, HEIR_BIN_DIR and CYCLOPS_PLANNER_DIR")
endif()
# The CPU and GPU runtimes define the same Cyclops symbols, so each side is a
# separate configure: run_max_pool_e2e.sh builds both.
option(MAX_POOL_SERVER "Build the GPU server instead of the CPU client" OFF)
get_filename_component(HEIR_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

if(MAX_POOL_SERVER)
  set(BUILD_UNITTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_BENCH OFF CACHE BOOL "" FORCE)
  set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  # MaxPool is in the extension library.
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

# Builds `name`.mlir for `slots` slots into the executable `name`_side. The
# client compares the result with a cleartext max pool of the model's shape:
# `channels` channels of `length` values in [`lower`, `upper`], and windows of
# `window` with the same stride, in ceil mode.
function(add_max_pool_model name slots channels length window lower upper)
  set(model "${CMAKE_CURRENT_SOURCE_DIR}/${name}.mlir")
  # Each model has its own directory, so that the generated files keep the
  # names that the main files include.
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${name}")
  file(MAKE_DIRECTORY "${out}")
  add_custom_command(
    OUTPUT "${out}/max_pool_emitc.mlir"
    # heir-opt loads Cyclops' planner library from the library path.
    COMMAND "${CMAKE_COMMAND}" -E env
      "LD_LIBRARY_PATH=${CYCLOPS_PLANNER_DIR}"
      "DYLD_LIBRARY_PATH=${CYCLOPS_PLANNER_DIR}"
      "${HEIR_BIN_DIR}/heir-opt" "${model}"
      "--annotate-module=backend=cheddar scheme=ckks"
      "--torch-linalg-to-ckks=min-slot-count=${slots}"
      "--scheme-to-cheddar=entry-function=max_pool runtime=cyclops"
      --cheddar-to-emitc --cheddar-emitc-entry-interface=runtime=cyclops
      -o "${out}/max_pool_emitc.mlir"
    DEPENDS "${model}" "${HEIR_BIN_DIR}/heir-opt")
  foreach(pair "header;h" "source;cpp")
    list(GET pair 0 kind)
    list(GET pair 1 suffix)
    add_custom_command(
      OUTPUT "${out}/max_pool_${side}.${suffix}"
      COMMAND "${HEIR_BIN_DIR}/heir-translate" "${out}/max_pool_emitc.mlir"
        --mlir-to-cpp "--file-id=${side}_${kind}"
        -o "${out}/max_pool_${side}.${suffix}"
      DEPENDS "${out}/max_pool_emitc.mlir" "${HEIR_BIN_DIR}/heir-translate")
  endforeach()

  set(target "${name}_${side}")
  add_executable(${target} ${side}_main.cpp
    "${out}/max_pool_${side}.h" "${out}/max_pool_${side}.cpp")
  # The generated unit only calls the library; optimizing it buys nothing.
  set_source_files_properties("${out}/max_pool_${side}.cpp"
    PROPERTIES COMPILE_OPTIONS "-O0")
  target_include_directories(${target} PRIVATE
    "${out}" "${CMAKE_CURRENT_SOURCE_DIR}" "${HEIR_ROOT}/include")
  target_link_libraries(${target} PRIVATE ${runtime})
  target_compile_definitions(${target} PRIVATE
    MAX_POOL_CHANNELS=${channels} MAX_POOL_LENGTH=${length}
    MAX_POOL_WINDOW=${window} MAX_POOL_LOWER=${lower}
    MAX_POOL_UPPER=${upper})
  if(MAX_POOL_SERVER)
    target_compile_definitions(${target} PRIVATE
      DEFAULT_STREAM=cudaStreamPerThread)
  endif()
endfunction()

# A ceil-mode MaxPool1d(8) whose last window is partial (see README.md).
add_max_pool_model(max_pool 4096 4 61 8 -3.0 5.0)
# A MaxPool1d(2) whose windows tile the channels, in 64 slots.
add_max_pool_model(aligned_max_pool 64 4 8 2 0.0 1.0)
