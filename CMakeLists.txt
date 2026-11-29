cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "CUDA compiler" FORCE)
endif()

project(gpu_mesh_repro LANGUAGES CXX CUDA)

include(cmake/CUDASettings.cmake)
find_package(CUDAToolkit REQUIRED)

set(REPRO_HEADERS
  include/mesh/mesh_types.h
  include/mesh/halfedge_types.h
  include/mesh/active_border.h
  include/mesh/active_border_update.h
  include/connectivity/opcodes.h
  include/connectivity/code_buffer.h
  include/connectivity/delta_buffer.h
  include/connectivity/creator_buffers.h
  include/geometry/quantize.h
  include/geometry/prediction.h
  include/geometry/geom_buffer.h
  include/codec/compressed_mesh.h
  include/gpu/cuda_common.h
  include/gpu/device_arrays.h
  include/util/config.h
  include/util/timer.h
)

set(REPRO_SOURCES
  src/io/obj_loader.cpp
  src/io/obj_writer.cpp
  src/io/ply_loader.cpp
  src/mesh/mesh_validate.cpp
  src/mesh/nonmanifold_preprocess.cpp
  src/mesh/seed_selector.cpp
  src/mesh/active_border_update.cpp
  src/codec/file_format.cpp
  src/codec/metrics.cpp
  src/baseline/cpu_halfedge.cpp
  src/baseline/cpu_cutborder.cpp
  cuda/common/cuda_common.cu
  cuda/common/prefix_sum.cu
  cuda/topology/build_halfedge.cu
  cuda/connectivity/classify_edge.cu
  cuda/connectivity/resolve_conflict.cu
  cuda/connectivity/write_code_buffer.cu
  cuda/connectivity/write_delta_buffer.cu
  cuda/connectivity/preprocess_code.cu
  cuda/connectivity/delta_differential.cu
  cuda/connectivity/decode_opcodes.cu
  cuda/connectivity/apply_topology.cu
  cuda/connectivity/rebuild_opp_he.cu
  cuda/connectivity/entropy_codec.cu
  cuda/geometry/quantize.cu
  cuda/geometry/encode_seed_faces.cu
  cuda/geometry/parallelogram_pred.cu
  cuda/geometry/write_geom_buffer.cu
  cuda/geometry/decode_geometry.cu
  cuda/geometry/dequantize.cu
  cuda/geometry/normal_codec.cu
  cuda/geometry/entropy_geom.cu
  cuda/compress/init_seeds.cu
  cuda/compress/update_border.cu
  cuda/compress/compress_pipeline.cu
  cuda/decompress/init_decompress.cu
  cuda/decompress/update_border_dec.cu
  cuda/decompress/decompress_pipeline.cu
)

add_library(repro_core ${REPRO_HEADERS} ${REPRO_SOURCES})
target_include_directories(repro_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(repro_core PUBLIC cxx_std_17)
target_link_libraries(repro_core PUBLIC CUDA::cudart)
set_target_properties(repro_core PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_executable(gpu_mesh_repro src/main.cpp)
target_link_libraries(gpu_mesh_repro PRIVATE repro_core)

enable_testing()
add_subdirectory(tests)
