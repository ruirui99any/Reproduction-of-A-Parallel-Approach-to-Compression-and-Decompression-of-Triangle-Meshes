#pragma once

#include <cstdint>
#include <string>

#include "geometry/quantize.h"
#include "mesh/mesh_types.h"

namespace repro {

struct CompressedHeader {
  char magic[8] = {'G', 'M', 'C', 'R', 'E', 'P', 'R', 'O'};
  std::uint32_t version = 1;
  std::uint32_t quant_bits = 24;
  std::uint64_t vertex_count = 0;
  std::uint64_t face_count = 0;
  BoundingBox bbox;
};

struct CompressionStats {
  double write_ms = 0.0;
  double read_ms = 0.0;
  double quantize_ms = 0.0;
  double halfedge_ms = 0.0;
  double topology_ms = 0.0;
  double attribute_ms = 0.0;
  double pack_ms = 0.0;
  double entropy_ms = 0.0;
  double file_io_ms = 0.0;
  double decode_entropy_ms = 0.0;
  double decode_replay_ms = 0.0;
  double dequantize_ms = 0.0;
  double decode_halfedge_ms = 0.0;
  std::uint64_t original_bytes_estimate = 0;
  std::uint64_t compressed_bytes = 0;
  std::uint64_t conn_metadata_bytes = 0;
  std::uint64_t conn_seed_bytes = 0;
  std::uint64_t conn_round_bytes = 0;
  std::uint64_t conn_code_bytes = 0;
  std::uint64_t conn_delta_bytes = 0;
  std::uint64_t geometry_residual_bytes = 0;
  std::uint64_t packed_code_symbols = 0;
  std::uint64_t packed_delta_symbols = 0;
  std::uint64_t packed_residual_symbols = 0;
  std::uint64_t delta_new_vertex_symbols = 0;
  std::uint64_t connect_delta_symbols = 0;
  std::uint64_t connect_next_delta_symbols = 0;
  std::uint64_t delta_new_vertex_abs_sum = 0;
  std::uint64_t connect_delta_abs_sum = 0;
  std::uint64_t connect_next_delta_abs_sum = 0;
  std::uint64_t delta_new_vertex_abs_max = 0;
  std::uint64_t connect_delta_abs_max = 0;
  std::uint64_t connect_next_delta_abs_max = 0;
  std::uint64_t delta_new_vertex_negative_symbols = 0;
  std::uint64_t connect_delta_negative_symbols = 0;
  std::uint64_t connect_next_delta_negative_symbols = 0;
  std::uint64_t seed_face_count = 0;
  std::uint64_t operation_count = 0;
  std::uint64_t border_ops = 0;
  std::uint64_t new_vertex_ops = 0;
  std::uint64_t delta_new_vertex_ops = 0;
  std::uint64_t connect_ops = 0;
  std::uint64_t connect_next_ops = 0;
  std::uint64_t close_ops = 0;
  std::uint64_t normal_count = 0;
  std::uint64_t texcoord_count = 0;
  std::uint64_t color_count = 0;
  std::uint64_t scalar_attribute_count = 0;
  std::uint64_t attribute_bytes = 0;
  std::uint64_t encoded_vertex_count = 0;
  std::uint64_t preprocessed_vertices = 0;
  std::uint64_t preprocessed_faces = 0;
  std::uint64_t removed_preprocess_faces = 0;
  std::uint64_t duplicated_preprocess_vertices = 0;
  std::uint64_t nonmanifold_edges_before = 0;
  std::uint64_t nonmanifold_edges_after = 0;
  std::uint64_t gpu_classify_rounds = 0;
  std::uint64_t cpu_fallback_rounds = 0;
  double gpu_classify_ms = 0.0;
  double gpu_topology_round_ms = 0.0;
  bool strict_gpu_compress_used = false;
  bool strict_gpu_decompress_used = false;
  double compression_ratio = 0.0;
  double bpv = 0.0;
  double conn_bpv = 0.0;
  double geometry_bpv = 0.0;
};

bool write_compressed_mesh(const std::string& path,
                           const Mesh& mesh,
                           const QuantizationParams& params,
                           int seed_count,
                           CompressionStats* stats,
                           std::string* error);
bool read_compressed_mesh(const std::string& path,
                          Mesh& mesh,
                          QuantizationParams* params,
                          CompressionStats* stats,
                          std::string* error);

}  // namespace repro
