#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "codec/compressed_mesh.h"
#include "geometry/quantize.h"
#include "gpu/device_arrays.h"
#include "mesh/active_border.h"
#include "mesh/halfedge_types.h"
#include "mesh/mesh_types.h"
#include "util/config.h"
#include "util/timer.h"

namespace {

struct Options {
  int bits = repro::kDefaultQuantBits;
  int seeds = repro::kDefaultSeedFaces;
  int device = -1;
  bool use_gpu = true;
  bool preprocess = true;
  std::string csv;
};

void usage() {
  std::cerr
      << "Usage:\n"
      << "  gpu_mesh_repro info <mesh.ply|mesh.obj>\n"
      << "  gpu_mesh_repro halfedge <mesh> [--no-gpu]\n"
      << "  gpu_mesh_repro preprocess <mesh> <out.obj>\n"
      << "  gpu_mesh_repro quantize <mesh> [--bits 16|18|20|22|24] [--no-gpu]\n"
      << "  gpu_mesh_repro compress <mesh> <out.gmc> [--bits 24] [--seeds 70] [--no-preprocess]\n"
      << "  gpu_mesh_repro decompress <in.gmc> <out.obj>\n"
      << "  gpu_mesh_repro benchmark <mesh> [--bits 24] [--seeds 70] [--csv file] [--no-gpu] [--no-preprocess]\n";
}

bool parse_options(int argc, char** argv, int start, Options& options, std::string* error) {
  for (int i = start; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&](const std::string& name) -> const char* {
      if (i + 1 >= argc) {
        if (error) *error = "missing value after " + name;
        return nullptr;
      }
      return argv[++i];
    };
    if (arg == "--bits") {
      const char* value = require_value(arg);
      if (!value) return false;
      options.bits = std::stoi(value);
    } else if (arg == "--seeds") {
      const char* value = require_value(arg);
      if (!value) return false;
      options.seeds = std::stoi(value);
    } else if (arg == "--csv") {
      const char* value = require_value(arg);
      if (!value) return false;
      options.csv = value;
    } else if (arg == "--device") {
      const char* value = require_value(arg);
      if (!value) return false;
      options.device = std::stoi(value);
    } else if (arg == "--no-gpu") {
      options.use_gpu = false;
    } else if (arg == "--preprocess") {
      options.preprocess = true;
    } else if (arg == "--no-preprocess") {
      options.preprocess = false;
    } else {
      if (error) *error = "unknown option: " + arg;
      return false;
    }
  }
  if (options.bits <= 0 || options.bits > 30) {
    if (error) *error = "bits must be in range 1..30";
    return false;
  }
  if (options.seeds <= 0) {
    if (error) *error = "seeds must be positive";
    return false;
  }
  return true;
}

std::string basename_of(const std::string& path) {
  const auto pos = path.find_last_of("/\\");
  return pos == std::string::npos ? path : path.substr(pos + 1);
}

bool configure_cuda(const Options& options) {
  if (!options.use_gpu || options.device < 0) {
    return true;
  }
  const cudaError_t status = cudaSetDevice(options.device);
  if (status != cudaSuccess) {
    std::cerr << "warning: cudaSetDevice(" << options.device
              << ") failed: " << cudaGetErrorString(status) << "\n";
    return false;
  }
  return true;
}

repro::Mesh load_or_die(const std::string& path) {
  repro::Mesh mesh;
  std::string error;
  if (!repro::load_mesh(path, mesh, &error)) {
    throw std::runtime_error(error);
  }
  return mesh;
}

void print_bbox(const repro::BoundingBox& bbox) {
  std::cout << "bbox_min=" << bbox.min.x << "," << bbox.min.y << "," << bbox.min.z << "\n";
  std::cout << "bbox_max=" << bbox.max.x << "," << bbox.max.y << "," << bbox.max.z << "\n";
}

void append_csv(const std::string& path, const std::string& header, const std::string& row) {
  bool needs_header = true;
  {
    std::ifstream existing(path);
    needs_header = !existing.good() || existing.peek() == std::ifstream::traits_type::eof();
  }
  std::ofstream out(path, std::ios::app);
  if (!out) {
    throw std::runtime_error("failed to open CSV output: " + path);
  }
  if (needs_header) {
    out << header << '\n';
  }
  out << row << '\n';
}

std::uint64_t original_size_estimate(const repro::Mesh& mesh) {
  std::uint64_t bytes =
      static_cast<std::uint64_t>(mesh.vertices.size()) * 3ULL * sizeof(float) +
      static_cast<std::uint64_t>(mesh.faces.size()) * 3ULL * sizeof(std::uint32_t);
  if (mesh.normals.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(mesh.normals.size()) * 3ULL * sizeof(float);
  }
  if (mesh.texcoords.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(mesh.texcoords.size()) * 2ULL * sizeof(float);
  }
  if (mesh.colors.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(mesh.colors.size()) * 3ULL * sizeof(float);
  }
  if (mesh.scalar_attributes.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(mesh.scalar_attributes.size()) * sizeof(float);
  }
  return bytes;
}

void print_attribute_summary(const repro::Mesh& mesh) {
  std::cout << "has_normals=" << (mesh.normals.size() == mesh.vertices.size() ? "true" : "false")
            << "\n";
  std::cout << "has_texcoords=" << (mesh.texcoords.size() == mesh.vertices.size() ? "true" : "false")
            << "\n";
  std::cout << "has_colors=" << (mesh.colors.size() == mesh.vertices.size() ? "true" : "false")
            << "\n";
  std::cout << "has_scalar_attributes="
            << (mesh.scalar_attributes.size() == mesh.vertices.size() ? "true" : "false")
            << "\n";
}

void print_preprocess_stats(const repro::MeshPreprocessStats& stats) {
  std::cout << "preprocess_input_vertices=" << stats.input_vertices << "\n";
  std::cout << "preprocess_input_faces=" << stats.input_faces << "\n";
  std::cout << "preprocess_output_vertices=" << stats.output_vertices << "\n";
  std::cout << "preprocess_output_faces=" << stats.output_faces << "\n";
  std::cout << "preprocess_removed_invalid_faces=" << stats.removed_invalid_faces << "\n";
  std::cout << "preprocess_removed_degenerate_faces=" << stats.removed_degenerate_faces << "\n";
  std::cout << "preprocess_removed_duplicate_faces=" << stats.removed_duplicate_faces << "\n";
  std::cout << "preprocess_nonmanifold_edges_before=" << stats.nonmanifold_edges_before << "\n";
  std::cout << "preprocess_nonmanifold_edges_after=" << stats.nonmanifold_edges_after << "\n";
  std::cout << "preprocess_duplicated_vertices_for_edges="
            << stats.duplicated_vertices_for_edges << "\n";
  std::cout << "preprocess_duplicated_vertices_for_fans="
            << stats.duplicated_vertices_for_fans << "\n";
}

int command_info(const std::string& path) {
  repro::Timer timer;
  const auto mesh = load_or_die(path);
  const double load_ms = timer.elapsed_ms();
  const auto info = repro::describe_mesh(mesh);
  std::cout << "mesh=" << path << "\n";
  std::cout << "vertices=" << info.vertex_count << "\n";
  std::cout << "faces=" << info.face_count << "\n";
  print_attribute_summary(mesh);
  print_bbox(info.bbox);
  std::cout << "load_ms=" << load_ms << "\n";
  return 0;
}

int command_halfedge(const std::string& path, const Options& options) {
  configure_cuda(options);
  const auto mesh = load_or_die(path);
  repro::HalfEdgeMesh halfedge;
  repro::HalfEdgeStats stats;
  bool used_gpu_builder = false;
  if (options.use_gpu) {
    try {
      stats = repro::gpu_build_halfedge(mesh, halfedge);
      used_gpu_builder = true;
    } catch (const std::exception& ex) {
      std::cout << "gpu_halfedge_build_error=" << ex.what() << "\n";
      stats = repro::build_cpu_halfedge(mesh, halfedge);
    }
  } else {
    stats = repro::build_cpu_halfedge(mesh, halfedge);
  }
  std::string error;
  const bool valid = repro::validate_halfedge(halfedge, &error);
  std::cout << "vertices=" << mesh.vertices.size() << "\n";
  std::cout << "faces=" << mesh.faces.size() << "\n";
  std::cout << "halfedge_builder=" << (used_gpu_builder ? "gpu" : "cpu") << "\n";
  std::cout << "halfedges=" << stats.halfedge_count << "\n";
  std::cout << "boundary_halfedges=" << stats.boundary_halfedges << "\n";
  std::cout << "internal_halfedges=" << stats.internal_halfedges << "\n";
  std::cout << "nonmanifold_edges=" << stats.nonmanifold_edges << "\n";
  std::cout << "duplicate_directed_edges=" << stats.duplicate_directed_edges << "\n";
  std::cout << "cpu_halfedge_ms=" << stats.build_ms << "\n";
  std::cout << "halfedge_valid=" << (valid ? "true" : "false") << "\n";
  if (!valid) {
    std::cout << "halfedge_error=" << error << "\n";
  }
  if (options.use_gpu) {
    try {
      const auto gpu = repro::gpu_validate_opp_he(halfedge.opp_he);
      std::cout << "gpu_boundary_halfedges=" << gpu.boundary_halfedges << "\n";
      std::cout << "gpu_invalid_opp_entries=" << gpu.invalid_opp_entries << "\n";
      std::cout << "gpu_opp_ms=" << gpu.milliseconds << "\n";
    } catch (const std::exception& ex) {
      std::cout << "gpu_error=" << ex.what() << "\n";
    }
  }
  return valid ? 0 : 2;
}

int command_preprocess(const std::string& in_path, const std::string& out_path) {
  const auto mesh = load_or_die(in_path);
  repro::MeshPreprocessStats stats;
  const repro::Mesh clean = repro::preprocess_nonmanifold(mesh, &stats);
  std::string error;
  if (!repro::write_obj(out_path, clean, &error)) {
    throw std::runtime_error(error);
  }
  std::cout << "output=" << out_path << "\n";
  print_preprocess_stats(stats);
  print_attribute_summary(clean);
  return 0;
}

int command_quantize(const std::string& path, const Options& options) {
  configure_cuda(options);
  const auto mesh = load_or_die(path);
  repro::QuantizationParams params;
  params.bits = options.bits;
  params.bbox = repro::compute_bounding_box(mesh.vertices);
  repro::Timer timer;
  const auto quantized = repro::quantize_vertices(mesh.vertices, params);
  const auto reconstructed = repro::dequantize_vertices(quantized, params);
  auto stats = repro::compute_quantization_stats(mesh.vertices, reconstructed, options.bits);
  stats.quantize_ms = timer.elapsed_ms();
  std::cout << std::setprecision(10);
  std::cout << "bits=" << options.bits << "\n";
  std::cout << "vertices=" << mesh.vertices.size() << "\n";
  std::cout << "cpu_quantize_roundtrip_ms=" << stats.quantize_ms << "\n";
  std::cout << "max_abs_error=" << stats.max_abs_error << "\n";
  std::cout << "mean_abs_error=" << stats.mean_abs_error << "\n";
  std::cout << "rmse=" << stats.rmse << "\n";
  std::cout << "geometry_bpv=" << stats.geometry_bpv << "\n";
  if (options.use_gpu) {
    try {
      const auto gpu = repro::gpu_quantize_roundtrip(mesh.vertices, params.bbox, options.bits);
      std::cout << "gpu_quantize_ms=" << gpu.milliseconds << "\n";
      std::cout << "gpu_max_abs_error=" << gpu.max_abs_error << "\n";
      std::cout << "gpu_mean_abs_error=" << gpu.mean_abs_error << "\n";
      std::cout << "gpu_rmse=" << gpu.rmse << "\n";
    } catch (const std::exception& ex) {
      std::cout << "gpu_error=" << ex.what() << "\n";
    }
  }
  return 0;
}

int command_compress(const std::string& in_path, const std::string& out_path, const Options& options) {
  configure_cuda(options);
  const auto loaded_mesh = load_or_die(in_path);
  repro::MeshPreprocessStats preprocess_stats;
  const repro::Mesh mesh =
      options.preprocess ? repro::preprocess_nonmanifold(loaded_mesh, &preprocess_stats)
                         : loaded_mesh;
  repro::QuantizationParams params;
  params.bits = options.bits;
  params.bbox = repro::compute_bounding_box(mesh.vertices);
  repro::CompressionStats stats;
  std::string error;
  if (!repro::write_compressed_mesh(out_path, mesh, params, options.seeds, &stats, &error)) {
    throw std::runtime_error(error);
  }
  std::cout << "output=" << out_path << "\n";
  std::cout << "vertices=" << mesh.vertices.size() << "\n";
  std::cout << "faces=" << mesh.faces.size() << "\n";
  if (options.preprocess) {
    print_preprocess_stats(preprocess_stats);
  }
  print_attribute_summary(mesh);
  std::cout << "bits=" << options.bits << "\n";
  std::cout << "compress_pipeline_available="
            << (repro::compress_pipeline_available() ? "true" : "false") << "\n";
  std::cout << "decompress_pipeline_available="
            << (repro::decompress_pipeline_available() ? "true" : "false") << "\n";
  std::cout << "strict_gpu_compress_pipeline="
            << (stats.strict_gpu_compress_used ? "true" : "false") << "\n";
  std::cout << "strict_gpu_decompress_pipeline="
            << (stats.strict_gpu_decompress_used ? "true" : "false") << "\n";
  std::cout << "write_ms=" << stats.write_ms << "\n";
  std::cout << "quantize_ms=" << stats.quantize_ms << "\n";
  std::cout << "halfedge_ms=" << stats.halfedge_ms << "\n";
  std::cout << "topology_ms=" << stats.topology_ms << "\n";
  std::cout << "attribute_ms=" << stats.attribute_ms << "\n";
  std::cout << "pack_ms=" << stats.pack_ms << "\n";
  std::cout << "entropy_ms=" << stats.entropy_ms << "\n";
  std::cout << "file_io_ms=" << stats.file_io_ms << "\n";
  std::cout << "compressed_bytes=" << stats.compressed_bytes << "\n";
  std::cout << "encoded_vertices=" << stats.encoded_vertex_count << "\n";
  std::cout << "conn_metadata_bytes=" << stats.conn_metadata_bytes << "\n";
  std::cout << "conn_seed_bytes=" << stats.conn_seed_bytes << "\n";
  std::cout << "conn_round_bytes=" << stats.conn_round_bytes << "\n";
  std::cout << "conn_code_bytes=" << stats.conn_code_bytes << "\n";
  std::cout << "conn_delta_bytes=" << stats.conn_delta_bytes << "\n";
  std::cout << "geometry_residual_bytes=" << stats.geometry_residual_bytes << "\n";
  std::cout << "packed_code_symbols=" << stats.packed_code_symbols << "\n";
  std::cout << "packed_delta_symbols=" << stats.packed_delta_symbols << "\n";
  std::cout << "packed_residual_symbols=" << stats.packed_residual_symbols << "\n";
  std::cout << "delta_new_vertex_symbols=" << stats.delta_new_vertex_symbols << "\n";
  std::cout << "connect_delta_symbols=" << stats.connect_delta_symbols << "\n";
  std::cout << "connect_next_delta_symbols=" << stats.connect_next_delta_symbols << "\n";
  std::cout << "delta_new_vertex_abs_sum=" << stats.delta_new_vertex_abs_sum << "\n";
  std::cout << "connect_delta_abs_sum=" << stats.connect_delta_abs_sum << "\n";
  std::cout << "connect_next_delta_abs_sum=" << stats.connect_next_delta_abs_sum << "\n";
  std::cout << "delta_new_vertex_abs_max=" << stats.delta_new_vertex_abs_max << "\n";
  std::cout << "connect_delta_abs_max=" << stats.connect_delta_abs_max << "\n";
  std::cout << "connect_next_delta_abs_max=" << stats.connect_next_delta_abs_max << "\n";
  std::cout << "delta_new_vertex_negative_symbols="
            << stats.delta_new_vertex_negative_symbols << "\n";
  std::cout << "connect_delta_negative_symbols="
            << stats.connect_delta_negative_symbols << "\n";
  std::cout << "connect_next_delta_negative_symbols="
            << stats.connect_next_delta_negative_symbols << "\n";
  std::cout << "seed_faces=" << stats.seed_face_count << "\n";
  std::cout << "operations=" << stats.operation_count << "\n";
  std::cout << "border_ops=" << stats.border_ops << "\n";
  std::cout << "new_vertex_ops=" << stats.new_vertex_ops << "\n";
  std::cout << "delta_new_vertex_ops=" << stats.delta_new_vertex_ops << "\n";
  std::cout << "connect_ops=" << stats.connect_ops << "\n";
  std::cout << "connect_next_ops=" << stats.connect_next_ops << "\n";
  std::cout << "close_ops=" << stats.close_ops << "\n";
  std::cout << "normal_count=" << stats.normal_count << "\n";
  std::cout << "texcoord_count=" << stats.texcoord_count << "\n";
  std::cout << "color_count=" << stats.color_count << "\n";
  std::cout << "scalar_attribute_count=" << stats.scalar_attribute_count << "\n";
  std::cout << "attribute_bytes=" << stats.attribute_bytes << "\n";
  std::cout << "gpu_classify_rounds=" << stats.gpu_classify_rounds << "\n";
  std::cout << "cpu_fallback_rounds=" << stats.cpu_fallback_rounds << "\n";
  std::cout << "gpu_classify_ms=" << stats.gpu_classify_ms << "\n";
  std::cout << "gpu_topology_round_ms=" << stats.gpu_topology_round_ms << "\n";
  std::cout << "conn_bpv=" << stats.conn_bpv << "\n";
  std::cout << "geometry_bpv=" << stats.geometry_bpv << "\n";
  std::cout << "total_bpv=" << stats.bpv << "\n";
  std::cout << "stage0_bpv=" << stats.bpv << "\n";
  std::cout << "stage0_ratio=" << stats.compression_ratio << "\n";
  return 0;
}

int command_decompress(const std::string& in_path, const std::string& out_path) {
  repro::Mesh mesh;
  repro::QuantizationParams params;
  repro::CompressionStats stats;
  std::string error;
  if (!repro::read_compressed_mesh(in_path, mesh, &params, &stats, &error)) {
    throw std::runtime_error(error);
  }
  if (!repro::write_obj(out_path, mesh, &error)) {
    throw std::runtime_error(error);
  }
  std::cout << "output=" << out_path << "\n";
  std::cout << "vertices=" << mesh.vertices.size() << "\n";
  std::cout << "faces=" << mesh.faces.size() << "\n";
  print_attribute_summary(mesh);
  std::cout << "bits=" << params.bits << "\n";
  std::cout << "read_ms=" << stats.read_ms << "\n";
  std::cout << "decompress_ms=" << stats.read_ms << "\n";
  std::cout << "strict_gpu_decompress_pipeline="
            << (stats.strict_gpu_decompress_used ? "true" : "false") << "\n";
  std::cout << "file_io_ms=" << stats.file_io_ms << "\n";
  std::cout << "decode_entropy_ms=" << stats.decode_entropy_ms << "\n";
  std::cout << "decode_replay_ms=" << stats.decode_replay_ms << "\n";
  std::cout << "dequantize_ms=" << stats.dequantize_ms << "\n";
  std::cout << "decode_halfedge_ms=" << stats.decode_halfedge_ms << "\n";
  std::cout << "normal_count=" << stats.normal_count << "\n";
  std::cout << "texcoord_count=" << stats.texcoord_count << "\n";
  std::cout << "color_count=" << stats.color_count << "\n";
  std::cout << "scalar_attribute_count=" << stats.scalar_attribute_count << "\n";
  return 0;
}

int command_benchmark(const std::string& path, const Options& options) {
  configure_cuda(options);
  repro::Timer load_timer;
  const auto loaded_mesh = load_or_die(path);
  const double load_ms = load_timer.elapsed_ms();
  repro::MeshPreprocessStats preprocess_stats;
  const repro::Mesh mesh =
      options.preprocess ? repro::preprocess_nonmanifold(loaded_mesh, &preprocess_stats)
                         : loaded_mesh;
  if (!options.preprocess) {
    preprocess_stats.input_vertices = loaded_mesh.vertices.size();
    preprocess_stats.input_faces = loaded_mesh.faces.size();
    preprocess_stats.output_vertices = loaded_mesh.vertices.size();
    preprocess_stats.output_faces = loaded_mesh.faces.size();
  }
  const auto bbox = repro::compute_bounding_box(mesh.vertices);

  repro::HalfEdgeMesh halfedge;
  const auto he_stats = repro::build_cpu_halfedge(mesh, halfedge);
  const auto seeds = repro::select_uniform_seed_faces(static_cast<int>(mesh.faces.size()), options.seeds);
  repro::Timer bfs_timer;
  const auto bfs_stats = repro::run_cpu_face_bfs_baseline(halfedge, seeds);
  const double bfs_ms = bfs_timer.elapsed_ms();

  repro::QuantizationParams params;
  params.bits = options.bits;
  params.bbox = bbox;
  repro::Timer quant_timer;
  const auto quantized = repro::quantize_vertices(mesh.vertices, params);
  const auto reconstructed = repro::dequantize_vertices(quantized, params);
  auto q_stats = repro::compute_quantization_stats(mesh.vertices, reconstructed, options.bits);
  q_stats.quantize_ms = quant_timer.elapsed_ms();

  repro::GpuHalfedgeReport gpu_opp;
  repro::GpuQuantizationReport gpu_quant;
  std::string gpu_error;
  if (options.use_gpu) {
    try {
      gpu_opp = repro::gpu_validate_opp_he(halfedge.opp_he);
      gpu_quant = repro::gpu_quantize_roundtrip(mesh.vertices, bbox, options.bits);
    } catch (const std::exception& ex) {
      gpu_error = ex.what();
    }
  }

  const std::uint64_t original_bytes = original_size_estimate(mesh);
  const std::uint64_t stage0_bytes = sizeof(repro::CompressedHeader) +
                                     static_cast<std::uint64_t>(mesh.vertices.size()) * sizeof(repro::Vec3u) +
                                     static_cast<std::uint64_t>(mesh.faces.size()) * sizeof(repro::Face);
  const double stage0_bpv =
      mesh.vertices.empty() ? 0.0 : static_cast<double>(stage0_bytes * 8ULL) / mesh.vertices.size();
  const double stage0_ratio =
      stage0_bytes == 0 ? 0.0 : static_cast<double>(original_bytes) / static_cast<double>(stage0_bytes);

  std::cout << std::setprecision(10);
  std::cout << "model=" << path << "\n";
  std::cout << "vertices=" << mesh.vertices.size() << "\n";
  std::cout << "faces=" << mesh.faces.size() << "\n";
  if (options.preprocess) {
    print_preprocess_stats(preprocess_stats);
  }
  print_attribute_summary(mesh);
  std::cout << "bits=" << options.bits << "\n";
  std::cout << "seeds=" << options.seeds << "\n";
  std::cout << "compress_pipeline_available="
            << (repro::compress_pipeline_available() ? "true" : "false") << "\n";
  std::cout << "decompress_pipeline_available="
            << (repro::decompress_pipeline_available() ? "true" : "false") << "\n";
  std::cout << "load_ms=" << load_ms << "\n";
  std::cout << "cpu_halfedge_ms=" << he_stats.build_ms << "\n";
  std::cout << "cpu_traversal_ms=" << bfs_ms << "\n";
  std::cout << "visited_faces=" << bfs_stats.visited_faces << "\n";
  std::cout << "traversal_rounds=" << bfs_stats.traversal_rounds << "\n";
  std::cout << "boundary_halfedges=" << he_stats.boundary_halfedges << "\n";
  std::cout << "nonmanifold_edges=" << he_stats.nonmanifold_edges << "\n";
  std::cout << "cpu_quantize_roundtrip_ms=" << q_stats.quantize_ms << "\n";
  std::cout << "quant_max_abs_error=" << q_stats.max_abs_error << "\n";
  std::cout << "quant_mean_abs_error=" << q_stats.mean_abs_error << "\n";
  std::cout << "quant_rmse=" << q_stats.rmse << "\n";
  std::cout << "geometry_bpv=" << q_stats.geometry_bpv << "\n";
  std::cout << "stage0_bpv=" << stage0_bpv << "\n";
  std::cout << "stage0_ratio=" << stage0_ratio << "\n";
  if (options.use_gpu && gpu_error.empty()) {
    std::cout << "gpu_opp_ms=" << gpu_opp.milliseconds << "\n";
    std::cout << "gpu_boundary_halfedges=" << gpu_opp.boundary_halfedges << "\n";
    std::cout << "gpu_invalid_opp_entries=" << gpu_opp.invalid_opp_entries << "\n";
    std::cout << "gpu_quantize_ms=" << gpu_quant.milliseconds << "\n";
    std::cout << "gpu_quant_max_abs_error=" << gpu_quant.max_abs_error << "\n";
    std::cout << "gpu_quant_mean_abs_error=" << gpu_quant.mean_abs_error << "\n";
    std::cout << "gpu_quant_rmse=" << gpu_quant.rmse << "\n";
  } else if (!gpu_error.empty()) {
    std::cout << "gpu_error=" << gpu_error << "\n";
  }

  if (!options.csv.empty()) {
    const std::string header =
        "model,vertices,faces,bits,seeds,load_ms,cpu_halfedge_ms,cpu_traversal_ms,"
        "cpu_quantize_roundtrip_ms,gpu_opp_ms,gpu_quantize_ms,boundary_halfedges,"
        "nonmanifold_edges,preprocess_input_vertices,preprocess_input_faces,"
        "preprocess_removed_faces,preprocess_duplicated_vertices,"
        "preprocess_nonmanifold_edges_before,preprocess_nonmanifold_edges_after,"
        "has_normals,has_texcoords,has_colors,has_scalar_attributes,"
        "visited_faces,traversal_rounds,quant_max_abs_error,"
        "quant_mean_abs_error,quant_rmse,geometry_bpv,stage0_bpv,stage0_ratio";
    std::ostringstream row;
    const std::uint64_t removed_faces = preprocess_stats.removed_invalid_faces +
                                       preprocess_stats.removed_degenerate_faces +
                                       preprocess_stats.removed_duplicate_faces;
    const std::uint64_t duplicated_vertices =
        preprocess_stats.duplicated_vertices_for_edges +
        preprocess_stats.duplicated_vertices_for_fans;
    row << basename_of(path) << ',' << mesh.vertices.size() << ',' << mesh.faces.size() << ','
        << options.bits << ',' << options.seeds << ',' << load_ms << ',' << he_stats.build_ms << ','
        << bfs_ms << ',' << q_stats.quantize_ms << ',' << gpu_opp.milliseconds << ','
        << gpu_quant.milliseconds << ',' << he_stats.boundary_halfedges << ','
        << he_stats.nonmanifold_edges << ',' << preprocess_stats.input_vertices << ','
        << preprocess_stats.input_faces << ',' << removed_faces << ',' << duplicated_vertices << ','
        << preprocess_stats.nonmanifold_edges_before << ','
        << preprocess_stats.nonmanifold_edges_after << ','
        << (mesh.normals.size() == mesh.vertices.size() ? 1 : 0) << ','
        << (mesh.texcoords.size() == mesh.vertices.size() ? 1 : 0) << ','
        << (mesh.colors.size() == mesh.vertices.size() ? 1 : 0) << ','
        << (mesh.scalar_attributes.size() == mesh.vertices.size() ? 1 : 0) << ','
        << bfs_stats.visited_faces << ','
        << bfs_stats.traversal_rounds << ',' << q_stats.max_abs_error << ','
        << q_stats.mean_abs_error << ',' << q_stats.rmse << ',' << q_stats.geometry_bpv << ','
        << stage0_bpv << ',' << stage0_ratio;
    append_csv(options.csv, header, row.str());
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    usage();
    return 1;
  }
  try {
    const std::string command = argv[1];
    if (command == "info") {
      return command_info(argv[2]);
    }
    if (command == "halfedge") {
      Options options;
      std::string error;
      if (!parse_options(argc, argv, 3, options, &error)) {
        std::cerr << error << "\n";
        return 1;
      }
      return command_halfedge(argv[2], options);
    }
    if (command == "preprocess") {
      if (argc != 4) {
        usage();
        return 1;
      }
      return command_preprocess(argv[2], argv[3]);
    }
    if (command == "quantize") {
      Options options;
      std::string error;
      if (!parse_options(argc, argv, 3, options, &error)) {
        std::cerr << error << "\n";
        return 1;
      }
      return command_quantize(argv[2], options);
    }
    if (command == "compress") {
      if (argc < 4) {
        usage();
        return 1;
      }
      Options options;
      std::string error;
      if (!parse_options(argc, argv, 4, options, &error)) {
        std::cerr << error << "\n";
        return 1;
      }
      return command_compress(argv[2], argv[3], options);
    }
    if (command == "decompress") {
      if (argc != 4) {
        usage();
        return 1;
      }
      return command_decompress(argv[2], argv[3]);
    }
    if (command == "benchmark") {
      Options options;
      std::string error;
      if (!parse_options(argc, argv, 3, options, &error)) {
        std::cerr << error << "\n";
        return 1;
      }
      return command_benchmark(argv[2], options);
    }
    usage();
    return 1;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}
