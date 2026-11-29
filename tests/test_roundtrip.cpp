#include <cassert>
#include <string>

#include "codec/compressed_mesh.h"

namespace {

void run_roundtrip(const repro::Mesh& mesh,
                   const std::string& path,
                   int seed_count) {
  repro::QuantizationParams params;
  params.bits = 20;
  params.bbox = repro::compute_bounding_box(mesh.vertices);
  repro::CompressionStats write_stats;
  std::string error;
  assert(repro::write_compressed_mesh(path, mesh, params, seed_count, &write_stats, &error));
  repro::Mesh decoded;
  repro::QuantizationParams decoded_params;
  repro::CompressionStats read_stats;
  assert(repro::read_compressed_mesh(path, decoded, &decoded_params, &read_stats, &error));
  assert(decoded.vertices.size() == mesh.vertices.size());
  assert(decoded.faces.size() == mesh.faces.size());
  assert(decoded_params.bits == params.bits);
}

}  // namespace

int main() {
  repro::Mesh triangle;
  triangle.vertices = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
  };
  triangle.faces = {repro::Face{{0, 1, 2}}};
  run_roundtrip(triangle, "test_roundtrip_triangle.gmc", 1);

  repro::Mesh triangle_with_unused_vertex = triangle;
  triangle_with_unused_vertex.vertices.push_back({2.0f, 2.0f, 2.0f});
  repro::QuantizationParams unused_params;
  unused_params.bits = 20;
  unused_params.bbox = repro::compute_bounding_box(triangle_with_unused_vertex.vertices);
  repro::CompressionStats unused_write_stats;
  std::string unused_error;
  assert(repro::write_compressed_mesh("test_roundtrip_unused_vertex.gmc",
                                      triangle_with_unused_vertex,
                                      unused_params,
                                      1,
                                      &unused_write_stats,
                                      &unused_error));
  assert(unused_write_stats.encoded_vertex_count == 3);
  repro::Mesh decoded_unused;
  repro::QuantizationParams decoded_unused_params;
  repro::CompressionStats unused_read_stats;
  assert(repro::read_compressed_mesh("test_roundtrip_unused_vertex.gmc",
                                     decoded_unused,
                                     &decoded_unused_params,
                                     &unused_read_stats,
                                     &unused_error));
  assert(decoded_unused.vertices.size() == 3);
  assert(decoded_unused.faces.size() == 1);

  repro::Mesh tetrahedron;
  tetrahedron.vertices = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 1.0f},
  };
  tetrahedron.faces = {
      repro::Face{{0, 1, 2}},
      repro::Face{{0, 3, 1}},
      repro::Face{{1, 3, 2}},
      repro::Face{{2, 3, 0}},
  };
  run_roundtrip(tetrahedron, "test_roundtrip_tetrahedron.gmc", 1);

  repro::Mesh flipped_strip;
  flipped_strip.vertices = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {1.0f, 1.0f, 0.0f},
      {2.0f, 1.0f, 0.0f},
  };
  flipped_strip.faces = {
      repro::Face{{0, 1, 2}},
      repro::Face{{0, 1, 3}},
      repro::Face{{1, 3, 4}},
  };
  run_roundtrip(flipped_strip, "test_roundtrip_flipped_strip.gmc", 1);
  return 0;
}
