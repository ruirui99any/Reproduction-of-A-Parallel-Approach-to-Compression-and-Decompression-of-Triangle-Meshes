#include <cassert>
#include <cmath>
#include <string>

#include "codec/compressed_mesh.h"

int main() {
  repro::Mesh mesh;
  mesh.vertices = {
      {0.0f, 0.0f, 0.0f},
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {1.0f, 1.0f, 0.0f},
  };
  mesh.normals = {
      {0.0f, 0.0f, 1.0f},
      {0.0f, 0.0f, 1.0f},
      {0.0f, 0.0f, 1.0f},
      {0.0f, 0.0f, 1.0f},
  };
  mesh.texcoords = {
      {0.0f, 0.0f},
      {1.0f, 0.0f},
      {0.0f, 1.0f},
      {1.0f, 1.0f},
  };
  mesh.colors = {
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 1.0f},
      {1.0f, 1.0f, 1.0f},
  };
  mesh.scalar_attributes = {0.0f, 0.25f, 0.5f, 1.0f};
  mesh.faces = {
      repro::Face{{0, 1, 2}},
      repro::Face{{1, 3, 2}},
  };

  repro::QuantizationParams params;
  params.bits = 20;
  params.bbox = repro::compute_bounding_box(mesh.vertices);
  repro::CompressionStats write_stats;
  std::string error;
  assert(repro::write_compressed_mesh("test_attributes.gmc", mesh, params, 1,
                                      &write_stats, &error));
  assert(write_stats.normal_count == 4);
  assert(write_stats.texcoord_count == 4);
  assert(write_stats.color_count == 4);
  assert(write_stats.scalar_attribute_count == 4);

  repro::Mesh decoded;
  repro::QuantizationParams decoded_params;
  repro::CompressionStats read_stats;
  assert(repro::read_compressed_mesh("test_attributes.gmc", decoded, &decoded_params,
                                     &read_stats, &error));
  assert(decoded.vertices.size() == 4);
  assert(decoded.faces.size() == 2);
  assert(decoded.normals.size() == decoded.vertices.size());
  assert(decoded.texcoords.size() == decoded.vertices.size());
  assert(decoded.colors.size() == decoded.vertices.size());
  assert(decoded.scalar_attributes.size() == decoded.vertices.size());
  for (const auto& normal : decoded.normals) {
    assert(std::abs(normal.z - 1.0f) < 1.0e-4f);
  }
  assert(std::abs(decoded.texcoords[3].x - 1.0f) < 1.0e-4f);
  assert(std::abs(decoded.colors[0].x - 1.0f) < 1.0e-4f);
  assert(std::abs(decoded.scalar_attributes[3] - 1.0f) < 1.0e-4f);
  return 0;
}
