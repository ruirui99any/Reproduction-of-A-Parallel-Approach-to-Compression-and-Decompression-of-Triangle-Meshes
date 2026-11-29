#pragma once

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace repro {

struct Vec3f {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct Vec2f {
  float x = 0.0f;
  float y = 0.0f;
};

struct Vec3i {
  int x = 0;
  int y = 0;
  int z = 0;
};

struct Vec3u {
  unsigned int x = 0;
  unsigned int y = 0;
  unsigned int z = 0;
};

struct Face {
  std::array<int, 3> v{0, 0, 0};
};

struct BoundingBox {
  Vec3f min{
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::max(),
      std::numeric_limits<float>::max(),
  };
  Vec3f max{
      std::numeric_limits<float>::lowest(),
      std::numeric_limits<float>::lowest(),
      std::numeric_limits<float>::lowest(),
  };
};

struct Mesh {
  std::vector<Vec3f> vertices;
  std::vector<Vec3f> normals;
  std::vector<Vec2f> texcoords;
  std::vector<Vec3f> colors;
  std::vector<float> scalar_attributes;
  std::vector<Face> faces;
  std::string source_path;
};

struct MeshInfo {
  std::size_t vertex_count = 0;
  std::size_t face_count = 0;
  bool has_normals = false;
  bool has_texcoords = false;
  bool has_colors = false;
  bool has_scalar_attributes = false;
  BoundingBox bbox;
};

struct MeshPreprocessStats {
  std::size_t input_vertices = 0;
  std::size_t input_faces = 0;
  std::size_t output_vertices = 0;
  std::size_t output_faces = 0;
  std::size_t removed_invalid_faces = 0;
  std::size_t removed_degenerate_faces = 0;
  std::size_t removed_duplicate_faces = 0;
  std::size_t nonmanifold_edges_before = 0;
  std::size_t nonmanifold_edges_after = 0;
  std::size_t duplicated_vertices_for_edges = 0;
  std::size_t duplicated_vertices_for_fans = 0;
};

BoundingBox compute_bounding_box(const std::vector<Vec3f>& vertices);
MeshInfo describe_mesh(const Mesh& mesh);
Mesh preprocess_nonmanifold(const Mesh& mesh, MeshPreprocessStats* stats);
bool load_obj(const std::string& path, Mesh& mesh, std::string* error);
bool load_ply(const std::string& path, Mesh& mesh, std::string* error);
bool load_mesh(const std::string& path, Mesh& mesh, std::string* error);
bool write_obj(const std::string& path, const Mesh& mesh, std::string* error);

}  // namespace repro
