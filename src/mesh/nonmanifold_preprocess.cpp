#include "mesh/mesh_types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace repro {
namespace {

struct FaceKey {
  std::array<int, 3> v{};

  bool operator==(const FaceKey& other) const {
    return v == other.v;
  }
};

struct FaceKeyHash {
  std::size_t operator()(const FaceKey& key) const {
    std::size_t h = 1469598103934665603ull;
    for (int value : key.v) {
      h ^= static_cast<std::uint32_t>(value);
      h *= 1099511628211ull;
    }
    return h;
  }
};

std::uint64_t directed_key(int a, int b) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32U) |
         static_cast<std::uint32_t>(b);
}

std::uint64_t undirected_key(int a, int b) {
  return directed_key(std::min(a, b), std::max(a, b));
}

FaceKey sorted_face_key(const Face& face) {
  FaceKey key{{face.v[0], face.v[1], face.v[2]}};
  std::sort(key.v.begin(), key.v.end());
  return key;
}

bool valid_face(const Face& face, std::size_t vertex_count) {
  for (int v : face.v) {
    if (v < 0 || static_cast<std::size_t>(v) >= vertex_count) {
      return false;
    }
  }
  return true;
}

bool degenerate_face(const Face& face) {
  return face.v[0] == face.v[1] || face.v[1] == face.v[2] || face.v[2] == face.v[0];
}

std::size_t count_nonmanifold_edges(const Mesh& mesh) {
  std::unordered_map<std::uint64_t, int> edge_counts;
  edge_counts.reserve(mesh.faces.size() * 3);
  for (const Face& face : mesh.faces) {
    for (int e = 0; e < 3; ++e) {
      ++edge_counts[undirected_key(face.v[e], face.v[(e + 1) % 3])];
    }
  }
  std::size_t count = 0;
  for (const auto& item : edge_counts) {
    if (item.second > 2) {
      ++count;
    }
  }
  return count;
}

int duplicate_vertex(Mesh& mesh, int src) {
  const std::size_t old_size = mesh.vertices.size();
  mesh.vertices.push_back(mesh.vertices[static_cast<std::size_t>(src)]);
  if (mesh.normals.size() == old_size) {
    mesh.normals.push_back(mesh.normals[static_cast<std::size_t>(src)]);
  }
  if (mesh.texcoords.size() == old_size) {
    mesh.texcoords.push_back(mesh.texcoords[static_cast<std::size_t>(src)]);
  }
  if (mesh.colors.size() == old_size) {
    mesh.colors.push_back(mesh.colors[static_cast<std::size_t>(src)]);
  }
  if (mesh.scalar_attributes.size() == old_size) {
    mesh.scalar_attributes.push_back(mesh.scalar_attributes[static_cast<std::size_t>(src)]);
  }
  return static_cast<int>(old_size);
}

void replace_vertex_in_face(Face& face, int old_vertex, int new_vertex) {
  for (int& v : face.v) {
    if (v == old_vertex) {
      v = new_vertex;
    }
  }
}

Mesh remove_invalid_and_duplicate_faces(const Mesh& mesh, MeshPreprocessStats* stats) {
  Mesh out;
  out.vertices = mesh.vertices;
  if (mesh.normals.size() == mesh.vertices.size()) {
    out.normals = mesh.normals;
  }
  if (mesh.texcoords.size() == mesh.vertices.size()) {
    out.texcoords = mesh.texcoords;
  }
  if (mesh.colors.size() == mesh.vertices.size()) {
    out.colors = mesh.colors;
  }
  if (mesh.scalar_attributes.size() == mesh.vertices.size()) {
    out.scalar_attributes = mesh.scalar_attributes;
  }
  out.source_path = mesh.source_path;

  std::unordered_set<FaceKey, FaceKeyHash> seen;
  seen.reserve(mesh.faces.size());
  out.faces.reserve(mesh.faces.size());
  for (const Face& face : mesh.faces) {
    if (!valid_face(face, mesh.vertices.size())) {
      if (stats) ++stats->removed_invalid_faces;
      continue;
    }
    if (degenerate_face(face)) {
      if (stats) ++stats->removed_degenerate_faces;
      continue;
    }
    const FaceKey key = sorted_face_key(face);
    if (!seen.insert(key).second) {
      if (stats) ++stats->removed_duplicate_faces;
      continue;
    }
    out.faces.push_back(face);
  }
  return out;
}

void split_nonmanifold_edges(Mesh& mesh, MeshPreprocessStats* stats) {
  std::unordered_map<std::uint64_t, std::vector<int>> edge_faces;
  edge_faces.reserve(mesh.faces.size() * 3);
  for (std::size_t face_id = 0; face_id < mesh.faces.size(); ++face_id) {
    const Face& face = mesh.faces[face_id];
    for (int e = 0; e < 3; ++e) {
      edge_faces[undirected_key(face.v[e], face.v[(e + 1) % 3])].push_back(
          static_cast<int>(face_id));
    }
  }

  for (const auto& item : edge_faces) {
    const std::vector<int>& faces = item.second;
    if (faces.size() <= 2) {
      continue;
    }
    const int keep_face = faces[0];
    const Face& base = mesh.faces[static_cast<std::size_t>(keep_face)];
    int a = -1;
    int b = -1;
    for (int e = 0; e < 3; ++e) {
      const std::uint64_t key = undirected_key(base.v[e], base.v[(e + 1) % 3]);
      if (key == item.first) {
        a = base.v[e];
        b = base.v[(e + 1) % 3];
        break;
      }
    }
    if (a < 0 || b < 0) {
      continue;
    }
    for (std::size_t i = 2; i < faces.size(); ++i) {
      const int new_a = duplicate_vertex(mesh, a);
      const int new_b = duplicate_vertex(mesh, b);
      Face& face = mesh.faces[static_cast<std::size_t>(faces[i])];
      replace_vertex_in_face(face, a, new_a);
      replace_vertex_in_face(face, b, new_b);
      if (stats) stats->duplicated_vertices_for_edges += 2;
    }
  }
}

void split_nonmanifold_vertex_fans(Mesh& mesh, MeshPreprocessStats* stats) {
  const std::size_t initial_vertex_count = mesh.vertices.size();
  std::vector<std::vector<int>> incident(initial_vertex_count);
  for (std::size_t face_id = 0; face_id < mesh.faces.size(); ++face_id) {
    for (int v : mesh.faces[face_id].v) {
      if (v >= 0 && static_cast<std::size_t>(v) < initial_vertex_count) {
        incident[static_cast<std::size_t>(v)].push_back(static_cast<int>(face_id));
      }
    }
  }

  for (std::size_t vertex = 0; vertex < initial_vertex_count; ++vertex) {
    const std::vector<int>& faces = incident[vertex];
    if (faces.size() <= 1) {
      continue;
    }

    std::unordered_map<int, int> local_index;
    local_index.reserve(faces.size());
    for (std::size_t i = 0; i < faces.size(); ++i) {
      local_index[faces[i]] = static_cast<int>(i);
    }

    std::unordered_map<std::uint64_t, std::vector<int>> spoke_edges;
    spoke_edges.reserve(faces.size() * 2);
    for (int face_id : faces) {
      const Face& face = mesh.faces[static_cast<std::size_t>(face_id)];
      for (int e = 0; e < 3; ++e) {
        const int a = face.v[e];
        const int b = face.v[(e + 1) % 3];
        if (a == static_cast<int>(vertex) || b == static_cast<int>(vertex)) {
          spoke_edges[undirected_key(a, b)].push_back(face_id);
        }
      }
    }

    std::vector<std::vector<int>> adjacency(faces.size());
    for (const auto& item : spoke_edges) {
      const std::vector<int>& edge_faces = item.second;
      if (edge_faces.size() != 2) {
        continue;
      }
      const auto a_it = local_index.find(edge_faces[0]);
      const auto b_it = local_index.find(edge_faces[1]);
      if (a_it == local_index.end() || b_it == local_index.end()) {
        continue;
      }
      adjacency[static_cast<std::size_t>(a_it->second)].push_back(b_it->second);
      adjacency[static_cast<std::size_t>(b_it->second)].push_back(a_it->second);
    }

    std::vector<int> component(faces.size(), -1);
    int component_count = 0;
    for (std::size_t i = 0; i < faces.size(); ++i) {
      if (component[i] >= 0) {
        continue;
      }
      std::queue<int> queue;
      queue.push(static_cast<int>(i));
      component[i] = component_count;
      while (!queue.empty()) {
        const int cur = queue.front();
        queue.pop();
        for (int next : adjacency[static_cast<std::size_t>(cur)]) {
          if (component[static_cast<std::size_t>(next)] < 0) {
            component[static_cast<std::size_t>(next)] = component_count;
            queue.push(next);
          }
        }
      }
      ++component_count;
    }

    if (component_count <= 1) {
      continue;
    }
    std::vector<int> component_vertex(static_cast<std::size_t>(component_count),
                                      static_cast<int>(vertex));
    for (int c = 1; c < component_count; ++c) {
      component_vertex[static_cast<std::size_t>(c)] =
          duplicate_vertex(mesh, static_cast<int>(vertex));
      if (stats) ++stats->duplicated_vertices_for_fans;
    }
    for (std::size_t i = 0; i < faces.size(); ++i) {
      const int c = component[i];
      const int new_vertex = component_vertex[static_cast<std::size_t>(c)];
      if (new_vertex != static_cast<int>(vertex)) {
        replace_vertex_in_face(mesh.faces[static_cast<std::size_t>(faces[i])],
                               static_cast<int>(vertex), new_vertex);
      }
    }
  }
}

}  // namespace

Mesh preprocess_nonmanifold(const Mesh& mesh, MeshPreprocessStats* stats) {
  MeshPreprocessStats local;
  local.input_vertices = mesh.vertices.size();
  local.input_faces = mesh.faces.size();
  local.nonmanifold_edges_before = count_nonmanifold_edges(mesh);

  Mesh out = remove_invalid_and_duplicate_faces(mesh, &local);
  split_nonmanifold_edges(out, &local);
  split_nonmanifold_vertex_fans(out, &local);

  local.output_vertices = out.vertices.size();
  local.output_faces = out.faces.size();
  local.nonmanifold_edges_after = count_nonmanifold_edges(out);
  if (stats) {
    *stats = local;
  }
  return out;
}

}  // namespace repro
