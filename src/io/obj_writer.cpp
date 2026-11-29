#include "mesh/mesh_types.h"

#include <cstddef>
#include <fstream>
#include <iomanip>

namespace repro {

bool write_obj(const std::string& path, const Mesh& mesh, std::string* error) {
  std::ofstream out(path);
  if (!out) {
    if (error) *error = "failed to open OBJ for writing: " + path;
    return false;
  }
  out << std::setprecision(9);
  const bool has_colors = mesh.colors.size() == mesh.vertices.size();
  const bool has_texcoords = mesh.texcoords.size() == mesh.vertices.size();
  const bool has_normals = mesh.normals.size() == mesh.vertices.size();
  for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
    const auto& v = mesh.vertices[i];
    out << "v " << v.x << ' ' << v.y << ' ' << v.z;
    if (has_colors) {
      const auto& c = mesh.colors[i];
      out << ' ' << c.x << ' ' << c.y << ' ' << c.z;
    }
    out << '\n';
  }
  if (has_texcoords) {
    for (const auto& uv : mesh.texcoords) {
      out << "vt " << uv.x << ' ' << uv.y << '\n';
    }
  }
  if (has_normals) {
    for (const auto& n : mesh.normals) {
      out << "vn " << n.x << ' ' << n.y << ' ' << n.z << '\n';
    }
  }
  for (const auto& f : mesh.faces) {
    out << "f";
    for (int vertex : f.v) {
      const int index = vertex + 1;
      if (has_texcoords && has_normals) {
        out << ' ' << index << '/' << index << '/' << index;
      } else if (has_texcoords) {
        out << ' ' << index << '/' << index;
      } else if (has_normals) {
        out << ' ' << index << "//" << index;
      } else {
        out << ' ' << index;
      }
    }
    out << '\n';
  }
  return true;
}

}  // namespace repro
