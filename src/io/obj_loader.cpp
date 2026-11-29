#include "mesh/mesh_types.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace repro {
namespace {

struct ObjFaceVertex {
  int v = -1;
  int vt = -1;
  int vn = -1;
};

std::string lowercase_extension(std::string path) {
  const auto pos = path.find_last_of('.');
  if (pos == std::string::npos) {
    return {};
  }
  std::string ext = path.substr(pos + 1);
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return ext;
}

bool parse_obj_index_component(const std::string& token, int count, int* out) {
  if (token.empty()) {
    return false;
  }
  int idx = std::stoi(token);
  if (idx > 0) {
    idx -= 1;
  } else if (idx < 0) {
    idx = count + idx;
  } else {
    return false;
  }
  if (idx < 0 || idx >= count) {
    return false;
  }
  *out = idx;
  return true;
}

bool parse_optional_obj_index(const std::string& token, int count, int* out) {
  if (token.empty()) {
    *out = -1;
    return true;
  }
  return parse_obj_index_component(token, count, out);
}

bool parse_obj_face_vertex(const std::string& token,
                           int vertex_count,
                           int texcoord_count,
                           int normal_count,
                           ObjFaceVertex* out) {
  const auto slash0 = token.find('/');
  if (slash0 == std::string::npos) {
    return parse_obj_index_component(token, vertex_count, &out->v);
  }
  const auto slash1 = token.find('/', slash0 + 1);
  const std::string v_token = token.substr(0, slash0);
  const std::string vt_token =
      slash1 == std::string::npos ? token.substr(slash0 + 1)
                                  : token.substr(slash0 + 1, slash1 - slash0 - 1);
  const std::string vn_token =
      slash1 == std::string::npos ? std::string{} : token.substr(slash1 + 1);
  if (!parse_obj_index_component(v_token, vertex_count, &out->v)) {
    return false;
  }
  if (!parse_optional_obj_index(vt_token, texcoord_count, &out->vt)) {
    return false;
  }
  if (!parse_optional_obj_index(vn_token, normal_count, &out->vn)) {
    return false;
  }
  return true;
}

}  // namespace

bool load_obj(const std::string& path, Mesh& mesh, std::string* error) {
  std::ifstream in(path);
  if (!in) {
    if (error) *error = "failed to open OBJ: " + path;
    return false;
  }

  Mesh result;
  result.source_path = path;
  std::vector<Vec2f> raw_texcoords;
  std::vector<Vec3f> raw_normals;
  bool any_color = false;
  bool any_texcoord = false;
  bool any_normal = false;
  std::string line;
  std::size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream iss(line);
    std::string tag;
    iss >> tag;
    if (tag == "v") {
      Vec3f v;
      if (!(iss >> v.x >> v.y >> v.z)) {
        if (error) *error = "invalid vertex at line " + std::to_string(line_no);
        return false;
      }
      result.vertices.push_back(v);
      if (any_texcoord) {
        result.texcoords.push_back(Vec2f{});
      }
      if (any_normal) {
        result.normals.push_back(Vec3f{});
      }
      float r = 0.0f;
      float g = 0.0f;
      float b = 0.0f;
      if (iss >> r >> g >> b) {
        if (!any_color) {
          result.colors.resize(result.vertices.size() - 1);
          any_color = true;
        }
        result.colors.push_back(Vec3f{r, g, b});
      } else if (any_color) {
        result.colors.push_back(Vec3f{});
      }
    } else if (tag == "vt") {
      Vec2f uv;
      if (!(iss >> uv.x >> uv.y)) {
        if (error) *error = "invalid texcoord at line " + std::to_string(line_no);
        return false;
      }
      raw_texcoords.push_back(uv);
    } else if (tag == "vn") {
      Vec3f n;
      if (!(iss >> n.x >> n.y >> n.z)) {
        if (error) *error = "invalid normal at line " + std::to_string(line_no);
        return false;
      }
      raw_normals.push_back(n);
    } else if (tag == "f") {
      std::vector<ObjFaceVertex> indices;
      std::string token;
      while (iss >> token) {
        ObjFaceVertex fv;
        if (!parse_obj_face_vertex(token,
                                   static_cast<int>(result.vertices.size()),
                                   static_cast<int>(raw_texcoords.size()),
                                   static_cast<int>(raw_normals.size()),
                                   &fv)) {
          if (error) *error = "invalid face index at line " + std::to_string(line_no);
          return false;
        }
        if (fv.vt >= 0) {
          if (!any_texcoord) {
            result.texcoords.assign(result.vertices.size(), Vec2f{});
            any_texcoord = true;
          }
          result.texcoords[static_cast<std::size_t>(fv.v)] =
              raw_texcoords[static_cast<std::size_t>(fv.vt)];
        }
        if (fv.vn >= 0) {
          if (!any_normal) {
            result.normals.assign(result.vertices.size(), Vec3f{});
            any_normal = true;
          }
          result.normals[static_cast<std::size_t>(fv.v)] =
              raw_normals[static_cast<std::size_t>(fv.vn)];
        }
        indices.push_back(fv);
      }
      if (indices.size() < 3) {
        continue;
      }
      for (std::size_t i = 1; i + 1 < indices.size(); ++i) {
        result.faces.push_back(Face{{indices[0].v, indices[i].v, indices[i + 1].v}});
      }
    }
  }

  if (!any_color) {
    result.colors.clear();
  }
  if (!any_texcoord) {
    result.texcoords.clear();
  }
  if (!any_normal) {
    result.normals.clear();
  }
  mesh = std::move(result);
  return true;
}

bool load_mesh(const std::string& path, Mesh& mesh, std::string* error) {
  const std::string ext = lowercase_extension(path);
  if (ext == "obj") {
    return load_obj(path, mesh, error);
  }
  if (ext == "ply") {
    return load_ply(path, mesh, error);
  }
  if (error) *error = "unsupported mesh extension: " + ext;
  return false;
}

}  // namespace repro
