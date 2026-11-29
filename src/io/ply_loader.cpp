#include "mesh/mesh_types.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace repro {
namespace {

enum class PlyFormat {
  Ascii,
  BinaryLittleEndian,
  BinaryBigEndian,
};

enum class PlyPropertyKind {
  Scalar,
  List,
};

struct PlyProperty {
  PlyPropertyKind kind = PlyPropertyKind::Scalar;
  std::string name;
  std::string type;
  std::string count_type;
  std::string item_type;
};

struct PlyElement {
  std::string name;
  std::size_t count = 0;
  std::vector<PlyProperty> properties;
};

std::size_t type_size(const std::string& type) {
  if (type == "char" || type == "int8" || type == "uchar" || type == "uint8") return 1;
  if (type == "short" || type == "int16" || type == "ushort" || type == "uint16") return 2;
  if (type == "int" || type == "int32" || type == "uint" || type == "uint32" || type == "float" ||
      type == "float32") {
    return 4;
  }
  if (type == "double" || type == "float64" || type == "long" || type == "int64" ||
      type == "ulong" || type == "uint64") {
    return 8;
  }
  throw std::runtime_error("unsupported PLY scalar type: " + type);
}

std::string lower_name(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

bool integral_type(const std::string& type) {
  return type == "char" || type == "int8" || type == "uchar" || type == "uint8" ||
         type == "short" || type == "int16" || type == "ushort" || type == "uint16" ||
         type == "int" || type == "int32" || type == "uint" || type == "uint32" ||
         type == "long" || type == "int64" || type == "ulong" || type == "uint64";
}

float color_value(double value, const std::string& type) {
  if (integral_type(type) || value > 1.0) {
    return static_cast<float>(std::max(0.0, std::min(255.0, value)) / 255.0);
  }
  return static_cast<float>(std::max(0.0, std::min(1.0, value)));
}

bool is_u_name(const std::string& name) {
  return name == "u" || name == "s" || name == "texture_u" || name == "texture_s" ||
         name == "texcoord_u" || name == "texcoord_s";
}

bool is_v_name(const std::string& name) {
  return name == "v" || name == "t" || name == "texture_v" || name == "texture_t" ||
         name == "texcoord_v" || name == "texcoord_t";
}

bool is_scalar_attribute_name(const std::string& name) {
  return name == "intensity" || name == "quality" || name == "confidence" ||
         name == "scalar" || name == "value";
}

bool is_big_endian_host() {
  const std::uint16_t value = 0x0102;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
  return bytes[0] == 0x01;
}

template <typename T>
T byte_swap(T value) {
  std::array<unsigned char, sizeof(T)> src{};
  std::array<unsigned char, sizeof(T)> dst{};
  std::memcpy(src.data(), &value, sizeof(T));
  for (std::size_t i = 0; i < sizeof(T); ++i) {
    dst[i] = src[sizeof(T) - 1 - i];
  }
  std::memcpy(&value, dst.data(), sizeof(T));
  return value;
}

template <typename T>
T read_binary_value(std::istream& in, bool file_big_endian) {
  T value{};
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!in) {
    throw std::runtime_error("unexpected EOF in binary PLY payload");
  }
  if (file_big_endian != is_big_endian_host() && sizeof(T) > 1) {
    value = byte_swap(value);
  }
  return value;
}

double read_binary_scalar(std::istream& in, const std::string& type, bool file_big_endian) {
  if (type == "char" || type == "int8") return read_binary_value<std::int8_t>(in, file_big_endian);
  if (type == "uchar" || type == "uint8") return read_binary_value<std::uint8_t>(in, file_big_endian);
  if (type == "short" || type == "int16") return read_binary_value<std::int16_t>(in, file_big_endian);
  if (type == "ushort" || type == "uint16") return read_binary_value<std::uint16_t>(in, file_big_endian);
  if (type == "int" || type == "int32") return read_binary_value<std::int32_t>(in, file_big_endian);
  if (type == "uint" || type == "uint32") return read_binary_value<std::uint32_t>(in, file_big_endian);
  if (type == "float" || type == "float32") return read_binary_value<float>(in, file_big_endian);
  if (type == "double" || type == "float64") return read_binary_value<double>(in, file_big_endian);
  if (type == "long" || type == "int64") return static_cast<double>(read_binary_value<std::int64_t>(in, file_big_endian));
  if (type == "ulong" || type == "uint64") return static_cast<double>(read_binary_value<std::uint64_t>(in, file_big_endian));
  throw std::runtime_error("unsupported PLY scalar type: " + type);
}

std::int64_t read_binary_int(std::istream& in, const std::string& type, bool file_big_endian) {
  return static_cast<std::int64_t>(read_binary_scalar(in, type, file_big_endian));
}

double read_ascii_scalar(std::istream& in, const std::string& type) {
  (void)type;
  double value = 0.0;
  if (!(in >> value)) {
    throw std::runtime_error("unexpected EOF in ASCII PLY payload");
  }
  return value;
}

std::int64_t read_ascii_int(std::istream& in, const std::string& type) {
  (void)type;
  std::int64_t value = 0;
  if (!(in >> value)) {
    throw std::runtime_error("unexpected EOF in ASCII PLY payload");
  }
  return value;
}

void add_face_indices(const std::vector<int>& indices, Mesh& mesh) {
  if (indices.size() < 3) {
    return;
  }
  for (std::size_t i = 1; i + 1 < indices.size(); ++i) {
    mesh.faces.push_back(Face{{indices[0], indices[i], indices[i + 1]}});
  }
}

void skip_ascii_list(std::istream& in, const PlyProperty& prop) {
  const auto count = read_ascii_int(in, prop.count_type);
  for (std::int64_t i = 0; i < count; ++i) {
    (void)read_ascii_scalar(in, prop.item_type);
  }
}

void skip_binary_list(std::istream& in, const PlyProperty& prop, bool file_big_endian) {
  const auto count = read_binary_int(in, prop.count_type, file_big_endian);
  const auto bytes = static_cast<std::streamoff>(type_size(prop.item_type) * static_cast<std::size_t>(count));
  in.seekg(bytes, std::ios::cur);
  if (!in) {
    throw std::runtime_error("unexpected EOF while skipping PLY list");
  }
}

}  // namespace

bool load_ply(const std::string& path, Mesh& mesh, std::string* error) {
  try {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      if (error) *error = "failed to open PLY: " + path;
      return false;
    }

    std::string line;
    if (!std::getline(in, line) || line != "ply") {
      if (error) *error = "not a PLY file: " + path;
      return false;
    }

    PlyFormat format = PlyFormat::Ascii;
    std::vector<PlyElement> elements;
    PlyElement* current = nullptr;
    while (std::getline(in, line)) {
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      if (line == "end_header") {
        break;
      }
      if (line.empty() || line.rfind("comment", 0) == 0 || line.rfind("obj_info", 0) == 0) {
        continue;
      }
      std::istringstream iss(line);
      std::string tag;
      iss >> tag;
      if (tag == "format") {
        std::string format_name;
        iss >> format_name;
        if (format_name == "ascii") {
          format = PlyFormat::Ascii;
        } else if (format_name == "binary_little_endian") {
          format = PlyFormat::BinaryLittleEndian;
        } else if (format_name == "binary_big_endian") {
          format = PlyFormat::BinaryBigEndian;
        } else {
          if (error) *error = "unsupported PLY format: " + format_name;
          return false;
        }
      } else if (tag == "element") {
        PlyElement element;
        iss >> element.name >> element.count;
        elements.push_back(std::move(element));
        current = &elements.back();
      } else if (tag == "property" && current) {
        std::string maybe_list;
        iss >> maybe_list;
        PlyProperty prop;
        if (maybe_list == "list") {
          prop.kind = PlyPropertyKind::List;
          iss >> prop.count_type >> prop.item_type >> prop.name;
        } else {
          prop.kind = PlyPropertyKind::Scalar;
          prop.type = maybe_list;
          iss >> prop.name;
        }
        current->properties.push_back(std::move(prop));
      }
    }

    Mesh result;
    result.source_path = path;
    const bool file_big_endian = format == PlyFormat::BinaryBigEndian;
    const bool binary = format != PlyFormat::Ascii;

    for (const auto& element : elements) {
      if (element.name == "vertex") {
        result.vertices.reserve(result.vertices.size() + element.count);
        result.normals.reserve(result.normals.size() + element.count);
        result.texcoords.reserve(result.texcoords.size() + element.count);
        result.colors.reserve(result.colors.size() + element.count);
        result.scalar_attributes.reserve(result.scalar_attributes.size() + element.count);
        bool any_normal = false;
        bool any_texcoord = false;
        bool any_color = false;
        bool any_scalar_attribute = false;
        for (std::size_t i = 0; i < element.count; ++i) {
          Vec3f v;
          Vec3f normal;
          Vec2f texcoord;
          Vec3f color;
          float scalar_attribute = 0.0f;
          bool has_nx = false;
          bool has_ny = false;
          bool has_nz = false;
          bool has_u = false;
          bool has_v = false;
          bool has_red = false;
          bool has_green = false;
          bool has_blue = false;
          bool has_scalar_attribute = false;
          for (const auto& prop : element.properties) {
            if (prop.kind == PlyPropertyKind::List) {
              if (binary) {
                skip_binary_list(in, prop, file_big_endian);
              } else {
                skip_ascii_list(in, prop);
              }
              continue;
            }
            const double value = binary ? read_binary_scalar(in, prop.type, file_big_endian)
                                        : read_ascii_scalar(in, prop.type);
            const std::string name = lower_name(prop.name);
            if (name == "x") v.x = static_cast<float>(value);
            if (name == "y") v.y = static_cast<float>(value);
            if (name == "z") v.z = static_cast<float>(value);
            if (name == "nx") {
              normal.x = static_cast<float>(value);
              has_nx = true;
            }
            if (name == "ny") {
              normal.y = static_cast<float>(value);
              has_ny = true;
            }
            if (name == "nz") {
              normal.z = static_cast<float>(value);
              has_nz = true;
            }
            if (is_u_name(name)) {
              texcoord.x = static_cast<float>(value);
              has_u = true;
            }
            if (is_v_name(name)) {
              texcoord.y = static_cast<float>(value);
              has_v = true;
            }
            if (name == "red" || name == "r" || name == "diffuse_red") {
              color.x = color_value(value, prop.type);
              has_red = true;
            }
            if (name == "green" || name == "g" || name == "diffuse_green") {
              color.y = color_value(value, prop.type);
              has_green = true;
            }
            if (name == "blue" || name == "b" || name == "diffuse_blue") {
              color.z = color_value(value, prop.type);
              has_blue = true;
            }
            if (is_scalar_attribute_name(name)) {
              scalar_attribute = static_cast<float>(value);
              has_scalar_attribute = true;
            }
          }
          result.vertices.push_back(v);
          const bool has_normal = has_nx && has_ny && has_nz;
          const bool has_texcoord = has_u && has_v;
          const bool has_color = has_red && has_green && has_blue;
          any_normal = any_normal || has_normal;
          any_texcoord = any_texcoord || has_texcoord;
          any_color = any_color || has_color;
          any_scalar_attribute = any_scalar_attribute || has_scalar_attribute;
          result.normals.push_back(has_normal ? normal : Vec3f{});
          result.texcoords.push_back(has_texcoord ? texcoord : Vec2f{});
          result.colors.push_back(has_color ? color : Vec3f{});
          result.scalar_attributes.push_back(has_scalar_attribute ? scalar_attribute : 0.0f);
        }
        if (!any_normal) {
          result.normals.clear();
        }
        if (!any_texcoord) {
          result.texcoords.clear();
        }
        if (!any_color) {
          result.colors.clear();
        }
        if (!any_scalar_attribute) {
          result.scalar_attributes.clear();
        }
      } else if (element.name == "face") {
        result.faces.reserve(result.faces.size() + element.count);
        for (std::size_t i = 0; i < element.count; ++i) {
          std::vector<int> indices;
          for (const auto& prop : element.properties) {
            if (prop.kind == PlyPropertyKind::Scalar) {
              if (binary) {
                (void)read_binary_scalar(in, prop.type, file_big_endian);
              } else {
                (void)read_ascii_scalar(in, prop.type);
              }
              continue;
            }
            const auto count = binary ? read_binary_int(in, prop.count_type, file_big_endian)
                                      : read_ascii_int(in, prop.count_type);
            std::vector<int> values;
            values.reserve(static_cast<std::size_t>(std::max<std::int64_t>(0, count)));
            for (std::int64_t j = 0; j < count; ++j) {
              const auto idx = binary ? read_binary_int(in, prop.item_type, file_big_endian)
                                      : read_ascii_int(in, prop.item_type);
              values.push_back(static_cast<int>(idx));
            }
            if (prop.name == "vertex_indices" || prop.name == "vertex_index") {
              indices = std::move(values);
            }
          }
          add_face_indices(indices, result);
        }
      } else {
        for (std::size_t i = 0; i < element.count; ++i) {
          for (const auto& prop : element.properties) {
            if (prop.kind == PlyPropertyKind::Scalar) {
              if (binary) {
                (void)read_binary_scalar(in, prop.type, file_big_endian);
              } else {
                (void)read_ascii_scalar(in, prop.type);
              }
            } else {
              if (binary) {
                skip_binary_list(in, prop, file_big_endian);
              } else {
                skip_ascii_list(in, prop);
              }
            }
          }
        }
      }
    }

    mesh = std::move(result);
    return true;
  } catch (const std::exception& ex) {
    if (error) *error = ex.what();
    return false;
  }
}

}  // namespace repro
