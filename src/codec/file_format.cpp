#include "codec/compressed_mesh.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "connectivity/opcodes.h"
#include "gpu/device_arrays.h"
#include "mesh/active_border.h"
#include "mesh/active_border_update.h"
#include "mesh/halfedge_types.h"
#include "util/config.h"
#include "util/timer.h"

namespace repro {
namespace {

struct SeedFaceDisk {
  Vec3u q0;
  Vec3i d1;
  Vec3i d2;
};

struct RoundDisk {
  std::uint32_t seed_count = 0;
  std::uint32_t active_count = 0;
};

using OperationDisk = GpuOperationDisk;

struct StreamDisk {
  std::uint64_t count = 0;
  std::uint64_t encoded_bytes = 0;
};

struct AttributeDisk {
  std::uint32_t flags = 0;
  std::uint32_t normal_bits = 0;
  std::uint32_t attr_bits = 0;
  std::uint32_t reserved = 0;
  Vec3f texcoord_min;
  Vec3f texcoord_max;
  Vec3f color_min;
  Vec3f color_max;
  float scalar_min = 0.0f;
  float scalar_max = 0.0f;
  StreamDisk normals;
  StreamDisk texcoords;
  StreamDisk colors;
  StreamDisk scalars;
};

constexpr std::uint32_t kAttrNormals = 1u << 0u;
constexpr std::uint32_t kAttrTexcoords = 1u << 1u;
constexpr std::uint32_t kAttrColors = 1u << 2u;
constexpr std::uint32_t kAttrScalars = 1u << 3u;

struct EncodedAttributeStreams {
  AttributeDisk disk;
  std::vector<std::uint8_t> normals;
  std::vector<std::uint8_t> texcoords;
  std::vector<std::uint8_t> colors;
  std::vector<std::uint8_t> scalars;
};

struct ActiveState {
  int he = -1;
  int original_start = -1;
  int original_end = -1;
  int original_prev = -1;
  int decoded_start = -1;
  int decoded_end = -1;
  int decoded_prev = -1;
};

struct DecodedActiveState {
  int he = -1;
  int decoded_start = -1;
  int decoded_end = -1;
  int decoded_prev = -1;
};

struct ActiveVertexRef {
  std::size_t edge_index = 0;
  int side = 0;
};

template <typename Edge>
std::vector<Edge> order_active_border_edges(const std::vector<Edge>& edges) {
  if (edges.size() < 2) {
    return edges;
  }

  std::unordered_map<int, std::vector<std::size_t>> edges_by_start;
  edges_by_start.reserve(edges.size() * 2 + 1);
  std::vector<std::size_t> seed_order(edges.size());
  for (std::size_t i = 0; i < edges.size(); ++i) {
    edges_by_start[edges[i].decoded_start].push_back(i);
    seed_order[i] = i;
  }
  auto by_decoded_edge = [&](std::size_t lhs, std::size_t rhs) {
    if (edges[lhs].decoded_start != edges[rhs].decoded_start) {
      return edges[lhs].decoded_start < edges[rhs].decoded_start;
    }
    if (edges[lhs].decoded_end != edges[rhs].decoded_end) {
      return edges[lhs].decoded_end < edges[rhs].decoded_end;
    }
    return lhs < rhs;
  };
  std::sort(seed_order.begin(), seed_order.end(), by_decoded_edge);
  for (auto& item : edges_by_start) {
    std::vector<std::size_t>& indices = item.second;
    std::sort(indices.begin(), indices.end(), by_decoded_edge);
  }

  std::vector<unsigned char> used(edges.size(), 0);
  std::vector<Edge> ordered;
  ordered.reserve(edges.size());
  std::size_t seed_cursor = 0;
  while (ordered.size() < edges.size()) {
    while (seed_cursor < seed_order.size() && used[seed_order[seed_cursor]]) {
      ++seed_cursor;
    }
    if (seed_cursor >= seed_order.size()) {
      break;
    }

    std::size_t current = seed_order[seed_cursor];
    while (current < edges.size() && !used[current]) {
      used[current] = 1;
      ordered.push_back(edges[current]);

      const int next_start = edges[current].decoded_end;
      auto next_it = edges_by_start.find(next_start);
      if (next_it == edges_by_start.end()) {
        break;
      }
      std::size_t next = edges.size();
      for (std::size_t candidate : next_it->second) {
        if (!used[candidate]) {
          next = candidate;
          break;
        }
      }
      if (next == edges.size()) {
        break;
      }
      current = next;
    }
  }

  return ordered.size() == edges.size() ? ordered : edges;
}

struct EncodedTopology {
  std::vector<SeedFaceDisk> seeds;
  std::vector<RoundDisk> rounds;
  std::vector<OperationDisk> operations;
  std::size_t decoded_vertex_count = 0;
  std::size_t new_vertex_ops = 0;
  std::size_t delta_new_vertex_ops = 0;
  std::size_t connect_ops = 0;
  std::size_t connect_next_ops = 0;
  std::size_t close_ops = 0;
  std::size_t border_ops = 0;
  std::vector<int> decoded_to_original;
  std::size_t gpu_classify_rounds = 0;
  std::size_t cpu_fallback_rounds = 0;
  double gpu_classify_ms = 0.0;
  double gpu_topology_round_ms = 0.0;
  bool strict_gpu_compress_used = false;
};

std::uint64_t file_size(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  return in ? static_cast<std::uint64_t>(in.tellg()) : 0;
}

constexpr std::uint8_t kCodeMask = 0x0f;
constexpr std::uint8_t kFlipFlag = 0x80;
constexpr std::uint8_t kSuppressedBorderFlag = 0x40;
constexpr std::uint16_t kSuppressNextBorder = 1u;

bool has_topology_delta(OpCode code) {
  return code == OpCode::DeltaNewVertex || code == OpCode::Connect ||
         code == OpCode::ConnectNext;
}

std::uint32_t zigzag_encode(int value) {
  if (value >= 0) {
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(value) * 2ull);
  }
  return static_cast<std::uint32_t>(static_cast<std::uint64_t>(-(value + 1)) * 2ull + 1ull);
}

std::uint64_t abs_i32_as_u64(int value) {
  const std::int64_t wide = static_cast<std::int64_t>(value);
  return wide < 0 ? static_cast<std::uint64_t>(-wide)
                  : static_cast<std::uint64_t>(wide);
}

int zigzag_decode(std::uint32_t value) {
  if ((value & 1u) == 0) {
    return static_cast<int>(value >> 1u);
  }
  return -static_cast<int>((value >> 1u) + 1u);
}

std::vector<std::uint32_t> encode_differential_signed_stream(const std::vector<int>& values) {
  std::vector<std::uint32_t> out;
  out.reserve(values.size());
  int previous = 0;
  for (int value : values) {
    out.push_back(zigzag_encode(value - previous));
    previous = value;
  }
  return out;
}

std::vector<int> decode_differential_signed_stream(const std::vector<std::uint32_t>& values) {
  std::vector<int> out;
  out.reserve(values.size());
  int previous = 0;
  for (std::uint32_t encoded : values) {
    const int value = previous + zigzag_decode(encoded);
    out.push_back(value);
    previous = value;
  }
  return out;
}

std::vector<std::uint32_t> encode_residual_stream(const std::vector<Vec3i>& residuals) {
  std::vector<std::uint32_t> out;
  out.reserve(residuals.size() * 3);
  for (const Vec3i& r : residuals) {
    out.push_back(zigzag_encode(r.x));
    out.push_back(zigzag_encode(r.y));
    out.push_back(zigzag_encode(r.z));
  }
  return out;
}

std::vector<Vec3i> decode_residual_stream(const std::vector<std::uint32_t>& values) {
  if (values.size() % 3 != 0) {
    throw std::runtime_error("geometry residual stream has invalid length");
  }
  std::vector<Vec3i> out(values.size() / 3);
  for (std::size_t i = 0; i < out.size(); ++i) {
    out[i] = Vec3i{zigzag_decode(values[3 * i + 0]),
                   zigzag_decode(values[3 * i + 1]),
                   zigzag_decode(values[3 * i + 2])};
  }
  return out;
}

std::vector<std::uint8_t> pack_u32_stream(const std::vector<std::uint32_t>& values) {
  std::vector<std::uint8_t> out;
  out.reserve(values.size() * 4);
  for (std::uint32_t value : values) {
    out.push_back(static_cast<std::uint8_t>(value & 0xffu));
    out.push_back(static_cast<std::uint8_t>((value >> 8u) & 0xffu));
    out.push_back(static_cast<std::uint8_t>((value >> 16u) & 0xffu));
    out.push_back(static_cast<std::uint8_t>((value >> 24u) & 0xffu));
  }
  return out;
}

std::vector<std::uint32_t> unpack_u32_stream(const std::vector<std::uint8_t>& bytes,
                                             std::size_t value_count) {
  if (bytes.size() != value_count * 4) {
    throw std::runtime_error("raw u32 attribute stream has invalid byte length");
  }
  std::vector<std::uint32_t> out(value_count);
  for (std::size_t i = 0; i < value_count; ++i) {
    out[i] = static_cast<std::uint32_t>(bytes[4 * i + 0]) |
             (static_cast<std::uint32_t>(bytes[4 * i + 1]) << 8u) |
             (static_cast<std::uint32_t>(bytes[4 * i + 2]) << 16u) |
             (static_cast<std::uint32_t>(bytes[4 * i + 3]) << 24u);
  }
  return out;
}

int quantize_scalar(float value, float min_value, float max_value, int bits) {
  if (bits <= 0 || max_value <= min_value) {
    return 0;
  }
  const double max_q = static_cast<double>((1u << bits) - 1u);
  const double t = (static_cast<double>(value) - static_cast<double>(min_value)) /
                   (static_cast<double>(max_value) - static_cast<double>(min_value));
  return static_cast<int>(std::llround(std::clamp(t, 0.0, 1.0) * max_q));
}

float dequantize_scalar(int value, float min_value, float max_value, int bits) {
  if (bits <= 0 || max_value <= min_value) {
    return min_value;
  }
  const double max_q = static_cast<double>((1u << bits) - 1u);
  const double t = static_cast<double>(value) / max_q;
  return static_cast<float>(static_cast<double>(min_value) +
                            t * (static_cast<double>(max_value) -
                                 static_cast<double>(min_value)));
}

Vec3f min_vec3(const Vec3f& a, const Vec3f& b) {
  return Vec3f{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

Vec3f max_vec3(const Vec3f& a, const Vec3f& b) {
  return Vec3f{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

std::uint64_t original_size_estimate(const Mesh& mesh, std::size_t vertex_count) {
  std::uint64_t bytes =
      static_cast<std::uint64_t>(vertex_count) * 3ULL * sizeof(float) +
      static_cast<std::uint64_t>(mesh.faces.size()) * 3ULL * sizeof(std::uint32_t);
  if (mesh.normals.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(vertex_count) * 3ULL * sizeof(float);
  }
  if (mesh.texcoords.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(vertex_count) * 2ULL * sizeof(float);
  }
  if (mesh.colors.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(vertex_count) * 3ULL * sizeof(float);
  }
  if (mesh.scalar_attributes.size() == mesh.vertices.size()) {
    bytes += static_cast<std::uint64_t>(vertex_count) * sizeof(float);
  }
  return bytes;
}

void fill_stats(const std::string& path,
                const Mesh& mesh,
                std::size_t vertex_count,
                CompressionStats* stats) {
  if (!stats) {
    return;
  }
  stats->compressed_bytes = file_size(path);
  stats->encoded_vertex_count = vertex_count;
  stats->original_bytes_estimate = original_size_estimate(mesh, vertex_count);
  stats->compression_ratio =
      stats->compressed_bytes == 0
          ? 0.0
          : static_cast<double>(stats->original_bytes_estimate) / static_cast<double>(stats->compressed_bytes);
  stats->bpv = vertex_count == 0
                   ? 0.0
                   : static_cast<double>(stats->compressed_bytes * 8ULL) /
                         static_cast<double>(vertex_count);
}

std::uint64_t directed_key(int a, int b) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32U) |
         static_cast<std::uint32_t>(b);
}

std::uint64_t undirected_key(int a, int b) {
  return directed_key(std::min(a, b), std::max(a, b));
}

Vec3i to_vec3i(const Vec3u& v) {
  return Vec3i{static_cast<int>(v.x), static_cast<int>(v.y), static_cast<int>(v.z)};
}

Vec3u add_residual(const Vec3i& predicted, const Vec3i& residual) {
  return Vec3u{
      static_cast<unsigned int>(predicted.x + residual.x),
      static_cast<unsigned int>(predicted.y + residual.y),
      static_cast<unsigned int>(predicted.z + residual.z),
  };
}

Vec3i predict_quantized(const std::vector<Vec3u>& qvertices,
                        int decoded_start,
                        int decoded_end,
                        int decoded_prev) {
  const Vec3i a = to_vec3i(qvertices[decoded_start]);
  const Vec3i b = to_vec3i(qvertices[decoded_end]);
  const Vec3i c = to_vec3i(qvertices[decoded_prev]);
  return Vec3i{a.x + b.x - c.x, a.y + b.y - c.y, a.z + b.z - c.z};
}

Vec3i residual_for_vertex(const std::vector<Vec3u>& qvertices,
                          int decoded_start,
                          int decoded_end,
                          int decoded_prev,
                          int original_target) {
  const Vec3i predicted = predict_quantized(qvertices, decoded_start, decoded_end, decoded_prev);
  const Vec3i actual = to_vec3i(qvertices[original_target]);
  return Vec3i{actual.x - predicted.x, actual.y - predicted.y, actual.z - predicted.z};
}

int third_vertex_across_edge(const Face& face, int a, int b) {
  for (int i = 0; i < 3; ++i) {
    const int v = face.v[i];
    if (v != a && v != b) {
      return v;
    }
  }
  return face.v[0];
}

OperationDisk make_op(OpCode code, int delta = 0, Vec3i residual = {}) {
  OperationDisk op;
  op.code = static_cast<std::uint8_t>(code);
  op.delta = delta;
  op.residual = residual;
  return op;
}

OperationDisk make_op(OpCode code, bool flip, int delta = 0, Vec3i residual = {}) {
  OperationDisk op = make_op(code, delta, residual);
  op.flip = flip ? 1 : 0;
  return op;
}

bool debug_decode_enabled() {
  return std::getenv("REPRO_DEBUG_DECODE") != nullptr;
}

bool creates_triangle(OpCode code) {
  return code == OpCode::NewVertex || code == OpCode::DeltaNewVertex ||
         code == OpCode::Connect || code == OpCode::ConnectNext;
}

int signed_shortest_active_delta(std::size_t active_count, std::size_t from, std::size_t to) {
  if (active_count == 0) {
    return 0;
  }
  const std::size_t forward = (to + active_count - from) % active_count;
  const std::size_t backward = (from + active_count - to) % active_count;
  if (forward <= backward) {
    return static_cast<int>(forward);
  }
  return -static_cast<int>(backward);
}

int zigzag_signed_delta(int value) {
  return value >= 0 ? value * 2 : -value * 2 - 1;
}

int unzigzag_signed_delta(int value) {
  return (value & 1) ? -((value + 1) / 2) : value / 2;
}

int pack_signed_active_vertex_delta(int signed_edge_delta, int side) {
  if (side != 0 && side != 1) {
    throw std::runtime_error("invalid active-border delta side");
  }
  return zigzag_signed_delta(signed_edge_delta) * 2 + side;
}

bool unpack_signed_active_vertex_delta(int delta, int& signed_edge_delta, int& side) {
  if (delta < 0) {
    return false;
  }
  signed_edge_delta = unzigzag_signed_delta(delta / 2);
  side = delta & 1;
  return true;
}

int encode_active_vertex_delta_from_refs(const std::vector<ActiveVertexRef>& refs,
                                         std::size_t active_count,
                                         std::size_t edge_index,
                                         int target_decoded) {
  if (refs.empty()) {
    throw std::runtime_error(
        "strict topology invariant failed: connect target is not on the active-border "
        "(decoded vertex " +
        std::to_string(target_decoded) + ")");
  }
  bool found = false;
  int best_edge_delta = 0;
  int best_side = 0;
  for (const ActiveVertexRef& ref : refs) {
    const int signed_delta =
        signed_shortest_active_delta(active_count, edge_index, ref.edge_index);
    const int abs_delta = std::abs(signed_delta);
    const int best_abs = std::abs(best_edge_delta);
    if (!found || abs_delta < best_abs ||
        (abs_delta == best_abs && signed_delta >= 0 && best_edge_delta < 0) ||
        (abs_delta == best_abs && signed_delta == best_edge_delta && ref.side < best_side)) {
      found = true;
      best_edge_delta = signed_delta;
      best_side = ref.side;
    }
  }
  if (!found) {
    throw std::runtime_error(
        "strict topology invariant failed: connect target is not on the active-border "
        "(decoded vertex " +
        std::to_string(target_decoded) + ")");
  }
  return pack_signed_active_vertex_delta(best_edge_delta, best_side);
}

int resolve_active_vertex_delta_legacy(const std::vector<DecodedActiveState>& active,
                                       std::size_t edge_index,
                                       int delta) {
  if (delta < 0) {
    return -delta - 1;
  }
  if (active.empty()) {
    return -1;
  }
  const std::size_t idx = (edge_index + static_cast<std::size_t>(delta >> 1)) % active.size();
  return (delta & 1) ? active[idx].decoded_end : active[idx].decoded_start;
}

int resolve_active_vertex_delta_signed(const std::vector<DecodedActiveState>& active,
                                       std::size_t edge_index,
                                       int delta) {
  if (delta < 0) {
    return -1;
  }
  if (active.empty()) {
    return -1;
  }
  int signed_edge_delta = 0;
  int side = 0;
  if (!unpack_signed_active_vertex_delta(delta, signed_edge_delta, side)) {
    return -1;
  }
  const int active_count = static_cast<int>(active.size());
  int idx = static_cast<int>(edge_index) + signed_edge_delta;
  idx %= active_count;
  if (idx < 0) {
    idx += active_count;
  }
  const DecodedActiveState& edge = active[static_cast<std::size_t>(idx)];
  return side ? edge.decoded_end : edge.decoded_start;
}

int encode_creator_delta(std::size_t active_count, std::size_t edge_index, int creator) {
  return signed_shortest_active_delta(active_count, edge_index, static_cast<std::size_t>(creator));
}

int resolve_creator_delta_legacy(std::size_t active_count, std::size_t edge_index, int delta) {
  if (active_count == 0 || delta < 0) {
    return -1;
  }
  return static_cast<int>((edge_index + static_cast<std::size_t>(delta)) % active_count);
}

int resolve_creator_delta_signed(std::size_t active_count, std::size_t edge_index, int delta) {
  if (active_count == 0) {
    return -1;
  }
  int idx = static_cast<int>(edge_index) + delta;
  const int count = static_cast<int>(active_count);
  idx %= count;
  if (idx < 0) {
    idx += count;
  }
  return idx;
}

bool operation_flip_from_halfedge(const Mesh& mesh,
                                  const ActiveState& edge,
                                  int target_face,
                                  int opp_local) {
  if (target_face < 0 || static_cast<std::size_t>(target_face) >= mesh.faces.size() ||
      opp_local < 0) {
    return false;
  }
  const Face& face = mesh.faces[target_face];
  const int local = opp_local % 3;
  return he_start_vertex(face, local) == edge.original_start &&
         he_end_vertex(face, local) == edge.original_end;
}

GpuRoundClassification cpu_classify_active_edges(const std::vector<int>& active_he,
                                                 const std::vector<Face>& faces,
                                                 const std::vector<int>& opp_he,
                                                 const std::vector<unsigned char>& visited_face,
                                                 const std::vector<unsigned char>& visited_vertex) {
  GpuRoundClassification out;
  out.cur_face.assign(active_he.size(), -1);
  out.local_edge.assign(active_he.size(), -1);
  out.target_face.assign(active_he.size(), -1);
  out.target_vertex.assign(active_he.size(), -1);
  out.opp_local.assign(active_he.size(), -1);
  out.v_start.assign(active_he.size(), -1);
  out.v_end.assign(active_he.size(), -1);
  out.physical_border.assign(active_he.size(), 0);
  out.already_visited_face.assign(active_he.size(), 0);
  out.target_vertex_new.assign(active_he.size(), 0);
  out.face_creator_id.assign(faces.size(), std::numeric_limits<int>::max());
  out.face_creator_count.assign(faces.size(), 0);
  out.vertex_creator_id.assign(visited_vertex.size(), std::numeric_limits<int>::max());

  for (std::size_t i = 0; i < active_he.size(); ++i) {
    const int he = active_he[i];
    const int face_id = he_face(he);
    const int local = he_local_edge(he);
    out.cur_face[i] = face_id;
    out.local_edge[i] = local;
    if (face_id < 0 || static_cast<std::size_t>(face_id) >= faces.size()) {
      out.physical_border[i] = 1;
      continue;
    }
    const Face& face = faces[face_id];
    out.v_start[i] = he_start_vertex(face, local);
    out.v_end[i] = he_end_vertex(face, local);
    const int opp = opp_he[he];
    if (opp < 0) {
      out.physical_border[i] = 1;
      continue;
    }
    const int target_face = he_face(opp);
    out.target_face[i] = target_face;
    out.opp_local[i] = he_local_edge(opp);
    if (target_face < 0 || static_cast<std::size_t>(target_face) >= faces.size() ||
        visited_face[target_face]) {
      out.already_visited_face[i] = 1;
      continue;
    }
    const int target_vertex =
        third_vertex_across_edge(faces[target_face], out.v_start[i], out.v_end[i]);
    out.target_vertex[i] = target_vertex;
    out.face_creator_id[target_face] =
        std::min(out.face_creator_id[target_face], static_cast<int>(i));
    ++out.face_creator_count[target_face];
    if (target_vertex >= 0 && static_cast<std::size_t>(target_vertex) < visited_vertex.size() &&
        !visited_vertex[target_vertex]) {
      out.target_vertex_new[i] = 1;
      out.vertex_creator_id[target_vertex] =
          std::min(out.vertex_creator_id[target_vertex], static_cast<int>(i));
    }
  }
  return out;
}

void add_seed_face(int face_id,
                   const Mesh& mesh,
                   const std::vector<Vec3u>& qvertices,
                   std::vector<unsigned char>& visited_face,
                   std::vector<unsigned char>& visited_vertex,
                   std::vector<int>& original_to_decoded,
                   std::vector<Vec3u>& decoded_qvertices,
                   std::vector<int>& decoded_to_original,
                   std::vector<ActiveState>& active,
                   EncodedTopology& encoded) {
  if (face_id < 0 || static_cast<std::size_t>(face_id) >= mesh.faces.size() ||
      visited_face[face_id]) {
    return;
  }
  const Face& face = mesh.faces[face_id];
  const int d0 = static_cast<int>(decoded_qvertices.size());
  decoded_qvertices.push_back(qvertices[face.v[0]]);
  decoded_to_original.push_back(face.v[0]);
  const int d1 = static_cast<int>(decoded_qvertices.size());
  decoded_qvertices.push_back(qvertices[face.v[1]]);
  decoded_to_original.push_back(face.v[1]);
  const int d2 = static_cast<int>(decoded_qvertices.size());
  decoded_qvertices.push_back(qvertices[face.v[2]]);
  decoded_to_original.push_back(face.v[2]);

  original_to_decoded[face.v[0]] = d0;
  original_to_decoded[face.v[1]] = d1;
  original_to_decoded[face.v[2]] = d2;
  visited_vertex[face.v[0]] = 1;
  visited_vertex[face.v[1]] = 1;
  visited_vertex[face.v[2]] = 1;
  visited_face[face_id] = 1;

  const Vec3i q0 = to_vec3i(qvertices[face.v[0]]);
  const Vec3i q1 = to_vec3i(qvertices[face.v[1]]);
  const Vec3i q2 = to_vec3i(qvertices[face.v[2]]);
  encoded.seeds.push_back(SeedFaceDisk{
      qvertices[face.v[0]],
      Vec3i{q1.x - q0.x, q1.y - q0.y, q1.z - q0.z},
      Vec3i{q2.x - q0.x, q2.y - q0.y, q2.z - q0.z},
  });
  active.push_back(ActiveState{he_index(face_id, 0), face.v[0], face.v[1], face.v[2], d0, d1, d2});
  active.push_back(ActiveState{he_index(face_id, 1), face.v[1], face.v[2], face.v[0], d1, d2, d0});
  active.push_back(ActiveState{he_index(face_id, 2), face.v[2], face.v[0], face.v[1], d2, d0, d1});
}

std::vector<int> exclusive_scan_with_cpu_fallback(const std::vector<int>& flags);

std::vector<ActiveState> compact_active_states_with_prefix_scan(
    const std::vector<ActiveState>& candidates,
    const std::vector<int>& keep_flags) {
  if (candidates.size() != keep_flags.size() || candidates.empty()) {
    return {};
  }
  const std::vector<int> offsets = exclusive_scan_with_cpu_fallback(keep_flags);
  const std::size_t out_size =
      static_cast<std::size_t>(offsets.back() + keep_flags.back());
  std::vector<ActiveState> out(out_size);
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (keep_flags[i]) {
      out[static_cast<std::size_t>(offsets[i])] = candidates[i];
    }
  }
  return out;
}

static_assert(sizeof(ActiveState) == sizeof(GpuActiveState),
              "ActiveState must match GpuActiveState for GPU topology rounds");

std::vector<GpuActiveState> to_gpu_active(const std::vector<ActiveState>& active) {
  std::vector<GpuActiveState> out(active.size());
  if (!active.empty()) {
    std::memcpy(out.data(), active.data(), active.size() * sizeof(GpuActiveState));
  }
  return out;
}

std::vector<ActiveState> from_gpu_active(const std::vector<GpuActiveState>& active) {
  std::vector<ActiveState> out(active.size());
  if (!active.empty()) {
    std::memcpy(out.data(), active.data(), active.size() * sizeof(ActiveState));
  }
  return out;
}

void append_topology_operations(EncodedTopology& encoded,
                              const std::vector<GpuOperationDisk>& operations) {
  encoded.operations.reserve(encoded.operations.size() + operations.size());
  for (const GpuOperationDisk& op : operations) {
    encoded.operations.push_back(op);
    switch (static_cast<OpCode>(op.code)) {
      case OpCode::Border:
        ++encoded.border_ops;
        break;
      case OpCode::NewVertex:
        ++encoded.new_vertex_ops;
        break;
      case OpCode::DeltaNewVertex:
        ++encoded.delta_new_vertex_ops;
        break;
      case OpCode::Connect:
        ++encoded.connect_ops;
        break;
      case OpCode::ConnectNext:
        ++encoded.connect_next_ops;
        break;
      case OpCode::Close:
        ++encoded.close_ops;
        break;
    }
  }
}

struct TopologyReplayState {
  std::vector<Vec3u> qvertices;
  std::vector<Face> faces;
  std::vector<int> opp_he;
  std::vector<unsigned char> opp_same_direction;
  std::vector<DecodedActiveState> active;
  std::vector<int> face_original_id;
};

void append_seed_to_decoded(const SeedFaceDisk& seed,
                            std::vector<Vec3u>& qvertices,
                            std::vector<Face>& faces,
                            std::vector<DecodedActiveState>& active);

void resize_decoded_halfedges(std::size_t face_count,
                              std::vector<int>& opp_he,
                              std::vector<unsigned char>& opp_same_direction);

void link_decoded_halfedges(int a,
                            int b,
                            bool same_direction,
                            std::vector<int>& opp_he,
                            std::vector<unsigned char>& opp_same_direction);

bool advance_topology_replay_round(TopologyReplayState& replay,
                                   const std::vector<OperationDisk>& round_ops,
                                   bool signed_topology_delta,
                                   std::string* error,
                                   bool debug_decode = false,
                                   int round_index = -1,
                                   bool apply_new_vertex_geometry = true,
                                   std::vector<int>* round_created_vertex_out = nullptr,
                                   const std::vector<int>* op_decoded_targets = nullptr,
                                   const std::vector<int>* per_op_original_target_face = nullptr,
                                   const std::vector<int>* preassigned_created_vertex = nullptr,
                                   bool use_decode_candidate_filter = false);

bool map_replay_active_to_gpu(const std::vector<DecodedActiveState>& replay_active,
                             const Mesh& mesh,
                             const std::vector<unsigned char>& visited_face,
                             const std::vector<int>& original_to_decoded,
                             std::vector<GpuActiveState>& out,
                             std::string* error,
                             const std::vector<int>* replay_face_original = nullptr);

void sync_replay_active_to_round(const std::vector<ActiveState>& active,
                                 TopologyReplayState& replay);

struct HostRoundEmitResult {
  std::vector<OperationDisk> round_ops;
  std::vector<int> per_op_original_target;
  std::vector<int> round_created_vertex;
};

HostRoundEmitResult emit_host_round_operations(
    const std::vector<ActiveState>& active,
    const GpuRoundClassification& gpu,
    const Mesh& mesh,
    const std::vector<Vec3u>& original_qvertices,
    std::vector<unsigned char>& visited_face,
    std::vector<unsigned char>& visited_vertex,
    std::vector<int>& original_to_decoded,
    std::vector<Vec3u>& decoded_qvertices,
    std::vector<int>& decoded_to_original,
    EncodedTopology& encoded,
    bool preassign_new_vertices);

void update_next_active_border_from_round(
    std::vector<ActiveState>& active,
    const std::vector<OperationDisk>& round_ops,
    const std::vector<int>& per_op_original_target,
    const GpuRoundClassification& gpu,
    const Mesh& mesh,
    const HalfEdgeMesh& halfedge,
    const std::vector<int>& original_to_decoded);

std::vector<DecodedActiveState> filter_decoded_candidates(
    const std::vector<DecodedActiveState>& candidates,
    const std::vector<int>& opp_he,
    int round_first_face,
    int round_face_count);

EncodedTopology encode_active_edge_stream_gpu(const Mesh& mesh,
                                              const HalfEdgeMesh& halfedge,
                                              const std::vector<Vec3u>& original_qvertices,
                                              int seed_count) {
  EncodedTopology encoded;
  std::vector<unsigned char> visited_face(mesh.faces.size(), 0);
  std::vector<unsigned char> visited_vertex(mesh.vertices.size(), 0);
  std::vector<int> original_to_decoded(mesh.vertices.size(), -1);
  std::vector<Vec3u> decoded_qvertices;
  std::vector<int> decoded_to_original;
  std::vector<ActiveState> active;
  std::vector<int> seed_original_face_ids;

  std::uint32_t pending_seed_count = 0;
  auto add_seed_batch_face = [&](int face_id) {
    const std::size_t before = encoded.seeds.size();
    add_seed_face(face_id, mesh, original_qvertices, visited_face, visited_vertex,
                  original_to_decoded, decoded_qvertices, decoded_to_original, active, encoded);
    if (encoded.seeds.size() != before) {
      ++pending_seed_count;
      seed_original_face_ids.push_back(face_id);
    }
  };

  for (int seed : select_uniform_seed_faces(static_cast<int>(mesh.faces.size()), seed_count)) {
    add_seed_batch_face(seed);
  }
  if (active.empty() && !mesh.faces.empty()) {
    add_seed_batch_face(0);
  }

  std::unique_ptr<GpuTopologyRoundContext> topo_ctx;
  const bool use_strict_gpu =
      strict_gpu_compress_pipeline_available() &&
      std::getenv("REPRO_DISABLE_STRICT_GPU") == nullptr;
  try {
    if (use_strict_gpu) {
      topo_ctx = std::make_unique<GpuTopologyRoundContext>(
          mesh.faces, halfedge.opp_he, original_qvertices,
          static_cast<int>(mesh.vertices.size()));
      topo_ctx->upload_state(visited_face, visited_vertex, original_to_decoded,
                             decoded_qvertices);
      encoded.strict_gpu_compress_used = true;
    }
  } catch (const std::exception&) {
    topo_ctx.reset();
    encoded.strict_gpu_compress_used = false;
  }

  std::unique_ptr<GpuClassifyContext> gpu_context;
  if (!topo_ctx) {
    try {
      gpu_context = std::make_unique<GpuClassifyContext>(
          mesh.faces, halfedge.opp_he, static_cast<int>(mesh.vertices.size()));
    } catch (const std::exception&) {
      gpu_context.reset();
    }
  }

  active = order_active_border_edges(active);
  TopologyReplayState topology_replay;
  for (std::size_t seed_index = 0; seed_index < encoded.seeds.size(); ++seed_index) {
    append_seed_to_decoded(encoded.seeds[seed_index], topology_replay.qvertices,
                           topology_replay.faces, topology_replay.active);
    resize_decoded_halfedges(topology_replay.faces.size(), topology_replay.opp_he,
                             topology_replay.opp_same_direction);
    if (seed_index < seed_original_face_ids.size()) {
      topology_replay.face_original_id.push_back(seed_original_face_ids[seed_index]);
    }
  }
  topology_replay.active = order_active_border_edges(topology_replay.active);
  int next_component_scan = 0;
  int gpu_active_count = static_cast<int>(active.size());
  int decoded_vertex_count = static_cast<int>(decoded_qvertices.size());
  if (topo_ctx) {
    topo_ctx->begin_encode_stream();
    if (gpu_active_count > 0) {
      topo_ctx->upload_active(to_gpu_active(active).data(), gpu_active_count);
    }
  }
  while ((topo_ctx ? gpu_active_count > 0 : !active.empty()) ||
         next_component_scan < static_cast<int>(mesh.faces.size())) {
    if ((topo_ctx ? gpu_active_count == 0 : active.empty())) {
      if (topo_ctx) {
        topo_ctx->download_state(visited_face, visited_vertex, original_to_decoded,
                                 decoded_qvertices);
        decoded_vertex_count = static_cast<int>(decoded_qvertices.size());
      }
      while (next_component_scan < static_cast<int>(mesh.faces.size()) &&
             visited_face[next_component_scan]) {
        ++next_component_scan;
      }
      if (next_component_scan < static_cast<int>(mesh.faces.size())) {
        if (topo_ctx) {
          // GPU rounds keep active border on device; CPU `active` is stale here.
          active.clear();
        }
        add_seed_batch_face(next_component_scan);
        if (topo_ctx) {
          decoded_vertex_count = static_cast<int>(decoded_qvertices.size());
          topo_ctx->upload_state(visited_face, visited_vertex, original_to_decoded,
                                 decoded_qvertices);
          if (!encoded.seeds.empty()) {
            append_seed_to_decoded(encoded.seeds.back(), topology_replay.qvertices,
                                   topology_replay.faces, topology_replay.active);
            resize_decoded_halfedges(topology_replay.faces.size(), topology_replay.opp_he,
                                     topology_replay.opp_same_direction);
            if (!seed_original_face_ids.empty()) {
              topology_replay.face_original_id.push_back(seed_original_face_ids.back());
            }
          }
          active = order_active_border_edges(active);
          gpu_active_count = static_cast<int>(active.size());
          topo_ctx->upload_active(to_gpu_active(active).data(), gpu_active_count);
        }
      }
      continue;
    }

    RoundDisk round;
    round.seed_count = pending_seed_count;
    if (topo_ctx) {
      topo_ctx->order_active_border_device(gpu_active_count);
      round.active_count = static_cast<std::uint32_t>(gpu_active_count);
    } else {
      active = order_active_border_edges(active);
      round.active_count = static_cast<std::uint32_t>(active.size());
    }
    pending_seed_count = 0;
    encoded.rounds.push_back(round);

    if (topo_ctx) {
      GpuRoundInplaceResult gpu_round =
          topo_ctx->advance_round_inplace(gpu_active_count, decoded_vertex_count);
      ++encoded.gpu_classify_rounds;
      decoded_vertex_count += gpu_round.new_vertex_count;
      gpu_active_count = gpu_round.next_active_count;
      continue;
    }

    std::vector<int> active_he;
    active_he.reserve(active.size());
    for (const ActiveState& edge : active) {
      active_he.push_back(edge.he);
    }
    GpuRoundClassification gpu;
    if (gpu_context) {
      try {
        gpu = gpu_context->classify(active_he, visited_face, visited_vertex);
        ++encoded.gpu_classify_rounds;
      } catch (const std::exception&) {
        gpu_context.reset();
        gpu = cpu_classify_active_edges(active_he, mesh.faces, halfedge.opp_he, visited_face,
                                        visited_vertex);
        ++encoded.cpu_fallback_rounds;
      }
    } else {
      gpu = cpu_classify_active_edges(active_he, mesh.faces, halfedge.opp_he, visited_face,
                                      visited_vertex);
      ++encoded.cpu_fallback_rounds;
    }
    encoded.gpu_classify_ms += gpu.milliseconds;

    const HostRoundEmitResult emit = emit_host_round_operations(
        active, gpu, mesh, original_qvertices, visited_face, visited_vertex, original_to_decoded,
        decoded_qvertices, decoded_to_original, encoded, true);
    update_next_active_border_from_round(active, emit.round_ops, emit.per_op_original_target, gpu,
                                         mesh, halfedge, original_to_decoded);
  }

  if (topo_ctx) {
    const GpuTopologyEncodeCollect collected = topo_ctx->finish_encode_stream();
    encoded.gpu_topology_round_ms = collected.total_round_ms;
    append_topology_operations(encoded, collected.operations);
    encoded.decoded_vertex_count = collected.decoded_to_original.size();
    encoded.decoded_to_original = collected.decoded_to_original;
    return encoded;
  }

  encoded.decoded_vertex_count = decoded_qvertices.size();
  encoded.decoded_to_original = std::move(decoded_to_original);
  return encoded;
}

HostRoundEmitResult emit_host_round_operations(
    const std::vector<ActiveState>& active,
    const GpuRoundClassification& gpu,
    const Mesh& mesh,
    const std::vector<Vec3u>& original_qvertices,
    std::vector<unsigned char>& visited_face,
    std::vector<unsigned char>& visited_vertex,
    std::vector<int>& original_to_decoded,
    std::vector<Vec3u>& decoded_qvertices,
    std::vector<int>& decoded_to_original,
    EncodedTopology& encoded,
    bool preassign_new_vertices) {
  HostRoundEmitResult out;
  out.round_ops.assign(active.size(), make_op(OpCode::Border));
  out.per_op_original_target.assign(active.size(), -1);
  out.round_created_vertex.assign(active.size(), -1);

  std::unordered_map<int, std::vector<ActiveVertexRef>> active_vertex_refs;
  active_vertex_refs.reserve(active.size() * 2 + 1);
  for (std::size_t i = 0; i < active.size(); ++i) {
    active_vertex_refs[active[i].decoded_start].push_back(ActiveVertexRef{i, 0});
    active_vertex_refs[active[i].decoded_end].push_back(ActiveVertexRef{i, 1});
  }
  auto encode_delta_to_active_vertex = [&](std::size_t edge_index, int target_decoded,
                                           int target_original, int target_face, OpCode code) {
    const auto refs = active_vertex_refs.find(target_decoded);
    if (refs == active_vertex_refs.end()) {
      std::ostringstream oss;
      const ActiveState& edge = active[edge_index];
      oss << "strict topology invariant failed: " << opcode_name(code)
          << " target is not on the active-border"
          << " round=" << (encoded.rounds.empty() ? 0 : encoded.rounds.size() - 1)
          << " active_count=" << active.size() << " edge_index=" << edge_index
          << " edge_he=" << edge.he << " target_face=" << target_face
          << " target_original=" << target_original << " target_decoded=" << target_decoded;
      throw std::runtime_error(oss.str());
    }
    return encode_active_vertex_delta_from_refs(refs->second, active.size(), edge_index,
                                                target_decoded);
  };

  std::vector<unsigned char> will_create_face(active.size(), 0);
  std::vector<int> effective_vertex_creator(mesh.vertices.size(), std::numeric_limits<int>::max());
  for (std::size_t i = 0; i < active.size(); ++i) {
    if (gpu.physical_border[i] || gpu.already_visited_face[i] || gpu.target_face[i] < 0) {
      continue;
    }
    const int target_face = gpu.target_face[i];
    const int count = gpu.face_creator_count[target_face];
    const int creator = gpu.face_creator_id[target_face];
    if (count > 1 && static_cast<int>(i) != creator) {
      continue;
    }
    will_create_face[i] = 1;
    const int tv = gpu.target_vertex[i];
    if (gpu.target_vertex_new[i] && tv >= 0) {
      effective_vertex_creator[tv] = std::min(effective_vertex_creator[tv], static_cast<int>(i));
    }
  }

  if (preassign_new_vertices) {
    for (std::size_t i = 0; i < active.size(); ++i) {
      const int tv = gpu.target_vertex[i];
      if (will_create_face[i] && gpu.target_vertex_new[i] && tv >= 0 &&
          effective_vertex_creator[tv] == static_cast<int>(i) && original_to_decoded[tv] < 0) {
        original_to_decoded[tv] = static_cast<int>(decoded_qvertices.size());
        decoded_qvertices.push_back(original_qvertices[tv]);
        decoded_to_original.push_back(tv);
      }
    }
  }

  for (std::size_t i = 0; i < active.size(); ++i) {
    const ActiveState& edge = active[i];
    if (gpu.physical_border[i] || gpu.already_visited_face[i] || gpu.target_face[i] < 0) {
      out.round_ops[i] = make_op(OpCode::Border);
      encoded.operations.push_back(out.round_ops[i]);
      ++encoded.border_ops;
      continue;
    }

    const int target_face = gpu.target_face[i];
    const int count = gpu.face_creator_count[target_face];
    const int creator = gpu.face_creator_id[target_face];
    if (count > 1 && static_cast<int>(i) != creator) {
      const OpCode code = count >= 3 ? OpCode::Close : OpCode::Border;
      out.round_ops[i] = make_op(code);
      encoded.operations.push_back(out.round_ops[i]);
      if (code == OpCode::Close) {
        ++encoded.close_ops;
      } else {
        ++encoded.border_ops;
      }
      continue;
    }

    const int target_original = gpu.target_vertex[i];
    const int target_decoded =
        target_original >= 0 ? original_to_decoded[static_cast<std::size_t>(target_original)] : -1;
    OpCode code = OpCode::Connect;
    int delta = 0;
    Vec3i residual{};
    const bool flip = operation_flip_from_halfedge(mesh, edge, target_face, gpu.opp_local[i]);

    if (gpu.target_vertex_new[i] && target_original >= 0 &&
        effective_vertex_creator[target_original] == static_cast<int>(i)) {
      code = OpCode::NewVertex;
      residual = residual_for_vertex(decoded_qvertices, edge.decoded_start, edge.decoded_end,
                                     edge.decoded_prev, target_decoded);
      visited_vertex[target_original] = 1;
      out.round_created_vertex[i] = target_decoded;
      ++encoded.new_vertex_ops;
    } else if (gpu.target_vertex_new[i] && target_original >= 0) {
      code = OpCode::DeltaNewVertex;
      delta = encode_creator_delta(active.size(), i, effective_vertex_creator[target_original]);
      ++encoded.delta_new_vertex_ops;
    } else if (count > 1) {
      code = OpCode::ConnectNext;
      delta = encode_delta_to_active_vertex(i, target_decoded, target_original, target_face, code);
      ++encoded.connect_next_ops;
    } else {
      code = OpCode::Connect;
      delta = encode_delta_to_active_vertex(i, target_decoded, target_original, target_face, code);
      ++encoded.connect_ops;
    }

    out.round_ops[i] = make_op(code, flip, delta, residual);
    encoded.operations.push_back(out.round_ops[i]);
    out.per_op_original_target[i] = target_face;
    visited_face[static_cast<std::size_t>(target_face)] = 1;
  }
  return out;
}

void update_next_active_border_from_round(
    std::vector<ActiveState>& active,
    const std::vector<OperationDisk>& round_ops,
    const std::vector<int>& per_op_original_target,
    const GpuRoundClassification& gpu,
    const Mesh& mesh,
    const HalfEdgeMesh& halfedge,
    const std::vector<int>& original_to_decoded) {
  struct CreatedFace {
    std::size_t edge_index = 0;
    int target_face = -1;
    int opp_local = -1;
    int face_creator_count = 1;
    ActiveState active_edge;
    int decoded_target = -1;
    OpCode code = OpCode::Border;
    bool flip = false;
  };
  std::vector<unsigned char> created_this_round(mesh.faces.size(), 0);
  std::vector<CreatedFace> created_faces;
  created_faces.reserve(active.size());
  for (std::size_t i = 0; i < active.size(); ++i) {
    const OpCode code = static_cast<OpCode>(round_ops[i].code);
    if (!creates_triangle(code)) {
      continue;
    }
    const int target_face = per_op_original_target[i];
    if (target_face < 0) {
      continue;
    }
    created_this_round[static_cast<std::size_t>(target_face)] = 1;
    const int target_original = gpu.target_vertex[i];
    const int decoded_target =
        target_original >= 0 ? original_to_decoded[static_cast<std::size_t>(target_original)] : -1;
    created_faces.push_back(
        CreatedFace{i, target_face, gpu.opp_local[i], gpu.face_creator_count[target_face],
                    active[i], decoded_target, code, round_ops[i].flip != 0});
  }

  std::vector<ActiveState> candidate_active;
  std::vector<int> keep_active;
  std::vector<std::uint64_t> candidate_keys;
  std::vector<int> candidate_eligible;
  candidate_active.reserve(created_faces.size() * 2);
  keep_active.reserve(created_faces.size() * 2);
  candidate_keys.reserve(created_faces.size() * 2);
  candidate_eligible.reserve(created_faces.size() * 2);
  auto queue_candidate = [&](const ActiveState& candidate) {
    int eligible = 0;
    std::uint64_t key = 0;
    if (candidate.he >= 0 &&
        static_cast<std::size_t>(candidate.he) < halfedge.opp_he.size()) {
      const int opp = halfedge.opp_he[candidate.he];
      bool internal_to_round = false;
      if (opp >= 0) {
        const int opp_face = he_face(opp);
        internal_to_round =
            opp_face >= 0 && static_cast<std::size_t>(opp_face) < created_this_round.size() &&
            created_this_round[static_cast<std::size_t>(opp_face)];
      }
      key = undirected_key(candidate.decoded_start, candidate.decoded_end);
      eligible = internal_to_round ? 0 : 1;
    }
    candidate_active.push_back(candidate);
    keep_active.push_back(0);
    candidate_keys.push_back(key);
    candidate_eligible.push_back(eligible);
  };
  auto matches_noncreator_active_edge = [&](const CreatedFace& created,
                                            const ActiveState& candidate) {
    if (created.face_creator_count <= 1) {
      return false;
    }
    const std::uint64_t candidate_key =
        undirected_key(candidate.original_start, candidate.original_end);
    for (std::size_t j = 0; j < active.size(); ++j) {
      if (j == created.edge_index || gpu.target_face[j] != created.target_face) {
        continue;
      }
      const std::uint64_t active_key =
          undirected_key(active[j].original_start, active[j].original_end);
      if (active_key == candidate_key) {
        return true;
      }
    }
    return false;
  };
  for (const CreatedFace& created : created_faces) {
    if (created.decoded_target < 0) {
      continue;
    }
    const int e1 = (created.opp_local + 1) % 3;
    const int e2 = (created.opp_local + 2) % 3;
    ActiveState c1;
    ActiveState c2;
    c1.he = he_index(created.target_face, e1);
    c2.he = he_index(created.target_face, e2);
    if (created.flip) {
      c1.decoded_start = created.active_edge.decoded_end;
      c1.decoded_end = created.decoded_target;
      c1.decoded_prev = created.active_edge.decoded_start;
      c2.decoded_start = created.decoded_target;
      c2.decoded_end = created.active_edge.decoded_start;
      c2.decoded_prev = created.active_edge.decoded_end;
    } else {
      c1.decoded_start = created.active_edge.decoded_start;
      c1.decoded_end = created.decoded_target;
      c1.decoded_prev = created.active_edge.decoded_end;
      c2.decoded_start = created.decoded_target;
      c2.decoded_end = created.active_edge.decoded_end;
      c2.decoded_prev = created.active_edge.decoded_start;
    }
    const Face& face = mesh.faces[static_cast<std::size_t>(created.target_face)];
    c1.original_start = he_start_vertex(face, e1);
    c1.original_end = he_end_vertex(face, e1);
    c1.original_prev = third_vertex_across_edge(face, c1.original_start, c1.original_end);
    c2.original_start = he_start_vertex(face, e2);
    c2.original_end = he_end_vertex(face, e2);
    c2.original_prev = third_vertex_across_edge(face, c2.original_start, c2.original_end);
    if (!matches_noncreator_active_edge(created, c1)) {
      queue_candidate(c1);
    }
    if (created.code != OpCode::ConnectNext ||
        !matches_noncreator_active_edge(created, c2)) {
      queue_candidate(c2);
    }
  }
  std::unordered_map<std::uint64_t, int> candidate_counts;
  candidate_counts.reserve(candidate_active.size() * 2 + 1);
  for (std::size_t i = 0; i < candidate_active.size(); ++i) {
    ++candidate_counts[candidate_keys[i]];
  }
  for (std::size_t i = 0; i < candidate_active.size(); ++i) {
    const auto count_it = candidate_counts.find(candidate_keys[i]);
    keep_active[i] = candidate_eligible[i] && count_it != candidate_counts.end() &&
                             count_it->second == 1
                         ? 1
                         : 0;
  }
  active = compact_active_states_with_prefix_scan(candidate_active, keep_active);
}

std::vector<DecodedActiveState> filter_decoded_candidates(
    const std::vector<DecodedActiveState>& candidates,
    const std::vector<int>& opp_he,
    int round_first_face,
    int round_face_count) {
  std::unordered_map<std::uint64_t, int> undirected_counts;
  undirected_counts.reserve(candidates.size() * 2 + 1);
  for (const auto& edge : candidates) {
    ++undirected_counts[undirected_key(edge.decoded_start, edge.decoded_end)];
  }
  std::vector<DecodedActiveState> out;
  std::unordered_set<std::uint64_t> emitted;
  for (const auto& edge : candidates) {
    if (edge.he >= 0 && static_cast<std::size_t>(edge.he) < opp_he.size()) {
      const int opp = opp_he[edge.he];
      const int opp_face = opp >= 0 ? he_face(opp) : -1;
      if (opp_face >= round_first_face && opp_face < round_first_face + round_face_count) {
        continue;
      }
    }
    const std::uint64_t key = undirected_key(edge.decoded_start, edge.decoded_end);
    const auto count_it = undirected_counts.find(key);
    if (count_it != undirected_counts.end() && count_it->second > 1) {
      continue;
    }
    if (emitted.insert(key).second) {
      out.push_back(edge);
    }
  }
  return out;
}

void sync_replay_active_to_round(const std::vector<ActiveState>& active,
                                 TopologyReplayState& replay) {
  std::vector<DecodedActiveState> synced;
  synced.reserve(active.size());
  for (const ActiveState& edge : active) {
    bool found = false;
    for (const DecodedActiveState& candidate : replay.active) {
      if (candidate.decoded_start == edge.decoded_start &&
          candidate.decoded_end == edge.decoded_end &&
          candidate.decoded_prev == edge.decoded_prev) {
        synced.push_back(candidate);
        found = true;
        break;
      }
    }
    if (!found) {
      synced.push_back(DecodedActiveState{edge.he, edge.decoded_start, edge.decoded_end,
                                          edge.decoded_prev});
    }
  }
  replay.active = std::move(synced);
}

void append_seed_to_decoded(const SeedFaceDisk& seed,
                            std::vector<Vec3u>& qvertices,
                            std::vector<Face>& faces,
                            std::vector<DecodedActiveState>& active) {
  const int d0 = static_cast<int>(qvertices.size());
  qvertices.push_back(seed.q0);
  const Vec3i q0 = to_vec3i(seed.q0);
  const int d1 = static_cast<int>(qvertices.size());
  qvertices.push_back(Vec3u{static_cast<unsigned int>(q0.x + seed.d1.x),
                            static_cast<unsigned int>(q0.y + seed.d1.y),
                            static_cast<unsigned int>(q0.z + seed.d1.z)});
  const int d2 = static_cast<int>(qvertices.size());
  qvertices.push_back(Vec3u{static_cast<unsigned int>(q0.x + seed.d2.x),
                            static_cast<unsigned int>(q0.y + seed.d2.y),
                            static_cast<unsigned int>(q0.z + seed.d2.z)});
  const int face_id = static_cast<int>(faces.size());
  faces.push_back(Face{{d0, d1, d2}});
  active.push_back(DecodedActiveState{he_index(face_id, 0), d0, d1, d2});
  active.push_back(DecodedActiveState{he_index(face_id, 1), d1, d2, d0});
  active.push_back(DecodedActiveState{he_index(face_id, 2), d2, d0, d1});
}

std::uint64_t sorted_triangle_key(int v0, int v1, int v2) {
  int verts[3] = {v0, v1, v2};
  std::sort(verts, verts + 3);
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(verts[0])) << 42U) |
         (static_cast<std::uint64_t>(static_cast<std::uint32_t>(verts[1])) << 21U) |
         static_cast<std::uint32_t>(verts[2]);
}

bool triangle_has_undirected_edge(int v0, int v1, int v2, int a, int b) {
  const std::uint64_t key = undirected_key(a, b);
  const int tri[3] = {v0, v1, v2};
  for (int i = 0; i < 3; ++i) {
    if (undirected_key(tri[i], tri[(i + 1) % 3]) == key) {
      return true;
    }
  }
  return false;
}

struct DecodedRoundTargetClassification {
  std::vector<int> active_logical_target;
  std::vector<int> active_face_creator_count;
};

DecodedRoundTargetClassification classify_decoded_round_targets(
    const std::vector<DecodedActiveState>& active,
    const std::vector<OperationDisk>& round_ops,
    const std::vector<int>& round_created_vertex,
    bool signed_topology_delta) {
  DecodedRoundTargetClassification out;
  const std::size_t active_count = active.size();
  out.active_logical_target.assign(active_count, -1);
  out.active_face_creator_count.assign(active_count, 1);

  std::unordered_map<std::uint64_t, std::vector<std::size_t>> edge_active;
  edge_active.reserve(active_count * 2 + 1);
  for (std::size_t i = 0; i < active_count; ++i) {
    edge_active[undirected_key(active[i].decoded_start, active[i].decoded_end)].push_back(i);
  }

  std::unordered_map<std::uint64_t, int> triangle_key_to_logical;
  std::vector<std::array<int, 3>> logical_triangles;
  std::vector<int> logical_counts;
  int next_logical = 0;

  auto resolve_target = [&](std::size_t i) -> int {
    const OperationDisk& op = round_ops[i];
    const OpCode code = static_cast<OpCode>(op.code);
    if (code == OpCode::NewVertex) {
      return round_created_vertex[i];
    }
    if (code == OpCode::DeltaNewVertex) {
      const int creator = signed_topology_delta
                              ? resolve_creator_delta_signed(round_created_vertex.size(), i,
                                                             op.delta)
                              : resolve_creator_delta_legacy(round_created_vertex.size(), i,
                                                             op.delta);
      if (creator < 0 || static_cast<std::size_t>(creator) >= round_created_vertex.size()) {
        return -1;
      }
      return round_created_vertex[static_cast<std::size_t>(creator)];
    }
    if (code == OpCode::Connect || code == OpCode::ConnectNext) {
      return signed_topology_delta ? resolve_active_vertex_delta_signed(active, i, op.delta)
                                   : resolve_active_vertex_delta_legacy(active, i, op.delta);
    }
    return -1;
  };

  auto collect_matching = [&](int v0, int v1, int v2) {
    std::unordered_set<std::size_t> matching;
    matching.reserve(8);
    const int verts[3] = {v0, v1, v2};
    for (int edge = 0; edge < 3; ++edge) {
      const int a = verts[edge];
      const int b = verts[(edge + 1) % 3];
      const auto it = edge_active.find(undirected_key(a, b));
      if (it == edge_active.end()) {
        continue;
      }
      for (const std::size_t index : it->second) {
        matching.insert(index);
      }
    }
    return matching;
  };

  for (std::size_t i = 0; i < active_count; ++i) {
    const OpCode code = static_cast<OpCode>(round_ops[i].code);
    if (!creates_triangle(code)) {
      continue;
    }
    const int target = resolve_target(i);
    if (target < 0) {
      continue;
    }
    const DecodedActiveState& edge = active[i];
    const std::uint64_t key =
        sorted_triangle_key(edge.decoded_start, edge.decoded_end, target);
    auto it = triangle_key_to_logical.find(key);
    int logical_id = 0;
    if (it == triangle_key_to_logical.end()) {
      logical_id = next_logical++;
      triangle_key_to_logical[key] = logical_id;
      logical_triangles.push_back({edge.decoded_start, edge.decoded_end, target});
      logical_counts.push_back(0);
    } else {
      logical_id = it->second;
    }
    out.active_logical_target[i] = logical_id;
  }

  // Paper section 1.2: faceCreatorCount counts every active edge targeting the same
  // unvisited triangle, not only the creator thread that emits the face.
  for (int logical_id = 0; logical_id < next_logical; ++logical_id) {
    const auto& tri = logical_triangles[static_cast<std::size_t>(logical_id)];
    const std::unordered_set<std::size_t> matching =
        collect_matching(tri[0], tri[1], tri[2]);
    const int match_count = static_cast<int>(matching.size());
    if (match_count >= 2) {
      for (const std::size_t i : matching) {
        out.active_logical_target[i] = logical_id;
      }
      logical_counts[static_cast<std::size_t>(logical_id)] = match_count;
    } else if (match_count == 1) {
      const std::size_t only = *matching.begin();
      if (out.active_logical_target[only] != logical_id) {
        out.active_logical_target[only] = -1;
      } else {
        logical_counts[static_cast<std::size_t>(logical_id)] = 1;
      }
    }
  }

  for (std::size_t i = 0; i < active_count; ++i) {
    const int logical_id = out.active_logical_target[i];
    if (logical_id >= 0 && static_cast<std::size_t>(logical_id) < logical_counts.size()) {
      out.active_face_creator_count[i] = logical_counts[static_cast<std::size_t>(logical_id)];
    }
  }
  return out;
}

bool advance_topology_replay_round(TopologyReplayState& replay,
                                   const std::vector<OperationDisk>& round_ops,
                                   bool signed_topology_delta,
                                   std::string* error,
                                   bool debug_decode,
                                   int round_index,
                                   bool apply_new_vertex_geometry,
                                   std::vector<int>* round_created_vertex_out,
                                   const std::vector<int>* op_decoded_targets,
                                   const std::vector<int>* per_op_original_target_face,
                                   const std::vector<int>* preassigned_created_vertex,
                                   bool use_decode_candidate_filter) {
  const std::size_t active_count = replay.active.size();
  if (round_ops.size() != active_count) {
    if (error) {
      *error = "topology replay op/active size mismatch";
    }
    return false;
  }

  std::vector<int> round_created_vertex(active_count, -1);
  if (preassigned_created_vertex != nullptr &&
      preassigned_created_vertex->size() == active_count) {
    round_created_vertex = *preassigned_created_vertex;
  } else if (apply_new_vertex_geometry) {
    for (std::size_t i = 0; i < active_count; ++i) {
      const OperationDisk& op = round_ops[i];
      if (static_cast<OpCode>(op.code) != OpCode::NewVertex) {
        continue;
      }
      const auto& edge = replay.active[i];
      const Vec3i predicted =
          predict_quantized(replay.qvertices, edge.decoded_start, edge.decoded_end,
                            edge.decoded_prev);
      const int new_id = static_cast<int>(replay.qvertices.size());
      replay.qvertices.push_back(add_residual(predicted, op.residual));
      round_created_vertex[i] = new_id;
    }
  } else if (op_decoded_targets != nullptr &&
             op_decoded_targets->size() == active_count) {
    for (std::size_t i = 0; i < active_count; ++i) {
      if (static_cast<OpCode>(round_ops[i].code) == OpCode::NewVertex) {
        round_created_vertex[i] = (*op_decoded_targets)[i];
      }
    }
  } else {
    for (std::size_t i = 0; i < active_count; ++i) {
      if (static_cast<OpCode>(round_ops[i].code) != OpCode::NewVertex) {
        continue;
      }
      const auto& edge = replay.active[i];
      const Vec3i predicted =
          predict_quantized(replay.qvertices, edge.decoded_start, edge.decoded_end,
                            edge.decoded_prev);
      const Vec3u actual = add_residual(predicted, round_ops[i].residual);
      for (int vid = 0; vid < static_cast<int>(replay.qvertices.size()); ++vid) {
        const Vec3u& candidate = replay.qvertices[static_cast<std::size_t>(vid)];
        if (candidate.x == actual.x && candidate.y == actual.y && candidate.z == actual.z) {
          round_created_vertex[i] = vid;
          break;
        }
      }
      if (round_created_vertex[i] < 0) {
        if (error) {
          *error = "failed to locate GPU-created vertex during topology replay";
        }
        return false;
      }
    }
  }

  if (round_created_vertex_out != nullptr) {
    *round_created_vertex_out = round_created_vertex;
  }

  const DecodedRoundTargetClassification round_targets =
      classify_decoded_round_targets(replay.active, round_ops, round_created_vertex,
                                     signed_topology_delta);

  std::vector<TopologyCreatedFace> topology_created;
  topology_created.reserve(active_count);
  const int round_first_face = static_cast<int>(replay.faces.size());
  for (std::size_t i = 0; i < active_count; ++i) {
    const OperationDisk& op = round_ops[i];
    const OpCode code = static_cast<OpCode>(op.code);
    if (!creates_triangle(code)) {
      continue;
    }
    const auto& edge = replay.active[i];
    int target = -1;
    int creator = -1;
    if (code == OpCode::NewVertex) {
      target = round_created_vertex[i];
    } else if (code == OpCode::DeltaNewVertex) {
      creator = signed_topology_delta
                    ? resolve_creator_delta_signed(round_created_vertex.size(), i, op.delta)
                    : resolve_creator_delta_legacy(round_created_vertex.size(), i, op.delta);
      if (creator < 0 || static_cast<std::size_t>(creator) >= round_created_vertex.size()) {
        if (error) {
          *error = "invalid delta-new-vertex reference during topology replay";
        }
        return false;
      }
      target = round_created_vertex[static_cast<std::size_t>(creator)];
    } else {
      target = signed_topology_delta
                   ? resolve_active_vertex_delta_signed(replay.active, i, op.delta)
                   : resolve_active_vertex_delta_legacy(replay.active, i, op.delta);
    }
    if (target < 0 || static_cast<std::size_t>(target) >= replay.qvertices.size()) {
      if (error) {
        *error = "invalid decoded vertex reference during topology replay";
      }
      return false;
    }
    const int new_face = static_cast<int>(replay.faces.size());
    if (per_op_original_target_face != nullptr &&
        i < per_op_original_target_face->size() &&
        (*per_op_original_target_face)[i] >= 0) {
      replay.face_original_id.push_back((*per_op_original_target_face)[i]);
    } else {
      replay.face_original_id.push_back(new_face);
    }
    if (op.flip) {
      replay.faces.push_back(Face{{edge.decoded_end, target, edge.decoded_start}});
      resize_decoded_halfedges(replay.faces.size(), replay.opp_he, replay.opp_same_direction);
      const int base_he = he_index(new_face, 2);
      link_decoded_halfedges(edge.he, base_he, true, replay.opp_he, replay.opp_same_direction);
    } else {
      replay.faces.push_back(Face{{edge.decoded_start, target, edge.decoded_end}});
      resize_decoded_halfedges(replay.faces.size(), replay.opp_he, replay.opp_same_direction);
      const int base_he = he_index(new_face, 2);
      link_decoded_halfedges(edge.he, base_he, false, replay.opp_he, replay.opp_same_direction);
    }
    TopologyCreatedFace created;
    created.edge_index = i;
    created.target_face = new_face;
    created.logical_target_face = round_targets.active_logical_target[i];
    created.opp_local = 2;
    created.face_creator_count = round_targets.active_face_creator_count[i];
    created.decoded_target = target;
    created.code = code;
    created.flip = op.flip != 0;
    created.active_edge =
        TopologyActiveEdge{edge.he, -1, -1, -1, edge.decoded_start, edge.decoded_end,
                             edge.decoded_prev};
    topology_created.push_back(created);
  }

  const int round_face_count = static_cast<int>(replay.faces.size()) - round_first_face;
  if (!use_decode_candidate_filter && round_face_count > 0) {
    cpu_link_round_halfedges_by_vertices(replay.faces, round_first_face, round_face_count,
                                         replay.opp_he, replay.opp_same_direction);
  }

  std::vector<TopologyActiveEdge> active_edges;
  active_edges.reserve(active_count);
  for (const DecodedActiveState& edge : replay.active) {
    active_edges.push_back(
        TopologyActiveEdge{edge.he, -1, -1, -1, edge.decoded_start, edge.decoded_end,
                           edge.decoded_prev});
  }

  if (use_decode_candidate_filter) {
    std::unordered_set<std::uint64_t> noncreating_active_edges;
    noncreating_active_edges.reserve(active_count * 2 + 1);
    for (std::size_t i = 0; i < active_count; ++i) {
      if (!creates_triangle(static_cast<OpCode>(round_ops[i].code))) {
        const auto& edge = replay.active[i];
        noncreating_active_edges.insert(
            undirected_key(edge.decoded_start, edge.decoded_end));
      }
    }
    std::vector<DecodedActiveState> candidates;
    candidates.reserve(active_count * 2);
    auto queue_decoded_candidate = [&](OpCode code, const DecodedActiveState& candidate) {
      if (code == OpCode::ConnectNext &&
          noncreating_active_edges.find(
              undirected_key(candidate.decoded_start, candidate.decoded_end)) !=
              noncreating_active_edges.end()) {
        return;
      }
      candidates.push_back(candidate);
    };
    for (const TopologyCreatedFace& created : topology_created) {
      const int new_face = created.target_face;
      if (new_face < 0 || static_cast<std::size_t>(new_face) >= replay.faces.size()) {
        continue;
      }
      const int e1 = (created.opp_local + 1) % 3;
      const int e2 = (created.opp_local + 2) % 3;
      DecodedActiveState c1;
      DecodedActiveState c2;
      c1.he = he_index(new_face, e1);
      c2.he = he_index(new_face, e2);
      if (created.flip) {
        c1.decoded_start = created.active_edge.decoded_end;
        c1.decoded_end = created.decoded_target;
        c1.decoded_prev = created.active_edge.decoded_start;
        c2.decoded_start = created.decoded_target;
        c2.decoded_end = created.active_edge.decoded_start;
        c2.decoded_prev = created.active_edge.decoded_end;
      } else {
        c1.decoded_start = created.active_edge.decoded_start;
        c1.decoded_end = created.decoded_target;
        c1.decoded_prev = created.active_edge.decoded_end;
        c2.decoded_start = created.decoded_target;
        c2.decoded_end = created.active_edge.decoded_end;
        c2.decoded_prev = created.active_edge.decoded_start;
      }
      queue_decoded_candidate(created.code, c1);
      queue_decoded_candidate(created.code, c2);
    }
    replay.active =
        filter_decoded_candidates(candidates, replay.opp_he, round_first_face, round_face_count);
  } else {
  const std::vector<TopologyActiveEdge> candidate_edges = [&]() {
    std::unordered_set<std::uint64_t> connect_next_skip_edges;
    connect_next_skip_edges.reserve(active_count * 2 + 1);
    for (std::size_t i = 0; i < active_count; ++i) {
      if (!creates_triangle(static_cast<OpCode>(round_ops[i].code))) {
        const auto& edge = replay.active[i];
        connect_next_skip_edges.insert(
            topology_undirected_key(edge.decoded_start, edge.decoded_end));
      }
    }
    return build_topology_round_candidates(
        topology_created, active_edges, round_targets.active_logical_target, replay.faces,
        replay.opp_he, &connect_next_skip_edges);
  }();
  const std::vector<TopologyActiveEdge> filtered =
      filter_active_border_updates(candidate_edges, round_first_face, round_face_count,
                                   replay.opp_he);
  replay.active.clear();
  replay.active.reserve(filtered.size());
  for (const TopologyActiveEdge& edge : filtered) {
    replay.active.push_back(
        DecodedActiveState{edge.he, edge.decoded_start, edge.decoded_end, edge.decoded_prev});
  }
  }

  if (debug_decode) {
    std::cerr << "[repro-replay] round=" << round_index
              << " created_faces=" << round_face_count
              << " next_active=" << replay.active.size()
              << " decoded_vertices=" << replay.qvertices.size()
              << " decoded_faces=" << replay.faces.size() << "\n";
  }
  return true;
}

bool map_replay_active_to_gpu(const std::vector<DecodedActiveState>& replay_active,
                             const Mesh& mesh,
                             const std::vector<unsigned char>& visited_face,
                             const std::vector<int>& original_to_decoded,
                             std::vector<GpuActiveState>& out,
                             std::string* error,
                             const std::vector<int>* replay_face_original) {
  out.clear();
  out.reserve(replay_active.size());
  for (const DecodedActiveState& edge : replay_active) {
    int matched_he = -1;
    int original_start = -1;
    int original_end = -1;
    int original_prev = -1;
    const int replay_face = edge.he >= 0 ? he_face(edge.he) : -1;
    const int preferred_face =
        replay_face_original != nullptr && replay_face >= 0 &&
                static_cast<std::size_t>(replay_face) < replay_face_original->size()
            ? (*replay_face_original)[static_cast<std::size_t>(replay_face)]
            : replay_face;
    if (preferred_face >= 0 &&
        static_cast<std::size_t>(preferred_face) < mesh.faces.size() &&
        static_cast<std::size_t>(preferred_face) < visited_face.size() &&
        visited_face[static_cast<std::size_t>(preferred_face)]) {
      const Face& face = mesh.faces[static_cast<std::size_t>(preferred_face)];
      for (int local_edge = 0; local_edge < 3; ++local_edge) {
        const int os = he_start_vertex(face, local_edge);
        const int oe = he_end_vertex(face, local_edge);
        original_prev = third_vertex_across_edge(face, os, oe);
        if (os < 0 || oe < 0 || static_cast<std::size_t>(os) >= original_to_decoded.size() ||
            static_cast<std::size_t>(oe) >= original_to_decoded.size() ||
            static_cast<std::size_t>(original_prev) >= original_to_decoded.size()) {
          continue;
        }
        if (original_to_decoded[static_cast<std::size_t>(os)] == edge.decoded_start &&
            original_to_decoded[static_cast<std::size_t>(oe)] == edge.decoded_end &&
            original_to_decoded[static_cast<std::size_t>(original_prev)] == edge.decoded_prev) {
          matched_he = he_index(preferred_face, local_edge);
          original_start = os;
          original_end = oe;
          break;
        }
      }
    }
    if (matched_he < 0) {
      for (int face_id = 0; face_id < static_cast<int>(mesh.faces.size()); ++face_id) {
        if (face_id < 0 || static_cast<std::size_t>(face_id) >= visited_face.size() ||
            !visited_face[static_cast<std::size_t>(face_id)]) {
          continue;
        }
        const Face& face = mesh.faces[static_cast<std::size_t>(face_id)];
        for (int local_edge = 0; local_edge < 3; ++local_edge) {
          const int os = he_start_vertex(face, local_edge);
          const int oe = he_end_vertex(face, local_edge);
          if (os < 0 || oe < 0 || static_cast<std::size_t>(os) >= original_to_decoded.size() ||
              static_cast<std::size_t>(oe) >= original_to_decoded.size()) {
            continue;
          }
          const int ds = original_to_decoded[static_cast<std::size_t>(os)];
          const int de = original_to_decoded[static_cast<std::size_t>(oe)];
          if (ds != edge.decoded_start || de != edge.decoded_end) {
            continue;
          }
          const int op = third_vertex_across_edge(face, os, oe);
          if (op < 0 || static_cast<std::size_t>(op) >= original_to_decoded.size()) {
            continue;
          }
          const int dp = original_to_decoded[static_cast<std::size_t>(op)];
          if (dp != edge.decoded_prev) {
            continue;
          }
          matched_he = he_index(face_id, local_edge);
          original_start = os;
          original_end = oe;
          original_prev = op;
          break;
        }
        if (matched_he >= 0) {
          break;
        }
      }
    }
    if (matched_he < 0) {
      if (error) {
        *error = "failed to map replay active edge back to original halfedge";
      }
      return false;
    }
    out.push_back(GpuActiveState{matched_he, original_start, original_end, original_prev,
                                 edge.decoded_start, edge.decoded_end, edge.decoded_prev});
  }
  return true;
}

void resize_decoded_halfedges(std::size_t face_count,
                              std::vector<int>& opp_he,
                              std::vector<unsigned char>& opp_same_direction) {
  const std::size_t halfedge_count = face_count * 3;
  if (opp_he.size() < halfedge_count) {
    opp_he.resize(halfedge_count, -1);
  }
  if (opp_same_direction.size() < halfedge_count) {
    opp_same_direction.resize(halfedge_count, 0);
  }
}

void link_decoded_halfedges(int a,
                            int b,
                            bool same_direction,
                            std::vector<int>& opp_he,
                            std::vector<unsigned char>& opp_same_direction) {
  if (a < 0 || b < 0 ||
      static_cast<std::size_t>(a) >= opp_he.size() ||
      static_cast<std::size_t>(b) >= opp_he.size()) {
    return;
  }
  opp_he[a] = b;
  opp_he[b] = a;
  const unsigned char same = same_direction ? 1 : 0;
  opp_same_direction[a] = same;
  opp_same_direction[b] = same;
}

struct PackedOperationStreams {
  std::vector<std::uint8_t> codes;
  std::vector<int> deltas;
  std::vector<Vec3i> residuals;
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
};

std::uint8_t pack_operation_code(const OperationDisk& op, bool suppress_next_border) {
  std::uint8_t code = static_cast<std::uint8_t>(op.code & kCodeMask);
  if (op.flip) {
    code |= kFlipFlag;
  }
  if (suppress_next_border) {
    code |= kSuppressedBorderFlag;
  }
  return code;
}

OperationDisk unpack_operation_code(std::uint8_t packed) {
  OperationDisk op;
  op.code = packed & kCodeMask;
  op.flip = (packed & kFlipFlag) ? 1 : 0;
  op.reserved = (packed & kSuppressedBorderFlag) ? kSuppressNextBorder : 0;
  return op;
}

std::vector<int> exclusive_scan_with_cpu_fallback(const std::vector<int>& flags) {
  if (flags.empty()) {
    return {};
  }
  try {
    return gpu_exclusive_scan_int(flags);
  } catch (const std::exception&) {
    std::vector<int> offsets(flags.size(), 0);
    int running = 0;
    for (std::size_t i = 0; i < flags.size(); ++i) {
      offsets[i] = running;
      running += flags[i];
    }
    return offsets;
  }
}

std::size_t compacted_size(const std::vector<int>& flags, const std::vector<int>& offsets) {
  if (flags.empty()) {
    return 0;
  }
  return static_cast<std::size_t>(offsets.back() + flags.back());
}

PackedOperationStreams pack_operation_streams_cpu(const std::vector<RoundDisk>& rounds,
                                                  const std::vector<OperationDisk>& operations) {
  PackedOperationStreams out;
  std::vector<int> keep_code(operations.size(), 1);
  std::vector<int> has_delta(operations.size(), 0);
  std::vector<int> has_residual(operations.size(), 0);
  std::vector<int> suppress_next_border(operations.size(), 0);

  std::size_t op_cursor = 0;
  for (const RoundDisk& round : rounds) {
    for (std::uint32_t i = 0; i < round.active_count; ++i) {
      const std::size_t op_index = op_cursor + i;
      const OperationDisk& op = operations[op_index];
      const OpCode code = static_cast<OpCode>(op.code);
      if (code == OpCode::ConnectNext && i + 1 < round.active_count) {
        const OperationDisk& next = operations[op_index + 1];
        if (static_cast<OpCode>(next.code) == OpCode::Border) {
          suppress_next_border[op_index] = 1;
          keep_code[op_index + 1] = 0;
        }
      }
      has_delta[op_index] = has_topology_delta(code) ? 1 : 0;
      has_residual[op_index] = code == OpCode::NewVertex ? 1 : 0;
    }
    op_cursor += round.active_count;
  }

  const std::vector<int> code_offsets = exclusive_scan_with_cpu_fallback(keep_code);
  const std::vector<int> delta_offsets = exclusive_scan_with_cpu_fallback(has_delta);
  const std::vector<int> residual_offsets = exclusive_scan_with_cpu_fallback(has_residual);

  out.codes.resize(compacted_size(keep_code, code_offsets));
  out.deltas.resize(compacted_size(has_delta, delta_offsets));
  out.residuals.resize(compacted_size(has_residual, residual_offsets));

  for (std::size_t i = 0; i < operations.size(); ++i) {
    const OperationDisk& op = operations[i];
    if (keep_code[i]) {
      out.codes[static_cast<std::size_t>(code_offsets[i])] =
          pack_operation_code(op, suppress_next_border[i] != 0);
    }
    if (has_delta[i]) {
      out.deltas[static_cast<std::size_t>(delta_offsets[i])] = op.delta;
      const std::uint64_t abs_delta = abs_i32_as_u64(op.delta);
      const OpCode code = static_cast<OpCode>(op.code);
      if (code == OpCode::DeltaNewVertex) {
        ++out.delta_new_vertex_symbols;
        out.delta_new_vertex_abs_sum += abs_delta;
        out.delta_new_vertex_abs_max =
            std::max(out.delta_new_vertex_abs_max, abs_delta);
        if (op.delta < 0) {
          ++out.delta_new_vertex_negative_symbols;
        }
      } else if (code == OpCode::Connect) {
        std::uint64_t connect_abs_delta = abs_delta;
        int signed_edge_delta = 0;
        int side = 0;
        if (unpack_signed_active_vertex_delta(op.delta, signed_edge_delta, side)) {
          connect_abs_delta = abs_i32_as_u64(signed_edge_delta);
          if (signed_edge_delta < 0) {
            ++out.connect_delta_negative_symbols;
          }
        }
        ++out.connect_delta_symbols;
        out.connect_delta_abs_sum += connect_abs_delta;
        out.connect_delta_abs_max =
            std::max(out.connect_delta_abs_max, connect_abs_delta);
      } else if (code == OpCode::ConnectNext) {
        std::uint64_t connect_next_abs_delta = abs_delta;
        int signed_edge_delta = 0;
        int side = 0;
        if (unpack_signed_active_vertex_delta(op.delta, signed_edge_delta, side)) {
          connect_next_abs_delta = abs_i32_as_u64(signed_edge_delta);
          if (signed_edge_delta < 0) {
            ++out.connect_next_delta_negative_symbols;
          }
        }
        ++out.connect_next_delta_symbols;
        out.connect_next_delta_abs_sum += connect_next_abs_delta;
        out.connect_next_delta_abs_max =
            std::max(out.connect_next_delta_abs_max, connect_next_abs_delta);
      }
    }
    if (has_residual[i]) {
      out.residuals[static_cast<std::size_t>(residual_offsets[i])] = op.residual;
    }
  }
  return out;
}

void accumulate_delta_stats(const OperationDisk& op, PackedOperationStreams& out) {
  const std::uint64_t abs_delta = abs_i32_as_u64(op.delta);
  const OpCode code = static_cast<OpCode>(op.code);
  if (code == OpCode::DeltaNewVertex) {
    ++out.delta_new_vertex_symbols;
    out.delta_new_vertex_abs_sum += abs_delta;
    out.delta_new_vertex_abs_max =
        std::max(out.delta_new_vertex_abs_max, abs_delta);
    if (op.delta < 0) {
      ++out.delta_new_vertex_negative_symbols;
    }
  } else if (code == OpCode::Connect) {
    std::uint64_t connect_abs_delta = abs_delta;
    int signed_edge_delta = 0;
    int side = 0;
    if (unpack_signed_active_vertex_delta(op.delta, signed_edge_delta, side)) {
      connect_abs_delta = abs_i32_as_u64(signed_edge_delta);
      if (signed_edge_delta < 0) {
        ++out.connect_delta_negative_symbols;
      }
    }
    ++out.connect_delta_symbols;
    out.connect_delta_abs_sum += connect_abs_delta;
    out.connect_delta_abs_max =
        std::max(out.connect_delta_abs_max, connect_abs_delta);
  } else if (code == OpCode::ConnectNext) {
    std::uint64_t connect_next_abs_delta = abs_delta;
    int signed_edge_delta = 0;
    int side = 0;
    if (unpack_signed_active_vertex_delta(op.delta, signed_edge_delta, side)) {
      connect_next_abs_delta = abs_i32_as_u64(signed_edge_delta);
      if (signed_edge_delta < 0) {
        ++out.connect_next_delta_negative_symbols;
      }
    }
    ++out.connect_next_delta_symbols;
    out.connect_next_delta_abs_sum += connect_next_abs_delta;
    out.connect_next_delta_abs_max =
        std::max(out.connect_next_delta_abs_max, connect_next_abs_delta);
  }
}

PackedOperationStreams pack_operation_streams(const std::vector<RoundDisk>& rounds,
                                              const std::vector<OperationDisk>& operations) {
  try {
    std::vector<std::uint32_t> round_active_counts;
    round_active_counts.reserve(rounds.size());
    for (const RoundDisk& round : rounds) {
      round_active_counts.push_back(round.active_count);
    }
    GpuPackedOperationStreams gpu =
        gpu_pack_operation_streams(round_active_counts, operations);
    PackedOperationStreams out;
    out.codes = std::move(gpu.codes);
    out.deltas = std::move(gpu.deltas);
    out.residuals = std::move(gpu.residuals);
    for (const OperationDisk& op : operations) {
      if (has_topology_delta(static_cast<OpCode>(op.code))) {
        accumulate_delta_stats(op, out);
      }
    }
    return out;
  } catch (const std::exception&) {
    return pack_operation_streams_cpu(rounds, operations);
  }
}

EncodedAttributeStreams encode_attribute_streams(const Mesh& mesh,
                                                 const std::vector<int>& decoded_to_original,
                                                 int quant_bits) {
  EncodedAttributeStreams out;
  const int attr_bits = std::max(1, std::min(24, quant_bits));
  out.disk.normal_bits = static_cast<std::uint32_t>(attr_bits);
  out.disk.attr_bits = static_cast<std::uint32_t>(attr_bits);
  const bool has_normals = mesh.normals.size() == mesh.vertices.size();
  const bool has_texcoords = mesh.texcoords.size() == mesh.vertices.size();
  const bool has_colors = mesh.colors.size() == mesh.vertices.size();
  const bool has_scalars = mesh.scalar_attributes.size() == mesh.vertices.size();

  auto valid_original = [&](int index) {
    return index >= 0 && static_cast<std::size_t>(index) < mesh.vertices.size();
  };

  if (has_normals) {
    std::vector<int> values;
    values.reserve(decoded_to_original.size() * 2);
    for (int original : decoded_to_original) {
      const OctahedralNormal n =
          encode_octahedral_normal(valid_original(original) ? mesh.normals[original] : Vec3f{},
                                   attr_bits);
      values.push_back(n.u);
      values.push_back(n.v);
    }
    out.normals = pack_u32_stream(encode_differential_signed_stream(values));
    out.disk.flags |= kAttrNormals;
    out.disk.normals = StreamDisk{values.size(), out.normals.size()};
  }

  if (has_texcoords && !decoded_to_original.empty()) {
    Vec3f min_value{std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    0.0f};
    Vec3f max_value{std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest(),
                    0.0f};
    for (int original : decoded_to_original) {
      if (!valid_original(original)) {
        continue;
      }
      const Vec2f& uv = mesh.texcoords[original];
      min_value.x = std::min(min_value.x, uv.x);
      min_value.y = std::min(min_value.y, uv.y);
      max_value.x = std::max(max_value.x, uv.x);
      max_value.y = std::max(max_value.y, uv.y);
    }
    out.disk.texcoord_min = min_value;
    out.disk.texcoord_max = max_value;
    std::vector<int> values;
    values.reserve(decoded_to_original.size() * 2);
    for (int original : decoded_to_original) {
      const Vec2f uv = valid_original(original) ? mesh.texcoords[original] : Vec2f{};
      values.push_back(quantize_scalar(uv.x, min_value.x, max_value.x, attr_bits));
      values.push_back(quantize_scalar(uv.y, min_value.y, max_value.y, attr_bits));
    }
    out.texcoords = pack_u32_stream(encode_differential_signed_stream(values));
    out.disk.flags |= kAttrTexcoords;
    out.disk.texcoords = StreamDisk{values.size(), out.texcoords.size()};
  }

  if (has_colors && !decoded_to_original.empty()) {
    Vec3f min_value{std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
    Vec3f max_value{std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest(),
                    std::numeric_limits<float>::lowest()};
    for (int original : decoded_to_original) {
      if (valid_original(original)) {
        min_value = min_vec3(min_value, mesh.colors[original]);
        max_value = max_vec3(max_value, mesh.colors[original]);
      }
    }
    out.disk.color_min = min_value;
    out.disk.color_max = max_value;
    std::vector<int> values;
    values.reserve(decoded_to_original.size() * 3);
    for (int original : decoded_to_original) {
      const Vec3f color = valid_original(original) ? mesh.colors[original] : Vec3f{};
      values.push_back(quantize_scalar(color.x, min_value.x, max_value.x, attr_bits));
      values.push_back(quantize_scalar(color.y, min_value.y, max_value.y, attr_bits));
      values.push_back(quantize_scalar(color.z, min_value.z, max_value.z, attr_bits));
    }
    out.colors = pack_u32_stream(encode_differential_signed_stream(values));
    out.disk.flags |= kAttrColors;
    out.disk.colors = StreamDisk{values.size(), out.colors.size()};
  }

  if (has_scalars && !decoded_to_original.empty()) {
    float min_value = std::numeric_limits<float>::max();
    float max_value = std::numeric_limits<float>::lowest();
    for (int original : decoded_to_original) {
      if (!valid_original(original)) {
        continue;
      }
      const float value = mesh.scalar_attributes[original];
      min_value = std::min(min_value, value);
      max_value = std::max(max_value, value);
    }
    out.disk.scalar_min = min_value;
    out.disk.scalar_max = max_value;
    std::vector<int> values;
    values.reserve(decoded_to_original.size());
    for (int original : decoded_to_original) {
      const float value = valid_original(original) ? mesh.scalar_attributes[original] : 0.0f;
      values.push_back(quantize_scalar(value, min_value, max_value, attr_bits));
    }
    out.scalars = pack_u32_stream(encode_differential_signed_stream(values));
    out.disk.flags |= kAttrScalars;
    out.disk.scalars = StreamDisk{values.size(), out.scalars.size()};
  }

  return out;
}

bool decode_attribute_streams(const AttributeDisk& disk,
                              const std::vector<std::uint8_t>& encoded_normals,
                              const std::vector<std::uint8_t>& encoded_texcoords,
                              const std::vector<std::uint8_t>& encoded_colors,
                              const std::vector<std::uint8_t>& encoded_scalars,
                              std::size_t vertex_count,
                              Mesh& mesh,
                              std::string* error) {
  try {
    if (disk.flags & kAttrNormals) {
      const std::vector<int> values = decode_differential_signed_stream(
          unpack_u32_stream(encoded_normals, static_cast<std::size_t>(disk.normals.count)));
      if (values.size() != vertex_count * 2) {
        if (error) *error = "normal attribute stream has invalid length";
        return false;
      }
      mesh.normals.resize(vertex_count);
      for (std::size_t i = 0; i < vertex_count; ++i) {
        mesh.normals[i] = decode_octahedral_normal(
            OctahedralNormal{values[2 * i], values[2 * i + 1]},
            static_cast<int>(disk.normal_bits));
      }
    }

    if (disk.flags & kAttrTexcoords) {
      const std::vector<int> values = decode_differential_signed_stream(
          unpack_u32_stream(encoded_texcoords, static_cast<std::size_t>(disk.texcoords.count)));
      if (values.size() != vertex_count * 2) {
        if (error) *error = "texcoord attribute stream has invalid length";
        return false;
      }
      mesh.texcoords.resize(vertex_count);
      for (std::size_t i = 0; i < vertex_count; ++i) {
        mesh.texcoords[i] = Vec2f{
            dequantize_scalar(values[2 * i], disk.texcoord_min.x,
                              disk.texcoord_max.x, static_cast<int>(disk.attr_bits)),
            dequantize_scalar(values[2 * i + 1], disk.texcoord_min.y,
                              disk.texcoord_max.y, static_cast<int>(disk.attr_bits)),
        };
      }
    }

    if (disk.flags & kAttrColors) {
      const std::vector<int> values = decode_differential_signed_stream(
          unpack_u32_stream(encoded_colors, static_cast<std::size_t>(disk.colors.count)));
      if (values.size() != vertex_count * 3) {
        if (error) *error = "color attribute stream has invalid length";
        return false;
      }
      mesh.colors.resize(vertex_count);
      for (std::size_t i = 0; i < vertex_count; ++i) {
        mesh.colors[i] = Vec3f{
            dequantize_scalar(values[3 * i + 0], disk.color_min.x,
                              disk.color_max.x, static_cast<int>(disk.attr_bits)),
            dequantize_scalar(values[3 * i + 1], disk.color_min.y,
                              disk.color_max.y, static_cast<int>(disk.attr_bits)),
            dequantize_scalar(values[3 * i + 2], disk.color_min.z,
                              disk.color_max.z, static_cast<int>(disk.attr_bits)),
        };
      }
    }

    if (disk.flags & kAttrScalars) {
      const std::vector<int> values = decode_differential_signed_stream(
          unpack_u32_stream(encoded_scalars, static_cast<std::size_t>(disk.scalars.count)));
      if (values.size() != vertex_count) {
        if (error) *error = "scalar attribute stream has invalid length";
        return false;
      }
      mesh.scalar_attributes.resize(vertex_count);
      for (std::size_t i = 0; i < vertex_count; ++i) {
        mesh.scalar_attributes[i] =
            dequantize_scalar(values[i], disk.scalar_min, disk.scalar_max,
                              static_cast<int>(disk.attr_bits));
      }
    }
  } catch (const std::exception& ex) {
    if (error) *error = ex.what();
    return false;
  }
  return true;
}

}  // namespace

bool write_compressed_mesh(const std::string& path,
                           const Mesh& mesh,
                           const QuantizationParams& params,
                           int seed_count,
                           CompressionStats* stats,
                           std::string* error) {
  Timer timer;
  Timer stage_timer;
  try {
    warmup_cuda_device();
  } catch (const std::exception&) {
  }
  stage_timer.reset();
  std::vector<Vec3u> original_qvertices;
  try {
    original_qvertices = gpu_quantize_vertices(mesh.vertices, params);
  } catch (const std::exception&) {
    original_qvertices = quantize_vertices(mesh.vertices, params);
  }
  const double quantize_ms = stage_timer.elapsed_ms();

  stage_timer.reset();
  HalfEdgeMesh halfedge;
  try {
    (void)gpu_build_halfedge(mesh, halfedge);
  } catch (const std::exception&) {
    (void)build_cpu_halfedge(mesh, halfedge);
  }
  const double halfedge_ms = stage_timer.elapsed_ms();

  stage_timer.reset();
  EncodedTopology topology =
      encode_active_edge_stream_gpu(mesh, halfedge, original_qvertices, seed_count);
  const double topology_ms = stage_timer.elapsed_ms();

  stage_timer.reset();
  const EncodedAttributeStreams attributes =
      encode_attribute_streams(mesh, topology.decoded_to_original, params.bits);
  const double attribute_ms = stage_timer.elapsed_ms();

  CompressedHeader header;
  header.version = 10;
  header.quant_bits = static_cast<std::uint32_t>(params.bits);
  header.vertex_count = topology.decoded_vertex_count;
  header.face_count = mesh.faces.size();
  header.bbox = params.bbox;

  const std::uint64_t stored_seed_count = topology.seeds.size();
  const std::uint64_t round_count = topology.rounds.size();
  const std::uint64_t operation_count = topology.operations.size();
  stage_timer.reset();
  const PackedOperationStreams packed = pack_operation_streams(topology.rounds, topology.operations);
  const double pack_ms = stage_timer.elapsed_ms();

  stage_timer.reset();
  const std::vector<std::uint8_t> encoded_codes = arithmetic_encode_bytes(packed.codes);
  const std::vector<std::uint8_t> encoded_deltas =
      arithmetic_encode_u32_stream(encode_differential_signed_stream(packed.deltas));
  const std::vector<std::uint8_t> encoded_residuals =
      arithmetic_encode_u32_stream(encode_residual_stream(packed.residuals));
  const double entropy_ms = stage_timer.elapsed_ms();
  const StreamDisk code_stream{packed.codes.size(), encoded_codes.size()};
  const StreamDisk delta_stream{packed.deltas.size(), encoded_deltas.size()};
  const StreamDisk residual_stream{packed.residuals.size(), encoded_residuals.size()};

  stage_timer.reset();
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    if (error) *error = "failed to open compressed output: " + path;
    return false;
  }
  out.write(reinterpret_cast<const char*>(&header), sizeof(header));
  out.write(reinterpret_cast<const char*>(&stored_seed_count), sizeof(stored_seed_count));
  out.write(reinterpret_cast<const char*>(&round_count), sizeof(round_count));
  out.write(reinterpret_cast<const char*>(&operation_count), sizeof(operation_count));
  out.write(reinterpret_cast<const char*>(&code_stream), sizeof(code_stream));
  out.write(reinterpret_cast<const char*>(&delta_stream), sizeof(delta_stream));
  out.write(reinterpret_cast<const char*>(&residual_stream), sizeof(residual_stream));
  out.write(reinterpret_cast<const char*>(&attributes.disk), sizeof(attributes.disk));
  out.write(reinterpret_cast<const char*>(topology.seeds.data()),
            static_cast<std::streamsize>(topology.seeds.size() * sizeof(SeedFaceDisk)));
  out.write(reinterpret_cast<const char*>(topology.rounds.data()),
            static_cast<std::streamsize>(topology.rounds.size() * sizeof(RoundDisk)));
  out.write(reinterpret_cast<const char*>(encoded_codes.data()),
            static_cast<std::streamsize>(encoded_codes.size()));
  out.write(reinterpret_cast<const char*>(encoded_deltas.data()),
            static_cast<std::streamsize>(encoded_deltas.size()));
  out.write(reinterpret_cast<const char*>(encoded_residuals.data()),
            static_cast<std::streamsize>(encoded_residuals.size()));
  out.write(reinterpret_cast<const char*>(attributes.normals.data()),
            static_cast<std::streamsize>(attributes.normals.size()));
  out.write(reinterpret_cast<const char*>(attributes.texcoords.data()),
            static_cast<std::streamsize>(attributes.texcoords.size()));
  out.write(reinterpret_cast<const char*>(attributes.colors.data()),
            static_cast<std::streamsize>(attributes.colors.size()));
  out.write(reinterpret_cast<const char*>(attributes.scalars.data()),
            static_cast<std::streamsize>(attributes.scalars.size()));
  if (!out) {
    if (error) *error = "failed while writing compressed mesh";
    return false;
  }
  out.close();
  const double file_io_ms = stage_timer.elapsed_ms();

  if (stats) {
    const std::size_t encoded_vertex_count =
        static_cast<std::size_t>(topology.decoded_vertex_count);
    const double vertex_count = encoded_vertex_count == 0
                                    ? 1.0
                                    : static_cast<double>(encoded_vertex_count);
    const std::uint64_t conn_metadata_bytes =
        sizeof(CompressedHeader) + sizeof(stored_seed_count) + sizeof(round_count) +
        sizeof(operation_count) + sizeof(code_stream) + sizeof(delta_stream) +
        sizeof(residual_stream) + sizeof(attributes.disk);
    const std::uint64_t conn_seed_bytes = topology.seeds.size() * sizeof(SeedFaceDisk);
    const std::uint64_t conn_round_bytes = topology.rounds.size() * sizeof(RoundDisk);
    const std::uint64_t conn_code_bytes = encoded_codes.size();
    const std::uint64_t conn_delta_bytes = encoded_deltas.size();
    const std::uint64_t geometry_bytes = encoded_residuals.size();
    const std::uint64_t conn_bytes = conn_metadata_bytes + conn_seed_bytes +
                                     conn_round_bytes + conn_code_bytes +
                                     conn_delta_bytes;
    stats->conn_bpv = static_cast<double>(conn_bytes * 8ULL) / vertex_count;
    stats->geometry_bpv = static_cast<double>(geometry_bytes * 8ULL) / vertex_count;
    stats->write_ms = timer.elapsed_ms();
    stats->quantize_ms = quantize_ms;
    stats->halfedge_ms = halfedge_ms;
    stats->topology_ms = topology_ms;
    stats->attribute_ms = attribute_ms;
    stats->pack_ms = pack_ms;
    stats->entropy_ms = entropy_ms;
    stats->file_io_ms = file_io_ms;
    stats->conn_metadata_bytes = conn_metadata_bytes;
    stats->conn_seed_bytes = conn_seed_bytes;
    stats->conn_round_bytes = conn_round_bytes;
    stats->conn_code_bytes = conn_code_bytes;
    stats->conn_delta_bytes = conn_delta_bytes;
    stats->geometry_residual_bytes = geometry_bytes;
    stats->packed_code_symbols = packed.codes.size();
    stats->packed_delta_symbols = packed.deltas.size();
    stats->packed_residual_symbols = packed.residuals.size();
    stats->delta_new_vertex_symbols = packed.delta_new_vertex_symbols;
    stats->connect_delta_symbols = packed.connect_delta_symbols;
    stats->connect_next_delta_symbols = packed.connect_next_delta_symbols;
    stats->delta_new_vertex_abs_sum = packed.delta_new_vertex_abs_sum;
    stats->connect_delta_abs_sum = packed.connect_delta_abs_sum;
    stats->connect_next_delta_abs_sum = packed.connect_next_delta_abs_sum;
    stats->delta_new_vertex_abs_max = packed.delta_new_vertex_abs_max;
    stats->connect_delta_abs_max = packed.connect_delta_abs_max;
    stats->connect_next_delta_abs_max = packed.connect_next_delta_abs_max;
    stats->delta_new_vertex_negative_symbols = packed.delta_new_vertex_negative_symbols;
    stats->connect_delta_negative_symbols = packed.connect_delta_negative_symbols;
    stats->connect_next_delta_negative_symbols = packed.connect_next_delta_negative_symbols;
    stats->seed_face_count = stored_seed_count;
    stats->operation_count = operation_count;
    stats->border_ops = topology.border_ops;
    stats->new_vertex_ops = topology.new_vertex_ops;
    stats->delta_new_vertex_ops = topology.delta_new_vertex_ops;
    stats->connect_ops = topology.connect_ops;
    stats->connect_next_ops = topology.connect_next_ops;
    stats->close_ops = topology.close_ops;
    stats->normal_count =
        (attributes.disk.flags & kAttrNormals) ? topology.decoded_vertex_count : 0;
    stats->texcoord_count =
        (attributes.disk.flags & kAttrTexcoords) ? topology.decoded_vertex_count : 0;
    stats->color_count =
        (attributes.disk.flags & kAttrColors) ? topology.decoded_vertex_count : 0;
    stats->scalar_attribute_count =
        (attributes.disk.flags & kAttrScalars) ? topology.decoded_vertex_count : 0;
    stats->attribute_bytes = attributes.normals.size() + attributes.texcoords.size() +
                             attributes.colors.size() + attributes.scalars.size();
    stats->gpu_classify_rounds = topology.gpu_classify_rounds;
    stats->cpu_fallback_rounds = topology.cpu_fallback_rounds;
    stats->gpu_classify_ms = topology.gpu_classify_ms;
    stats->gpu_topology_round_ms = topology.gpu_topology_round_ms;
    stats->strict_gpu_compress_used = topology.strict_gpu_compress_used;
    fill_stats(path, mesh, encoded_vertex_count, stats);
  }
  return true;
}

bool read_compressed_mesh(const std::string& path,
                          Mesh& mesh,
                          QuantizationParams* params,
                          CompressionStats* stats,
                          std::string* error) {
  Timer timer;
  Timer stage_timer;
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (error) *error = "failed to open compressed input: " + path;
    return false;
  }

  CompressedHeader header;
  in.read(reinterpret_cast<char*>(&header), sizeof(header));
  const char expected[8] = {'G', 'M', 'C', 'R', 'E', 'P', 'R', 'O'};
  if (!in || std::memcmp(header.magic, expected, sizeof(expected)) != 0 ||
      (header.version < 8 || header.version > 10)) {
    if (error) *error = "invalid or unsupported compressed mesh";
    return false;
  }

  std::uint64_t seed_count = 0;
  std::uint64_t round_count = 0;
  std::uint64_t operation_count = 0;
  StreamDisk code_stream;
  StreamDisk delta_stream;
  StreamDisk residual_stream;
  AttributeDisk attribute_disk;
  in.read(reinterpret_cast<char*>(&seed_count), sizeof(seed_count));
  in.read(reinterpret_cast<char*>(&round_count), sizeof(round_count));
  in.read(reinterpret_cast<char*>(&operation_count), sizeof(operation_count));
  in.read(reinterpret_cast<char*>(&code_stream), sizeof(code_stream));
  in.read(reinterpret_cast<char*>(&delta_stream), sizeof(delta_stream));
  in.read(reinterpret_cast<char*>(&residual_stream), sizeof(residual_stream));
  if (header.version >= 4) {
    in.read(reinterpret_cast<char*>(&attribute_disk), sizeof(attribute_disk));
  }
  std::vector<SeedFaceDisk> seeds(seed_count);
  std::vector<RoundDisk> rounds(round_count);
  in.read(reinterpret_cast<char*>(seeds.data()),
          static_cast<std::streamsize>(seeds.size() * sizeof(SeedFaceDisk)));
  in.read(reinterpret_cast<char*>(rounds.data()),
          static_cast<std::streamsize>(rounds.size() * sizeof(RoundDisk)));
  std::vector<std::uint8_t> encoded_codes(code_stream.encoded_bytes);
  std::vector<std::uint8_t> encoded_deltas(delta_stream.encoded_bytes);
  std::vector<std::uint8_t> encoded_residuals(residual_stream.encoded_bytes);
  in.read(reinterpret_cast<char*>(encoded_codes.data()),
          static_cast<std::streamsize>(encoded_codes.size()));
  in.read(reinterpret_cast<char*>(encoded_deltas.data()),
          static_cast<std::streamsize>(encoded_deltas.size()));
  in.read(reinterpret_cast<char*>(encoded_residuals.data()),
          static_cast<std::streamsize>(encoded_residuals.size()));
  std::vector<std::uint8_t> encoded_normals(attribute_disk.normals.encoded_bytes);
  std::vector<std::uint8_t> encoded_texcoords(attribute_disk.texcoords.encoded_bytes);
  std::vector<std::uint8_t> encoded_colors(attribute_disk.colors.encoded_bytes);
  std::vector<std::uint8_t> encoded_scalars(attribute_disk.scalars.encoded_bytes);
  if (header.version >= 4) {
    in.read(reinterpret_cast<char*>(encoded_normals.data()),
            static_cast<std::streamsize>(encoded_normals.size()));
    in.read(reinterpret_cast<char*>(encoded_texcoords.data()),
            static_cast<std::streamsize>(encoded_texcoords.size()));
    in.read(reinterpret_cast<char*>(encoded_colors.data()),
            static_cast<std::streamsize>(encoded_colors.size()));
    in.read(reinterpret_cast<char*>(encoded_scalars.data()),
            static_cast<std::streamsize>(encoded_scalars.size()));
  }
  if (!in) {
    if (error) *error = "truncated compressed mesh";
    return false;
  }
  const double file_io_ms = stage_timer.elapsed_ms();

  std::vector<std::uint8_t> codes;
  std::vector<int> deltas;
  std::vector<Vec3i> residuals;
  stage_timer.reset();
  try {
    codes = arithmetic_decode_bytes(encoded_codes, static_cast<std::size_t>(code_stream.count));
    deltas = decode_differential_signed_stream(
        arithmetic_decode_u32_stream(encoded_deltas, static_cast<std::size_t>(delta_stream.count)));
    residuals = decode_residual_stream(arithmetic_decode_u32_stream(
        encoded_residuals, static_cast<std::size_t>(residual_stream.count) * 3));
  } catch (const std::exception& ex) {
    if (error) *error = ex.what();
    return false;
  }
  const double decode_entropy_ms = stage_timer.elapsed_ms();

  std::vector<Vec3u> decoded_qvertices;
  decoded_qvertices.reserve(static_cast<std::size_t>(header.vertex_count));
  std::vector<Face> decoded_faces;
  decoded_faces.reserve(static_cast<std::size_t>(header.face_count));
  std::vector<int> decoded_opp_he;
  decoded_opp_he.assign(static_cast<std::size_t>(header.face_count) * 3, -1);
  std::vector<unsigned char> decoded_opp_same_direction;
  decoded_opp_same_direction.assign(static_cast<std::size_t>(header.face_count) * 3, 0);
  std::vector<DecodedActiveState> active;
  std::size_t seed_cursor = 0;
  std::size_t logical_op_cursor = 0;
  std::size_t code_cursor = 0;
  std::size_t delta_cursor = 0;
  std::size_t residual_cursor = 0;
  const bool debug_decode = debug_decode_enabled();
  const bool signed_topology_delta = header.version >= 9;
  const bool ordered_active_border = header.version >= 10;

  TopologyReplayState replay;
  replay.qvertices = std::move(decoded_qvertices);
  replay.faces = std::move(decoded_faces);
  replay.opp_he = std::move(decoded_opp_he);
  replay.opp_same_direction = std::move(decoded_opp_same_direction);
  replay.active = std::move(active);

  bool strict_gpu_decompress_used = false;
  double decode_replay_ms = 0.0;

  auto run_cpu_topology_replay = [&]() -> bool {
    stage_timer.reset();
    seed_cursor = 0;
    logical_op_cursor = 0;
    code_cursor = 0;
    delta_cursor = 0;
    residual_cursor = 0;
    replay = TopologyReplayState{};
    replay.opp_he.assign(static_cast<std::size_t>(header.face_count) * 3, -1);
    replay.opp_same_direction.assign(static_cast<std::size_t>(header.face_count) * 3, 0);

    for (std::size_t round_index = 0; round_index < rounds.size(); ++round_index) {
      const RoundDisk& round = rounds[round_index];
      for (std::uint32_t i = 0; i < round.seed_count; ++i) {
        if (seed_cursor >= seeds.size()) {
          if (error) *error = "seed stream ended early";
          return false;
        }
        append_seed_to_decoded(seeds[seed_cursor++], replay.qvertices, replay.faces, replay.active);
        resize_decoded_halfedges(replay.faces.size(), replay.opp_he, replay.opp_same_direction);
      }
      if (ordered_active_border) {
        replay.active = order_active_border_edges(replay.active);
      }
      if (replay.active.size() != round.active_count) {
        if (error) {
          *error = "active-border size mismatch while decoding at round " +
                   std::to_string(round_index);
        }
        return false;
      }
      if (logical_op_cursor + round.active_count > operation_count) {
        if (error) *error = "operation stream ended early";
        return false;
      }

      std::vector<OperationDisk> round_ops(round.active_count);
      bool synthesize_border = false;
      for (std::uint32_t i = 0; i < round.active_count; ++i) {
        OperationDisk op;
        if (synthesize_border) {
          op = make_op(OpCode::Border);
          synthesize_border = false;
        } else {
          if (code_cursor >= codes.size()) {
            if (error) *error = "code stream ended early";
            return false;
          }
          op = unpack_operation_code(codes[code_cursor++]);
          const OpCode code = static_cast<OpCode>(op.code);
          if (has_topology_delta(code)) {
            if (delta_cursor >= deltas.size()) {
              if (error) *error = "delta stream ended early";
              return false;
            }
            op.delta = deltas[delta_cursor++];
          }
          if (code == OpCode::NewVertex) {
            if (residual_cursor >= residuals.size()) {
              if (error) *error = "geometry stream ended early";
              return false;
            }
            op.residual = residuals[residual_cursor++];
          }
          if ((op.reserved & kSuppressNextBorder) != 0) {
            synthesize_border = true;
          }
        }
        round_ops[i] = op;
      }

      if (!advance_topology_replay_round(replay, round_ops, signed_topology_delta, error,
                                         debug_decode, static_cast<int>(round_index), true,
                                         nullptr, nullptr, nullptr, nullptr, true)) {
        return false;
      }
      logical_op_cursor += round.active_count;
    }
    decode_replay_ms = stage_timer.elapsed_ms();
    return true;
  };

  auto build_round_ops = [&](const RoundDisk& round, std::vector<OperationDisk>& round_ops) -> bool {
    round_ops.resize(round.active_count);
    bool synthesize_border = false;
    for (std::uint32_t i = 0; i < round.active_count; ++i) {
      OperationDisk op;
      if (synthesize_border) {
        op = make_op(OpCode::Border);
        synthesize_border = false;
      } else {
        if (code_cursor >= codes.size()) {
          if (error) *error = "code stream ended early";
          return false;
        }
        op = unpack_operation_code(codes[code_cursor++]);
        const OpCode code = static_cast<OpCode>(op.code);
        if (has_topology_delta(code)) {
          if (delta_cursor >= deltas.size()) {
            if (error) *error = "delta stream ended early";
            return false;
          }
          op.delta = deltas[delta_cursor++];
        }
        if (code == OpCode::NewVertex) {
          if (residual_cursor >= residuals.size()) {
            if (error) *error = "geometry stream ended early";
            return false;
          }
          op.residual = residuals[residual_cursor++];
        }
        if ((op.reserved & kSuppressNextBorder) != 0) {
          synthesize_border = true;
        }
      }
      round_ops[i] = op;
    }
    return true;
  };

  bool gpu_decode_ok = false;
  if (strict_gpu_decompress_pipeline_available() &&
      std::getenv("REPRO_DISABLE_GPU_DECODE") == nullptr) {
    try {
      Timer gpu_replay_timer;
      GpuTopologyDecodeContext gpu_ctx(static_cast<int>(header.vertex_count),
                                       static_cast<int>(header.face_count));
      seed_cursor = 0;
      logical_op_cursor = 0;
      code_cursor = 0;
      delta_cursor = 0;
      residual_cursor = 0;

      for (std::size_t round_index = 0; round_index < rounds.size(); ++round_index) {
        const RoundDisk& round = rounds[round_index];
        for (std::uint32_t i = 0; i < round.seed_count; ++i) {
          if (seed_cursor >= seeds.size()) {
            throw std::runtime_error("seed stream ended early");
          }
          const SeedFaceDisk& seed = seeds[seed_cursor++];
          gpu_ctx.append_seed_face(seed.q0, seed.d1, seed.d2);
        }
        if (ordered_active_border) {
          gpu_ctx.order_active_border();
        }
        if (gpu_ctx.active_count() != static_cast<int>(round.active_count)) {
          throw std::runtime_error("active-border size mismatch during GPU decode at round " +
                                   std::to_string(round_index));
        }
        if (logical_op_cursor + round.active_count > operation_count) {
          throw std::runtime_error("operation stream ended early during GPU decode");
        }
        std::vector<OperationDisk> round_ops;
        if (!build_round_ops(round, round_ops)) {
          throw std::runtime_error(error ? *error : "failed to build GPU decode round ops");
        }
        if (!gpu_ctx.advance_round(round_ops.data(), static_cast<int>(round.active_count),
                                   signed_topology_delta)) {
          throw std::runtime_error("GPU decode round failed at round " + std::to_string(round_index));
        }
        logical_op_cursor += round.active_count;
      }

      gpu_ctx.download_mesh(replay.qvertices, replay.faces);
      decode_replay_ms = gpu_replay_timer.elapsed_ms();
      strict_gpu_decompress_used = true;
      gpu_decode_ok = true;
    } catch (const std::exception& ex) {
      if (std::getenv("REPRO_DEBUG_GPU_DECODE") != nullptr) {
        std::cerr << "[repro-gpu-decode] " << ex.what() << "\n";
      }
      gpu_decode_ok = false;
    }
  }

  if (!gpu_decode_ok) {
    if (error) {
      error->clear();
    }
    if (!run_cpu_topology_replay()) {
      return false;
    }
  }

  if (seed_cursor != seeds.size() || logical_op_cursor != operation_count ||
      code_cursor != codes.size() || delta_cursor != deltas.size() ||
      residual_cursor != residuals.size()) {
    if (error) *error = "compressed streams were not fully consumed";
    return false;
  }
  if (replay.faces.size() != header.face_count) {
    if (error) {
      *error = "decoded face count mismatch: expected " + std::to_string(header.face_count) +
               ", got " + std::to_string(replay.faces.size());
    }
    return false;
  }

  QuantizationParams local_params;
  local_params.bits = static_cast<int>(header.quant_bits);
  local_params.bbox = header.bbox;
  Mesh result;
  stage_timer.reset();
  try {
    result.vertices = gpu_dequantize_vertices(replay.qvertices, local_params);
  } catch (const std::exception&) {
    result.vertices = dequantize_vertices(replay.qvertices, local_params);
  }
  const double dequantize_ms = stage_timer.elapsed_ms();
  result.faces = std::move(replay.faces);
  result.source_path = path;
  if (header.version >= 4 &&
      !decode_attribute_streams(attribute_disk, encoded_normals, encoded_texcoords,
                                encoded_colors, encoded_scalars, result.vertices.size(),
                                result, error)) {
    return false;
  }

  mesh = std::move(result);
  if (params) {
    *params = local_params;
  }
  if (stats) {
    stats->read_ms = timer.elapsed_ms();
    stats->file_io_ms = file_io_ms;
    stats->decode_entropy_ms = decode_entropy_ms;
    stats->decode_replay_ms = decode_replay_ms;
    stats->dequantize_ms = dequantize_ms;
    stats->decode_halfedge_ms = 0.0;
    stats->strict_gpu_decompress_used = strict_gpu_decompress_used;
    stats->seed_face_count = seed_count;
    stats->operation_count = operation_count;
    stats->normal_count = mesh.normals.size();
    stats->texcoord_count = mesh.texcoords.size();
    stats->color_count = mesh.colors.size();
    stats->scalar_attribute_count = mesh.scalar_attributes.size();
    stats->attribute_bytes = encoded_normals.size() + encoded_texcoords.size() +
                             encoded_colors.size() + encoded_scalars.size();
    fill_stats(path, mesh, mesh.vertices.size(), stats);
  }
  return true;
}

}  // namespace repro
