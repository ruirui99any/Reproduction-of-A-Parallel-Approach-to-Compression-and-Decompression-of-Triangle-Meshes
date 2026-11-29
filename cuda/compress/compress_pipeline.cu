#include "gpu/device_arrays.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>

#include "connectivity/opcodes.h"
#include "gpu/cuda_common.h"

namespace repro {
namespace {

constexpr int kOpBorder = static_cast<int>(OpCode::Border);
constexpr int kOpNewVertex = static_cast<int>(OpCode::NewVertex);
constexpr int kOpDeltaNewVertex = static_cast<int>(OpCode::DeltaNewVertex);
constexpr int kOpConnect = static_cast<int>(OpCode::Connect);
constexpr int kOpConnectNext = static_cast<int>(OpCode::ConnectNext);
constexpr int kOpClose = static_cast<int>(OpCode::Close);
constexpr int kCreatorUnset = 0x7fffffff;
constexpr int kMaxVertexRefs = 64;

__device__ void ensure_face_round_slot(int face_id,
                                       int round_stamp,
                                       int* face_round_stamp,
                                       int* face_creator_id,
                                       int* face_creator_count) {
  while (true) {
    const int observed = face_round_stamp[face_id];
    if (observed == round_stamp) {
      return;
    }
    if (atomicCAS(&face_round_stamp[face_id], observed, round_stamp) == observed) {
      face_creator_id[face_id] = kCreatorUnset;
      face_creator_count[face_id] = 0;
      return;
    }
  }
}

__device__ void ensure_vertex_round_slot(int vertex_id,
                                         int round_stamp,
                                         int* vertex_round_stamp,
                                         int* vertex_creator_id) {
  while (true) {
    const int observed = vertex_round_stamp[vertex_id];
    if (observed == round_stamp) {
      return;
    }
    if (atomicCAS(&vertex_round_stamp[vertex_id], observed, round_stamp) == observed) {
      vertex_creator_id[vertex_id] = kCreatorUnset;
      return;
    }
  }
}

__device__ void ensure_effective_vertex_round_slot(int vertex_id,
                                                   int round_stamp,
                                                   int* effective_round_stamp,
                                                   int* effective_vertex_creator) {
  while (true) {
    const int observed = effective_round_stamp[vertex_id];
    if (observed == round_stamp) {
      return;
    }
    if (atomicCAS(&effective_round_stamp[vertex_id], observed, round_stamp) == observed) {
      effective_vertex_creator[vertex_id] = kCreatorUnset;
      return;
    }
  }
}

__device__ int face_v(const int* faces, int face_id, int local) {
  return faces[3 * face_id + (local % 3)];
}

__device__ std::uint64_t directed_key(int a, int b) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32U) |
         static_cast<std::uint32_t>(b);
}

__device__ std::uint64_t undirected_key(int a, int b) {
  const int lo = a < b ? a : b;
  const int hi = a < b ? b : a;
  return directed_key(lo, hi);
}

__device__ int third_vertex_across_edge_device(const int* faces, int face_id, int a, int b) {
  for (int i = 0; i < 3; ++i) {
    const int v = face_v(faces, face_id, i);
    if (v != a && v != b) {
      return v;
    }
  }
  return face_v(faces, face_id, 0);
}

__device__ int signed_shortest_active_delta_device(int active_count, int from, int to) {
  if (active_count <= 0) {
    return 0;
  }
  const int forward = (to + active_count - from) % active_count;
  const int backward = (from + active_count - to) % active_count;
  if (forward <= backward) {
    return forward;
  }
  return -backward;
}

__device__ int zigzag_signed_delta_device(int value) {
  return value >= 0 ? value * 2 : -value * 2 - 1;
}

__device__ int pack_signed_active_vertex_delta_device(int signed_edge_delta, int side) {
  return zigzag_signed_delta_device(signed_edge_delta) * 2 + side;
}

__device__ Vec3i residual_for_vertex_device(const Vec3u* decoded_qvertices,
                                            int decoded_start,
                                            int decoded_end,
                                            int decoded_prev,
                                            int decoded_target) {
  const Vec3u& vs = decoded_qvertices[decoded_start];
  const Vec3u& ve = decoded_qvertices[decoded_end];
  const Vec3u& vp = decoded_qvertices[decoded_prev];
  const Vec3u& actual = decoded_qvertices[decoded_target];
  const Vec3i predicted{
      static_cast<int>(vs.x) + static_cast<int>(ve.x) - static_cast<int>(vp.x),
      static_cast<int>(vs.y) + static_cast<int>(ve.y) - static_cast<int>(vp.y),
      static_cast<int>(vs.z) + static_cast<int>(ve.z) - static_cast<int>(vp.z),
  };
  return Vec3i{
      static_cast<int>(actual.x) - predicted.x,
      static_cast<int>(actual.y) - predicted.y,
      static_cast<int>(actual.z) - predicted.z,
  };
}

__device__ int encode_active_vertex_delta_scan_device(const GpuActiveState* active,
                                                      int active_count,
                                                      int edge_index,
                                                      int target_decoded) {
  if (target_decoded < 0 || active == nullptr) {
    return -1;
  }
  bool found = false;
  int best_edge_delta = 0;
  int best_side = 0;
  for (int j = 0; j < active_count; ++j) {
    int side = -1;
    if (active[j].decoded_start == target_decoded) {
      side = 0;
    } else if (active[j].decoded_end == target_decoded) {
      side = 1;
    } else {
      continue;
    }
    const int signed_delta =
        signed_shortest_active_delta_device(active_count, edge_index, j);
    const int abs_delta = signed_delta >= 0 ? signed_delta : -signed_delta;
    const int best_abs = best_edge_delta >= 0 ? best_edge_delta : -best_edge_delta;
    if (!found || abs_delta < best_abs ||
        (abs_delta == best_abs && signed_delta >= 0 && best_edge_delta < 0) ||
        (abs_delta == best_abs && signed_delta == best_edge_delta && side < best_side)) {
      found = true;
      best_edge_delta = signed_delta;
      best_side = side;
    }
  }
  if (!found) {
    return -1;
  }
  return pack_signed_active_vertex_delta_device(best_edge_delta, best_side);
}

__device__ int encode_active_vertex_delta_device(int active_count,
                                                 int edge_index,
                                                 int target_decoded,
                                                 const GpuActiveState* active,
                                                 const int* ref_count,
                                                 const int* ref_edge,
                                                 const unsigned char* ref_side) {
  if (target_decoded < 0 || active == nullptr) {
    return -1;
  }
  const int refs = ref_count != nullptr ? ref_count[target_decoded] : 0;

  auto consider_ref = [&](int j, int side, bool& found, int& best_edge_delta, int& best_side) {
    const int signed_delta = signed_shortest_active_delta_device(active_count, edge_index, j);
    const int abs_delta = signed_delta >= 0 ? signed_delta : -signed_delta;
    const int best_abs = best_edge_delta >= 0 ? best_edge_delta : -best_edge_delta;
    if (!found || abs_delta < best_abs ||
        (abs_delta == best_abs && signed_delta >= 0 && best_edge_delta < 0) ||
        (abs_delta == best_abs && signed_delta == best_edge_delta && side < best_side)) {
      found = true;
      best_edge_delta = signed_delta;
      best_side = side;
    }
  };

  bool found = false;
  int best_edge_delta = 0;
  int best_side = 0;

  if (refs > 0 && refs <= kMaxVertexRefs && ref_edge != nullptr && ref_side != nullptr) {
    const int base = target_decoded * kMaxVertexRefs;
    for (int slot = 0; slot < refs; ++slot) {
      const int j = ref_edge[base + slot];
      const int side = static_cast<int>(ref_side[base + slot]);
      consider_ref(j, side, found, best_edge_delta, best_side);
    }
  } else {
    for (int j = 0; j < active_count; ++j) {
      if (active[j].decoded_start == target_decoded) {
        consider_ref(j, 0, found, best_edge_delta, best_side);
      }
      if (active[j].decoded_end == target_decoded) {
        consider_ref(j, 1, found, best_edge_delta, best_side);
      }
    }
  }

  if (!found) {
    return -1;
  }
  return pack_signed_active_vertex_delta_device(best_edge_delta, best_side);
}

__global__ void clear_vertex_refs_for_active_kernel(int active_count,
                                                    const GpuActiveState* active,
                                                    int vertex_count,
                                                    int* ref_count,
                                                    int* ref_edge,
                                                    unsigned char* ref_side) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  auto clear_one = [&](int vertex) {
    if (vertex < 0 || vertex >= vertex_count) {
      return;
    }
    ref_count[vertex] = 0;
    const int base = vertex * kMaxVertexRefs;
    for (int slot = 0; slot < kMaxVertexRefs; ++slot) {
      ref_edge[base + slot] = -1;
      ref_side[base + slot] = 0;
    }
  };
  const GpuActiveState edge = active[tid];
  clear_one(edge.decoded_start);
  clear_one(edge.decoded_end);
}

__global__ void build_vertex_ref_tables_kernel(int active_count,
                                               const GpuActiveState* active,
                                               int vertex_count,
                                               int* ref_count,
                                               int* ref_edge,
                                               unsigned char* ref_side) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  const GpuActiveState edge = active[tid];
  auto register_vertex = [&](int vertex, unsigned char side) {
    if (vertex < 0 || vertex >= vertex_count) {
      return;
    }
    const int slot = atomicAdd(&ref_count[vertex], 1);
    if (slot >= kMaxVertexRefs) {
      return;
    }
    const int base = vertex * kMaxVertexRefs + slot;
    ref_edge[base] = tid;
    ref_side[base] = side;
  };
  register_vertex(edge.decoded_start, 0);
  register_vertex(edge.decoded_end, 1);
}

__device__ bool creates_triangle_device(int code) {
  return code == kOpNewVertex || code == kOpDeltaNewVertex || code == kOpConnect ||
         code == kOpConnectNext;
}

__device__ bool operation_flip_device(const int* faces,
                                      const GpuActiveState& edge,
                                      int target_face,
                                      int opp_local) {
  if (target_face < 0 || opp_local < 0) {
    return false;
  }
  const int local = opp_local % 3;
  return face_v(faces, target_face, local) == edge.original_start &&
         face_v(faces, target_face, local + 1) == edge.original_end;
}

struct EncodeCreatedFaceDevice {
  int edge_index = -1;
  int target_face = -1;
  int opp_local = -1;
  int face_creator_count = 1;
  int decoded_target = -1;
  int code = kOpBorder;
  int flip = 0;
  int active_decoded_start = -1;
  int active_decoded_end = -1;
  int active_decoded_prev = -1;
};

__global__ void classify_active_states_kernel(const GpuActiveState* active,
                                              int active_count,
                                              const int* faces,
                                              int face_count,
                                              const int* opp_he,
                                              const unsigned char* visited_face,
                                              const unsigned char* visited_vertex,
                                              int vertex_count,
                                              int* cur_face,
                                              int* local_edge,
                                              int* target_face,
                                              int* target_vertex,
                                              int* opp_local,
                                              unsigned char* physical_border,
                                              unsigned char* already_visited_face,
                                              unsigned char* target_vertex_new,
                                              int* face_creator_id,
                                              int* face_creator_count,
                                              int* vertex_creator_id) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  const int he = active[tid].he;
  const int f = he / 3;
  const int e = he % 3;
  cur_face[tid] = f;
  local_edge[tid] = e;
  target_face[tid] = -1;
  target_vertex[tid] = -1;
  opp_local[tid] = -1;
  physical_border[tid] = 0;
  already_visited_face[tid] = 0;
  target_vertex_new[tid] = 0;

  if (f < 0 || f >= face_count) {
    physical_border[tid] = 1;
    return;
  }
  const int a = face_v(faces, f, e);
  const int b = face_v(faces, f, e + 1);
  const int opp = opp_he[he];
  if (opp < 0) {
    physical_border[tid] = 1;
    return;
  }
  const int tf = opp / 3;
  const int oe = opp % 3;
  target_face[tid] = tf;
  opp_local[tid] = oe;
  if (tf < 0 || tf >= face_count || visited_face[tf]) {
    already_visited_face[tid] = 1;
    return;
  }
  int tv = face_v(faces, tf, 0);
  const int t1 = face_v(faces, tf, 1);
  const int t2 = face_v(faces, tf, 2);
  if (tv == a || tv == b) {
    tv = t1;
  }
  if (tv == a || tv == b) {
    tv = t2;
  }
  target_vertex[tid] = tv;
  atomicMin(&face_creator_id[tf], tid);
  atomicAdd(&face_creator_count[tf], 1);
  if (tv >= 0 && tv < vertex_count && !visited_vertex[tv]) {
    target_vertex_new[tid] = 1;
    atomicMin(&vertex_creator_id[tv], tid);
  }
}

__global__ void mark_will_create_and_vertex_creator_kernel(
    int active_count,
    const int* target_face,
    const int* target_vertex,
    const unsigned char* physical_border,
    const unsigned char* already_visited_face,
    const unsigned char* target_vertex_new,
    const int* face_creator_id,
    const int* face_creator_count,
    unsigned char* will_create_face,
    int* effective_vertex_creator) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  will_create_face[tid] = 0;
  if (physical_border[tid] || already_visited_face[tid] || target_face[tid] < 0) {
    return;
  }
  const int tf = target_face[tid];
  const int count = face_creator_count[tf];
  const int creator = face_creator_id[tf];
  if (count > 1 && tid != creator) {
    return;
  }
  will_create_face[tid] = 1;
  const int tv = target_vertex[tid];
  if (target_vertex_new[tid] && tv >= 0) {
    atomicMin(&effective_vertex_creator[tv], tid);
  }
}

__global__ void mark_new_vertex_flags_kernel(int active_count,
                                           const int* target_vertex,
                                           const unsigned char* will_create_face,
                                           const unsigned char* target_vertex_new,
                                           const int* effective_vertex_creator,
                                           const int* original_to_decoded,
                                           int* new_vertex_flags) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  const int tv = target_vertex[tid];
  int flag = 0;
  if (will_create_face[tid] && target_vertex_new[tid] && tv >= 0 &&
      effective_vertex_creator[tv] == tid && original_to_decoded[tv] < 0) {
    flag = 1;
  }
  new_vertex_flags[tid] = flag;
}

__global__ void assign_new_vertices_kernel(int active_count,
                                           const int* target_vertex,
                                           const unsigned char* target_vertex_new,
                                           const unsigned char* will_create_face,
                                           const int* effective_vertex_creator,
                                           const int* new_vertex_flags,
                                           const int* new_vertex_offsets,
                                           int* original_to_decoded,
                                           const Vec3u* original_qvertices,
                                           Vec3u* decoded_qvertices,
                                           unsigned char* visited_vertex,
                                           int decoded_vertex_base,
                                           int* new_vertex_originals) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  if (!new_vertex_flags[tid]) {
    return;
  }
  const int tv = target_vertex[tid];
  if (!will_create_face[tid] || !target_vertex_new[tid] || tv < 0) {
    return;
  }
  if (effective_vertex_creator[tv] != tid) {
    return;
  }
  if (original_to_decoded[tv] >= 0) {
    return;
  }
  const int slot = new_vertex_offsets[tid];
  const int decoded = decoded_vertex_base + slot;
  original_to_decoded[tv] = decoded;
  decoded_qvertices[decoded] = original_qvertices[tv];
  new_vertex_originals[slot] = tv;
  visited_vertex[tv] = 1;
}

__global__ void emit_round_operations_kernel(
    int active_count,
    int round_stamp,
    const GpuActiveState* active,
    const int* faces,
    const int* target_face,
    const int* target_vertex,
    const int* opp_local,
    const unsigned char* physical_border,
    const unsigned char* already_visited_face,
    const unsigned char* target_vertex_new,
    const unsigned char* will_create_face,
    const int* face_creator_id,
    const int* face_creator_count,
    const int* effective_vertex_creator,
    const int* original_to_decoded,
    const Vec3u* decoded_qvertices,
    const int* vertex_ref_count,
    const int* vertex_ref_edge,
    const unsigned char* vertex_ref_side,
    unsigned char* visited_face,
    int* created_face_round_stamp,
    unsigned char* created_this_round,
    unsigned char* has_created_face,
    GpuOperationDisk* operations,
    EncodeCreatedFaceDevice* created_faces,
    int* created_face_count) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }

  has_created_face[tid] = 0;
  GpuOperationDisk op{};
  const GpuActiveState edge = active[tid];

  if (physical_border[tid] || already_visited_face[tid] || target_face[tid] < 0) {
    op.code = static_cast<std::uint8_t>(kOpBorder);
    operations[tid] = op;
    return;
  }

  const int tf = target_face[tid];
  const int count = face_creator_count[tf];
  const int creator = face_creator_id[tf];
  if (count > 1 && tid != creator) {
    op.code = static_cast<std::uint8_t>(count >= 3 ? kOpClose : kOpBorder);
    operations[tid] = op;
    return;
  }

  const int target_original = target_vertex[tid];
  const int target_decoded =
      target_original >= 0 ? original_to_decoded[target_original] : -1;
  const bool flip = operation_flip_device(faces, edge, tf, opp_local[tid]) ? 1 : 0;
  op.flip = static_cast<std::uint8_t>(flip);

  if (target_vertex_new[tid] && target_original >= 0 &&
      effective_vertex_creator[target_original] == tid) {
    op.code = static_cast<std::uint8_t>(kOpNewVertex);
    if (target_decoded >= 0) {
      op.residual = residual_for_vertex_device(decoded_qvertices, edge.decoded_start,
                                               edge.decoded_end, edge.decoded_prev,
                                               target_decoded);
    }
  } else if (target_vertex_new[tid] && target_original >= 0) {
    op.code = static_cast<std::uint8_t>(kOpDeltaNewVertex);
    op.delta = signed_shortest_active_delta_device(
        active_count, tid, effective_vertex_creator[target_original]);
  } else if (count > 1) {
    op.code = static_cast<std::uint8_t>(kOpConnectNext);
    op.delta = encode_active_vertex_delta_device(
        active_count, tid, target_decoded, active, vertex_ref_count, vertex_ref_edge,
        vertex_ref_side);
  } else {
    op.code = static_cast<std::uint8_t>(kOpConnect);
    op.delta = encode_active_vertex_delta_device(
        active_count, tid, target_decoded, active, vertex_ref_count, vertex_ref_edge,
        vertex_ref_side);
  }

  operations[tid] = op;
  created_this_round[tf] = 1;
  visited_face[tf] = 1;

  if (creates_triangle_device(static_cast<int>(op.code))) {
    EncodeCreatedFaceDevice created{};
    created.edge_index = tid;
    created.target_face = tf;
    created.opp_local = opp_local[tid];
    created.face_creator_count = count;
    created.decoded_target = target_decoded;
    created.code = static_cast<int>(op.code);
    created.flip = flip;
    created.active_decoded_start = edge.decoded_start;
    created.active_decoded_end = edge.decoded_end;
    created.active_decoded_prev = edge.decoded_prev;
    created_faces[tid] = created;
    has_created_face[tid] = 1;
    atomicAdd(created_face_count, 1);
  }
}

__device__ bool matches_noncreator_active_edge_device(const EncodeCreatedFaceDevice& created,
                                                      const GpuActiveState& candidate,
                                                      const GpuActiveState* active,
                                                      const int* target_face_arr,
                                                      int active_count) {
  if (created.face_creator_count <= 1) {
    return false;
  }
  const std::uint64_t candidate_key =
      undirected_key(candidate.original_start, candidate.original_end);
  for (int j = 0; j < active_count; ++j) {
    if (j == created.edge_index || target_face_arr[j] != created.target_face) {
      continue;
    }
    const std::uint64_t active_key =
        undirected_key(active[j].original_start, active[j].original_end);
    if (active_key == candidate_key) {
      return true;
    }
  }
  return false;
}

__global__ void build_round_candidates_kernel(int created_count,
                                              int round_stamp,
                                              const EncodeCreatedFaceDevice* created_faces,
                                              const int* faces,
                                              const int* opp_he,
                                              const unsigned char* created_this_round,
                                              const GpuActiveState* active,
                                              const int* target_face_arr,
                                              int active_count,
                                              GpuActiveState* candidates,
                                              std::uint64_t* candidate_keys,
                                              int* candidate_eligible,
                                              int* candidate_count) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= created_count) {
    return;
  }
  const EncodeCreatedFaceDevice created = created_faces[tid];
  if (created.decoded_target < 0) {
    return;
  }

  const int e1 = (created.opp_local + 1) % 3;
  const int e2 = (created.opp_local + 2) % 3;
  GpuActiveState c1{};
  GpuActiveState c2{};
  c1.he = 3 * created.target_face + e1;
  c2.he = 3 * created.target_face + e2;

  if (created.flip) {
    c1.decoded_start = created.active_decoded_end;
    c1.decoded_end = created.decoded_target;
    c1.decoded_prev = created.active_decoded_start;
    c2.decoded_start = created.decoded_target;
    c2.decoded_end = created.active_decoded_start;
    c2.decoded_prev = created.active_decoded_end;
  } else {
    c1.decoded_start = created.active_decoded_start;
    c1.decoded_end = created.decoded_target;
    c1.decoded_prev = created.active_decoded_end;
    c2.decoded_start = created.decoded_target;
    c2.decoded_end = created.active_decoded_end;
    c2.decoded_prev = created.active_decoded_start;
  }

  c1.original_start = face_v(faces, created.target_face, e1);
  c1.original_end = face_v(faces, created.target_face, e1 + 1);
  c1.original_prev =
      third_vertex_across_edge_device(faces, created.target_face, c1.original_start, c1.original_end);
  c2.original_start = face_v(faces, created.target_face, e2);
  c2.original_end = face_v(faces, created.target_face, e2 + 1);
  c2.original_prev =
      third_vertex_across_edge_device(faces, created.target_face, c2.original_start, c2.original_end);

  auto queue_one = [&](const GpuActiveState& candidate, bool allow) {
    if (!allow) {
      return;
    }
    const int slot = atomicAdd(candidate_count, 1);
    candidates[slot] = candidate;
    int eligible = 0;
    std::uint64_t key = 0;
    if (candidate.he >= 0) {
      const int opp = opp_he[candidate.he];
      bool internal_to_round = false;
      if (opp >= 0) {
        const int opp_face = opp / 3;
        internal_to_round =
            opp_face >= 0 && created_this_round[opp_face];
      }
      key = undirected_key(candidate.decoded_start, candidate.decoded_end);
      eligible = internal_to_round ? 0 : 1;
    }
    candidate_keys[slot] = key;
    candidate_eligible[slot] = eligible;
  };

  const bool skip_c1 =
      matches_noncreator_active_edge_device(created, c1, active, target_face_arr, active_count);
  const bool skip_c2 = created.code == kOpConnectNext &&
                       matches_noncreator_active_edge_device(created, c2, active, target_face_arr,
                                                             active_count);
  queue_one(c1, !skip_c1);
  queue_one(c2, !skip_c2);
}

__global__ void build_round_candidates_from_active_kernel(
    int active_count,
    int round_stamp,
    const EncodeCreatedFaceDevice* created_faces,
    const unsigned char* has_created_face,
    const int* faces,
    const int* opp_he,
    const unsigned char* created_this_round,
    const GpuActiveState* active,
    const int* target_face_arr,
    GpuActiveState* candidates,
    std::uint64_t* candidate_keys,
    int* candidate_eligible,
    int* candidate_count) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count || !has_created_face[tid]) {
    return;
  }
  const EncodeCreatedFaceDevice created = created_faces[tid];
  if (created.decoded_target < 0) {
    return;
  }

  const int e1 = (created.opp_local + 1) % 3;
  const int e2 = (created.opp_local + 2) % 3;
  GpuActiveState c1{};
  GpuActiveState c2{};
  c1.he = 3 * created.target_face + e1;
  c2.he = 3 * created.target_face + e2;

  if (created.flip) {
    c1.decoded_start = created.active_decoded_end;
    c1.decoded_end = created.decoded_target;
    c1.decoded_prev = created.active_decoded_start;
    c2.decoded_start = created.decoded_target;
    c2.decoded_end = created.active_decoded_start;
    c2.decoded_prev = created.active_decoded_end;
  } else {
    c1.decoded_start = created.active_decoded_start;
    c1.decoded_end = created.decoded_target;
    c1.decoded_prev = created.active_decoded_end;
    c2.decoded_start = created.decoded_target;
    c2.decoded_end = created.active_decoded_end;
    c2.decoded_prev = created.active_decoded_start;
  }

  c1.original_start = face_v(faces, created.target_face, e1);
  c1.original_end = face_v(faces, created.target_face, e1 + 1);
  c1.original_prev =
      third_vertex_across_edge_device(faces, created.target_face, c1.original_start, c1.original_end);
  c2.original_start = face_v(faces, created.target_face, e2);
  c2.original_end = face_v(faces, created.target_face, e2 + 1);
  c2.original_prev =
      third_vertex_across_edge_device(faces, created.target_face, c2.original_start, c2.original_end);

  auto queue_one = [&](const GpuActiveState& candidate, bool allow) {
    if (!allow) {
      return;
    }
    const int slot = atomicAdd(candidate_count, 1);
    candidates[slot] = candidate;
    int eligible = 0;
    std::uint64_t key = 0;
    if (candidate.he >= 0) {
      const int opp = opp_he[candidate.he];
      bool internal_to_round = false;
      if (opp >= 0) {
        const int opp_face = opp / 3;
        internal_to_round =
            opp_face >= 0 && created_this_round[opp_face];
      }
      key = undirected_key(candidate.decoded_start, candidate.decoded_end);
      eligible = internal_to_round ? 0 : 1;
    }
    candidate_keys[slot] = key;
    candidate_eligible[slot] = eligible;
  };

  const bool skip_c1 =
      matches_noncreator_active_edge_device(created, c1, active, target_face_arr, active_count);
  const bool skip_c2 = created.code == kOpConnectNext &&
                       matches_noncreator_active_edge_device(created, c2, active, target_face_arr,
                                                             active_count);
  queue_one(c1, !skip_c1);
  queue_one(c2, !skip_c2);
}

__global__ void mark_unique_candidate_keep_kernel(int candidate_count,
                                                  const std::uint64_t* candidate_keys,
                                                  const int* candidate_eligible,
                                                  int* keep_flags) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= candidate_count) {
    return;
  }
  if (!candidate_eligible[tid]) {
    keep_flags[tid] = 0;
    return;
  }
  const std::uint64_t key = candidate_keys[tid];
  if (tid > 0 && candidate_keys[tid - 1] == key) {
    keep_flags[tid] = 0;
    return;
  }
  if (tid + 1 < candidate_count && candidate_keys[tid + 1] == key) {
    keep_flags[tid] = 0;
    return;
  }
  keep_flags[tid] = 1;
}

__global__ void scatter_active_states_kernel(const GpuActiveState* candidates,
                                             const int* keep_flags,
                                             const int* offsets,
                                             int candidate_count,
                                             GpuActiveState* out) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= candidate_count || !keep_flags[tid]) {
    return;
  }
  out[offsets[tid]] = candidates[tid];
}

__global__ void fill_int_kernel(int* values, int count, int value) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < count) {
    values[tid] = value;
  }
}

__global__ void fill_uchar_kernel(unsigned char* values, int count, unsigned char value) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < count) {
    values[tid] = value;
  }
}

std::vector<int> flatten_faces(const std::vector<Face>& faces) {
  std::vector<int> flat;
  flat.reserve(faces.size() * 3);
  for (const Face& face : faces) {
    flat.push_back(face.v[0]);
    flat.push_back(face.v[1]);
    flat.push_back(face.v[2]);
  }
  return flat;
}

int launch_blocks(int count) {
  return (count + kDefaultBlockSize - 1) / kDefaultBlockSize;
}

template <typename Edge>
std::vector<Edge> order_active_border_host(const std::vector<Edge>& edges) {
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

}  // namespace

bool compress_pipeline_available() {
  int device_count = 0;
  return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
}

bool strict_gpu_compress_pipeline_available() {
  if (!compress_pipeline_available()) {
    return false;
  }
  void* probe = nullptr;
  if (cudaMalloc(&probe, sizeof(int)) != cudaSuccess) {
    return false;
  }
  cudaFree(probe);
  return true;
}

GpuTopologyRoundContext::GpuTopologyRoundContext(const std::vector<Face>& faces,
                                                 const std::vector<int>& opp_he,
                                                 const std::vector<Vec3u>& original_qvertices,
                                                 int vertex_count)
    : face_count_(static_cast<int>(faces.size())), vertex_count_(vertex_count) {
  const std::vector<int> flat_faces = flatten_faces(faces);
  try {
    if (!flat_faces.empty()) {
      CHECK_CUDA(cudaMalloc(&d_faces_, flat_faces.size() * sizeof(int)));
      CHECK_CUDA(cudaMemcpy(d_faces_, flat_faces.data(), flat_faces.size() * sizeof(int),
                            cudaMemcpyHostToDevice));
    }
    if (!opp_he.empty()) {
      CHECK_CUDA(cudaMalloc(&d_opp_, opp_he.size() * sizeof(int)));
      CHECK_CUDA(cudaMemcpy(d_opp_, opp_he.data(), opp_he.size() * sizeof(int),
                            cudaMemcpyHostToDevice));
    }
    if (!original_qvertices.empty()) {
      CHECK_CUDA(cudaMalloc(&d_original_qvertices_,
                            original_qvertices.size() * sizeof(Vec3u)));
      CHECK_CUDA(cudaMemcpy(d_original_qvertices_, original_qvertices.data(),
                            original_qvertices.size() * sizeof(Vec3u), cudaMemcpyHostToDevice));
    }
    if (face_count_ > 0) {
      CHECK_CUDA(cudaMalloc(&d_visited_face_, static_cast<std::size_t>(face_count_) *
                                                   sizeof(unsigned char)));
      CHECK_CUDA(cudaMalloc(&d_face_creator_id_, static_cast<std::size_t>(face_count_) *
                                                   sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_face_creator_count_, static_cast<std::size_t>(face_count_) *
                                                      sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_face_round_stamp_, static_cast<std::size_t>(face_count_) *
                                                      sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_created_face_round_stamp_, static_cast<std::size_t>(face_count_) *
                                                             sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_created_this_round_, static_cast<std::size_t>(face_count_) *
                                                         sizeof(unsigned char)));
      CHECK_CUDA(cudaMemset(d_face_round_stamp_, 0,
                            static_cast<std::size_t>(face_count_) * sizeof(int)));
      CHECK_CUDA(cudaMemset(d_created_face_round_stamp_, 0,
                            static_cast<std::size_t>(face_count_) * sizeof(int)));
    }
    if (vertex_count_ > 0) {
      CHECK_CUDA(cudaMalloc(&d_visited_vertex_, static_cast<std::size_t>(vertex_count_) *
                                                     sizeof(unsigned char)));
      CHECK_CUDA(cudaMalloc(&d_original_to_decoded_, static_cast<std::size_t>(vertex_count_) *
                                                         sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_vertex_creator_id_, static_cast<std::size_t>(vertex_count_) *
                                                      sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_vertex_round_stamp_, static_cast<std::size_t>(vertex_count_) *
                                                        sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_effective_vertex_creator_, static_cast<std::size_t>(vertex_count_) *
                                                             sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_effective_round_stamp_, static_cast<std::size_t>(vertex_count_) *
                                                           sizeof(int)));
      CHECK_CUDA(cudaMemset(d_vertex_round_stamp_, 0,
                            static_cast<std::size_t>(vertex_count_) * sizeof(int)));
      CHECK_CUDA(cudaMemset(d_effective_round_stamp_, 0,
                            static_cast<std::size_t>(vertex_count_) * sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_vertex_ref_count_, static_cast<std::size_t>(vertex_count_) *
                                                     sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_vertex_ref_edge_, static_cast<std::size_t>(vertex_count_) *
                                                    kMaxVertexRefs * sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_vertex_ref_side_, static_cast<std::size_t>(vertex_count_) *
                                                    kMaxVertexRefs * sizeof(unsigned char)));
    }
    CHECK_CUDA(cudaMalloc(&d_created_face_count_, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_candidate_count_, sizeof(int)));
    const int max_active = face_count_ > 0 ? face_count_ * 2 : 1;
    ensure_active_capacity(static_cast<std::size_t>(max_active));
    ensure_candidate_capacity(static_cast<std::size_t>(max_active * 2));
    ensure_decoded_capacity(vertex_count_ > 0 ? static_cast<std::size_t>(vertex_count_) : 1);
    const int estimated_ops = face_count_ > 0 ? face_count_ * 3 : 1;
    ensure_operations_capacity(estimated_ops);
  } catch (...) {
    release_all();
    throw;
  }
}

GpuTopologyRoundContext::~GpuTopologyRoundContext() {
  release_all();
}

void GpuTopologyRoundContext::ensure_decoded_capacity(std::size_t decoded_count) {
  if (decoded_count <= static_cast<std::size_t>(decoded_capacity_)) {
    return;
  }
  Vec3u* new_buf = nullptr;
  CHECK_CUDA(cudaMalloc(&new_buf, decoded_count * sizeof(Vec3u)));
  if (d_decoded_qvertices_ != nullptr && decoded_capacity_ > 0) {
    CHECK_CUDA(cudaMemcpy(new_buf, d_decoded_qvertices_,
                          static_cast<std::size_t>(decoded_capacity_) * sizeof(Vec3u),
                          cudaMemcpyDeviceToDevice));
    cudaFree(d_decoded_qvertices_);
  }
  d_decoded_qvertices_ = new_buf;
  decoded_capacity_ = static_cast<int>(decoded_count);
}

void GpuTopologyRoundContext::ensure_active_capacity(std::size_t active_count) {
  if (active_count <= static_cast<std::size_t>(active_capacity_)) {
    return;
  }
  release_active_buffers();
  active_capacity_ = static_cast<int>(active_count);
  try {
    CHECK_CUDA(cudaMalloc(&d_active_, active_count * sizeof(GpuActiveState)));
    CHECK_CUDA(cudaMalloc(&d_cur_face_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_local_edge_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_target_face_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_target_vertex_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_opp_local_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_physical_border_, active_count * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc(&d_already_visited_face_, active_count * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc(&d_target_vertex_new_, active_count * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc(&d_will_create_face_, active_count * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc(&d_operations_, active_count * sizeof(GpuOperationDisk)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_created_faces_),
                          active_count * sizeof(EncodeCreatedFaceDevice)));
    CHECK_CUDA(cudaMalloc(&d_has_created_face_, active_count * sizeof(unsigned char)));
    const std::size_t new_vertex_cap = active_count;
    CHECK_CUDA(cudaMalloc(&d_new_vertex_originals_, new_vertex_cap * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_new_vertex_flags_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_new_vertex_offsets_, active_count * sizeof(int)));
  } catch (...) {
    release_active_buffers();
    throw;
  }
}

void GpuTopologyRoundContext::ensure_candidate_capacity(std::size_t candidate_count) {
  if (candidate_count <= static_cast<std::size_t>(candidate_capacity_)) {
    return;
  }
  cudaFree(d_candidates_);
  cudaFree(d_candidate_keys_);
  cudaFree(d_candidate_eligible_);
  cudaFree(d_keep_flags_);
  cudaFree(d_compact_offsets_);
  d_candidates_ = nullptr;
  d_candidate_keys_ = nullptr;
  d_candidate_eligible_ = nullptr;
  d_keep_flags_ = nullptr;
  d_compact_offsets_ = nullptr;
  candidate_capacity_ = static_cast<int>(candidate_count);
  CHECK_CUDA(cudaMalloc(&d_candidates_, candidate_count * sizeof(GpuActiveState)));
  CHECK_CUDA(cudaMalloc(&d_candidate_keys_, candidate_count * sizeof(std::uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_candidate_eligible_, candidate_count * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_keep_flags_, candidate_count * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_compact_offsets_, candidate_count * sizeof(int)));
}

void GpuTopologyRoundContext::release_active_buffers() {
  cudaFree(d_active_);
  cudaFree(d_cur_face_);
  cudaFree(d_local_edge_);
  cudaFree(d_target_face_);
  cudaFree(d_target_vertex_);
  cudaFree(d_opp_local_);
  cudaFree(d_physical_border_);
  cudaFree(d_already_visited_face_);
  cudaFree(d_target_vertex_new_);
  cudaFree(d_will_create_face_);
  cudaFree(d_operations_);
  cudaFree(d_created_faces_);
  cudaFree(d_has_created_face_);
  cudaFree(d_new_vertex_originals_);
  cudaFree(d_new_vertex_flags_);
  cudaFree(d_new_vertex_offsets_);
  d_active_ = nullptr;
  d_cur_face_ = nullptr;
  d_local_edge_ = nullptr;
  d_target_face_ = nullptr;
  d_target_vertex_ = nullptr;
  d_opp_local_ = nullptr;
  d_physical_border_ = nullptr;
  d_already_visited_face_ = nullptr;
  d_target_vertex_new_ = nullptr;
  d_will_create_face_ = nullptr;
  d_operations_ = nullptr;
  d_created_faces_ = nullptr;  // EncodeCreatedFaceDevice*
  d_has_created_face_ = nullptr;
  d_new_vertex_originals_ = nullptr;
  d_new_vertex_flags_ = nullptr;
  d_new_vertex_offsets_ = nullptr;
  active_capacity_ = 0;
}

void GpuTopologyRoundContext::release_all() {
  release_active_buffers();
  cudaFree(d_faces_);
  cudaFree(d_opp_);
  cudaFree(d_original_qvertices_);
  cudaFree(d_visited_face_);
  cudaFree(d_visited_vertex_);
  cudaFree(d_original_to_decoded_);
  cudaFree(d_decoded_qvertices_);
  cudaFree(d_face_creator_id_);
  cudaFree(d_face_creator_count_);
  cudaFree(d_face_round_stamp_);
  cudaFree(d_created_face_round_stamp_);
  cudaFree(d_created_this_round_);
  cudaFree(d_vertex_creator_id_);
  cudaFree(d_vertex_round_stamp_);
  cudaFree(d_effective_vertex_creator_);
  cudaFree(d_effective_round_stamp_);
  cudaFree(d_vertex_ref_count_);
  cudaFree(d_vertex_ref_edge_);
  cudaFree(d_vertex_ref_side_);
  cudaFree(d_candidates_);
  cudaFree(d_candidate_keys_);
  cudaFree(d_candidate_eligible_);
  cudaFree(d_keep_flags_);
  cudaFree(d_compact_offsets_);
  cudaFree(d_created_face_count_);
  cudaFree(d_candidate_count_);
  cudaFree(d_all_operations_);
  if (encode_start_event_ != nullptr) {
    cudaEventDestroy(static_cast<cudaEvent_t>(encode_start_event_));
    encode_start_event_ = nullptr;
  }
  if (encode_stop_event_ != nullptr) {
    cudaEventDestroy(static_cast<cudaEvent_t>(encode_stop_event_));
    encode_stop_event_ = nullptr;
  }
  d_faces_ = nullptr;
  d_opp_ = nullptr;
  d_original_qvertices_ = nullptr;
  d_visited_face_ = nullptr;
  d_visited_vertex_ = nullptr;
  d_original_to_decoded_ = nullptr;
  d_decoded_qvertices_ = nullptr;
  d_face_creator_id_ = nullptr;
  d_face_creator_count_ = nullptr;
  d_face_round_stamp_ = nullptr;
  d_created_face_round_stamp_ = nullptr;
  d_created_this_round_ = nullptr;
  d_vertex_creator_id_ = nullptr;
  d_vertex_round_stamp_ = nullptr;
  d_effective_vertex_creator_ = nullptr;
  d_effective_round_stamp_ = nullptr;
  d_vertex_ref_count_ = nullptr;
  d_vertex_ref_edge_ = nullptr;
  d_vertex_ref_side_ = nullptr;
  d_candidates_ = nullptr;
  d_candidate_keys_ = nullptr;
  d_candidate_eligible_ = nullptr;
  d_keep_flags_ = nullptr;
  d_compact_offsets_ = nullptr;
  d_created_face_count_ = nullptr;
  d_candidate_count_ = nullptr;
  d_all_operations_ = nullptr;
  candidate_capacity_ = 0;
  decoded_capacity_ = 0;
  operations_capacity_ = 0;
  operation_cursor_ = 0;
  total_round_ms_ = 0.f;
}

void GpuTopologyRoundContext::ensure_operations_capacity(int operation_count) {
  if (operation_count <= operations_capacity_) {
    return;
  }
  int new_capacity = operations_capacity_ > 0 ? operations_capacity_ : 1;
  while (new_capacity < operation_count) {
    new_capacity *= 2;
  }
  GpuOperationDisk* new_buf = nullptr;
  CHECK_CUDA(cudaMalloc(&new_buf, static_cast<std::size_t>(new_capacity) * sizeof(GpuOperationDisk)));
  if (d_all_operations_ != nullptr && operation_cursor_ > 0) {
    CHECK_CUDA(cudaMemcpy(new_buf, d_all_operations_,
                          static_cast<std::size_t>(operation_cursor_) * sizeof(GpuOperationDisk),
                          cudaMemcpyDeviceToDevice));
    cudaFree(d_all_operations_);
  }
  d_all_operations_ = new_buf;
  operations_capacity_ = new_capacity;
}

void GpuTopologyRoundContext::upload_state(
    const std::vector<unsigned char>& visited_face,
    const std::vector<unsigned char>& visited_vertex,
    const std::vector<int>& original_to_decoded,
    const std::vector<Vec3u>& decoded_qvertices) {
  if (visited_face.size() != static_cast<std::size_t>(face_count_) ||
      visited_vertex.size() != static_cast<std::size_t>(vertex_count_) ||
      original_to_decoded.size() != static_cast<std::size_t>(vertex_count_)) {
    throw std::runtime_error("GpuTopologyRoundContext upload_state size mismatch");
  }
  ensure_decoded_capacity(decoded_qvertices.size() > 0 ? decoded_qvertices.size() : 1);
  if (face_count_ > 0) {
    CHECK_CUDA(cudaMemcpy(d_visited_face_, visited_face.data(),
                          visited_face.size() * sizeof(unsigned char), cudaMemcpyHostToDevice));
  }
  if (vertex_count_ > 0) {
    CHECK_CUDA(cudaMemcpy(d_visited_vertex_, visited_vertex.data(),
                          visited_vertex.size() * sizeof(unsigned char), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_original_to_decoded_, original_to_decoded.data(),
                          original_to_decoded.size() * sizeof(int), cudaMemcpyHostToDevice));
  }
  if (!decoded_qvertices.empty()) {
    CHECK_CUDA(cudaMemcpy(d_decoded_qvertices_, decoded_qvertices.data(),
                          decoded_qvertices.size() * sizeof(Vec3u), cudaMemcpyHostToDevice));
  }
}

void GpuTopologyRoundContext::upload_active(const GpuActiveState* active, int active_count) {
  if (active_count <= 0) {
    return;
  }
  const std::size_t needed_active = static_cast<std::size_t>(active_count);
  const std::size_t max_active =
      face_count_ > 0 ? static_cast<std::size_t>(face_count_) * 2 : needed_active;
  ensure_active_capacity(needed_active > max_active ? needed_active : max_active);
  CHECK_CUDA(cudaMemcpy(d_active_, active, static_cast<std::size_t>(active_count) * sizeof(GpuActiveState),
                        cudaMemcpyHostToDevice));
}

void GpuTopologyRoundContext::order_active_border_device(int active_count) {
  if (active_count < 2) {
    return;
  }
  if (host_order_scratch_.size() < static_cast<std::size_t>(active_count)) {
    host_order_scratch_.resize(static_cast<std::size_t>(active_count));
  }
  CHECK_CUDA(cudaMemcpy(host_order_scratch_.data(), d_active_,
                        static_cast<std::size_t>(active_count) * sizeof(GpuActiveState),
                        cudaMemcpyDeviceToHost));
  host_order_scratch_.resize(static_cast<std::size_t>(active_count));
  host_order_scratch_ = order_active_border_host(host_order_scratch_);
  CHECK_CUDA(cudaMemcpy(d_active_, host_order_scratch_.data(),
                        host_order_scratch_.size() * sizeof(GpuActiveState),
                        cudaMemcpyHostToDevice));
}

void GpuTopologyRoundContext::download_state(std::vector<unsigned char>& visited_face,
                                             std::vector<unsigned char>& visited_vertex,
                                             std::vector<int>& original_to_decoded,
                                             std::vector<Vec3u>& decoded_qvertices) {
  if (face_count_ > 0) {
    visited_face.resize(static_cast<std::size_t>(face_count_));
    CHECK_CUDA(cudaMemcpy(visited_face.data(), d_visited_face_,
                          static_cast<std::size_t>(face_count_) * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));
  }
  if (vertex_count_ > 0) {
    visited_vertex.resize(static_cast<std::size_t>(vertex_count_));
    original_to_decoded.resize(static_cast<std::size_t>(vertex_count_));
    CHECK_CUDA(cudaMemcpy(visited_vertex.data(), d_visited_vertex_,
                          static_cast<std::size_t>(vertex_count_) * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(original_to_decoded.data(), d_original_to_decoded_,
                          static_cast<std::size_t>(vertex_count_) * sizeof(int),
                          cudaMemcpyDeviceToHost));
  }
  int decoded_count = 0;
  for (int decoded : original_to_decoded) {
    if (decoded >= 0) {
      decoded_count = std::max(decoded_count, decoded + 1);
    }
  }
  if (decoded_count > 0) {
    decoded_qvertices.resize(static_cast<std::size_t>(decoded_count));
    CHECK_CUDA(cudaMemcpy(decoded_qvertices.data(), d_decoded_qvertices_,
                          static_cast<std::size_t>(decoded_count) * sizeof(Vec3u),
                          cudaMemcpyDeviceToHost));
  } else {
    decoded_qvertices.clear();
  }
}

void GpuTopologyRoundContext::begin_encode_stream() {
  operation_cursor_ = 0;
  round_stamp_ = 0;
  total_round_ms_ = 0.f;
  if (encode_start_event_ == nullptr) {
    cudaEvent_t start{};
    cudaEvent_t stop{};
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    encode_start_event_ = start;
    encode_stop_event_ = stop;
  }
  CHECK_CUDA(cudaEventRecord(static_cast<cudaEvent_t>(encode_start_event_)));
}

GpuRoundInplaceResult GpuTopologyRoundContext::run_round_kernels(int active_count,
                                                                 int decoded_vertex_base,
                                                                 bool append_operations) {
  GpuRoundInplaceResult result;
  if (active_count == 0) {
    return result;
  }

  const std::size_t needed_active = static_cast<std::size_t>(active_count);
  const std::size_t max_active =
      face_count_ > 0 ? static_cast<std::size_t>(face_count_) * 2 : needed_active;
  ensure_active_capacity(needed_active > max_active ? needed_active : max_active);
  ensure_candidate_capacity(needed_active * 2);
  ensure_decoded_capacity(
      static_cast<std::size_t>(decoded_vertex_base) + static_cast<std::size_t>(active_count));

  ++round_stamp_;
  (void)round_stamp_;

  if (face_count_ > 0) {
    fill_int_kernel<<<launch_blocks(face_count_), kDefaultBlockSize>>>(
        d_face_creator_id_, face_count_, std::numeric_limits<int>::max());
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemset(d_face_creator_count_, 0,
                          static_cast<std::size_t>(face_count_) * sizeof(int)));
    CHECK_CUDA(cudaMemset(d_created_this_round_, 0,
                          static_cast<std::size_t>(face_count_) * sizeof(unsigned char)));
  }
  if (vertex_count_ > 0) {
    fill_int_kernel<<<launch_blocks(vertex_count_), kDefaultBlockSize>>>(
        d_vertex_creator_id_, vertex_count_, std::numeric_limits<int>::max());
    CHECK_CUDA(cudaGetLastError());
    fill_int_kernel<<<launch_blocks(vertex_count_), kDefaultBlockSize>>>(
        d_effective_vertex_creator_, vertex_count_, kCreatorUnset);
    CHECK_CUDA(cudaGetLastError());
  }

  int zero = 0;
  CHECK_CUDA(cudaMemcpy(d_created_face_count_, &zero, sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_candidate_count_, &zero, sizeof(int), cudaMemcpyHostToDevice));

  classify_active_states_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      d_active_, active_count, d_faces_, face_count_, d_opp_, d_visited_face_,
      d_visited_vertex_, vertex_count_, d_cur_face_, d_local_edge_, d_target_face_,
      d_target_vertex_, d_opp_local_, d_physical_border_, d_already_visited_face_,
      d_target_vertex_new_, d_face_creator_id_, d_face_creator_count_, d_vertex_creator_id_);
  CHECK_CUDA(cudaGetLastError());

  mark_will_create_and_vertex_creator_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_target_face_, d_target_vertex_, d_physical_border_,
      d_already_visited_face_, d_target_vertex_new_, d_face_creator_id_,
      d_face_creator_count_, d_will_create_face_, d_effective_vertex_creator_);
  CHECK_CUDA(cudaGetLastError());

  mark_new_vertex_flags_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_target_vertex_, d_will_create_face_, d_target_vertex_new_,
      d_effective_vertex_creator_, d_original_to_decoded_, d_new_vertex_flags_);
  CHECK_CUDA(cudaGetLastError());

  thrust::device_ptr<int> flag_ptr(d_new_vertex_flags_);
  thrust::device_ptr<int> offset_ptr(d_new_vertex_offsets_);
  thrust::exclusive_scan(thrust::device, flag_ptr, flag_ptr + active_count, offset_ptr);

  const int new_vertex_count = thrust::reduce(thrust::device, flag_ptr, flag_ptr + active_count, 0,
                                              thrust::plus<int>());
  result.new_vertex_count = new_vertex_count;

  if (decoded_vertex_base + new_vertex_count > decoded_capacity_) {
    throw std::runtime_error("GpuTopologyRoundContext decoded vertex capacity exceeded");
  }

  assign_new_vertices_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_target_vertex_, d_target_vertex_new_, d_will_create_face_,
      d_effective_vertex_creator_, d_new_vertex_flags_, d_new_vertex_offsets_,
      d_original_to_decoded_, d_original_qvertices_, d_decoded_qvertices_, d_visited_vertex_,
      decoded_vertex_base, d_new_vertex_originals_);
  CHECK_CUDA(cudaGetLastError());

  if (vertex_count_ > 0 && d_vertex_ref_count_ != nullptr) {
    clear_vertex_refs_for_active_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
        active_count, d_active_, vertex_count_, d_vertex_ref_count_, d_vertex_ref_edge_,
        d_vertex_ref_side_);
    CHECK_CUDA(cudaGetLastError());
    build_vertex_ref_tables_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
        active_count, d_active_, vertex_count_, d_vertex_ref_count_, d_vertex_ref_edge_,
        d_vertex_ref_side_);
    CHECK_CUDA(cudaGetLastError());
  }

  emit_round_operations_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, 0, d_active_, d_faces_, d_target_face_, d_target_vertex_,
      d_opp_local_, d_physical_border_, d_already_visited_face_, d_target_vertex_new_,
      d_will_create_face_, d_face_creator_id_, d_face_creator_count_,
      d_effective_vertex_creator_, d_original_to_decoded_, d_decoded_qvertices_,
      d_vertex_ref_count_, d_vertex_ref_edge_, d_vertex_ref_side_, d_visited_face_,
      d_created_face_round_stamp_, d_created_this_round_, d_has_created_face_, d_operations_,
      static_cast<EncodeCreatedFaceDevice*>(d_created_faces_), d_created_face_count_);
  CHECK_CUDA(cudaGetLastError());

  build_round_candidates_from_active_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, 0, static_cast<EncodeCreatedFaceDevice*>(d_created_faces_),
      d_has_created_face_, d_faces_, d_opp_, d_created_this_round_, d_active_,
      d_target_face_, d_candidates_, d_candidate_keys_, d_candidate_eligible_, d_candidate_count_);
  CHECK_CUDA(cudaGetLastError());

  int candidate_count = 0;
  CHECK_CUDA(cudaMemcpy(&candidate_count, d_candidate_count_, sizeof(int), cudaMemcpyDeviceToHost));
  int next_count = 0;
  if (candidate_count > 0) {
    thrust::sort_by_key(
        thrust::device,
        thrust::device_ptr<std::uint64_t>(d_candidate_keys_),
        thrust::device_ptr<std::uint64_t>(d_candidate_keys_) + candidate_count,
        thrust::make_zip_iterator(thrust::make_tuple(thrust::device_ptr<GpuActiveState>(d_candidates_),
                                                     thrust::device_ptr<int>(d_candidate_eligible_))));
    mark_unique_candidate_keep_kernel<<<launch_blocks(candidate_count), kDefaultBlockSize>>>(
        candidate_count, d_candidate_keys_, d_candidate_eligible_, d_keep_flags_);
    CHECK_CUDA(cudaGetLastError());

    thrust::device_ptr<int> keep_ptr(d_keep_flags_);
    thrust::device_ptr<int> compact_ptr(d_compact_offsets_);
    thrust::exclusive_scan(thrust::device, keep_ptr, keep_ptr + candidate_count, compact_ptr);

    int last_keep = 0;
    int last_offset = 0;
    CHECK_CUDA(cudaMemcpy(&last_keep, d_keep_flags_ + candidate_count - 1, sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&last_offset, d_compact_offsets_ + candidate_count - 1, sizeof(int),
                          cudaMemcpyDeviceToHost));
    next_count = last_offset + last_keep;

    if (next_count > 0) {
      scatter_active_states_kernel<<<launch_blocks(candidate_count), kDefaultBlockSize>>>(
          d_candidates_, d_keep_flags_, d_compact_offsets_, candidate_count, d_active_);
      CHECK_CUDA(cudaGetLastError());
    }
  }

  result.next_active_count = next_count;

  if (append_operations) {
    ensure_operations_capacity(operation_cursor_ + active_count);
    CHECK_CUDA(cudaMemcpy(d_all_operations_ + operation_cursor_, d_operations_,
                          static_cast<std::size_t>(active_count) * sizeof(GpuOperationDisk),
                          cudaMemcpyDeviceToDevice));
    operation_cursor_ += active_count;
  }

  return result;
}

GpuRoundInplaceResult GpuTopologyRoundContext::advance_round_inplace(int active_count,
                                                                     int decoded_vertex_base) {
  return run_round_kernels(active_count, decoded_vertex_base, true);
}

GpuTopologyEncodeCollect GpuTopologyRoundContext::finish_encode_stream() {
  GpuTopologyEncodeCollect out;
  if (encode_stop_event_ != nullptr && encode_start_event_ != nullptr) {
    CHECK_CUDA(cudaEventRecord(static_cast<cudaEvent_t>(encode_stop_event_)));
    CHECK_CUDA(cudaEventSynchronize(static_cast<cudaEvent_t>(encode_stop_event_)));
    float elapsed = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed, static_cast<cudaEvent_t>(encode_start_event_),
                                    static_cast<cudaEvent_t>(encode_stop_event_)));
    out.total_round_ms = elapsed;
  }

  if (operation_cursor_ > 0) {
    out.operations.resize(static_cast<std::size_t>(operation_cursor_));
    CHECK_CUDA(cudaMemcpy(out.operations.data(), d_all_operations_,
                          static_cast<std::size_t>(operation_cursor_) * sizeof(GpuOperationDisk),
                          cudaMemcpyDeviceToHost));
  }

  if (vertex_count_ > 0) {
    std::vector<int> original_to_decoded(static_cast<std::size_t>(vertex_count_), -1);
    CHECK_CUDA(cudaMemcpy(original_to_decoded.data(), d_original_to_decoded_,
                          static_cast<std::size_t>(vertex_count_) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    int decoded_count = 0;
    for (int decoded : original_to_decoded) {
      if (decoded >= 0) {
        decoded_count = std::max(decoded_count, decoded + 1);
      }
    }
    out.decoded_to_original.assign(static_cast<std::size_t>(decoded_count), -1);
    for (int original = 0; original < vertex_count_; ++original) {
      const int decoded = original_to_decoded[static_cast<std::size_t>(original)];
      if (decoded >= 0) {
        out.decoded_to_original[static_cast<std::size_t>(decoded)] = original;
      }
    }
  }

  return out;
}

GpuTopologyRoundResult GpuTopologyRoundContext::advance_round(
    const std::vector<GpuActiveState>& active,
    int decoded_vertex_base) {
  GpuTopologyRoundResult result;
  const int active_count = static_cast<int>(active.size());
  if (active_count == 0) {
    return result;
  }

  cudaEvent_t start{};
  cudaEvent_t stop{};
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  try {
    upload_active(active.data(), active_count);
    CHECK_CUDA(cudaEventRecord(start));
    GpuRoundInplaceResult round =
        run_round_kernels(active_count, decoded_vertex_base, false);
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&result.milliseconds, start, stop));

    result.operations.resize(static_cast<std::size_t>(active_count));
    CHECK_CUDA(cudaMemcpy(result.operations.data(), d_operations_,
                          static_cast<std::size_t>(active_count) * sizeof(GpuOperationDisk),
                          cudaMemcpyDeviceToHost));

    result.next_active.resize(static_cast<std::size_t>(round.next_active_count));
    if (round.next_active_count > 0) {
      CHECK_CUDA(cudaMemcpy(result.next_active.data(), d_active_,
                            static_cast<std::size_t>(round.next_active_count) *
                                sizeof(GpuActiveState),
                            cudaMemcpyDeviceToHost));
    }

    result.new_vertex_originals.resize(static_cast<std::size_t>(round.new_vertex_count));
    if (round.new_vertex_count > 0) {
      CHECK_CUDA(cudaMemcpy(result.new_vertex_originals.data(), d_new_vertex_originals_,
                            static_cast<std::size_t>(round.new_vertex_count) * sizeof(int),
                            cudaMemcpyDeviceToHost));
    }
  } catch (...) {
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    throw;
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return result;
}

namespace {

__global__ void classify_active_edges_kernel(const int* active_he,
                                             int active_count,
                                             const int* faces,
                                             int face_count,
                                             const int* opp_he,
                                             const unsigned char* visited_face,
                                             const unsigned char* visited_vertex,
                                             int vertex_count,
                                             int* cur_face,
                                             int* local_edge,
                                             int* target_face,
                                             int* target_vertex,
                                             int* opp_local,
                                             int* v_start,
                                             int* v_end,
                                             unsigned char* physical_border,
                                             unsigned char* already_visited_face,
                                             unsigned char* target_vertex_new,
                                             int* face_creator_id,
                                             int* face_creator_count,
                                             int* vertex_creator_id) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  const int he = active_he[tid];
  const int f = he / 3;
  const int e = he % 3;
  cur_face[tid] = f;
  local_edge[tid] = e;
  target_face[tid] = -1;
  target_vertex[tid] = -1;
  opp_local[tid] = -1;
  physical_border[tid] = 0;
  already_visited_face[tid] = 0;
  target_vertex_new[tid] = 0;

  if (f < 0 || f >= face_count) {
    physical_border[tid] = 1;
    return;
  }
  const int a = face_v(faces, f, e);
  const int b = face_v(faces, f, e + 1);
  v_start[tid] = a;
  v_end[tid] = b;
  const int opp = opp_he[he];
  if (opp < 0) {
    physical_border[tid] = 1;
    return;
  }
  const int tf = opp / 3;
  const int oe = opp % 3;
  target_face[tid] = tf;
  opp_local[tid] = oe;
  if (tf < 0 || tf >= face_count || visited_face[tf]) {
    already_visited_face[tid] = 1;
    return;
  }
  int tv = face_v(faces, tf, 0);
  const int t1 = face_v(faces, tf, 1);
  const int t2 = face_v(faces, tf, 2);
  if (tv == a || tv == b) tv = t1;
  if (tv == a || tv == b) tv = t2;
  target_vertex[tid] = tv;
  atomicMin(&face_creator_id[tf], tid);
  atomicAdd(&face_creator_count[tf], 1);
  if (tv >= 0 && tv < vertex_count && !visited_vertex[tv]) {
    target_vertex_new[tid] = 1;
    atomicMin(&vertex_creator_id[tv], tid);
  }
}

}  // namespace

GpuClassifyContext::GpuClassifyContext(const std::vector<Face>& faces,
                                       const std::vector<int>& opp_he,
                                       int vertex_count)
    : face_count_(static_cast<int>(faces.size())),
      vertex_count_(vertex_count) {
  const std::vector<int> flat_faces = flatten_faces(faces);
  try {
    if (!flat_faces.empty()) {
      CHECK_CUDA(cudaMalloc(&d_faces_, flat_faces.size() * sizeof(int)));
      CHECK_CUDA(cudaMemcpy(d_faces_, flat_faces.data(), flat_faces.size() * sizeof(int),
                            cudaMemcpyHostToDevice));
    }
    if (!opp_he.empty()) {
      CHECK_CUDA(cudaMalloc(&d_opp_, opp_he.size() * sizeof(int)));
      CHECK_CUDA(cudaMemcpy(d_opp_, opp_he.data(), opp_he.size() * sizeof(int),
                            cudaMemcpyHostToDevice));
    }
    if (face_count_ > 0) {
      CHECK_CUDA(cudaMalloc(&d_visited_face_, static_cast<std::size_t>(face_count_) *
                                                   sizeof(unsigned char)));
      CHECK_CUDA(cudaMalloc(&d_face_creator_id_, static_cast<std::size_t>(face_count_) *
                                                   sizeof(int)));
      CHECK_CUDA(cudaMalloc(&d_face_creator_count_, static_cast<std::size_t>(face_count_) *
                                                      sizeof(int)));
    }
    if (vertex_count_ > 0) {
      CHECK_CUDA(cudaMalloc(&d_visited_vertex_, static_cast<std::size_t>(vertex_count_) *
                                                     sizeof(unsigned char)));
      CHECK_CUDA(cudaMalloc(&d_vertex_creator_id_, static_cast<std::size_t>(vertex_count_) *
                                                      sizeof(int)));
    }
  } catch (...) {
    release_all();
    throw;
  }
}

GpuClassifyContext::~GpuClassifyContext() {
  release_all();
}

void GpuClassifyContext::release_active_buffers() {
  cudaFree(d_active_);
  cudaFree(d_cur_face_);
  cudaFree(d_local_edge_);
  cudaFree(d_target_face_);
  cudaFree(d_target_vertex_);
  cudaFree(d_opp_local_);
  cudaFree(d_v_start_);
  cudaFree(d_v_end_);
  cudaFree(d_physical_border_);
  cudaFree(d_already_visited_face_);
  cudaFree(d_target_vertex_new_);
  d_active_ = nullptr;
  d_cur_face_ = nullptr;
  d_local_edge_ = nullptr;
  d_target_face_ = nullptr;
  d_target_vertex_ = nullptr;
  d_opp_local_ = nullptr;
  d_v_start_ = nullptr;
  d_v_end_ = nullptr;
  d_physical_border_ = nullptr;
  d_already_visited_face_ = nullptr;
  d_target_vertex_new_ = nullptr;
  active_capacity_ = 0;
}

void GpuClassifyContext::release_all() {
  release_active_buffers();
  cudaFree(d_faces_);
  cudaFree(d_opp_);
  cudaFree(d_visited_face_);
  cudaFree(d_visited_vertex_);
  cudaFree(d_face_creator_id_);
  cudaFree(d_face_creator_count_);
  cudaFree(d_vertex_creator_id_);
  d_faces_ = nullptr;
  d_opp_ = nullptr;
  d_visited_face_ = nullptr;
  d_visited_vertex_ = nullptr;
  d_face_creator_id_ = nullptr;
  d_face_creator_count_ = nullptr;
  d_vertex_creator_id_ = nullptr;
}

void GpuClassifyContext::ensure_active_capacity(std::size_t active_count) {
  if (active_count <= static_cast<std::size_t>(active_capacity_)) {
    return;
  }
  release_active_buffers();
  active_capacity_ = static_cast<int>(active_count);
  try {
    CHECK_CUDA(cudaMalloc(&d_active_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_cur_face_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_local_edge_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_target_face_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_target_vertex_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_opp_local_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_v_start_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_v_end_, active_count * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_physical_border_, active_count * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc(&d_already_visited_face_, active_count * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc(&d_target_vertex_new_, active_count * sizeof(unsigned char)));
  } catch (...) {
    release_active_buffers();
    throw;
  }
}

GpuRoundClassification GpuClassifyContext::classify(
    const std::vector<int>& active_he,
    const std::vector<unsigned char>& visited_face,
    const std::vector<unsigned char>& visited_vertex) {
  GpuRoundClassification out;
  const int active_count = static_cast<int>(active_he.size());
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
  out.face_creator_id.assign(static_cast<std::size_t>(face_count_),
                             std::numeric_limits<int>::max());
  out.face_creator_count.assign(static_cast<std::size_t>(face_count_), 0);
  out.vertex_creator_id.assign(static_cast<std::size_t>(vertex_count_),
                               std::numeric_limits<int>::max());
  if (active_he.empty()) {
    return out;
  }
  if (visited_face.size() != static_cast<std::size_t>(face_count_) ||
      visited_vertex.size() != static_cast<std::size_t>(vertex_count_)) {
    throw std::runtime_error("GpuClassifyContext visited arrays do not match mesh size");
  }
  ensure_active_capacity(active_he.size());
  cudaEvent_t start{};
  cudaEvent_t stop{};

  try {
    CHECK_CUDA(cudaMemcpy(d_active_, active_he.data(), active_he.size() * sizeof(int),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_visited_face_, visited_face.data(),
                          visited_face.size() * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_visited_vertex_, visited_vertex.data(),
                          visited_vertex.size() * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));
    if (face_count_ > 0) {
      const int blocks = (face_count_ + kDefaultBlockSize - 1) / kDefaultBlockSize;
      fill_int_kernel<<<blocks, kDefaultBlockSize>>>(d_face_creator_id_, face_count_,
                                                     std::numeric_limits<int>::max());
      CHECK_CUDA(cudaGetLastError());
      CHECK_CUDA(cudaMemset(d_face_creator_count_, 0,
                            static_cast<std::size_t>(face_count_) * sizeof(int)));
    }
    if (vertex_count_ > 0) {
      const int blocks = (vertex_count_ + kDefaultBlockSize - 1) / kDefaultBlockSize;
      fill_int_kernel<<<blocks, kDefaultBlockSize>>>(d_vertex_creator_id_, vertex_count_,
                                                     std::numeric_limits<int>::max());
      CHECK_CUDA(cudaGetLastError());
    }
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    const int blocks = (active_count + kDefaultBlockSize - 1) / kDefaultBlockSize;
    classify_active_edges_kernel<<<blocks, kDefaultBlockSize>>>(
        d_active_, active_count, d_faces_, face_count_, d_opp_, d_visited_face_,
        d_visited_vertex_, vertex_count_, d_cur_face_, d_local_edge_, d_target_face_,
        d_target_vertex_, d_opp_local_, d_v_start_, d_v_end_, d_physical_border_,
        d_already_visited_face_, d_target_vertex_new_, d_face_creator_id_,
        d_face_creator_count_, d_vertex_creator_id_);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&out.milliseconds, start, stop));

    CHECK_CUDA(cudaMemcpy(out.cur_face.data(), d_cur_face_, active_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.local_edge.data(), d_local_edge_, active_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.target_face.data(), d_target_face_, active_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.target_vertex.data(), d_target_vertex_,
                          active_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.opp_local.data(), d_opp_local_, active_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.v_start.data(), d_v_start_, active_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.v_end.data(), d_v_end_, active_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.physical_border.data(), d_physical_border_,
                          active_he.size() * sizeof(unsigned char), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.already_visited_face.data(), d_already_visited_face_,
                          active_he.size() * sizeof(unsigned char), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.target_vertex_new.data(), d_target_vertex_new_,
                          active_he.size() * sizeof(unsigned char), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.face_creator_id.data(), d_face_creator_id_,
                          static_cast<std::size_t>(face_count_) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.face_creator_count.data(), d_face_creator_count_,
                          static_cast<std::size_t>(face_count_) * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.vertex_creator_id.data(), d_vertex_creator_id_,
                          static_cast<std::size_t>(vertex_count_) * sizeof(int),
                          cudaMemcpyDeviceToHost));
  } catch (...) {
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    throw;
  }

  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  return out;
}

GpuRoundClassification gpu_classify_active_edges(const std::vector<int>& active_he,
                                                 const std::vector<Face>& faces,
                                                 const std::vector<int>& opp_he,
                                                 const std::vector<unsigned char>& visited_face,
                                                 const std::vector<unsigned char>& visited_vertex) {
  GpuClassifyContext context(faces, opp_he, static_cast<int>(visited_vertex.size()));
  return context.classify(active_he, visited_face, visited_vertex);
}

void warmup_cuda_device() {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
    return;
  }
  int* probe = nullptr;
  cudaMalloc(&probe, sizeof(int));
  cudaFree(probe);
}

}  // namespace repro
