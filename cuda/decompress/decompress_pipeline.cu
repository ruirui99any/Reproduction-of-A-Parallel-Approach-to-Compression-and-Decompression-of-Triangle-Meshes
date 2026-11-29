#include "gpu/device_arrays.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include "connectivity/opcodes.h"
#include "gpu/cuda_common.h"

namespace repro {
namespace {

constexpr int kOpBorder = static_cast<int>(OpCode::Border);
constexpr int kOpNewVertex = static_cast<int>(OpCode::NewVertex);
constexpr int kOpDeltaNewVertex = static_cast<int>(OpCode::DeltaNewVertex);
constexpr int kOpConnect = static_cast<int>(OpCode::Connect);
constexpr int kOpConnectNext = static_cast<int>(OpCode::ConnectNext);

__device__ int face_v(const int* faces, int face_id, int local) {
  return faces[3 * face_id + (local % 3)];
}

__device__ std::uint64_t undirected_key(int a, int b) {
  const int lo = a < b ? a : b;
  const int hi = a < b ? b : a;
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo)) << 32U) |
         static_cast<std::uint32_t>(hi);
}

std::uint64_t undirected_key_host(int a, int b) {
  const int lo = a < b ? a : b;
  const int hi = a < b ? b : a;
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo)) << 32U) |
         static_cast<std::uint32_t>(hi);
}

__device__ Vec3i to_vec3i_device(Vec3u q) {
  return Vec3i{static_cast<int>(q.x), static_cast<int>(q.y), static_cast<int>(q.z)};
}

__device__ Vec3u add_residual_device(const Vec3i& predicted, const Vec3i& residual) {
  return Vec3u{static_cast<unsigned int>(predicted.x + residual.x),
               static_cast<unsigned int>(predicted.y + residual.y),
               static_cast<unsigned int>(predicted.z + residual.z)};
}

__device__ Vec3i predict_quantized_device(const Vec3u* qvertices,
                                          int decoded_start,
                                          int decoded_end,
                                          int decoded_prev) {
  const Vec3i a = to_vec3i_device(qvertices[decoded_start]);
  const Vec3i b = to_vec3i_device(qvertices[decoded_end]);
  const Vec3i c = to_vec3i_device(qvertices[decoded_prev]);
  return Vec3i{a.x + b.x - c.x, a.y + b.y - c.y, a.z + b.z - c.z};
}

__device__ int unzigzag_signed_delta_device(int value) {
  return (value & 1) ? -((value + 1) / 2) : value / 2;
}

__device__ int signed_shortest_active_delta_device(int active_count, int from, int to) {
  if (active_count <= 0) {
    return 0;
  }
  const int forward = (to + active_count - from) % active_count;
  const int backward = (from + active_count - to) % active_count;
  return forward <= backward ? forward : -backward;
}

__device__ int resolve_active_vertex_delta_signed_device(const GpuActiveState* active,
                                                         int active_count,
                                                         int edge_index,
                                                         int delta) {
  if (delta < 0 || active_count <= 0) {
    return -1;
  }
  const int signed_edge_delta = unzigzag_signed_delta_device(delta / 2);
  const int side = delta & 1;
  int idx = edge_index + signed_edge_delta;
  idx %= active_count;
  if (idx < 0) {
    idx += active_count;
  }
  const GpuActiveState& edge = active[idx];
  return side ? edge.decoded_end : edge.decoded_start;
}

__device__ int resolve_active_vertex_delta_legacy_device(const GpuActiveState* active,
                                                         int active_count,
                                                         int edge_index,
                                                         int delta) {
  if (delta < 0 || active_count <= 0) {
    return -1;
  }
  const int idx = (edge_index + (delta >> 1)) % active_count;
  return (delta & 1) ? active[idx].decoded_end : active[idx].decoded_start;
}

__device__ int resolve_creator_delta_signed_device(int active_count,
                                                   int edge_index,
                                                   int delta) {
  if (active_count <= 0 || delta < 0) {
    return -1;
  }
  const int signed_delta = unzigzag_signed_delta_device(delta);
  int idx = edge_index + signed_delta;
  idx %= active_count;
  if (idx < 0) {
    idx += active_count;
  }
  return idx;
}

__device__ int resolve_creator_delta_legacy_device(int active_count,
                                                   int edge_index,
                                                   int delta) {
  if (active_count <= 0 || delta < 0) {
    return -1;
  }
  return (edge_index + delta) % active_count;
}

__device__ bool creates_triangle_device(int code) {
  return code == kOpNewVertex || code == kOpDeltaNewVertex || code == kOpConnect ||
         code == kOpConnectNext;
}

bool creates_triangle_host(int code) {
  return code == kOpNewVertex || code == kOpDeltaNewVertex || code == kOpConnect ||
         code == kOpConnectNext;
}

__device__ void link_halfedges_device(int a, int b, bool same_direction, int* opp_he,
                                      unsigned char* opp_same) {
  if (a < 0 || b < 0) {
    return;
  }
  opp_he[a] = b;
  opp_he[b] = a;
  const unsigned char same = same_direction ? 1 : 0;
  opp_same[a] = same;
  opp_same[b] = same;
}

__global__ void decode_compact_new_vertices_kernel(int active_count,
                                                   const GpuOperationDisk* ops,
                                                   int* round_created_vertex,
                                                   int* new_vertex_flags,
                                                   int* new_vertex_offsets) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  const bool is_new = static_cast<int>(ops[tid].code) == kOpNewVertex;
  new_vertex_flags[tid] = is_new ? 1 : 0;
  if (!is_new) {
    round_created_vertex[tid] = -1;
  }
}

__global__ void decode_assign_new_vertex_ids_kernel(int active_count,
                                                    const int* new_vertex_flags,
                                                    const int* new_vertex_offsets,
                                                    int* round_created_vertex,
                                                    int vertex_base) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count || !new_vertex_flags[tid]) {
    return;
  }
  round_created_vertex[tid] = vertex_base + new_vertex_offsets[tid];
}

__global__ void decode_write_new_vertices_kernel(int active_count,
                                                 const GpuOperationDisk* ops,
                                                 const GpuActiveState* active,
                                                 const int* round_created_vertex,
                                                 Vec3u* qvertices) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count || static_cast<int>(ops[tid].code) != kOpNewVertex) {
    return;
  }
  const int new_id = round_created_vertex[tid];
  if (new_id < 0) {
    return;
  }
  const GpuActiveState& edge = active[tid];
  const Vec3i predicted = predict_quantized_device(qvertices, edge.decoded_start,
                                                   edge.decoded_end, edge.decoded_prev);
  qvertices[new_id] = add_residual_device(predicted, ops[tid].residual);
}

__global__ void decode_create_faces_kernel(int active_count,
                                           const GpuOperationDisk* ops,
                                           const GpuActiveState* active,
                                           const int* round_created_vertex,
                                           bool signed_topology_delta,
                                           int* faces,
                                           int* opp_he,
                                           unsigned char* opp_same,
                                           int round_first_face,
                                           int* face_count_out,
                                           CreatedFaceDevice* created_faces,
                                           unsigned char* has_created_face) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count) {
    return;
  }
  has_created_face[tid] = 0;
  const GpuOperationDisk op = ops[tid];
  const int code = static_cast<int>(op.code);
  if (!creates_triangle_device(code)) {
    return;
  }

  int target = -1;
  if (code == kOpNewVertex) {
    target = round_created_vertex[tid];
  } else if (code == kOpDeltaNewVertex) {
    const int creator = signed_topology_delta
                            ? resolve_creator_delta_signed_device(active_count, tid, op.delta)
                            : resolve_creator_delta_legacy_device(active_count, tid, op.delta);
    if (creator < 0 || creator >= active_count) {
      return;
    }
    target = round_created_vertex[creator];
  } else {
    target = signed_topology_delta
                 ? resolve_active_vertex_delta_signed_device(active, active_count, tid, op.delta)
                 : resolve_active_vertex_delta_legacy_device(active, active_count, tid, op.delta);
  }
  if (target < 0) {
    return;
  }

  const int new_face = atomicAdd(face_count_out, 1);
  const GpuActiveState& edge = active[tid];
  const bool flip = op.flip != 0;
  if (flip) {
    faces[3 * new_face + 0] = edge.decoded_end;
    faces[3 * new_face + 1] = target;
    faces[3 * new_face + 2] = edge.decoded_start;
  } else {
    faces[3 * new_face + 0] = edge.decoded_start;
    faces[3 * new_face + 1] = target;
    faces[3 * new_face + 2] = edge.decoded_end;
  }

  const int base_he = 3 * new_face + 2;
  link_halfedges_device(edge.he, base_he, !flip, opp_he, opp_same);

  CreatedFaceDevice created{};
  created.edge_index = tid;
  created.target_face = new_face;
  created.opp_local = 2;
  created.face_creator_count = 1;
  created.decoded_target = target;
  created.code = code;
  created.flip = flip ? 1 : 0;
  created.active_decoded_start = edge.decoded_start;
  created.active_decoded_end = edge.decoded_end;
  created.active_decoded_prev = edge.decoded_prev;
  created_faces[tid] = created;
  has_created_face[tid] = 1;
  (void)round_first_face;
}

__global__ void decode_build_candidates_kernel(int active_count,
                                               const CreatedFaceDevice* created_faces,
                                               const unsigned char* has_created_face,
                                               const GpuOperationDisk* ops,
                                               const std::uint64_t* noncreating_keys,
                                               int noncreating_count,
                                               GpuActiveState* candidates,
                                               std::uint64_t* candidate_keys,
                                               int* candidate_count) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= active_count || !has_created_face[tid]) {
    return;
  }
  const CreatedFaceDevice created = created_faces[tid];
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

  auto should_skip_connect_next = [&](const GpuActiveState& candidate, int code) {
    if (code != kOpConnectNext) {
      return false;
    }
    const std::uint64_t key = undirected_key(candidate.decoded_start, candidate.decoded_end);
    for (int i = 0; i < noncreating_count; ++i) {
      if (noncreating_keys[i] == key) {
        return true;
      }
    }
    return false;
  };

  auto queue_one = [&](const GpuActiveState& candidate) {
    const int slot = atomicAdd(candidate_count, 1);
    candidates[slot] = candidate;
    candidate_keys[slot] = undirected_key(candidate.decoded_start, candidate.decoded_end);
  };

  if (!should_skip_connect_next(c1, created.code)) {
    queue_one(c1);
  }
  if (!should_skip_connect_next(c2, created.code)) {
    queue_one(c2);
  }
  (void)ops;
}

__global__ void mark_unique_candidate_keep_kernel(int candidate_count,
                                                 const std::uint64_t* candidate_keys,
                                                 int* keep_flags) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= candidate_count) {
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
    std::sort(item.second.begin(), item.second.end(), by_decoded_edge);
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

bool decompress_pipeline_available() {
  int device_count = 0;
  return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
}

bool strict_gpu_decompress_pipeline_available() {
  return decompress_pipeline_available();
}

GpuTopologyDecodeContext::GpuTopologyDecodeContext(int max_vertices, int max_faces)
    : max_vertices_(max_vertices), max_faces_(max_faces) {
  if (max_vertices_ <= 0 || max_faces_ <= 0) {
    throw std::runtime_error("invalid GPU decode capacity");
  }
  CHECK_CUDA(cudaMalloc(&d_faces_, static_cast<std::size_t>(max_faces_) * 3 * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_opp_he_, static_cast<std::size_t>(max_faces_) * 3 * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_opp_same_, static_cast<std::size_t>(max_faces_) * 3 * sizeof(unsigned char)));
  CHECK_CUDA(cudaMalloc(&d_qvertices_, static_cast<std::size_t>(max_vertices_) * sizeof(Vec3u)));
  CHECK_CUDA(cudaMemset(d_opp_he_, 0xff, static_cast<std::size_t>(max_faces_) * 3 * sizeof(int)));
  CHECK_CUDA(cudaMemset(d_opp_same_, 0, static_cast<std::size_t>(max_faces_) * 3 * sizeof(unsigned char)));
  CHECK_CUDA(cudaMalloc(&d_face_count_device_, sizeof(int)));
  CHECK_CUDA(cudaMemcpy(d_face_count_device_, &face_count_, sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(&start_event_)));
  CHECK_CUDA(cudaEventCreate(reinterpret_cast<cudaEvent_t*>(&stop_event_)));
}

GpuTopologyDecodeContext::~GpuTopologyDecodeContext() {
  if (start_event_ != nullptr) {
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(start_event_));
  }
  if (stop_event_ != nullptr) {
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(stop_event_));
  }
  cudaFree(d_faces_);
  cudaFree(d_opp_he_);
  cudaFree(d_opp_same_);
  cudaFree(d_qvertices_);
  cudaFree(d_active_);
  cudaFree(d_operations_);
  cudaFree(d_round_created_vertex_);
  cudaFree(d_created_faces_);
  cudaFree(d_has_created_face_);
  cudaFree(d_candidates_);
  cudaFree(d_candidate_keys_);
  cudaFree(d_candidate_eligible_);
  cudaFree(d_keep_flags_);
  cudaFree(d_compact_offsets_);
  cudaFree(d_candidate_count_);
  cudaFree(d_new_vertex_flags_);
  cudaFree(d_new_vertex_offsets_);
  cudaFree(d_face_count_device_);
}

void GpuTopologyDecodeContext::ensure_active_capacity(int active_count) {
  if (active_count <= active_capacity_) {
    return;
  }
  const int new_cap =
      std::max(active_count, active_capacity_ > 0 ? active_capacity_ * 2 : active_count);

  GpuActiveState* new_active = nullptr;
  CHECK_CUDA(cudaMalloc(&new_active, static_cast<std::size_t>(new_cap) * sizeof(GpuActiveState)));
  if (d_active_ != nullptr && active_count_ > 0) {
    CHECK_CUDA(cudaMemcpy(new_active, d_active_,
                          static_cast<std::size_t>(active_count_) * sizeof(GpuActiveState),
                          cudaMemcpyDeviceToDevice));
    cudaFree(d_active_);
  }
  d_active_ = new_active;

  cudaFree(d_operations_);
  cudaFree(d_round_created_vertex_);
  cudaFree(d_created_faces_);
  cudaFree(d_has_created_face_);
  cudaFree(d_new_vertex_flags_);
  cudaFree(d_new_vertex_offsets_);
  CHECK_CUDA(cudaMalloc(&d_operations_, static_cast<std::size_t>(new_cap) * sizeof(GpuOperationDisk)));
  CHECK_CUDA(cudaMalloc(&d_round_created_vertex_, static_cast<std::size_t>(new_cap) * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_created_faces_, static_cast<std::size_t>(new_cap) * sizeof(CreatedFaceDevice)));
  CHECK_CUDA(cudaMalloc(&d_has_created_face_, static_cast<std::size_t>(new_cap) * sizeof(unsigned char)));
  CHECK_CUDA(cudaMalloc(&d_new_vertex_flags_, static_cast<std::size_t>(new_cap) * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_new_vertex_offsets_, static_cast<std::size_t>(new_cap) * sizeof(int)));
  active_capacity_ = new_cap;
}

void GpuTopologyDecodeContext::ensure_candidate_capacity(int candidate_count) {
  if (candidate_count <= candidate_capacity_) {
    return;
  }
  const int new_cap =
      std::max(candidate_count, candidate_capacity_ > 0 ? candidate_capacity_ * 2 : candidate_count);
  cudaFree(d_candidates_);
  cudaFree(d_candidate_keys_);
  cudaFree(d_candidate_eligible_);
  cudaFree(d_keep_flags_);
  cudaFree(d_compact_offsets_);
  cudaFree(d_candidate_count_);
  CHECK_CUDA(cudaMalloc(&d_candidates_, static_cast<std::size_t>(new_cap) * sizeof(GpuActiveState)));
  CHECK_CUDA(cudaMalloc(&d_candidate_keys_, static_cast<std::size_t>(new_cap) * sizeof(std::uint64_t)));
  CHECK_CUDA(cudaMalloc(&d_candidate_eligible_, static_cast<std::size_t>(new_cap) * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_keep_flags_, static_cast<std::size_t>(new_cap) * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_compact_offsets_, static_cast<std::size_t>(new_cap) * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&d_candidate_count_, sizeof(int)));
  candidate_capacity_ = new_cap;
}

void GpuTopologyDecodeContext::append_seed_face(const Vec3u& q0, const Vec3i& d1, const Vec3i& d2) {
  if (vertex_count_ + 3 > max_vertices_ || face_count_ + 1 > max_faces_) {
    throw std::runtime_error("GPU decode capacity exceeded while appending seed");
  }
  const Vec3u q1{static_cast<unsigned int>(static_cast<int>(q0.x) + d1.x),
                 static_cast<unsigned int>(static_cast<int>(q0.y) + d1.y),
                 static_cast<unsigned int>(static_cast<int>(q0.z) + d1.z)};
  const Vec3u q2{static_cast<unsigned int>(static_cast<int>(q0.x) + d2.x),
                 static_cast<unsigned int>(static_cast<int>(q0.y) + d2.y),
                 static_cast<unsigned int>(static_cast<int>(q0.z) + d2.z)};
  const int d0 = vertex_count_;
  const int d1id = d0 + 1;
  const int d2id = d0 + 2;
  const Vec3u host_q[3] = {q0, q1, q2};
  CHECK_CUDA(cudaMemcpy(d_qvertices_ + d0, host_q, 3 * sizeof(Vec3u), cudaMemcpyHostToDevice));
  const int face[3] = {d0, d1id, d2id};
  CHECK_CUDA(cudaMemcpy(d_faces_ + face_count_ * 3, face, 3 * sizeof(int), cudaMemcpyHostToDevice));

  ensure_active_capacity(active_count_ + 3);
  GpuActiveState edges[3];
  edges[0] = GpuActiveState{face_count_ * 3 + 0, -1, -1, -1, d0, d1id, d2id};
  edges[1] = GpuActiveState{face_count_ * 3 + 1, -1, -1, -1, d1id, d2id, d0};
  edges[2] = GpuActiveState{face_count_ * 3 + 2, -1, -1, -1, d2id, d0, d1id};
  CHECK_CUDA(cudaMemcpy(d_active_ + active_count_, edges, 3 * sizeof(GpuActiveState),
                        cudaMemcpyHostToDevice));
  vertex_count_ += 3;
  face_count_ += 1;
  active_count_ += 3;
}

void GpuTopologyDecodeContext::order_active_border() {
  if (active_count_ <= 1) {
    return;
  }
  host_active_scratch_.resize(static_cast<std::size_t>(active_count_));
  CHECK_CUDA(cudaMemcpy(host_active_scratch_.data(), d_active_,
                        static_cast<std::size_t>(active_count_) * sizeof(GpuActiveState),
                        cudaMemcpyDeviceToHost));
  host_active_scratch_ = order_active_border_host(host_active_scratch_);
  CHECK_CUDA(cudaMemcpy(d_active_, host_active_scratch_.data(),
                        static_cast<std::size_t>(active_count_) * sizeof(GpuActiveState),
                        cudaMemcpyHostToDevice));
}

bool GpuTopologyDecodeContext::advance_round(const GpuOperationDisk* ops,
                                             int active_count,
                                             bool signed_topology_delta) {
  if (active_count <= 0 || ops == nullptr) {
    active_count_ = 0;
    return true;
  }
  if (total_replay_ms_ == 0.f) {
    CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(start_event_)));
  }

  ensure_active_capacity(active_count);
  ensure_candidate_capacity(active_count * 2 + 1);
  CHECK_CUDA(cudaMemcpy(d_operations_, ops, static_cast<std::size_t>(active_count) * sizeof(GpuOperationDisk),
                        cudaMemcpyHostToDevice));

  decode_compact_new_vertices_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_operations_, d_round_created_vertex_, d_new_vertex_flags_,
      d_new_vertex_offsets_);
  CHECK_CUDA(cudaGetLastError());

  thrust::device_ptr<int> flag_ptr(d_new_vertex_flags_);
  thrust::device_ptr<int> offset_ptr(d_new_vertex_offsets_);
  thrust::exclusive_scan(thrust::device, flag_ptr, flag_ptr + active_count, offset_ptr);
  const int new_vertex_count =
      thrust::reduce(thrust::device, flag_ptr, flag_ptr + active_count, 0, thrust::plus<int>());
  if (vertex_count_ + new_vertex_count > max_vertices_) {
    return false;
  }

  const int vertex_base = vertex_count_;
  decode_assign_new_vertex_ids_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_new_vertex_flags_, d_new_vertex_offsets_, d_round_created_vertex_, vertex_base);
  decode_write_new_vertices_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_operations_, d_active_, d_round_created_vertex_, d_qvertices_);
  CHECK_CUDA(cudaGetLastError());
  vertex_count_ += new_vertex_count;

  const int round_first_face = face_count_;
  CHECK_CUDA(cudaMemcpy(d_face_count_device_, &face_count_, sizeof(int), cudaMemcpyHostToDevice));
  decode_create_faces_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_operations_, d_active_, d_round_created_vertex_, signed_topology_delta, d_faces_,
      d_opp_he_, d_opp_same_, round_first_face, d_face_count_device_, d_created_faces_,
      d_has_created_face_);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaMemcpy(&face_count_, d_face_count_device_, sizeof(int), cudaMemcpyDeviceToHost));
  if (face_count_ > max_faces_) {
    return false;
  }

  int zero = 0;
  CHECK_CUDA(cudaMemcpy(d_candidate_count_, &zero, sizeof(int), cudaMemcpyHostToDevice));

  host_active_scratch_.resize(static_cast<std::size_t>(active_count));
  CHECK_CUDA(cudaMemcpy(host_active_scratch_.data(), d_active_,
                        static_cast<std::size_t>(active_count) * sizeof(GpuActiveState),
                        cudaMemcpyDeviceToHost));
  std::vector<std::uint64_t> noncreating_keys;
  noncreating_keys.reserve(static_cast<std::size_t>(active_count));
  for (int i = 0; i < active_count; ++i) {
    const int code = static_cast<int>(ops[i].code);
    if (!creates_triangle_host(code)) {
      const GpuActiveState& edge = host_active_scratch_[static_cast<std::size_t>(i)];
      noncreating_keys.push_back(undirected_key_host(edge.decoded_start, edge.decoded_end));
    }
  }

  std::uint64_t* d_noncreating = nullptr;
  const int noncreating_count = static_cast<int>(noncreating_keys.size());
  if (noncreating_count > 0) {
    CHECK_CUDA(cudaMalloc(&d_noncreating,
                          static_cast<std::size_t>(noncreating_count) * sizeof(std::uint64_t)));
    CHECK_CUDA(cudaMemcpy(d_noncreating, noncreating_keys.data(),
                          static_cast<std::size_t>(noncreating_count) * sizeof(std::uint64_t),
                          cudaMemcpyHostToDevice));
  }

  decode_build_candidates_kernel<<<launch_blocks(active_count), kDefaultBlockSize>>>(
      active_count, d_created_faces_, d_has_created_face_, d_operations_, d_noncreating,
      noncreating_count, d_candidates_, d_candidate_keys_, d_candidate_count_);
  CHECK_CUDA(cudaGetLastError());
  if (d_noncreating != nullptr) {
    cudaFree(d_noncreating);
  }

  int candidate_count = 0;
  CHECK_CUDA(cudaMemcpy(&candidate_count, d_candidate_count_, sizeof(int), cudaMemcpyDeviceToHost));
  int next_active_count = 0;
  if (candidate_count > 0) {
    if (candidate_count > candidate_capacity_) {
      ensure_candidate_capacity(candidate_count);
    }
    thrust::sort_by_key(
        thrust::device, thrust::device_ptr<std::uint64_t>(d_candidate_keys_),
        thrust::device_ptr<std::uint64_t>(d_candidate_keys_) + candidate_count,
        thrust::device_ptr<GpuActiveState>(d_candidates_));
    mark_unique_candidate_keep_kernel<<<launch_blocks(candidate_count), kDefaultBlockSize>>>(
        candidate_count, d_candidate_keys_, d_keep_flags_);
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
    next_active_count = last_offset + last_keep;

    if (next_active_count > 0) {
      ensure_active_capacity(next_active_count);
      scatter_active_states_kernel<<<launch_blocks(candidate_count), kDefaultBlockSize>>>(
          d_candidates_, d_keep_flags_, d_compact_offsets_, candidate_count, d_active_);
      CHECK_CUDA(cudaGetLastError());
    }
  }

  active_count_ = next_active_count;
  return true;
}

void GpuTopologyDecodeContext::download_mesh(std::vector<Vec3u>& qvertices,
                                             std::vector<Face>& faces) {
  if (stop_event_ != nullptr && start_event_ != nullptr) {
    CHECK_CUDA(cudaEventRecord(reinterpret_cast<cudaEvent_t>(stop_event_)));
    CHECK_CUDA(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(stop_event_)));
    CHECK_CUDA(cudaEventElapsedTime(&total_replay_ms_,
                                    reinterpret_cast<cudaEvent_t>(start_event_),
                                    reinterpret_cast<cudaEvent_t>(stop_event_)));
  }

  qvertices.resize(static_cast<std::size_t>(vertex_count_));
  if (vertex_count_ > 0) {
    CHECK_CUDA(cudaMemcpy(qvertices.data(), d_qvertices_,
                          static_cast<std::size_t>(vertex_count_) * sizeof(Vec3u),
                          cudaMemcpyDeviceToHost));
  }
  faces.resize(static_cast<std::size_t>(face_count_));
  if (face_count_ > 0) {
    std::vector<int> flat(static_cast<std::size_t>(face_count_) * 3);
    CHECK_CUDA(cudaMemcpy(flat.data(), d_faces_, flat.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < face_count_; ++i) {
      faces[static_cast<std::size_t>(i)] =
          Face{{flat[static_cast<std::size_t>(i) * 3 + 0], flat[static_cast<std::size_t>(i) * 3 + 1],
                flat[static_cast<std::size_t>(i) * 3 + 2]}};
    }
  }
}

}  // namespace repro
