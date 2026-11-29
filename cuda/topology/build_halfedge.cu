#include "gpu/device_arrays.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>

#include "gpu/cuda_common.h"
#include "util/timer.h"

namespace repro {
namespace {

__host__ __device__ std::uint64_t directed_key_device(int a, int b) {
  return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(a)) << 32U) |
         static_cast<std::uint32_t>(b);
}

__host__ __device__ std::uint64_t undirected_key_device(int a, int b) {
  return directed_key_device(a < b ? a : b, a < b ? b : a);
}

__device__ int face_vertex_device(const int* faces, int face_id, int local) {
  return faces[3 * face_id + (local % 3)];
}

__device__ int find_undirected_edge_local(const int* faces, int face_id, int a, int b) {
  for (int e = 0; e < 3; ++e) {
    const int s = face_vertex_device(faces, face_id, e);
    const int t = face_vertex_device(faces, face_id, e + 1);
    if ((s == a && t == b) || (s == b && t == a)) {
      return e;
    }
  }
  return -1;
}

__global__ void validate_opp_kernel(const int* opp_he,
                                    int n,
                                    int* boundary_count,
                                    int* invalid_count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  const int opp = opp_he[i];
  if (opp < 0) {
    atomicAdd(boundary_count, 1);
    return;
  }
  if (opp >= n || opp_he[opp] != i) {
    atomicAdd(invalid_count, 1);
  }
}

__global__ void pair_sorted_halfedges_kernel(const std::uint64_t* keys,
                                             const int* starts,
                                             const int* ends,
                                             const int* halfedges,
                                             int n,
                                             int* opp_he,
                                             unsigned char* same_direction) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  if (i > 0 && keys[i - 1] == keys[i]) {
    return;
  }
  int j = i + 1;
  while (j < n && keys[j] == keys[i]) {
    ++j;
  }
  if (j - i != 2) {
    return;
  }
  const int he0 = halfedges[i];
  const int he1 = halfedges[i + 1];
  opp_he[he0] = he1;
  opp_he[he1] = he0;
  const unsigned char same =
      (starts[i] == starts[i + 1] && ends[i] == ends[i + 1]) ? 1 : 0;
  same_direction[he0] = same;
  same_direction[he1] = same;
}

__global__ void record_local_round_vertex_faces_kernel(const int* round_faces,
                                                       int face_count,
                                                       int vertex_count,
                                                       int* vertex_min_face,
                                                       int* vertex_max_face) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= face_count * 3) {
    return;
  }
  const int local_face = tid / 3;
  const int local = tid % 3;
  const int vertex = face_vertex_device(round_faces, local_face, local);
  if (vertex < 0 || vertex >= vertex_count) {
    return;
  }
  atomicMin(&vertex_min_face[vertex], local_face);
  atomicMax(&vertex_max_face[vertex], local_face);
}

__global__ void link_local_round_halfedges_kernel(const int* round_faces,
                                                  int first_face,
                                                  int face_count,
                                                  int vertex_count,
                                                  const int* vertex_min_face,
                                                  const int* vertex_max_face,
                                                  int* round_opp_he,
                                                  unsigned char* round_same_direction) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= face_count * 3) {
    return;
  }
  const int local_face = tid / 3;
  const int local = tid % 3;
  const int local_he = 3 * local_face + local;
  if (round_opp_he[local_he] >= 0) {
    return;
  }

  const int a = face_vertex_device(round_faces, local_face, local);
  const int b = face_vertex_device(round_faces, local_face, local + 1);
  if (a < 0 || a >= vertex_count || b < 0 || b >= vertex_count) {
    return;
  }

  const int candidates[4] = {
      vertex_min_face[a],
      vertex_max_face[a],
      vertex_min_face[b],
      vertex_max_face[b],
  };
  for (int i = 0; i < 4; ++i) {
    const int other_local_face = candidates[i];
    if (other_local_face < 0 || other_local_face >= face_count ||
        other_local_face == local_face) {
      continue;
    }
    const int other_local = find_undirected_edge_local(
        round_faces, other_local_face, a, b);
    if (other_local < 0) {
      continue;
    }
    const int other_local_he = 3 * other_local_face + other_local;
    const int global_he = 3 * (first_face + local_face) + local;
    const int other_global_he = 3 * (first_face + other_local_face) + other_local;
    const int other_a = face_vertex_device(round_faces, other_local_face, other_local);
    const int other_b = face_vertex_device(round_faces, other_local_face, other_local + 1);
    const unsigned char same = (other_a == a && other_b == b) ? 1 : 0;
    round_opp_he[local_he] = other_global_he;
    round_opp_he[other_local_he] = global_he;
    round_same_direction[local_he] = same;
    round_same_direction[other_local_he] = same;
    return;
  }
}

}  // namespace

void cpu_link_round_halfedges_by_vertices(const std::vector<Face>& faces,
                                          int first_face,
                                          int face_count,
                                          std::vector<int>& opp_he,
                                          std::vector<unsigned char>& opp_same_direction) {
  if (face_count <= 0) {
    return;
  }
  if (first_face < 0 || face_count < 0 ||
      first_face + face_count > static_cast<int>(faces.size())) {
    throw std::runtime_error("invalid decoded face range for round half-edge linking");
  }
  const std::size_t halfedge_count = faces.size() * 3;
  if (opp_he.size() < halfedge_count) {
    opp_he.resize(halfedge_count, -1);
  }
  if (opp_same_direction.size() < halfedge_count) {
    opp_same_direction.resize(halfedge_count, 0);
  }

  struct PendingEdge {
    int he = -1;
    int a = -1;
    int b = -1;
  };
  std::unordered_map<std::uint64_t, PendingEdge> pending;
  pending.reserve(static_cast<std::size_t>(face_count) * 3 + 1);

  for (int local_face = 0; local_face < face_count; ++local_face) {
    const int global_face = first_face + local_face;
    const Face& face = faces[static_cast<std::size_t>(global_face)];
    for (int local = 0; local < 3; ++local) {
      const int global_he = 3 * global_face + local;
      if (opp_he[static_cast<std::size_t>(global_he)] >= 0) {
        continue;
      }
      const int a = face.v[local];
      const int b = face.v[(local + 1) % 3];
      const int lo = a < b ? a : b;
      const int hi = a < b ? b : a;
      const std::uint64_t key =
          (static_cast<std::uint64_t>(static_cast<std::uint32_t>(lo)) << 32U) |
          static_cast<std::uint32_t>(hi);
      const auto it = pending.find(key);
      if (it == pending.end()) {
        pending.emplace(key, PendingEdge{global_he, a, b});
        continue;
      }
      const PendingEdge& other = it->second;
      if (other.he < 0 || opp_he[static_cast<std::size_t>(other.he)] >= 0) {
        pending[key] = PendingEdge{global_he, a, b};
        continue;
      }
      const unsigned char same =
          (other.a == a && other.b == b) ? static_cast<unsigned char>(1) : 0;
      opp_he[static_cast<std::size_t>(other.he)] = global_he;
      opp_he[static_cast<std::size_t>(global_he)] = other.he;
      opp_same_direction[static_cast<std::size_t>(other.he)] = same;
      opp_same_direction[static_cast<std::size_t>(global_he)] = same;
      pending.erase(it);
    }
  }
}

HalfEdgeStats gpu_build_halfedge(const Mesh& mesh, HalfEdgeMesh& out) {
  Timer timer;
  out.faces = mesh.faces;
  out.opp_he.assign(mesh.faces.size() * 3, -1);
  out.opp_same_direction.assign(mesh.faces.size() * 3, 0);

  HalfEdgeStats stats;
  stats.halfedge_count = mesh.faces.size() * 3;
  const int halfedge_count = static_cast<int>(stats.halfedge_count);
  if (halfedge_count == 0) {
    stats.build_ms = timer.elapsed_ms();
    return stats;
  }

  std::vector<std::uint64_t> keys(halfedge_count);
  std::vector<int> starts(halfedge_count);
  std::vector<int> ends(halfedge_count);
  std::vector<int> halfedges(halfedge_count);
  for (std::size_t face_id = 0; face_id < mesh.faces.size(); ++face_id) {
    const Face& face = mesh.faces[face_id];
    for (int e = 0; e < 3; ++e) {
      const int he = he_index(static_cast<int>(face_id), e);
      const int a = he_start_vertex(face, e);
      const int b = he_end_vertex(face, e);
      keys[he] = undirected_key_device(a, b);
      starts[he] = a;
      ends[he] = b;
      halfedges[he] = he;
    }
  }

  thrust::device_vector<std::uint64_t> d_keys(keys.begin(), keys.end());
  thrust::device_vector<int> d_starts(starts.begin(), starts.end());
  thrust::device_vector<int> d_ends(ends.begin(), ends.end());
  thrust::device_vector<int> d_halfedges(halfedges.begin(), halfedges.end());
  auto values = thrust::make_zip_iterator(
      thrust::make_tuple(d_starts.begin(), d_ends.begin(), d_halfedges.begin()));
  thrust::sort_by_key(d_keys.begin(), d_keys.end(), values);

  int* d_opp = nullptr;
  unsigned char* d_same = nullptr;
  try {
    CHECK_CUDA(cudaMalloc(&d_opp, out.opp_he.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_same, out.opp_same_direction.size() * sizeof(unsigned char)));
    CHECK_CUDA(cudaMemcpy(d_opp, out.opp_he.data(), out.opp_he.size() * sizeof(int),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_same, 0,
                          out.opp_same_direction.size() * sizeof(unsigned char)));
    const int blocks = (halfedge_count + kDefaultBlockSize - 1) / kDefaultBlockSize;
    pair_sorted_halfedges_kernel<<<blocks, kDefaultBlockSize>>>(
        thrust::raw_pointer_cast(d_keys.data()), thrust::raw_pointer_cast(d_starts.data()),
        thrust::raw_pointer_cast(d_ends.data()), thrust::raw_pointer_cast(d_halfedges.data()),
        halfedge_count, d_opp, d_same);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(out.opp_he.data(), d_opp, out.opp_he.size() * sizeof(int),
                          cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out.opp_same_direction.data(), d_same,
                          out.opp_same_direction.size() * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));
  } catch (...) {
    cudaFree(d_opp);
    cudaFree(d_same);
    throw;
  }
  CHECK_CUDA(cudaFree(d_opp));
  CHECK_CUDA(cudaFree(d_same));

  thrust::copy(d_keys.begin(), d_keys.end(), keys.begin());
  thrust::copy(d_halfedges.begin(), d_halfedges.end(), halfedges.begin());
  for (int i = 0; i < halfedge_count;) {
    int j = i + 1;
    while (j < halfedge_count && keys[j] == keys[i]) {
      ++j;
    }
    const int count = j - i;
    if (count == 1) {
      ++stats.boundary_halfedges;
    } else if (count == 2) {
      stats.internal_halfedges += 2;
      const int he0 = halfedges[i];
      const int he1 = halfedges[i + 1];
      const Face& f0 = mesh.faces[he_face(he0)];
      const Face& f1 = mesh.faces[he_face(he1)];
      if (he_start_vertex(f0, he_local_edge(he0)) ==
              he_start_vertex(f1, he_local_edge(he1)) &&
          he_end_vertex(f0, he_local_edge(he0)) ==
              he_end_vertex(f1, he_local_edge(he1))) {
        ++stats.duplicate_directed_edges;
      }
    } else {
      ++stats.nonmanifold_edges;
      stats.boundary_halfedges += static_cast<std::size_t>(count);
    }
    i = j;
  }

  stats.build_ms = timer.elapsed_ms();
  return stats;
}

void gpu_link_round_halfedges_by_vertices(const std::vector<Face>& faces,
                                          int vertex_count,
                                          int first_face,
                                          int face_count,
                                          std::vector<int>& opp_he,
                                          std::vector<unsigned char>& opp_same_direction) {
  if (face_count <= 0) {
    return;
  }
  if (first_face < 0 || face_count < 0 ||
      first_face + face_count > static_cast<int>(faces.size())) {
    throw std::runtime_error("invalid decoded face range for round half-edge linking");
  }
  if (vertex_count < 0) {
    throw std::runtime_error("invalid vertex count for round half-edge linking");
  }
  const std::size_t halfedge_count = faces.size() * 3;
  if (opp_he.size() < halfedge_count) {
    opp_he.resize(halfedge_count, -1);
  }
  if (opp_same_direction.size() < halfedge_count) {
    opp_same_direction.resize(halfedge_count, 0);
  }
  if (vertex_count == 0) {
    return;
  }

  std::vector<int> round_faces;
  round_faces.reserve(static_cast<std::size_t>(face_count) * 3);
  for (int i = 0; i < face_count; ++i) {
    const Face& face = faces[static_cast<std::size_t>(first_face + i)];
    round_faces.push_back(face.v[0]);
    round_faces.push_back(face.v[1]);
    round_faces.push_back(face.v[2]);
  }

  const int first_he = first_face * 3;
  const int round_halfedge_count = face_count * 3;
  std::vector<int> round_opp(static_cast<std::size_t>(round_halfedge_count));
  std::vector<unsigned char> round_same(static_cast<std::size_t>(round_halfedge_count));
  for (int i = 0; i < round_halfedge_count; ++i) {
    round_opp[static_cast<std::size_t>(i)] =
        opp_he[static_cast<std::size_t>(first_he + i)];
    round_same[static_cast<std::size_t>(i)] =
        opp_same_direction[static_cast<std::size_t>(first_he + i)];
  }

  thrust::device_vector<int> d_round_faces(round_faces.begin(), round_faces.end());
  thrust::device_vector<int> d_min_face(
      vertex_count, std::numeric_limits<int>::max());
  thrust::device_vector<int> d_max_face(vertex_count, -1);
  thrust::device_vector<int> d_round_opp(round_opp.begin(), round_opp.end());
  thrust::device_vector<unsigned char> d_round_same(round_same.begin(),
                                                    round_same.end());

  const int vertex_refs = face_count * 3;
  const int blocks = (vertex_refs + kDefaultBlockSize - 1) / kDefaultBlockSize;
  record_local_round_vertex_faces_kernel<<<blocks, kDefaultBlockSize>>>(
      thrust::raw_pointer_cast(d_round_faces.data()), face_count, vertex_count,
      thrust::raw_pointer_cast(d_min_face.data()),
      thrust::raw_pointer_cast(d_max_face.data()));
  CHECK_CUDA(cudaGetLastError());
  link_local_round_halfedges_kernel<<<blocks, kDefaultBlockSize>>>(
      thrust::raw_pointer_cast(d_round_faces.data()), first_face, face_count, vertex_count,
      thrust::raw_pointer_cast(d_min_face.data()),
      thrust::raw_pointer_cast(d_max_face.data()), thrust::raw_pointer_cast(d_round_opp.data()),
      thrust::raw_pointer_cast(d_round_same.data()));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());

  thrust::copy(d_round_opp.begin(), d_round_opp.end(), round_opp.begin());
  thrust::copy(d_round_same.begin(), d_round_same.end(), round_same.begin());
  std::copy(round_opp.begin(), round_opp.end(), opp_he.begin() + first_he);
  std::copy(round_same.begin(), round_same.end(),
            opp_same_direction.begin() + first_he);
}

GpuHalfedgeReport gpu_validate_opp_he(const std::vector<int>& opp_he) {
  GpuHalfedgeReport report;
  if (opp_he.empty()) {
    return report;
  }

  int* d_opp = nullptr;
  int* d_boundary = nullptr;
  int* d_invalid = nullptr;
  cudaEvent_t start{};
  cudaEvent_t stop{};

  try {
    CHECK_CUDA(cudaMalloc(&d_opp, opp_he.size() * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_boundary, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_invalid, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_opp, opp_he.data(), opp_he.size() * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_boundary, 0, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_invalid, 0, sizeof(int)));
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    const int n = static_cast<int>(opp_he.size());
    const int blocks = (n + kDefaultBlockSize - 1) / kDefaultBlockSize;
    validate_opp_kernel<<<blocks, kDefaultBlockSize>>>(d_opp, n, d_boundary, d_invalid);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaEventElapsedTime(&report.milliseconds, start, stop));
    CHECK_CUDA(cudaMemcpy(&report.boundary_halfedges, d_boundary, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&report.invalid_opp_entries, d_invalid, sizeof(int), cudaMemcpyDeviceToHost));
  } catch (...) {
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
    cudaFree(d_opp);
    cudaFree(d_boundary);
    cudaFree(d_invalid);
    throw;
  }

  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaFree(d_opp));
  CHECK_CUDA(cudaFree(d_boundary));
  CHECK_CUDA(cudaFree(d_invalid));
  return report;
}

}  // namespace repro
