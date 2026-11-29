#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "connectivity/opcodes.h"
#include "geometry/quantize.h"
#include "mesh/halfedge_types.h"
#include "mesh/mesh_types.h"

namespace repro {

struct GpuHalfedgeReport {
  int boundary_halfedges = 0;
  int invalid_opp_entries = 0;
  float milliseconds = 0.0f;
};

struct GpuQuantizationReport {
  double max_abs_error = 0.0;
  double mean_abs_error = 0.0;
  double rmse = 0.0;
  float milliseconds = 0.0f;
};

struct GpuRoundClassification {
  std::vector<int> cur_face;
  std::vector<int> local_edge;
  std::vector<int> target_face;
  std::vector<int> target_vertex;
  std::vector<int> opp_local;
  std::vector<int> v_start;
  std::vector<int> v_end;
  std::vector<unsigned char> physical_border;
  std::vector<unsigned char> already_visited_face;
  std::vector<unsigned char> target_vertex_new;
  std::vector<int> face_creator_id;
  std::vector<int> face_creator_count;
  std::vector<int> vertex_creator_id;
  float milliseconds = 0.0f;
};

struct GpuOperationDisk {
  std::uint8_t code = 0;
  std::uint8_t flip = 0;
  std::uint16_t reserved = 0;
  std::int32_t delta = 0;
  Vec3i residual;
};

struct CreatedFaceDevice {
  int edge_index = -1;
  int target_face = -1;
  int opp_local = -1;
  int face_creator_count = 1;
  int decoded_target = -1;
  int code = 0;
  int flip = 0;
  int active_decoded_start = -1;
  int active_decoded_end = -1;
  int active_decoded_prev = -1;
};

struct GpuActiveState {
  int he = -1;
  int original_start = -1;
  int original_end = -1;
  int original_prev = -1;
  int decoded_start = -1;
  int decoded_end = -1;
  int decoded_prev = -1;
};

struct GpuTopologyRoundResult {
  std::vector<GpuOperationDisk> operations;
  std::vector<GpuActiveState> next_active;
  std::vector<int> new_vertex_originals;
  std::vector<int> created_faces;
  float milliseconds = 0.f;
};

struct GpuRoundInplaceResult {
  int next_active_count = 0;
  int new_vertex_count = 0;
};

struct GpuTopologyEncodeCollect {
  std::vector<GpuOperationDisk> operations;
  std::vector<int> decoded_to_original;
  float total_round_ms = 0.f;
};

class GpuTopologyRoundContext {
 public:
  GpuTopologyRoundContext(const std::vector<Face>& faces,
                          const std::vector<int>& opp_he,
                          const std::vector<Vec3u>& original_qvertices,
                          int vertex_count);
  ~GpuTopologyRoundContext();

  GpuTopologyRoundContext(const GpuTopologyRoundContext&) = delete;
  GpuTopologyRoundContext& operator=(const GpuTopologyRoundContext&) = delete;
  GpuTopologyRoundContext(GpuTopologyRoundContext&&) = delete;
  GpuTopologyRoundContext& operator=(GpuTopologyRoundContext&&) = delete;

  void upload_state(const std::vector<unsigned char>& visited_face,
                    const std::vector<unsigned char>& visited_vertex,
                    const std::vector<int>& original_to_decoded,
                    const std::vector<Vec3u>& decoded_qvertices);

  void upload_active(const GpuActiveState* active, int active_count);
  void order_active_border_device(int active_count);
  void download_state(std::vector<unsigned char>& visited_face,
                      std::vector<unsigned char>& visited_vertex,
                      std::vector<int>& original_to_decoded,
                      std::vector<Vec3u>& decoded_qvertices);
  void begin_encode_stream();
  GpuRoundInplaceResult advance_round_inplace(int active_count, int decoded_vertex_base);
  GpuTopologyEncodeCollect finish_encode_stream();

  GpuTopologyRoundResult advance_round(const std::vector<GpuActiveState>& active,
                                       int decoded_vertex_base);

 private:
  GpuRoundInplaceResult run_round_kernels(int active_count, int decoded_vertex_base,
                                          bool append_operations);
  void ensure_active_capacity(std::size_t active_count);
  void ensure_decoded_capacity(std::size_t decoded_count);
  void ensure_candidate_capacity(std::size_t candidate_count);
  void ensure_operations_capacity(int operation_count);
  void release_active_buffers();
  void release_all();

  int face_count_ = 0;
  int vertex_count_ = 0;
  int active_capacity_ = 0;
  int candidate_capacity_ = 0;
  int decoded_capacity_ = 0;
  int operations_capacity_ = 0;
  int operation_cursor_ = 0;
  float total_round_ms_ = 0.f;
  int round_stamp_ = 0;
  void* encode_start_event_ = nullptr;
  void* encode_stop_event_ = nullptr;

  int* d_faces_ = nullptr;
  int* d_opp_ = nullptr;
  Vec3u* d_original_qvertices_ = nullptr;

  unsigned char* d_visited_face_ = nullptr;
  unsigned char* d_visited_vertex_ = nullptr;
  int* d_original_to_decoded_ = nullptr;
  Vec3u* d_decoded_qvertices_ = nullptr;

  int* d_face_creator_id_ = nullptr;
  int* d_face_creator_count_ = nullptr;
  int* d_face_round_stamp_ = nullptr;
  int* d_created_face_round_stamp_ = nullptr;
  unsigned char* d_created_this_round_ = nullptr;
  int* d_vertex_creator_id_ = nullptr;
  int* d_vertex_round_stamp_ = nullptr;
  int* d_effective_vertex_creator_ = nullptr;
  int* d_effective_round_stamp_ = nullptr;
  int* d_vertex_ref_count_ = nullptr;
  int* d_vertex_ref_edge_ = nullptr;
  unsigned char* d_vertex_ref_side_ = nullptr;


  GpuActiveState* d_active_ = nullptr;
  int* d_cur_face_ = nullptr;
  int* d_local_edge_ = nullptr;
  int* d_target_face_ = nullptr;
  int* d_target_vertex_ = nullptr;
  int* d_opp_local_ = nullptr;
  unsigned char* d_physical_border_ = nullptr;
  unsigned char* d_already_visited_face_ = nullptr;
  unsigned char* d_target_vertex_new_ = nullptr;
  unsigned char* d_will_create_face_ = nullptr;

  GpuOperationDisk* d_operations_ = nullptr;
  GpuOperationDisk* d_all_operations_ = nullptr;

  void* d_created_faces_ = nullptr;
  unsigned char* d_has_created_face_ = nullptr;
  int* d_created_face_count_ = nullptr;

  GpuActiveState* d_candidates_ = nullptr;
  std::uint64_t* d_candidate_keys_ = nullptr;
  int* d_candidate_eligible_ = nullptr;
  int* d_keep_flags_ = nullptr;
  int* d_compact_offsets_ = nullptr;
  int* d_candidate_count_ = nullptr;

  int* d_new_vertex_originals_ = nullptr;
  int* d_new_vertex_flags_ = nullptr;
  int* d_new_vertex_offsets_ = nullptr;

  std::vector<GpuActiveState> host_order_scratch_;
};

struct GpuPackedOperationStreams {
  std::vector<std::uint8_t> codes;
  std::vector<int> deltas;
  std::vector<Vec3i> residuals;
};

class GpuClassifyContext {
 public:
  GpuClassifyContext(const std::vector<Face>& faces,
                     const std::vector<int>& opp_he,
                     int vertex_count);
  ~GpuClassifyContext();

  GpuClassifyContext(const GpuClassifyContext&) = delete;
  GpuClassifyContext& operator=(const GpuClassifyContext&) = delete;
  GpuClassifyContext(GpuClassifyContext&&) = delete;
  GpuClassifyContext& operator=(GpuClassifyContext&&) = delete;

  GpuRoundClassification classify(const std::vector<int>& active_he,
                                  const std::vector<unsigned char>& visited_face,
                                  const std::vector<unsigned char>& visited_vertex);

 private:
  void ensure_active_capacity(std::size_t active_count);
  void release_active_buffers();
  void release_all();

  int face_count_ = 0;
  int vertex_count_ = 0;
  int active_capacity_ = 0;
  int* d_active_ = nullptr;
  int* d_faces_ = nullptr;
  int* d_opp_ = nullptr;
  unsigned char* d_visited_face_ = nullptr;
  unsigned char* d_visited_vertex_ = nullptr;
  int* d_cur_face_ = nullptr;
  int* d_local_edge_ = nullptr;
  int* d_target_face_ = nullptr;
  int* d_target_vertex_ = nullptr;
  int* d_opp_local_ = nullptr;
  int* d_v_start_ = nullptr;
  int* d_v_end_ = nullptr;
  unsigned char* d_physical_border_ = nullptr;
  unsigned char* d_already_visited_face_ = nullptr;
  unsigned char* d_target_vertex_new_ = nullptr;
  int* d_face_creator_id_ = nullptr;
  int* d_face_creator_count_ = nullptr;
  int* d_vertex_creator_id_ = nullptr;
};

GpuHalfedgeReport gpu_validate_opp_he(const std::vector<int>& opp_he);
HalfEdgeStats gpu_build_halfedge(const Mesh& mesh, HalfEdgeMesh& out);
void gpu_link_round_halfedges_by_vertices(const std::vector<Face>& faces,
                                          int vertex_count,
                                          int first_face,
                                          int face_count,
                                          std::vector<int>& opp_he,
                                          std::vector<unsigned char>& opp_same_direction);
void cpu_link_round_halfedges_by_vertices(const std::vector<Face>& faces,
                                          int first_face,
                                          int face_count,
                                          std::vector<int>& opp_he,
                                          std::vector<unsigned char>& opp_same_direction);
GpuQuantizationReport gpu_quantize_roundtrip(const std::vector<Vec3f>& vertices,
                                             const BoundingBox& bbox,
                                             int bits);
std::vector<Vec3u> gpu_quantize_vertices(const std::vector<Vec3f>& vertices,
                                         const QuantizationParams& params);
std::vector<Vec3f> gpu_dequantize_vertices(const std::vector<Vec3u>& vertices,
                                           const QuantizationParams& params);
std::vector<int> gpu_exclusive_scan_int(const std::vector<int>& input);
std::vector<Operation> remove_redundant_borders_after_connect_next(
    const std::vector<Operation>& input);
std::vector<int> delta_differential_encode(const std::vector<int>& input);
std::vector<int> delta_differential_decode(const std::vector<int>& input);
Vec3i quantized_parallelogram_prediction(const Vec3u& v_start,
                                         const Vec3u& v_end,
                                         const Vec3u& v_prev);
Vec3i quantized_prediction_residual(const Vec3u& actual,
                                    const Vec3u& v_start,
                                    const Vec3u& v_end,
                                    const Vec3u& v_prev);

struct OctahedralNormal {
  int u = 0;
  int v = 0;
};

OctahedralNormal encode_octahedral_normal(Vec3f normal, int bits);
Vec3f decode_octahedral_normal(OctahedralNormal encoded, int bits);
bool compress_pipeline_available();
bool strict_gpu_compress_pipeline_available();
void warmup_cuda_device();
bool decompress_pipeline_available();
bool strict_gpu_decompress_pipeline_available();

struct GpuTopologyDecodeReport {
  float replay_ms = 0.f;
};

class GpuTopologyDecodeContext {
 public:
  GpuTopologyDecodeContext(int max_vertices, int max_faces);
  ~GpuTopologyDecodeContext();

  GpuTopologyDecodeContext(const GpuTopologyDecodeContext&) = delete;
  GpuTopologyDecodeContext& operator=(const GpuTopologyDecodeContext&) = delete;

  void append_seed_face(const Vec3u& q0, const Vec3i& d1, const Vec3i& d2);
  void order_active_border();
  bool advance_round(const GpuOperationDisk* ops, int active_count, bool signed_topology_delta);
  void download_mesh(std::vector<Vec3u>& qvertices, std::vector<Face>& faces);
  int active_count() const { return active_count_; }

 private:
  void ensure_active_capacity(int active_count);
  void ensure_candidate_capacity(int candidate_count);

  int max_vertices_ = 0;
  int max_faces_ = 0;
  int vertex_count_ = 0;
  int face_count_ = 0;
  int active_count_ = 0;
  int active_capacity_ = 0;
  int candidate_capacity_ = 0;

  int* d_faces_ = nullptr;
  int* d_opp_he_ = nullptr;
  unsigned char* d_opp_same_ = nullptr;
  Vec3u* d_qvertices_ = nullptr;
  GpuActiveState* d_active_ = nullptr;

  GpuOperationDisk* d_operations_ = nullptr;
  int* d_round_created_vertex_ = nullptr;
  CreatedFaceDevice* d_created_faces_ = nullptr;
  unsigned char* d_has_created_face_ = nullptr;

  GpuActiveState* d_candidates_ = nullptr;
  std::uint64_t* d_candidate_keys_ = nullptr;
  int* d_candidate_eligible_ = nullptr;
  int* d_keep_flags_ = nullptr;
  int* d_compact_offsets_ = nullptr;
  int* d_candidate_count_ = nullptr;
  int* d_new_vertex_flags_ = nullptr;
  int* d_new_vertex_offsets_ = nullptr;
  int* d_face_count_device_ = nullptr;

  void* start_event_ = nullptr;
  void* stop_event_ = nullptr;
  float total_replay_ms_ = 0.f;

  std::vector<GpuActiveState> host_active_scratch_;
};
GpuRoundClassification gpu_classify_active_edges(const std::vector<int>& active_he,
                                                 const std::vector<Face>& faces,
                                                 const std::vector<int>& opp_he,
                                                 const std::vector<unsigned char>& visited_face,
                                                 const std::vector<unsigned char>& visited_vertex);
GpuPackedOperationStreams gpu_pack_operation_streams(
    const std::vector<std::uint32_t>& round_active_counts,
    const std::vector<GpuOperationDisk>& operations);
std::vector<std::uint8_t> arithmetic_encode_bytes(const std::vector<std::uint8_t>& input);
std::vector<std::uint8_t> arithmetic_decode_bytes(const std::vector<std::uint8_t>& input,
                                                  std::size_t decoded_size);
std::vector<std::uint8_t> arithmetic_encode_u32_stream(const std::vector<std::uint32_t>& input);
std::vector<std::uint32_t> arithmetic_decode_u32_stream(const std::vector<std::uint8_t>& input,
                                                        std::size_t decoded_count);

}  // namespace repro
