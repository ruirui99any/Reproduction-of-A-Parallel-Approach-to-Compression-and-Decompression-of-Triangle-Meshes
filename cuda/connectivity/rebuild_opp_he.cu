#include "gpu/device_arrays.h"

#include <exception>

namespace repro {

HalfEdgeStats rebuild_implicit_halfedge_after_decode(const Mesh& mesh, HalfEdgeMesh& out) {
  try {
    return gpu_build_halfedge(mesh, out);
  } catch (const std::exception&) {
    return build_cpu_halfedge(mesh, out);
  }
}

}  // namespace repro
