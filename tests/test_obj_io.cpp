#include <cassert>
#include <fstream>
#include <string>

#include "mesh/mesh_types.h"

int main() {
  const std::string in_path = "test_obj_io_input.obj";
  const std::string out_path = "test_obj_io_output.obj";
  {
    std::ofstream out(in_path);
    out << "v 0 0 0\n";
    out << "v 1 0 0\n";
    out << "v 0 1 0\n";
    out << "f 1 2 3\n";
  }
  repro::Mesh mesh;
  std::string error;
  assert(repro::load_obj(in_path, mesh, &error));
  assert(mesh.vertices.size() == 3);
  assert(mesh.faces.size() == 1);
  assert(repro::write_obj(out_path, mesh, &error));
  repro::Mesh loaded_again;
  assert(repro::load_obj(out_path, loaded_again, &error));
  assert(loaded_again.vertices.size() == 3);
  assert(loaded_again.faces.size() == 1);
  return 0;
}

