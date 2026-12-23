#ifndef PAROSOL_TEST_SUPPORT_H
#define PAROSOL_TEST_SUPPORT_H

#include "ImageReader.h"
#include "OctreeGrid.h"
#include "KeyGenerator.h"
#include <mpi.h>
#include <array>
#include <functional>
#include <iostream>
#include <stdexcept>

using TestGrid = OctreeGrid<OctreeKey_Lookup>;

constexpr double testPoissonRatio = 0.3;

inline void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

inline int rank() {
  int r;
  MPI_Comm_rank(MPI_COMM_WORLD, &r);
  return r;
}

inline double allMax(double v) {
  double r;
  MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return r;
}

inline double allSum(double v) {
  double r;
  MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return r;
}

// Inverse of the Morton key: bit 3i+c holds bit i of coordinate c.
inline std::array<int, 3> nodeCoord(t_octree_key key) {
  std::array<int, 3> p{0, 0, 0};
  for (int i = 0; key; ++i, key >>= 3)
    for (int c = 0; c < 3; ++c) p[c] |= int((key >> c) & 1) << i;
  return p;
}

struct FixedDof { int x, y, z, c; float value; };

// Unit cube of n^3 voxels, split along z across ranks.
class CubeImage : public ImageReader {
public:
  using Modulus = std::function<double(int, int, int)>;
  using Constraints = std::function<std::vector<FixedDof>(int)>;
  CubeImage(int n, Modulus modulus, Constraints constraints)
      : n_(n), modulus_(std::move(modulus)), constraints_(std::move(constraints)) {}

  int Scan(BaseGrid *g) override {
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    const int r = rank(), start = n_ * r / ranks, end = n_ * (r + 1) / ranks;
    g->gdim_x = g->gdim_y = g->gdim_z = n_;
    g->ldim_x = g->ldim_y = n_;
    g->ldim_z = end - start;
    g->corner_x = g->corner_y = 0;
    g->corner_z = start;
    g->res_x = g->res_y = g->res_z = 1.0 / n_;
    g->poisons_ratio = testPoissonRatio;
    g->_grid = new double[n_ * n_ * (end - start)];
    for (int z = start; z < end; ++z)
      for (int y = 0; y < n_; ++y)
        for (int x = 0; x < n_; ++x)
          g->_grid[((z - start) * n_ + y) * n_ + x] = modulus_(x, y, z);
    if (r == 0)
      for (const FixedDof &f : constraints_(n_)) {
        for (int v : {f.x, f.y, f.z, f.c}) g->fixed_nodes_coordinates.push_back(v);
        g->fixed_nodes_values.push_back(f.value);
      }
    return 0;
  }

private:
  int n_;
  Modulus modulus_;
  Constraints constraints_;
};

inline std::vector<FixedDof> noConstraints(int) { return {}; }

// Tests run once per element product; ctest passes this flag for the dense one.
inline bool denseElement(int argc, char **argv) {
  return argc > 1 && std::string(argv[1]) == "--dense-element-matrix";
}

// Runs body and turns any failure into a nonzero exit on all ranks.
inline int runTest(int argc, char **argv, const std::function<void()> &body) {
  MPI_Init(&argc, &argv);
  try {
    body();
  } catch (const std::exception &e) {
    std::cerr << "rank " << rank() << ": " << e.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return 0;
}

#endif
