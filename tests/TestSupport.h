#ifndef PAROSOL_TEST_SUPPORT_H
#define PAROSOL_TEST_SUPPORT_H

#include "Communicator.h"
#include "ImageModel.h"
#include "Grid.h"
#include "Log.h"
#include "Morton.h"
#include <array>
#include <functional>
#include <iostream>
#include <stdexcept>

using TestGrid = Grid<Morton>;

constexpr double testPoissonRatio = 0.3;

inline void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

inline int rank() { return Communicator().rank(); }
inline int ranks() { return Communicator().size(); }
inline double allMax(double v) { return Communicator().max(v); }
inline double allSum(double v) { return Communicator().sum(v); }

struct FixedDof { int x, y, z, c; float value; };

// Unit cube of n^3 voxels, split along z across ranks. If ratio is given, it
// is Poisson's ratio of each voxel.
class CubeImage : public ImageReader {
public:
  using Modulus = std::function<double(int, int, int)>;
  using Constraints = std::function<std::vector<FixedDof>(int)>;
  CubeImage(int n, Modulus modulus, Constraints constraints, Modulus ratio = nullptr)
      : n_(n), modulus_(std::move(modulus)), constraints_(std::move(constraints)),
        ratio_(std::move(ratio)) {}

  ImageModel Read() override {
    const int r = rank(), start = n_ * r / ranks(), end = n_ * (r + 1) / ranks();
    ImageModel model;
    GridGeometry &g = model.geometry;
    for (int i = 0; i < 3; ++i) {
      g.global[i] = g.local[i] = n_;
      g.voxelSize[i] = 1.0 / n_;
    }
    g.local[2] = end - start;
    g.corner[2] = start;
    g.poissonRatio = testPoissonRatio;
    if (ratio_)
      g.material = MaterialForm::Lame;
    std::vector<double> material;
    for (int z = start; z < end; ++z)
      for (int y = 0; y < n_; ++y)
        for (int x = 0; x < n_; ++x) {
          const double e = modulus_(x, y, z);
          material.push_back(ratio_ && e > 0 ? pack(Lame::of(e, ratio_(x, y, z))) : e);
        }
    model.material = std::move(material);
    if (r == 0)
      for (const FixedDof &f : constraints_(n_))
        model.fixed.push_back({t_coord(f.x), t_coord(f.y), t_coord(f.z), short(f.c), f.value});
    return model;
  }

private:
  int n_;
  Modulus modulus_;
  Constraints constraints_;
  Modulus ratio_;
};

// Deterministic pseudo-random pattern; fill is the percentage of solid voxels.
inline double porous(int x, int y, int z, int fill) {
  unsigned h = unsigned(x) * 73856093u ^ unsigned(y) * 19349663u ^ unsigned(z) * 83492791u;
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  return int(h % 100) < fill ? 1.0 : 0.0;
}

inline std::vector<FixedDof> noConstraints(int) { return {}; }

// Tests run once per element product; ctest passes this flag for the dense one.
inline bool denseElement(int argc, char **argv) {
  return argc > 1 && std::string(argv[1]) == "--dense-element-matrix";
}

// Runs body and turns any failure into a nonzero exit on all ranks.
inline int runTest(int argc, char **argv, const std::function<void()> &body) {
  const ParallelSession session(argc, argv);
  try {
    body();
  } catch (const std::exception &e) {
    std::cerr << "rank " << rank() << ": " << e.what() << '\n';
    Communicator().abort(1);
  }
  return 0;
}

#endif
