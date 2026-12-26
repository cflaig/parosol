// Coarsening and transfer: interpolation is exact for affine
// fields, restriction is its transpose, and the material sum is preserved.
#include "Discretization.h"
#include "TestSupport.h"
#include <cmath>

namespace {

constexpr double affine[3][4] = {{0.5, 1, -2, 0.25}, {-1, 0.5, 0.75, 3}, {2, -1.5, 1, -0.5}};

template <class Grid> Eigen::VectorXd affineField(const Grid &grid, bool ghosts) {
  Eigen::VectorXd v = Eigen::VectorXd::Zero(grid.nrDofs());
  for (t_index i = 0; i < (ghosts ? grid.nrNodes() : grid.nrOwned()); ++i) {
    const auto p = Grid::Curve::decode(grid.nodes()[i].key);
    const double *h = grid.geometry().voxelSize;
    for (int c = 0; c < 3; ++c)
      v[3 * i + c] = affine[c][0] + affine[c][1] * p[0] * h[0] + affine[c][2] * p[1] * h[1] +
                     affine[c][3] * p[2] * h[2];
  }
  return v;
}

template <class Grid> double materialSum(const Grid &grid) {
  double sum = 0;
  grid.forEachElement([&](t_index, t_index, double w) { sum += w; });
  return allSum(sum) * std::pow(grid.geometry().voxelSize[0], 3);
}

template <class D> void check(int n, int fill, bool constrained) {
  CubeImage image(n, [fill](int x, int y, int z) {
    return porous(x, y, z, fill) * (1 + (x + 2 * y + 3 * z) % 7);
  }, [&](int n) {
    std::vector<FixedDof> fixed;
    for (int y = 0; constrained && y < n; ++y)
      for (int x = 0; x < n; ++x)
        if (porous(x, y, 0, fill) > 0)
          fixed.push_back({x, y, 0, (x + y) % 3, 0});
    return fixed;
  });
  typename D::Grid grid(image.Read());
  typename D::Operator finest(grid);
  const double material = materialSum(grid);

  typename D::Operator *fine = &finest;
  const std::vector<CoarseLevel> levels = buildCoarseLevels<D>(finest, 3, false);
  for (const CoarseLevel &level : levels) {
    auto &coarse = dynamic_cast<typename D::Operator &>(*level.matrix);
    require(std::abs(materialSum(coarse.grid()) - material) < 1e-12 * material,
            "material sum not preserved");

    if (!constrained) {
      Eigen::VectorXd from = affineField(coarse.grid(), false);
      Eigen::VectorXd to = Eigen::VectorXd::Zero(fine->GetNrDofs());
      level.transfer->Prolongate(from, to);
      const Eigen::VectorXd exact = affineField(fine->grid(), false);
      const Eigen::Index owned = 3 * Eigen::Index(fine->grid().nrOwned());
      const double error =
          owned == 0 ? 0 : (to - exact).head(owned).template lpNorm<Eigen::Infinity>();
      require(allMax(error) < 1e-13, "affine field not reproduced");
    }

    Eigen::VectorXd c, f;
    coarse.SetVectorRandom(c);
    fine->SetVectorRandom(f);
    Eigen::VectorXd Pc = Eigen::VectorXd::Zero(f.size()), Rf = Eigen::VectorXd::Zero(c.size());
    level.transfer->Restrict(f, Rf);
    level.transfer->Prolongate(c, Pc);
    const double a = fine->dot(Pc, f), b = coarse.dot(c, Rf);
    require(std::abs(a - b) < 1e-11 * std::sqrt(fine->dot(Pc, Pc) * fine->dot(f, f)),
            "restriction is not the transpose of the interpolation");
    fine = &coarse;
  }
}

// Changing the moduli in place gives the same levels as building them anew.
template <class D> void checkUpdate(int n, int fill, bool lame) {
  auto image = [&](int seed) {
    return CubeImage(n, [=](int x, int y, int z) {
      return porous(x, y, z, fill) * (1 + (seed * x + 2 * y + 3 * z) % 7);
    }, noConstraints, lame ? CubeImage::Modulus([=](int x, int y, int z) {
      return 0.05 * ((x + seed * y + z) % 9);
    }) : nullptr).Read();
  };
  typename D::Grid grid(image(1)), changed(image(5));
  typename D::Operator matrix(grid), expected(changed);
  const std::vector<CoarseLevel> levels = buildCoarseLevels<D>(matrix, 3, false),
                                 newLevels = buildCoarseLevels<D>(expected, 3, false);
  matrix.InverseDiagonal();
  for (const CoarseLevel &level : levels)
    level.matrix->InverseDiagonal();

  typename D::Grid::ElementCursor cursor(grid);
  changed.forEachElement([&](t_index, t_index, double w) { cursor.next() = w; });
  Eigen::VectorXd work;
  matrix.MaterialChanged(work);
  for (const CoarseLevel &level : levels)
    level.updateMaterial();

  StiffnessMatrix *a = &matrix, *b = &expected;
  for (size_t i = 0;; ++i) {
    Eigen::VectorXd x, y, z;
    a->SetVectorRandom(x);
    a->ApplyUnconstrained(x, y);
    b->ApplyUnconstrained(x, z);
    z -= y;
    require(a->dot(z, z) <= 1e-12 * (lame ? 1 : 1e-16) * a->dot(y, y), "updated operator differs");
    require((a->InverseDiagonal() - b->InverseDiagonal()).norm() <= 1e-6 * (lame ? 1 : 1e-8) * a->InverseDiagonal().norm(),
            "updated diagonal differs");
    if (i == levels.size())
      break;
    a = levels[i].matrix.get();
    b = newLevels[i].matrix.get();
  }
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    Log::setTarget(nullptr); // the operators describe themselves
    for (int fill : {100, 60, 10})
      for (int n : {4, 9, 26})
        for (bool constrained : {false, true}) {
          check<MortonDiscretization>(n, fill, constrained);
          checkUpdate<MortonDiscretization>(n, fill, constrained);
        }
  });
}
