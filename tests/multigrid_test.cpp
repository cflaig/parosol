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

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    std::cout.setstate(std::ios::failbit); // the operators describe themselves
    for (int fill : {100, 60, 10})
      for (int n : {4, 9, 26})
        for (bool constrained : {false, true}) {
          check<MortonDiscretization>(n, fill, constrained);
        }
  });
}
