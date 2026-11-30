#include "TestSupport.h"
#include "GenericMatrix.h"
#include <cmath>
#include <iomanip>

double global_poisson_ratio = 0.3;

// v·Av for SetVectorRandom, recorded with Eigen 3.3.9. The start vector is
// partition independent, so every rank count must reproduce it.
constexpr double referenceEnergy = 364.6396146022225;

int main(int argc, char **argv) {
  const bool dense = denseElement(argc, argv);
  return runTest(argc, argv, [dense] {
    const int n = 8;
    CubeImage image(n, [](int x, int y, int z) {
      return (x + 2 * y + 3 * z) % 5 == 0 ? 0.0 : 1 + (x * y + z) % 7;
    }, noConstraints);
    TestGrid grid(image);
    grid.GenerateBC();
    GenericMatrix<TestGrid> A(grid, dense);
    require(A.UsesDenseElement() == dense, "wrong element product");

    const t_index dofs = grid.GetNrDofs();
    const double h = 1.0 / n;
    auto field = [&](auto u) {
      Eigen::VectorXd v = Eigen::VectorXd::Zero(dofs);
      for (t_index i = 0; i < grid.GetNrPrivateNodes(); ++i) {
        const auto p = nodeCoord(grid.GetOctGrid()[i].key);
        const std::array<double, 3> u3 = u(p[0] * h, p[1] * h, p[2] * h);
        for (int c = 0; c < 3; ++c) v[3 * i + c] = u3[c];
      }
      return v;
    };
    auto apply = [&](Eigen::VectorXd v) {
      Eigen::VectorXd y(dofs);
      A.Apply_NoResetBoundaries(v, y);
      return y;
    };

    Eigen::VectorXd random, other;
    A.SetVectorRandom(random);
    other = field([](double x, double y, double z) {
      return std::array<double, 3>{std::sin(3 * x + y), std::cos(2 * y - z), x * z};
    });
    Eigen::VectorXd Arandom = apply(random), Aother = apply(other);
    const double scale = std::sqrt(A.dot(Arandom, Arandom));

    const std::array<double, 3> e[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int k = 0; k < 3; ++k) {
      Eigen::VectorXd translation = field([&](double, double, double) { return e[k]; });
      Eigen::VectorXd rotation = field([&](double x, double y, double z) {
        const double p[3] = {x, y, z};
        const int a = (k + 1) % 3, b = (k + 2) % 3;
        std::array<double, 3> u{0, 0, 0};
        u[a] = -p[b];
        u[b] = p[a];
        return u;
      });
      for (Eigen::VectorXd *mode : {&translation, &rotation}) {
        Eigen::VectorXd r = apply(*mode);
        require(std::sqrt(A.dot(r, r)) < 1e-12 * scale, "rigid body mode not in kernel");
      }
    }

    const double xAy = A.dot(random, Aother);
    const double yAx = A.dot(other, Arandom);
    require(std::abs(xAy - yAx) < 1e-12 * std::abs(xAy), "operator not symmetric");

    const double energy = A.dot(random, Arandom);
    if (rank() == 0)
      std::cout << std::setprecision(17) << "energy " << energy << '\n';
    require(energy > 0, "operator not positive");
    require(std::abs(energy - referenceEnergy) < 1e-12 * energy,
            "energy differs from Eigen 3.3 reference");
  });
}
