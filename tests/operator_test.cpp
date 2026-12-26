#include "TestSupport.h"
#include "Discretization.h"
#include <cmath>
#include <iomanip>

// v·Av for SetVectorRandom, recorded with Eigen 3.3.9. The start vector is
// partition independent, so every rank count must reproduce it. It depends on
// the node keys and hence on the curve.
constexpr double referenceEnergy = 364.6396146022225;

// Returns the energy of a smooth field and the trace, which do not depend on
// the curve.
template <class D> std::array<double, 2> check(bool dense, CubeImage::Modulus ratio = nullptr) {

  const int n = 8;
  CubeImage image(n, [](int x, int y, int z) {
    return (x + 2 * y + 3 * z) % 5 == 0 ? 0.0 : 1 + (x * y + z) % 7;
  }, noConstraints, ratio);
  typename D::Grid grid(image.Read());
  typename D::Operator A(grid, dense);
  require(A.UsesDenseElement() == dense, "wrong element product");

  const t_index dofs = grid.nrDofs();
  const double h = 1.0 / n;
  auto field = [&](auto u) {
    Eigen::VectorXd v = Eigen::VectorXd::Zero(dofs);
    for (t_index i = 0; i < grid.nrOwned(); ++i) {
      const auto p = D::Curve::decode(grid.nodes()[i].key);
      const std::array<double, 3> u3 = u(p[0] * h, p[1] * h, p[2] * h);
      for (int c = 0; c < 3; ++c) v[3 * i + c] = u3[c];
    }
    return v;
  };
  auto apply = [&](Eigen::VectorXd v) {
    Eigen::VectorXd y(dofs);
    A.ApplyUnconstrained(v, y);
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
  if (std::is_same<typename D::Curve, Morton>::value && !ratio)
    require(std::abs(energy - referenceEnergy) < 1e-12 * energy,
            "energy differs from Eigen 3.3 reference");
  double trace = 0;
  for (t_index i = 0; i < grid.nrOwned(); ++i)
    trace += A.InverseDiagonal()[i] == 0 ? 0 : 3 / A.InverseDiagonal()[i];
  return {A.dot(other, Aother), allSum(trace)};
}

int main(int argc, char **argv) {
  const bool dense = denseElement(argc, argv);
  return runTest(argc, argv, [dense] {
    const auto morton = check<MortonDiscretization>(dense);

    // Poisson's ratio of each element, first the same one: equal to the above
    // up to the single precision of the Lame constants.
    const auto same = check<MortonDiscretization>(dense, [](int, int, int) { return testPoissonRatio; });
    const auto ratio = [](int x, int y, int z) { return -0.4 + 0.1 * ((x + 3 * y + z) % 9); };
    const auto mixed = check<MortonDiscretization>(dense, ratio);
    const auto product = check<MortonDiscretization>(!dense, ratio);
    for (int i = 0; i < 2; ++i) {
      require(std::abs(morton[i] - same[i]) < 1e-6 * morton[i], "Lame constants differ from E, nu");
      require(std::abs(mixed[i] - product[i]) < 1e-12 * mixed[i],
              "result with several Poisson's ratios depends on the element product");
    }
  });
}
