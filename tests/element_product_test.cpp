// The element matrix: the product with the symmetries against the dense matrix
// of the definition, eigenvalues, diagonal, and the fields with known results.
#include "ElementProduct.h"
#include "ElementState.h"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using Matrix = Eigen::Matrix<double, 24, 24>;
using Vector = Eigen::Matrix<double, 24, 1>;

static void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}

static void check(double h, double nu) {
  const std::string at = " for voxel " + std::to_string(h) + ", nu " + std::to_string(nu);
  const Lame material = Lame::of(17000, nu);
  const Matrix K = DenseProduct(h).stiffness(material);
  const SymmetricProduct::Stiffness k = SymmetricProduct(h).stiffness(material);
  const double size = K.cwiseAbs().maxCoeff();
  Matrix applied;
  for (int j = 0; j < 24; ++j)
    SymmetricProduct::Apply(k, Matrix::Identity().col(j).eval().data(), applied.col(j).data());
  require((applied - K).cwiseAbs().maxCoeff() < 1e-14 * size, "product differs" + at);
  require((K.diagonal().array() - elementDiagonal(material, h)).abs().maxCoeff() < 1e-14 * size, "diagonal" + at);

  // Six rigid motions without energy, all other eigenvalues in between the two
  const Vector values = Eigen::SelfAdjointEigenSolver<Matrix>(K, Eigen::EigenvaluesOnly).eigenvalues();
  require(std::abs(values[5]) < 1e-12 * size && std::abs(values[0]) < 1e-12 * size, "rigid motions" + at);
  require(std::abs(values[6] - k.smallestEigenvalue()) < 1e-12 * size, "smallest eigenvalue" + at);
  require(std::abs(values[23] - k.largestEigenvalue()) < 1e-12 * size, "largest eigenvalue" + at);

  // A linear field: strain, stress by Hooke's law with E and nu, and the energy x K x / 2
  const double gradient[3][3] = {{1e-3, 4e-4, -2e-4}, {1e-4, -5e-4, 3e-4}, {6e-4, 2e-4, 7e-4}};
  Vector x, y;
  for (int n = 0; n < 8; ++n)
    for (int i = 0; i < 3; ++i) {
      x[3 * n + i] = 0.1 * h * i;
      for (int j = 0; j < 3; ++j)
        x[3 * n + i] += gradient[i][j] * h * cornerOffset[n][j];
    }
  const ElementState state(x.data(), h, material);
  const double *e = state.strain, *s = state.stress;
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3, other = (i + 2) % 3;
    require(std::abs(e[i] - gradient[i][i]) < 1e-15, "strain" + at);
    require(std::abs(e[3 + i] - gradient[i][j] - gradient[j][i]) < 1e-15, "shear strain" + at);
    require(std::abs((s[i] - nu * (s[j] + s[other])) / 17000 - e[i]) < 1e-15, "Hooke's law" + at);
    require(std::abs(s[3 + i] * 2 * (1 + nu) / 17000 - e[3 + i]) < 1e-15, "shear stress" + at);
  }
  SymmetricProduct::Apply(k, x.data(), y.data());
  const double energy = state.energyDensity * h * h * h;
  require(std::abs(x.dot(y) / 2 - energy) < 1e-12 * energy, "energy" + at);

  const Lame packed = unpack(pack(material));
  require(pack(material) > 0 && std::abs(packed.modulus() - 17000) < 1e-6 * 17000 / (0.5 - nu) / (1 + nu),
          "packed material" + at);
}

int main() {
  try {
    for (double nu : {0.3, 0.1, 0.45, 0.2, 0.499, 0., -0.3, -0.9})
      for (double h : {1., 0.5, 2.3, 1e-3})
        check(h, nu);
    // Uniaxial and pure shear stress
    const Lame m = Lame::of(1, 0);
    double x[24] = {};
    for (int n = 0; n < 8; ++n)
      x[3 * n] = cornerOffset[n][0];
    require(std::abs(ElementState(x, 1, m).vonMises() - 1) < 1e-14, "von Mises stress of tension");
    require(std::abs(ElementState(x, 1, m).effectiveStrain(1) - 1) < 1e-14, "effective strain of tension");
    for (int n = 0; n < 8; ++n)
      x[3 * n] = cornerOffset[n][1];
    require(std::abs(ElementState(x, 1, m).vonMises() - std::sqrt(3) / 2) < 1e-14, "von Mises stress of shear");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
