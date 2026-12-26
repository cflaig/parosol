#include "ElementOperator.h"
#include "Material.h"
#include "Toolbox.h"
#include "fem.h"
#include <cmath>
#include <iostream>

using Matrix24 = Eigen::Matrix<double, 24, 24>;

Matrix24 stiffness(double h, double nu) {
  const double prop[2] = {1, nu};
  double coord[24];
  Matrix24 K;
  setcoord(h, h, h, coord);
  Stiffness_Matrix(prop, 2, 8, 24, 3, 8, 6, coord, K.data());
  return K;
}

int main() {
  const double cases[][2] = {{1, 0.3},    {0.5, 0.1}, {2.3, 0.45}, {1e-3, 0.2},
                             {1, 0.4999}, {1, 0},     {1, -0.3},   {1, -0.99}};
  for (const auto &c : cases) {
    const Matrix24 K = stiffness(c[0], c[1]);
    const ElementOperator op(K);
    Matrix24 applied;
    for (int j = 0; j < 24; ++j)
      op.Apply(Matrix24::Identity().col(j).eval().data(), applied.col(j).data());
    const double error = (applied - K).cwiseAbs().maxCoeff() / K.cwiseAbs().maxCoeff();
    if (error > 1e-14) {
      std::cerr << "voxel " << c[0] << " nu " << c[1]
                << ": relative error " << error << '\n';
      return 1;
    }

    // The same matrix from the Lame constants
    const Matrix24 mu = stiffness(c[0], 0) * 2, lambda = stiffness(c[0], 0.25) * 2.5 - mu;
    const ElementOperator opLambda(lambda), opMu(mu);
    const Lame material = Lame::of(1, c[1]);
    for (int j = 0; j < 24; ++j)
      ElementOperator::ApplySum(material.lambda, opLambda, material.mu, opMu,
                                Matrix24::Identity().col(j).eval().data(), applied.col(j).data());
    const double lameError = (applied - K).cwiseAbs().maxCoeff() / K.cwiseAbs().maxCoeff();
    const Lame packed = unpack(pack(Lame::of(17000, c[1])));
    if (lameError > 1e-13 || !(pack(material) > 0) ||
        std::abs(packed.modulus() - 17000) > 1e-6 * 17000 / (0.5 - c[1]) / (1 + c[1])) {
      std::cerr << "Lame constants, nu " << c[1] << ": relative error " << lameError
                << ", modulus " << packed.modulus() << '\n';
      return 1;
    }
  }
  return 0;
}
