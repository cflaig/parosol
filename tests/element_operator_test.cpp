#include "OptLocalMatrix.h"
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

bool report(double error, double h, double nu, int lanes) {
  if (error <= 1e-14) return true;
  std::cerr << "voxel " << h << " nu " << nu << " lanes " << lanes
            << ": relative error " << error << '\n';
  return false;
}

// Each lane gets its own displacements and scale s; compare with s K x.
template <int W> bool batch(const ElementOperator &op, const Matrix24 &K, double h, double nu) {
  using Lanes = Eigen::Array<double, W, 1>;
  Lanes x[24], y[24], s;
  for (int l = 0; l < W; ++l) {
    s[l] = 1 + l;
    for (int i = 0; i < 24; ++i) x[i][l] = std::sin(1.3 * i + 0.7 * l);
  }
  op.Apply(x, y, s);
  double error = 0;
  for (int l = 0; l < W; ++l) {
    Eigen::Matrix<double, 24, 1> xl, yl;
    for (int i = 0; i < 24; ++i) xl[i] = x[i][l], yl[i] = y[i][l];
    const Eigen::Matrix<double, 24, 1> ref = s[l] * (K * xl);
    error = std::max(error, (yl - ref).cwiseAbs().maxCoeff() / ref.cwiseAbs().maxCoeff());
  }
  return report(error, h, nu, W);
}

int main() {
  const double cases[][2] = {{1, 0.3}, {0.5, 0.1}, {2.3, 0.45}, {1e-3, 0.2}};
  bool ok = true;
  for (const auto &c : cases) {
    const Matrix24 K = stiffness(c[0], c[1]);
    const ElementOperator op(K);
    Matrix24 applied;
    for (int j = 0; j < 24; ++j)
      op.Apply(Matrix24::Identity().col(j).eval().data(), applied.col(j).data());
    ok &= report((applied - K).cwiseAbs().maxCoeff() / K.cwiseAbs().maxCoeff(), c[0], c[1], 0);
    ok &= batch<1>(op, K, c[0], c[1]) && batch<2>(op, K, c[0], c[1]) &&
          batch<3>(op, K, c[0], c[1]) && batch<kElementLanes>(op, K, c[0], c[1]) &&
          batch<16>(op, K, c[0], c[1]);
  }
  return ok ? 0 : 1;
}
