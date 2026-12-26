/*
 * ParOSol: a parallel FE solver for trabecular bone modeling
 * Copyright (C) 2011, Cyril Flaig
 *
 * This program is free software; you can redistribute it and/or
 * modify it under the terms of the GNU General Public License
 * as published by the Free Software Foundation; either version 2
 * of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef PAROSOL_ELEMENT_PRODUCT_H
#define PAROSOL_ELEMENT_PRODUCT_H

#include "Config.h"
#include "Corners.h"
#include "Material.h"

#include <Eigen/Core>
#include <algorithm>

/* Product with the 24x24 stiffness matrix K of a cubic trilinear element of edge
 * h with isotropic material. Two classes with the same functions, so that each
 * can be a template argument:
 *
 *   Stiffness stiffness(material):  what the product needs of K;
 *   Apply(stiffness, x, y):         y = K x for the 24 nodal displacements in
 *                                   the order of the corners.
 */

/*! Uses the symmetries of the cube.
 *
 * Mirroring the element at a mid-plane leaves K unchanged. It flips one bit of
 * the node position (x, y, z) and the sign of that displacement component.
 * Hence the Walsh-Hadamard transform H = H2 x H2 x H2 over the 8 nodes, applied
 * to each component, block-diagonalizes K: mode s of component c has parity
 * p = s ^ bit(c), and only the three modes of equal parity couple.
 *
 *   K x = H B H x    with 8 blocks B_p of size 3x3
 *
 * Permuting the axes maps the blocks onto each other, so only four kinds with
 * two numbers each remain (see Apply). They are exact integrals, simple fractions
 * of the Lame constants. Cost: two transforms (144 additions) and the blocks (20
 * multiplications, 25 additions), instead of 1152 operations for the dense product.
 */
class SymmetricProduct {
public:
  struct Stiffness {
    double diag[2], off[2]; // parity 000 and 111
    double sum, diff;       // parity with one bit set
    double pair, single;    // parity with two bits set

    // Since H H = 8, the eigenvalues of K are 8 times those of the blocks.
    double largestEigenvalue() const {
      return 8 * std::max({diag[0], diag[1], diag[0] + 3 * off[0], diag[1] + 3 * off[1], 2 * sum, 2 * diff,
                           2 * pair, single});
    }
    //! Of those that are not zero because of a rigid motion.
    double smallestEigenvalue() const {
      return 8 * std::min({diag[0], diag[1], diag[0] + 3 * off[0], diag[1] + 3 * off[1], 2 * sum, 2 * diff,
                           2 * pair, single});
    }
  };

  explicit SymmetricProduct(double edge) : _h(edge) {}

  PAROSOL_ALWAYS_INLINE Stiffness stiffness(const Lame &material) const {
    const double l = _h * material.lambda, m = _h * material.mu;
    return {{m / 8, m / 48}, {l / 16, m / 48}, l / 48 + m / 32, m / 32, m / 16, l / 144 + m / 36};
  }

  PAROSOL_ALWAYS_INLINE static void Apply(const Stiffness &k, const double *x, double *y) {
    double u[3][8], v[3][8];
    for (int m = 0; m < 8; ++m)
      for (int c = 0; c < 3; ++c)
        u[c][m] = x[3 * kNode[m] + c];
    for (auto &component : u)
      Hadamard(component);

    // Each entry of v belongs to exactly one parity and is set once below.
    // Parity 000 and 111: diag on each component plus off times their sum.
    for (int p : {0, 7}) {
      const double t = k.off[p / 7] * (u[0][mode(p, 0)] + u[1][mode(p, 1)] + u[2][mode(p, 2)]);
      for (int c = 0; c < 3; ++c)
        v[c][mode(p, c)] = k.diag[p / 7] * u[c][mode(p, c)] + t;
    }
#pragma GCC unroll 3
    for (int a = 0; a < 3; ++a) {
      const int i = (a + 1) % 3, j = (a + 2) % 3;
      // Only bit a set: component a is a translation; i and j couple.
      int p = 1 << a;
      const double &ui = u[i][mode(p, i)], &uj = u[j][mode(p, j)];
      const double s = k.sum * (ui + uj), d = k.diff * (ui - uj);
      v[a][mode(p, a)] = 0;
      v[i][mode(p, i)] = s + d;
      v[j][mode(p, j)] = s - d;
      // Only bit a clear: i - j is a rotation; i + j and a are stiff.
      p = 7 ^ (1 << a);
      const double r = k.pair * (u[i][mode(p, i)] + u[j][mode(p, j)]);
      v[a][mode(p, a)] = k.single * u[a][mode(p, a)];
      v[i][mode(p, i)] = r;
      v[j][mode(p, j)] = r;
    }

    for (auto &component : v)
      Hadamard(component);
    for (int m = 0; m < 8; ++m)
      for (int c = 0; c < 3; ++c)
        y[3 * kNode[m] + c] = v[c][m];
  }

private:
  // Corner (see cornerOffset) for position m = x + 2y + 4z.
  static constexpr int kNode[8] = {0, 1, 3, 2, 4, 5, 7, 6};

  static constexpr int mode(int p, int c) { return p ^ (1 << c); }

  // Unnormalized in-place Walsh-Hadamard transform of 8 values.
  static void Hadamard(double v[8]) {
#pragma GCC unroll 3
    for (int h = 1; h < 8; h *= 2)
#pragma GCC unroll 8
      for (int m = 0; m < 8; ++m)
        if (!(m & h)) {
          const double a = v[m], b = v[m + h];
          v[m] = a + b;
          v[m + h] = a - b;
        }
  }

  double _h;
};

/*! The dense matrix from the integrals of its definition, as a reference:
 *
 *   K(mi, nj) = lambda (d_i N_m, d_j N_n) + mu (d_j N_m, d_i N_n)
 *               + mu delta_ij sum_a (d_a N_m, d_a N_n)
 */
class DenseProduct {
public:
  using Stiffness = Eigen::Matrix<double, 24, 24>;

  explicit DenseProduct(double edge) {
    for (int m = 0; m < 8; ++m)
      for (int n = 0; n < 8; ++n)
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) {
            _lambda(3 * m + i, 3 * n + j) = edge * integral(m, i, n, j);
            _mu(3 * m + i, 3 * n + j) = edge * integral(m, j, n, i);
            for (int a = 0; i == j && a < 3; ++a)
              _mu(3 * m + i, 3 * n + j) += edge * integral(m, a, n, a);
          }
  }

  Stiffness stiffness(const Lame &material) const { return material.lambda * _lambda + material.mu * _mu; }

  static void Apply(const Stiffness &K, const double *x, double *y) {
    Eigen::Map<Eigen::Matrix<double, 24, 1>>(y).noalias() = K * Eigen::Map<const Eigen::Matrix<double, 24, 1>>(x);
  }

private:
  // Integral of d_i N_m d_j N_n over the unit cube, a product over the axes.
  static double integral(int m, int i, int n, int j) {
    double product = 1;
    for (int axis = 0; axis < 3; ++axis) {
      const int a = cornerOffset[m][axis], b = cornerOffset[n][axis];
      const double slopeA = a ? 1 : -1, slopeB = b ? 1 : -1;
      if (axis == i && axis == j)
        product *= slopeA * slopeB;
      else if (axis == i)
        product *= slopeA / 2;
      else if (axis == j)
        product *= slopeB / 2;
      else
        product *= a == b ? 1. / 3 : 1. / 6;
    }
    return product;
  }

  Stiffness _lambda, _mu; // K for (lambda, mu) = (1, 0) and (0, 1)
};

//! The diagonal of K, the same for all 24 degrees of freedom.
inline double elementDiagonal(const Lame &material, double edge) {
  return edge * (material.lambda + 4 * material.mu) / 9;
}

#endif
