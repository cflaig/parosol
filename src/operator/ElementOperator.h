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

#ifndef PAROSOL_ELEMENT_OPERATOR_H
#define PAROSOL_ELEMENT_OPERATOR_H

#include "Config.h"
#include <Eigen/Core>

/* Product with the 24x24 stiffness matrix K of a cubic trilinear element with
 * isotropic material, using the symmetries of the cube.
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
 * two numbers each remain (see Apply). Cost: two transforms (144 additions)
 * and the blocks (20 multiplications, 25 additions), instead of 1152
 * operations for the dense product.
 */
class ElementOperator {
public:
  //! The numbers of the four kinds of blocks. Linear in the matrix K.
  struct Coefficients {
    double diag[2], off[2]; // parity 000 and 111
    double sum, diff;       // parity with one bit set
    double pair, single;    // parity with two bits set
  };

  explicit ElementOperator(const Eigen::Matrix<double, 24, 24> &K) {
    // B_p(i, j) = (H K H)(mode(p, i), mode(p, j)) / 64, as H H = 8 I.
    auto block = [&](int p, int i, int j) {
      double b = 0;
      for (int m = 0; m < 8; ++m)
        for (int n = 0; n < 8; ++n)
          b += sign(mode(p, i), m) * sign(mode(p, j), n) *
               K(3 * kNode[m] + i, 3 * kNode[n] + j);
      return b / 64;
    };
    for (int p : {0, 7}) {
      _k.off[p / 7] = block(p, 0, 1);
      _k.diag[p / 7] = block(p, 0, 0) - block(p, 0, 1);
    }
    _k.sum = (block(1, 1, 1) + block(1, 1, 2)) / 2;
    _k.diff = (block(1, 1, 1) - block(1, 1, 2)) / 2;
    _k.pair = block(6, 1, 1);
    _k.single = block(6, 0, 0);
  }

  const Coefficients &coefficients() const { return _k; }

  //! y = K x for the 24 nodal displacements in element node order.
  PAROSOL_ALWAYS_INLINE void Apply(const double *x, double *y) const {
    Apply(_k, x, y);
  }

  //! y = (s A + t B) x. The 8 numbers are combined before the product, which
  //! costs 16 multiplications and 8 additions.
  PAROSOL_ALWAYS_INLINE static void
  ApplySum(double s, const ElementOperator &A, double t, const ElementOperator &B, const double *x,
           double *y) {
    const Coefficients &a = A._k, &b = B._k;
    const Coefficients k = {{s * a.diag[0] + t * b.diag[0], s * a.diag[1] + t * b.diag[1]},
                            {s * a.off[0] + t * b.off[0], s * a.off[1] + t * b.off[1]},
                            s * a.sum + t * b.sum,
                            s * a.diff + t * b.diff,
                            s * a.pair + t * b.pair,
                            s * a.single + t * b.single};
    Apply(k, x, y);
  }

  PAROSOL_ALWAYS_INLINE static void Apply(const Coefficients &k, const double *x,
                                                          double *y) {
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
  // Element node for position m = x + 2y + 4z (see setcoord).
  static constexpr int kNode[8] = {0, 1, 3, 2, 4, 5, 7, 6};

  static constexpr int mode(int p, int c) { return p ^ (1 << c); }
  static double sign(int s, int m) {
    return __builtin_parity(s & m) ? -1 : 1;
  }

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

  Coefficients _k;
};

/*! The same product with the dense matrix, as a reference. Both classes have the
 * same functions and can take each other's place as a template argument. */
class DenseElementOperator {
public:
  explicit DenseElementOperator(const Eigen::Matrix<double, 24, 24> &K) : _K(K) {}

  void Apply(const double *x, double *y) const { Output(y).noalias() = _K * Input(x); }

  static void ApplySum(double s, const DenseElementOperator &a, double t,
                       const DenseElementOperator &b, const double *x, double *y) {
    Output(y).noalias() = s * (a._K * Input(x));
    Output(y).noalias() += t * (b._K * Input(x));
  }

private:
  using Output = Eigen::Map<Eigen::Matrix<double, 24, 1>>;
  using Input = Eigen::Map<const Eigen::Matrix<double, 24, 1>>;
  Eigen::Matrix<double, 24, 24> _K;
};

#endif /* PAROSOL_ELEMENT_OPERATOR_H */
