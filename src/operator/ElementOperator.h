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
      _all[p / 7].off = block(p, 0, 1);
      _all[p / 7].diag = block(p, 0, 0) - block(p, 0, 1);
    }
    _oneBit.sum = (block(1, 1, 1) + block(1, 1, 2)) / 2;
    _oneBit.diff = (block(1, 1, 1) - block(1, 1, 2)) / 2;
    _twoBits.pair = block(6, 1, 1);
    _twoBits.single = block(6, 0, 0);
  }

  //! y = K x for the 24 nodal displacements in element node order. Without the
  //! attribute, compilers stop inlining it once several traversals call it,
  //! which makes the solver about 10 % slower.
  __attribute__((always_inline)) inline void Apply(const double *x, double *y) const {
    double u[3][8], v[3][8];
    for (int m = 0; m < 8; ++m)
      for (int c = 0; c < 3; ++c)
        u[c][m] = x[3 * kNode[m] + c];
    for (auto &component : u)
      Hadamard(component);

    // Each entry of v belongs to exactly one parity and is set once below.
    // Parity 000 and 111: diag on each component plus off times their sum.
    for (int p : {0, 7}) {
      const Isotropic &k = _all[p / 7];
      const double t = k.off * (u[0][mode(p, 0)] + u[1][mode(p, 1)] + u[2][mode(p, 2)]);
      for (int c = 0; c < 3; ++c)
        v[c][mode(p, c)] = k.diag * u[c][mode(p, c)] + t;
    }
#pragma GCC unroll 3
    for (int a = 0; a < 3; ++a) {
      const int i = (a + 1) % 3, j = (a + 2) % 3;
      // Only bit a set: component a is a translation; i and j couple.
      int p = 1 << a;
      const double &ui = u[i][mode(p, i)], &uj = u[j][mode(p, j)];
      const double s = _oneBit.sum * (ui + uj), d = _oneBit.diff * (ui - uj);
      v[a][mode(p, a)] = 0;
      v[i][mode(p, i)] = s + d;
      v[j][mode(p, j)] = s - d;
      // Only bit a clear: i - j is a rotation; i + j and a are stiff.
      p = 7 ^ (1 << a);
      const double r = _twoBits.pair * (u[i][mode(p, i)] + u[j][mode(p, j)]);
      v[a][mode(p, a)] = _twoBits.single * u[a][mode(p, a)];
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

  struct Isotropic { double diag, off; };
  Isotropic _all[2];                          // parity 000, 111
  struct { double sum, diff; } _oneBit;       // parity with one bit set
  struct { double pair, single; } _twoBits;   // parity with two bits set
};

#endif /* PAROSOL_ELEMENT_OPERATOR_H */
