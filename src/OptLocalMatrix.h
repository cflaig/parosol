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

#ifndef OPTLOCALMATRIX_H
#define OPTLOCALMATRIX_H

#include <Eigen/Core>
#include <type_traits>

#ifndef PAROSOL_ELEMENT_LANES
#define PAROSOL_ELEMENT_LANES 0
#endif

//! Elements per SIMD batch: Eigen's packet size for double (2 for SSE2 and
//! NEON, 4 for AVX, 8 for AVX-512) unless PAROSOL_ELEMENT_LANES is set.
constexpr int kElementLanes = PAROSOL_ELEMENT_LANES > 0
                                  ? PAROSOL_ELEMENT_LANES
                                  : Eigen::internal::packet_traits<double>::size;
using ElementLanes = Eigen::Array<double, kElementLanes, 1>;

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
 *
 * The same sequence of operations applies to every element, so Apply also
 * takes batches with one SIMD lane per element (ElementLanes).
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

  //! y = K x for the 24 nodal displacements in element node order.
  void Apply(const double *x, double *y) const { Apply<double>(x, y, 1.0); }

  /** y = s K x for a batch of elements. V holds one value per element (lane),
   *  e.g. double or Eigen::Array<double, W, 1>; s scales K per lane. */
  template <class V> void Apply(const V *x, V *y, const V &s) const {
    const V diag[2] = {s * _all[0].diag, s * _all[1].diag};
    const V off[2] = {s * _all[0].off, s * _all[1].off};
    const V sum = s * _oneBit.sum, diff = s * _oneBit.diff;
    const V pair = s * _twoBits.pair, single = s * _twoBits.single;

    V u[3][8], v[3][8];
    for (int m = 0; m < 8; ++m)
      for (int c = 0; c < 3; ++c)
        u[c][m] = x[3 * kNode[m] + c];
    for (auto &component : u)
      Hadamard(component);

    // Each entry of v belongs to exactly one parity and is set once below.
    // Parity 000 and 111: diag on each component plus off times their sum.
    for (int p : {0, 7}) {
      const V t = off[p / 7] * (u[0][mode(p, 0)] + u[1][mode(p, 1)] + u[2][mode(p, 2)]);
      for (int c = 0; c < 3; ++c)
        v[c][mode(p, c)] = diag[p / 7] * u[c][mode(p, c)] + t;
    }
#pragma GCC unroll 3
    for (int a = 0; a < 3; ++a) {
      const int i = (a + 1) % 3, j = (a + 2) % 3;
      // Only bit a set: component a is a translation; i and j couple.
      int p = 1 << a;
      const V &ui = u[i][mode(p, i)], &uj = u[j][mode(p, j)];
      const V sm = sum * (ui + uj), df = diff * (ui - uj);
      v[a][mode(p, a)] = Zero<V>();
      v[i][mode(p, i)] = sm + df;
      v[j][mode(p, j)] = sm - df;
      // Only bit a clear: i - j is a rotation; i + j and a are stiff.
      p = 7 ^ (1 << a);
      const V r = pair * (u[i][mode(p, i)] + u[j][mode(p, j)]);
      v[a][mode(p, a)] = single * u[a][mode(p, a)];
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

  template <class V> static V Zero() {
    if constexpr (std::is_arithmetic_v<V>) return V(0);
    else return V::Zero();
  }

  // Unnormalized in-place Walsh-Hadamard transform of 8 values.
  template <class V> static void Hadamard(V v[8]) {
#pragma GCC unroll 3
    for (int h = 1; h < 8; h *= 2)
#pragma GCC unroll 8
      for (int m = 0; m < 8; ++m)
        if (!(m & h)) {
          const V a = v[m], b = v[m + h];
          v[m] = a + b;
          v[m + h] = a - b;
        }
  }

  struct Isotropic { double diag, off; };
  Isotropic _all[2];                          // parity 000, 111
  struct { double sum, diff; } _oneBit;       // parity with one bit set
  struct { double pair, single; } _twoBits;   // parity with two bits set
};

#endif /* OPTLOCALMATRIX_H */
