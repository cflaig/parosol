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

#ifndef PAROSOL_MATERIAL_H
#define PAROSOL_MATERIAL_H

#include <cstdint>
#include <cstring>

//! Isotropic linear elastic material by its Lame constants.
struct Lame {
  double lambda = 0, mu = 0;

  static Lame of(double modulus, double poissonRatio) {
    return {modulus * poissonRatio / ((1 + poissonRatio) * (1 - 2 * poissonRatio)),
            modulus / (2 * (1 + poissonRatio))};
  }
  double modulus() const { return mu * (3 * lambda + 2 * mu) / (lambda + mu); }
  double poissonRatio() const { return lambda / (2 * (lambda + mu)); }
};

/*! Meaning of the 8 bytes that a node stores for its element (Node::w).
 *
 * If all elements have the same Poisson's ratio, they are Young's modulus.
 * Otherwise they hold both Lame constants in single precision, so a second
 * constant needs no memory. The stiffness is linear in either form, hence a
 * coarse element gets the mean of its children. mu takes the half with the
 * sign and the exponent: the number is positive exactly if mu is.
 */
enum class MaterialForm { Modulus, Lame };

inline double pack(const Lame &material) {
  const float mu = float(material.mu), lambda = float(material.lambda);
  std::uint32_t high, low;
  std::memcpy(&high, &mu, 4);
  std::memcpy(&low, &lambda, 4);
  const std::uint64_t bits = std::uint64_t(high) << 32 | low;
  double w;
  std::memcpy(&w, &bits, 8);
  return w;
}

inline Lame unpack(double w) {
  std::uint64_t bits;
  std::memcpy(&bits, &w, 8);
  const std::uint32_t high = std::uint32_t(bits >> 32), low = std::uint32_t(bits);
  float mu, lambda;
  std::memcpy(&mu, &high, 4);
  std::memcpy(&lambda, &low, 4);
  return {lambda, mu};
}

//! Sum of two materials in the same form.
inline double addMaterials(MaterialForm form, double a, double b) {
  if (form == MaterialForm::Modulus)
    return a + b;
  const Lame x = unpack(a), y = unpack(b);
  return pack({x.lambda + y.lambda, x.mu + y.mu});
}

inline double divideMaterial(MaterialForm form, double a, double divisor) {
  if (form == MaterialForm::Modulus)
    return a / divisor;
  const Lame x = unpack(a);
  return pack({x.lambda / divisor, x.mu / divisor});
}

#endif
