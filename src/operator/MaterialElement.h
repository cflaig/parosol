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

#ifndef PAROSOL_MATERIAL_ELEMENT_H
#define PAROSOL_MATERIAL_ELEMENT_H

#include "ElementOperator.h"
#include "GridGeometry.h"
#include "Material.h"
#include "Toolbox.h"
#include "fem.h"

#include <Eigen/Core>
#include <variant>

/* The stiffness of an element from the number w that a node stores for its
 * material (MaterialForm), for each form one class with the same functions:
 *
 *   double Apply(w, x, y):    the product is the returned number times y;
 *   double Diagonal(w, y):    the same for the diagonal.
 *
 * Operator is ElementOperator or DenseElementOperator.
 */

using ElementMatrix = Eigen::Matrix<double, 24, 24>;

inline ElementMatrix elementMatrix(const GridGeometry &geometry, double modulus, double poissonRatio) {
  const double material[2] = {modulus, poissonRatio};
  double coordinates[24];
  setcoord(geometry.voxelSize, coordinates);
  ElementMatrix K;
  Stiffness_Matrix(material, 2, 8, 24, 3, 8, 6, coordinates, K.data());
  return K;
}

//! w is Young's modulus, Poisson's ratio is the same everywhere: w K.
template <class Operator> class ModulusElement {
public:
  explicit ModulusElement(const GridGeometry &geometry)
      : ModulusElement(elementMatrix(geometry, 1, geometry.poissonRatio)) {}

  PAROSOL_ALWAYS_INLINE double Apply(double w, const double *x, double *y) const {
    _unit.Apply(x, y);
    return w;
  }
  double Diagonal(double w, double *y) const {
    Eigen::Map<Eigen::Matrix<double, 24, 1>>(y).noalias() = _diagonal;
    return w;
  }

private:
  explicit ModulusElement(const ElementMatrix &K) : _unit(K), _diagonal(K.diagonal()) {}
  Operator _unit; // for Young's modulus 1
  Eigen::Matrix<double, 24, 1> _diagonal;
};

//! w holds the Lame constants: lambda K_lambda + mu K_mu.
template <class Operator> class LameElement {
public:
  explicit LameElement(const GridGeometry &geometry)
      : LameElement(elementMatrix(geometry, 2.5, 0.25), elementMatrix(geometry, 2, 0)) {}

  PAROSOL_ALWAYS_INLINE double Apply(double w, const double *x, double *y) const {
    const Lame m = unpack(w);
    Operator::ApplySum(m.lambda, _lambda, m.mu, _mu, x, y);
    return 1;
  }
  double Diagonal(double w, double *y) const {
    const Lame m = unpack(w);
    Eigen::Map<Eigen::Matrix<double, 24, 1>>(y).noalias() = m.lambda * _lambdaDiagonal + m.mu * _muDiagonal;
    return 1;
  }

private:
  // Matrices for (lambda, mu) = (1, 1) and (0, 1)
  LameElement(const ElementMatrix &both, const ElementMatrix &mu)
      : _lambda(both - mu), _mu(mu), _lambdaDiagonal((both - mu).diagonal()), _muDiagonal(mu.diagonal()) {}
  Operator _lambda, _mu; // for (lambda, mu) = (1, 0) and (0, 1)
  Eigen::Matrix<double, 24, 1> _lambdaDiagonal, _muDiagonal;
};

//! One of the four combinations. std::visit calls a loop that is compiled for each.
using MaterialElement = std::variant<ModulusElement<ElementOperator>, LameElement<ElementOperator>,
                                     ModulusElement<DenseElementOperator>, LameElement<DenseElementOperator>>;

//! The only place that chooses. dense: with the dense element matrix.
inline MaterialElement makeMaterialElement(const GridGeometry &geometry, bool dense) {
  const bool lame = geometry.material == MaterialForm::Lame;
  if (dense)
    return lame ? MaterialElement(LameElement<DenseElementOperator>(geometry))
                : MaterialElement(ModulusElement<DenseElementOperator>(geometry));
  return lame ? MaterialElement(LameElement<ElementOperator>(geometry))
              : MaterialElement(ModulusElement<ElementOperator>(geometry));
}

#endif
