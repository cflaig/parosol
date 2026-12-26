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

#include "ElementProduct.h"
#include "GridGeometry.h"
#include "Material.h"

#include <variant>

/* The stiffness of an element from the number w that a node stores for its
 * material (MaterialForm), for each form one class with the same functions:
 *
 *   double Apply(w, x, y):  the product is the returned number times y;
 *   double Diagonal(w):     the diagonal, a constant.
 *
 * Product is SymmetricProduct or DenseProduct.
 */

//! w is Young's modulus, Poisson's ratio is the same everywhere: one matrix, scaled.
template <class Product> class ModulusElement {
public:
  explicit ModulusElement(const GridGeometry &g)
      : _unit(Product(g.voxelSize[0]).stiffness(Lame::of(1, g.poissonRatio))),
        _diagonal(elementDiagonal(Lame::of(1, g.poissonRatio), g.voxelSize[0])) {}

  PAROSOL_ALWAYS_INLINE double Apply(double w, const double *x, double *y) const {
    Product::Apply(_unit, x, y);
    return w;
  }
  double Diagonal(double w) const { return w * _diagonal; }

private:
  typename Product::Stiffness _unit; // for Young's modulus 1
  double _diagonal;
};

//! w holds the Lame constants: every element has its own matrix.
template <class Product> class LameElement {
public:
  explicit LameElement(const GridGeometry &g) : _product(g.voxelSize[0]), _h(g.voxelSize[0]) {}

  PAROSOL_ALWAYS_INLINE double Apply(double w, const double *x, double *y) const {
    Product::Apply(_product.stiffness(unpack(w)), x, y);
    return 1;
  }
  double Diagonal(double w) const { return elementDiagonal(unpack(w), _h); }

private:
  Product _product;
  double _h;
};

//! One of the four combinations. std::visit calls a loop that is compiled for each.
using MaterialElement = std::variant<ModulusElement<SymmetricProduct>, LameElement<SymmetricProduct>,
                                     ModulusElement<DenseProduct>, LameElement<DenseProduct>>;

//! The only place that chooses. dense: with the dense element matrix.
inline MaterialElement makeMaterialElement(const GridGeometry &geometry, bool dense) {
  const bool lame = geometry.material == MaterialForm::Lame;
  if (dense)
    return lame ? MaterialElement(LameElement<DenseProduct>(geometry))
                : MaterialElement(ModulusElement<DenseProduct>(geometry));
  return lame ? MaterialElement(LameElement<SymmetricProduct>(geometry))
              : MaterialElement(ModulusElement<SymmetricProduct>(geometry));
}

#endif
