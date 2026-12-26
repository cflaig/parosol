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

#ifndef PAROSOL_ELEMENT_RESULTS_H
#define PAROSOL_ELEMENT_RESULTS_H

#include "Toolbox.h"
#include "fem.h"
#include <Eigen/Core>
#include <cmath>

//! Stresses and strains at the element centres, in element order.
struct ElementResults {
  Eigen::VectorXd vonMises;
  Eigen::VectorXd energyDensity;
  Eigen::VectorXd effectiveStrain;
  Eigen::VectorXd stress; //!< 6 per element: xx, yy, zz, xy, yz, xz
  Eigen::VectorXd strain; //!< the same with engineering shear strains
};

template <class Grid, class Traversal>
ElementResults computeElementResults(Grid &grid, const Traversal &traversal,
                                     Eigen::VectorXd &displacement) {
  grid.halo().import(displacement);

  const Eigen::Index elements = grid.nrElements();
  ElementResults r;
  r.vonMises.resize(elements);
  r.energyDensity.resize(elements);
  r.effectiveStrain.resize(elements);
  r.stress.resize(6 * elements);
  r.strain.resize(6 * elements);

  double coordinates[24];
  setcoord(grid.geometry().voxelSize, coordinates);
  traversal.gather(displacement, [&](t_index e, double w, double *local) {
    const double modulus = grid.geometry().modulus(w);
    double material[2] = {modulus, grid.geometry().poissonRatioOf(w)};
    double strain[7], stress[7], sigma, theta;
    Element_Stress(material, 2, 8, 24, 3, 1, 6, coordinates, local, strain, stress, &sigma,
                   &theta);
    r.vonMises[e] = stress[6];
    r.energyDensity[e] = strain[6];
    r.effectiveStrain[e] = std::sqrt(2 * strain[6] / modulus);
    for (int i = 0; i < 6; ++i) {
      r.stress[6 * Eigen::Index(e) + i] = stress[i];
      r.strain[6 * Eigen::Index(e) + i] = strain[i];
    }
  });
  return r;
}

#endif
