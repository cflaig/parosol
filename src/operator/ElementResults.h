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

#include "ElementState.h"
#include <Eigen/Core>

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

  const GridGeometry &g = grid.geometry();
  traversal.gather(displacement, [&](t_index e, double w, const double *local) {
    const ElementState state(local, g.voxelSize[0], g.lame(w));
    r.vonMises[e] = state.vonMises();
    r.energyDensity[e] = state.energyDensity;
    r.effectiveStrain[e] = state.effectiveStrain(g.modulus(w));
    for (int i = 0; i < 6; ++i) {
      r.stress[6 * Eigen::Index(e) + i] = state.stress[i];
      r.strain[6 * Eigen::Index(e) + i] = state.strain[i];
    }
  });
  return r;
}

#endif
