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

#ifndef PAROSOL_BOUNDARY_SET_H
#define PAROSOL_BOUNDARY_SET_H

#include "Config.h"
#include <vector>

//! Values on some of the local degrees of freedom (3 * node + direction).
struct DofValues {
  std::vector<t_index> dof;
  std::vector<double> value;

  size_t size() const { return dof.size(); }
};

//! Boundary conditions of the nodes owned by this rank.
struct BoundarySet {
  DofValues fixed;  //!< prescribed displacements
  DofValues loaded; //!< nodal forces
};

#endif
