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

#ifndef PAROSOL_GLOBAL_NODE_IDS_H
#define PAROSOL_GLOBAL_NODE_IDS_H

#include <Eigen/Core>

//! Global one-based output index of each node, in the first of its 3 values.
template <class Grid> Eigen::VectorXd globalNodeIds(Grid &grid) {
  Eigen::VectorXd ids = Eigen::VectorXd::Zero(grid.nrDofs());
  for (Eigen::Index i = 0; i < Eigen::Index(grid.nrOwned()); ++i)
    ids[3 * i] = i + grid.nodeOffset() + 1;
  // Only now, as the import may overwrite the ghosts at once.
  grid.halo().startImport(ids);
  grid.halo().finishImport();
  return ids;
}

#endif
