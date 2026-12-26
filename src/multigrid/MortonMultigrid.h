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

#ifndef PAROSOL_MORTON_MULTIGRID_H
#define PAROSOL_MORTON_MULTIGRID_H

#include "MortonTraversal.h"
#include "Grid.h"
#include "KeySearch.h"
#include "Morton.h"
#include "Threads.h"
#include "Transfer.h"

#include <vector>

/*! Calls visit(key) for the 1, 2, 4 or 8 coarse nodes that interpolate a fine
 * node. The parent comes first. All have the same weight, 1 / their number.
 */
template <class Visit> void forEachCoarseNode(t_octree_key fine, Visit visit) {
  const t_octree_key parent = Morton::parent(fine);
  const unsigned child = Morton::childPosition(fine);
  const t_octree_key dx = Morton::incX(parent) ^ parent, dy = Morton::incY(parent) ^ parent,
                     dz = Morton::incZ(parent) ^ parent;
  for (unsigned i = 0; i < 8; ++i)
    if ((i & ~child) == 0)
      visit(parent ^ (i & 1 ? dx : 0) ^ (i & 2 ? dy : 0) ^ (i & 4 ? dz : 0));
}

//! The grid that merges 2x2x2 elements into one with their mean material.
Grid<Morton> coarsen(const Grid<Morton> &fine);

/*! Searches the coarse nodes by key, stores nothing. The parents of the fine
 * nodes are sorted, and the other coarse nodes follow behind the parent.
 */
class MortonTransfer : public Transfer {
public:
  MortonTransfer(const MortonTraversal &, Grid<Morton> &fine, Grid<Morton> &coarse);

  void Restrict(const Eigen::VectorXd &fine, Eigen::VectorXd &coarse) override;
  void Prolongate(Eigen::VectorXd &coarse, Eigen::VectorXd &fine) override;

private:
  // visit(fine node, coarse node, weight) for the piece of a thread
  template <class Visit> void forEachPairOf(int part, Visit visit) const;

  Grid<Morton> &_fine, &_coarse;
  std::vector<t_index> _firstFine;   // node of the piece of every thread, and the end
  std::vector<t_index> _firstCoarse; // the parent of that node
  SharedSum _sum;                    // to the coarse nodes
};

#endif
