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

#include "Types.h"
#include <vector>

/*! The numbers of the nodes in the output, from 1 on. Those of a rank follow each
 * other in the order of its nodes, so only the ghosts need memory. */
class GlobalNodeIds {
public:
  //! Collective.
  template <class Grid>
  explicit GlobalNodeIds(const Grid &grid)
      : _first(grid.nodeOffset() + 1), _owned(grid.nrOwned()),
        _ghosts(grid.halo().ghostValues([&](t_index i) { return grid.nodeOffset() + 1 + long(i); })) {}

  //! node: local index, also of a ghost.
  long operator()(t_index node) const { return node < _owned ? _first + long(node) : _ghosts[node - _owned]; }

private:
  long _first;
  t_index _owned;
  std::vector<long> _ghosts;
};

#endif
