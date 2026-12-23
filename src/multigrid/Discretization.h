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

#ifndef PAROSOL_DISCRETIZATION_H
#define PAROSOL_DISCRETIZATION_H

#include "CornerSearch.h"
#include "ElasticityOperator.h"
#include "Grid.h"
#include "MlCycle.h"
#include "MortonMultigrid.h"

#include <memory>
#include <vector>

/*! A supported combination of curve, element traversal and transfer. The
 * coarsening factor is the radix of the curve. coarsen(grid) must exist.
 */
template <class Curve_, class Traversal_, class Transfer_> struct Discretization {
  using Curve = Curve_;
  using Grid = ::Grid<Curve>;
  using Traversal = Traversal_;
  using Transfer = Transfer_;
  using Operator = ElasticityOperator<Grid, Traversal>;
};

using MortonDiscretization = Discretization<Morton, CornerSearch, MortonTransfer>;

/*! Builds up to maxLevels coarse levels below grid. Coarsening ends when a
 * grid is only two elements thick.
 */
template <class D>
std::vector<CoarseLevel> buildCoarseLevels(typename D::Grid &grid, int maxLevels,
                                           bool denseElement) {
  std::vector<CoarseLevel> levels;
  typename D::Grid *fine = &grid;
  for (int i = 0; i < maxLevels; ++i) {
    auto coarse = std::make_shared<typename D::Grid>(coarsen(*fine));
    auto matrix = std::make_unique<typename D::Operator>(*coarse, denseElement);
    PCOUT(coarse->halo().rank(), *matrix)
    auto transfer = std::make_unique<typename D::Transfer>(*fine, *coarse);
    fine = coarse.get();
    levels.push_back({std::move(coarse), std::move(matrix), std::move(transfer)});
    const t_coord *size = fine->geometry().global;
    if (size[0] == 2 || size[1] == 2 || size[2] == 2)
      break;
  }
  return levels;
}

#endif
