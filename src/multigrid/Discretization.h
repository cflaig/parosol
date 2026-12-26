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

#include <algorithm>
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

/*! Sets the material of the coarse elements to the mean of their children,
 * like coarsen, but for grids that exist. Every coarse element has a child.
 */
template <class Curve> void updateMaterial(const Grid<Curve> &fine, Grid<Curve> &coarse) {
  constexpr int children = Curve::radix * Curve::radix * Curve::radix;
  const MaterialForm form = fine.geometry().material;
  coarse.clearMaterials();
  std::vector<Node> remote; // sums for elements of other ranks
  const int rank = coarse.halo().rank();
  Node sum{-1, 0};
  t_index position = 0;
  auto flush = [&] {
    if (sum.key < 0)
      return;
    if (coarse.ranges().owner(sum.key) == rank)
      position = coarse.addMaterial(sum, position);
    else
      remote.push_back(sum);
  };
  fine.forEachElement([&](t_index, t_index i, double w) {
    const t_octree_key parent = Curve::parent(fine.nodes()[i].key);
    if (parent != sum.key) {
      flush();
      sum = {parent, 0};
    }
    sum.w = addMaterials(form, sum.w, w);
  });
  flush();
  for (const Node &node : sendToOwner(remote, coarse.ranges(), [](const Node &n) { return n.key; }))
    coarse.addMaterial(node, 0);
  coarse.divideMaterials(children);
}

/*! Builds up to maxLevels coarse levels below the grid of finest, which must
 * outlive them. Coarsening ends before a grid gets only one element thick.
 */
template <class D>
std::vector<CoarseLevel> buildCoarseLevels(typename D::Operator &finest, int maxLevels,
                                           bool denseElement) {
  std::vector<CoarseLevel> levels;
  typename D::Operator *fine = &finest;
  for (int i = 0; i < maxLevels; ++i) {
    auto coarse = std::make_shared<typename D::Grid>(coarsen(fine->grid()));
    auto matrix = std::make_unique<typename D::Operator>(*coarse, denseElement);
    PCOUT(coarse->halo().rank(), *matrix)
    auto transfer =
        std::make_unique<typename D::Transfer>(fine->traversal(), fine->grid(), *coarse);
    // The operators keep their address when the level is moved.
    auto update = [fine, grid = coarse.get(), op = matrix.get()] {
      updateMaterial(fine->grid(), *grid);
      op->MaterialChanged();
    };
    fine = matrix.get();
    const t_coord *size = coarse->geometry().global;
    const bool last = std::any_of(size, size + 3, [](t_coord n) {
      return n > 1 && n <= t_coord(D::Curve::radix);
    });
    levels.push_back({std::move(coarse), std::move(matrix), std::move(transfer), std::move(update)});
    if (last)
      break;
  }
  return levels;
}

#endif
