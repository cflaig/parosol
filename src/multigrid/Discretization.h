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

#include "MortonTraversal.h"
#include "ElasticityOperator.h"
#include "Families.h"
#include "Grid.h"
#include "Log.h"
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

using MortonDiscretization = Discretization<Morton, MortonTraversal, MortonTransfer>;

/*! Sets the material of the coarse elements to the mean of their children,
 * like coarsen, but for grids that exist. Every coarse element has a child.
 */
template <class Curve> void updateMaterial(const Grid<Curve> &fine, Grid<Curve> &coarse) {
  constexpr int children = Curve::radix * Curve::radix * Curve::radix;
  const MaterialForm form = fine.geometry().material;
  const int rank = coarse.halo().rank(), parts = familyParts(fine);
  const std::vector<Node> &nodes = fine.nodes();
  coarse.replaceMaterials(children, [&](auto add) {
    std::vector<std::vector<Node>> remote(parts); // sums for elements of other ranks
    std::vector<t_index> position(parts);         // of the last sum
    forEachFamily(fine, parts, [&](int part, t_index first, t_index end) {
      Node sum{Curve::parent(nodes[first].key), 0};
      for (t_index i = first; i < end; ++i)
        if (nodes[i].isElement())
          sum.w = addMaterials(form, sum.w, nodes[i].w);
      if (!sum.isElement())
        return;
      if (coarse.ranges().owner(sum.key) == rank)
        position[part] = add(sum, position[part]);
      else
        remote[part].push_back(sum);
    });
    for (int p = 1; p < parts; ++p)
      remote[0].insert(remote[0].end(), remote[p].begin(), remote[p].end());
    for (const Node &node : sendToOwner(remote[0], coarse.ranges(), [](const Node &n) { return n.key; }))
      add(node, 0);
  });
}

/*! Builds up to maxLevels coarse levels below the grid of finest, which must
 * outlive them. Coarsening ends with a grid that has 2 to Curve::radix elements
 * along an axis. An axis that is one element thick does not count, so a thin
 * body can have coarse grids with one layer of elements.
 */
template <class D>
std::vector<CoarseLevel> buildCoarseLevels(typename D::Operator &finest, int maxLevels,
                                           bool denseElement) {
  std::vector<CoarseLevel> levels;
  typename D::Operator *fine = &finest;
  for (int i = 0; i < maxLevels; ++i) {
    auto coarse = std::make_shared<typename D::Grid>(coarsen(fine->grid()));
    auto matrix = std::make_unique<typename D::Operator>(*coarse, denseElement);
    Log() << *matrix;
    auto transfer =
        std::make_unique<typename D::Transfer>(fine->traversal(), fine->grid(), *coarse);
    // The operators keep their address when the level is moved.
    auto update = [fine, grid = coarse.get(), op = matrix.get()] {
      updateMaterial(fine->grid(), *grid);
      Eigen::VectorXd work;
      op->MaterialChanged(work);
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
