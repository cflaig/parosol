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
  const int rank = coarse.halo().rank(), parts = threads::partsFor(fine.nrOwned(), 4096);
  const std::vector<Node> &nodes = fine.nodes();
  std::vector<std::vector<Node>> remote(parts); // sums for elements of other ranks
  threads::forEachPart(parts, [&](int part) {
    auto start = [&](int p) { // all children of an element
      t_index i = t_index(size_t(fine.nrOwned()) * p / parts);
      while (i > 0 && i < fine.nrOwned() && Curve::parent(nodes[i].key) == Curve::parent(nodes[i - 1].key))
        ++i;
      return i;
    };
    const t_index end = start(part + 1);
    t_index position = 0;
    for (t_index i = start(part); i < end;) {
      Node sum{Curve::parent(nodes[i].key), 0};
      for (; i < end && Curve::parent(nodes[i].key) == sum.key; ++i)
        if (nodes[i].isElement())
          sum.w = addMaterials(form, sum.w, nodes[i].w);
      if (!sum.isElement())
        continue;
      if (coarse.ranges().owner(sum.key) == rank)
        position = coarse.addMaterial(sum, position);
      else
        remote[part].push_back(sum);
    }
  });
  for (int p = 1; p < parts; ++p)
    remote[0].insert(remote[0].end(), remote[p].begin(), remote[p].end());
  for (const Node &node : sendToOwner(remote[0], coarse.ranges(), [](const Node &n) { return n.key; }))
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
