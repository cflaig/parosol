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

#ifndef PAROSOL_CORNER_SEARCH_H
#define PAROSOL_CORNER_SEARCH_H

#include "Grid.h"
#include "KeySearch.h"
#include "Morton.h"
#include "SearchStats.h"
#include <Eigen/Core>

/*! Element traversal of a Morton grid that searches the corners by key.
 *
 * It stores nothing per element. A traversal visits the elements of this rank
 * in key order and moves values between nodal vectors and elements. Kernels
 * get only local values, never node indices:
 *
 *  - apply(x, y, kernel):   y += s * out, with
 *                           s = kernel(element, material, in[24], out[24]);
 *  - gather(x, kernel):     kernel(element, material, in[24]);
 *  - gatherParts(x, make): gather with kernel = make(part, first node, first element)
 *                           for each piece of the elements that a thread visits in order,
 *                           with part from 0 to parts() - 1;
 *  - scatter(y, kernel):    y += s * out, s = kernel(element, material, out[24]);
 *  - connectivity(visit):   visit(element, corners[8]), for output.
 *
 * Local values are ordered by corner, then direction. The ghosts of x must be
 * up to date, and contributions to ghosts of y have to be exported.
 */
class CornerSearch {
public:
  template <class Grid>
  explicit CornerSearch(const Grid &grid)
      : _nodes(grid.nodes()), _owned(grid.nrOwned()), _level(grid.geometry().global[0]) {
    static_assert(std::is_same<typename Grid::Curve, Morton>::value,
                  "CornerSearch relies on increasing Morton keys of the corners");
  }

  template <class Kernel>
  void apply(const Eigen::VectorXd &x, Eigen::VectorXd &y, Kernel kernel) const {
    const double *from = x.data();
    double *to = y.data();
    forEach([&](t_index element, double w, const t_index *corner) {
      double in[24], out[24];
      load(from, corner, in);
      const double s = kernel(element, w, in, out);
      add(to, corner, out, s);
    });
  }

  template <class Kernel> void gather(const Eigen::VectorXd &x, Kernel kernel) const {
    forEach([&](t_index element, double w, const t_index *corner) {
      double in[24];
      load(x.data(), corner, in);
      kernel(element, w, in);
    });
  }

  //! This traversal has no threads.
  int parts() const { return 1; }
  template <class Make> void gatherParts(const Eigen::VectorXd &x, Make make) const {
    gather(x, make(0, 0, 0));
  }

  template <class Kernel> void scatter(Eigen::VectorXd &y, Kernel kernel) const {
    forEach([&](t_index element, double w, const t_index *corner) {
      double out[24];
      const double s = kernel(element, w, out);
      add(y.data(), corner, out, s);
    });
  }

  template <class Visit> void connectivity(Visit visit) const {
    forEach([&](t_index element, double, const t_index *corner) { visit(element, corner); });
  }

private:
  static void load(const double *v, const t_index *corner, double *local) {
    for (int k = 0; k < 8; ++k)
      for (t_index c = 0; c < 3; ++c)
        local[3 * k + c] = v[3 * corner[k] + c];
  }

  static void add(double *v, const t_index *corner, const double *local, double s) {
    for (int k = 0; k < 8; ++k)
      for (t_index c = 0; c < 3; ++c)
        v[3 * corner[k] + c] += s * local[3 * k + c];
  }

  template <class Visit> void forEach(Visit visit) const {
    const Node *nodes = _nodes.data();
    t_index far[3] = {}; // see farStart
    t_index element = 0, corner[8];
    _stats.BeginPass();
    for (t_index i = 0; i < _owned; ++i)
      if (nodes[i].isElement()) {
        corners(i, far, corner);
        visit(element++, nodes[i].w, corner);
      }
  }

  void corners(t_index i, t_index far[3], t_index corner[8]) const {
    const Node *nodes = _nodes.data();
    const t_octree_key key = nodes[i].key;
    corner[0] = i;
    _stats.BeginSearch();

    // All coordinates even: the other corners have the next seven keys.
    if (Morton::childPosition(key) == 0) {
      corner[1] = i + 1;
      corner[3] = i + 2;
      corner[2] = i + 3;
      corner[4] = i + 4;
      corner[5] = i + 5;
      corner[7] = i + 6;
      corner[6] = i + 7;
      return;
    }

    // The bits that change along one axis do not depend on the others.
    const t_octree_key dx = Morton::incX(key) ^ key, dy = Morton::incY(key) ^ key,
                       dz = Morton::incZ(key) ^ key;
    const t_octree_key kx = key ^ dx, ky = key ^ dy, kz = key ^ dz;
    const t_octree_key kxy = kx ^ dy, kxz = kx ^ dz, kyz = ky ^ dz, kxyz = kxy ^ dz;

    const t_index x = corner[1] = search(i, farStart(i, far[0], kx), kx, 1);
    remember(i, far[0], x);
    const t_index y = corner[3] = search(i, farStart(i, far[1], ky), ky, 3);
    remember(i, far[1], y);
    const t_index z = corner[4] = search(i, farStart(i, far[2], kz), kz, 4);
    remember(i, far[2], z);

    // The others lie behind the larger of two corners already found.
    const t_index xy = corner[2] = search(i, (ky > kx ? y : x) + 1, kxy, 2);
    const t_index xz = corner[5] = search(i, (kz > kx ? z : x) + 1, kxz, 5);
    corner[6] = search(i, (kxz > kxy ? xz : xy) + 1, kxyz, 6);
    corner[7] = search(i, (kz > ky ? z : y) + 1, kyz, 7);
  }

  /*! Start of the search for the +x, +y or +z corner.
   *
   * After a carry in the Morton key sends a corner far away, the same corner
   * of the following elements usually lies right after it. So start at the
   * last far hit if its key is not above the searched key (the neighbour keys
   * are not monotone in element order), else after the element.
   */
  t_index farStart(t_index i, t_index hit, t_octree_key key) const {
    return hit > i + 1 && !(key < _nodes[hit].key) ? hit : i + 1;
  }

  //! Far = beyond the linear scan of searchFrom.
  static void remember(t_index i, t_index &far, t_index hit) {
    if (hit - i > 8)
      far = hit;
  }

  t_index search(t_index i, t_index start, t_octree_key key, int k) const {
    const t_index found = searchFrom(_nodes.data(), t_index(_nodes.size()), start, key);
    _stats.Record(_level, _nodes, i, start, found, k, key);
    return found;
  }

  const std::vector<Node> &_nodes;
  t_index _owned;
  long _level;
  mutable SearchStats _stats; // no-op unless PAROSOL_SEARCH_STATS is defined
};

#endif
