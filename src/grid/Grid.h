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

#ifndef PAROSOL_GRID_H
#define PAROSOL_GRID_H

#include "BoundarySet.h"
#include "GridGeometry.h"
#include "Halo.h"
#include "ImageModel.h"
#include "Node.h"
#include "Partition.h"

#include <algorithm>
#include <mpi.h>
#include <ostream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

/*! Corner k of an element is at offset cornerOffset[k] from its key node:
 *
 *      7------6
 *     /|     /|
 *    4------5 |      z  y
 *    | 3----|-2      | /
 *    |/     |/       |/
 *    0------1        +--- x
 */
constexpr int cornerOffset[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                                    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

//! A prescribed value before the local index of its node is known.
struct KeyValue {
  t_octree_key key;
  short direction;
  float value;

  bool operator<(const KeyValue &o) const {
    return std::tie(key, direction) < std::tie(o.key, o.direction);
  }
  bool operator==(const KeyValue &o) const { return key == o.key && direction == o.direction; }
};

/*! The part of a sparse voxel grid that belongs to this rank.
 *
 * nodes() is sorted by key within the owned nodes, which come first, and
 * within the ghosts. Elements are numbered in the order of their key nodes.
 * The grid does not provide the corners of an element; that is the task of a
 * traversal.
 */
template <class Curve_> class Grid {
public:
  using Curve = Curve_;

  //! Builds the grid of the input problem. Collective.
  explicit Grid(ImageModel image);

  /*! Builds a grid from distributed nodes.
   *
   * nodes is sorted and unique and contains all corners of the local
   * elements. The boundary values may be on any rank. Collective.
   */
  Grid(const GridGeometry &geometry, std::vector<Node> nodes, t_octree_key end,
       std::vector<KeyValue> fixed, std::vector<KeyValue> loaded);

  Grid(Grid &&) = default;
  Grid(const Grid &) = delete;

  const GridGeometry &geometry() const { return _geometry; }
  const std::vector<Node> &nodes() const { return _nodes; }
  const KeyRanges &ranges() const { return _ranges; }
  Halo &halo() { return _halo; }
  const Halo &halo() const { return _halo; }
  const BoundarySet &boundary() const { return _boundary; }

  t_index nrNodes() const { return t_index(_nodes.size()); } //!< including ghosts
  t_index nrOwned() const { return _halo.owned(); }
  t_index nrElements() const { return _elements; }
  t_index nrDofs() const { return 3 * nrNodes(); } //!< including ghosts
  long nrOwnedGlobal() const { return _ownedGlobal; }
  long nrElementsGlobal() const { return _elementsGlobal; }
  long nodeOffset() const { return _nodeOffset; }       //!< owned nodes of lower ranks
  long elementOffset() const { return _elementOffset; } //!< elements of lower ranks

  //! Calls visit(element, node, modulus) for the elements of this rank.
  template <class Visit> void forEachElement(Visit visit) const {
    t_index element = 0;
    for (t_index i = 0; i < nrOwned(); ++i)
      if (_nodes[i].isElement())
        visit(element++, i, _nodes[i].w);
  }

private:
  static std::vector<Node> nodesOf(const ImageModel &image);
  static std::vector<KeyValue> keyValues(const std::vector<NodalValue> &values);
  static void addMissingCorners(std::vector<Node> &nodes);
  void finish(t_octree_key end, std::vector<KeyValue> fixed, std::vector<KeyValue> loaded);
  DofValues localValues(std::vector<KeyValue> values) const;

  GridGeometry _geometry;
  std::vector<Node> _nodes;
  KeyRanges _ranges;
  Halo _halo;
  BoundarySet _boundary;
  t_index _elements = 0;
  long _ownedGlobal = 0, _elementsGlobal = 0, _nodeOffset = 0, _elementOffset = 0;
};

//! Keys of the eight corners of the element that starts at p.
template <class Curve>
std::array<t_octree_key, 8> cornerKeys(const std::array<t_coord, 3> &p) {
  std::array<t_octree_key, 8> keys;
  for (int k = 0; k < 8; ++k)
    keys[k] = Curve::encode(p[0] + cornerOffset[k][0], p[1] + cornerOffset[k][1],
                            p[2] + cornerOffset[k][2]);
  return keys;
}

template <class Curve> Grid<Curve>::Grid(ImageModel image) : _geometry(image.geometry) {
  auto fixed = keyValues(image.fixed), loaded = keyValues(image.loaded);
  _nodes = nodesOf(image);
  image = {}; // free the image before the nodes are distributed
  const t_octree_key end = distributeNodes(_nodes);
  addMissingCorners(_nodes);
  finish(end, std::move(fixed), std::move(loaded));
}

template <class Curve>
Grid<Curve>::Grid(const GridGeometry &geometry, std::vector<Node> nodes, t_octree_key end,
                  std::vector<KeyValue> fixed, std::vector<KeyValue> loaded)
    : _geometry(geometry), _nodes(std::move(nodes)) {
  finish(end, std::move(fixed), std::move(loaded));
}

template <class Curve>
void Grid<Curve>::finish(t_octree_key end, std::vector<KeyValue> fixed,
                         std::vector<KeyValue> loaded) {
  _ranges = rangesOf(_nodes, end);
  _halo = Halo(_nodes, _ranges);
  _nodes.shrink_to_fit();

  forEachElement([&](t_index, t_index, double) { ++_elements; });
  const long local[2] = {long(nrOwned()), long(_elements)};
  long global[2], offset[2];
  MPI_Allreduce(local, global, 2, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Scan(local, offset, 2, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  _ownedGlobal = global[0];
  _elementsGlobal = global[1];
  _nodeOffset = offset[0] - local[0]; // the scan includes this rank
  _elementOffset = offset[1] - local[1];

  _boundary.fixed = localValues(std::move(fixed));
  _boundary.loaded = localValues(std::move(loaded));
}

template <class Curve> std::vector<Node> Grid<Curve>::nodesOf(const ImageModel &image) {
  const GridGeometry &g = image.geometry;
  const long nx = g.local[0], ny = g.local[1], nz = g.local[2];
  auto modulus = [&](long x, long y, long z) { return image.modulus[(z * ny + y) * nx + x]; };
  auto key = [&](long x, long y, long z) {
    return Curve::encode(x + g.corner[0], y + g.corner[1], z + g.corner[2]);
  };

  std::vector<Node> nodes;
  for (long z = 0; z < nz; z++)
    for (long y = 0; y < ny; y++)
      for (long x = 0; x < nx; x++) {
        const double w = modulus(x, y, z);
        if (!(w > 0))
          continue;
        nodes.push_back({key(x, y, z), w});
        // The other corners, unless an element of this block starts there.
        for (int k = 1; k < 8; k++) {
          const long cx = x + cornerOffset[k][0], cy = y + cornerOffset[k][1],
                     cz = z + cornerOffset[k][2];
          if (cx == nx || cy == ny || cz == nz || !(modulus(cx, cy, cz) > 0))
            nodes.push_back({key(cx, cy, cz)});
        }
      }
  sortUnique(nodes);
  return nodes;
}

template <class Curve>
std::vector<KeyValue> Grid<Curve>::keyValues(const std::vector<NodalValue> &values) {
  std::vector<KeyValue> result;
  result.reserve(values.size());
  for (const NodalValue &v : values)
    result.push_back({Curve::encode(v.x, v.y, v.z), v.direction, v.value});
  return result;
}

template <class Curve> void Grid<Curve>::addMissingCorners(std::vector<Node> &nodes) {
  std::vector<Node> missing;
  for (const Node &node : nodes)
    if (node.isElement())
      for (t_octree_key key : cornerKeys<Curve>(Curve::decode(node.key)))
        if (!std::binary_search(nodes.begin(), nodes.end(), Node{key}))
          missing.push_back({key});
  sortUnique(missing);
  const size_t present = nodes.size();
  nodes.insert(nodes.end(), missing.begin(), missing.end());
  std::inplace_merge(nodes.begin(), nodes.begin() + present, nodes.end());
}

template <class Curve>
DofValues Grid<Curve>::localValues(std::vector<KeyValue> values) const {
  // The first of several values for the same direction of a node is used.
  auto sortValues = [](std::vector<KeyValue> &v) {
    std::stable_sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  };
  sortValues(values);
  values = sendToOwner(values, _ranges, [](const KeyValue &v) { return v.key; });
  sortValues(values);

  DofValues result;
  result.dof.reserve(values.size());
  result.value.reserve(values.size());
  const auto end = _nodes.begin() + nrOwned();
  for (const KeyValue &v : values) {
    const auto it = std::lower_bound(_nodes.begin(), end, Node{v.key});
    if (it == end || it->key != v.key)
      throw std::runtime_error("Boundary condition on a node that belongs to no element");
    result.dof.push_back(3 * t_index(it - _nodes.begin()) + v.direction);
    result.value.push_back(v.value);
  }
  return result;
}

template <class Curve>
std::ostream &operator<<(std::ostream &stream, const Grid<Curve> &grid) {
  const GridGeometry &g = grid.geometry();
  auto triple = [&](const auto *v) -> std::ostream & {
    return stream << v[0] << ", " << v[1] << ", " << v[2] << "\n";
  };
  stream << "Grid:\n   local Dimension: ";
  triple(g.local);
  stream << "   global Dimension: ";
  triple(g.global);
  stream << "   Resolution: ";
  triple(g.voxelSize);
  const double voxels = double(g.global[0]) * g.global[1] * g.global[2];
  const double positions = double(g.global[0] + 1) * (g.global[1] + 1) * (g.global[2] + 1);
  return stream << "   Global Nr. Nodes: " << grid.nrOwnedGlobal()
                << " Global Nr. Elements: " << grid.nrElementsGlobal() << "\n"
                << "   elemental density: " << grid.nrElementsGlobal() / voxels << "\n"
                << "   nodal density: " << grid.nrOwnedGlobal() / positions << "\n"
                << "Boundary conditions:\n   fixed degrees of freedom: "
                << grid.boundary().fixed.size() << "\n";
}

#endif
