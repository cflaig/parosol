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
#include "Threads.h"

#include <algorithm>
#include <mpi.h>
#include <ostream>
#include <stdexcept>
#include <string>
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
   * nodes is sorted and unique and contains all corners of the elements in
   * the range of this rank. The boundary values may be on any rank. Collective.
   */
  Grid(const GridGeometry &geometry, std::vector<Node> nodes, KeyRanges ranges,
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

  //! Calls visit(element, node, material) for the elements of this rank.
  template <class Visit> void forEachElement(Visit visit) const {
    t_index element = 0;
    for (t_index i = 0; i < nrOwned(); ++i)
      if (_nodes[i].isElement())
        visit(element++, i, _nodes[i].w);
  }

  /*! Calls work(first element, first node, end of the nodes) for pieces of
   * the owned nodes in several threads and returns the sum of the results. */
  template <class Work> long inElementRanges(Work work) const {
    return threads::sum(_elementsBefore.size(), [&](size_t begin, size_t end) {
      if (begin == end)
        return 0L;
      return long(work(_elementsBefore[begin], t_index(begin * piece),
                       t_index(std::min(end * piece, size_t(nrOwned())))));
    }, 1);
  }
  //! forEachElement in several threads.
  template <class Visit> void forEachElementInThreads(Visit visit) const {
    inElementRanges([&](t_index element, t_index first, t_index last) {
      for (t_index i = first; i < last; ++i)
        if (_nodes[i].isElement())
          visit(element++, i, _nodes[i].w);
      return 0;
    });
  }

  /*! Calls change(element, material) in several threads. Returns how often the
   * result was true. An element must stay one. */
  template <class Change> long changeElements(Change change) {
    return inElementRanges([&](t_index element, t_index first, t_index last) {
      long count = 0;
      for (t_index i = first; i < last; ++i)
        if (_nodes[i].isElement())
          count += change(element++, _nodes[i].w);
      return count;
    });
  }

  /*! Changes the material of the elements in their order. An element must stay
   * one: its material stays positive. */
  class ElementCursor {
  public:
    //! first: node from which on the elements are visited
    explicit ElementCursor(Grid &grid, t_index first = 0) : _node(grid._nodes.data() + first) {}
    double &next() {
      while (!_node->isElement())
        ++_node;
      return (_node++)->w;
    }

  private:
    Node *_node;
  };

  /*! Sums up new materials, in three steps: clearMaterials, addMaterial for
   * every part of every element, divideMaterials. In between the grid has no
   * elements. */
  void clearMaterials() {
    threads::inRanges(_nodes.size(), [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i)
        if (_nodes[i].isElement())
          _nodes[i].w = 0;
    });
  }
  /*! part has the key of an owned element that is not before position. Returns
   * the position of the element, where the search for the next one can start. */
  t_index addMaterial(const Node &part, t_index position) {
    const auto it =
        std::lower_bound(_nodes.begin() + position, _nodes.begin() + nrOwned(), part);
    it->w = addMaterials(_geometry.material, it->w, part.w);
    return t_index(it - _nodes.begin());
  }
  void divideMaterials(double divisor) {
    threads::inRanges(_nodes.size(), [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i)
        if (_nodes[i].isElement())
          _nodes[i].w = divideMaterial(_geometry.material, _nodes[i].w, divisor);
    });
  }

private:
  static std::vector<Node> nodesOf(const ImageModel &image);
  static std::vector<KeyValue> keyValues(const std::vector<NodalValue> &values);
  static void addMissingCorners(std::vector<Node> &nodes);
  void finish(std::vector<KeyValue> fixed, std::vector<KeyValue> loaded);
  // Collective; if a node belongs to no element, all ranks throw. what: for the message.
  DofValues localValues(std::vector<KeyValue> values, const char *what) const;

  GridGeometry _geometry;
  std::vector<Node> _nodes;
  KeyRanges _ranges;
  Halo _halo;
  BoundarySet _boundary;
  static constexpr size_t piece = 4096;  // nodes between two entries of
  std::vector<t_index> _elementsBefore; // the number of elements before a node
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
  _ranges = distributeNodes(_nodes, Curve::cellNodes);
  addMissingCorners(_nodes);
  finish(std::move(fixed), std::move(loaded));
}

template <class Curve>
Grid<Curve>::Grid(const GridGeometry &geometry, std::vector<Node> nodes, KeyRanges ranges,
                  std::vector<KeyValue> fixed, std::vector<KeyValue> loaded)
    : _geometry(geometry), _nodes(std::move(nodes)), _ranges(std::move(ranges)) {
  finish(std::move(fixed), std::move(loaded));
}

template <class Curve>
void Grid<Curve>::finish(std::vector<KeyValue> fixed, std::vector<KeyValue> loaded) {
  _halo = Halo(_nodes, _ranges);
  _nodes.shrink_to_fit();

  _elementsBefore.resize((size_t(nrOwned()) + piece - 1) / piece);
  threads::inRanges(_elementsBefore.size(), [&](size_t begin, size_t end) {
    for (size_t p = begin; p < end; ++p)
      for (size_t i = p * piece; i < std::min((p + 1) * piece, size_t(nrOwned())); ++i)
        _elementsBefore[p] += _nodes[i].isElement();
  }, 1);
  for (t_index &n : _elementsBefore)
    n = std::exchange(_elements, _elements + n);
  const long local[2] = {long(nrOwned()), long(_elements)};
  long global[2], offset[2];
  MPI_Allreduce(local, global, 2, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  MPI_Scan(local, offset, 2, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  _ownedGlobal = global[0];
  _elementsGlobal = global[1];
  _nodeOffset = offset[0] - local[0]; // the scan includes this rank
  _elementOffset = offset[1] - local[1];

  _boundary.fixed = localValues(std::move(fixed), "displacements");
  _boundary.loaded = localValues(std::move(loaded), "loads");
}

template <class Curve> std::vector<Node> Grid<Curve>::nodesOf(const ImageModel &image) {
  const GridGeometry &g = image.geometry;
  const long nx = g.local[0], ny = g.local[1], nz = g.local[2];
  auto material = [&](long x, long y, long z) { return image.material[(z * ny + y) * nx + x]; };
  auto key = [&](long x, long y, long z) {
    return Curve::encode(x + g.corner[0], y + g.corner[1], z + g.corner[2]);
  };

  const int parts = threads::partsFor(size_t(nz), 1);
  std::vector<std::vector<Node>> lists(parts);
  threads::forEachPart(parts, [&](int part) {
    std::vector<Node> nodes;
    for (long z = nz * part / parts; z < nz * (part + 1) / parts; z++)
      for (long y = 0; y < ny; y++)
        for (long x = 0; x < nx; x++) {
          const double w = material(x, y, z);
          if (!(w > 0))
            continue;
          nodes.push_back({key(x, y, z), w});
          // The other corners, unless an element of this block starts there.
          for (int k = 1; k < 8; k++) {
            const long cx = x + cornerOffset[k][0], cy = y + cornerOffset[k][1],
                       cz = z + cornerOffset[k][2];
            if (cx == nx || cy == ny || cz == nz || !(material(cx, cy, cz) > 0))
              nodes.push_back({key(cx, cy, cz)});
          }
        }
    lists[part] = std::move(nodes);
  });
  return sortUnique(std::move(lists));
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
  int ranks;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  if (ranks == 1)
    return;
  const int parts = threads::partsFor(nodes.size(), 4096);
  std::vector<std::vector<Node>> lists(parts);
  threads::forEachPart(parts, [&](int part) {
    for (size_t i = nodes.size() * part / parts; i < nodes.size() * (part + 1) / parts; ++i)
      if (nodes[i].isElement())
        for (t_octree_key key : cornerKeys<Curve>(Curve::decode(nodes[i].key)))
          if (!std::binary_search(nodes.begin(), nodes.end(), Node{key}))
            lists[part].push_back({key});
  });
  const std::vector<Node> missing = sortUnique(std::move(lists));
  const size_t present = nodes.size();
  nodes.insert(nodes.end(), missing.begin(), missing.end());
  std::inplace_merge(nodes.begin(), nodes.begin() + present, nodes.end());
}

template <class Curve>
DofValues Grid<Curve>::localValues(std::vector<KeyValue> values, const char *what) const {
  // The last of several values for the same direction of a node is used, for
  // any number of ranks: they hold the values in the order of the input.
  auto sortValues = [](std::vector<KeyValue> &v) {
    std::stable_sort(v.begin(), v.end());
    v.erase(v.begin(), std::unique(v.rbegin(), v.rend()).base());
  };
  sortValues(values);

  // Number of values without a node, and the first of them: x, y, z, direction
  long bad = 0, first[4] = {};
  auto reject = [&](const KeyValue &v) {
    if (bad++ == 0) {
      const auto p = Curve::decode(v.key);
      std::copy(p.begin(), p.end(), first);
      first[3] = v.direction;
    }
  };
  for (; !values.empty() && values.back().key >= _ranges.begin.back(); values.pop_back())
    reject(values.back()); // behind the last node, nobody owns it
  values = sendToOwner(values, _ranges, [](const KeyValue &v) { return v.key; });
  sortValues(values);

  DofValues result;
  result.dof.reserve(values.size());
  result.value.reserve(values.size());
  const auto end = _nodes.begin() + nrOwned();
  for (const KeyValue &v : values) {
    const auto it = std::lower_bound(_nodes.begin(), end, Node{v.key});
    if (it == end || it->key != v.key) {
      reject(v);
      continue;
    }
    result.dof.push_back(3 * t_index(it - _nodes.begin()) + v.direction);
    result.value.push_back(v.value);
  }

  // An exception on some ranks only would leave the others waiting.
  long all = 0;
  MPI_Allreduce(&bad, &all, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  if (all > 0) {
    int source = bad > 0 ? _halo.rank() : _halo.ranks();
    MPI_Allreduce(MPI_IN_PLACE, &source, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Bcast(first, 4, MPI_LONG, source, MPI_COMM_WORLD);
    throw std::runtime_error(std::to_string(all) + " prescribed " + what
                             + " on nodes that belong to no element, one of them at node x "
                             + std::to_string(first[0]) + " y " + std::to_string(first[1]) + " z "
                             + std::to_string(first[2]) + " in direction " + std::to_string(first[3]));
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
