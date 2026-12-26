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

#ifndef PAROSOL_IMAGE_NODES_H
#define PAROSOL_IMAGE_NODES_H

#include "Communicator.h"
#include "Corners.h"
#include "ImageModel.h"
#include "Node.h"
#include "SortNodes.h"
#include "Threads.h"

#include <algorithm>
#include <vector>

//! The elements of the image block of this rank and all their corners, sorted by key.
template <class Curve, class Value>
std::vector<Node> imageNodes(const GridGeometry &g, const std::vector<Value> &values) {
  const long nx = g.local[0], ny = g.local[1], nz = g.local[2];
  // Of the voxel at a position, noElement outside of the block
  auto material = [&](long x, long y, long z) {
    if (x < 0 || y < 0 || z < 0 || x == nx || y == ny || z == nz)
      return Node::noElement;
    return double(values[(z * ny + y) * nx + x]);
  };
  auto touchesElement = [&](long x, long y, long z) {
    for (const auto &o : cornerOffset)
      if (material(x - o[0], y - o[1], z - o[2]) > 0)
        return true;
    return false;
  };

  // Every node once, in lists of the threads that are as long as needed
  const int parts = threads::partsFor(size_t(nz + 1), 1);
  std::vector<std::vector<Node>> lists(parts);
  threads::forEachPart(parts, [&](int part) {
    auto forEachNode = [&](auto visit) {
      for (long z = (nz + 1) * part / parts; z < (nz + 1) * (part + 1) / parts; ++z)
        for (long y = 0; y <= ny; ++y)
          for (long x = 0; x <= nx; ++x)
            if (touchesElement(x, y, z))
              visit(x, y, z);
    };
    size_t count = 0;
    forEachNode([&](long, long, long) { ++count; });
    lists[part].reserve(count);
    forEachNode([&](long x, long y, long z) {
      const double w = material(x, y, z);
      lists[part].push_back({Curve::encode(x + g.corner[0], y + g.corner[1], z + g.corner[2]), w > 0 ? w : Node::noElement});
    });
  });
  return sortUnique(std::move(lists));
}

template <class Curve> std::vector<Node> imageNodes(const ImageModel &image) {
  return std::visit([&](const auto &values) { return imageNodes<Curve>(image.geometry, values); }, image.material);
}

/*! Adds the corners of the elements that are missing among the sorted nodes, because
 * another rank got them. They become ghosts. */
template <class Curve> void addMissingCorners(std::vector<Node> &nodes) {
  if (Communicator().size() == 1)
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

#endif
