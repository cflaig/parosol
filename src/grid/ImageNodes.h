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
template <class Curve> std::vector<Node> imageNodes(const ImageModel &image) {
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
