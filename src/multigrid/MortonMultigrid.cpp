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

#include "MortonMultigrid.h"

#include <algorithm>

Grid<Morton> coarsen(const Grid<Morton> &fine) {
  const std::vector<Node> &fineNodes = fine.nodes();
  const MaterialForm form = fine.geometry().material;

  // Average the material of the children, which are neighbours in the sorted nodes.
  std::vector<Node> nodes;
  fine.forEachElement([&](t_index, t_index i, double w) {
    const t_octree_key parent = Morton::parent(fineNodes[i].key);
    if (nodes.empty() || nodes.back().key != parent)
      nodes.push_back({parent, 0});
    nodes.back().w = addMaterials(form, nodes.back().w, divideMaterial(form, w, 8));
  });
  for (size_t i = 0, elements = nodes.size(); i < elements; ++i)
    for (t_octree_key key : cornerKeys<Morton>(Morton::decode(nodes[i].key)))
      nodes.push_back({key}); // the key node itself is merged with the element
  sortUnique(nodes);

  const t_octree_key last = nodes.empty() ? -1 : nodes.back().key;
  t_octree_key end;
  MPI_Allreduce(&last, &end, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
  ++end;

  // A coarse node belongs to the rank that owns the first key of its block.
  // Send what lies behind the own range, and keep it as ghosts.
  KeyRanges ranges = fine.ranges();
  for (t_octree_key &key : ranges.begin)
    key = Morton::parent(key);
  ranges.begin.back() += 8; // round up
  const int rank = fine.halo().rank();
  const auto behind =
      std::lower_bound(nodes.begin(), nodes.end(), Node{ranges.begin[rank + 1]});
  const std::vector<Node> received = sendToOwner(std::vector<Node>(behind, nodes.end()), ranges,
                                                 [](const Node &n) { return n.key; });
  nodes.insert(nodes.end(), received.begin(), received.end());
  std::stable_sort(nodes.begin(), nodes.end());
  size_t count = 0;
  for (const Node &node : nodes) {
    if (count == 0 || nodes[count - 1].key != node.key)
      nodes[count++] = node;
    else if (node.isElement()) {
      Node &merged = nodes[count - 1];
      merged.w = merged.isElement() ? addMaterials(form, merged.w, node.w) : node.w;
    }
  }
  nodes.resize(count);

  // Nodes that are only needed for the interpolation.
  std::vector<Node> missing;
  for (t_index i = 0; i < fine.nrOwned(); ++i)
    forEachCoarseNode(fineNodes[i].key, [&](t_octree_key key) {
      if (!std::binary_search(nodes.begin(), nodes.begin() + count, Node{key}))
        missing.push_back({key});
    });
  sortUnique(missing);
  nodes.insert(nodes.end(), missing.begin(), missing.end());
  std::inplace_merge(nodes.begin(), nodes.begin() + count, nodes.end());

  // A coarse node is fixed if it interpolates a fixed fine node.
  std::vector<KeyValue> fixed;
  for (t_index dof : fine.boundary().fixed.dof)
    forEachCoarseNode(fineNodes[dof / 3].key,
                      [&](t_octree_key key) { fixed.push_back({key, short(dof % 3), 0}); });

  KeyRanges coarseRanges = rangesOf(nodes, end);
  return Grid<Morton>(fine.geometry().coarsened(Morton::radix), std::move(nodes),
                      std::move(coarseRanges), std::move(fixed), {});
}

template <class Visit> void MortonTransfer::forEachPair(Visit visit) const {
  const Node *fine = _fine.nodes().data(), *coarse = _coarse.nodes().data();
  const t_index size = _coarse.nrNodes(), owned = _fine.nrOwned();
  t_index parent = 0;
  for (t_index i = 0; i < owned; ++i) {
    const unsigned child = Morton::childPosition(fine[i].key);
    const double weight = 1.0 / (((child & 1) + 1) * ((child >> 1 & 1) + 1) * ((child >> 2) + 1));
    parent = searchFrom(coarse, size, parent, Morton::parent(fine[i].key));
    bool first = true;
    forEachCoarseNode(fine[i].key, [&](t_octree_key key) {
      visit(i, first ? parent : searchFrom(coarse, size, parent + 1, key), weight);
      first = false;
    });
  }
}

namespace {
void setFixedToZero(const BoundarySet &boundary, Eigen::VectorXd &v) {
  for (t_index dof : boundary.fixed.dof)
    v[dof] = 0;
}
} // namespace

void MortonTransfer::Restrict(const Eigen::VectorXd &fine, Eigen::VectorXd &coarse) {
  _coarse.halo().startExport();
  forEachPair([&](t_index i, t_index j, double weight) {
    for (t_index c = 0; c < 3; ++c)
      coarse[3 * j + c] += fine[3 * i + c] * weight;
  });
  _coarse.halo().finishExport(coarse);
  setFixedToZero(_coarse.boundary(), coarse);
}

void MortonTransfer::Prolongate(Eigen::VectorXd &coarse, Eigen::VectorXd &fine) {
  setFixedToZero(_coarse.boundary(), coarse);
  _coarse.halo().import(coarse);
  forEachPair([&](t_index i, t_index j, double weight) {
    for (t_index c = 0; c < 3; ++c)
      fine[3 * i + c] += coarse[3 * j + c] * weight;
  });
  setFixedToZero(_fine.boundary(), fine);
}
