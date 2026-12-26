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
#include "Families.h"

#include <algorithm>

Grid<Morton> coarsen(const Grid<Morton> &fine) {
  const std::vector<Node> &fineNodes = fine.nodes();
  const MaterialForm form = fine.geometry().material;

  // The mean material of the children, and the corners of the coarse elements.
  std::vector<std::vector<Node>> lists(familyParts(fine));
  forEachFamily(fine, int(lists.size()), [&](int part, t_index first, t_index end) {
    Node element{Morton::parent(fineNodes[first].key), 0};
    for (t_index i = first; i < end; ++i)
      if (fineNodes[i].isElement())
        element.w = addMaterials(form, element.w, divideMaterial(form, fineNodes[i].w, 8));
    if (!element.isElement())
      return;
    lists[part].push_back(element);
    for (t_octree_key key : cornerKeys<Morton>(Morton::decode(element.key)))
      if (key != element.key)
        lists[part].push_back({key});
  });
  std::vector<Node> nodes = sortUnique(std::move(lists));

  const t_octree_key end = fine.comm().max(nodes.empty() ? t_octree_key(-1) : nodes.back().key) + 1;

  // A coarse node belongs to the rank that owns the first key of its block.
  // Send what lies behind the own range, and keep it as ghosts.
  KeyRanges ranges = fine.ranges();
  for (t_octree_key &key : ranges.begin)
    key = Morton::parent(key);
  ranges.begin.back() += 8; // round up
  const int rank = fine.halo().rank();
  const auto behind =
      std::lower_bound(nodes.begin(), nodes.end(), Node{ranges.begin[rank + 1]});
  std::vector<Node> received = sendToOwner(std::vector<Node>(behind, nodes.end()), ranges,
                                           [](const Node &n) { return n.key; });
  std::stable_sort(received.begin(), received.end());
  const size_t own = nodes.size();
  nodes.insert(nodes.end(), received.begin(), received.end());
  std::inplace_merge(nodes.begin(), nodes.begin() + own, nodes.end());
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
  lists.assign(familyParts(fine), {});
  forEachFamily(fine, int(lists.size()), [&](int part, t_index first, t_index end) {
    for (t_index i = first; i < end; ++i)
      forEachCoarseNode(fineNodes[i].key, [&](t_octree_key key) {
        if (!std::binary_search(nodes.begin(), nodes.begin() + count, Node{key}))
          lists[part].push_back({key});
      });
  });
  const std::vector<Node> missing = sortUnique(std::move(lists));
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

MortonTransfer::MortonTransfer(const MortonTraversal &, Grid<Morton> &fine, Grid<Morton> &coarse)
    : _fine(fine), _coarse(coarse) {
  // A piece adds to the coarse nodes from the parent of its first node on, up to
  // the start of the next piece, and to some behind it.
  const int parts = threads::partsFor(fine.nrOwned(), 4096);
  std::vector<size_t> begin(parts + 1, coarse.nrNodes());
  for (int p = 0; p < parts; ++p) {
    _firstFine.push_back(t_index(size_t(fine.nrOwned()) * p / parts));
    begin[p] = p == 0 ? 0 : size_t(std::lower_bound(coarse.nodes().begin(), coarse.nodes().end(),
                                                    Node{Morton::parent(fine.nodes()[_firstFine[p]].key)})
                                   - coarse.nodes().begin());
    _firstCoarse.push_back(t_index(begin[p]));
  }
  _firstFine.push_back(fine.nrOwned());
  _sum = SharedSum(std::move(begin));
}

template <class Visit> void MortonTransfer::forEachPairOf(int part, Visit visit) const {
  const Node *fine = _fine.nodes().data(), *coarse = _coarse.nodes().data();
  const t_index size = _coarse.nrNodes();
  t_index parent = _firstCoarse[part];
  for (t_index i = _firstFine[part]; i < _firstFine[part + 1]; ++i) {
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

void MortonTransfer::Restrict(const Eigen::VectorXd &fine, Eigen::VectorXd &coarse) {
  _coarse.halo().startExport();
  _sum.forEachPart(coarse.data(), [&](int part, auto add) {
    forEachPairOf(part, [&](t_index i, t_index j, double weight) {
      add(j, fine.data() + 3 * size_t(i), weight);
    });
  });
  _coarse.halo().finishExport(coarse);
  setFixedToZero(_coarse.boundary(), coarse);
}

void MortonTransfer::Prolongate(Eigen::VectorXd &coarse, Eigen::VectorXd &fine) {
  setFixedToZero(_coarse.boundary(), coarse);
  _coarse.halo().import(coarse);
  threads::forEachPart(_sum.parts(), [&](int part) {
    forEachPairOf(part, [&](t_index i, t_index j, double weight) {
      for (int c = 0; c < 3; ++c)
        fine[3 * size_t(i) + c] += coarse[3 * size_t(j) + c] * weight;
    });
  });
  setFixedToZero(_fine.boundary(), fine);
}
