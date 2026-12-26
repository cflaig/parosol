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

#include "Partition.h"
#include "Log.h"
#include "SortNodes.h"

#include <algorithm>
#include <limits>

namespace {

/* The curve cut into intervals of whole cells, with the number of nodes in each
 * over all ranks. A node that several ranks have counts several times. */
class KeyHistogram {
public:
  // One interval from the smallest to the largest key.
  KeyHistogram(const std::vector<Node> &nodes, int cellNodes) : _nodes(nodes), _cellNodes(cellNodes) {
    constexpr t_octree_key none = std::numeric_limits<t_octree_key>::min();
    const Communicator comm;
    const t_octree_key smallest = -comm.max(nodes.empty() ? none : -nodes.front().key),
                       largest = comm.max(nodes.empty() ? none : nodes.back().key);
    setBorders({smallest / cellNodes, largest / cellNodes + 1});
  }

  // Halves the intervals with more nodes than that, as long as they have several cells.
  void refine(long most) {
    while (true) {
      std::vector<t_octree_key> finer;
      for (size_t i = 0; i < _size.size(); ++i) {
        finer.push_back(_border[i]);
        const t_octree_key cells = _border[i + 1] - _border[i];
        if (_size[i] > most && cells > 1)
          finer.push_back(_border[i] + cells / 2);
      }
      finer.push_back(_border.back());
      if (finer.size() == _border.size())
        return;
      setBorders(std::move(finer));
    }
  }

  /* Gives whole intervals to one rank after the other, as long as all ranks up to
   * it have no more than their share. Returns where the nodes of this rank
   * for each of them start, and their number. */
  std::vector<size_t> split(int ranks) const {
    double total = 0;
    for (long n : _size)
      total += double(n);
    std::vector<size_t> start = {0};
    size_t interval = 0;
    long given = 0;
    for (int r = 1; r < ranks; ++r) {
      const long share = long(total / ranks * r);
      while (interval < _size.size() && given + _size[interval] <= share)
        given += _size[interval++];
      start.push_back(_begin[interval]);
    }
    start.push_back(_nodes.size());
    return start;
  }

  size_t intervals() const { return _size.size(); }
  t_octree_key end() const { return _border.back() * _cellNodes; }

private:
  void setBorders(std::vector<t_octree_key> border) {
    _border = std::move(border);
    _begin.clear();
    for (t_octree_key cell : _border)
      _begin.push_back(t_index(std::lower_bound(_nodes.begin(), _nodes.end(), Node{cell * _cellNodes}) - _nodes.begin()));
    _size.resize(_begin.size() - 1);
    for (size_t i = 0; i < _size.size(); ++i)
      _size[i] = long(_begin[i + 1] - _begin[i]);
    Communicator().sum(_size.data(), _size.size());
  }

  const std::vector<Node> &_nodes;
  const int _cellNodes;
  std::vector<t_octree_key> _border; // of the intervals, in cells
  std::vector<t_index> _begin;       // the first node of this rank in each, and the end
  std::vector<long> _size;           // nodes of all ranks in each, may need 64 bits
};

bool isElement(const Node &node) { return node.isElement(); }

} // namespace

KeyRanges distributeNodes(std::vector<Node> &nodes, int cellNodes) {
  const Communicator comm;
  const int ranks = comm.size();
  const long total = comm.sum(long(nodes.size()));
  if (total == 0)
    return rangesOf(nodes, 0);

  KeyHistogram histogram(nodes, cellNodes);
  const t_octree_key end = histogram.end();
  if (ranks == 1) {
    if (std::none_of(nodes.begin(), nodes.end(), isElement))
      nodes.clear();
    return rangesOf(nodes, end, cellNodes);
  }

  // The parts of the ranks differ by about an interval, 1/32 of a part.
  histogram.refine(std::max(4L, total / ranks / 32));
  Log() << "Distribution of " << total << " nodes, with copies, in " << histogram.intervals() << " intervals\n";
  nodes = comm.exchange(nodes.data(), histogram.split(ranks));
  sortUnique(nodes);
  nodes.erase(nodes.begin(), std::find_if(nodes.begin(), nodes.end(), isElement));
  return rangesOf(nodes, end, cellNodes);
}
