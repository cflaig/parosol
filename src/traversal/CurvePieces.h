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

#ifndef PAROSOL_CURVE_PIECES_H
#define PAROSOL_CURVE_PIECES_H

#include "Config.h"
#include "Node.h"
#include "Threads.h"

#include <cstddef>
#include <vector>

/*! The owned nodes of a grid cut into one piece of the curve for each thread.
 *
 * A traversal of any curve decides where it can be cut, and gets the first node
 * and element of each piece and a sum for nodal vectors to which all pieces add.
 */
class CurvePieces {
public:
  /*! firstNode: where the pieces start in the sorted owned nodes, and their
   * number at the end. nodes has the ghosts behind them. */
  CurvePieces(const std::vector<Node> &nodes, std::vector<t_index> firstNode)
      : _node(std::move(firstNode)), _element(_node.size()) {
    threads::forEachPart(parts(), [&](int p) {
      for (t_index i = _node[p]; i < _node[p + 1]; ++i)
        _element[p + 1] += nodes[i].isElement();
    });
    for (int p = 0; p < parts(); ++p)
      _element[p + 1] += _element[p];
    std::vector<std::size_t> begin(_node.begin(), _node.end());
    begin.front() = 0;
    begin.back() = nodes.size(); // the last one adds to the ghosts
    _sum = SharedSum(std::move(begin));
  }
  //! Pieces of about the same number of nodes, cut anywhere.
  static CurvePieces even(const std::vector<Node> &nodes, t_index owned, int parts) {
    std::vector<t_index> first;
    for (int p = 0; p <= parts; ++p)
      first.push_back(t_index(std::size_t(owned) * p / parts));
    return CurvePieces(nodes, std::move(first));
  }

  int parts() const { return int(_node.size()) - 1; }
  t_index node(int part) const { return _node[part]; }
  t_index element(int part) const { return _element[part]; }

  //! Calls work(part), each in its thread.
  template <class Work> void forEach(Work work) const { threads::forEachPart(parts(), work); }

  //! The same with loop(part, add), where add(node, value, factor) adds to a node of v.
  template <class Loop> void forEachAdding(double *v, Loop loop) const { _sum.forEachPart(v, loop); }

private:
  std::vector<t_index> _node, _element; // one more entry for the end
  mutable SharedSum _sum;               // scratch space
};

#endif
