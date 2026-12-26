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

#ifndef PAROSOL_BOUNDARY_VALUES_H
#define PAROSOL_BOUNDARY_VALUES_H

#include "BoundarySet.h"
#include "Communicator.h"
#include "ImageModel.h"
#include "KeyRanges.h"
#include "Node.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

//! A prescribed value before the local index of its node is known.
struct KeyValue {
  t_octree_key key;
  short direction;
  float value;

  bool operator<(const KeyValue &o) const { return std::tie(key, direction) < std::tie(o.key, o.direction); }
  bool operator==(const KeyValue &o) const { return key == o.key && direction == o.direction; }
};

template <class Curve> std::vector<KeyValue> keyValues(const std::vector<NodalValue> &values) {
  std::vector<KeyValue> result;
  result.reserve(values.size());
  for (const NodalValue &v : values)
    result.push_back({Curve::encode(v.x, v.y, v.z), v.direction, v.value});
  return result;
}

//! Sorts the values. Of several for the same direction of a node the last one stays.
inline void sortKeepLast(std::vector<KeyValue> &values) {
  std::stable_sort(values.begin(), values.end());
  values.erase(values.begin(), std::unique(values.rbegin(), values.rend()).base());
}

//! Collects values on nodes that belong to no element, for one message of all ranks.
template <class Curve> class Misplaced {
public:
  void add(const KeyValue &value) {
    if (_count++ == 0)
      _first = value;
  }
  //! Collective: an exception on some ranks only would leave the others waiting.
  void throwIfAny(const std::string &what) const {
    const Communicator comm;
    const long count = comm.sum(_count);
    if (count == 0)
      return;
    KeyValue first = _first;
    comm.broadcast(&first, 1, comm.min(_count > 0 ? comm.rank() : comm.size()));
    const auto at = Curve::decode(first.key);
    throw std::runtime_error(std::to_string(count) + " prescribed " + what
                             + " on nodes that belong to no element, one of them at node x " + std::to_string(at[0])
                             + " y " + std::to_string(at[1]) + " z " + std::to_string(at[2]) + " in direction "
                             + std::to_string(first.direction));
  }

private:
  long _count = 0;
  KeyValue _first = {};
};

/*! Gives every value to the owner of its node, as a value of a local degree of freedom.
 *
 * The values may be on any rank. If they are in the order of the input over all
 * ranks, the last one for a node counts, for any number of ranks. nodes starts
 * with the owned ones, sorted. what: for the message if a node belongs to no
 * element. Collective.
 */
template <class Curve>
DofValues localValues(std::vector<KeyValue> values, const KeyRanges &ranges, const std::vector<Node> &nodes,
                      t_index owned, const std::string &what) {
  Misplaced<Curve> misplaced;
  sortKeepLast(values);
  // Nobody owns what lies behind the last node.
  for (; !values.empty() && values.back().key >= ranges.begin.back(); values.pop_back())
    misplaced.add(values.back());
  values = sendToOwner(values, ranges, [](const KeyValue &v) { return v.key; });
  sortKeepLast(values);

  DofValues result;
  result.dof.reserve(values.size());
  result.value.reserve(values.size());
  for (const KeyValue &v : values) {
    const auto end = nodes.begin() + owned, node = std::lower_bound(nodes.begin(), end, Node{v.key});
    if (node != end && node->key == v.key) {
      result.dof.push_back(3 * t_index(node - nodes.begin()) + v.direction);
      result.value.push_back(v.value);
    } else {
      misplaced.add(v);
    }
  }
  misplaced.throwIfAny(what);
  return result;
}

#endif
