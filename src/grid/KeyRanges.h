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

#ifndef PAROSOL_KEY_RANGES_H
#define PAROSOL_KEY_RANGES_H

#include "Communicator.h"
#include "Node.h"

#include <algorithm>
#include <vector>

/*! Which rank owns which keys.
 *
 * Rank r owns the keys from begin[r] up to, but not including, begin[r + 1].
 * A rank may own an empty range.
 */
struct KeyRanges {
  std::vector<t_octree_key> begin;

  int owner(t_octree_key key) const {
    return int(std::upper_bound(begin.begin(), begin.end(), key) - begin.begin()) - 1;
  }
};

/*! Ranges that start with the cell of cellNodes keys in which the first node of
 * each rank lies, and end at end. Rank 0 starts at key 0. The nodes of every
 * rank are sorted and lie behind those of the lower ranks. Collective.
 */
inline KeyRanges rangesOf(const std::vector<Node> &nodes, t_octree_key end, int cellNodes = 1) {
  constexpr t_octree_key none = -1;
  KeyRanges ranges;
  ranges.begin = Communicator().allGather(nodes.empty() ? none : nodes.front().key / cellNodes * cellNodes);
  ranges.begin.push_back(end);
  // An empty rank gets an empty range in front of the next one.
  for (size_t r = ranges.begin.size() - 1; r-- > 0;)
    if (ranges.begin[r] == none)
      ranges.begin[r] = ranges.begin[r + 1];
  ranges.begin[0] = 0;
  return ranges;
}

/*! Sends every item to the owner of its key and returns the received items,
 * ordered by sender. The items must be sorted by key(item). Those behind the
 * last range are dropped. Collective.
 */
template <class Item, class Key>
std::vector<Item> sendToOwner(const std::vector<Item> &items, const KeyRanges &ranges, Key key) {
  std::vector<size_t> begin = {0}; // of the items for each rank
  for (size_t r = 1; r < ranges.begin.size(); ++r)
    begin.push_back(size_t(std::partition_point(items.begin() + begin.back(), items.end(),
                                                [&](const Item &item) { return key(item) < ranges.begin[r]; })
                           - items.begin()));
  return Communicator().exchange(items.data(), begin);
}

#endif
