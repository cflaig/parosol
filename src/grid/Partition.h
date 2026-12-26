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

#ifndef PAROSOL_PARTITION_H
#define PAROSOL_PARTITION_H

#include "Node.h"
#include <algorithm>
#include <mpi.h>
#include <vector>

/*! Distribution of sorted keys to ranks.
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

/*! Distributes nodes evenly in key order: rank 0 gets the smallest keys.
 *
 * All ranges start at multiples of cellNodes, so that no cell is split.
 * Duplicates are merged; a node with an element replaces one without. Nodes
 * before the first element of a rank are dropped. The input must be sorted.
 * Collective. Returns the ranges of the ranks.
 */
KeyRanges distributeNodes(std::vector<Node> &nodes, int cellNodes = 1);

/*! Ranges that start with the cell of the first node of each rank. Rank 0
 * starts at key 0. Collective.
 */
KeyRanges rangesOf(const std::vector<Node> &nodes, t_octree_key end, int cellNodes = 1);

/*! Sends every item to the owner of its key and returns the received items,
 * ordered by sender. The input must be sorted by key. Items behind the last
 * range are dropped. Collective.
 */
template <class Item, class Key>
std::vector<Item> sendToOwner(const std::vector<Item> &items, const KeyRanges &ranges, Key key) {
  const int ranks = int(ranges.begin.size()) - 1;
  std::vector<int> sendCount(ranks), sendBegin(ranks), recvCount(ranks), recvBegin(ranks);
  size_t i = 0;
  for (int r = 0; r < ranks; ++r) {
    const size_t first = i;
    while (i < items.size() && key(items[i]) < ranges.begin[r + 1])
      ++i;
    sendBegin[r] = int(first * sizeof(Item));
    sendCount[r] = int((i - first) * sizeof(Item));
  }
  MPI_Alltoall(sendCount.data(), 1, MPI_INT, recvCount.data(), 1, MPI_INT, MPI_COMM_WORLD);
  for (int r = 1; r < ranks; ++r)
    recvBegin[r] = recvBegin[r - 1] + recvCount[r - 1];
  std::vector<Item> received((recvBegin[ranks - 1] + recvCount[ranks - 1]) / sizeof(Item));
  MPI_Alltoallv(items.data(), sendCount.data(), sendBegin.data(), MPI_BYTE, received.data(),
                recvCount.data(), recvBegin.data(), MPI_BYTE, MPI_COMM_WORLD);
  return received;
}

//! Sorts by key and keeps one node per key, preferably one with an element.
void sortUnique(std::vector<Node> &nodes);

#endif
