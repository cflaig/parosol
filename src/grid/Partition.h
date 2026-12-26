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
#include <limits>
#include <mpi.h>
#include <stdexcept>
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
 * before the first element of a rank are dropped, except if it is the only
 * one. The input must be sorted.
 * Collective. Returns the ranges of the ranks.
 */
KeyRanges distributeNodes(std::vector<Node> &nodes, int cellNodes = 1);

/*! Ranges that start with the cell of the first node of each rank. Rank 0
 * starts at key 0. Collective.
 */
KeyRanges rangesOf(const std::vector<Node> &nodes, t_octree_key end, int cellNodes = 1);

/*! MPI_Alltoallv of items that lie one rank after the other, from begin[r] to
 * begin[r + 1] - 1. MPI counts items, not bytes, so that a rank can have more
 * than 2 GB. */
template <class Item>
std::vector<Item> exchange(const Item *items, const std::vector<size_t> &begin) {
  const int ranks = int(begin.size()) - 1;
  std::vector<int> sendCount(ranks), sendBegin(ranks), recvCount(ranks), recvBegin(ranks);
  const size_t most = std::numeric_limits<int>::max();
  if (begin[ranks] > most)
    throw std::runtime_error("Too many nodes for one rank");
  for (int r = 0; r < ranks; ++r) {
    sendBegin[r] = int(begin[r]);
    sendCount[r] = int(begin[r + 1] - begin[r]);
  }
  MPI_Alltoall(sendCount.data(), 1, MPI_INT, recvCount.data(), 1, MPI_INT, MPI_COMM_WORLD);
  size_t total = 0;
  for (int r = 0; r < ranks; ++r) {
    if (total > most)
      throw std::runtime_error("Too many nodes for one rank");
    recvBegin[r] = int(total);
    total += size_t(recvCount[r]);
  }
  std::vector<Item> received(total);
  MPI_Datatype type;
  MPI_Type_contiguous(int(sizeof(Item)), MPI_BYTE, &type);
  MPI_Type_commit(&type);
  MPI_Alltoallv(items, sendCount.data(), sendBegin.data(), type, received.data(),
                recvCount.data(), recvBegin.data(), type, MPI_COMM_WORLD);
  MPI_Type_free(&type);
  return received;
}

/*! Sends every item to the owner of its key and returns the received items,
 * ordered by sender. The input must be sorted by key. Items behind the last
 * range are dropped. Collective.
 */
template <class Item, class Key>
std::vector<Item> sendToOwner(const std::vector<Item> &items, const KeyRanges &ranges, Key key) {
  const size_t ranks = ranges.begin.size() - 1;
  std::vector<size_t> begin(ranks + 1);
  size_t i = 0;
  for (size_t r = 0; r < ranks; ++r) {
    while (i < items.size() && key(items[i]) < ranges.begin[r + 1])
      ++i;
    begin[r + 1] = i;
  }
  return exchange(items.data(), begin);
}

//! Sorts by key and keeps one node per key, preferably one with an element.
void sortUnique(std::vector<Node> &nodes);

//! The same for the nodes of all lists together, which are emptied.
std::vector<Node> sortUnique(std::vector<std::vector<Node>> lists);

#endif
