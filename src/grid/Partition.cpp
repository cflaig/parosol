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

#include <iostream>
#include <limits>

void sortUnique(std::vector<Node> &nodes) {
  std::sort(nodes.begin(), nodes.end(), [](const Node &a, const Node &b) {
    return a.key < b.key || (a.key == b.key && a.w > b.w);
  });
  nodes.erase(std::unique(nodes.begin(), nodes.end(),
                          [](const Node &a, const Node &b) { return a.key == b.key; }),
              nodes.end());
}

namespace {

t_index lowerBound(const std::vector<Node> &nodes, t_octree_key key) {
  return t_index(std::lower_bound(nodes.begin(), nodes.end(), Node{key}) - nodes.begin());
}

// Global number of nodes in each key interval. Copies on several ranks count
// several times.
std::vector<t_index> histogram(const std::vector<t_index> &begin) {
  std::vector<t_index> local(begin.size() - 1), global(begin.size() - 1);
  for (size_t i = 0; i < local.size(); ++i)
    local[i] = begin[i + 1] - begin[i];
  MPI_Allreduce(local.data(), global.data(), int(local.size()), MPI_UNSIGNED, MPI_SUM,
                MPI_COMM_WORLD);
  return global;
}

} // namespace

KeyRanges distributeNodes(std::vector<Node> &nodes, int cellNodes) {
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);

  long localCount = nodes.size(), globalCount;
  MPI_Allreduce(&localCount, &globalCount, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

  // The largest and the negated smallest key, in one reduction.
  constexpr t_octree_key none = std::numeric_limits<t_octree_key>::min() / 2;
  t_octree_key local[2] = {none, none}, global[2];
  if (!nodes.empty()) {
    local[0] = -nodes.front().key;
    local[1] = nodes.back().key;
  }
  MPI_Allreduce(local, global, 2, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
  if (globalCount == 0)
    return rangesOf(nodes, 0);
  const t_octree_key end = global[1] / cellNodes + 1; // in cells, like border

  // Halve key intervals until none holds more than 1/32 of a rank's share.
  std::vector<t_octree_key> border = {-global[0] / cellNodes, end};
  std::vector<t_index> begin = {0, t_index(nodes.size())}, size;
  double limit = double(globalCount) / ranks / 32;
  if (limit < 4)
    limit = 4.1;
  const t_index largest = t_index(limit);
  int refinements = 0;
  while (true) {
    size = histogram(begin);
    std::vector<t_octree_key> finer;
    for (size_t i = 0; i < size.size(); ++i) {
      finer.push_back(border[i]);
      const t_octree_key width = border[i + 1] - border[i];
      if (size[i] > largest && width > 1)
        finer.push_back(border[i] + width / 2);
    }
    finer.push_back(border.back());
    if (finer.size() == border.size())
      break;
    ++refinements;
    border.swap(finer);
    begin.resize(border.size());
    for (size_t i = 0; i < border.size(); ++i)
      begin[i] = lowerBound(nodes, border[i] * cellNodes);
  }
  if (rank == 0)
    std::cout << "Refinement steps: " << refinements << "\nNumber of Buckets: " << size.size()
              << "\nAverage nodes per rank: " << double(globalCount) / ranks << std::endl;

  // Give each rank whole intervals up to its share, carrying the remainder on.
  std::vector<int> sendCount(ranks), sendBegin(ranks), recvCount(ranks), recvBegin(ranks);
  const double share = double(globalCount) / ranks;
  size_t interval = 0;
  long excess = 0;
  for (int r = 0; r < ranks; ++r) {
    const long target = long(share * (r + 1)) - long(share * r);
    const size_t first = interval;
    long count = 0;
    while (interval < size.size() && count + long(size[interval]) <= target - excess)
      count += size[interval++];
    excess += count - target;
    if (r == ranks - 1)
      interval = size.size();
    sendBegin[r] = int(begin[first] * sizeof(Node));
    sendCount[r] = int((begin[interval] - begin[first]) * sizeof(Node));
  }
  MPI_Alltoall(sendCount.data(), 1, MPI_INT, recvCount.data(), 1, MPI_INT, MPI_COMM_WORLD);
  for (int r = 1; r < ranks; ++r)
    recvBegin[r] = recvBegin[r - 1] + recvCount[r - 1];
  std::vector<Node> received((recvBegin[ranks - 1] + recvCount[ranks - 1]) / sizeof(Node));
  MPI_Alltoallv(nodes.data(), sendCount.data(), sendBegin.data(), MPI_BYTE, received.data(),
                recvCount.data(), recvBegin.data(), MPI_BYTE, MPI_COMM_WORLD);

  sortUnique(received);
  // Leading nodes without element belong to elements of lower ranks, which
  // request them again when the ghosts are connected. In particular, a rank
  // without elements stays empty.
  const auto first = std::find_if(received.begin(), received.end(),
                                  [](const Node &n) { return n.isElement(); });
  nodes.assign(first, received.end());
  return rangesOf(nodes, end * cellNodes, cellNodes);
}

KeyRanges rangesOf(const std::vector<Node> &nodes, t_octree_key end, int cellNodes) {
  int ranks;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  constexpr t_octree_key empty = -1;
  const t_octree_key first = nodes.empty() ? empty : nodes.front().key / cellNodes * cellNodes;
  KeyRanges ranges;
  ranges.begin.resize(ranks + 1);
  MPI_Allgather(&first, 1, MPI_LONG, ranges.begin.data(), 1, MPI_LONG, MPI_COMM_WORLD);
  ranges.begin[ranks] = end;
  // An empty rank gets an empty range in front of the next one.
  for (int r = ranks - 1; r >= 0; --r)
    if (ranges.begin[r] == empty)
      ranges.begin[r] = ranges.begin[r + 1];
  ranges.begin[0] = 0;
  return ranges;
}
