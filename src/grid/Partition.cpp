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
#include "Threads.h"

#include <iostream>
#include <limits>

namespace {

struct Range {
  Node *begin, *end;
};

bool before(const Node &a, const Node &b) {
  return a.key < b.key || (a.key == b.key && a.w > b.w);
}
bool sameKey(const Node &a, const Node &b) { return a.key == b.key; }

/* Sorts the ranges, each in a thread, and cuts all of them at the same keys.
 * The pieces between two cuts are then merged independently. */
std::vector<Node> mergeSorted(const std::vector<Range> &ranges) {
  const int parts = int(ranges.size());
  std::vector<Node *> end(parts);
  threads::forEachPart(parts, [&](int p) {
    std::sort(ranges[p].begin, ranges[p].end, before);
    end[p] = std::unique(ranges[p].begin, ranges[p].end, sameKey);
  });

  std::vector<t_octree_key> sample;
  const int samples = 64 * parts;
  for (int p = 0; p < parts; ++p)
    for (size_t i = 0, n = size_t(end[p] - ranges[p].begin); n > 0 && i < size_t(samples); ++i)
      sample.push_back(ranges[p].begin[n * i / samples].key);
  std::sort(sample.begin(), sample.end());

  std::vector<std::vector<Node>> merged(parts);
  threads::forEachPart(parts, [&](int part) {
    // All nodes with the same key are in the same part.
    auto cut = [&](int p, int i) {
      if (i == 0 || sample.empty())
        return i == 0 ? ranges[p].begin : end[p];
      return i == parts ? end[p]
                        : std::lower_bound(ranges[p].begin, end[p], Node{sample[sample.size() * i / parts]});
    };
    std::vector<Node> nodes, other;
    std::vector<size_t> start = {0};
    size_t total = 0;
    for (int p = 0; p < parts; ++p)
      total += size_t(cut(p, part + 1) - cut(p, part));
    nodes.reserve(total);
    for (int p = 0; p < parts; ++p) {
      nodes.insert(nodes.end(), cut(p, part), cut(p, part + 1));
      start.push_back(nodes.size());
    }
    other.resize(total);
    while (start.size() > 2) { // merge pairs of runs
      std::vector<size_t> next = {0};
      for (size_t r = 0; r + 1 < start.size(); r += 2) {
        const size_t middle = start[r + 1], last = r + 2 < start.size() ? start[r + 2] : middle;
        std::merge(nodes.begin() + start[r], nodes.begin() + middle, nodes.begin() + middle,
                   nodes.begin() + last, other.begin() + start[r], before);
        next.push_back(last);
      }
      nodes.swap(other);
      start.swap(next);
    }
    nodes.erase(std::unique(nodes.begin(), nodes.end(), sameKey), nodes.end());
    merged[part] = std::move(nodes);
  });

  std::vector<size_t> start = {0};
  for (const auto &m : merged)
    start.push_back(start.back() + m.size());
  std::vector<Node> result(start.back());
  threads::forEachPart(parts, [&](int p) {
    std::copy(merged[p].begin(), merged[p].end(), result.begin() + start[p]);
    std::vector<Node>().swap(merged[p]);
  });
  return result;
}

constexpr size_t smallestPart = 1 << 14; // to sort

} // namespace

void sortUnique(std::vector<Node> &nodes) {
  const int parts = threads::partsFor(nodes.size(), smallestPart);
  if (parts == 1) {
    std::sort(nodes.begin(), nodes.end(), before);
    nodes.erase(std::unique(nodes.begin(), nodes.end(), sameKey), nodes.end());
    return;
  }
  std::vector<Range> ranges;
  for (size_t p = 0; p < size_t(parts); ++p)
    ranges.push_back({nodes.data() + nodes.size() * p / parts, nodes.data() + nodes.size() * (p + 1) / parts});
  nodes = mergeSorted(ranges);
}

std::vector<Node> sortUnique(std::vector<std::vector<Node>> lists) {
  if (lists.size() == 1) {
    sortUnique(lists[0]);
    return std::move(lists[0]);
  }
  std::vector<Range> ranges;
  for (auto &list : lists)
    ranges.push_back({list.data(), list.data() + list.size()});
  return mergeSorted(ranges);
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
  std::vector<size_t> sendBegin(ranks + 1);
  const double share = double(globalCount) / ranks;
  size_t interval = 0;
  long excess = 0;
  for (int r = 0; r < ranks; ++r) {
    const long target = long(share * (r + 1)) - long(share * r);
    long count = 0;
    while (interval < size.size() && count + long(size[interval]) <= target - excess)
      count += size[interval++];
    excess += count - target;
    if (r == ranks - 1)
      interval = size.size();
    sendBegin[r + 1] = begin[interval];
  }
  if (ranks == 1) { // Nothing to send, and the elements of all nodes are here.
    if (std::none_of(nodes.begin(), nodes.end(), [](const Node &n) { return n.isElement(); }))
      nodes.clear();
    return rangesOf(nodes, end * cellNodes, cellNodes);
  }
  std::vector<Node> received = exchange(nodes.data(), sendBegin);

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
