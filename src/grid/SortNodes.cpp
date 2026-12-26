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

#include "SortNodes.h"
#include "Threads.h"

#include <algorithm>
#include <utility>

namespace {

// Nodes that follow each other in memory
struct Range {
  Node *begin, *end;
  size_t size() const { return size_t(end - begin); }
};

bool before(const Node &a, const Node &b) { return a.key < b.key || (a.key == b.key && a.w > b.w); }
bool sameKey(const Node &a, const Node &b) { return a.key == b.key; }

Node *sortUniqueRange(Node *begin, Node *end) {
  std::sort(begin, end, before);
  return std::unique(begin, end, sameKey);
}

// Keys that cut sorted ranges into pieces of about the same size, from samples of each.
std::vector<t_octree_key> chooseCuts(const std::vector<Range> &sorted, int pieces) {
  std::vector<t_octree_key> sample, cuts;
  const size_t perRange = 64 * size_t(pieces);
  for (const Range &range : sorted)
    for (size_t i = 0; range.size() > 0 && i < perRange; ++i)
      sample.push_back(range.begin[range.size() * i / perRange].key);
  std::sort(sample.begin(), sample.end());
  for (int i = 1; !sample.empty() && i < pieces; ++i)
    cuts.push_back(sample[sample.size() * i / pieces]);
  return cuts;
}

// Merges sorted ranges, two and two, until there is one.
std::vector<Node> mergeRanges(const std::vector<Range> &sorted) {
  std::vector<Node> nodes, other;
  size_t total = 0;
  for (const Range &range : sorted)
    total += range.size();
  nodes.reserve(total);
  std::vector<size_t> start = {0}; // of every sorted part of nodes, and the end
  for (const Range &range : sorted) {
    nodes.insert(nodes.end(), range.begin, range.end);
    start.push_back(nodes.size());
  }
  other.resize(total);
  while (start.size() > 2) {
    std::vector<size_t> merged = {0};
    for (size_t i = 0; i + 1 < start.size(); i += 2) {
      const size_t middle = start[i + 1], last = start[std::min(i + 2, start.size() - 1)];
      const auto at = nodes.begin();
      std::merge(at + start[i], at + middle, at + middle, at + last, other.begin() + start[i], before);
      merged.push_back(last);
    }
    nodes.swap(other);
    start.swap(merged);
  }
  nodes.erase(std::unique(nodes.begin(), nodes.end(), sameKey), nodes.end());
  return nodes;
}

std::vector<Node> concatenate(std::vector<std::vector<Node>> lists) {
  std::vector<size_t> start = {0};
  for (const auto &list : lists)
    start.push_back(start.back() + list.size());
  std::vector<Node> all(start.back());
  threads::forEachPart(int(lists.size()), [&](int i) {
    std::copy(lists[i].begin(), lists[i].end(), all.begin() + start[i]);
    std::vector<Node>().swap(lists[i]);
  });
  return all;
}

/* Every range is sorted in a thread. Then all are cut at the same keys, and every
 * thread merges the pieces between two cuts, which no other thread touches. */
std::vector<Node> sortRanges(std::vector<Range> ranges) {
  const int parts = int(ranges.size());
  threads::forEachPart(parts, [&](int i) { ranges[i].end = sortUniqueRange(ranges[i].begin, ranges[i].end); });

  const std::vector<t_octree_key> cuts = chooseCuts(ranges, parts);
  std::vector<std::vector<Node>> merged(cuts.size() + 1);
  threads::forEachPart(int(merged.size()), [&](int piece) {
    // All nodes with the same key are in the same piece.
    auto cut = [&](const Range &range, int i) {
      return i == 0                  ? range.begin
             : i > int(cuts.size()) ? range.end
                                     : std::lower_bound(range.begin, range.end, Node{cuts[i - 1]});
    };
    std::vector<Range> pieces;
    for (const Range &range : ranges)
      pieces.push_back({cut(range, piece), cut(range, piece + 1)});
    merged[piece] = mergeRanges(pieces);
  });
  return concatenate(std::move(merged));
}

} // namespace

void sortUnique(std::vector<Node> &nodes) {
  const size_t parts = size_t(threads::partsFor(nodes.size(), 1 << 14));
  if (parts == 1) {
    nodes.erase(nodes.begin() + (sortUniqueRange(nodes.data(), nodes.data() + nodes.size()) - nodes.data()), nodes.end());
    return;
  }
  std::vector<Range> ranges;
  for (size_t p = 0; p < parts; ++p)
    ranges.push_back({nodes.data() + nodes.size() * p / parts, nodes.data() + nodes.size() * (p + 1) / parts});
  nodes = sortRanges(std::move(ranges));
}

std::vector<Node> sortUnique(std::vector<std::vector<Node>> lists) {
  if (lists.size() == 1) {
    sortUnique(lists[0]);
    return std::move(lists[0]);
  }
  std::vector<Range> ranges;
  for (std::vector<Node> &list : lists)
    ranges.push_back({list.data(), list.data() + list.size()});
  return sortRanges(std::move(ranges));
}
