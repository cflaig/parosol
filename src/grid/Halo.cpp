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

#include "Halo.h"
#include "Threads.h"

#include <algorithm>
#include <numeric>
#include <utility>

void Halo::Neighbours::set(const std::vector<size_t> &table) {
  for (size_t r = 0; r + 1 < table.size(); ++r)
    if (table[r + 1] > table[r]) {
      rank.push_back(int(r));
      begin.push_back(t_index(table[r + 1]));
    }
}

Halo::Halo(std::vector<Node> &nodes, const KeyRanges &ranges) {
  auto begin = [&](int r) {
    return std::lower_bound(nodes.begin(), nodes.end(), Node{ranges.begin[r]});
  };

  // Request the ghosts from their owners.
  std::vector<t_octree_key> ghostKeys;
  for (const auto &part : {std::make_pair(nodes.begin(), begin(rank())),
                           std::make_pair(begin(rank() + 1), nodes.end())})
    for (auto it = part.first; it != part.second; ++it)
      ghostKeys.push_back(it->key);
  std::vector<size_t> requested(ranks() + 1), demanded;
  for (t_octree_key key : ghostKeys)
    ++requested[std::min(ranges.owner(key), ranks() - 1) + 1];
  std::partial_sum(requested.begin(), requested.end(), requested.begin());
  const std::vector<t_octree_key> sharedKeys = _comm.exchange(ghostKeys.data(), requested, &demanded);
  _ghosts.set(requested);
  _shared.set(demanded);

  // Add the nodes that only elements of other ranks use.
  std::vector<t_octree_key> missing;
  for (t_octree_key key : sharedKeys)
    if (!std::binary_search(nodes.begin(), nodes.end(), Node{key}))
      missing.push_back(key);
  std::sort(missing.begin(), missing.end());
  missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
  const size_t present = nodes.size();
  nodes.reserve(present + missing.size());
  for (t_octree_key key : missing)
    nodes.push_back(Node{key});
  std::inplace_merge(nodes.begin(), nodes.begin() + present, nodes.end());

  const auto first = begin(rank());
  _owned = t_index(begin(rank() + 1) - first);
  _sharedIndex.reserve(sharedKeys.size());
  for (t_octree_key key : sharedKeys)
    _sharedIndex.push_back(
        t_index(std::lower_bound(nodes.begin(), nodes.end(), Node{key}) - first));
  std::rotate(nodes.begin(), first, first + _owned);
  _buffer.resize(3 * _sharedIndex.size());
}

void Halo::startImport(Eigen::VectorXd &v) {
  forEach(_ghosts, v.data() + 3 * size_t(_owned), [&](int from, double *values, size_t n) {
    _messages.receive(from, values, n, Import);
  });
  threads::inRanges(_sharedIndex.size(), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i)
      for (int c = 0; c < 3; ++c)
        _buffer[3 * i + c] = v[3 * size_t(_sharedIndex[i]) + c];
  });
  forEach(_shared, _buffer.data(), [&](int to, double *values, size_t n) {
    _messages.send(to, values, n, Import);
  });
}

void Halo::finishImport() { _messages.wait(); }

void Halo::startExport() {
  forEach(_shared, _buffer.data(), [&](int from, double *values, size_t n) {
    _messages.receive(from, values, n, Export);
  });
}

void Halo::finishExport(Eigen::VectorXd &v) {
  forEach(_ghosts, v.data() + 3 * size_t(_owned), [&](int to, double *values, size_t n) {
    _messages.send(to, values, n, Export);
  });
  _messages.wait();
  for (size_t i = 0; i < _sharedIndex.size(); ++i)
    for (int c = 0; c < 3; ++c)
      v[3 * size_t(_sharedIndex[i]) + c] += _buffer[3 * i + c];
}

double Halo::dot(const Eigen::VectorXd &a, const Eigen::VectorXd &b) const {
  // Block by block, to limit the growth of rounding errors. The sum of the
  // blocks does not depend on the number of threads.
  constexpr size_t block = 8192;
  const size_t length = 3 * size_t(_owned);
  std::vector<double> part((length + block - 1) / block);
  threads::inRanges(part.size(), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const Eigen::Index start = Eigen::Index(i * block),
                         size = Eigen::Index(std::min(block, length - i * block));
      part[i] = a.segment(start, size).dot(b.segment(start, size));
    }
  }, 1);
  double local = 0;
  for (double p : part)
    local += p;
  return _comm.sum(local);
}
