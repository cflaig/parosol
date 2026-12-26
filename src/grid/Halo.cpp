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
#include <utility>

Halo::Halo(std::vector<Node> &nodes, const KeyRanges &ranges) {
  MPI_Comm_rank(MPI_COMM_WORLD, &_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &_ranks);
  auto begin = [&](int r) {
    return std::lower_bound(nodes.begin(), nodes.end(), Node{ranges.begin[r]});
  };

  // Request the ghosts from their owners.
  std::vector<t_octree_key> ghostKeys;
  for (const auto &part : {std::make_pair(nodes.begin(), begin(_rank)),
                           std::make_pair(begin(_rank + 1), nodes.end())})
    for (auto it = part.first; it != part.second; ++it)
      ghostKeys.push_back(it->key);
  std::vector<int> requested(_ranks), demanded(_ranks), sendBegin(_ranks), recvBegin(_ranks);
  for (t_octree_key key : ghostKeys)
    ++requested[std::min(ranges.owner(key), _ranks - 1)];
  MPI_Alltoall(requested.data(), 1, MPI_INT, demanded.data(), 1, MPI_INT, MPI_COMM_WORLD);
  for (int r = 0; r < _ranks; ++r) {
    _ghosts.add(r, requested[r]);
    _shared.add(r, demanded[r]);
    if (r > 0) {
      sendBegin[r] = sendBegin[r - 1] + requested[r - 1];
      recvBegin[r] = recvBegin[r - 1] + demanded[r - 1];
    }
  }
  std::vector<t_octree_key> sharedKeys(_shared.begin.back());
  MPI_Alltoallv(ghostKeys.data(), requested.data(), sendBegin.data(), MPI_LONG, sharedKeys.data(),
                demanded.data(), recvBegin.data(), MPI_LONG, MPI_COMM_WORLD);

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

  const auto first = begin(_rank);
  _owned = t_index(begin(_rank + 1) - first);
  _sharedIndex.reserve(sharedKeys.size());
  for (t_octree_key key : sharedKeys)
    _sharedIndex.push_back(
        t_index(std::lower_bound(nodes.begin(), nodes.end(), Node{key}) - first));
  std::rotate(nodes.begin(), first, first + _owned);
  _buffer.resize(3 * _sharedIndex.size());
}

void Halo::startImport(Eigen::VectorXd &v) {
  for (size_t i = 0; i < _ghosts.rank.size(); ++i)
    MPI_Irecv(v.data() + 3 * size_t(_owned + _ghosts.begin[i]),
              3 * (_ghosts.begin[i + 1] - _ghosts.begin[i]), MPI_DOUBLE, _ghosts.rank[i], 99,
              MPI_COMM_WORLD, &_ghosts.request[i]);
  threads::inRanges(_sharedIndex.size(), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i)
      for (int c = 0; c < 3; ++c)
        _buffer[3 * i + c] = v[3 * size_t(_sharedIndex[i]) + c];
  });
  for (size_t i = 0; i < _shared.rank.size(); ++i)
    MPI_Isend(_buffer.data() + 3 * size_t(_shared.begin[i]),
              3 * (_shared.begin[i + 1] - _shared.begin[i]), MPI_DOUBLE, _shared.rank[i], 99,
              MPI_COMM_WORLD, &_shared.request[i]);
}

void Halo::finishImport() { waitAll(); }

void Halo::startExport() {
  for (size_t i = 0; i < _shared.rank.size(); ++i)
    MPI_Irecv(_buffer.data() + 3 * size_t(_shared.begin[i]),
              3 * (_shared.begin[i + 1] - _shared.begin[i]), MPI_DOUBLE, _shared.rank[i], 10,
              MPI_COMM_WORLD, &_shared.request[i]);
}

void Halo::finishExport(Eigen::VectorXd &v) {
  for (size_t i = 0; i < _ghosts.rank.size(); ++i)
    MPI_Isend(v.data() + 3 * size_t(_owned + _ghosts.begin[i]),
              3 * (_ghosts.begin[i + 1] - _ghosts.begin[i]), MPI_DOUBLE, _ghosts.rank[i], 10,
              MPI_COMM_WORLD, &_ghosts.request[i]);
  waitAll();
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
  double local = 0, global = 0;
  for (double p : part)
    local += p;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return global;
}
