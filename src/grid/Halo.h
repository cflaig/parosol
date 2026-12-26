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

#ifndef PAROSOL_HALO_H
#define PAROSOL_HALO_H

#include "Communicator.h"
#include "Node.h"
#include "KeyRanges.h"
#include <Eigen/Core>
#include <numeric>
#include <vector>

/*! Exchange of nodal vectors (3 values per node) between ranks.
 *
 * Local vectors hold the owned nodes first, then the ghosts: copies of nodes
 * that belong to other ranks, ordered by owner. An import copies the owned
 * values to the ghosts, an export adds the ghost values to the owned ones.
 * Between start and finish other work can be done, but only one import and
 * one export may be open at a time.
 */
class Halo {
public:
  Halo() = default;

  /*! Finds the owners of the ghosts among the sorted nodes.
   *
   * Nodes that other ranks need and that are missing here are added. Moves
   * the owned nodes to the front; the ghosts stay sorted by key. Collective.
   */
  Halo(std::vector<Node> &nodes, const KeyRanges &ranges);

  const Communicator &comm() const { return _comm; }
  int rank() const { return _comm.rank(); }
  int ranks() const { return _comm.size(); }
  t_index owned() const { return _owned; }

  //! Set the owned values before the start; the ghosts are valid after finish.
  void startImport(Eigen::VectorXd &v);
  void finishImport();

  //! The ghosts must be complete at finish. They are not changed.
  void startExport();
  void finishExport(Eigen::VectorXd &v);

  void import(Eigen::VectorXd &v) {
    startImport(v);
    finishImport();
  }

  /*! One value of each ghost, in their order: value(i) of the owned node i of the
   * rank that owns the ghost. For data that is needed once. Collective. */
  template <class Value> auto ghostValues(Value value) const {
    std::vector<size_t> begin(size_t(ranks()) + 1);
    for (size_t i = 0; i < _shared.rank.size(); ++i)
      begin[size_t(_shared.rank[i]) + 1] = _shared.begin[i + 1] - _shared.begin[i];
    std::partial_sum(begin.begin(), begin.end(), begin.begin());
    std::vector<decltype(value(t_index()))> values;
    values.reserve(_sharedIndex.size());
    for (t_index i : _sharedIndex)
      values.push_back(value(i));
    return _comm.exchange(values.data(), begin);
  }

  //! Global dot product over the owned nodes.
  double dot(const Eigen::VectorXd &a, const Eigen::VectorXd &b) const;

private:
  // Nodes for or from some ranks, one after the other; begin has one more entry.
  struct Neighbours {
    std::vector<int> rank;
    std::vector<t_index> begin = {0};

    //! table: where the nodes of each rank begin.
    void set(const std::vector<size_t> &table);
  };
  enum Tag { Export = 10, Import = 99 };
  //! Calls message(rank, values, number of values) for every neighbour.
  template <class Message> static void forEach(const Neighbours &with, double *values, Message message) {
    for (size_t i = 0; i < with.rank.size(); ++i)
      message(with.rank[i], values + 3 * size_t(with.begin[i]),
              3 * size_t(with.begin[i + 1] - with.begin[i]));
  }

  Communicator _comm;
  Messages _messages;
  t_index _owned = 0;
  Neighbours _ghosts;                // by owner, a contiguous part of the vector
  Neighbours _shared;                // owned nodes that are ghosts elsewhere
  std::vector<t_index> _sharedIndex; // their local indices
  std::vector<double> _buffer;
};

#endif
