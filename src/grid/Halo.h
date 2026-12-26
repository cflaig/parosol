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

#include "Node.h"
#include "Partition.h"
#include <Eigen/Core>
#include <mpi.h>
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

  int rank() const { return _rank; }
  int ranks() const { return _ranks; }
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

  //! Global dot product over the owned nodes.
  double dot(const Eigen::VectorXd &a, const Eigen::VectorXd &b) const;

private:
  // Messages with one neighbour rank each; begin has one more entry.
  struct Neighbours {
    std::vector<int> rank;
    std::vector<t_index> begin = {0};
    std::vector<MPI_Request> request;

    void add(int r, t_index count) {
      if (count == 0)
        return;
      rank.push_back(r);
      begin.push_back(begin.back() + count);
      request.push_back(MPI_REQUEST_NULL);
    }
    void wait() { MPI_Waitall(int(request.size()), request.data(), MPI_STATUSES_IGNORE); }
  };
  void waitAll() {
    _shared.wait();
    _ghosts.wait();
  }

  int _rank = 0, _ranks = 1;
  t_index _owned = 0;
  Neighbours _ghosts;                // by owner, a contiguous part of the vector
  Neighbours _shared;                // owned nodes that are ghosts elsewhere
  std::vector<t_index> _sharedIndex; // their local indices
  std::vector<double> _buffer;
};

#endif
