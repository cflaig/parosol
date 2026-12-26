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

#ifndef PAROSOL_RANK_GRID_H
#define PAROSOL_RANK_GRID_H

#include "Communicator.h"

#include <algorithm>
#include <array>
#include <vector>

/*! The ranks arranged as a box of nearly equal sides, x fastest, so that every
 * rank can read one block of an image. */
class RankGrid {
public:
  explicit RankGrid(const Communicator &comm = Communicator()) : RankGrid(comm.rank(), comm.size()) {}
  RankGrid(int rank, int ranks) : _size(box(ranks)) {
    _position = {rank % _size[0], rank / _size[0] % _size[1], rank / _size[0] / _size[1]};
  }

  //! Number of ranks along an axis, 0 to 2 for x to z.
  int size(int axis) const { return _size[axis]; }
  //! Where this rank is along an axis, from 0 on.
  int position(int axis) const { return _position[axis]; }

private:
  // The largest prime factors first, each to the shortest side.
  static std::array<int, 3> box(int ranks) {
    std::vector<int> factors; // increasing
    for (int p = 2; ranks > 1; ++p)
      for (; ranks % p == 0; ranks /= p)
        factors.push_back(p);
    std::array<int, 3> side = {1, 1, 1};
    for (; !factors.empty(); factors.pop_back()) {
      side[0] *= factors.back();
      std::sort(side.begin(), side.end());
    }
    return side;
  }

  std::array<int, 3> _size, _position;
};

#endif
