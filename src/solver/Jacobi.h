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

#ifndef PAROSOL_JACOBI_H
#define PAROSOL_JACOBI_H

#include "Solver.h"
#include "StiffnessMatrix.h"
#include "Threads.h"

//! Divides by the diagonal, the simplest preconditioner.
class Jacobi : public Solver {
public:
  explicit Jacobi(StiffnessMatrix &matrix) : _inverseDiagonal(matrix.InverseDiagonal()) {}

  int Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) override {
    x.resize(b.size());
    threads::inRanges(size_t(_inverseDiagonal.size()), [&](size_t begin, size_t end) {
      for (size_t node = begin; node < end; ++node)
        for (size_t k = 3 * node; k < 3 * node + 3; ++k)
          x[Eigen::Index(k)] = _inverseDiagonal[Eigen::Index(node)] * b[Eigen::Index(k)];
    });
    return 1;
  }

private:
  const Eigen::VectorXd &_inverseDiagonal;
};

#endif
