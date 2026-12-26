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

#include "PCGSolver.h"
#include "Log.h"
#include "Threads.h"

#include <cmath>

using threads::assign;

int PCGSolver::Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) {
  Eigen::VectorXd &r = b, d; // residual and direction
  _matrix.Apply(x, d);
  assign(r, r - d);

  _preconditioner.Solve(r, d);
  double rz = _matrix.dot(r, d); // z is the residual after the preconditioner
  double norm = std::sqrt(_matrix.dot(r, r));
  const double firstNorm = norm > 0 ? norm : 1, firstRz = rz; // zero if all nodes are fixed
  Log log(_verbose);
  log.precision(13) << std::scientific << "Initial Residuum: " << firstNorm << std::endl;

  Eigen::VectorXd work; // A d, then z
  threads::setZero(work, _matrix.GetNrDofs());
  int iterations = 0;
  auto done = [&] { return iterations >= _maxIterations || !(norm / firstNorm > _tolerance); };
  while (!done()) {
    log << "Iteration: " << iterations << "\t Residuum precondioned: " << std::sqrt(rz) / std::sqrt(firstRz)
        << "\t Residuum: " << norm / firstNorm << std::endl;
    _matrix.Apply(d, work);
    const double length = rz / _matrix.dot(d, work);
    assign(x, x + length * d);
    assign(r, r - length * work);
    norm = std::sqrt(_matrix.dot(r, r));
    ++iterations;
    if (done())
      break; // before another application of the preconditioner

    _preconditioner.Solve(r, work);
    const double previous = rz;
    rz = _matrix.dot(r, work);
    assign(d, work + rz / previous * d);
  }
  log << "Total iterations: " << iterations << "\t Residuum:                " << norm / firstNorm << std::endl;
  return iterations;
}
