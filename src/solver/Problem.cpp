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

#include "Problem.h"
#include "Threads.h"

#include <algorithm>
#include <cmath>

Problem::Problem(StiffnessMatrix &matrix, const BoundarySet &boundary)
    : _matrix(matrix), _boundary(boundary), _x(Prescribed()) {}

Eigen::VectorXd Problem::Prescribed() const {
  Eigen::VectorXd x;
  threads::setZero(x, _matrix.GetNrDofs()); // also the ghosts
  const DofValues &fixed = _boundary.fixed;
  for (size_t i = 0; i < fixed.size(); ++i)
    x[fixed.dof[i]] = fixed.value[i];
  return x;
}

Eigen::VectorXd Problem::RightHandSide() const {
  const DofValues &fixed = _boundary.fixed, &loaded = _boundary.loaded;
  // Move the prescribed displacements to the right-hand side.
  Eigen::VectorXd x = Prescribed(), b;
  _matrix.ApplyUnconstrained(x, b);
  threads::assign(b, -1 * b);
  for (size_t i = 0; i < loaded.size(); ++i)
    b[loaded.dof[i]] += loaded.value[i];
  for (size_t i = 0; i < fixed.size(); ++i)
    b[fixed.dof[i]] = fixed.value[i];
  return b;
}

int Problem::Solve(Solver &solver) {
  Eigen::VectorXd b = RightHandSide(); // the solver turns it into the residual
  return solver.Solve(b, _x);
}

double Problem::Residual() {
  Eigen::VectorXd r;
  _matrix.Apply(_x, r);
  threads::assign(r, RightHandSide() - r);
  return std::sqrt(_matrix.dot(r, r));
}

Eigen::VectorXd Problem::Forces() {
  Eigen::VectorXd f;
  _matrix.ApplyUnconstrained(_x, f);
  return f;
}

void Problem::Reaction(double sum[3]) {
  const Eigen::VectorXd force = Forces();
  std::fill(sum, sum + 3, 0.0);
  const DofValues &fixed = _boundary.fixed;
  for (size_t i = 0; i < fixed.size(); ++i)
    if (std::abs(fixed.value[i]) > 1e-12) // the reader replaces 0 by 1e-16
      sum[fixed.dof[i] % 3] += force[fixed.dof[i]];
}
