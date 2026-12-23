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

#include <cmath>

Problem::Problem(StiffnessMatrix &matrix, const BoundarySet &boundary) : _matrix(matrix) {
  const DofValues &fixed = boundary.fixed, &loaded = boundary.loaded;
  _x.setZero(matrix.GetNrDofs());
  for (size_t i = 0; i < fixed.size(); ++i)
    _x[fixed.dof[i]] = fixed.value[i];

  // Move the prescribed displacements to the right-hand side.
  matrix.ApplyUnconstrained(_x, _b);
  _b = -1 * _b;
  for (size_t i = 0; i < loaded.size(); ++i)
    _b[loaded.dof[i]] += loaded.value[i];
  for (size_t i = 0; i < fixed.size(); ++i)
    _b[fixed.dof[i]] = fixed.value[i];

  _x.setZero(); // also the ghosts
  for (size_t i = 0; i < fixed.size(); ++i)
    _x[fixed.dof[i]] = fixed.value[i];
}

int Problem::Solve(Solver &solver) {
  Eigen::VectorXd b = _b; // the solver changes it
  return solver.Solve(b, _x);
}

double Problem::Residual() {
  Eigen::VectorXd r;
  _matrix.Apply(_x, r);
  r = _b - r;
  return std::sqrt(_matrix.dot(r, r));
}

Eigen::VectorXd Problem::Forces() {
  Eigen::VectorXd f;
  _matrix.ApplyUnconstrained(_x, f);
  return f;
}
