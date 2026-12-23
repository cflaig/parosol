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

#ifndef PROBLEM_H
#define PROBLEM_H

#include "BoundarySet.h"
#include "Solver.h"
#include "StiffnessMatrix.h"

//! The linear system K x = b with boundary conditions.
class Problem {
public:
  Problem(StiffnessMatrix &matrix, const BoundarySet &boundary);

  //! Solves with the current solution as start vector.
  int Solve(Solver &solver);

  //! Norm of b - K x, computed anew.
  double Residual();

  Eigen::VectorXd &Solution() { return _x; }

  //! Nodal forces of the solution, including the reactions at fixed nodes.
  Eigen::VectorXd Forces();

private:
  StiffnessMatrix &_matrix;
  Eigen::VectorXd _x, _b;
};

#endif /* PROBLEM_H */
