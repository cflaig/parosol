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

#ifndef PAROSOL_SOLVER_H
#define PAROSOL_SOLVER_H

#include <Eigen/Core>

//! Solves A x = b, exactly or, as a preconditioner, roughly. All functions are collective.
class Solver {
public:
  virtual ~Solver() = default;

  //! Returns the number of iterations. b may be overwritten; whether x is a
  //! start value depends on the solver.
  virtual int Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) = 0;
};

#endif
