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

#ifndef PAROSOL_PCG_SOLVER_H
#define PAROSOL_PCG_SOLVER_H

#include "Solver.h"
#include "StiffnessMatrix.h"

//! Preconditioned conjugate gradients with two vectors besides b and x.
class PCGSolver : public Solver {
public:
  //! tolerance: of the residual, relative to that of the start value.
  //! verbose: writes the residual of every iteration.
  PCGSolver(StiffnessMatrix &matrix, Solver &preconditioner, double tolerance, int maxIterations, bool verbose)
      : _matrix(matrix), _preconditioner(preconditioner), _tolerance(tolerance),
        _maxIterations(maxIterations), _verbose(verbose) {}

  //! Starts with x. b becomes the residual.
  int Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) override;

private:
  StiffnessMatrix &_matrix;
  Solver &_preconditioner;
  const double _tolerance;
  const int _maxIterations;
  const bool _verbose;
};

#endif
