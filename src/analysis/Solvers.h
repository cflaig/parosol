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

#ifndef PAROSOL_SOLVERS_H
#define PAROSOL_SOLVERS_H

#include "Discretization.h"
#include "Options.h"
#include "PCGSolver.h"

#include <memory>

//! The multigrid preconditioner. Collective.
template <class D>
std::unique_ptr<MaterialSolver> makePreconditioner(typename D::Operator &matrix, const Options &options,
                                                   const MlOptions &smoother) {
  return std::make_unique<MlCycle>(
      matrix, buildCoarseLevels<D>(matrix, options.level, options.denseElement), smoother);
}

//! The conjugate gradients with that preconditioner for a linear system. Collective.
template <class D>
std::unique_ptr<Solver> makeLinearSolver(typename D::Operator &matrix, const Options &options) {
  class Preconditioned : public PCGSolver {
  public:
    Preconditioned(typename D::Operator &matrix, std::unique_ptr<MaterialSolver> preconditioner, const Options &options)
        : PCGSolver(matrix, *preconditioner, options.tol, options.maxIterations, true, 1),
          _preconditioner(std::move(preconditioner)) {}

  private:
    std::unique_ptr<MaterialSolver> _preconditioner;
  };
  return std::make_unique<Preconditioned>(matrix, makePreconditioner<D>(matrix, options, options.multigrid), options);
}

#endif
