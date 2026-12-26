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

#ifndef PAROSOL_MLCYCLE_H
#define PAROSOL_MLCYCLE_H

#include "Chebyshev.h"
#include "Jacobi.h"
#include "PCGSolver.h"
#include "Solver.h"
#include "StiffnessMatrix.h"
#include "Transfer.h"

#include <functional>
#include <memory>
#include <vector>

//! One coarse level: its operator and the transfer to the next finer level.
struct CoarseLevel {
  std::shared_ptr<void> grid; //!< keeps the grid alive that the others refer to
  std::unique_ptr<StiffnessMatrix> matrix;
  std::unique_ptr<Transfer> transfer;
  //! Takes over a change of the material of the next finer level.
  std::function<void()> updateMaterial;
};

struct MlOptions {
  int degree = 10;           //!< of the Chebyshev smoother
  double ratio = 16;         //!< largest eigenvalue / lower bound
  int eigenIterations = 100; //!< limit of the spectral estimation per level
};

//! A preconditioner that can follow changes of the material.
class MaterialSolver : public Solver {
public:
  //! To be called after the material of the finest level has changed.
  virtual void MaterialChanged() = 0;
};

/*! Multigrid W-cycle with Chebyshev smoothing.
 *
 * Knows only operators and transfers, not the grids. The coarsest level is
 * solved with a few iterations of PCG.
 */
class MlCycle : public MaterialSolver {
public:
  //! coarse: at least one level, from fine to coarse.
  MlCycle(StiffnessMatrix &finest, std::vector<CoarseLevel> coarse, const MlOptions &options);

  int Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) override;

  /*! Updates the coarse levels after the material of the finest one has
   * changed, almost without memory. The structure of the grids and the eigenvalue bounds of
   * the smoothers stay. */
  void MaterialChanged() override;

private:
  // A level and what it needs to pass on its residual to the next coarser one
  struct Level {
    Level(StiffnessMatrix &matrix, CoarseLevel &next, const MlOptions &options);

    StiffnessMatrix &matrix;
    Transfer &transfer;
    Eigen::VectorXd residual, correction, coarseResidual, coarseCorrection;
    PolynomialSmoother smoother; // uses residual and correction as work vectors
  };
  // A few iterations are enough for the coarsest level.
  struct CoarseSolver {
    explicit CoarseSolver(StiffnessMatrix &matrix) : jacobi(matrix), cg(matrix, jacobi, 1e-7, 20, false) {}
    Jacobi jacobi;
    PCGSolver cg;
  };
  static std::vector<SmootherStep> smootherSteps(StiffnessMatrix &matrix, const MlOptions &options,
                                                 Eigen::VectorXd &work1, Eigen::VectorXd &work2);
  void cycle(size_t level, Eigen::VectorXd &b, Eigen::VectorXd &x);

  std::vector<CoarseLevel> _coarse;
  std::vector<std::unique_ptr<Level>> _levels; // all but the coarsest
  std::unique_ptr<CoarseSolver> _coarseSolver;
};

#endif
