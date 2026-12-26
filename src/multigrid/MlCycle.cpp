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

#include "MlCycle.h"
#include "Threads.h"

#include <stdexcept>
#include <utility>

MlCycle::MlCycle(StiffnessMatrix &finest, std::vector<CoarseLevel> coarse,
                 const MlOptions &options)
    : _coarse(std::move(coarse)) {
  if (_coarse.empty())
    throw std::invalid_argument("Multigrid needs at least one coarse level");
  StiffnessMatrix *matrix = &finest;
  for (CoarseLevel &next : _coarse) {
    _levels.push_back(std::unique_ptr<Level>(new Level{*matrix, *next.transfer, {}, {}, {}, {}, {}, {}}));
    Level &level = *_levels.back();
    threads::setZero(level.residual, matrix->GetNrDofs());
    threads::setZero(level.correction, matrix->GetNrDofs());
    threads::setZero(level.coarseResidual, next.matrix->GetNrDofs());
    threads::setZero(level.coarseCorrection, next.matrix->GetNrDofs());
    // The smoothers use two vectors of the cycle as scratch space.
    level.preSmoother = std::make_unique<Chebyshev>(*matrix, options.degree, true, level.residual,
                                                    level.correction, options.eigenIterations, 0, 0,
                                                    options.ratio);
    level.postSmoother = std::make_unique<Chebyshev>(*level.preSmoother, false);
    matrix = next.matrix.get();
  }
  _coarseSolver = std::make_unique<MlLevelCG>(*matrix);
}

void MlCycle::MaterialChanged() {
  for (CoarseLevel &level : _coarse)
    level.updateMaterial();
}

int MlCycle::Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) {
  cycle(0, b, x);
  return 1;
}

void MlCycle::cycle(size_t i, Eigen::VectorXd &b, Eigen::VectorXd &x) {
  if (i == _levels.size()) {
    _coarseSolver->Solve(b, x);
    return;
  }
  Level &level = *_levels[i];
  level.preSmoother->Solve(b, x);

  for (int repeat = 0; repeat < 2; ++repeat) { // W-cycle
    level.matrix.Apply(x, level.residual);
    threads::assign(level.residual, b - level.residual);
    threads::setZero(level.coarseResidual, level.coarseResidual.size());
    level.transfer.Restrict(level.residual, level.coarseResidual);

    threads::setZero(level.coarseCorrection, level.coarseCorrection.size());
    cycle(i + 1, level.coarseResidual, level.coarseCorrection);

    threads::setZero(level.correction, level.correction.size());
    level.transfer.Prolongate(level.coarseCorrection, level.correction);
    threads::assign(x, x + level.correction);
    level.postSmoother->Solve(b, x);
  }

  // Nodes without elements have a zero diagonal.
  const Eigen::VectorXd &diagonal = level.matrix.Diagonal();
  threads::inRanges(size_t(diagonal.size()), [&](size_t begin, size_t end) {
    for (Eigen::Index j = Eigen::Index(begin); j < Eigen::Index(end); ++j)
      if (diagonal[j] == 0)
        x[j] = 0;
  });
}
