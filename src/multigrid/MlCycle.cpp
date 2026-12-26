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

namespace {
Eigen::VectorXd zeros(StiffnessMatrix &matrix) {
  Eigen::VectorXd v;
  threads::setZero(v, matrix.GetNrDofs());
  return v;
}
} // namespace

MlCycle::MlCycle(StiffnessMatrix &finest, std::vector<CoarseLevel> coarse, const MlOptions &options)
    : _coarse(std::move(coarse)) {
  if (_coarse.empty())
    throw std::invalid_argument("Multigrid needs at least one coarse level");
  StiffnessMatrix *matrix = &finest;
  for (CoarseLevel &next : _coarse) {
    _levels.push_back(std::make_unique<Level>(*matrix, next, options));
    matrix = next.matrix.get();
  }
  _coarseSolver = std::make_unique<CoarseSolver>(*matrix);
}

MlCycle::Level::Level(StiffnessMatrix &matrix, CoarseLevel &next, const MlOptions &options)
    : matrix(matrix), transfer(*next.transfer), residual(zeros(matrix)), correction(zeros(matrix)),
      coarseResidual(zeros(*next.matrix)), coarseCorrection(zeros(*next.matrix)),
      smoother(matrix, smootherSteps(matrix, options, residual, correction), residual, correction) {}

std::vector<SmootherStep> MlCycle::smootherSteps(StiffnessMatrix &matrix, const MlOptions &options,
                                                 Eigen::VectorXd &work1, Eigen::VectorXd &work2) {
  const double largest = estimateLargestEigenvalue(matrix, options.eigenIterations, work1, work2);
  const double upper = 1.05 * largest; // the estimate may be too small
  return chebyshevFirstKind(options.degree, largest / options.ratio, upper);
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
    _coarseSolver->cg.Solve(b, x);
    return;
  }
  Level &level = *_levels[i];
  level.smoother.Smooth(b, x, PolynomialSmoother::Start::Zero);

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
    level.smoother.Smooth(b, x, PolynomialSmoother::Start::Given);
  }

  // Nodes without elements have a zero diagonal.
  const Eigen::VectorXd &inverse = level.matrix.InverseDiagonal();
  threads::inRanges(size_t(inverse.size()), [&](size_t begin, size_t end) {
    for (Eigen::Index node = Eigen::Index(begin); node < Eigen::Index(end); ++node)
      if (inverse[node] == 0)
        x.segment<3>(3 * node).setZero();
  });
}
