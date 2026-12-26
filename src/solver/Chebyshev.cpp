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

#include "Chebyshev.h"
#include "Jacobi.h"
#include "Log.h"
#include "Spectrum.h"
#include "Threads.h"

#include <stdexcept>

// Saad, Iterative Methods for Sparse Linear Systems, 2nd ed., Algorithm 12.1
std::vector<SmootherStep> chebyshevFirstKind(int degree, double lower, double upper) {
  if (!(lower > 0 && upper > lower))
    throw std::invalid_argument("The smoother needs an interval of positive eigenvalues");
  const double centre = (upper + lower) / 2, inverseHalfWidth = 2 / (upper - lower);
  const double sigma = centre * inverseHalfWidth;
  std::vector<SmootherStep> steps = {{0, 1 / centre}};
  double rho = 1 / sigma;
  while (int(steps.size()) < degree) {
    const double next = 1 / (2 * sigma - rho);
    steps.push_back({next * rho, 2 * next * inverseHalfWidth});
    rho = next;
  }
  return steps;
}

double estimateLargestEigenvalue(StiffnessMatrix &matrix, int maxIterations, Eigen::VectorXd &work1,
                                 Eigen::VectorXd &work2) {
  Jacobi jacobi(matrix);
  const SpectrumEstimate estimate = estimateSpectrum(matrix, jacobi, maxIterations, work1, work2);
  Log().precision(13) << estimate << " limit=" << maxIterations << "\n";
  if (!estimate.converged)
    throw std::runtime_error("Chebyshev eigenvalue estimate did not converge; increase --eigen-max-iterations");
  return estimate.largest;
}

// Both vectors in one pass, which saves reading p a second time from memory.
template <class Residual, class Change>
void PolynomialSmoother::step(Residual residual, Change change, Eigen::VectorXd &x) {
  threads::inRanges(size_t(_inverseDiagonal.size()), [&](size_t begin, size_t end) {
    const double *inverse = _inverseDiagonal.data();
    double *p = _p.data(), *to = x.data();
    for (size_t node = begin; node < end; ++node)
      for (size_t k = 3 * node; k < 3 * node + 3; ++k) {
        p[k] = change(p[k], inverse[node] * residual(k));
        to[k] += p[k];
      }
  });
}

void PolynomialSmoother::Smooth(const Eigen::VectorXd &b, Eigen::VectorXd &x, Start start) {
  const double length = _steps[0].length, *from = b.data();
  _p.resize(b.size());
  auto first = [=](double, double correction) { return correction * length; };
  if (start == Start::Zero) {
    threads::setZero(x, b.size());
    step([=](size_t k) { return from[k]; }, first, x);
  } else {
    _matrix.Apply(x, _Ax);
    step([from, Ax = _Ax.data()](size_t k) { return from[k] - Ax[k]; }, first, x);
  }
  for (size_t i = 1; i < _steps.size(); ++i) {
    _matrix.Apply(x, _Ax);
    step([from, Ax = _Ax.data()](size_t k) { return from[k] - Ax[k]; },
         [s = _steps[i]](double p, double correction) { return s.momentum * p + correction * s.length; }, x);
  }
}
