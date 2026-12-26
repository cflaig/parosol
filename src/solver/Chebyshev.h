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

#ifndef PAROSOL_CHEBYSHEV_H
#define PAROSOL_CHEBYSHEV_H

#include "StiffnessMatrix.h"

#include <Eigen/Core>
#include <vector>

/*! One step of a polynomial smoother with the inverse diagonal D^-1:
 *
 *   p = momentum p + length D^-1 (b - A x),   x = x + p
 *
 * The numbers of all steps decide by how much the error of each eigenvector of
 * D^-1 A is damped. The first step has no momentum. */
struct SmootherStep {
  double momentum, length;
};

//! Chebyshev polynomial of the first kind: damps evenly all eigenvalues from lower to upper.
std::vector<SmootherStep> chebyshevFirstKind(int degree, double lower, double upper);

/*! Largest eigenvalue of D^-1 A, an estimate and no bound, see estimateSpectrum.
 * Throws if it has not converged. Overwrites work1 and work2. Collective. */
double estimateLargestEigenvalue(StiffnessMatrix &matrix, int maxIterations, Eigen::VectorXd &work1,
                                 Eigen::VectorXd &work2);

//! Carries out the steps, with one product each. Two smoothers may share the work vectors.
class PolynomialSmoother {
public:
  enum class Start { Zero, Given };

  PolynomialSmoother(StiffnessMatrix &matrix, std::vector<SmootherStep> steps, Eigen::VectorXd &work1,
                     Eigen::VectorXd &work2)
      : _matrix(matrix), _inverseDiagonal(matrix.InverseDiagonal()), _steps(std::move(steps)), _p(work2), _Ax(work1) {}

  //! Start::Zero ignores x and saves a product.
  void Smooth(const Eigen::VectorXd &b, Eigen::VectorXd &x, Start start);

private:
  // p = change(p, D^-1 residual) for the residual that residual(k) gives, and x = x + p
  template <class Residual, class Change> void step(Residual residual, Change change, Eigen::VectorXd &x);

  StiffnessMatrix &_matrix;
  const Eigen::VectorXd &_inverseDiagonal;
  const std::vector<SmootherStep> _steps;
  Eigen::VectorXd &_p, &_Ax;
};

#endif
