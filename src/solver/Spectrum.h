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

#ifndef PAROSOL_SPECTRUM_H
#define PAROSOL_SPECTRUM_H

#include "Solver.h"
#include "StiffnessMatrix.h"

#include <Eigen/Core>
#include <iosfwd>

//! Extreme eigenvalues of a preconditioned matrix, as far as they are known.
struct SpectrumEstimate {
  double largest = 0, smallest = 0;
  bool converged = false; //!< must be checked before the values are used

  int iterations = 0;
  double relativeResidual = 0; //!< of the largest value as an eigenvalue
  double relativeChange = 1;   //!< of the largest value since the last check
  bool complete = false;       //!< the iteration has seen the whole spectrum of its start vector
};
std::ostream &operator<<(std::ostream &stream, const SpectrumEstimate &estimate);

/*! Estimates them with one product per iteration and three vectors.
 *
 * Every five iterations the largest value is checked. It is accepted if its
 * relative residual and its relative change were both below 1 % in two checks
 * one after the other. It is no proven upper bound. The smallest value is not
 * checked. Without unknowns, i.e. if all are fixed, both values are 1.
 * Throws if matrix or preconditioner are not positive definite.
 * Overwrites work1 and work2. Collective.
 */
SpectrumEstimate estimateSpectrum(StiffnessMatrix &matrix, Solver &preconditioner, int maxIterations,
                                  Eigen::VectorXd &work1, Eigen::VectorXd &work2);

#endif
