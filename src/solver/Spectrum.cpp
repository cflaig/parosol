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

#include "Spectrum.h"
#include "Threads.h"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double positive(double value, const char *what) {
  if (!(value > 0) || !std::isfinite(value))
    throw std::runtime_error(std::string("Eigenvalue estimate: ") + what + " is not positive");
  return value;
}

/* The Lanczos iteration in the form of conjugate gradients. The step lengths of
 * CG are the entries of a small tridiagonal matrix, whose eigenvalues (Ritz
 * values) approach those of the preconditioned matrix, the extreme ones first.
 * So no basis of large vectors has to be stored. */
class Lanczos {
public:
  struct RitzValues {
    double smallest, largest;
    double residual; // norm of A v - largest v for the approximate eigenvector v
  };

  // Uses r and d as work vectors.
  Lanczos(StiffnessMatrix &matrix, Solver &preconditioner, Eigen::VectorXd &r, Eigen::VectorXd &d)
      : _matrix(matrix), _preconditioner(preconditioner), _r(r), _d(d) {
    _matrix.SetVectorRandom(_r);
    _empty = _matrix.dot(_r, _r) == 0;
    if (_empty)
      return;
    _preconditioner.Solve(_r, _d);
    _work.resize(_matrix.GetNrDofs());
    _norm = _firstNorm = positive(_matrix.dot(_r, _d), "the norm of the start vector");
  }

  // One iteration of CG with step length alpha and new direction z + beta d.
  void step() {
    _matrix.Apply(_d, _work);
    const double alpha = positive(_norm / positive(_matrix.dot(_d, _work), "the energy of a direction"), "a step");
    _diagonal.push_back(1 / alpha + (_diagonal.empty() ? 0 : _beta / _alpha));
    if (_diagonal.size() > 1)
      _coupling.push_back(std::sqrt(_beta) / _alpha);

    threads::assign(_r, _r - alpha * _work);
    _preconditioner.Solve(_r, _work);
    const double norm = _matrix.dot(_r, _work);
    if (norm != 0) // reached if the start vector has few eigenvectors
      positive(norm, "the norm of a residual");
    _alpha = alpha;
    _beta = norm / _norm;
    _norm = norm;
    threads::assign(_d, _work + _beta * _d);
  }

  //! There are no unknowns: no nodes, or all are fixed.
  bool empty() const { return _empty; }
  int steps() const { return int(_diagonal.size()); }
  //! No residual is left, so the Ritz values are eigenvalues.
  bool complete() const {
    constexpr double eps = std::numeric_limits<double>::epsilon();
    return _norm / _firstNorm <= eps * eps;
  }

  RitzValues ritzValues() const {
    using Values = Eigen::Map<const Eigen::VectorXd>;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> small;
    small.computeFromTridiagonal(Values(_diagonal.data(), steps()), Values(_coupling.data(), steps() - 1),
                                 Eigen::ComputeEigenvectors);
    if (small.info() != Eigen::Success)
      throw std::runtime_error("Eigenvalue estimate: the tridiagonal problem has not converged");
    const int last = steps() - 1;
    const double nextCoupling = std::sqrt(_beta) / _alpha;
    return {small.eigenvalues()[0], positive(small.eigenvalues()[last], "the largest eigenvalue"),
            std::abs(nextCoupling * small.eigenvectors()(last, last))};
  }

private:
  StiffnessMatrix &_matrix;
  Solver &_preconditioner;
  Eigen::VectorXd &_r, &_d; // residual and direction
  Eigen::VectorXd _work;
  bool _empty;
  double _norm, _firstNorm;                 // squared, of the residual with the preconditioner
  double _alpha = 0, _beta = 0;             // of the last step
  std::vector<double> _diagonal, _coupling; // the tridiagonal matrix
};

} // namespace

SpectrumEstimate estimateSpectrum(StiffnessMatrix &matrix, Solver &preconditioner, int maxIterations,
                                  Eigen::VectorXd &work1, Eigen::VectorXd &work2) {
  constexpr int interval = 5;
  constexpr double tolerance = 0.01;
  if (maxIterations < 1)
    throw std::invalid_argument("Eigenvalue estimate: the iteration limit must be positive");

  Lanczos lanczos(matrix, preconditioner, work1, work2);
  SpectrumEstimate estimate;
  if (lanczos.empty()) { // the preconditioned matrix is the identity on the fixed ones
    estimate.largest = estimate.smallest = 1;
    estimate.converged = estimate.complete = true;
    return estimate;
  }
  double previous = 0; // the largest value at the last check
  int passed = 0;      // checks one after the other
  while (!estimate.converged && !lanczos.complete() && lanczos.steps() < maxIterations) {
    lanczos.step();
    const bool check = lanczos.steps() % interval == 0;
    if (!check && !lanczos.complete() && lanczos.steps() < maxIterations)
      continue;

    const Lanczos::RitzValues values = lanczos.ritzValues();
    estimate.largest = values.largest;
    estimate.smallest = values.smallest;
    estimate.relativeResidual = values.residual / values.largest;
    estimate.relativeChange = previous > 0 ? std::abs(values.largest - previous) / values.largest : 1;
    if (check) {
      const bool good = estimate.relativeChange < tolerance && estimate.relativeResidual < tolerance;
      passed = good ? passed + 1 : 0;
      previous = values.largest;
    }
    estimate.converged = passed >= 2 || (lanczos.complete() && estimate.relativeResidual < tolerance);
  }
  estimate.iterations = lanczos.steps();
  estimate.complete = lanczos.complete();
  return estimate;
}

std::ostream &operator<<(std::ostream &stream, const SpectrumEstimate &e) {
  return stream << "Spectral estimate: iterations=" << e.iterations << " converged=" << e.converged << " largest=" << e.largest
                << " relative_ritz_residual=" << e.relativeResidual << " relative_change=" << e.relativeChange
                << " complete=" << e.complete;
}
