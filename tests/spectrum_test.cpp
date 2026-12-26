// The estimate of the extreme eigenvalues on small matrices with a known
// spectrum, and the Chebyshev smoother that uses it.
#include "Chebyshev.h"
#include "Spectrum.h"
#include "TestSupport.h"

#include <cmath>
#include <utility>

namespace {

// Three equal values for every node, one per direction
Eigen::VectorXd nodal(const Eigen::VectorXd &v) {
  return v.transpose().replicate(3, 1).reshaped();
}

/* The matrix a for each of the three directions of its nodes. Every rank has the
 * whole matrix, but only a part of the vectors in the dot products. */
class DenseMatrix : public StiffnessMatrix {
public:
  int calls = 0;

  explicit DenseMatrix(Eigen::MatrixXd a) : _a(std::move(a)), _inverseDiagonal(_a.diagonal().cwiseInverse()) {}

  void Apply(Eigen::VectorXd &x, Eigen::VectorXd &y) override {
    ++calls;
    y.resize(x.size());
    Eigen::Map<Directions>(y.data(), _a.rows(), 3) = _a * Eigen::Map<const Directions>(x.data(), _a.rows(), 3);
  }
  void ApplyUnconstrained(Eigen::VectorXd &x, Eigen::VectorXd &y) override { Apply(x, y); }
  const Eigen::VectorXd &InverseDiagonal() override { return _inverseDiagonal; }
  t_index GetNrDofs() override { return t_index(3 * _a.rows()); }
  double dot(Eigen::VectorXd &x, Eigen::VectorXd &y) override {
    const Eigen::Index begin = x.size() * rank() / ranks(), end = x.size() * (rank() + 1) / ranks();
    return allSum(x.segment(begin, end - begin).dot(y.segment(begin, end - begin)));
  }
  void SetVectorRandom(Eigen::VectorXd &x) override {
    x.resize(GetNrDofs());
    for (Eigen::Index i = 0; i < x.size(); ++i)
      x[i] = std::sin((i + 1) * 1.234567);
  }

private:
  using Directions = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
  Eigen::MatrixXd _a;
  Eigen::VectorXd _inverseDiagonal;
};

// Multiplies with a number: 1 is no preconditioner, 0 a broken one.
class Scaling : public Solver {
public:
  explicit Scaling(double factor) : _factor(factor) {}
  int Solve(Eigen::VectorXd &b, Eigen::VectorXd &x) override {
    x = _factor * b;
    return 1;
  }

private:
  double _factor;
};

SpectrumEstimate estimate(DenseMatrix &matrix, int maxIterations = 100, double scaling = 1) {
  Scaling preconditioner(scaling);
  Eigen::VectorXd work1, work2;
  return estimateSpectrum(matrix, preconditioner, maxIterations, work1, work2);
}

template <class Error, class Call> bool throws(Call call) {
  try {
    call();
  } catch (const Error &) {
    return true;
  }
  return false;
}

// The eigenvalues first to last in equal distances
Eigen::MatrixXd diagonalMatrix(int n, double first, double last) {
  return Eigen::VectorXd::LinSpaced(n, first, last).asDiagonal();
}

void checkEstimate() {
  DenseMatrix single(4 * Eigen::MatrixXd::Identity(32, 32));
  const SpectrumEstimate exact = estimate(single);
  require(exact.converged && exact.complete && exact.iterations == 1, "a single eigenvalue takes one iteration");
  require(std::abs(exact.largest - 4) < 1e-12 && std::abs(exact.smallest - 4) < 1e-12, "wrong single eigenvalue");
  require(single.calls == exact.iterations, "the checks need matrix products");

  DenseMatrix spread(diagonalMatrix(160, 1, 10));
  const SpectrumEstimate limited = estimate(spread, 2);
  require(!limited.converged && limited.iterations == 2, "the limit must be reported as not converged");
  const SpectrumEstimate e = estimate(spread);
  require(e.converged && e.iterations < 100 && e.iterations % 5 == 0, "a smooth spectrum has not converged");
  require(e.largest > 9.8 && e.largest <= 10 + 1e-10, "wrong largest eigenvalue");
  require(e.relativeResidual < 0.01 && e.relativeChange < 0.01, "accepted above the tolerance");
  const SpectrumEstimate again = estimate(spread);
  require(again.iterations == e.iterations && std::abs(again.largest - e.largest) < 1e-12, "not reproducible");
}

// Eigenvector (1, -1, 0, ...) of the eigenvalue 1000 is orthogonal to a constant start vector.
Eigen::MatrixXd hiddenMode() {
  Eigen::MatrixXd a = diagonalMatrix(160, 1, 10);
  a(0, 0) = a(1, 1) = 500.5;
  a(0, 1) = a(1, 0) = -499.5;
  return a;
}

void checkHiddenMode() {
  DenseMatrix hidden(hiddenMode());
  const SpectrumEstimate e = estimate(hidden);
  require(e.converged && std::abs(e.largest - 1000) < 1e-5, "missed a mode orthogonal to constants");
}

void checkErrors() {
  DenseMatrix zero(Eigen::MatrixXd::Zero(8, 8)), empty(Eigen::MatrixXd::Zero(0, 0)), good(diagonalMatrix(160, 1, 10));
  require(throws<std::runtime_error>([&] { estimate(zero); }), "accepts the zero matrix");
  require(throws<std::invalid_argument>([&] { estimate(good, 0); }), "accepts no iterations");
  require(throws<std::runtime_error>([&] { estimate(good, 20, 0); }) && good.calls == 0,
          "accepts a preconditioner that gives zero");
  const SpectrumEstimate none = estimate(empty);
  require(none.converged && none.largest == 1 && none.smallest == 1 && empty.calls == 0, "wrong estimate without unknowns");
}

// Not scaled by the diagonal, so that the eigenvalues are known
class Unscaled : public DenseMatrix {
public:
  using DenseMatrix::DenseMatrix;
  const Eigen::VectorXd &InverseDiagonal() override { return _ones = Eigen::VectorXd::Ones(GetNrDofs() / 3); }

private:
  Eigen::VectorXd _ones;
};

// The error of the eigenvector of every eigenvalue is multiplied by damping(eigenvalue).
template <class Damping> void checkDamping(const std::vector<SmootherStep> &steps, double upper, Damping damping) {
  constexpr int n = 50;
  Unscaled matrix(diagonalMatrix(n, upper / n, upper));
  const Eigen::VectorXd solution = Eigen::VectorXd::LinSpaced(3 * n, -1, 2),
                        eigenvalues = nodal(Eigen::VectorXd::LinSpaced(n, upper / n, upper)),
                        b = eigenvalues.cwiseProduct(solution);
  Eigen::VectorXd work1, work2;
  PolynomialSmoother smoother(matrix, steps, work1, work2);
  for (bool zero : {true, false}) {
    const Eigen::VectorXd start = Eigen::VectorXd::Constant(3 * n, 0.7);
    Eigen::VectorXd x = start;
    const int before = matrix.calls;
    smoother.Smooth(b, x, zero ? PolynomialSmoother::Start::Zero : PolynomialSmoother::Start::Given);
    require(matrix.calls - before == int(steps.size()) - zero, "wrong number of matrix products");
    for (int i = 0; i < 3 * n; ++i)
      require(std::abs(x[i] - solution[i] - damping(eigenvalues[i]) * ((zero ? 0 : start[i]) - solution[i])) < 1e-12,
              "wrong error polynomial");
  }
}

// T_m((c - lambda) / w) / T_m(c / w) for the interval c - w to c + w
void checkFirstKind() {
  constexpr double lower = 0.2, upper = 3, c = (upper + lower) / 2, w = (upper - lower) / 2;
  auto T = [](int m, double t) { // by the recurrence, valid everywhere
    double previous = 1, value = t;
    for (int k = 1; k < m; ++k)
      previous = std::exchange(value, 2 * t * value - previous);
    return value;
  };
  for (int degree : {1, 2, 10, 15})
    checkDamping(chebyshevFirstKind(degree, lower, upper), upper,
                 [&](double lambda) { return T(degree, (c - lambda) / w) / T(degree, c / w); });
  require(throws<std::invalid_argument>([&] { chebyshevFirstKind(2, 0, 1); }), "accepts a singular interval");
}

void checkLargestEigenvalue() {
  DenseMatrix matrix(hiddenMode());
  Eigen::VectorXd work1, work2;
  require(throws<std::runtime_error>([&] { estimateLargestEigenvalue(matrix, 2, work1, work2); }),
          "accepts an estimate that has not converged");
  require(estimateLargestEigenvalue(matrix, 100, work1, work2) > 1.9, "wrong largest eigenvalue"); // 1000 / 500.5
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    Log::setTarget(nullptr);
    checkEstimate();
    checkHiddenMode();
    checkErrors();
    checkFirstKind();
    checkLargestEigenvalue();
  });
}
