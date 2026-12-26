#include "TestSupport.h"
#include "Discretization.h"
#include "PCGSolver.h"
#include "Problem.h"
#include <cmath>
#include <iomanip>

constexpr int n = 8;
constexpr double tol = 1e-10;
constexpr float delta = 1.0f / 64;  // exact in the float BC storage

// Top reaction force of the heterogeneous cube, recorded with Eigen 3.3.9.
constexpr double referenceReaction = 0.03431553673734962;

struct Result { int iterations; double reaction, error; };

// Solves with the production preconditioner and returns the z reaction on the
// top face and the largest deviation from exact(x, y, z, c), if given.
template <class D>
Result solve(bool dense, const CubeImage::Modulus &modulus, const CubeImage::Constraints &constraints,
             const std::function<double(double, double, double, int)> &exact = {}) {
  CubeImage image(n, modulus, constraints);
  typename D::Grid grid(image.Read());
  typename D::Operator A(grid, dense);
  require(A.UsesDenseElement() == dense, "wrong element product");
  MlCycle prec(A, buildCoarseLevels<D>(A, 4, dense), MlOptions());
  PCGSolver solver(A, prec, tol, 200, false, 1);
  Problem problem(A, grid.boundary());
  Result r{problem.Solve(solver), 0, 0};

  const Eigen::VectorXd f = problem.Forces(), &x = problem.Solution();
  for (t_index i = 0; i < grid.nrOwned(); ++i) {
    const auto p = D::Curve::decode(grid.nodes()[i].key);
    if (p[2] == n) r.reaction += f[3 * i + 2];
    if (exact)
      for (int c = 0; c < 3; ++c)
        r.error = std::max(r.error, std::abs(x[3 * i + c] -
                           exact(double(p[0]) / n, double(p[1]) / n, double(p[2]) / n, c)));
  }
  r.reaction = allSum(r.reaction);
  r.error = allMax(r.error);
  return r;
}

std::vector<FixedDof> faces(int n, bool clampBottom) {
  std::vector<FixedDof> bc;
  for (int a = 0; a <= n; ++a)
    for (int b = 0; b <= n; ++b) {
      bc.push_back({a, b, n, 2, delta});
      if (clampBottom) {
        for (int c = 0; c < 3; ++c) bc.push_back({a, b, 0, c, 0});
      } else {
        bc.push_back({a, b, 0, 2, 0});
        bc.push_back({0, a, b, 0, 0});
        bc.push_back({a, 0, b, 1, 0});
      }
    }
  return bc;
}

template <class D> void check(bool dense, int maxIterations) {
  // Uniaxial stress with symmetry planes: trilinear elements reproduce the
  // linear exact field, so the error is bounded by the solver tolerance.
  const double E = 2, nu = testPoissonRatio;
  const Result patch = solve<D>(dense, [&](int, int, int) { return E; },
      [](int n) { return faces(n, false); },
      [&](double x, double y, double z, int c) {
        const double p[3] = {x, y, z};
        return delta * (c == 2 ? p[2] : -nu * p[c]);
      });
  require(patch.iterations < maxIterations, "patch test needed too many iterations");
  require(patch.error < 1e-8 * delta, "patch test does not reproduce exact field");
  require(std::abs(patch.reaction - E * delta) < 1e-8 * E * delta,
          "patch test reaction differs from E * strain * area");

  const Result hetero = solve<D>(dense, [](int x, int y, int z) {
    return (x < 3 ? 0.01 : 1.0) * (1 + (x * y + 2 * z) % 7);
  }, [](int n) { return faces(n, true); });
  if (rank() == 0)
    std::cout << std::setprecision(17) << "patch iterations " << patch.iterations
              << " error " << patch.error << "\nhetero iterations " << hetero.iterations
              << " reaction " << hetero.reaction << '\n';
  require(hetero.iterations < maxIterations, "heterogeneous solve needed too many iterations");
  require(std::abs(hetero.reaction - referenceReaction) < 1e-7 * std::abs(hetero.reaction),
          "reaction differs from Eigen 3.3 reference");
}

int main(int argc, char **argv) {
  const bool dense = denseElement(argc, argv);
  return runTest(argc, argv, [dense] {
    check<MortonDiscretization>(dense, 10);
  });
}
