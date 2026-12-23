#include "TestSupport.h"
#include "Discretization.h"
#include <cmath>


CubeImage testImage(int n) {
  return CubeImage(n,
      [](int x, int y, int z) { return (x < 4 ? 0.01 : 1.0) * (1 + (x + 2*y + 3*z) % 7); },
      [](int n) {
        std::vector<FixedDof> bottom;
        for (int y = 0; y <= n; ++y)
          for (int x = 0; x <= n; ++x)
            for (int c = 0; c < 3; ++c) bottom.push_back({x, y, 0, c, 0});
        return bottom;
      });
}

// Exercise the production matrix with real MPI communication. Completing an
// import immediately makes an overwrite after its start deterministic, instead
// of relying on a particular MPI progress engine or message arrival time.
class EagerHalo {
public:
  EagerHalo(Halo &halo, bool eager) : halo_(halo), eager_(eager) {}
  void startImport(Eigen::VectorXd &v) {
    halo_.startImport(v);
    if (eager_) halo_.finishImport();
  }
  void finishImport() {
    if (!eager_) halo_.finishImport();
  }
  void startExport() { halo_.startExport(); }
  void finishExport(Eigen::VectorXd &v) { halo_.finishExport(v); }
  double dot(const Eigen::VectorXd &a, const Eigen::VectorXd &b) { return halo_.dot(a, b); }
  int rank() const { return halo_.rank(); }
private:
  Halo &halo_;
  bool eager_;
};

class EagerGrid : public TestGrid {
public:
  explicit EagerGrid(ImageModel image) : TestGrid(std::move(image)) {}
  bool completeImmediately = false;
  EagerHalo halo() { return {TestGrid::halo(), completeImmediately}; }
  int ranks() { return TestGrid::halo().ranks(); }
};

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  {
    const int n = argc == 2 && std::string(argv[1]) == "8" ? 8 : 12;
    EagerGrid grid(testImage(n).Read());
    const int rank = grid.halo().rank(), ranks = grid.ranks();
    if (grid.nrElementsGlobal() != n*n*n || grid.nrOwnedGlobal() != (n+1)*(n+1)*(n+1))
      MPI_Abort(MPI_COMM_WORLD, 5);
    if (n == 8 && ranks == 4) {
      // The fourth partition receives only helper nodes during Sort().
      // It must not acquire a fabricated key-zero node or any owned DOFs.
      if (rank == 3 && grid.nrNodes() != 0)
        MPI_Abort(MPI_COMM_WORLD, 6);
    }
    using Matrix = ElasticityOperator<EagerGrid, CornerSearch>;
    Matrix reference(grid);
    Eigen::VectorXd expected = Eigen::VectorXd::Zero(grid.nrDofs());
    Eigen::VectorXd probe(grid.nrDofs()), applied(grid.nrDofs());
    // Same-parity distinct Q1 nodes never share an element. These 24 probes
    // recover the diagonal independently of ElasticityOperator::Diagonal().
    for (int color = 0; color < 8; ++color)
      for (int c = 0; c < 3; ++c) {
        probe.setZero();
        for (unsigned i = 0; i < grid.nrOwned(); ++i)
          if ((grid.nodes()[i].key & 7) == color) probe[3*i+c] = 1;
        reference.Apply(probe, applied);
        for (unsigned i = 0; i < grid.nrOwned(); ++i)
          if ((grid.nodes()[i].key & 7) == color)
            expected[3*i+c] = applied[3*i+c] == 0 ? 0 : 1 / applied[3*i+c];
      }
    grid.TestGrid::halo().import(expected);

    unsigned long long ghosts = grid.nrNodes() - grid.nrOwned();
    unsigned long long totalGhosts = 0;
    MPI_Allreduce(&ghosts, &totalGhosts, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    if (ranks > 1 && totalGhosts == 0) MPI_Abort(MPI_COMM_WORLD, 1);
    for (bool immediate : {false, true}) {
      grid.completeImmediately = immediate;
      Matrix matrix(grid);
      const auto &actual = matrix.Diagonal();
      double error = 0;
      // Include ghosts: checking only owned entries misses this regression.
      for (int i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i])) MPI_Abort(MPI_COMM_WORLD, 2);
        error = std::max(error, std::abs(actual[i] - expected[i]) / (1 + std::abs(expected[i])));
      }
      double globalError;
      MPI_Allreduce(&error, &globalError, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
      if (rank == 0)
        std::cout << "Diagonal: immediate=" << immediate << " error=" << globalError << '\n';
      if (globalError > 2e-12) MPI_Abort(MPI_COMM_WORLD, 3);
      if (&matrix.Diagonal() != &actual) MPI_Abort(MPI_COMM_WORLD, 4);
    }
    if (n == 8) {
      // Also exercise empty receive buffers and partitions containing only
      // helper nodes directly, without requiring a particular load balance.
      std::vector<Node> nodes;
      distributeNodes(nodes);
      if (!nodes.empty()) MPI_Abort(MPI_COMM_WORLD, 7);
      nodes.push_back({100 + rank});
      distributeNodes(nodes);
      if (!nodes.empty()) MPI_Abort(MPI_COMM_WORLD, 8);
      // Copies of one node on all ranks cannot be split into smaller intervals.
      nodes.push_back({100, 1});
      distributeNodes(nodes);
      long count = nodes.size(), total;
      MPI_Allreduce(&count, &total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
      if (total != 1) MPI_Abort(MPI_COMM_WORLD, 9);
      if (rank == 0)
        std::cout << "Empty and helper-only partitions remain empty\n";
    }
  }
  MPI_Finalize();
}
