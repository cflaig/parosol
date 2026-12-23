#include "GlobalNodeIds.h"
#include <iostream>
#include <stdexcept>

// Two owned nodes followed by one ghost. Model both permitted receive timings:
// data already available at the start of the import, and completion only at its end.
class Grid {
public:
  explicit Grid(bool early) : early_(early) {}
  unsigned nrOwned() const { return 2; }
  unsigned nrDofs() const { return 9; }
  long nodeOffset() const { return 10; }
  Grid &halo() { return *this; }
  void startImport(Eigen::VectorXd &ids) {
    if (ids[0] != 11 || ids[3] != 12 || ids[6] != 0)
      throw std::runtime_error("import started before initialization completed");
    ids_ = &ids;
    started_ = true;
    if (early_) receive();
  }
  void finishImport() {
    if (!started_) throw std::runtime_error("finish called before start");
    if (early_ && (*ids_)[6] != 101)
      throw std::runtime_error("completed receive was overwritten");
    if (!early_) receive();
  }
private:
  void receive() { (*ids_)[6] = 101; }
  bool early_, started_ = false;
  Eigen::VectorXd *ids_ = nullptr;
};

int main() {
  try {
    for (bool early : {false, true}) {
      Grid grid(early);
      const Eigen::VectorXd ids = globalNodeIds(grid);
      for (int i = 0; i < 9; ++i) {
        const double expected = i == 0 ? 11 : i == 3 ? 12 : i == 6 ? 101 : 0;
        if (ids[i] != expected) throw std::runtime_error("wrong global node ID");
      }
    }
    std::cout << "early and delayed ghost receives preserve global node IDs\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
