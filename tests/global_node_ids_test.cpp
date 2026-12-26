// Every node has the same number on all ranks that know it, and the numbers of the
// owned nodes are 1, 2, 3, ... over all ranks.
#include "GlobalNodeIds.h"
#include "TestSupport.h"

namespace {

void check(int n, int fill) {
  CubeImage image(n, [fill](int x, int y, int z) { return porous(x, y, z, fill); }, noConstraints);
  const TestGrid grid(image.Read());
  const GlobalNodeIds ids(grid);

  // What the owners say, by position
  std::vector<long> expected((n + 1) * (n + 1) * (n + 1));
  auto at = [&](t_index i) -> long & {
    const auto p = TestGrid::Curve::decode(grid.nodes()[i].key);
    return expected[(p[2] * (n + 1) + p[1]) * (n + 1) + p[0]];
  };
  for (t_index i = 0; i < grid.nrOwned(); ++i)
    at(i) = grid.nodeOffset() + 1 + long(i);
  Communicator().sum(expected.data(), expected.size());

  for (t_index i = 0; i < grid.nrNodes(); ++i)
    require(ids(i) == at(i) && ids(i) >= 1 && ids(i) <= grid.nrOwnedGlobal(), "wrong number of a node");
  require(ranks() == 1 || fill < 50 || allSum(grid.nrNodes() - grid.nrOwned()) > 0, "the test has no ghosts");
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    Log::setTarget(nullptr);
    for (int fill : {100, 60, 10})
      for (int n : {3, 8, 20})
        check(n, fill);
  });
}
