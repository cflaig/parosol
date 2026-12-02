// Checks OctreeGrid::SearchIndexes against a plain binary search over the whole
// node array, on porous grids where the corners of an element are not always
// the entries right after it.
#include "TestSupport.h"
#include <algorithm>

double global_poisson_ratio = 0.3;

namespace {

// Deterministic pseudo-random pattern; fill is the fraction of solid voxels.
double porous(int x, int y, int z, int fill) {
  unsigned h = unsigned(x) * 73856093u ^ unsigned(y) * 19349663u ^
               unsigned(z) * 83492791u;
  h ^= h >> 13;
  h *= 0x5bd1e995u;
  h ^= h >> 15;
  return int(h % 100) < fill ? 1.0 : 0.0;
}

void check(int n, int fill) {
  CubeImage image(n, [fill](int x, int y, int z) { return porous(x, y, z, fill); },
                  noConstraints);
  TestGrid grid(image);
  std::vector<OctreeNode> &nodes = grid.GetOctGrid();
  require(std::is_sorted(nodes.begin(), nodes.end()), "node array not sorted");

  long elements = 0, evenElements = 0;
  t_index found[8];
  t_octree_key keys[8];
  // Two passes: the second starts with the far hits remembered from the first
  // (FarStart), which initIterateOverElements must not let leak into it.
  for (int pass = 0; pass < 2; ++pass)
  for (grid.initIterateOverElements(); grid.TestIterateOverElements();
       grid.IncIterateOverElements()) {
    grid.SearchIndexes(found);
    const t_octree_key key0 = nodes[found[0]].key;
    grid.ComputeKeysofNodes(keys, key0);
    for (int i = 0; i < 8; ++i) {
      auto it = std::lower_bound(nodes.begin(), nodes.end(), keys[i]);
      require(it != nodes.end() && it->key == keys[i],
              "corner node missing from the node array");
      require(t_index(it - nodes.begin()) == found[i],
              "wrong index for corner " + std::to_string(i) + " of element " +
                  std::to_string(key0));
    }
    ++elements;
    evenElements += (key0 & 7) == 0;
  }
  // Make sure both the all-even and the general case were exercised.
  require(allSum(elements) > 0 && allSum(evenElements) > 0 &&
              allSum(evenElements) < allSum(elements),
          "test grid does not cover both element kinds");
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    for (int fill : {100, 60, 25})
      for (int n : {8, 13, 40})
        check(n, fill);
  });
}
