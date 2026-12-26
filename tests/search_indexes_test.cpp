// Checks MortonTraversal against a plain binary search in the
// node array, on porous grids where the corners of an element are not always
// the entries right after it.
#include "MortonTraversal.h"
#include "TestSupport.h"
#include <algorithm>

namespace {

template <class Curve, class Traversal> void check(int n, int fill) {
  CubeImage image(n, [fill](int x, int y, int z) { return porous(x, y, z, fill); },
                  noConstraints);
  Grid<Curve> grid(image.Read());
  const std::vector<Node> &nodes = grid.nodes();
  const auto ghosts = nodes.begin() + grid.nrOwned();
  require(std::is_sorted(nodes.begin(), ghosts) && std::is_sorted(ghosts, nodes.end()),
          "node array not sorted");
  std::vector<double> moduli;
  grid.forEachElement([&](t_index, t_index, double w) { moduli.push_back(w); });

  const Traversal traversal(grid);
  long firstElements = 0; // at the first position of their cell
  t_index expected = 0;
  traversal.connectivity([&](t_index element, const t_index *corner) {
    require(element == expected++, "elements are not visited in order");
    const t_octree_key key0 = nodes[corner[0]].key;
    const auto keys = cornerKeys<Curve>(Curve::decode(key0));
    for (int i = 0; i < 8; ++i) {
      const bool own = grid.ranges().owner(keys[i]) == rank();
      const auto end = own ? ghosts : nodes.end();
      const auto it = std::lower_bound(own ? nodes.begin() : ghosts, end, Node{keys[i]});
      require(it != end && it->key == keys[i],
              "corner node missing from the node array");
      require(t_index(it - nodes.begin()) == corner[i],
              "wrong index for corner " + std::to_string(i) + " of element " +
                  std::to_string(key0));
    }
    firstElements += key0 % (Curve::radix * Curve::radix * Curve::radix) == 0;
  });
  const long elements = expected;
  require(expected == grid.nrElements(), "wrong number of elements visited");
  Eigen::VectorXd zero = Eigen::VectorXd::Zero(grid.nrDofs());
  traversal.gather(zero, [&](t_index element, double w, const double *) {
    require(w == moduli[element], "wrong modulus");
  });
  // Make sure the shortcut of MortonTraversal and the general case were exercised.
  require(allSum(elements) > 0 && allSum(firstElements) > 0 &&
              allSum(firstElements) < allSum(elements),
          "test grid does not cover both element kinds");
}

// Keeps the diagnostic recorder compiled and checks that it counts every search
// of the first searching pass, and only that one.
void checkRecorder() {
  std::vector<Node> nodes(20);
  for (int i = 0; i < 20; ++i)
    nodes[i].key = 3 * i;
  SearchRecorder<true> recorder;
  const long level = 12345;
  recorder.BeginPass(); // a pass without searches must not be the recorded one
  for (int pass = 0; pass < 2; ++pass) {
    recorder.BeginPass();
    recorder.BeginSearch();
    for (int corner = 1; corner < 8; ++corner)
      recorder.Record(level, nodes, 0, 1,
                      t_index(corner + 1), corner, nodes[corner + 1].key);
  }
  uint64_t searches = 0, ratios = 0;
  for (const auto &corner : search_stats::registry()[level][0])
    for (const auto &block : corner)
      for (uint64_t count : block)
        searches += count;
  for (uint64_t count : search_stats::ratio_registry()[level][0])
    ratios += count;
  require(searches == 7, "recorder must count the first searching pass once");
  require(ratios == 5, "recorder must rate only searches with dkey > 8");
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    checkRecorder();
    for (int fill : {100, 60, 25})
      for (int n : {8, 13, 40})
        check<Morton, MortonTraversal>(n, fill);
  });
}
