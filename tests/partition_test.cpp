// Distribution of nodes to ranks: nothing is lost, every key has one owner, no cell
// is split, and the ranks get about the same number.
#include "Partition.h"
#include "SortNodes.h"
#include "TestSupport.h"

#include <cstdint>

namespace {

// The same pseudo-random nodes on all ranks; every third is an element.
std::vector<Node> allNodes(size_t n, long keys) {
  std::vector<Node> nodes(n);
  std::uint64_t state = 7;
  for (Node &node : nodes) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    node = {long(state >> 33) % keys, (state >> 20) % 3 ? Node::noElement : 5};
  }
  return nodes;
}

void check(size_t n, long keys, int cellNodes) {
  const std::string where = std::to_string(n) + " nodes, " + std::to_string(keys) + " keys, cells of " +
                            std::to_string(cellNodes) + ": ";
  std::vector<Node> expected = allNodes(n, keys), nodes;
  // Every rank starts with some of them, and neighbours have copies.
  for (size_t i = 0; i < n; ++i)
    if (int(i % ranks()) == rank() || (i % 5 == 0 && int((i + 1) % ranks()) == rank()))
      nodes.push_back(expected[i]);
  sortUnique(nodes);
  sortUnique(expected);
  const KeyRanges ranges = distributeNodes(nodes, cellNodes);

  require(int(ranges.begin.size()) == ranks() + 1 && ranges.begin[0] == 0, where + "wrong ranges");
  require(std::is_sorted(ranges.begin.begin(), ranges.begin.end()), where + "ranges are not sorted");
  for (t_octree_key key : ranges.begin)
    require(key % cellNodes == 0, where + "a cell is split");
  require(n == 0 || ranges.begin.back() > expected.back().key, where + "nodes behind the last range");

  // The own nodes start with the first element of the range. Only nodes without an
  // element may be missing at its end: the next rank has dropped them.
  auto position = [&](t_octree_key key) { return std::lower_bound(expected.begin(), expected.end(), Node{key}); };
  const auto element = [](const Node &node) { return node.isElement(); };
  auto first = position(ranges.begin[rank()]);
  const auto last = position(ranges.begin[rank() + 1]);
  if (ranks() > 1)
    first = std::find_if(first, last, element);
  require(long(nodes.size()) <= last - first, where + "too many nodes");
  require(std::equal(nodes.begin(), nodes.end(), first,
                     [](const Node &a, const Node &b) { return a.key == b.key && a.w == b.w; }), where + "wrong nodes");
  require(std::none_of(first + long(nodes.size()), last, element), where + "missing elements");
  require(allSum(double(std::count_if(nodes.begin(), nodes.end(), element))) ==
              std::count_if(expected.begin(), expected.end(), element), where + "lost elements");

  const double mean = double(expected.size()) / ranks();
  if (mean > 1000)
    require(allMax(std::abs(nodes.size() - mean)) < 0.1 * mean, where + "badly balanced");
}

void checkOwner() {
  const KeyRanges ranges{{0, 10, 10, 30}}; // rank 1 is empty
  require(ranges.owner(0) == 0 && ranges.owner(9) == 0 && ranges.owner(10) == 2 && ranges.owner(29) == 2, "wrong owner");
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    Log::setTarget(nullptr);
    checkOwner();
    for (int cellNodes : {1, 27})
      for (long keys : {1L, 100L, 1L << 30})
        for (size_t n : {size_t(0), size_t(3), size_t(200), size_t(60000)})
          check(n, keys, cellNodes);
  });
}
