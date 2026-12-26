// Partition and ghost exchange, on full, porous and tiny grids,
// some of which leave ranks without elements.
#include "TestSupport.h"
#include <algorithm>

namespace {

template <class Curve> void check(int n, int fill) {
  CubeImage image(n, [fill](int x, int y, int z) { return porous(x, y, z, fill); },
                  noConstraints);
  Grid<Curve> grid(image.Read());
  Halo &halo = grid.halo();
  const std::vector<Node> &nodes = grid.nodes();
  const std::vector<t_octree_key> &begin = grid.ranges().begin;
  const t_index owned = grid.nrOwned();

  // Every rank owns whole cells, and the ghosts follow the owned nodes.
  require(begin.front() == 0, "rank 0 does not start at key 0");
  for (t_octree_key key : begin)
    require(key % Curve::cellNodes == 0, "range splits a cell");
  require(std::is_sorted(begin.begin(), begin.end()), "ranges are not sorted");
  require(std::is_sorted(nodes.begin(), nodes.begin() + owned) &&
              std::is_sorted(nodes.begin() + owned, nodes.end()),
          "nodes are not sorted");
  for (t_index i = 0; i < grid.nrNodes(); ++i) {
    const int owner = grid.ranges().owner(nodes[i].key);
    require((owner == rank()) == (i < owned), "node in the wrong part");
  }

  // Elements and nodes are neither lost nor counted twice.
  std::vector<bool> used((n + 1) * (n + 1) * (n + 1));
  long elements = 0;
  for (int z = 0; z < n; ++z)
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x)
        if (porous(x, y, z, fill) > 0) {
          ++elements;
          for (const auto &o : cornerOffset)
            used[((z + o[2]) * (n + 1) + y + o[1]) * (n + 1) + x + o[0]] = true;
        }
  require(grid.nrElementsGlobal() == elements, "wrong number of elements");
  require(grid.nrOwnedGlobal() == std::count(used.begin(), used.end(), true),
          "wrong number of nodes");

  // Import: the ghosts get a function of their coordinates.
  auto exact = [&](t_index i, int c) {
    const auto p = Curve::decode(nodes[i].key);
    return 1.0 + p[0] + 100.0 * p[1] + 10000.0 * p[2] + 0.25 * c;
  };
  Eigen::VectorXd v = Eigen::VectorXd::Constant(grid.nrDofs(), -1);
  for (t_index i = 0; i < owned; ++i)
    for (int c = 0; c < 3; ++c)
      v[3 * i + c] = exact(i, c);
  halo.import(v);
  for (t_index i = 0; i < grid.nrNodes(); ++i)
    for (int c = 0; c < 3; ++c)
      require(v[3 * i + c] == exact(i, c), "wrong value imported");

  // Export: the number of adjacent elements, counted element by element.
  Eigen::VectorXd count = Eigen::VectorXd::Zero(grid.nrDofs());
  grid.forEachElement([&](t_index, t_index i, double) {
    for (t_octree_key key : cornerKeys<Curve>(Curve::decode(nodes[i].key))) {
      const bool own = grid.ranges().owner(key) == rank();
      const auto first = own ? nodes.begin() : nodes.begin() + owned;
      const auto last = own ? nodes.begin() + owned : nodes.end();
      const auto it = std::lower_bound(first, last, Node{key});
      require(it != last && it->key == key, "corner missing");
      count[3 * (it - nodes.begin())] += 1;
    }
  });
  halo.startExport();
  halo.finishExport(count);
  for (t_index i = 0; i < owned; ++i) {
    const auto p = Curve::decode(nodes[i].key);
    int expected = 0;
    for (const auto &o : cornerOffset) {
      const int x = int(p[0]) - o[0], y = int(p[1]) - o[1], z = int(p[2]) - o[2];
      expected += x >= 0 && y >= 0 && z >= 0 && x < n && y < n && z < n &&
                  porous(x, y, z, fill) > 0;
    }
    require(count[3 * i] == expected, "wrong sum exported");
  }
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    for (int fill : {100, 60, 10})
      for (int n : {3, 8, 20})
        check<Morton>(n, fill);
  });
}
