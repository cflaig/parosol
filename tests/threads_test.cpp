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

// Any number of threads builds the same grids, bit by bit, and gives the results
// of one thread: the element loops and the transfer up to rounding, dot products
// and vector updates exactly.

#include "Discretization.h"
#include "TestSupport.h"
#include "Threads.h"

#include <atomic>
#include <cmath>

namespace {

template <class Grid> Eigen::VectorXd content(const Grid &grid) {
  Eigen::VectorXd v(2 * Eigen::Index(grid.nrNodes()));
  for (t_index i = 0; i < grid.nrNodes(); ++i) {
    v[2 * Eigen::Index(i)] = double(grid.nodes()[i].key);
    v[2 * Eigen::Index(i) + 1] = grid.nodes()[i].isElement() ? grid.nodes()[i].w : 0;
  }
  return v;
}

struct Results {
  std::vector<Eigen::VectorXd> nearly, exact; // up to rounding, bit by bit
  std::vector<double> numbers;
};

template <class D> Results compute(int count, int n, int fill, bool lame) {
  threads::setCount(count);
  auto modulus = [=](int x, int y, int z) { return porous(x, y, z, fill) * (1 + (x + 2 * y + 3 * z) % 7); };
  CubeImage image(n, modulus, [&](int n) {
    std::vector<FixedDof> fixed;
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x)
        if (modulus(x, y, 0) > 0)
          fixed.push_back({x, y, 0, (x + y) % 3, 0});
    return fixed;
  }, lame ? CubeImage::Modulus([](int x, int y, int z) { return 0.05 * ((x + y + z) % 9); }) : nullptr);
  typename D::Grid grid(image.Read());
  typename D::Operator matrix(grid);
  Results r;

  r.exact.push_back(content(grid));
  const typename D::Traversal &traversal = matrix.traversal();
  if (count > 1 && n > 20 && fill == 100)
    require(traversal.parts() > 1 || SearchStats::enabled, "the test has no threads");
  Eigen::VectorXd x, y;
  matrix.SetVectorRandom(x);
  r.exact.push_back(x);
  matrix.Apply(x, y);
  r.nearly.push_back(y);
  r.nearly.push_back(matrix.InverseDiagonal());
  r.numbers.push_back(matrix.dot(x, x));

  // Every element once, with its own number and corners
  Eigen::VectorXd seen = Eigen::VectorXd::Zero(grid.nrElements()), corners = Eigen::VectorXd::Zero(8 * Eigen::Index(grid.nrElements()));
  traversal.gather(x, [&](t_index e, double w, const double *in) { seen[e] += w + in[0] + 3 * in[23]; });
  traversal.connectivity([&](t_index e, const t_index *c) {
    for (int k = 0; k < 8; ++k)
      corners[8 * Eigen::Index(e) + k] += c[k];
  });
  r.exact.push_back(seen);
  r.exact.push_back(corners);
  Eigen::VectorXd places = Eigen::VectorXd::Zero(grid.nrElements());
  traversal.gatherParts(x, [&](int, t_index node, t_index element) {
    return [&, node, element](t_index e, double, const double *) mutable {
      while (!grid.nodes()[node].isElement())
        ++node;
      places[e] = e == element++ ? node++ : -1;
    };
  });
  grid.forEachElement([&](t_index e, t_index node, double) { require(places[e] == node, "wrong start of a part"); });
  grid.forEachElementInThreads([&](t_index e, t_index node, double) { places[e] -= node; });
  require(places.size() == 0 || places.isZero(0), "wrong element in a thread");
  std::atomic<long> visits{0};
  const long even = grid.changeElements([&](t_index e, double &) { ++visits; return e % 2 == 0; });
  require(visits == long(grid.nrElements()) && even == (visits + 1) / 2, "wrong number of elements");

  const std::vector<CoarseLevel> levels = buildCoarseLevels<D>(matrix, 3, false);
  StiffnessMatrix *fine = &matrix;
  for (const CoarseLevel &level : levels) {
    Eigen::VectorXd c, f;
    level.matrix->SetVectorRandom(c);
    fine->SetVectorRandom(f);
    Eigen::VectorXd up = Eigen::VectorXd::Zero(f.size()), down = Eigen::VectorXd::Zero(c.size());
    level.transfer->Restrict(f, down);
    level.transfer->Prolongate(c, up);
    r.nearly.push_back(down);
    r.exact.push_back(up);
    r.exact.push_back(content(dynamic_cast<typename D::Operator &>(*level.matrix).grid()));
    fine = level.matrix.get();
    level.updateMaterial();
    r.exact.push_back(content(dynamic_cast<typename D::Operator &>(*level.matrix).grid()));
  }
  threads::assign(x, 2 * x - x.cwiseProduct(x));
  r.exact.push_back(x);
  return r;
}

// Sorting of many nodes with few different keys, all equal keys and none
void checkSort() {
  for (int keys : {1, 1000, 1 << 30})
    for (size_t n : {size_t(0), size_t(1), size_t(200000)}) {
      std::vector<Node> nodes(n);
      std::uint64_t state = 7;
      for (Node &node : nodes) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        node = {t_octree_key(state >> 33) % keys, (state >> 20) % 3 ? Node::noElement : 5};
      }
      std::vector<std::vector<Node>> lists(7);
      for (size_t i = 0; i < n; ++i)
        lists[i * i % 7].push_back(nodes[i]);
      threads::setCount(1);
      std::vector<Node> expected = nodes;
      sortUnique(expected);
      threads::setCount(7);
      auto same = [&](const std::vector<Node> &v) {
        return std::equal(v.begin(), v.end(), expected.begin(), expected.end(),
                          [](const Node &a, const Node &b) { return a.key == b.key && a.w == b.w; });
      };
      sortUnique(nodes);
      require(same(nodes), "sorted differently");
      require(same(sortUnique(std::move(lists))), "lists sorted differently");
    }
}

template <class D> void check(int n, int fill, bool lame) {
  const Results one = compute<D>(1, n, fill, lame);
  for (int count : {2, 3, 7}) {
    const Results many = compute<D>(count, n, fill, lame);
    const std::string where = std::to_string(count) + " threads, n " + std::to_string(n) + ", fill " + std::to_string(fill) + ": ";
    require(one.numbers == many.numbers, where + "dot product differs");
    for (size_t i = 0; i < one.exact.size(); ++i)
      require(one.exact[i] == many.exact[i], where + "vector " + std::to_string(i) + " is not identical");
    for (size_t i = 0; i < one.nearly.size(); ++i)
      require((one.nearly[i] - many.nearly[i]).norm() <= 1e-14 * one.nearly[i].norm(), where + "vector " + std::to_string(i) + " differs");
  }
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    Log::setTarget(nullptr);
    checkSort();
    for (int fill : {100, 55, 10})
      for (int n : {5, 28, 40})
        check<MortonDiscretization>(n, fill, fill == 55);
  });
}
