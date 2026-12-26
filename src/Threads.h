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

#ifndef PAROSOL_THREADS_H
#define PAROSOL_THREADS_H

#include <Eigen/Core>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

/*! Threads within a rank, by OpenMP.
 *
 * Every parallel loop is cut into parts, one per thread, and the parts of the
 * same loop only depend on the number of threads. MPI is called outside of
 * the loops only. Without OpenMP the parts run one after the other.
 */
namespace threads {

namespace detail {
inline int &setting() {
  // Without a request one thread, so that a rank per core stays the default.
  static int count = [] {
    const char *text = std::getenv("OMP_NUM_THREADS");
    return std::max(1, text ? std::atoi(text) : 1);
  }();
  return count;
}
} // namespace detail

//! Threads of this rank: set, or else OMP_NUM_THREADS, or else 1.
inline int count() {
#ifdef _OPENMP
  return detail::setting();
#else
  return 1;
#endif
}
//! Cores to which the launcher has bound this rank.
inline int cores() {
#ifdef _OPENMP
  return omp_get_num_procs();
#else
  return 1;
#endif
}
//! Before the grid is built, since its parts are kept.
inline void setCount(int n) { detail::setting() = std::max(1, n); }

//! Number of parts for n items, with at least smallest items in each.
inline int partsFor(std::size_t n, std::size_t smallest) {
  return int(std::min(std::size_t(count()), std::max(std::size_t(1), n / smallest)));
}

//! Calls work(part) for 0 to parts - 1, each in its thread. It must not throw.
template <class Work> void forEachPart(int parts, Work work) {
  if (parts <= 1) {
    if (parts == 1)
      work(0);
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for num_threads(parts) schedule(static, 1)
#endif
  for (int part = 0; part < parts; ++part)
    work(part);
}

//! Calls work(begin, end) for the parts of 0 to n - 1.
template <class Work> void inRanges(std::size_t n, Work work, std::size_t smallest = 4096) {
  const int parts = partsFor(n, smallest);
  forEachPart(parts, [&](int part) { work(n * part / parts, n * (part + 1) / parts); });
}

//! Sum of the numbers that work(begin, end) returns for the parts.
template <class Work> long sum(std::size_t n, Work work, std::size_t smallest = 4096) {
  const int parts = partsFor(n, smallest);
  std::vector<long> result(parts);
  forEachPart(parts, [&](int part) { result[part] = work(n * part / parts, n * (part + 1) / parts); });
  long total = 0;
  for (long r : result)
    total += r;
  return total;
}

/*! to = from, for expressions that need of every vector only the coefficient
 * that is computed. So to may be part of the expression if its size stays. */
template <class Vector, class Expression>
void assignPart(Vector &&to, const Eigen::MatrixBase<Expression> &from) {
  inRanges(std::size_t(to.size()), [&](std::size_t begin, std::size_t end) {
    to.segment(Eigen::Index(begin), Eigen::Index(end - begin)) =
        from.derived().segment(Eigen::Index(begin), Eigen::Index(end - begin));
  });
}
//! The same, and to gets the size of the expression.
template <class Expression>
void assign(Eigen::VectorXd &to, const Eigen::MatrixBase<Expression> &from) {
  if (to.size() != from.size())
    to.resize(from.size());
  assignPart(to, from);
}

inline void setZero(Eigen::VectorXd &v, Eigen::Index n) { assign(v, Eigen::VectorXd::Zero(n)); }

} // namespace threads

/*! Lets the parts of a loop add to the same nodal vector (3 values per node).
 *
 * Every part has a range of nodes to which it adds at once. What it has for
 * other nodes waits until all parts are finished, and is then added by the
 * part of that node.
 */
class SharedSum {
public:
  using t_node = std::size_t;
  SharedSum() : SharedSum(std::vector<t_node>{0, ~t_node(0)}) {}
  //! Part p has the nodes from begin[p] to begin[p + 1] - 1; all nodes are in one part.
  explicit SharedSum(std::vector<t_node> begin)
      : _begin(std::move(begin)), _waiting((_begin.size() - 1) * (_begin.size() - 1)) {}

  int parts() const { return int(_begin.size()) - 1; }

  /*! Calls loop(part, add) for every part in its thread. The loop calls
   * add(node, value) or add(node, value, factor) to add value[0] to value[2] to
   * the node of v. The type of add depends on whether there are several parts,
   * so that the loop is compiled without any overhead for one. */
  template <class Loop> void forEachPart(double *v, Loop loop) {
    if (parts() == 1) {
      loop(0, [v](t_node node, const double *value, double factor = 1) { addTo(v, node, value, factor); });
      return;
    }
    threads::forEachPart(parts(), [&](int part) {
      const t_node first = _begin[part], size = _begin[part + 1] - first;
      loop(part, [this, v, part, first, size](t_node node, const double *value, double factor = 1) {
        if (node - first < size) // also false below first
          addTo(v, node, value, factor);
        else
          keep(part, node, value, factor);
      });
    });
    threads::forEachPart(parts(), [&](int part) {
      for (int from = 0; from < parts(); ++from) {
        std::vector<Item> &items = waiting(part, from);
        for (const Item &item : items)
          addTo(v, item.node, item.value, 1);
        items.clear(); // keeps the memory for the next time
      }
    });
  }

private:
  struct Item {
    t_node node;
    double value[3];
  };
  static void addTo(double *v, t_node node, const double *value, double factor) {
    for (int c = 0; c < 3; ++c)
      v[3 * node + c] += factor * value[c];
  }
  void keep(int part, t_node node, const double *value, double factor) {
    const int to = int(std::upper_bound(_begin.begin(), _begin.end(), node) - _begin.begin()) - 1;
    waiting(to, part).push_back({node, {factor * value[0], factor * value[1], factor * value[2]}});
  }
  std::vector<Item> &waiting(int to, int from) { return _waiting[std::size_t(to) * parts() + from]; }

  std::vector<t_node> _begin;
  std::vector<std::vector<Item>> _waiting; // by the part that adds, then by the one that has computed
};

#endif
