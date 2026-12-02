#ifndef SEARCHSTATS_H
#define SEARCHSTATS_H

// Diagnostic histogram of the neighbour searches in OctreeGrid::SearchIndexes.
// OctreeGrid reports to SearchStats, which does nothing unless the build defines
// PAROSOL_SEARCH_STATS (-DCMAKE_CXX_FLAGS=-DPAROSOL_SEARCH_STATS).

#include "Config.h"
#include "OctreeNode.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace search_stats {

constexpr int kBuckets = 48;
// [metric][corner][inblock][bucket]; metric 0: distance from the search start
// (hint), metric 1: distance from the element's own index.
using Hist = std::array<std::array<std::array<std::array<uint64_t, kBuckets>, 2>, 8>, 2>;

inline std::map<long, Hist> &registry() {
  static std::map<long, Hist> r;
  return r;
}

inline int bucket(long d) {
  if (d <= 0)
    return 0;
  int b = 1;
  while (d > 1 && b < kBuckets - 1) {
    d >>= 1;
    ++b;
  }
  return b;
}

// Bit pattern (x=1, y=2, z=4) of the offset of corner i in SearchIndexes.
constexpr int kCornerMask[8] = {0, 1, 3, 2, 4, 5, 7, 6};

inline void record(long level, int corner, long key0, long from_hint,
                   long from_elem) {
  Hist &h = registry()[level];
  // The corner lies in the element's own 2x2x2 block iff the element's
  // coordinate is even in every direction the corner is offset in.
  int inblock = (key0 & kCornerMask[corner]) == 0;
  ++h[0][corner][inblock][bucket(from_hint)];
  ++h[1][corner][inblock][bucket(from_elem)];
}

// Quality of distance estimates from the key difference, for searches whose key
// difference exceeds the linear scan (dkey > 8). Ratio r = d / estimate,
// binned by floor(2 log2 r) + kRatioOffset; bin 0 also holds r = 0.
// Estimators: 0 bound (estimate dkey), 1 global density, 2 density of the last
// far search of the same corner (skipped when there is none yet).
constexpr int kRatioBins = 64, kRatioOffset = 40, kEstimators = 3;
using RatioHist = std::array<std::array<uint64_t, kRatioBins>, kEstimators>;

inline std::map<long, RatioHist> &ratio_registry() {
  static std::map<long, RatioHist> r;
  return r;
}

inline void record_ratio(long level, int estimator, double d, double estimate) {
  int bin = 0;
  if (d > 0 && estimate > 0) {
    bin = int(std::floor(2 * std::log2(d / estimate))) + kRatioOffset;
    bin = std::max(1, std::min(kRatioBins - 1, bin));
  }
  ++ratio_registry()[level][estimator][bin];
}

// Sums a histogram map over all ranks; every rank must take part.
template <class H, class F>
inline void reduce_levels(std::map<long, H> &reg, F &&emit) {
  long nlevels = reg.size(), maxlevels;
  MPI_Allreduce(&nlevels, &maxlevels, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
  std::vector<long> levels(maxlevels, -1), all(maxlevels);
  int i = 0;
  for (auto &kv : reg)
    levels[i++] = kv.first;
  MPI_Allreduce(levels.data(), all.data(), maxlevels, MPI_LONG, MPI_MAX,
                MPI_COMM_WORLD);
  for (long level : all) {
    H h = reg[level], sum;
    MPI_Reduce(h.data(), sum.data(), sizeof(H) / sizeof(uint64_t),
               MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    emit(level, sum);
  }
}

inline void dump_ratios(const std::string &file) {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  std::ofstream out;
  if (rank == 0) {
    out.open(file);
    out << "level_dim,estimator,bin,count\n";
  }
  const char *names[kEstimators] = {"bound", "global", "last"};
  reduce_levels(ratio_registry(), [&](long level, const RatioHist &sum) {
    if (rank != 0)
      return;
    for (int e = 0; e < kEstimators; ++e)
      for (int b = 0; b < kRatioBins; ++b)
        if (sum[e][b])
          out << level << ',' << names[e] << ',' << b - kRatioOffset << ','
              << sum[e][b] << '\n';
  });
}

// Sums the histograms of all ranks and writes them as CSV on rank 0.
inline void dump(const std::string &file) {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  // Every rank must contribute the same levels in the same order.
  long nlevels = registry().size(), maxlevels;
  MPI_Allreduce(&nlevels, &maxlevels, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
  std::vector<long> levels(maxlevels, -1);
  int i = 0;
  for (auto &kv : registry())
    levels[i++] = kv.first;
  std::vector<long> all(maxlevels);
  MPI_Allreduce(levels.data(), all.data(), maxlevels, MPI_LONG, MPI_MAX,
                MPI_COMM_WORLD);

  std::ofstream out;
  if (rank == 0) {
    out.open(file);
    out << "level_dim,metric,corner,inblock,bucket,count\n";
  }
  for (long level : all) {
    Hist h = registry()[level], sum;
    MPI_Reduce(h.data(), sum.data(), sizeof(Hist) / sizeof(uint64_t),
               MPI_UINT64_T, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank != 0)
      continue;
    for (int m = 0; m < 2; ++m)
      for (int c = 1; c < 8; ++c)
        for (int ib = 0; ib < 2; ++ib)
          for (int b = 0; b < kBuckets; ++b)
            if (sum[m][c][ib][b])
              out << level << ',' << (m ? "elem" : "hint") << ',' << c << ','
                  << ib << ',' << b << ',' << sum[m][c][ib][b] << '\n';
  }
  if (rank == 0)
    std::cout << "Search statistics written to " << file << std::endl;
}

} // namespace search_stats

//! Records the neighbour searches of the first element iteration of a grid that
//! searches neighbours. The histograms are shared by all grids of the process.
template <bool Enabled> class SearchRecorder {
public:
  //! A new iteration over the elements starts.
  void BeginPass() { ++_pass; }

  //! The corners of an element are about to be searched.
  void BeginSearch() {
    if (_record_pass < 0)
      _record_pass = _pass;
  }

  //! The search for key (the given corner of element) began at start and found
  //! the entry with index found.
  template <class Iterator>
  void Record(long level, const std::vector<OctreeNode> &nodes, Iterator element,
              Iterator start, t_index found, int corner, t_octree_key key) {
    if (_pass != _record_pass)
      return;
    const long d = (nodes.begin() + found) - start;
    search_stats::record(level, corner, element->key, d,
                         (nodes.begin() + found) - element);
    const double dkey = double(key - start->key);
    if (dkey > 8) {
      const double rho_global =
          double(nodes.size()) /
          double(nodes.back().key - nodes.front().key + 1);
      search_stats::record_ratio(level, 0, d, dkey);
      search_stats::record_ratio(level, 1, d, rho_global * dkey);
      if (_rho_last[corner] > 0)
        search_stats::record_ratio(level, 2, d, _rho_last[corner] * dkey);
      _rho_last[corner] = std::max(d, 1L) / dkey;
    }
  }

  //! Writes search_stats.csv and search_ratios.csv; every rank must take part.
  static void Dump() {
    search_stats::dump("search_stats.csv");
    search_stats::dump_ratios("search_ratios.csv");
  }

private:
  int _pass = 0;             // number of element iterations started
  int _record_pass = -1;     // the first one that searched neighbours
  double _rho_last[8] = {};  // d / dkey of the last far search per corner
};

template <> class SearchRecorder<false> {
public:
  void BeginPass() {}
  void BeginSearch() {}
  template <class... Args> void Record(const Args &...) {}
  static void Dump() {}
};

#ifdef PAROSOL_SEARCH_STATS
using SearchStats = SearchRecorder<true>;
#else
using SearchStats = SearchRecorder<false>;
#endif

#endif // SEARCHSTATS_H
