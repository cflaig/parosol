// Every operation of the communication layer against its definition. Run with one
// rank it holds for the build without MPI too.
#include "RankGrid.h"
#include "TestSupport.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <vector>

namespace {

struct Item { // no size that MPI knows
  char name[3];
  double value;
};

void collective() {
  const Communicator comm;
  const int r = comm.rank(), n = comm.size();
  require(r >= 0 && r < n, "wrong rank");
  require(comm.sum(r + 1) == n * (n + 1) / 2, "sum");
  require(comm.sum(0.5) == 0.5 * n, "sum of double");
  require(comm.min(double(r)) == 0 && comm.max(unsigned(r)) == unsigned(n - 1), "min or max");
  long several[2] = {r, -r};
  comm.max(several, 2);
  require(several[0] == n - 1 && several[1] == 0, "max of several");
  require(comm.sumBefore(long(r + 1)) == long(r) * (r + 1) / 2, "sumBefore");

  const std::uint64_t value = std::uint64_t{1} << 40;
  require(comm.sum(value) == value * n, "sum of uint64_t");
  require(comm.sumBefore(value) == value * r, "sumBefore of uint64_t");
  const unsigned long long high = 1ULL << 63;
  require(comm.max(r == 0 ? high : 0ULL) == high, "max of unsigned long long");

  for (int root = 0; root < n; ++root) {
    Item item{{char('a' + r), 'x', 0}, double(r)};
    comm.broadcast(&item, 1, root);
    require(item.name[0] == 'a' + root && item.value == root, "broadcast");
  }
  const std::vector<int> all = comm.allGather(3 * r);
  for (int i = 0; i < n; ++i)
    require(int(all.size()) == n && all[i] == 3 * i, "allGather");
}

// Rank r sends r + to items to rank "to", so some messages are empty.
void exchange() {
  const Communicator comm;
  const int r = comm.rank(), n = comm.size();
  std::vector<Item> items;
  std::vector<size_t> begin = {0}, receivedBegin;
  for (int to = 0; to < n; ++to) {
    for (int i = 0; i < r + to; ++i)
      items.push_back({{char(r), char(to), char(i)}, 100. * r + to});
    begin.push_back(items.size());
  }
  const std::vector<Item> received = comm.exchange(items.data(), begin, &receivedBegin);
  require(int(receivedBegin.size()) == n + 1 && receivedBegin.back() == received.size(), "sizes");
  for (int from = 0; from < n; ++from) {
    require(receivedBegin[from + 1] - receivedBegin[from] == size_t(from + r), "size of a part");
    for (int i = 0; i < from + r; ++i) {
      const Item &item = received[receivedBegin[from] + i];
      require(item.name[0] == from && item.name[1] == r && item.name[2] == i && item.value == 100. * from + r,
              "exchanged item");
    }
  }

  const std::vector<long> gathered = comm.gather(std::vector<long>(r, r));
  std::vector<long> expected;
  for (int i = 0; r == 0 && i < n; ++i)
    expected.insert(expected.end(), i, i);
  require(gathered == expected, "gather");
}

// Two transfers at the same time in opposite directions, several times.
void messages() {
  const Communicator comm;
  const int r = comm.rank(), n = comm.size();
  Messages open(comm);
  for (int round = 0; round < 3; ++round) {
    const double out[2] = {r + 0.5, double(round)};
    double left[2] = {}, right[2] = {};
    if (r > 0) {
      open.receive(r - 1, left, 2, 1);
      open.send(r - 1, out, 2, 2);
    }
    if (r + 1 < n) {
      open.receive(r + 1, right, 2, 2);
      open.send(r + 1, out, 2, 1);
    }
    open.wait();
    require(r == 0 || (left[0] == r - 0.5 && left[1] == round), "message from the left");
    require(r + 1 == n || (right[0] == r + 1.5 && right[1] == round), "message from the right");
  }
}

void errors() {
  const Communicator comm;
  int calls = 0;
  comm.onFirst([&] { ++calls; });
  require(calls == (comm.rank() == 0), "work of the first rank");
  for (const std::string text : {"", "no card"}) {
    std::string message = "none";
    try {
      comm.onFirst([&] { throw std::runtime_error(text); });
    } catch (const std::exception &e) {
      message = e.what();
    }
    require(message == text, "all ranks get the error of the first");
  }
  // On all ranks but the first, or the only one
  std::string message;
  try {
    comm.onEach([&] {
      if (comm.rank() > 0 || comm.size() == 1)
        throw std::runtime_error("rank " + std::to_string(comm.rank()));
    });
  } catch (const std::exception &e) {
    message = e.what();
  }
  require(message == (comm.size() == 1 ? "rank 0" : "rank 1"), "all ranks get the first error");
  comm.onEach([] {});
}

// Rank 0 writes, all ranks compute, and the format stays within one Log.
void log() {
  std::ostringstream text;
  Log::setTarget(&text);
  {
    Log log, silent(false);
    log.precision(3) << std::scientific << Communicator().sum(1.) << "\n";
    silent << "nothing";
    Log() << 0.5 << "\n";
    require(log.timed("work", [] { return 7; }) == 7, "result of timed work");
    log.timed("more", [] {});
  }
  Log::setTarget(nullptr);
  Log() << "nothing";
  Log::setTarget(&std::cout);
  char sum[32];
  std::snprintf(sum, sizeof sum, "%.3e\n0.5\nwork: avg: ", double(ranks()));
  require(rank() == 0 ? text.str().rfind(sum, 0) == 0 : text.str().empty(), "log: " + text.str());
  require(rank() != 0 || text.str().find("\nmore: avg: ") != std::string::npos, "time without a result");
}

// The box holds every rank once, and its sides are as equal as the factors allow.
void rankGrid() {
  const int expected[][4] = {{1, 1, 1, 1}, {7, 1, 1, 7}, {8, 2, 2, 2}, {12, 2, 2, 3}, {30, 2, 3, 5}, {64, 4, 4, 4}};
  for (const auto &e : expected) {
    std::vector<bool> used(e[0]);
    for (int r = 0; r < e[0]; ++r) {
      const RankGrid grid(r, e[0]);
      for (int axis = 0; axis < 3; ++axis)
        require(grid.size(axis) == e[axis + 1] && grid.position(axis) >= 0 && grid.position(axis) < grid.size(axis),
                "box of " + std::to_string(e[0]) + " ranks");
      used[(grid.position(2) * grid.size(1) + grid.position(1)) * grid.size(0) + grid.position(0)] = true;
    }
    require(std::count(used.begin(), used.end(), true) == e[0], "two ranks at the same place");
  }
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    collective();
    exchange();
    messages();
    errors();
    log();
    rankGrid();
  });
}
