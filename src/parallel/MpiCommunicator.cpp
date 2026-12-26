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

#include "MpiAccess.h"

#include <cstdlib>
#include <limits>

// Implementation of Communicator.h with MPI.

struct Communicator::Group {
  MPI_Comm comm;
  bool own;

  Group(MPI_Comm comm, bool own) : comm(comm), own(own) {}
  Group(const Group &) = delete;
  ~Group() {
    if (own)
      MPI_Comm_free(&comm);
  }
};

namespace {

// MPI counts items with an int.
int count(std::size_t n) {
  if (n > std::size_t(std::numeric_limits<int>::max()))
    throw std::runtime_error("Too many numbers for one rank, more ranks are needed");
  return int(n);
}

// An item of several bytes, so that a message can have more than 2 GB.
class ItemType {
public:
  explicit ItemType(std::size_t bytes) {
    MPI_Type_contiguous(count(bytes), MPI_BYTE, &_type);
    MPI_Type_commit(&_type);
  }
  ~ItemType() { MPI_Type_free(&_type); }
  ItemType(const ItemType &) = delete;
  operator MPI_Datatype() const { return _type; }

private:
  MPI_Datatype _type;
};

// Sizes and starts of the parts as MPI wants them.
struct Parts {
  std::vector<int> size, begin;

  explicit Parts(const std::vector<std::size_t> &from) {
    for (std::size_t r = 0; r + 1 < from.size(); ++r) {
      size.push_back(count(from[r + 1] - from[r]));
      begin.push_back(count(from[r]));
    }
  }
};

} // namespace

MPI_Comm CommunicatorAccess::mpi(const Communicator &comm) { return comm._group->comm; }

Communicator::Communicator() : Communicator([] {
  static const auto world = std::make_shared<const Group>(MPI_COMM_WORLD, false);
  return world;
}()) {}

Communicator::Communicator(std::shared_ptr<const Group> group) : _group(std::move(group)) {
  MPI_Comm_rank(_group->comm, &_rank);
  MPI_Comm_size(_group->comm, &_size);
}

void Communicator::barrier() const { MPI_Barrier(_group->comm); }

void Communicator::abort(int status) const {
  MPI_Abort(_group->comm, status);
  std::abort();
}

void Communicator::reduce(void *values, std::size_t n, Type type, Operation operation) const {
  const MPI_Datatype types[] = {MPI_INT, MPI_UNSIGNED, MPI_LONG, MPI_UNSIGNED_LONG, MPI_DOUBLE};
  const MPI_Op operations[] = {MPI_SUM, MPI_MIN, MPI_MAX};
  MPI_Allreduce(MPI_IN_PLACE, values, count(n), types[int(type)], operations[int(operation)],
                _group->comm);
}

void Communicator::scan(void *value, Type type) const {
  const MPI_Datatype types[] = {MPI_INT, MPI_UNSIGNED, MPI_LONG, MPI_UNSIGNED_LONG, MPI_DOUBLE};
  MPI_Scan(MPI_IN_PLACE, value, 1, types[int(type)], MPI_SUM, _group->comm);
}

void Communicator::broadcastBytes(void *values, std::size_t bytes, int root) const {
  MPI_Bcast(values, count(bytes), MPI_BYTE, root, _group->comm);
}

void Communicator::allGatherBytes(const void *value, void *all, std::size_t bytes) const {
  MPI_Allgather(value, count(bytes), MPI_BYTE, all, count(bytes), MPI_BYTE, _group->comm);
}

std::vector<std::size_t> Communicator::exchangeSizes(const std::vector<std::size_t> &begin) const {
  std::vector<std::size_t> send(_size), received(_size), result = {0};
  for (int r = 0; r < _size; ++r)
    send[r] = begin[r + 1] - begin[r];
  static_assert(sizeof(std::size_t) == sizeof(unsigned long), "size_t is MPI_UNSIGNED_LONG");
  MPI_Alltoall(send.data(), 1, MPI_UNSIGNED_LONG, received.data(), 1, MPI_UNSIGNED_LONG, _group->comm);
  for (std::size_t n : received)
    result.push_back(result.back() + n);
  return result;
}

void Communicator::exchangeBytes(const void *items, const std::vector<std::size_t> &begin,
                                 void *received, const std::vector<std::size_t> &receivedBegin,
                                 std::size_t itemBytes) const {
  const Parts out(begin), in(receivedBegin);
  const ItemType type(itemBytes);
  MPI_Alltoallv(items, out.size.data(), out.begin.data(), type, received, in.size.data(),
                in.begin.data(), type, _group->comm);
}

void Communicator::throwIfAny(bool failed, std::string message) const {
  const int first = min(failed ? _rank : _size);
  if (first == _size)
    return;
  std::size_t length = message.size();
  broadcast(&length, 1, first);
  message.resize(length);
  broadcast(&message[0], length, first);
  throw std::runtime_error(message);
}

struct Messages::Open {
  Communicator comm;
  std::vector<MPI_Request> requests; // keeps its memory
};

Messages::Messages(const Communicator &comm) : _open(new Open{comm, {}}) {}
Messages::~Messages() = default;
Messages::Messages(Messages &&) noexcept = default;
Messages &Messages::operator=(Messages &&) noexcept = default;

void Messages::send(int to, const double *values, std::size_t n, int tag) {
  _open->requests.emplace_back();
  MPI_Isend(values, count(n), MPI_DOUBLE, to, tag, CommunicatorAccess::mpi(_open->comm),
            &_open->requests.back());
}

void Messages::receive(int from, double *values, std::size_t n, int tag) {
  _open->requests.emplace_back();
  MPI_Irecv(values, count(n), MPI_DOUBLE, from, tag, CommunicatorAccess::mpi(_open->comm),
            &_open->requests.back());
}

void Messages::wait() {
  MPI_Waitall(int(_open->requests.size()), _open->requests.data(), MPI_STATUSES_IGNORE);
  _open->requests.clear();
}

ParallelSession::ParallelSession(int &argc, char **&argv) {
  int provided; // MPI is called outside of parallel loops only
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  _threads = provided >= MPI_THREAD_FUNNELED;
}

ParallelSession::~ParallelSession() { MPI_Finalize(); }

bool ParallelSession::severalRanks() { return true; }

int ParallelSession::expectedRank() {
  for (const char *name : {"PMIX_RANK", "PMI_RANK", "OMPI_COMM_WORLD_RANK"})
    if (const char *rank = std::getenv(name))
      return std::atoi(rank);
  return 0;
}
