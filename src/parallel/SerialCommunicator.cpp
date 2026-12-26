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

#include "Communicator.h"

#include <cstdlib>
#include <cstring>

// Implementation of Communicator.h without MPI: one rank.

struct Communicator::Group {};

Communicator::Communicator() = default;
Communicator::Communicator(std::shared_ptr<const Group> group) : _group(std::move(group)) {}

void Communicator::barrier() const {}
void Communicator::abort(int status) const { std::_Exit(status); }

// The result over one rank is its own value.
void Communicator::reduce(void *, std::size_t, Type, Operation) const {}
void Communicator::scan(void *, Type) const {}
void Communicator::broadcastBytes(void *, std::size_t, int) const {}

void Communicator::allGatherBytes(const void *value, void *all, std::size_t bytes) const {
  std::memcpy(all, value, bytes);
}

std::vector<std::size_t> Communicator::exchangeSizes(const std::vector<std::size_t> &begin) const {
  return {0, begin[1] - begin[0]};
}

void Communicator::exchangeBytes(const void *items, const std::vector<std::size_t> &begin,
                                 void *received, const std::vector<std::size_t> &receivedBegin,
                                 std::size_t itemBytes) const {
  if (receivedBegin[1] > 0)
    std::memcpy(received, static_cast<const char *>(items) + begin[0] * itemBytes,
                receivedBegin[1] * itemBytes);
}

void Communicator::throwIf(bool failedOnFirst, std::string message) const {
  if (failedOnFirst)
    throw std::runtime_error(message);
}

struct Messages::Open {};

Messages::Messages(const Communicator &) {}
Messages::~Messages() = default;
Messages::Messages(Messages &&) noexcept = default;
Messages &Messages::operator=(Messages &&) noexcept = default;

void Messages::send(int, const double *, std::size_t, int) {
  throw std::logic_error("There is no other rank");
}
void Messages::receive(int, double *, std::size_t, int) {
  throw std::logic_error("There is no other rank");
}
void Messages::wait() {}

ParallelSession::ParallelSession(int &, char **&) {}
ParallelSession::~ParallelSession() = default;
bool ParallelSession::severalRanks() { return false; }
int ParallelSession::expectedRank() { return 0; }
