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

#ifndef PAROSOL_COMMUNICATOR_H
#define PAROSOL_COMMUNICATOR_H

#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

/*! A group of ranks that work together, the only way in which the program talks
 * to other processes.
 *
 * There are two implementations of the functions that are not templates:
 * MpiCommunicator.cpp, and SerialCommunicator.cpp for a build without MPI,
 * where there is one rank. A build has one of them. No other code depends on
 * that choice, and this header does not need MPI.
 *
 * All functions except rank, size and abort are collective, and must be called
 * outside of parallel loops. A copy means the same group.
 */
class Communicator {
public:
  //! All ranks of the program.
  Communicator();

  int rank() const { return _rank; }
  int size() const { return _size; }

  //! Waits until all ranks have come here.
  void barrier() const;
  //! Ends the program on all ranks, at any time.
  [[noreturn]] void abort(int status) const;

  //! Replaces every number by its sum, smallest or largest value over the ranks.
  template <class T> void sum(T *values, std::size_t n) const {
    reduce(values, n, typeOf<T>(), Operation::Sum);
  }
  template <class T> void min(T *values, std::size_t n) const {
    reduce(values, n, typeOf<T>(), Operation::Min);
  }
  template <class T> void max(T *values, std::size_t n) const {
    reduce(values, n, typeOf<T>(), Operation::Max);
  }
  template <class T> T sum(T value) const { return sum(&value, 1), value; }
  template <class T> T min(T value) const { return min(&value, 1), value; }
  template <class T> T max(T value) const { return max(&value, 1), value; }

  //! Sum of the numbers of the lower ranks, for integers.
  template <class T> T sumBefore(T value) const {
    static_assert(std::is_integral<T>::value, "exact only for integers");
    T result = value;
    scan(&result, typeOf<T>());
    return result - value;
  }

  //! All ranks get the values of the rank root.
  template <class T> void broadcast(T *values, std::size_t n, int root = 0) const {
    requirePlain<T>();
    broadcastBytes(values, n * sizeof(T), root);
  }

  //! One value of every rank, on all ranks.
  template <class T> std::vector<T> allGather(const T &value) const {
    requirePlain<T>();
    std::vector<T> all(_size);
    allGatherBytes(&value, all.data(), sizeof(T));
    return all;
  }

  //! The parts of all ranks one after the other, on rank 0. Empty on the others.
  template <class T> std::vector<T> gather(std::vector<T> part) const {
    if (_size == 1)
      return part;
    std::vector<std::size_t> begin(_size + 1, part.size());
    begin[0] = 0;
    return exchange(part.data(), begin);
  }

  /*! Sends the items from begin[r] to begin[r + 1] - 1 to rank r, for all ranks.
   * Returns what the others have sent here, ordered by sender. receivedBegin:
   * if not null, the same table for the result. */
  template <class T>
  std::vector<T> exchange(const T *items, const std::vector<std::size_t> &begin,
                          std::vector<std::size_t> *receivedBegin = nullptr) const {
    requirePlain<T>();
    const std::vector<std::size_t> from = exchangeSizes(begin);
    std::vector<T> received(from.back());
    exchangeBytes(items, begin, received.data(), from, sizeof(T));
    if (receivedBegin)
      *receivedBegin = from;
    return received;
  }

  //! Calls work() on rank 0. If it throws there, all ranks throw.
  template <class Work> void onFirst(Work work) const {
    onEach([&] {
      if (_rank == 0)
        work();
    });
  }

  /*! Calls work() on every rank, which must not be collective. If it throws on
   * some of them, all ranks throw the error of the first of these. Otherwise the
   * others would wait for the rank that has given up. */
  template <class Work> void onEach(Work work) const {
    std::string message;
    bool failed = false;
    try {
      work();
    } catch (const std::exception &error) {
      failed = true;
      message = error.what();
    }
    throwIfAny(failed, std::move(message));
  }

private:
  friend class CommunicatorAccess; // for libraries that need the group itself
  struct Group;
  explicit Communicator(std::shared_ptr<const Group> group);

  enum class Type { Int, Unsigned, Long, UnsignedLong, UnsignedLongLong, Double };
  enum class Operation { Sum, Min, Max };
  template <class T> static constexpr Type typeOf() {
    if constexpr (std::is_same<T, int>::value)
      return Type::Int;
    else if constexpr (std::is_same<T, unsigned>::value)
      return Type::Unsigned;
    else if constexpr (std::is_same<T, long>::value)
      return Type::Long;
    else if constexpr (std::is_same<T, unsigned long>::value)
      return Type::UnsignedLong;
    else if constexpr (std::is_same<T, unsigned long long>::value)
      return Type::UnsignedLongLong;
    else {
      static_assert(std::is_same<T, double>::value, "no reduction for this type");
      return Type::Double;
    }
  }
  template <class T> static constexpr void requirePlain() {
    static_assert(std::is_trivially_copyable<T>::value, "other ranks get the bytes of the object");
  }

  void reduce(void *values, std::size_t n, Type type, Operation operation) const;
  void scan(void *value, Type type) const;
  void broadcastBytes(void *values, std::size_t bytes, int root) const;
  void allGatherBytes(const void *value, void *all, std::size_t bytes) const;
  std::vector<std::size_t> exchangeSizes(const std::vector<std::size_t> &begin) const;
  void exchangeBytes(const void *items, const std::vector<std::size_t> &begin, void *received,
                     const std::vector<std::size_t> &receivedBegin, std::size_t itemBytes) const;
  void throwIfAny(bool failed, std::string message) const;

  std::shared_ptr<const Group> _group;
  int _rank = 0, _size = 1;
};

/*! Messages between two ranks that are under way at the same time. The memory
 * must stay until wait() returns. */
class Messages {
public:
  explicit Messages(const Communicator &comm = Communicator());
  ~Messages();
  Messages(Messages &&) noexcept;
  Messages &operator=(Messages &&) noexcept;

  //! A message arrives where the same tag is received.
  void send(int to, const double *values, std::size_t n, int tag);
  void receive(int from, double *values, std::size_t n, int tag);
  //! For all messages since the last call.
  void wait();

private:
  struct Open;
  std::unique_ptr<Open> _open;
};

/*! From the start to the end of the program: the communication works as long as
 * this object lives. */
class ParallelSession {
public:
  ParallelSession(int &argc, char **&argv);
  ~ParallelSession();
  ParallelSession(const ParallelSession &) = delete;

  //! Whether a rank may have threads.
  bool allowsThreads() const { return _threads; }
  //! Whether this build can have several ranks.
  static bool severalRanks();
  //! The rank before the start, as far as the launcher tells it, else 0.
  static int expectedRank();

private:
  bool _threads = true;
};

#endif
