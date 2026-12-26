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

#ifndef PAROSOL_LOG_H
#define PAROSOL_LOG_H

#include "Communicator.h"
#include "Timing.h"

#include <cmath>
#include <iostream>
#include <string>
#include <type_traits>

/*! Messages of the program, written by rank 0.
 *
 *     Log log;
 *     log << "Residuum: " << problem.Residual() << "\n";
 *     log.timed("Solving time", [&] { problem.Solve(solver); });
 *
 * All ranks compute what is written, so it may be the result of a collective
 * function. The format (precision, std::scientific) belongs to the Log and does
 * not change that of other output.
 */
class Log {
public:
  //! wanted: false for a Log that writes nothing.
  explicit Log(bool wanted = true) : Log(wanted, Communicator().rank()) {}
  //! For messages before there is a ParallelSession.
  static Log beforeSession() { return Log(true, ParallelSession::expectedRank()); }
  ~Log() { _stream.flush(); }

  //! For all that are made afterwards: standard output unless changed, null for none.
  static void setTarget(std::ostream *stream) { target() = stream; }

  template <class T> Log &operator<<(const T &value) {
    if (_writes)
      _stream << value;
    return *this;
  }
  Log &operator<<(std::ostream &(*manipulator)(std::ostream &)) { // std::endl
    if (_writes)
      _stream << manipulator;
    return *this;
  }
  Log &precision(int digits) {
    _stream.precision(digits);
    return *this;
  }

  //! Writes the average, smallest and largest of the seconds of all ranks. Collective.
  void time(const std::string &name, double seconds) {
    const Communicator comm;
    const double sum = comm.sum(seconds), least = comm.min(seconds), most = comm.max(seconds);
    auto rounded = [](double s) { return std::round(s * 1e6) / 1e6; };
    *this << name << ": avg: " << rounded(sum / comm.size()) << " min: " << rounded(least)
          << " max: " << rounded(most) << "s" << std::endl;
  }

  /*! Calls work(), which starts on all ranks at the same time, writes how long it
   * took and returns its result. Writes nothing if it throws. Collective. */
  template <class Work> auto timed(const std::string &name, Work work) {
    Communicator().barrier();
    Stopwatch watch;
    watch.start();
    if constexpr (std::is_void<decltype(work())>::value) {
      work();
      watch.stop();
      time(name, watch.seconds());
    } else {
      auto result = work();
      watch.stop();
      time(name, watch.seconds());
      return result;
    }
  }

private:
  Log(bool wanted, int rank)
      : _writes(wanted && rank == 0 && target()), _stream(_writes ? target()->rdbuf() : nullptr) {}
  static std::ostream *&target() {
    static std::ostream *stream = &std::cout;
    return stream;
  }

  const bool _writes;
  std::ostream _stream; // with its own format
};

#endif
