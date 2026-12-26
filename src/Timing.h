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

#ifndef TIMING_H
#define TIMING_H

#include "Communicator.h"

#include <chrono>
#include <cmath>
#include <map>
#include <string>

#define COUTTIME(msg)                                                          \
  "avg: " << msg.avg << " min: " << msg.min << " max: " << msg.max

struct t_timing {
  double min;
  double avg;
  double max;
};

//! Seconds since a fixed time in the past, on this rank.
inline double wallTime() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/*! Times parts of the code by name; several timers can run at the same time.
 *
 *     timer.Start("a"); bla(); timer.Stop("a"); foo();
 *     timer.Restart("a"); bar(); timer.Stop("a");
 *     t_timing t = timer.ElapsedTime("a");
 */
class Timer {
public:
  explicit Timer(const Communicator &comm = Communicator()) : _comm(comm) {}

  //! Sets a timer to zero and starts it on all ranks at the same time. Collective.
  void Start(const std::string &timer) {
    _elapsed[timer] = 0;
    _comm.barrier();
    _started[timer] = wallTime();
  }

  //! Lets a stopped timer go on.
  void Restart(const std::string &timer) { _started[timer] = wallTime(); }

  void Stop(const std::string &timer) { _elapsed[timer] += wallTime() - _started[timer]; }

  //! Time between starts and stops, over all ranks. Collective.
  t_timing ElapsedTime(const std::string &timer) {
    const double time = std::round(_elapsed[timer] * 1e6) / 1e6; // for the output
    return {_comm.min(time), _comm.sum(time) / _comm.size(), _comm.max(time)};
  }

private:
  std::map<std::string, double> _started, _elapsed;
  Communicator _comm;
};

#endif
