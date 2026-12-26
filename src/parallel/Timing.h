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

#ifndef PAROSOL_TIMING_H
#define PAROSOL_TIMING_H

#include <chrono>

//! Seconds since a fixed time in the past, on this rank.
inline double wallTime() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

//! Adds up the time between start() and stop() on this rank.
class Stopwatch {
public:
  void start() { _start = wallTime(); }
  void stop() { _seconds += wallTime() - _start; }
  double seconds() const { return _seconds; }

private:
  double _start = 0, _seconds = 0;
};

#endif
