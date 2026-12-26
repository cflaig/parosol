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

#ifndef PAROSOL_OPTIONS_H
#define PAROSOL_OPTIONS_H

#include "MlCycle.h"

#include <ostream>
#include <set>
#include <stdexcept>
#include <string>

//! Command line options.
struct Options {
    std::string file;
    int level = 6;
    double tol = 1e-6;
    int maxIterations = 1000;
    bool denseElement = false;
    int threads = 0;    //!< of a rank; 0: OMP_NUM_THREADS, else 1
    MlOptions multigrid;
    std::set<std::string> given; //!< names of the options on the command line
};

//! A command line that ParOSol does not understand. Without a message the usage is enough.
class UsageError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

//! Reads the command line. Throws a UsageError.
Options parseOptions(int argc, const char *const *argv);
//! One line with all options.
std::string usage(const std::string &program);
//! Describes the settings.
std::ostream &operator<<(std::ostream &stream, const Options &options);

#endif
