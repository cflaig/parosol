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

#include "Options.h"
#include "Communicator.h"

#include <cmath>
#include <cstdlib>
#include <functional>
#include <vector>

namespace {

struct Option {
  std::string name, value; // the value as in the usage; empty for a flag
  //! Stores the value; false if it is not allowed.
  std::function<bool(Options &, const std::string &)> set;
  std::string error;
};

// Where an option is stored: field(options) returns a reference.

template <class Field> Option flag(const char *name, Field field) {
  return {name, "", [=](Options &o, const std::string &) { return field(o) = true; }, ""};
}

template <class Field>
Option integer(const char *name, const std::string &value, long min, long max, Field field, const std::string &what) {
  auto set = [=](Options &o, const std::string &text) {
    char *end;
    const long number = std::strtol(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0' || number < min || number > max)
      return false;
    field(o) = int(number);
    return true;
  };
  return {name, value, set, what + " must be an integer from " + std::to_string(min) + " to " + std::to_string(max)};
}

// A number greater than 0 and less than below
template <class Field>
Option number(const char *name, const std::string &value, double below, Field field, const std::string &error) {
  auto set = [=](Options &o, const std::string &text) {
    char *end;
    const double number = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !(number > 0 && number < below))
      return false;
    field(o) = number;
    return true;
  };
  return {name, value, set, error};
}

#define FIELD(member) [](Options &o) -> auto & { return o.member; }

const std::vector<Option> &table() {
  static const std::vector<Option> options = {
      integer("--level", "arg (6)", 1, 16, FIELD(level), "Level"),
      integer("--eigen-max-iterations", "arg (100)", 2, 1000, FIELD(multigrid.eigenIterations),
              "Eigenvalue estimation iterations"),
      number("--tol", "arg (1e-6)", 1, FIELD(tol), "Tolerance must be a number between 0 and 1"),
      integer("--max-iterations", "arg (1000)", 1, 100000, FIELD(maxIterations), "Iteration limit"),
      integer("--degree", "arg (10)", 1, 100, FIELD(multigrid.degree), "Smoother degree"),
      flag("--dense-element-matrix", FIELD(denseElement)),
      integer("--threads", std::string("arg (OMP_NUM_THREADS or ") + (ParallelSession::severalRanks() ? "1)" : "all)"),
              1, 4096, FIELD(threads), "Threads"),
  };
  return options;
}

#undef FIELD

} // namespace

Options parseOptions(int argc, const char *const *argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string word = argv[i];
    const Option *option = nullptr;
    for (const Option &o : table())
      if (o.name == word)
        option = &o;
    if (!option) {
      options.file = word;
      continue;
    }
    const bool hasValue = !option->value.empty();
    if (hasValue && i + 1 >= argc)
      throw UsageError("");
    if (!option->set(options, hasValue ? argv[++i] : ""))
      throw UsageError(option->error);
    options.given.insert(word);
  }
  return options;
}

std::string usage(const std::string &program) {
  std::string text = "usage: " + program;
  for (const Option &o : table())
    text += " [" + o.name + (o.value.empty() ? "" : " " + o.value) + "]";
  return text + " filename\n";
}

std::ostream &operator<<(std::ostream &stream, const Options &options) {
  const MlOptions &m = options.multigrid;
  return stream << "file: " << options.file << " tolerance: " << options.tol << " max. num. level: " << options.level
                << "\nEigenvalue estimation iteration limit: " << m.eigenIterations
                << "\nSmoother: Chebyshev, degree " << m.degree << ", iteration limit: " << options.maxIterations
                << "\nElement matrix product: " << (options.denseElement ? "dense" : "symmetric") << "\n";
}
