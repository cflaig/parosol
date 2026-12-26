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

#include "Analysis.h"

#include "ClassicReader.h"
#include "ClassicWriter.h"
#include "Discretization.h"
#include "Log.h"
#include "Problem.h"
#include "Solvers.h"

#include <stdexcept>

namespace {

#ifdef PAROSOL_MFLOPS
// Throughput of the operator, counted as dense 24x24 product plus scaling.
void mflops(StiffnessMatrix &matr, long elements) {
  const Communicator comm;
  Log log;
  Eigen::VectorXd a, b;
  a.setRandom(matr.GetNrDofs());
  const int loops = 16e6 / elements * comm.size() + 1;
  const double flop = double(elements) * (24 * (24 + 24) + 48) * loops;
  log << "Measure with " << loops << " loops\n";
  comm.barrier();
  Stopwatch watch;
  watch.start();
  for (int i = 0; i < loops; i++)
    matr.ApplyUnconstrained(a, b);
  watch.stop();
  const double seconds = comm.max(watch.seconds());
  log << "time needed: " << seconds << "\nMFlop/s: " << flop / seconds / 1e6 << "\n";
}
#endif

//! An analysis on the grid of a discretization.
template <class D> class Analysis {
public:
  explicit Analysis(const Options &options) : _options(options) {
    _log.timed("Time for reading and building the grid", [&] {
      // The file is closed before the grid is built. Closing is collective, so an
      // error on one rank could not end the program while the file is open.
      ImageModel model = ClassicReader(options.file).Read();
      _grid = std::make_unique<Grid>(std::move(model));
    });
    _log << "Nr. of global elements: " << _grid->nrElementsGlobal()
         << " global nodes: " << _grid->nrOwnedGlobal() << "\n" << *_grid;
    if (_grid->nrElementsGlobal() == 0)
      throw std::runtime_error("The image has no elements");
    if (_grid->nrOwnedGlobal() > ResultWriter::mostNodes)
      throw std::runtime_error("The body has " + std::to_string(_grid->nrOwnedGlobal()) + " nodes, the output can number only "
                               + std::to_string(ResultWriter::mostNodes));
    _matrix = std::make_unique<Operator>(*_grid, options.denseElement);
    _log << *_matrix;
  }

  void run() {
    solve();
    SearchStats::Dump();
#ifdef PAROSOL_MFLOPS
    mflops(*_matrix, _grid->nrElementsGlobal());
#endif
  }

private:
  using Grid = typename D::Grid;
  using Operator = typename D::Operator;

  std::unique_ptr<ResultWriter> writer() {
    return std::make_unique<ClassicWriter<Grid, typename D::Traversal>>(_options.file, *_grid, _matrix->traversal());
  }

  void solve() {
    _log.precision(13);
    Problem problem(*_matrix, _grid->boundary());
    {
      // The multigrid hierarchy is freed before the output needs memory.
      const auto solver = _log.timed("Time for Building Preconditioner",
                                     [&] { return makeLinearSolver<D>(*_matrix, _options); });
      _log << "Residuum before solving: " << problem.Residual() << "\n";
      _log.timed("Solving time", [&] { problem.Solve(*solver); });
      _log << "Residuum after solving: " << problem.Residual() << "\n";
    }
    _log.time("Applytime", _matrix->applySeconds());
    double reaction[3];
    problem.Reaction(reaction);
    _grid->comm().sum(reaction, 3);
    _log << "Reaction: " << reaction[0] << " " << reaction[1] << " " << reaction[2] << "\n";

    _log.timed("Outputtime", [&] {
      Frame frame;
      frame.displacement = &problem.Solution();
      frame.forces = [&] { return problem.Forces(); };
      const auto output = writer();
      output->WriteMesh();
      output->Write(frame);
    });
  }

  const Options _options;
  Log _log;
  std::unique_ptr<Grid> _grid;
  std::unique_ptr<Operator> _matrix;
};

} // namespace

void analyse(const Options &options) {
  Log log;
  log.timed("Overall time", [&] { Analysis<MortonDiscretization>(options).run(); });
}
