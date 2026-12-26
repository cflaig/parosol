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
#include "Problem.h"
#include "Solvers.h"
#include "Timing.h"

#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

#ifdef PAROSOL_MFLOPS
// Throughput of the operator, counted as dense 24x24 product plus scaling.
void mflops(StiffnessMatrix &matr, long elements, int ranks) {
    Timer timer;
    const int MyPID = matr.GetPID();
    Eigen::VectorXd a, b;
    a.setRandom(matr.GetNrDofs());
    const int loops = 16e6 / elements * ranks + 1;
    const double flop = double(elements) * (24 * (24 + 24) + 48) * loops;
    PCOUT(MyPID, "Measure with " << loops << " loops" << std::endl);
    timer.Start("gflop");
    for (int i = 0; i < loops; i++)
        matr.ApplyUnconstrained(a, b);
    timer.Stop("gflop");
    const double seconds = timer.ElapsedTime("gflop").max;
    PCOUT(MyPID, "time needed: " << seconds << "\nMFlop/s: " << flop / seconds / 1e6 << std::endl)
}
#endif

//! An analysis on the grid of a discretization.
template <class D> class Analysis {
public:
  Analysis(const Options &options, const CPULayout &layout) : _options(options), _pid(layout.PID()) {
    _timer.Start("All");
    _timer.Start("Read");
    // The file is closed before the grid is built. Closing is collective, so an
    // error on one rank could not end the program while the file is open.
    ImageModel model = ClassicReader(options.file, layout).Read();
    _grid = std::make_unique<Grid>(std::move(model));
    report("Read", "Time for reading and building the grid: ");
    PCOUT(_pid, "Nr. of global elements: " << _grid->nrElementsGlobal() << " global nodes: "
                                           << _grid->nrOwnedGlobal() << "\n" << *_grid);
    if (_grid->nrElementsGlobal() == 0)
      throw std::runtime_error("The image has no elements");
    _matrix = std::make_unique<Operator>(*_grid, options.denseElement);
    PCOUT(_pid, *_matrix);
  }

  void run() {
    solve();
    report("All", "Overall time: ");
    SearchStats::Dump();
#ifdef PAROSOL_MFLOPS
    mflops(*_matrix, _grid->nrElementsGlobal(), _grid->comm().size());
#endif
  }

private:
  using Grid = typename D::Grid;
  using Operator = typename D::Operator;

  void report(const char *name, const char *message) {
    _timer.Stop(name);
    const t_timing time = _timer.ElapsedTime(name);
    PCOUT(_pid, message << COUTTIME(time) << "s\n");
  }

  std::unique_ptr<ResultWriter> writer() {
    return std::make_unique<ClassicWriter<Grid, typename D::Traversal>>(_options.file, *_grid, _matrix->traversal());
  }

  void solve() {
    std::cout << std::setprecision(13);
    Problem problem(*_matrix, _grid->boundary());
    {
      // The multigrid hierarchy is freed before the output needs memory.
      _timer.Start("Prec");
      const auto solver = makeLinearSolver<D>(*_matrix, _options);
      report("Prec", "Time for Building Preconditioner: ");

      const double before = problem.Residual(); // collective
      PCOUT(_pid, "Residuum before solving: " << before << std::endl);
      _timer.Start("Solve");
      problem.Solve(*solver);
      const double after = problem.Residual();
      PCOUT(_pid, "Residuum after solving: " << after << std::endl);
      report("Solve", "Solving time: ");
    }
    _matrix->PrintTimings();
    double reaction[3];
    problem.Reaction(reaction);
    _grid->comm().sum(reaction, 3);
    PCOUT(_pid, "Reaction: " << reaction[0] << " " << reaction[1] << " " << reaction[2] << std::endl);

    _timer.Start("Write");
    Frame frame;
    frame.displacement = &problem.Solution();
    frame.forces = [&] { return problem.Forces(); };
    {
      const auto output = writer();
      output->WriteMesh();
      output->Write(frame);
    }
    report("Write", "Outputtime: ");
  }

  const Options _options;
  const int _pid;
  Timer _timer;
  std::unique_ptr<Grid> _grid;
  std::unique_ptr<Operator> _matrix;
};

} // namespace

void analyse(const Options &options) {
  const CPULayout layout;
  Analysis<MortonDiscretization>(options, layout).run();
}
