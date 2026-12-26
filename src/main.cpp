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

#include <iostream>
#include <cstdlib>
#include <stdexcept>

#include <mpi.h>
#include <Eigen/Core>


#include "Timing.h"
#include "Config.h"

#include "ClassicReader.h"
#include "ClassicWriter.h"
#include "Discretization.h"
#include "Options.h"
#include "PCGSolver.h"
#include "Problem.h"
#include "Threads.h"

template <class D>
static void run(const Options &options);

#ifdef PAROSOL_MFLOPS
static void mflops(StiffnessMatrix &matr, long elements, int ranks);
#endif

// Rank assigned by the launcher, so messages before MPI_Init print once.
static int launcherRank() {
    for (const char *name : {"PMIX_RANK", "PMI_RANK", "OMPI_COMM_WORLD_RANK"})
        if (const char *rank = std::getenv(name))
            return std::atoi(rank);
    return 0;
}

static bool parseInt(const char *text, long min, long max, int &out) {
    char *end;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < min || value > max)
        return false;
    out = static_cast<int>(value);
    return true;
}

static bool parseTolerance(const char *text, double &out) {
    char *end;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value > 0 && value < 1))
        return false;
    out = value;
    return true;
}

int main( int argc, char* argv[])
{
    // Parse before MPI_Init: invalid arguments exit without starting MPI.
    int MyPID = launcherRank();

    Options options;

    std::string usage = std::string("usage: ") + argv[0]
        + std::string(" [--level arg (6)]")
        + std::string(" [--eigen-max-iterations arg (100)]")
        + std::string(" [--tol arg (1e-6)]")
        + std::string(" [--max-iterations arg (1000)]")
        + std::string(" [--degree arg (10)]")
        + std::string(" [--dense-element-matrix]")
        + std::string(" [--threads arg (OMP_NUM_THREADS or 1)]")
        + std::string(" filename\n"); 

    if (argc < 2) {
        PCOUT(MyPID, usage)
        return -1;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string param(argv[i]);
        if (param == "--dense-element-matrix") {
            options.denseElement = true;
            continue;
        }
        if (param != "--threads" && param != "--level" && param != "--eigen-max-iterations" && param != "--tol"
            && param != "--max-iterations" && param != "--degree") {
            options.file = param;
            continue;
        }
        if (i + 1 >= argc) {
            PCOUT(MyPID, usage);
            return 2;
        }
        const char *value = argv[++i];
        const char *error = nullptr;
        options.given.insert(param);
        if (param == "--level" && !parseInt(value, 1, 16, options.level))
            error = "Level must be an integer from 1 to 16";
        else if (param == "--eigen-max-iterations" && !parseInt(value, 2, 1000, options.multigrid.eigenIterations))
            error = "Eigenvalue estimation iterations must be an integer from 2 to 1000";
        else if (param == "--tol" && !parseTolerance(value, options.tol))
            error = "Tolerance must be a number between 0 and 1";
        else if (param == "--max-iterations" && !parseInt(value, 1, 100000, options.maxIterations))
            error = "Iteration limit must be an integer from 1 to 100000";
        else if (param == "--degree" && !parseInt(value, 1, 100, options.multigrid.degree))
            error = "Smoother degree must be an integer from 1 to 100";
        else if (param == "--threads" && !parseInt(value, 1, 4096, options.threads))
            error = "Threads must be an integer from 1 to 4096";
        if (error) {
            PCOUT(MyPID, error << "\n" << usage);
            return 2;
        }
    }

    PCOUT(MyPID, "file: " << options.file << " tolerance: " << options.tol << " max. num. level: "<< options.level << std::endl);
    PCOUT(MyPID, "Eigenvalue estimation iteration limit: " << options.multigrid.eigenIterations << std::endl);
    PCOUT(MyPID, "Smoother: Chebyshev, degree " << options.multigrid.degree
                     << ", iteration limit: " << options.maxIterations << std::endl);
    PCOUT(MyPID, "Element matrix product: " << (options.denseElement ? "dense" : "symmetric") << std::endl);
    if (options.threads > 0)
        threads::setCount(options.threads);
    PCOUT(MyPID, "Threads per rank: " << threads::count() << std::endl);
    if (options.threads > threads::count())
        PCOUT(MyPID, "Warning: built without OpenMP, --threads has no effect" << std::endl);
    if (options.file.empty()) {
        PCOUT(MyPID, "No file given\n");
        return -10;
    }

    int provided; // MPI is called outside of parallel loops only
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &MyPID);
    if (provided < MPI_THREAD_FUNNELED && threads::count() > 1)
        PCOUT(MyPID, "Warning: this MPI does not support threads" << std::endl);
    const int cores = threads::cores();
    if (threads::count() > cores)
        PCOUT(MyPID, "Warning: " << threads::count() << " threads share " << cores << (cores > 1 ? " cores" : " core")
                         << ". Let the launcher bind a rank to more cores (doc/using_parosol.md)." << std::endl);

    try {
        run<MortonDiscretization>(options);
    } catch (const std::exception &error) {
        std::cerr << "Rank " << MyPID << ": " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    MPI_Finalize();
    return 0;
}

template <class D>
static void run(const Options &options) {
    CPULayout layout;
    const int MyPID = layout.PID();
    Timer timer(MPI_COMM_WORLD);
    auto report = [&](const char *name, const char *message) {
        timer.Stop(name);
        t_timing time = timer.ElapsedTime(name);
        PCOUT(MyPID, message << COUTTIME(time) << "s\n");
    };
    timer.Start("All");

    timer.Start("Read");
    // Closes the file before the grid is built. Closing is collective, so an error
    // on one rank could not end the program while the file is open.
    ImageModel model = ClassicReader(options.file, layout).Read();
    typename D::Grid grid(std::move(model));
    report("Read", "Time for reading and building the grid: ");
    PCOUT(MyPID, "Nr. of global elements: " << grid.nrElementsGlobal()
                     << " global nodes: " << grid.nrOwnedGlobal() << "\n" << grid);

    typename D::Operator matrix(grid, options.denseElement);
    PCOUT(MyPID, matrix);
    std::cout << std::setprecision(13);

    Problem problem(matrix, grid.boundary());
    {
        // The multigrid hierarchy is freed before the output needs memory.
        timer.Start("Prec");
        MlCycle prec(matrix, buildCoarseLevels<D>(matrix, options.level, options.denseElement),
                     options.multigrid);
        report("Prec", "Time for Building Preconditioner: ");

        double residual = problem.Residual();
        PCOUT(MyPID, "Residuum before solving: " << residual << std::endl);
        timer.Start("Solve");
        PCGSolver solver(matrix, prec, options.tol, options.maxIterations, true, 1);
        problem.Solve(solver);
        residual = problem.Residual();
        PCOUT(MyPID, "Residuum after solving: " << residual << std::endl);
        report("Solve", "Solving time: ");
    }
    matrix.PrintTimings();

    timer.Start("Write");
    {
        ClassicWriter<typename D::Grid, typename D::Traversal> writer(options.file, grid,
                                                                    matrix.traversal());
        writer.WriteMesh();
        writer.WriteSolution(problem.Solution());
        writer.WriteForces(problem.Forces()); // computed only now, to save memory
    }
    report("Write", "Outputtime: ");
    report("All", "Overall time: ");
    SearchStats::Dump();

#ifdef PAROSOL_MFLOPS
    mflops(matrix, grid.nrElementsGlobal(), grid.halo().ranks());
#endif
}

#ifdef PAROSOL_MFLOPS
// Throughput of the operator, counted as dense 24x24 product plus scaling.
static void mflops(StiffnessMatrix &matr, long elements, int ranks) {
    Timer timer(MPI_COMM_WORLD);
    const int MyPID = matr.GetPID();
    Eigen::VectorXd a, b;
    a.setRandom(matr.GetNrDofs());
    const int loops = 16e6 / elements * ranks + 1;
    const double flop = double(elements) * (24 * (24 + 24) + 48) * loops;
    PCOUT(MyPID, "Measure with " << loops << " loops" << std::endl);
    MPI_Barrier(MPI_COMM_WORLD);
    timer.Start("gflop");
    for (int i = 0; i < loops; i++)
        matr.ApplyUnconstrained(a, b);
    timer.Stop("gflop");
    const double seconds = timer.ElapsedTime("gflop").max;
    PCOUT(MyPID, "time needed: " << seconds << "\nMFlop/s: " << flop / seconds / 1e6 << std::endl)
}
#endif
