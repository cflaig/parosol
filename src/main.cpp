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

//is chosen by the templates
#include "KeyGenerator.h"

#include "HDF5Image.h"
#include "OctreeGrid.h"
#include "GenericMatrix.h"
#include "PCGSolver.h"
#include "Problem.h"
#include "MlCycle.h"

#include "PfePrinter.h"

#define EXIT(X) MPI_Finalize(); exit(X);

//measure mflops with a matrix
template <class T>
void mflops(GenericMatrix<T> &matr, int MyPID);

template <class T>
void print(GenericMatrix<T> &matr, Problem<T> &problem, std::string file, int MyPID);

double global_poisson_ratio;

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

    std::string file;
    int level = 6, degree = 10, eigenIterations = 100;
    double tol = 1e-6;
    bool denseElement = false;

    std::string usage = std::string("usage: ") + argv[0]
        + std::string(" [--level arg (6)]")
        + std::string(" [--eigen-max-iterations arg (100)]")
        + std::string(" [--tol arg (1e-6)]")
        + std::string(" [--dense-element-matrix]")
        + std::string(" filename\n"); 

    if (argc < 2) {
        PCOUT(MyPID, usage)
        return -1;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string param(argv[i]);
        if (param == "--dense-element-matrix") {
            denseElement = true;
            continue;
        }
        if (param != "--level" && param != "--eigen-max-iterations" && param != "--tol") {
            file = param;
            continue;
        }
        if (i + 1 >= argc) {
            PCOUT(MyPID, usage);
            return 2;
        }
        const char *value = argv[++i];
        const char *error = nullptr;
        if (param == "--level" && !parseInt(value, 1, 16, level))
            error = "Level must be an integer from 1 to 16";
        else if (param == "--eigen-max-iterations" && !parseInt(value, 2, 1000, eigenIterations))
            error = "Eigenvalue estimation iterations must be an integer from 2 to 1000";
        else if (param == "--tol" && !parseTolerance(value, tol))
            error = "Tolerance must be a number between 0 and 1";
        if (error) {
            PCOUT(MyPID, error << "\n" << usage);
            return 2;
        }
    }

    PCOUT(MyPID, "file: " << file << " tolerance: " << tol << " max. num. level: "<< level << std::endl);
    PCOUT(MyPID, "Eigenvalue estimation iteration limit: " << eigenIterations << std::endl);
    PCOUT(MyPID, "Element matrix product: " << (denseElement ? "dense" : "symmetric") << std::endl);
    if (file.compare("") == 0) {
        PCOUT(MyPID, "No file given\n");
        return -10;
    }

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &MyPID);

    try {
    Timer timer(MPI_COMM_WORLD);
    timer.Start("All");

    t_timing elapsed_time;

    CPULayout layout;

    //Read in the Problem
    timer.Start("Read");
    HDF5Image ir(file, layout);
    typedef OctreeGrid<OctreeKey_Lookup> t_Ogrid;
    t_Ogrid grid(ir);
    timer.Stop("Read");
    elapsed_time = timer.ElapsedTime("Read");
    PCOUT(MyPID, "Time for Read in: "  << COUTTIME(elapsed_time) << "s\n");

    PCOUT(MyPID, "Nr. of global elements: " << grid.GetNrElemGlobal() << " global nodes: " << grid.GetNrNodesGlobal() << "\n");

    //Generate the BC
    timer.Start("BC");
    grid.GenerateBC();
    timer.Stop("BC");
    elapsed_time = timer.ElapsedTime("BC");
    PCOUT(MyPID, "Time for Construction of Boundary Condition: " << COUTTIME(elapsed_time) << "s\n");

    PCOUT(MyPID, grid);

    //Construct the matrix
    timer.Start("Mat");
    GenericMatrix<t_Ogrid> matr(grid, denseElement);
    timer.Stop("Mat");
    elapsed_time = timer.ElapsedTime("Mat");
    PCOUT(MyPID, "Time for Construction of Matrix: " << COUTTIME(elapsed_time) << "s\n");
    PCOUT(MyPID, matr);

    std::cout << std::setprecision (13); 
    MPI_Barrier(MPI_COMM_WORLD);

    //Construct the preconditioner
    timer.Start("Prec");
    MlCycle<OctreeKey_Lookup>  prec(grid, matr, degree, level-1, 0, 16,0,eigenIterations);
    PCOUT(MyPID, "Prec done\n");
    timer.Stop("Prec");
    elapsed_time = timer.ElapsedTime("Prec");
    PCOUT(MyPID, "Time for Building Preconditioner: " << COUTTIME(elapsed_time) << "s\n");

    //Setting up the problem
    timer.Start("Setup");
    const int maxiter = 1000;
    const int outputfreq = 1;
    PCGSolver solver(matr, prec, tol, maxiter, true, outputfreq);
    Problem<t_Ogrid> problem(matr);
    if (problem.Impose())
        std::cout << "Error in impose\n";
    problem.SetSolver(solver);
    timer.Stop("Setup");
    elapsed_time =  timer.ElapsedTime("Setup");
    PCOUT(MyPID, "Time for Setting up the Problem: " << COUTTIME(elapsed_time) << "s\n");

    //solving the system
    double resid = problem.Res();
    PCOUT(MyPID, "Residuum before solving: " << resid << std::endl);
    timer.Start("Solve");
    problem.Solve();
    resid = problem.Res();
    PCOUT(MyPID, "Residuum after solving: " << resid << std::endl);
    timer.Stop("Solve");
    t_timing time = timer.ElapsedTime("Solve");
    PCOUT(MyPID, "Solving time: " << COUTTIME(time) << "s\n");

    //print out the solution
    print(matr, problem, file, MyPID);

    timer.Stop("All");
    elapsed_time = timer.ElapsedTime("All");

    PCOUT(MyPID, "Overall time: " << COUTTIME(elapsed_time) << "s\n");
#ifdef PAROSOL_SEARCH_STATS
    search_stats::dump("search_stats.csv");
    search_stats::dump_ratios("search_ratios.csv");
#endif

#ifdef PAROSOL_MFLOPS
    mflops(matr, MyPID);
#endif

    } catch (const std::exception &error) {
        std::cerr << "Rank " << MyPID << ": " << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
    MPI_Finalize();
    return 0;
}

template <class T>
void print(GenericMatrix<T> &matr, Problem<T> &problem, std::string file, int MyPID) {
    Timer timer(MPI_COMM_WORLD);

    PfePrinter<OctreeKey_Lookup> print3(file, matr.GetGrid());
    matr.PrintTimings();

    timer.Start("Write");
    int dofs = matr.GetGrid().GetNrDofs();
    Eigen::VectorXd force(dofs);
    matr.Apply_NoResetBoundaries(problem.GetSol(), force);
    print3.PrintAll(problem.GetSol(), force, problem.GetRes());
    timer.Stop("Write");
    t_timing time = timer.ElapsedTime("Write");
    PCOUT(MyPID, "Outputtime: " << COUTTIME(time) << "s\n");
}

template <class T>
void mflops(GenericMatrix<T> &matr, int MyPID) {
    Timer timer(MPI_COMM_WORLD);
    int dofs = matr.GetGrid().GetNrDofs(); 
    Eigen::VectorXd a,b;
    a.setRandom(dofs);
    b.setZero(dofs);
    t_octree_key globalelem = matr.GetGrid().GetNrElemGlobal();
    int size = matr.GetGrid().GetNrCPU();
    int loops = 16e6/globalelem*size+1;
    double flop = globalelem*(24*(24+24)+48)*loops; //+48 the factor

    PCOUT(MyPID, "Meassure with " << loops << "loops" << std::endl);
    MPI_Barrier(MPI_COMM_WORLD);
    timer.Start("gflop");
    for(int i = 0; i <loops; i++)
        matr.Apply_NoResetBoundaries(a, b);
    timer.Stop("gflop");
    t_timing ela = timer.ElapsedTime("gflop");
    double elaps = ela.max; 
    PCOUT(MyPID, "time needed: " << elaps << std::endl)
        PCOUT(MyPID, "MFlop/s: " << flop/elaps/1e6<< std::endl)
}
