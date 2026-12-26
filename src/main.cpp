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
#include "Communicator.h"
#include "Config.h"
#include "Threads.h"

#include <cstdlib>
#include <exception>
#include <iostream>

// Sets the number of threads and says it.
static void useThreads(const Options &options, int rank) {
    if (options.threads > 0)
        threads::setCount(options.threads);
    else if (!ParallelSession::severalRanks() && !std::getenv("OMP_NUM_THREADS"))
        threads::setCount(threads::cores()); // no other rank needs them
    PCOUT(rank, "Threads per rank: " << threads::count() << std::endl);
    if (options.threads > threads::count())
        PCOUT(rank, "Warning: built without OpenMP, --threads has no effect" << std::endl);
}

static void checkThreads(const ParallelSession &session, int rank) {
    if (!session.allowsThreads() && threads::count() > 1)
        PCOUT(rank, "Warning: this MPI does not support threads" << std::endl);
    const int cores = threads::cores();
    if (threads::count() > cores)
        PCOUT(rank, "Warning: " << threads::count() << " threads share " << cores << (cores > 1 ? " cores" : " core")
                        << ". Let the launcher bind a rank to more cores (doc/using_parosol.md)." << std::endl);
}

int main(int argc, char *argv[]) {
    // Everything before the session: invalid arguments exit without starting MPI.
    const int expected = ParallelSession::expectedRank();
    if (argc < 2) {
        PCOUT(expected, usage(argv[0]));
        return -1;
    }
    Options options;
    try {
        options = parseOptions(argc, argv);
    } catch (const UsageError &error) {
        const std::string message = error.what();
        PCOUT(expected, message << (message.empty() ? "" : "\n") << usage(argv[0]));
        return 2;
    }
    PCOUT(expected, options);
    useThreads(options, expected);
    if (options.file.empty()) {
        PCOUT(expected, "No file given\n");
        return -10;
    }

    const ParallelSession session(argc, argv);
    const Communicator comm;
    checkThreads(session, comm.rank());
    try {
        analyse(options);
    } catch (const std::exception &error) {
        std::cerr << "Rank " << comm.rank() << ": " << error.what() << std::endl;
        comm.abort(2);
    }
    return 0;
}
