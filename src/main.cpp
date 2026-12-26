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
#include "Log.h"
#include "Threads.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

// Sets the number of threads and says it.
static void useThreads(const Options &options, Log &log) {
    if (options.threads > 0)
        threads::setCount(options.threads);
    else if (!ParallelSession::severalRanks() && !std::getenv("OMP_NUM_THREADS"))
        threads::setCount(threads::cores()); // no other rank needs them
    log << "Threads per rank: " << threads::count() << "\n";
    if (options.threads > threads::count())
        log << "Warning: built without OpenMP, --threads has no effect\n";
}

static void checkThreads(const ParallelSession &session) {
    Log log;
    if (!session.allowsThreads() && threads::count() > 1)
        log << "Warning: this MPI does not support threads\n";
    const int cores = threads::cores();
    if (threads::count() > cores)
        log << "Warning: " << threads::count() << " threads share " << cores << (cores > 1 ? " cores" : " core")
            << ". Let the launcher bind a rank to more cores (doc/using_parosol.md).\n";
}

int main(int argc, char *argv[]) {
    // Everything before the session: invalid arguments exit without starting MPI.
    Log log = Log::beforeSession();
    if (argc < 2) {
        log << usage(argv[0]);
        return -1;
    }
    Options options;
    try {
        options = parseOptions(argc, argv);
    } catch (const UsageError &error) {
        const std::string message = error.what();
        log << message << (message.empty() ? "" : "\n") << usage(argv[0]);
        return 2;
    }
    log << options;
    useThreads(options, log);
    if (options.file.empty()) {
        log << "No file given\n";
        return -10;
    }

    log << std::flush;
    const ParallelSession session(argc, argv);
    const Communicator comm;
    checkThreads(session);
    try {
        analyse(options);
    } catch (const std::exception &error) {
        std::cerr << "Rank " << comm.rank() << ": " << error.what() << std::endl;
        comm.abort(2);
    }
    return 0;
}
