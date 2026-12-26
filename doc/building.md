# Getting the Source Code #

The source code of this fork is available at
[GitHub](https://github.com/reox/parosol-tu-wien).
The original source code is available at
[bitbucket](https://bitbucket.org/cflaig/parosol/overview).

To clone the repository use the following command:

    git clone https://github.com/reox/parosol-tu-wien

The source tree consists of the following directories:

* `doc` holds the user's guide
* `src` holds all source code:
    * `curve`: mapping of node coordinates to sorted keys (Morton)
    * `grid`: distributed nodes, ghost exchange and boundary conditions
    * `traversal`: moves values between nodal vectors and elements
    * `operator`: matrix-free stiffness matrix, stresses and strains
    * `multigrid`: coarse grids, transfers and the multigrid cycle
    * `solver`: conjugate gradients, Chebyshev smoother, spectral estimation
    * `analysis`: command line options and the course of a run
    * `parallel`: ranks (with and without MPI), threads, messages and times
    * `hdf5`: adapter to the HDF5 library, knows datasets and attributes only
    * `format`: the file formats, on top of that adapter
* `tests` holds the unit tests
* `tools` includes helper tools for generating and checking meshes, see
  [Compiling ParOSol](#compiling-parosol)

When extracting the file `mesh.tar.bz2` a directory will be created
that includes some example meshes.

# Building and running ParOSol #

This section describes how to build ParOSol from source and to run an
example mesh.


## Build Debian Package ##

If you are using a Debian based distribution, the easiest way to build ParOSol
is by creating a .deb package.
The description to build a debian package is available in the source code.

You need at least these packages installed:

    apt install build-essential devscripts

Then you can simply run

    mk-build-deps --install debian/control

to gather all other dependencies.
Now start the build by calling

    dpkg-buildpackage -us -uc

to create an unsigned package.

## Dependencies ##

ParOSol needs a C++17 compiler, CMake 3.19 or newer, MPI (OpenMPI or MPICH),
the **parallel** (MPI) variant of [HDF5](https://www.hdfgroup.org/) and
[Eigen](https://eigen.tuxfamily.org) 3.3 or newer, including Eigen 5.
CMake stops if it only finds the serial HDF5 library. Without MPI (see below)
neither MPI nor the parallel HDF5 is needed.

On Debian and Ubuntu:

    apt install build-essential cmake libopenmpi-dev libhdf5-openmpi-dev libeigen3-dev

On Arch Linux:

    pacman -S base-devel cmake openmpi hdf5-openmpi eigen

## Compiling ParOSol ##

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

The default build type is `RelWithDebInfo`; `Release` is considerably faster.
The executable is `build/parosol`.

`-DPAROSOL_MPI=OFF` builds without MPI, for one computer. It needs only the
serial HDF5 library, and the program runs as `parosol file.h5` with threads.
Its results are those of one MPI rank.

`-DPAROSOL_TOOLS=ON` also builds the tools, into `build/tools`. `perlin` needs
libnoise and is left out without it. `hdf5verify file.h5` lists boundary
conditions on nodes that belong to no element; ParOSol itself only reports
their number and one position.

If Eigen or HDF5 is installed outside the standard paths, pass their
installation prefixes to CMake:

    cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/eigen -DHDF5_ROOT=/path/to/hdf5

## Running the Tests ##

The tests are built together with ParOSol. Fast tests carry the label `unit`:

    ctest --test-dir build -L unit -j8 --output-on-failure

Several tests run with up to 8 MPI processes. If the machine has fewer cores,
OpenMPI refuses to start them unless oversubscription is allowed:

    cmake -S . -B build -DMPIEXEC_PREFLAGS=--oversubscribe

A single test is selected by name, e.g. `ctest --test-dir build -R solver_mpi_2`.
