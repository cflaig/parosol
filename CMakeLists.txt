cmake_minimum_required(VERSION 3.19)
PROJECT(Parosol VERSION 1.0.0)

SET(PAROSOL_BIN parosol)

# Usually this is what you want...
set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Choose the type of build.")

# specify the C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

## Library Dependencies
option(PAROSOL_MPI "Several processes with MPI. Without it one process, which may have threads" ON)
SET(HDF5_PREFER_PARALLEL ${PAROSOL_MPI})

if(PAROSOL_MPI)
    FIND_PACKAGE(MPI REQUIRED)
endif()
FIND_PACKAGE(HDF5 REQUIRED)
# No version in find_package: Eigen 3 and 5 reject each other's version ranges.
FIND_PACKAGE(Eigen3 REQUIRED NO_MODULE)
if(Eigen3_VERSION VERSION_LESS 3.3)
    MESSAGE(FATAL_ERROR "Eigen 3.3 or newer is required, found ${Eigen3_VERSION}")
endif()

# Check if we have indeed found the parallel version
if(PAROSOL_MPI AND NOT HDF5_IS_PARALLEL)
    MESSAGE(FATAL_ERROR "Parallel HDF5 library was not found! Have you installed the MPI variant of HDF5? -DPAROSOL_MPI=OFF works without it.")
endif()

# Communication between ranks, the only code that calls MPI besides the adapter to HDF5
add_library(parosol_parallel STATIC)
target_include_directories(parosol_parallel PUBLIC src/parallel)
if(PAROSOL_MPI)
    target_sources(parosol_parallel PRIVATE src/parallel/MpiCommunicator.cpp)
    target_link_libraries(parosol_parallel PRIVATE MPI::MPI_CXX)
else()
    target_sources(parosol_parallel PRIVATE src/parallel/SerialCommunicator.cpp)
endif()

# Everything except HDF5 input/output, shared by the executable and the tests
add_library(parosol_core STATIC
    src/grid/Halo.cpp
    src/grid/Partition.cpp
    src/multigrid/MlCycle.cpp
    src/multigrid/MortonMultigrid.cpp
    src/operator/Toolbox.cpp
    src/operator/fem.cpp
    src/solver/Chebyshev.cpp
    src/solver/PCGSolver.cpp
    src/solver/Problem.cpp
    src/solver/est_ev.cpp
)
target_include_directories(parosol_core PUBLIC
    src src/curve src/grid src/multigrid src/operator src/solver src/traversal)
find_package(Threads REQUIRED)
target_link_libraries(parosol_core PUBLIC parosol_parallel Eigen3::Eigen Threads::Threads)

option(PAROSOL_OPENMP "Threads within a rank (--threads)" ON)
if(PAROSOL_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(parosol_core PUBLIC OpenMP::OpenMP_CXX)
    # Only the loops of src/Threads.h
    target_compile_definitions(parosol_core PUBLIC EIGEN_DONT_PARALLELIZE)
endif()

# Adapter to HDF5. It knows neither the solver nor the file formats, so it does not link parosol_core.
add_library(parosol_hdf5 STATIC
    src/hdf5/HDF5Reader.cpp
    src/hdf5/HDF5Writer.cpp
)
target_include_directories(parosol_hdf5 PUBLIC src/hdf5)
# Target for HDF5 is supported with cmake >= 3.19
target_link_libraries(parosol_hdf5 PUBLIC HDF5::HDF5 PRIVATE parosol_parallel)
if(PAROSOL_MPI)
    target_compile_definitions(parosol_hdf5 PRIVATE PAROSOL_HAS_MPI)
    target_link_libraries(parosol_hdf5 PUBLIC MPI::MPI_CXX) # the header of the parallel HDF5 needs mpi.h
endif()

# The file formats, on top of the adapter
add_library(parosol_format STATIC
    src/format/ClassicReader.cpp
)
target_include_directories(parosol_format PUBLIC src/format)
target_link_libraries(parosol_format PUBLIC parosol_core parosol_hdf5)

# A whole run from the options to the results
add_library(parosol_analysis STATIC
    src/analysis/Analysis.cpp
    src/analysis/Options.cpp
)
target_include_directories(parosol_analysis PUBLIC src/analysis)
target_link_libraries(parosol_analysis PUBLIC parosol_format)

add_executable(${PAROSOL_BIN} src/main.cpp)
target_link_libraries(${PAROSOL_BIN} PRIVATE parosol_analysis)

option(PAROSOL_ENABLE_CUDA "Build the standalone CUDA ParOSol solver" OFF)
if(PAROSOL_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_subdirectory(cuda/src)

    target_compile_options(cudaparosol PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-Xcompiler=-fopenmp>")

    install(TARGETS cudaparosol RUNTIME DESTINATION bin)
    install(PROGRAMS tools/parosol_cuda.py DESTINATION bin RENAME parosol-cuda)
endif()

add_subdirectory(tools)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
