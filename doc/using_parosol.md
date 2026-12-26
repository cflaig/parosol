# Synopsis #

    parosol [options] input-file

# Description #

ParOSol is a fully-parallel micro-FE analysis code based on octrees to
solve linear elasticity problems. ParOSol solves the problem directly on
3D images, which can be obtained by CT-scans. It can be run on a desktop
machine as well as on a cluster using [MPI](https://en.wikipedia.org/wiki/Message_Passing_Interface).

# Using ParOSol #

An input file has to be provided. ParOSol writes the result back into the
input file once the solution is complete. Without options it solves to a
relative residual of 1e–6 and uses at most six multigrid levels.

A sample command is given below:

    parosol --level 3 --tol 1e-4 simple.h5

This solves the elasticity equation on the mesh given in the file
`simple.h5`. It uses at most three multigrid levels and solves
to a relative residual of 1e–4.

Use `mpirun` to run ParOSol in parallel:

    mpirun -n 4 parosol --level 3 --tol 1e-4 simple.h5

runs ParOSol with four MPI processes.

## Options

  Option                         Default   Allowed values
  ------------------------------ --------- --------------------------
  `--level N`                    6         integer from 1 to 16
  `--tol T`                      1e-6      number between 0 and 1
  `--eigen-max-iterations N`     100       integer from 2 to 1000
  `--max-iterations N`           1000      integer from 1 to 100000
  `--degree N`                   10        integer from 1 to 100
  `--dense-element-matrix`       off       flag without value
  `--threads N`                  1         integer from 1 to 4096; default is `OMP_NUM_THREADS` if it is set

ParOSol checks the options before it starts MPI. A missing or invalid value
prints the usage and exits with status 2.

## Ranks and threads

Every rank can use several threads (OpenMP): `--threads N`, or else `OMP_NUM_THREADS`, or else one.
A build without MPI (`doc/building.md`) has one rank, which uses all cores by default; start it
without `mpirun`. Any combination of ranks and threads gives the same result up to rounding. The
element loops still use one thread, so ranks are faster. The launcher has to give every rank
enough cores:

    mpirun -n 2 --map-by slot:PE=4 --bind-to core parosol --threads 4 simple.h5
    mpirun -n 1 --bind-to none parosol --threads 16 simple.h5

ParOSol warns if a rank has more threads than cores. With Slurm, for example two nodes with two
processors of 32 cores and one rank per processor:

    #SBATCH --nodes=2
    #SBATCH --ntasks-per-node=2
    #SBATCH --cpus-per-task=32
    export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PLACES=cores OMP_PROC_BIND=close
    srun --cpus-per-task=$SLURM_CPUS_PER_TASK parosol simple.h5

The CMake option `-DPAROSOL_OPENMP=OFF` builds without threads.

## Element matrix product

All voxels share one 24x24 element stiffness matrix, scaled by the Young's
modulus of each voxel. By default ParOSol multiplies with it through its
symmetries: a Walsh-Hadamard transform over the eight nodes splits the matrix
into small blocks, which needs about a sixth of the operations of the dense
product and shortens the solve by roughly a quarter to a third. This requires
cubic voxels, which the input format guarantees (one `Voxelsize`).

`--dense-element-matrix` multiplies with the dense matrix instead, on all
multigrid levels. Results agree with the default up to rounding. Use it as a
fallback or to compare performance:

    mpirun -n 4 parosol --dense-element-matrix simple.h5

## Smoother

The multigrid preconditioner smooths with a Chebyshev polynomial of the
Jacobi-preconditioned matrix. `--degree N` sets its degree, the number of matrix
products per smoothing step.

It damps the upper part of the spectrum evenly, from 1/16 of the largest eigenvalue.

## Eigenvalue estimation

`--eigen-max-iterations N` sets the **maximum** iterations for the adaptive
Chebyshev spectral estimate on each level (default 100, allowed 2–1000).
Every five steps, both the relative change of the largest Ritz value and
its relative Ritz residual must be below 1%, twice consecutively. Each
level stops independently; numerical Krylov termination can finish sooner.
The start vector is reproducible and varies by global node and component.
If the limit is reached without convergence, setup fails with a diagnostic;
increase the limit in that case. Normal convergence requires at least 15
steps, so a limit of 10 is generally insufficient.

The upper endpoint retains its 5% safety margin. This is still an estimate,
not a certified spectral bound; convergence targets the largest eigenvalue,
not the smallest. The iteration limit is separate from the polynomial degree.

For example:

```sh
mpirun -n 4 parosol --eigen-max-iterations 100 model.h5
```
