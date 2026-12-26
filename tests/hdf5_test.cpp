#include "HDF5Reader.h"
#include "HDF5Writer.h"

#include <cstdio>
#include <iostream>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

// The adapter alone: what HDF5Writer writes, HDF5Reader reads back.

static void check(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}

template <class Call> static bool throws(Call call) {
  try {
    call();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

// Rank r has r rows, so rank 0 has none.
template <class T> static void writeRows(const std::string &name, const std::string &path, int columns) {
  int rank, ranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const long total = ranks * (ranks - 1L) / 2 + 2, offset = rank * (rank - 1L) / 2;
  const long count = rank + (rank == ranks - 1 ? 2 : 0);
  std::vector<T> values;
  for (long i = offset * columns; i < (offset + count) * columns; ++i)
    values.push_back(T(i));
  HDF5Writer(name).write(path, values.data(), {total, offset, count}, columns);

  const HDF5Reader file(name);
  check(file.shape(path) == HDF5Reader::Shape{hsize_t(total), hsize_t(columns)}, path + ": size");
  const std::vector<T> all = file.readAll<T>(path);
  for (size_t i = 0; i < all.size(); ++i)
    check(all[i] == T(i), path + ": value " + std::to_string(i));
}

static void run(const std::string &name) {
  check(throws([&] { HDF5Reader file(name + ".missing"); }), "Reads a missing file");
  check(throws([&] { HDF5Writer file(name + ".missing"); }), "Writes to a missing file");

  writeRows<double>(name, "/a/b/table", 3); // creates the groups
  writeRows<double>(name, "/a/b/table", 3); // the same place again
  writeRows<double>(name, "/a/b/table", 6); // another size
  writeRows<float>(name, "/a/b/table", 6);  // another type
  writeRows<int>(name, "/a/other table", 1);

  HDF5Writer(name).writeScalar("/a/b/number", 2.5f);
  HDF5Writer(name).writeScalar("/a/b/number", 3.5f);
  {
    const HDF5Reader file(name);
    check(file.shape("/a/b/number").empty(), "A scalar has dimensions");
    check(file.readAll<float>("/a/b/number") == std::vector<float>{3.5f}, "Wrong scalar");
    check(file.has("/a/b") && !file.has("/a/c"), "Wrong groups");
    check(throws([&] { file.readAll<float>("/a/c"); }), "Reads a missing dataset");
  }
  check(throws([&] { HDF5Writer(name).writeScalar("/a/b/number/below", 1.f); }),
        "Writes below a dataset");
}

int main(int argc, char *argv[]) {
  MPI_Init(&argc, &argv);
  int rank, id = getpid();
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Bcast(&id, 1, MPI_INT, 0, MPI_COMM_WORLD);
  const std::string name = "hdf5_test_" + std::to_string(id) + ".h5";
  try {
    if (rank == 0)
      H5Fclose(H5Fcreate(name.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
    MPI_Barrier(MPI_COMM_WORLD);
    run(name);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
      std::remove(name.c_str());
  } catch (const std::exception &error) {
    std::cerr << "Rank " << rank << ": " << error.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return 0;
}
