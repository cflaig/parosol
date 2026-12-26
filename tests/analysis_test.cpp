// Whole runs from the options to the results in the file,
// against the exact solution of a cube under uniaxial compression:
// u = (-nu e x, -nu e y, e z), stress E e.
#include "Analysis.h"
#include "HDF5Reader.h"
#include "TestSupport.h"

#include <hdf5.h>

#include <cmath>
#include <cstdio>
#include <unistd.h>
#include <vector>

namespace {

constexpr int n = 6;
constexpr double h = 0.5, modulus = 1000, ratio = 0.25, strain = -1e-3;

// Replaces a file by datasets of double precision numbers; the readers convert.
class InputFile {
public:
  explicit InputFile(const std::string &name)
      : _file(H5Fcreate(name.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)) {}
  ~InputFile() { H5Fclose(_file); }

  void put(const std::string &path, const std::vector<hsize_t> &shape, const std::vector<double> &values) {
    const hid_t space = H5Screate_simple(int(shape.size()), shape.data(), nullptr), link = H5Pcreate(H5P_LINK_CREATE);
    H5Pset_create_intermediate_group(link, 1);
    const hid_t data = H5Dcreate(_file, path.c_str(), H5T_NATIVE_DOUBLE, space, link, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(data, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
    H5Dclose(data);
    H5Pclose(link);
    H5Sclose(space);
  }

private:
  hid_t _file;
};

struct Conditions {
  std::vector<double> nodes, directions, values; // nodes: z, y, x

  Conditions() {
    for (int y = 0; y <= n; ++y)
      for (int x = 0; x <= n; ++x) {
        add(x, y, 0, 2, 0);
        add(x, y, n, 2, strain * n * h);
      }
    add(0, 0, 0, 0, 0); // against rigid motions
    add(0, 0, 0, 1, 0);
    add(n, 0, 0, 1, 0);
  }
  void add(int x, int y, int z, int direction, double value) {
    nodes.insert(nodes.end(), {double(z), double(y), double(x)});
    directions.push_back(direction);
    values.push_back(value);
  }
};

void writeClassic(const std::string &name) {
  InputFile file(name);
  const Conditions c;
  std::vector<double> rows;
  for (size_t i = 0; i < c.values.size(); ++i)
    rows.insert(rows.end(), {c.nodes[3 * i], c.nodes[3 * i + 1], c.nodes[3 * i + 2], c.directions[i]});
  file.put("/Image_Data/Image", {n, n, n}, std::vector<double>(n * n * n, modulus));
  file.put("/Image_Data/Voxelsize", {1}, {h});
  file.put("/Image_Data/Poisons_ratio", {1}, {ratio});
  file.put("/Image_Data/Fixed_Displacement_Coordinates", {c.values.size(), 4}, rows);
  file.put("/Image_Data/Fixed_Displacement_Values", {c.values.size()}, c.values);
}

void requireNear(double value, double expected, double tolerance, const std::string &what) {
  require(std::abs(value - expected) <= tolerance,
          what + " is " + std::to_string(value) + " instead of " + std::to_string(expected));
}

void checkDisplacements(const HDF5Reader &file, const std::string &nodes, const std::string &field) {
  const std::vector<double> x = file.readAll<double>(nodes), u = file.readAll<double>(field);
  require(x.size() == 3 * (n + 1) * (n + 1) * (n + 1) && u.size() == x.size(), field + ": wrong size");
  for (size_t i = 0; i < x.size(); ++i)
    requireNear(u[i], strain * (i % 3 == 2 ? 1 : -ratio) * x[i], 1e-9, field);
}

void checkElements(const HDF5Reader &file, const std::string &field, double expected) {
  const std::vector<double> values = file.readAll<double>(field);
  require(values.size() == n * n * n, field + ": wrong size");
  for (double v : values)
    requireNear(v, expected, 1e-4 * std::abs(expected) + 1e-12, field);
}

void run(const std::string &name) {
  const Communicator comm;
  Options options;
  options.file = name;
  options.tol = 1e-10;

  comm.onFirst([&] { writeClassic(name); });
  analyse(options);
  const HDF5Reader file(name);
  checkDisplacements(file, "/Mesh/Coordinates", "/Solution/Nodal displacements");
  checkElements(file, "/Solution/VonMises", -modulus * strain);
  checkElements(file, "/Mesh/Material IDs", modulus);
}

void checkOptions() {
  const char *words[] = {"parosol", "--dense-element-matrix", "--level", "3", "--tol", "0.25", "model.h5"};
  const Options o = parseOptions(7, words);
  require(o.denseElement && o.level == 3 && o.tol == 0.25 && o.file == "model.h5", "options");
  require(o.given.count("--level") && !o.given.count("--degree") && !o.given.count("model.h5"), "given options");
  for (const char *wrong : {"--level", "--tol"}) {
    const char *bad[] = {"parosol", wrong, "0"};
    bool rejected = false;
    try {
      parseOptions(3, bad);
    } catch (const UsageError &) {
      rejected = true;
    }
    require(rejected, std::string(wrong) + " accepts 0");
  }
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    checkOptions();
    std::cout.setstate(std::ios::failbit);
    int id = getpid();
    Communicator().broadcast(&id, 1);
    const std::string name = "analysis_test_" + std::to_string(id) + ".h5";
    run(name);
    Communicator().onFirst([&] { std::remove(name.c_str()); });
  });
}
