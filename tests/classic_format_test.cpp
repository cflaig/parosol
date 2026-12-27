// Reads small files in all accepted variants, and checks that every broken one
// is rejected with a message that names the dataset.
#include "MortonTraversal.h"
#include "ClassicReader.h"
#include "ClassicWriter.h"
#include "TestSupport.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <unistd.h>

namespace {

using Shape = std::vector<hsize_t>;

// A file on rank 0, closed at the end of the scope.
class TestFile {
public:
  explicit TestFile(const std::string &name)
      : _file(H5Fcreate(name.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT)) {
    H5Gclose(H5Gcreate(_file, "/Image_Data", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT));
  }
  ~TestFile() { H5Fclose(_file); }

  // Replaces a dataset; numbers are stored in the type of the format.
  void put(const std::string &name, const Shape &shape, const std::vector<double> &values,
           hid_t type) {
    remove(name);
    const hid_t space = H5Screate_simple(int(shape.size()), shape.data(), nullptr);
    const hid_t data = H5Dcreate(_file, path(name).c_str(), type, space, H5P_DEFAULT, H5P_DEFAULT,
                                 H5P_DEFAULT);
    H5Dwrite(data, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data());
    H5Dclose(data);
    H5Sclose(space);
  }
  void remove(const std::string &name) {
    if (H5Lexists(_file, path(name).c_str(), H5P_DEFAULT) > 0)
      H5Ldelete(_file, path(name).c_str(), H5P_DEFAULT);
  }
  void attribute(const std::string &name, hid_t type, const void *value) {
    const hid_t space = H5Screate(H5S_SCALAR);
    const hid_t a = H5Acreate_by_name(_file, "/Image_Data", name.c_str(), type, space, H5P_DEFAULT,
                                      H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(a, type, value);
    H5Aclose(a);
    H5Sclose(space);
  }
  void version(int value) { attribute("format_version", H5T_NATIVE_INT, &value); }
  void text(const std::string &name, const std::string &value, bool variable) {
    const hid_t type = H5Tcopy(H5T_C_S1);
    const char *start = value.c_str();
    H5Tset_size(type, variable ? H5T_VARIABLE : value.size()); // without terminating zero
    attribute(name, type, variable ? static_cast<const void *>(&start) : start);
    H5Tclose(type);
  }

private:
  static std::string path(const std::string &name) { return "/Image_Data/" + name; }
  hid_t _file;
};

constexpr int nx = 3, ny = 4, nz = 5;
double modulus(int x, int y, int z) { return 100.5 + x + 10 * y + 100 * z; }

void writeModel(TestFile &file) {
  std::vector<double> image, rows, values;
  for (int z = 0; z < nz; ++z)
    for (int y = 0; y < ny; ++y)
      for (int x = 0; x < nx; ++x)
        image.push_back(modulus(x, y, z));
  file.put("Image", {nz, ny, nx}, image, H5T_IEEE_F32LE);
  file.put("Voxelsize", {1}, {0.5}, H5T_IEEE_F64LE);
  file.put("Poisons_ratio", {1}, {0.3}, H5T_IEEE_F64LE);
  for (int y = 0; y <= ny; ++y)
    for (int x = 0; x <= nx; ++x)
      for (int c = 0; c < 3; ++c) {
        rows.insert(rows.end(), {0., double(y), double(x), double(c)});
        values.push_back(0.25 * (x + y));
      }
  file.put("Fixed_Displacement_Coordinates", {values.size(), 4}, rows, H5T_STD_U16LE);
  file.put("Fixed_Displacement_Values", {values.size()}, values, H5T_IEEE_F32LE);
}

using Change = std::function<void(TestFile &)>;

class Reader {
public:
  Reader() : _name("classic_format_test_" + broadcast(getpid()) + ".h5") {}
  ~Reader() {
    if (rank() == 0)
      std::remove(_name.c_str());
  }
  const std::string &name() const { return _name; }

  ImageModel read(const Change &change) const {
    if (rank() == 0) {
      TestFile file(_name);
      writeModel(file);
      change(file);
    }
    Communicator().barrier();
    return ClassicReader(_name).Read();
  }

  void reject(const std::string &expected, const Change &change) const {
    std::string message;
    try {
      read(change);
    } catch (const std::exception &e) {
      message = e.what();
    }
    require(message.find(expected) != std::string::npos,
            "expected an error with '" + expected + "', got '" + message + "'");
  }

private:
  static std::string broadcast(int value) {
    Communicator().broadcast(&value, 1);
    return std::to_string(value);
  }
  std::string _name;
};

// Compares with the model of writeModel, with the moduli and lengths scaled.
void check(const ImageModel &model, double stress = 1, double length = 1) {
  const GridGeometry &g = model.geometry;
  require(g.global[0] == nx && g.global[1] == ny && g.global[2] == nz, "wrong image size");
  for (double h : g.voxelSize)
    require(std::abs(h - 0.5 * length) < 1e-6 * length, "wrong voxel size");
  require(g.poissonRatio == 0.3, "wrong Poisson's ratio");
  const std::vector<double> material = toDouble(model.material);
  size_t i = 0;
  for (t_coord z = 0; z < g.local[2]; ++z)
    for (t_coord y = 0; y < g.local[1]; ++y)
      for (t_coord x = 0; x < g.local[0]; ++x) {
        const double e = stress * modulus(g.corner[0] + x, g.corner[1] + y, g.corner[2] + z);
        require(std::abs(material.at(i++) - e) < 1e-14 * e, "wrong modulus");
      }
  require(allSum(double(i)) == nx * ny * nz, "voxels missing");
  require(allSum(double(model.fixed.size())) == 3 * (nx + 1) * (ny + 1), "wrong number of rows");
  for (const NodalValue &v : model.fixed)
    require(v.z == 0 && std::abs(v.value - 0.25 * (v.x + v.y) * length) < 1e-6 * length,
            "wrong prescribed displacement");
}

void run() {
  const Reader reader;
  const auto f32 = H5T_IEEE_F32LE, f64 = H5T_IEEE_F64LE, u16 = H5T_STD_U16LE;

  check(reader.read([](TestFile &) {}));
  check(reader.read([&](TestFile &f) { f.put("Voxelsize", {}, {0.5}, f64); }));
  check(reader.read([&](TestFile &f) { f.put("Voxelsize", {3}, {0.5, 0.5, 0.5}, f32); }));
  check(reader.read([](TestFile &f) { f.version(1); }));
  check(reader.read([](TestFile &f) { f.text("stress_unit", "GPa", true); }), 1e3);
  check(reader.read([](TestFile &f) { f.text("stress_unit", "Pa", false); }), 1e-6);
  check(reader.read([](TestFile &f) { f.text("length_unit", "m", true); }), 1, 1e3);
  check(reader.read([](TestFile &f) {
    f.text("length_unit", "mm", false);
    f.text("stress_unit", "MPa", false);
  }));

  reader.reject("Voxelsize: voxels must be cubes",
                [&](TestFile &f) { f.put("Voxelsize", {3}, {0.5, 0.5, 0.6}, f64); });
  reader.reject("Voxelsize: must have one value",
                [&](TestFile &f) { f.put("Voxelsize", {2}, {0.5, 0.5}, f64); });
  reader.reject("Voxelsize: must be positive",
                [&](TestFile &f) { f.put("Voxelsize", {1}, {0}, f64); });
  reader.reject("Voxelsize: dataset is missing", [](TestFile &f) { f.remove("Voxelsize"); });
  reader.reject("Poisons_ratio: must be greater than -1",
                [&](TestFile &f) { f.put("Poisons_ratio", {1}, {0.5}, f64); });
  reader.reject("Image: dataset is missing", [](TestFile &f) { f.remove("Image"); });
  reader.reject("Image: must have three dimensions",
                [&](TestFile &f) { f.put("Image", {4}, {1, 1, 1, 1}, f32); });
  reader.reject("Values: dataset is missing",
                [](TestFile &f) { f.remove("Fixed_Displacement_Values"); });
  reader.reject("one row per value",
                [&](TestFile &f) { f.put("Fixed_Displacement_Values", {2}, {0, 0}, f32); });
  const std::vector<double> outside(60 * 4, 6);
  reader.reject("is not a node of the image", [&](TestFile &f) {
    f.put("Fixed_Displacement_Coordinates", {60, 4}, outside, u16);
  });
  // Converting to unsigned short before validation would turn -1 and 0.5 into 0.
  reader.reject("Fixed_Displacement_Coordinates: row 1 is not a node", [&](TestFile &f) {
    f.put("Fixed_Displacement_Coordinates", {2, 4}, {0, 0, 0, 2, -1, 0, 0, 2}, H5T_STD_I32LE);
    f.put("Fixed_Displacement_Values", {2}, {0, -0.5}, f32);
  });
  for (double y : {0.5, double(NAN), double(INFINITY)}) {
    reader.reject("Loaded_Nodes_Coordinates: row 0 is not a node", [&](TestFile &f) {
      f.put("Loaded_Nodes_Coordinates", {1, 4}, {0, y, 0, 2}, f64);
      f.put("Loaded_Nodes_Values", {1}, {1}, f32);
    });
  }
  for (double direction : {-1.0, 0.5, 3.0}) {
    reader.reject("Loaded_Nodes_Coordinates: row 0 has an invalid direction", [&](TestFile &f) {
      f.put("Loaded_Nodes_Coordinates", {1, 4}, {nz, ny, nx, direction}, f64);
      f.put("Loaded_Nodes_Values", {1}, {1}, f32);
    });
  }
  reader.reject("format_version is 2", [](TestFile &f) { f.version(2); });
  reader.reject("stress_unit is 'psi'", [](TestFile &f) { f.text("stress_unit", "psi", true); });

  // Poisson's ratio of each voxel; the single one is not needed then.
  auto ratio = [](int x, int y, int z) { return -0.5 + 0.0625 * ((x + 2 * y + 3 * z) % 15); };
  const auto ratios = [&](auto value) {
    return [&, value](TestFile &f) {
      std::vector<double> image;
      for (int z = 0; z < nz; ++z)
        for (int y = 0; y < ny; ++y)
          for (int x = 0; x < nx; ++x)
            image.push_back(value(x, y, z));
      f.put("Poissons_ratio_Image", {nz, ny, nx}, image, f32);
      f.remove("Poisons_ratio");
    };
  };
  const ImageModel mixed = reader.read(ratios(ratio));
  const GridGeometry &g = mixed.geometry;
  require(g.material == MaterialForm::Lame, "Poisson's ratios of the voxels not used");
  const std::vector<double> material = toDouble(mixed.material);
  size_t voxel = 0;
  for (t_coord z = 0; z < g.local[2]; ++z)
    for (t_coord y = 0; y < g.local[1]; ++y)
      for (t_coord x = 0; x < g.local[0]; ++x) {
        const int at[3] = {int(g.corner[0] + x), int(g.corner[1] + y), int(g.corner[2] + z)};
        const double w = material.at(voxel++), e = modulus(at[0], at[1], at[2]);
        require(std::abs(g.modulus(w) - e) < 1e-6 * e, "wrong modulus with Poisson's ratio");
        require(std::abs(g.poissonRatioOf(w) - ratio(at[0], at[1], at[2])) < 1e-6,
                "wrong Poisson's ratio of a voxel");
      }
  const ImageModel uniform = reader.read(ratios([](int, int, int) { return 0.25; }));
  require(uniform.geometry.material == MaterialForm::Modulus &&
              uniform.geometry.poissonRatio == 0.25, "equal ratios are not recognized");
  reader.reject("Poissons_ratio_Image: must be greater than -1",
                ratios([](int, int, int) { return 0.5; }));

  // Coordinates use all 16 bits.
  const ImageModel large = reader.read([&](TestFile &f) {
    f.put("Image", {1, 1, 40000}, std::vector<double>(40000, 1), f32);
    f.put("Fixed_Displacement_Coordinates", {1, 4}, {0, 0, 40000, 0}, u16);
    f.put("Fixed_Displacement_Values", {1}, {1}, f32);
  });
  for (const NodalValue &v : large.fixed)
    require(v.x == 40000, "large coordinate changed");

  // The last of several values for a node is used, for any number of ranks.
  const auto repeated = [&](TestFile &f) {
    std::vector<double> rows, values;
    for (int i = 0; i < 12; ++i) {
      rows.insert(rows.end(), {0., 0., double(i % 2), 1.});
      values.push_back(1 + i);
    }
    f.put("Fixed_Displacement_Coordinates", {12, 4}, rows, u16);
    f.put("Fixed_Displacement_Values", {12, 1}, values, f32);
  };
  TestGrid grid(reader.read(repeated));
  double sum = 0;
  for (double v : grid.boundary().fixed.value)
    sum += v;
  require(allSum(sum) == 11 + 12, "not the last of several values is used");

  // Values on nodes without an element: all ranks reject them, whoever owns the node.
  for (const char *name : {"Fixed_Displacement", "Loaded_Nodes"}) {
    std::string message;
    try {
      TestGrid unused(reader.read([&](TestFile &f) {
        std::vector<double> image(nx * ny * nz, 0.);
        image[0] = 100; // only the element at the origin
        f.put("Image", {nz, ny, nx}, image, f32);
        f.remove("Fixed_Displacement_Coordinates");
        f.remove("Fixed_Displacement_Values");
        f.put(std::string(name) + "_Coordinates", {3, 4}, {0, 0, 0, 0, 5, 4, 3, 2, 5, 4, 3, 1}, u16);
        f.put(std::string(name) + "_Values", {3}, {1, 1, 1}, f32);
      }));
    } catch (const std::exception &e) {
      message = e.what();
    }
    require(message.find("2 prescribed") == 0 && message.find("node x 3 y 4 z 5") != std::string::npos,
            std::string(name) + ": wrong message '" + message + "'");
  }

  // Output replaces a dataset of another size or type.
  reader.read([&](TestFile &) {});
  if (rank() == 0) {
    const hid_t file = H5Fopen(reader.name().c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
    const hid_t group = H5Gcreate(file, "/Mesh", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    const hsize_t size[2] = {7, 1};
    const hid_t space = H5Screate_simple(2, size, nullptr);
    H5Dclose(H5Dcreate(group, "Material IDs", H5T_STD_I32LE, space, H5P_DEFAULT, H5P_DEFAULT,
                       H5P_DEFAULT));
    H5Sclose(space);
    H5Gclose(group);
    H5Fclose(file);
  }
  Communicator().barrier();
  {
    const MortonTraversal traversal(grid);
    ClassicWriter<TestGrid, MortonTraversal>(reader.name(), grid, traversal).WriteMesh();
  }
  double stored = 0, expected = 0;
  for (float e : HDF5Reader(reader.name()).readAll<float>("/Mesh/Material IDs"))
    stored += e;
  grid.forEachElement([&](t_index, t_index, double w) { expected += w; });
  require(std::abs(stored - allSum(expected)) < 1e-6 * stored, "wrong Material IDs");
}

} // namespace

int main(int argc, char **argv) {
  return runTest(argc, argv, [] {
    Log::setTarget(nullptr); // the reader describes the image
    run();
  });
}
